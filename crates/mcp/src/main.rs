use std::env;
use std::time::{Duration, Instant};

use anyhow::Result;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const PROTOCOL_VERSION: &str = "2024-11-05";
const DEFAULT_BACKTESTER_URL: &str = "http://127.0.0.1:8788";
const DEFAULT_PAPER_BOT_URL: &str = "http://127.0.0.1:8787";
const DEFAULT_LIVE_BOT_URL: &str = "http://127.0.0.1:8789";

#[derive(Debug, Clone)]
struct UpstreamConfig {
    backtester_url: String,
    paper_bot_url: String,
    live_bot_url: String,
}

impl UpstreamConfig {
    fn from_env() -> Self {
        let trim = |s: String| s.trim_end_matches('/').to_string();
        Self {
            backtester_url: trim(
                env::var("BACKTESTER_URL").unwrap_or_else(|_| DEFAULT_BACKTESTER_URL.to_string()),
            ),
            paper_bot_url: trim(
                env::var("PAPER_BOT_URL").unwrap_or_else(|_| DEFAULT_PAPER_BOT_URL.to_string()),
            ),
            live_bot_url: trim(
                env::var("LIVE_BOT_URL").unwrap_or_else(|_| DEFAULT_LIVE_BOT_URL.to_string()),
            ),
        }
    }
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i64,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

impl JsonRpcResponse {
    fn ok(id: Option<Value>, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Option<Value>, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

struct McpServer {
    config: UpstreamConfig,
    http: Client,
}

impl McpServer {
    fn new(config: UpstreamConfig) -> Result<Self> {
        let http = Client::builder().timeout(Duration::from_secs(15)).build()?;
        Ok(Self { config, http })
    }

    async fn handle_line(&self, line: &str) -> Option<JsonRpcResponse> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }

        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                return Some(JsonRpcResponse::err(
                    None,
                    -32700,
                    format!("Parse error: {e}"),
                ));
            }
        };

        self.handle_request(req).await
    }

    async fn handle_request(&self, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
        if req.id.is_none() {
            if req.method == "notifications/initialized" {
                eprintln!("[bybit_mcp] client initialized");
            } else {
                eprintln!("[bybit_mcp] ignoring notification: {}", req.method);
            }
            return None;
        }

        match req.method.as_str() {
            "initialize" => Some(JsonRpcResponse::ok(
                req.id,
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "bybit-btc-unified-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )),
            "notifications/initialized" => {
                eprintln!("[bybit_mcp] client initialized");
                Some(JsonRpcResponse::ok(req.id, json!({})))
            }
            "ping" => Some(JsonRpcResponse::ok(req.id, json!({}))),
            "tools/list" => Some(JsonRpcResponse::ok(
                req.id,
                json!({ "tools": tool_definitions() }),
            )),
            "tools/call" => {
                let name = match req.params.get("name").and_then(Value::as_str) {
                    Some(n) => n,
                    None => {
                        return Some(JsonRpcResponse::err(
                            req.id,
                            -32602,
                            "Missing required parameter 'name'",
                        ));
                    }
                };
                let args = req
                    .params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));

                let result = self.call_tool(name, &args).await;
                Some(JsonRpcResponse::ok(req.id, result))
            }
            other => Some(JsonRpcResponse::err(
                req.id,
                -32601,
                format!("Method not found: {other}"),
            )),
        }
    }

    async fn call_tool(&self, name: &str, args: &Value) -> Value {
        match name {
            "get_system_health" => self.tool_get_system_health().await,
            "get_paper_status" => {
                self.http_get(&format!("{}/api/status", self.config.paper_bot_url))
                    .await
            }
            "control_paper_bot" => {
                let action = match args.get("action").and_then(Value::as_str) {
                    Some(a @ ("start" | "stop")) => a,
                    Some(other) => {
                        return tool_error(format!(
                            "Invalid action '{other}'. Allowed actions for paper bot: 'start', 'stop'."
                        ));
                    }
                    None => {
                        return tool_error(
                            "Missing required argument 'action' ('start' or 'stop').",
                        );
                    }
                };
                self.http_post(&format!("{}/api/{action}", self.config.paper_bot_url))
                    .await
            }
            "get_live_status" => {
                self.http_get(&format!("{}/api/status", self.config.live_bot_url))
                    .await
            }
            "control_live_bot" => {
                let action = match args.get("action").and_then(Value::as_str) {
                    Some(a @ ("start" | "stop" | "disarm" | "flatten")) => a,
                    Some(other) => {
                        return tool_error(format!(
                            "Invalid action '{other}'. Allowed actions for live bot: 'start', 'stop', 'disarm', 'flatten'."
                        ));
                    }
                    None => {
                        return tool_error(
                            "Missing required argument 'action' ('start', 'stop', 'disarm', or 'flatten').",
                        );
                    }
                };

                if action == "flatten" {
                    let confirmed = args
                        .get("confirm")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if !confirmed {
                        return tool_error(
                            "Safety guard: 'flatten' on the live bot requires explicit confirmation (\"confirm\": true).",
                        );
                    }
                }

                self.http_post(&format!("{}/api/{action}", self.config.live_bot_url))
                    .await
            }
            "get_backtest_results" => {
                self.http_get(&format!("{}/results", self.config.backtester_url))
                    .await
            }
            "get_backtest_signal" => {
                self.http_get(&format!("{}/signal", self.config.backtester_url))
                    .await
            }
            "trigger_backtest" => {
                self.http_post(&format!("{}/start", self.config.backtester_url))
                    .await
            }
            "get_jepa_playbook" => {
                self.http_get(&format!("{}/playbook", self.config.backtester_url))
                    .await
            }
            "get_jepa_analysis" => {
                self.http_get(&format!("{}/analysis", self.config.backtester_url))
                    .await
            }
            "get_strategy_library" => self.tool_get_strategy_library(args).await,
            unknown => tool_error(format!("Unknown tool: {unknown}")),
        }
    }

    async fn tool_get_strategy_library(&self, args: &Value) -> Value {
        let mut params = Vec::new();
        if let Some(regime) = args
            .get("regime")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let encoded = percent_encode_query_value(regime);
            params.push(format!("regime={encoded}"));
        }
        if let Some(limit) = args.get("limit").and_then(Value::as_u64) {
            params.push(format!("limit={limit}"));
        }

        let mut url = format!("{}/library", self.config.backtester_url);
        if !params.is_empty() {
            url.push('?');
            url.push_str(&params.join("&"));
        }

        self.http_get(&url).await
    }

    async fn tool_get_system_health(&self) -> Value {
        let bt_url = format!("{}/status", self.config.backtester_url);
        let paper_url = format!("{}/api/status", self.config.paper_bot_url);
        let live_url = format!("{}/api/status", self.config.live_bot_url);

        let (backtester, paper_bot, live_bot) = tokio::join!(
            self.probe_service("backtester", &bt_url),
            self.probe_service("paper_bot", &paper_url),
            self.probe_service("live_bot", &live_url),
        );

        let all_healthy = backtester["healthy"].as_bool().unwrap_or(false)
            && paper_bot["healthy"].as_bool().unwrap_or(false)
            && live_bot["healthy"].as_bool().unwrap_or(false);

        let summary = json!({
            "overall_healthy": all_healthy,
            "services": {
                "backtester": backtester,
                "paper_bot": paper_bot,
                "live_bot": live_bot,
            }
        });

        tool_ok(serde_json::to_string_pretty(&summary).unwrap_or_else(|_| summary.to_string()))
    }

    async fn probe_service(&self, name: &str, url: &str) -> Value {
        let started = Instant::now();
        match self.http.get(url).timeout(Duration::from_secs(5)).send().await {
            Ok(resp) => {
                let status = resp.status();
                let latency_ms = started.elapsed().as_millis() as u64;
                json!({
                    "service": name,
                    "url": url,
                    "healthy": status.is_success(),
                    "http_status": status.as_u16(),
                    "latency_ms": latency_ms
                })
            }
            Err(e) => {
                let latency_ms = started.elapsed().as_millis() as u64;
                json!({
                    "service": name,
                    "url": url,
                    "healthy": false,
                    "error": e.to_string(),
                    "latency_ms": latency_ms
                })
            }
        }
    }

    async fn http_get(&self, url: &str) -> Value {
        match self.http.get(url).send().await {
            Ok(resp) => format_http_response(url, resp).await,
            Err(e) => tool_error(format!("HTTP GET {url} failed: {e}")),
        }
    }

    async fn http_post(&self, url: &str) -> Value {
        match self.http.post(url).send().await {
            Ok(resp) => format_http_response(url, resp).await,
            Err(e) => tool_error(format!("HTTP POST {url} failed: {e}")),
        }
    }
}

async fn format_http_response(url: &str, resp: reqwest::Response) -> Value {
    let status = resp.status();
    let body = match resp.text().await {
        Ok(t) => t,
        Err(e) => return tool_error(format!("Failed reading response from {url}: {e}")),
    };

    let formatted = match serde_json::from_str::<Value>(&body) {
        Ok(parsed) => serde_json::to_string_pretty(&parsed).unwrap_or(body),
        Err(_) => body,
    };

    if status.is_success() {
        tool_ok(formatted)
    } else {
        tool_error(format!("Upstream {url} returned HTTP {status}:\n{formatted}"))
    }
}

fn percent_encode_query_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn tool_ok(text: impl Into<String>) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": text.into()
            }
        ],
        "isError": false
    })
}

fn tool_error(message: impl Into<String>) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": message.into()
            }
        ],
        "isError": true
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "get_system_health",
            "description": "Checks Backtester, Paper Bot, and Live Bot concurrently and returns unified health JSON.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "get_paper_status",
            "description": "Fetches GET /api/status from the Paper Bot.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "control_paper_bot",
            "description": "Starts or stops the Paper Bot via POST /api/{action}.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["start", "stop"],
                        "description": "Control action to execute on the Paper Bot."
                    }
                },
                "required": ["action"],
                "additionalProperties": false
            }
        },
        {
            "name": "get_live_status",
            "description": "Fetches GET /api/status from the Live Bot.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "control_live_bot",
            "description": "Controls the Live Bot via POST /api/{action}. The 'flatten' action requires confirm=true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["start", "stop", "disarm", "flatten"],
                        "description": "Control action to execute on the Live Bot."
                    },
                    "confirm": {
                        "type": "boolean",
                        "description": "Must be explicitly set to true when action is 'flatten'."
                    }
                },
                "required": ["action"],
                "additionalProperties": false
            }
        },
        {
            "name": "get_backtest_results",
            "description": "Fetches GET /results from the Backtester.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "get_backtest_signal",
            "description": "Fetches GET /signal from the Backtester.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "trigger_backtest",
            "description": "Triggers a new backtest run via POST /start on the Backtester.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "get_jepa_playbook",
            "description": "Fetches GET /playbook from the Backtester (4x4 Markov transition matrix and regime specialists).",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "get_jepa_analysis",
            "description": "Fetches GET /analysis from the Backtester (JEPA regime analysis and strategy bag).",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "get_strategy_library",
            "description": "Queries the unified SQLite Strategy Library (GET /library on Backtester) of archived combined LONG+SHORT math strategies, optionally filtered by JEPA regime.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "regime": {
                        "type": "string",
                        "description": "Optional JEPA regime filter (e.g. \"Trending Up\", \"Trending Down\", \"Mean-Reverting\", \"High-Vol Chop\")."
                    },
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "description": "Maximum number of archived strategies to return (default 50)."
                    }
                },
                "additionalProperties": false
            }
        }
    ])
}

#[tokio::main]
async fn main() -> Result<()> {
    let config = UpstreamConfig::from_env();
    eprintln!(
        "[bybit_mcp] starting stdio MCP server (backtester={}, paper={}, live={})",
        config.backtester_url, config.paper_bot_url, config.live_bot_url
    );

    let server = McpServer::new(config)?;
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Some(line) = lines.next_line().await? {
        if let Some(resp) = server.handle_line(&line).await {
            let mut serialized = serde_json::to_string(&resp)?;
            serialized.push('\n');
            stdout.write_all(serialized.as_bytes()).await?;
            stdout.flush().await?;
        }
    }

    eprintln!("[bybit_mcp] stdin closed, shutting down");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_server() -> McpServer {
        McpServer::new(UpstreamConfig {
            backtester_url: "http://127.0.0.1:18788".to_string(),
            paper_bot_url: "http://127.0.0.1:18787".to_string(),
            live_bot_url: "http://127.0.0.1:18789".to_string(),
        })
        .expect("failed to build test McpServer")
    }

    #[tokio::test]
    async fn test_initialize() {
        let server = test_server();
        let req = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"0.1.0"}}}"#;
        let resp = server
            .handle_line(req)
            .await
            .expect("initialize must return a response");

        assert!(resp.error.is_none());
        let result = resp.result.expect("missing result");
        assert_eq!(result["protocolVersion"], PROTOCOL_VERSION);
        assert_eq!(result["serverInfo"]["name"], "bybit-btc-unified-mcp");
        assert!(result["capabilities"]["tools"].is_object());
    }

    #[tokio::test]
    async fn test_tools_list() {
        let server = test_server();
        let req = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#;
        let resp = server
            .handle_line(req)
            .await
            .expect("tools/list must return a response");

        assert!(resp.error.is_none());
        let tools = resp
            .result
            .expect("missing result")
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .expect("tools must be an array");

        let names: Vec<&str> = tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .collect();

        let expected = [
            "get_system_health",
            "get_paper_status",
            "control_paper_bot",
            "get_live_status",
            "control_live_bot",
            "get_backtest_results",
            "get_backtest_signal",
            "trigger_backtest",
            "get_jepa_playbook",
            "get_jepa_analysis",
            "get_strategy_library",
        ];
        assert_eq!(names.len(), expected.len());
        for name in expected {
            assert!(names.contains(&name), "missing tool: {name}");
        }
    }

    #[tokio::test]
    async fn test_flatten_requires_confirm_true() {
        let server = test_server();

        // Missing confirm
        let req_missing = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"control_live_bot","arguments":{"action":"flatten"}}}"#;
        let resp_missing = server
            .handle_line(req_missing)
            .await
            .expect("tools/call must return a response");
        let res_missing = resp_missing.result.expect("missing result");
        assert_eq!(res_missing["isError"], true);
        assert!(
            res_missing["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .contains("confirm")
        );

        // Explicit confirm: false
        let req_false = r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"control_live_bot","arguments":{"action":"flatten","confirm":false}}}"#;
        let resp_false = server
            .handle_line(req_false)
            .await
            .expect("tools/call must return a response");
        let res_false = resp_false.result.expect("missing result");
        assert_eq!(res_false["isError"], true);
        assert!(
            res_false["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .contains("confirm")
        );
    }

    #[tokio::test]
    async fn test_ping_and_notification() {
        let server = test_server();

        let ping = r#"{"jsonrpc":"2.0","id":5,"method":"ping"}"#;
        let resp = server
            .handle_line(ping)
            .await
            .expect("ping must return a response");
        assert!(resp.error.is_none());
        assert_eq!(resp.result, Some(json!({})));

        let notif = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        assert!(server.handle_line(notif).await.is_none());
    }

    #[tokio::test]
    async fn test_parse_error_serializes_null_id() {
        let server = test_server();
        let resp = server
            .handle_line("{not valid json")
            .await
            .expect("parse error must return a JSON-RPC error response");

        assert!(resp.result.is_none());
        let err = resp.error.as_ref().expect("expected error object");
        assert_eq!(err.code, -32700);

        let serialized = serde_json::to_value(&resp).expect("serialize response");
        assert_eq!(serialized.get("id"), Some(&Value::Null));
        assert_eq!(serialized["jsonrpc"], "2.0");
        assert_eq!(serialized["error"]["code"], -32700);
    }

    #[tokio::test]
    async fn test_notifications_without_id_return_none() {
        let server = test_server();

        let notifications = [
            r#"{"jsonrpc":"2.0","method":"initialize","params":{}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","method":"ping"}"#,
            r#"{"jsonrpc":"2.0","method":"tools/list","params":{}}"#,
            r#"{"jsonrpc":"2.0","method":"tools/call","params":{"name":"get_system_health","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","method":"unknown/method"}"#,
        ];

        for notif in notifications {
            assert!(
                server.handle_line(notif).await.is_none(),
                "expected no response for notification: {notif}"
            );
        }
    }

    #[test]
    fn test_percent_encode_query_value() {
        assert_eq!(
            percent_encode_query_value("Trending Up"),
            "Trending%20Up"
        );
        assert_eq!(
            percent_encode_query_value("a%b c&d+e#f?g=h"),
            "a%25b%20c%26d%2Be%23f%3Fg%3Dh"
        );
        assert_eq!(
            percent_encode_query_value("unreserved-_.~"),
            "unreserved-_.~"
        );
        assert_eq!(
            percent_encode_query_value("line\nbreak\u{00e9}"),
            "line%0Abreak%C3%A9"
        );
    }
}
