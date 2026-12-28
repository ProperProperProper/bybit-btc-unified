use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::Utc;
use serde::Serialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const PORTAL_HTML: &str = include_str!("portal.html");
const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 128;

#[derive(Clone)]
struct Config {
    port: u16,
    backtester_url: String,
    paper_url: String,
    live_url: String,
    docs_dir: PathBuf,
}

impl Config {
    fn from_args_and_env() -> Self {
        let mut port: u16 = std::env::var("PORTAL_PORT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8780);
        let mut backtester_url = std::env::var("BACKTESTER_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8788".to_string());
        let mut paper_url =
            std::env::var("PAPER_URL").unwrap_or_else(|_| "http://127.0.0.1:8787".to_string());
        let mut live_url =
            std::env::var("LIVE_URL").unwrap_or_else(|_| "http://127.0.0.1:8789".to_string());
        let mut docs_dir =
            PathBuf::from(std::env::var("DOCS_DIR").unwrap_or_else(|_| "docs".to_string()));

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--port" => {
                    if let Some(v) = args.next()
                        && let Ok(p) = v.parse::<u16>()
                    {
                        port = p;
                    }
                }
                "--backtester-url" => {
                    if let Some(v) = args.next() {
                        backtester_url = v;
                    }
                }
                "--paper-url" => {
                    if let Some(v) = args.next() {
                        paper_url = v;
                    }
                }
                "--live-url" => {
                    if let Some(v) = args.next() {
                        live_url = v;
                    }
                }
                "--docs-dir" => {
                    if let Some(v) = args.next() {
                        docs_dir = PathBuf::from(v);
                    }
                }
                _ => {}
            }
        }

        Self {
            port,
            backtester_url: backtester_url.trim_end_matches('/').to_string(),
            paper_url: paper_url.trim_end_matches('/').to_string(),
            live_url: live_url.trim_end_matches('/').to_string(),
            docs_dir,
        }
    }
}

struct AppState {
    cfg: Config,
    client: reqwest::Client,
    health_client: reqwest::Client,
}

#[derive(Serialize)]
struct ServiceHealth {
    ok: bool,
    url: String,
    probe: String,
    status: Option<u16>,
    latency_ms: u64,
    error: Option<String>,
}

#[derive(Serialize)]
struct HealthResponse {
    timestamp: String,
    services: HealthServices,
}

#[derive(Serialize)]
struct HealthServices {
    backtester: ServiceHealth,
    paper: ServiceHealth,
    live: ServiceHealth,
}

struct HttpRequest {
    method: String,
    target: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cfg = Config::from_args_and_env();
    let bind_addr = format!("127.0.0.1:{}", cfg.port);

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()?;
    let health_client = reqwest::Client::builder()
        .timeout(Duration::from_millis(2500))
        .build()?;

    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        client,
        health_client,
    });

    let listener = TcpListener::bind(&bind_addr).await?;
    println!(
        "[tr-portal] listening on http://{} | backtester={} | paper={} | live={} | docs={}",
        bind_addr,
        cfg.backtester_url,
        cfg.paper_url,
        cfg.live_url,
        cfg.docs_dir.display()
    );

    let conn_semaphore = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CONNECTIONS));

    loop {
        let (stream, _) = match listener.accept().await {
            Ok(conn) => conn,
            Err(err) => {
                eprintln!("[tr-portal] accept error: {err}");
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let Ok(permit) = Arc::clone(&conn_semaphore).try_acquire_owned() else {
            let default_cors = allowed_cors_origin(state.cfg.port, None);
            tokio::spawn(async move {
                let mut stream = stream;
                let body = serde_json::json!({
                    "error": "service_unavailable",
                    "detail": "max concurrent connections reached"
                });
                let _ = write_response(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    "application/json",
                    body.to_string().as_bytes(),
                    &default_cors,
                )
                .await;
            });
            continue;
        };
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            let _permit = permit;
            if let Err(err) = handle_connection(stream, state).await {
                eprintln!("[tr-portal] connection error: {err}");
            }
        });
    }
}

enum ReadOutcome {
    Request(HttpRequest),
    PayloadTooLarge,
    Closed,
}

fn is_allowed_origin(port: u16, origin: &str) -> bool {
    origin == format!("http://127.0.0.1:{port}") || origin == format!("http://localhost:{port}")
}

fn allowed_cors_origin(port: u16, req_origin: Option<&str>) -> String {
    if let Some(origin) = req_origin
        && is_allowed_origin(port, origin)
    {
        return origin.to_string();
    }
    format!("http://127.0.0.1:{port}")
}

async fn handle_connection(mut stream: TcpStream, state: Arc<AppState>) -> Result<()> {
    let default_cors = allowed_cors_origin(state.cfg.port, None);
    let req = match read_http_request(&mut stream).await? {
        ReadOutcome::Request(req) => req,
        ReadOutcome::PayloadTooLarge => {
            let body = serde_json::json!({
                "error": "payload_too_large",
                "max_bytes": MAX_REQUEST_BYTES
            });
            write_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                body.to_string().as_bytes(),
                &default_cors,
            )
            .await?;
            return Ok(());
        }
        ReadOutcome::Closed => return Ok(()),
    };

    let req_origin = req.headers.get("origin").map(String::as_str);
    let cors_origin = allowed_cors_origin(state.cfg.port, req_origin);

    let (path, query) = match req.target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (req.target.as_str(), None),
    };

    if req.method == "OPTIONS" {
        write_response(&mut stream, 204, "No Content", "text/plain", &[], &cors_origin).await?;
        return Ok(());
    }

    if req.method == "POST"
        && let Some(origin) = req_origin
        && !is_allowed_origin(state.cfg.port, origin)
    {
        let body = serde_json::json!({
            "error": "forbidden_origin",
            "origin": origin
        });
        write_response(
            &mut stream,
            403,
            "Forbidden",
            "application/json",
            body.to_string().as_bytes(),
            &cors_origin,
        )
        .await?;
        return Ok(());
    }

    match (req.method.as_str(), path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                PORTAL_HTML.as_bytes(),
                &cors_origin,
            )
            .await?;
        }
        ("GET", "/api/health") => {
            let health = probe_all_services(&state).await;
            let body = serde_json::to_vec(&health)?;
            write_response(&mut stream, 200, "OK", "application/json", &body, &cors_origin).await?;
        }
        ("GET", "/api/stream") => {
            serve_sse_stream(&mut stream, &state, &cors_origin).await?;
        }
        ("GET", "/docs/index.html") => {
            serve_doc_file(
                &mut stream,
                &state.cfg.docs_dir.join("index.html"),
                "text/html; charset=utf-8",
                &cors_origin,
            )
            .await?;
        }
        ("GET", "/docs/thesis_paper.pdf") => {
            serve_doc_file(
                &mut stream,
                &state.cfg.docs_dir.join("thesis_paper.pdf"),
                "application/pdf",
                &cors_origin,
            )
            .await?;
        }
        ("GET", "/docs/ARCHITECTURE_MAP.md") => {
            serve_doc_file(
                &mut stream,
                &state.cfg.docs_dir.join("ARCHITECTURE_MAP.md"),
                "text/markdown; charset=utf-8",
                &cors_origin,
            )
            .await?;
        }
        ("GET" | "POST", p) if p == "/api/backtester" || p.starts_with("/api/backtester/") => {
            let suffix = p.strip_prefix("/api/backtester").unwrap_or("");
            proxy_request(
                &mut stream,
                &state.client,
                &state.cfg.backtester_url,
                suffix,
                query,
                &req,
                &cors_origin,
            )
            .await?;
        }
        ("GET" | "POST", p) if p == "/api/paper" || p.starts_with("/api/paper/") => {
            let suffix = p.strip_prefix("/api/paper").unwrap_or("");
            proxy_request(
                &mut stream,
                &state.client,
                &state.cfg.paper_url,
                suffix,
                query,
                &req,
                &cors_origin,
            )
            .await?;
        }
        ("GET" | "POST", p) if p == "/api/live" || p.starts_with("/api/live/") => {
            let suffix = p.strip_prefix("/api/live").unwrap_or("");
            proxy_request(
                &mut stream,
                &state.client,
                &state.cfg.live_url,
                suffix,
                query,
                &req,
                &cors_origin,
            )
            .await?;
        }
        _ => {
            let body = serde_json::json!({
                "error": "not_found",
                "method": req.method,
                "path": path
            });
            write_response(
                &mut stream,
                404,
                "Not Found",
                "application/json",
                body.to_string().as_bytes(),
                &cors_origin,
            )
            .await?;
        }
    }

    Ok(())
}

async fn read_http_request(stream: &mut TcpStream) -> Result<ReadOutcome> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let read_timeout = Duration::from_secs(10);

    let header_end = loop {
        let n = match tokio::time::timeout(read_timeout, stream.read(&mut chunk)).await {
            Ok(res) => res?,
            Err(_) => return Ok(ReadOutcome::Closed),
        };
        if n == 0 {
            if buf.is_empty() {
                return Ok(ReadOutcome::Closed);
            }
            break None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_header_end(&buf) {
            break Some(pos);
        }
        if buf.len() > MAX_REQUEST_BYTES {
            return Ok(ReadOutcome::PayloadTooLarge);
        }
    };

    let Some(header_end) = header_end else {
        return Ok(ReadOutcome::Closed);
    };

    if header_end > MAX_REQUEST_BYTES {
        return Ok(ReadOutcome::PayloadTooLarge);
    }

    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.split("\r\n");
    let Some(request_line) = lines.next() else {
        return Ok(ReadOutcome::Closed);
    };
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_uppercase();
    let target = parts.next().unwrap_or("/").to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_length: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    if content_length > MAX_REQUEST_BYTES {
        return Ok(ReadOutcome::PayloadTooLarge);
    }

    let body_start = header_end + 4;
    let mut body = if buf.len() > body_start {
        buf[body_start..].to_vec()
    } else {
        Vec::new()
    };

    while body.len() < content_length {
        let to_read = (content_length - body.len()).min(chunk.len());
        let n = match tokio::time::timeout(read_timeout, stream.read(&mut chunk[..to_read])).await {
            Ok(res) => res?,
            Err(_) => return Ok(ReadOutcome::Closed),
        };
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_length);

    Ok(ReadOutcome::Request(HttpRequest {
        method,
        target,
        headers,
        body,
    }))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

async fn probe_all_services(state: &AppState) -> HealthResponse {
    let (backtester, paper, live) = tokio::join!(
        probe_service(&state.health_client, &state.cfg.backtester_url, "/status"),
        probe_service(&state.health_client, &state.cfg.paper_url, "/api/status"),
        probe_service(&state.health_client, &state.cfg.live_url, "/api/status"),
    );

    HealthResponse {
        timestamp: Utc::now().to_rfc3339(),
        services: HealthServices {
            backtester,
            paper,
            live,
        },
    }
}

async fn probe_service(client: &reqwest::Client, base_url: &str, probe_path: &str) -> ServiceHealth {
    let full = format!("{base_url}{probe_path}");
    let start = Instant::now();
    match client.get(&full).send().await {
        Ok(resp) => {
            let status = resp.status().as_u16();
            ServiceHealth {
                ok: resp.status().is_success(),
                url: base_url.to_string(),
                probe: full,
                status: Some(status),
                latency_ms: start.elapsed().as_millis() as u64,
                error: if resp.status().is_success() {
                    None
                } else {
                    Some(format!("HTTP {status}"))
                },
            }
        }
        Err(err) => ServiceHealth {
            ok: false,
            url: base_url.to_string(),
            probe: full,
            status: None,
            latency_ms: start.elapsed().as_millis() as u64,
            error: Some(err.to_string()),
        },
    }
}

async fn proxy_request(
    stream: &mut TcpStream,
    client: &reqwest::Client,
    upstream_base: &str,
    suffix: &str,
    query: Option<&str>,
    req: &HttpRequest,
    cors_origin: &str,
) -> Result<()> {
    let path_part = if suffix.is_empty() { "/" } else { suffix };
    let target_url = match query {
        Some(q) if !q.is_empty() => format!("{upstream_base}{path_part}?{q}"),
        _ => format!("{upstream_base}{path_part}"),
    };

    let mut builder = match req.method.as_str() {
        "POST" => client.post(&target_url),
        _ => client.get(&target_url),
    };

    if let Some(ct) = req.headers.get("content-type") {
        builder = builder.header("content-type", ct);
    }
    if !req.body.is_empty() {
        builder = builder.body(req.body.clone());
    }

    match builder.send().await {
        Ok(resp) => {
            let status = resp.status();
            let code = status.as_u16();
            let reason = status.canonical_reason().unwrap_or("OK");
            let content_type = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let bytes = match resp.bytes().await {
                Ok(b) => b,
                Err(err) => {
                    let body = serde_json::json!({
                        "error": "upstream_body_read_failed",
                        "detail": err.to_string(),
                    })
                    .to_string();
                    return write_response(
                        stream,
                        502,
                        "Bad Gateway",
                        "application/json",
                        body.as_bytes(),
                        cors_origin,
                    )
                    .await;
                }
            };
            write_response(stream, code, reason, &content_type, &bytes, cors_origin).await?;
        }
        Err(err) => {
            let payload = serde_json::json!({
                "error": "upstream_unreachable",
                "upstream": target_url,
                "detail": err.to_string()
            });
            write_response(
                stream,
                502,
                "Bad Gateway",
                "application/json",
                payload.to_string().as_bytes(),
                cors_origin,
            )
            .await?;
        }
    }

    Ok(())
}

async fn serve_doc_file(
    stream: &mut TcpStream,
    path: &PathBuf,
    content_type: &str,
    cors_origin: &str,
) -> Result<()> {
    let p = path.clone();
    let read_res = tokio::task::spawn_blocking(move || std::fs::read(&p)).await?;
    match read_res {
        Ok(bytes) => {
            write_response(stream, 200, "OK", content_type, &bytes, cors_origin).await?;
        }
        Err(err) => {
            let payload = serde_json::json!({
                "error": "doc_not_found",
                "path": path.display().to_string(),
                "detail": err.to_string()
            });
            write_response(
                stream,
                404,
                "Not Found",
                "application/json",
                payload.to_string().as_bytes(),
                cors_origin,
            )
            .await?;
        }
    }
    Ok(())
}

async fn serve_sse_stream(
    stream: &mut TcpStream,
    state: &Arc<AppState>,
    cors_origin: &str,
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         Connection: keep-alive\r\n\
         Access-Control-Allow-Origin: {cors_origin}\r\n\r\n"
    );
    tokio::time::timeout(Duration::from_secs(5), stream.write_all(header.as_bytes())).await??;
    tokio::time::timeout(Duration::from_secs(5), stream.flush()).await??;

    let mut interval = tokio::time::interval(Duration::from_secs(2));
    let mut last_paper_ts: i64 = 0;
    let mut last_paper_close: f64 = 0.0;
    loop {
        interval.tick().await;
        let url = format!("{}/api/status", state.cfg.paper_url);
        let payload = match state.client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                resp.json::<serde_json::Value>().await.ok().and_then(|v| {
                    let last = v.get("chart_candles")?.as_array()?.last()?.clone();
                    let ts = last.get("ts").and_then(|x| x.as_i64()).unwrap_or(0);
                    let close = last.get("close").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    let mark = v.get("mark_price").and_then(|x| x.as_f64());
                    if ts != last_paper_ts || (close - last_paper_close).abs() > 1e-6 {
                        last_paper_ts = ts;
                        last_paper_close = close;
                        Some(serde_json::json!({
                            "candle": last,
                            "mark_price": mark,
                        }))
                    } else {
                        None
                    }
                })
            }
            _ => None,
        };
        let chunk = if let Some(data) = payload {
            format!("event: candle\ndata: {data}\n\n")
        } else {
            ": keepalive\n\n".to_string()
        };
        let write_ok = matches!(
            tokio::time::timeout(Duration::from_secs(5), stream.write_all(chunk.as_bytes())).await,
            Ok(Ok(()))
        );
        let flush_ok = write_ok
            && matches!(
                tokio::time::timeout(Duration::from_secs(5), stream.flush()).await,
                Ok(Ok(()))
            );
        if !flush_ok {
            break;
        }
    }
    Ok(())
}

async fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    cors_origin: &str,
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: {cors_origin}\r\n\
         Vary: Origin\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let write_timeout = Duration::from_secs(10);
    tokio::time::timeout(write_timeout, async {
        stream.write_all(header.as_bytes()).await?;
        if !body.is_empty() {
            stream.write_all(body).await?;
        }
        stream.flush().await?;
        Ok::<(), std::io::Error>(())
    })
    .await
    .map_err(|_| anyhow::anyhow!("write_response timed out"))??;
    Ok(())
}
