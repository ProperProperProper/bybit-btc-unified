# Bybit BTC Unified Trading Suite

Unified private monorepo combining the common Rust trading engine, JEPA regime/playbook stack, multi-timeframe backtester, paper & live trading bots, a 6-tab web dashboard portal, and a native Rust MCP server.

## Hard Safety Invariants
- **Always Combined LONG + SHORT**: Both `LONG` and `SHORT` are always active in paper trading and backtesting.
- **No BBO in Paper or Backtest**: Paper and backtest execution strictly use `current_price` (never `live_bbo`, WS BBO, or REST BBO).
- **Fail-Closed Live Guardrails**: `live_bot` requires explicit `--arm-live`, enforces daily loss limits, and honors JEPA `STAND_DOWN` gates.

## Workspace Architecture

| Crate | Package | Binaries | Purpose |
| :--- | :--- | :--- | :--- |
| `crates/core` | `tr-core` | — | Market types, bars, timeframes, technical indicators |
| `crates/proto` | `tr-proto` | — | Wire protocol types & JSON/postcard codecs |
| `crates/data` | `tr-data` | — | Bybit v5 REST/WS client, SQLite bar cache, `runtime_dir` |
| `crates/engine` | `tr-engine` | `standalone_backtester` (`:8788`), `paper_bot` (`:8787`), `live_bot` (`:8789`) | Deduplicated common strategy engine, JEPA (`rust_jepa`, `jepa_analyzer`, `jepa_playbook`, `jepa_regime`), staged research, paper & live runners |
| `crates/portal` | `tr-portal` | `portal_server` (`:8780`) | Unified 6-tab dashboard (Overview, Backtester, JEPA & Playbook, Paper, Live, Docs) & reverse-proxy API aggregator |
| `crates/mcp` | `tr-mcp` | `bybit_mcp` | Native Rust stdio JSON-RPC 2.0 MCP server for AI agents |

Additional directories:
- `jepa_trainer/` — PyTorch `DeepTemporalTransformerJEPA` v2 trainer (`train_neural_jepa.py`).
- `docs/` — `ARCHITECTURE_MAP.md`, `thesis_paper.pdf`, and visual assets.
- `config/` — Strategy templates, JEPA playbook & capability metadata.

## Quick Start

```bash
# Build all workspace binaries in release mode
cargo build --release --workspace

# Run the unified 6-tab dashboard portal (proxies :8788, :8787, :8789)
./target/release/portal_server --port 8780

# Run individual services
./target/release/standalone_backtester
./target/release/paper_bot --tick-secs 60 --port 8787
./target/release/live_bot --tick-secs 60 --port 8789 --arm-live
```

## MCP Server (`bybit_mcp`)

See [mcp_config.example.json](mcp_config.example.json) to register `bybit_mcp` with any MCP-compatible client. Available tools:
- `get_system_health`
- `get_paper_status`, `control_paper_bot`
- `get_live_status`, `control_live_bot` (`flatten` requires `confirm: true`)
- `get_backtest_results`, `get_backtest_signal`, `trigger_backtest`
- `get_jepa_playbook`, `get_jepa_analysis`
