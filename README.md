# Bybit BTC Unified Trading Suite

Unified monorepo combining a pure-math Rust trading engine, Apple Silicon MPS Neural JEPA + zero-latency Rust JEPA stack, multi-timeframe (`5m`/`15m`/`30m`) staged backtester, SQLite `strategy_library`, paper & live trading bots, and a unified 6-tab web dashboard portal.

## Hard Safety Invariants
- **Always Combined LONG + SHORT**: Both `LONG` and `SHORT` are always active in paper trading and backtest promotion.
- **No BBO in Paper or Backtest**: Execution strictly uses `current_price` with configured slippage (zero `live_bbo`, WS BBO, or REST BBO).
- **100% Deterministic Math**: Zero LLM calls or non-deterministic RNG in trading/backtest execution paths.
- **Fail-Closed Live Guardrails**: `live_bot` runs disarmed (dry-run) unless explicitly started with `--arm-live`, enforces daily loss limits, and honors JEPA `STAND_DOWN` / fakeout gates while always allowing reduce-only exits.

## Key Capabilities
- **Multi-Timeframe Staged Backtester (`:8788`)**: Evaluates `10,000` combined L+S candidates per timeframe (`5m`, `15m`, `30m`) every 5 minutes using 70/30 blind OOS scoring (Log-Calmar × Wilson lower-bound win rate × Bayesian shrinkage), greedy multi-entry/exit stacking (up to 8×8), hard `< 4.99%` max drawdown / zero-liquidation gates, and SQLite `strategy_library` archiving.
- **JEPA Regime, Playbook & Fast-Exit Stack**:
  - **Pure-Rust JEPA (`rust_jepa.rs`)**: Strictly causal Depth-2 Path Signatures, Lévy Area, online Welford standardization, and closed-form ridge regression.
  - **Neural JEPA Trainer (`jepa_trainer/train_neural_jepa.py`)**: Daily Apple Silicon MPS PyTorch `DeepTemporalTransformerJEPA v2` + precision-first OOS-calibrated fakeout & 2-layer MLP post-entry fast-exit heads (self-mutating `max_bars_held` & `atr_scale`, ≥75–80% OOS precision, ≤10% FPR, abstain-by-default), exported to `config/neural_jepa_capability.json` and hot-reloaded in Rust via mtime.
  - **JEPA Regime Playbook (`jepa_playbook.rs`)**: Routes live flat entries to regime-matched combined L+S specialists (`Trending Up`, `Trending Down`, `Mean-Reverting`, `Chop/Noise`), `complementary_specialist` gap-fillers, and `STAND_DOWN` protection.
- **Unified 6-Tab Portal (`:8780`)**: Live SSE candlestick streaming, interactive pan/zoom charts with active strategy indicators and net `% PnL` exit labels, JEPA playbook/regime matrix, Strategy Library browser, and Paper/Live controls.

## Workspace Architecture

| Crate | Package | Binaries | Purpose |
| :--- | :--- | :--- | :--- |
| `crates/core` | `tr-core` | — | Market types, bars, timeframes, technical indicators, Path Signatures |
| `crates/proto` | `tr-proto` | — | Wire protocol types & JSON/postcard codecs |
| `crates/data` | `tr-data` | — | Bybit v5 REST/WS client (no BBO), SQLite bar cache, `runtime_dir` |
| `crates/engine` | `tr-engine` | `standalone_backtester` (`:8788`), `paper_bot` (`:8787`), `live_bot` (`:8789`) | Common strategy engine, Rust JEPA + fast-exit inference, staged research, SQLite `strategy_library`, paper & live runners |
| `crates/portal` | `tr-portal` | `portal_server` (`:8780`) | Unified 6-tab dashboard (Overview, Backtester, JEPA & Playbook, Paper, Live, Docs) & SSE reverse-proxy |

Additional directories:
- `jepa_trainer/` — Native arm64 PyTorch MPS trainer (`train_neural_jepa.py`) + LaunchAgent daily retraining.
- `docs/` — `ARCHITECTURE_MAP.md`, `thesis_paper.pdf`, and visual assets.
- `config/` — Strategy templates, JEPA capability & calibrated fast-exit weights (`neural_jepa_capability.json`).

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
