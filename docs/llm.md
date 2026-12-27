# My JEPA Trader — LLM & Agent Reference (`bybit-btc-unified`)

- **Repository:** https://github.com/ProperProperProper/bybit-btc-unified
- **Documentation Site:** https://properproperproper.github.io/bybit-btc-unified/
- **License:** MIT OR Apache-2.0
- **Stack:** Rust (2024 edition) workspace + Python 3 / PyTorch (Apple Silicon MPS) + SQLite

## Four Hard Safety Invariants (Enforced in Code)
1. **Always Combined LONG + SHORT:** Both `LONG` and `SHORT` are always active in backtesting, paper trading, and live execution. Never single-direction.
2. **Zero BBO Dependency:** Execution pricing strictly uses `current_price` + configured slippage (e.g., 5 bps). Zero `live_bbo`, WebSocket BBO, or REST BBO gating.
3. **100% Deterministic Math:** Seeded PyTorch training (`torch.manual_seed(42)`), deterministic Rust inference, zero LLM calls or non-deterministic RNG in trading/backtest execution paths.
4. **Fail-Closed & Abstain-by-Default:** `live_bot` starts disarmed (dry-run) unless `--arm-live` is explicitly passed; enforces a 20% daily loss circuit breaker; ML fakeout & fast-exit gates abstain unless blind 30% OOS precision (`>= 75–80%`) and FPR (`<= 10%`) thresholds are met; reduce-only exits are always permitted.

## Services & Ports
- `standalone_backtester` (`127.0.0.1:8788`) — 5-minute staged search across `5m`/`15m`/`30m` (10,000 combined L+S combos per timeframe), 8×8 greedy stacking, 70/30 blind OOS (`Log-Calmar × Wilson Lower-Bound WR × Bayesian Shrinkage`), `< 4.99%` max DD & zero-liquidation gates, SQLite `strategy_library`.
- `paper_bot` (`127.0.0.1:8787`) — Continuous combined L+S paper trader with 1-candle hot-loading from `:8788` and disk-mtime hot-reloading of JEPA weights & playbooks.
- `live_bot` (`127.0.0.1:8789`) — Fail-closed Bybit v5 live runner (`--arm-live` required), exchange-side SL/TP, daily loss breaker, `live_audit.jsonl`.
- `portal_server` (`127.0.0.1:8780`) — Unified web dashboard & SSE reverse-proxy (`/api/health`, `/api/stream`, `/docs/index.html`, `/docs/thesis_paper.pdf`, `/docs/ARCHITECTURE_MAP.md`).
- `jepa_trainer/train_neural_jepa.py` — Daily Apple Silicon MPS trainer (`DeepTemporalTransformerJEPA v2` + OOS-calibrated Fakeout & 2-layer MLP Fast-Exit heads) exporting `config/neural_jepa_capability.json`.

## Setup
See [SETUP_MAC_SILICON.md](https://github.com/ProperProperProper/bybit-btc-unified/blob/main/SETUP_MAC_SILICON.md) for the complete Apple Silicon macOS + `LaunchAgents` installation guide.
