# Codebase Audit Checklist (`bybit-btc-unified`)

## Hard Safety Invariants
- [x] **Combined LONG + SHORT only** — verified across `standalone_backtester.rs`, `bot.rs`, `runner.rs`, `strategy_library.rs`, `jepa_playbook.rs`.
- [x] **Zero BBO** — zero `live_bbo`, WS BBO, or REST BBO usage in paper, backtest, or live execution.
- [x] **100% Deterministic Pure Math** — seeded Python trainer (`torch.manual_seed(42)`), deterministic Rust inference, zero LLM calls at runtime.
- [x] **Security & Secrets** — zero hardcoded keys/tokens, `.env` gitignored, parameterized SQL, loopback-bound HTTP servers with `Origin` validation.

---

## Domain Checklist

### 1. Order Execution, Partial Fills & State Desyncs
- [x] `crates/engine/src/bot.rs` — Hot-load any new backtester `run_id` when flat; stop `tick()` overwriting JEPA regime specialists; exempt `complementary_specialist` from `STAND_DOWN` via `has_complementary_specialist_for_regime`; clear `candle_history` on interval changes; enforce 3-candle post-exit cooldown; use shared `resolve_strategy_library_db` to avoid empty local DB shadows; log persistence errors.
- [x] `crates/engine/src/bin/live_bot.rs` — Guard against exchange-side SL/TP re-entry churn via `last_strategy_qty` (persisted across restarts via atomic writes); enforce 3-candle post-exit cooldown, JEPA fakeout gate, and `complementary_specialist` `STAND_DOWN` exemption parity with `bot.rs`; guard non-finite live wallet balance; align trend gates to last completed candle; log audit write failures.
- [x] `crates/engine/src/exits.rs` — Fix IEEE-754 `.floor()` lot quantization (`+ 1e-9` epsilon).
- [x] `crates/engine/src/alternative_grid.rs` — Compute per-entry EMA/ATR in `evaluate_direct_math_signal`; causally latch `smart_breakeven_armed` at bar close (with LONG & SHORT `SmartBreakeven` tests); cumulative `worst_adv` MAE parity.
- [x] `crates/engine/src/staged_research.rs` — Unblock `micro_mutate_params` and Stage 3 `parameter_only_refinements` on `Long`/`Short` legs.

### 2. Risk Controls, Position Sizing & Kill-Switches
- [x] `crates/engine/src/bin/live_bot.rs` — Clamp live sizing leverage to `ISOLATED_LEVERAGE` (11x); retry `apply_live_protective_stops` 3× with backoff and disarm on protective-stop failure; preserve `circuit_breaker_tripped` across ticks and include unrealized drawdown in daily loss circuit breaker; add `effective_max_daily_loss_usd > 0.0` guard post-flip.
- [x] `crates/engine/src/model.rs` — Guard `is_promotion_eligible` with `total_return_pct.is_finite()`.
- [x] `crates/engine/src/isolated_margin.rs` — Clamp isolated-margin liquidation proceeds at `0.0` (liquidation PnL parity) and unit-test Long/Short liquidation & bankruptcy boundaries and `NaN`/`Inf`/`0.0` input rejection.
- [x] `crates/engine/src/rust_jepa.rs` — Guard `evaluate_calibrated_fast_exit` against `NaN`/`Inf` inputs; mtime-based capability loader with corrupt-JSON fallback; self-mutating `max_bars_held` & `atr_scale` support.

### 3. WebSocket Drops, Rate Limits & Idempotency
- [x] `crates/data/src/bybit.rs` — Reset `consecutive_failures` after healthy WS events in `run_public_websocket_persisted` (eliminates permanent 11-reconnect lifetime death); prefer `totalWalletBalance`; key `market_events` by `kline:{tf:?}`.
- [x] `crates/data/src/cache.rs` — Add `2s` clock-skew tolerance so confirmed WS bars are never silently dropped.
- [x] `crates/engine/src/bin/paper_bot.rs` — Add 30s `tokio::time::timeout` on intracandle WS monitor reads to recover from half-open TCP drops.

### 4. Async Race Conditions, Silent Errors & Portal
- [x] `crates/engine/src/runner.rs` — Guard `ForceTick` when `bot.running == false`; log persistence errors.
- [x] `crates/engine/src/storage.rs` — Thread-safe `AtomicU64` temp filename in `atomic_write` used across shared JSON state files.
- [x] `crates/core/src/indicators/volume.rs` — `.is_finite()` guards in `vwap_by`, `vwap_bands`, and `cumulative`.
- [x] `crates/portal/src/main.rs` — Return `502 Bad Gateway` on upstream body read errors; raise `MAX_CONCURRENT_CONNECTIONS` to `128`.
- [x] `crates/portal/src/portal.html` — Fix `Number.isFinite` chart/tooltip checks, `escapeHtml(dt)`, `fmtTs`, `fmtFracPct`, `Dry-Run CumP / CumL`, and net `% PnL` exit labels.
- [x] `crates/engine/src/strategy_library.rs` — Scale `strategy_library` to 10,000 genuine combined L+S winners with pruning, continuous 5-day retesting, mutation, and optimization; add `idx_strategy_library_interval` index and batched SQLite refreshes; share `resolve_strategy_library_db` across `bot.rs` and `paper_bot.rs` (`/api/library`).
- [x] `jepa_trainer/train_neural_jepa.py` — Eliminate post-stopout bar leakage; add 6-bar purge gap for fast-exit & fakeout OOS splits; read real closed Paper/Live trade feedback from `state.sqlite3` (`paper_state` table, with JSON fallback); atomic artifact writes; cross-TF trade filter; seed `torch.manual_seed(42)`.
