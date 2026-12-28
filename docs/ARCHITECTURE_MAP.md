# Bybit BTC Unified Architecture Map

```
                         +---------------------------------------------------+
                         |       UNIFIED 6-TAB SSE PORTAL (:8780)            |
                         |   tr-portal (portal_server)                       |
                         |   Overview | Backtester | JEPA | Paper | Live | Docs
                         |   Live SSE /api/stream + Reverse-Proxy Aggregator |
                         +---------+---------------+---------------+---------+
                                   |               |               |
          +------------------------+               |               +------------------------+
          v                                        v                                        v
+---------------------------+        +---------------------------+        +---------------------------+
| BACKTESTER (:8788)        |        | PAPER BOT (:8787)         |        | LIVE BOT (:8789)          |
| standalone_backtester     |        | paper_bot                 |        | live_bot                  |
|                           |        |                           |        |                           |
| - 5m / 15m / 30m Staged   |        | - Combined L+S Only       |        | - Disarmed (dry-run) by   |
|   Search (10k combos/TF)  |        |   (PaperDirectionMode::   |        |   default (--arm-live)    |
| - 8x8 Multi-Entry/Exit    |        |   Both, never single-dir) |        | - 95% alloc, 11x leverage |
|   Stacking + Blind 70/30  |        | - Zero BBO: current_price |        | - 20% daily loss breaker  |
|   OOS (Log-Calmar*Wilson) |        |   + 5 bps slippage        |        | - Exchange-side SL/TP     |
| - Hard <4.99% DD & Zero   |        | - 1-candle hot-load from  |        | - 3-candle post-exit      |
|   Liquidation Gates       |        |   :8788 (/results,/signal)|        |   cooldown & reduce-only  |
|                           |        | - 3-candle post-exit      |        |   exits always permitted  |
|                           |        |   cooldown                |        |                           |
+-------------+-------------+        +-------------+-------------+        +-------------+-------------+
              |                                    |                                    |
              +------------------+-----------------+------------------+-----------------+
                                 |                                    |
                                 v                                    v
              +------------------------------------+  +------------------------------------+
              | SHARED RUNTIME DATA (Disk/SQLite)  |  | APPLE SILICON MPS JEPA STACK       |
              | ~/Library/Application Support/     |  |                                    |
              |   Bybit BTC Strategy Lab/          |  | 1. Pure-Rust JEPA (rust_jepa.rs)   |
              |                                    |  |    Causal Depth-2 Path Signatures  |
              | - bars.sqlite3                     |  |    + Levy Area + Ridge Regression  |
              |   * OHLCV candles (5m/15m/30m)     |  |                                    |
              |   * strategy_library (10k archive) |  | 2. Neural JEPA (train_neural_jepa) |
              | - jepa_regime_playbook.json        |  |    90m MPS LaunchAgent (5400s)     |
              |   (disk mtime hot-reloaded by bots)|  |    DeepTemporalTransformerJEPA v2  |
              | - neural_jepa_capability.json      |  |    + OOS-Calibrated Fakeout &      |
              |   (disk mtime hot-reloaded by Rust)|  |    2-Layer MLP Fast-Exit Heads     |
              | - backtester_state.json            |  |    (self-mutating horizon/ATR,     |
              | - state.sqlite3 / live_audit.jsonl |  |     state.sqlite3 trade feedback)  |
              +------------------------------------+  +------------------------------------+
```

## Hard Invariants (Enforced in Code)
1. **Always Combined LONG + SHORT**: Both `LONG` and `SHORT` are always active in paper trading and backtester promotion.
2. **Zero BBO**: Never use `live_bbo`, WS BBO, or REST BBO in paper, backtest, or live strategy execution; always use `current_price` + configured slippage.
3. **100% Deterministic Math**: Seeded training (`torch.manual_seed(42)`), deterministic Rust inference, zero LLM calls or non-deterministic RNG in execution paths.
4. **Precision-First JEPA Fast-Exit & Fakeout Gates**: Calibrated on blind 30% OOS splits (FPR <= 10%, precision >= 75-80%, abstain by default) and applied identically in both backtester replay (`alternative_grid.rs`) and Paper/Live execution (`bot.rs`).
