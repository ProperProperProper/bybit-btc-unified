# Bybit BTC Strategy Lab — Architecture Map

```text
                   Bybit v5 (BTCUSDT 5m / 15m / 30m Candles)
                                       ┃
                                       ▼
           ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
           ┃  1. Backtester / Strategy Finder (:8788)              ┃
           ┃  ▪ Multi-TF (5m / 15m / 30m) per-interval selection   ┃
           ┃  ▪ Winner: Log-Calmar × Wilson LB WR × n/(n+10)       ┃
           ┃  ▪ Only promotes combined LONG + SHORT (No BBO)       ┃
           ┃  ▪ Weak-Candle Conviction & Climax/Exhaustion Gates   ┃
           ┃  ▪ JEPA Regime Playbook & 4×4 Markov Engine (/playbook)┃
           ┃  ▪ DeepTemporalTransformerJEPA v2 (6L-192d-6H, M4 MPS)┃
           ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                       ┃
              Hot-loads /results, /signal, /playbook (when flat,
                      strictly improved combined score)
                        ┏━━━━━━━━━━━━━━┻━━━━━━━━━━━━━━┓
                        ▼                             ▼
         ┏━━━━━━━━━━━━━━━━━━━━━━━━━━┓   ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
         ┃  2. Paper Trader (:8787) ┃   ┃  3. Live Trader (:8789)         ┃
         ┃  ▪ Same Rust math engine ┃   ┃  ▪ Same Rust math engine        ┃
         ┃  ▪ No-BBO current_price  ┃   ┃  ▪ Dry-run unless --arm-live    ┃
         ┃  ▪ Isolated-margin sim   ┃   ┃  ▪ 95% uncapped allocation      ┃
         ┃  ▪ Live chart + ROE %    ┃   ┃  ▪ Dynamic 20% daily breaker    ┃
         ┗━━━━━━━━━━━━━━━━━━━━━━━━━━┛   ┃  ▪ Account leverage + JSONL     ┃
                                        ┗━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┛
                                                         ┃ Market orders
                                                         ┃ (reduceOnly exits)
                                                         ▼
                                                  Bybit v5 Mainnet
                                                (BTCUSDT Linear Perp)
```
