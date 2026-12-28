# My JEPA Trader

*Building a Deterministic, Regime-Aware Crypto Trading Engine with Joint-Embedding Predictive Architectures*

---

## License & Risk Disclaimer

Licensed under MIT OR Apache-2.0 (see `LICENSE`).

**Risk Disclaimer:** This repo and README are written strictly for educational and software engineering purposes. Nothing in this repo constitutes financial, investment, legal, or tax advice. Cryptocurrency derivatives and leveraged futures trading carry a high level of risk and may result in the rapid loss of your entire capital. Past performance—whether in backtests, out-of-sample simulations, or paper trading—is not indicative of future results. You are solely responsible for any trading decisions, system deployments, or capital risked using the concepts described herein.

---

## Preface

### Why This Architecture?

If you have spent any time building automated crypto trading bots, you have probably experienced the same painful cycle:

1. You discover a promising combination of indicators or train a machine learning model on historical Bitcoin candles.
2. The backtest equity curve climbs smoothly from the bottom left to the top right.
3. You deploy the bot to live markets—and within two weeks, it bleeds capital.

When you investigate *why* it failed, the culprit is rarely a syntax error. It is almost always an **architectural flaw**:

- The strategy was only tested in one direction (long-only during a bull run) and collapsed the moment the regime shifted.
- The backtest assumed clean fills, while the live bot gated entries on noisy Best Bid/Offer (BBO) order-book ticks that behaved nothing like the simulation.
- A machine learning model trained to predict raw future prices overfit to market noise and fired low-precision signals during choppy sideways sessions.
- The execution engine lacked hard, code-enforced guardrails—so a bad afternoon turned into a catastrophic drawdown.

This repo was built to break that cycle. It documents the architecture, mathematics, and hard-won engineering lessons behind **JEPA Trader**—a production-grade, deterministic crypto trading suite built in Rust and PyTorch.

### Who This Repo Is For

This repo is written for **intermediate algorithmic traders and quantitative builders**. You do not need a PhD in stochastic calculus or deep learning, nor do you need to be a senior Rust compiler engineer. You *do* need:

- Familiarity with OHLCV candlestick data, basic technical indicators, and backtesting concepts.
- Working comfort reading clean, annotated Python and Rust code excerpts.
- A willingness to treat trading as an **engineering and risk-management discipline** rather than a search for a "secret indicator."

### How This README Is Structured

Inspired by the practical, battle-tested tradition of quantitative trading literature, every chapter follows a consistent structure:

1. **The Failure Mode:** The real-world mistake that costs traders money.
2. **The Core Concept:** Plain-language mathematical and architectural intuition.
3. **Production Architecture:** How the concept is implemented in JEPA Trader, complete with diagrams and selective code highlights.
4. **Trade-Offs & Pitfalls:** An honest accounting of what can still go wrong.
5. **Builder's Checklist & Review Questions:** Concrete rules you can immediately apply to your own trading engine.

By the end of this README, you will not just understand *what* a Joint-Embedding Predictive Architecture (JEPA) is—you will know how to build a complete, fail-closed, regime-aware trading system around it.

---

# Chapter 1: Why JEPA for Algorithmic Trading?

> *"The goal of a quantitative trading system is not to predict tomorrow's exact price. It is to recognize the current structural state of the market, estimate whether your edge is active, and refuse to trade when it is not."*

---

## 1.1 The Failure Mode: Why Price-Forecasting Models Break in Live Markets

Most algorithmic traders who adopt machine learning make the same first mistake: they frame trading as a **direct price-forecasting problem**.

They feed a neural network—an LSTM, a Temporal Convolutional Network, a Transformer, or a gradient-boosted tree—the last 64 candlesticks of Bitcoin and ask it to predict the exact closing price, or the exact log-return, five bars from now. On historical training data, the loss curve drops smoothly. On a naive random train/test split, the equity curve looks like a 45-degree escalator. The trader wires the model's predictions into a live bot, allocates leveraged capital, and waits for the compounding to begin.

Then live markets arrive, and the model quietly bleeds out.

Financial time series have a notoriously low signal-to-noise ratio. Unlike images of cats or sentences in English, price movements are non-stationary, adversarial, and dominated by random liquidity shocks, stop-hunts, and macro headlines. When you force a generative or regression model to predict raw future prices under a standard loss function like Mean Squared Error (MSE), three structural pathologies immediately emerge:

1. **It wastes capacity modeling unrepeatable noise.** To minimize MSE on raw returns, the model must devote most of its parameters to memorizing idiosyncratic wicks, funding-window jitter, and microstructure noise that will never repeat in the same sequence.
2. **It collapses toward the conditional mean.** Under high uncertainty, the mathematically optimal MSE prediction is the expected value—which, in short-horizon crypto returns, is very close to zero. The model produces timid, lagging scalar predictions that hover near zero during the exact moments a regime shift is underway, and only react *after* the move has already happened.
3. **It destroys the distinction between *structure* and *direction*.** A market can be in a high-conviction trend, a volatility expansion, a mean-reverting range, or an untradeable chop. Raw price-target regression blurs all four distinct structural states into a single noisy scalar (`+0.08%` vs. `-0.04%`), stripping away the context that tells a risk engine whether a signal is trustworthy.

In short: **predicting raw future prices is the wrong objective function for a trading engine.**

---

## 1.2 Failure Autopsy: The "64-Bar LSTM" Blowup

To see how this fails in practice, walk through a composite post-mortem of a classic retail ML bot—call it `PriceBot-v1`—deployed on BTCUSDT 15-minute perpetuals with 10x leverage.

### The Setup
- **Model:** A 3-layer LSTM taking 64 bars of OHLCV + RSI + MACD and outputting $\hat{r}_{t+3}$, the predicted 3-bar forward return.
- **Training Loss:** Standard MSE: $\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} (\hat{r}_i - r_i)^2$.
- **Execution Rule:** Go `LONG` if $\hat{r}_{t+3} > +0.0015$ (+15 bps); go `SHORT` if $\hat{r}_{t+3} < -0.0015$ (-15 bps).

### What Happened Over 72 Hours of Chop
Bitcoin enters a tight $900 range around $94,000 following a macro announcement. Volatility compresses, wicks sweep both sides of the range, and there is no directional follow-through.

1. **Hour 4:** A 15-minute candle prints a +45 bps green wick on a minor liquidation sweep. The LSTM—trained during a trending bull month—maps that momentum burst to $\hat{r}_{t+3} = +0.0022$. `PriceBot-v1` opens a 10x `LONG` at $94,420.
2. **Hour 5:** The wick mean-reverts immediately. Price drops to $94,050. `PriceBot-v1` stops out for `-39 bps` price loss plus `10 bps` round-trip slippage and `11 bps` taker fees = **`-60 bps` notional**, or **`-6.0%` of equity at 10x leverage**.
3. **Hour 6–48:** Because the LSTM has no concept of *structural regime* or *prediction uncertainty*, it keeps reacting to every +30 bps wick as if it were the start of a trend. It takes 11 whipsaw trades in 48 hours. Even with a 35% win rate on tiny scalps, the friction and stop-outs compound into a **-28% account drawdown**.
4. **Hour 52:** The real breakout finally occurs. Because the trader panicked and lowered the confidence threshold—or worse, retrained the LSTM on the last 48 hours of chop—the model now predicts near-zero returns (`+0.0004`) and completely misses the +4.2% trend expansion.

**Root Cause:** `PriceBot-v1` had no mechanism to ask: *"Is the current market structurally predictable, or am I staring at noise?"* It was forced to output a directional price guess on every single bar.

---

## 1.3 Worked Numerical Example: MSE Regression vs. Latent-Space JEPA

Let us make the mathematical difference concrete with a small, exact numerical comparison.

Suppose Bitcoin is trading at **$95,000** on the 15-minute timeframe, and we observe two very different market regimes across 4 consecutive evaluation bars:

- **Regime A (`TREND_UP`):** Clean, persistent upward drift with high directional efficiency. The true 3-bar forward returns are:
  $$r_A = [+0.40\%, \; +0.35\%, \; +0.45\%, \; +0.30\%]$$
- **Regime B (`CHOP_NOISE`):** Violent two-way whipsaw around a flat mean. The true 3-bar forward returns are:
  $$r_B = [+0.50\%, \; -0.55\%, \; +0.48\%, \; -0.52\%]$$

### How an MSE Price-Forecasting Model Behaves
Suppose a regression model outputs a conservative prediction of $+0.05\%$ on every bar in Regime B because the conditional expectation of chop is near zero ($\mathbb{E}[r_B] \approx -0.0225\%$). Let us compute its MSE in Regime B:

$$\text{MSE}_B = \frac{(0.05 - 0.50)^2 + (0.05 - (-0.55))^2 + (0.05 - 0.48)^2 + (0.05 - (-0.52))^2}{4}$$
$$\text{MSE}_B = \frac{0.2025 + 0.3600 + 0.1849 + 0.3249}{4} = \frac{1.0723}{4} = 0.2681 \text{ (\%}^2\text{)}$$

Now suppose a slightly overfit model chases the previous bar's sign in Regime B and predicts $[+0.25\%, +0.25\%, -0.25\%, +0.25\%]$. Its MSE explodes even higher, yet in live trading **both models fail**:
- The timid model predicts near-zero everywhere and misses Regime A's trend unless its threshold is set dangerously low.
- The reactive model chases Regime B's wicks and gets shredded by round-trip friction (`~21 bps` in fees + slippage per trade).

### How a JEPA Engine Behaves on the Exact Same Bars
Instead of predicting raw return $r_{t+3}$, a Joint-Embedding Predictive Architecture maps the price-volume trajectory into a normalized **8-dimensional structural state vector** $z_t \in \mathbb{R}^8$ (Path Signatures, Lévy Area, efficiency ratio, realized volatility—covered in detail in Chapter 5) and predicts the *next latent state* $\hat{z}_{t+1} = W z_t$.

Look at what happens to the **latent prediction error** $e_t = \|\hat{z}_{t+1} - z_{t+1}\|_2$ and **directional efficiency**:

| Metric | Regime A (`TREND_UP`) | Regime B (`CHOP_NOISE`) | Action Taken by Engine |
| :--- | :--- | :--- | :--- |
| **Raw Return Variance** | Low (`0.0031 %²`) | High (`0.267 %²`) | Ignored by raw price guessers |
| **Latent Prediction Error ($e_t$)** | `0.38` (Low, stable) | `1.64` (High, > `1.25` anomaly floor) | `anomaly_alert = true` in Regime B |
| **Efficiency Ratio** | `0.82` (Clean path) | `0.11` (Whipsaw) | Routes Regime A to Trend Specialist |
| **Calibrated Fakeout Gate** | `prob = 0.14` (Pass) | `prob = 0.87` (Veto) | Blocks Regime B entries; `STAND_DOWN` |

Notice the shift in objective:
- In **Regime A**, JEPA recognizes that the *structure* is coherent (`e_t = 0.38`, efficiency `0.82`). It does not need to guess whether the next 3 bars will return `+0.35%` or `+0.42%`. It simply authorizes the appropriate combined `LONG + SHORT` trend specialist from the playbook.
- In **Regime B**, JEPA detects that the latent trajectory is incoherent (`e_t = 1.64 > 1.25`), flags `anomaly_alert = true`, and lets the calibrated Fakeout Gate veto low-quality entries. **Zero whipsaw trades are taken.**

---

## 1.4 The Core Concept: Joint-Embedding Predictive Architectures (JEPA)

In self-supervised learning, Yann LeCun popularized the **Joint-Embedding Predictive Architecture (JEPA)** as a principled alternative to generative models. The core insight is deceptively simple:

> Instead of predicting raw future observations in input space (every pixel of the next video frame, or every tick of the next candle), **encode both the context and the target into an abstract latent representation space, and predict the future *representation* from the current *representation*.**

```text
  Traditional Generative / Price-Forecasting Model:
  +-------------------+      +-------------+      +----------------------+
  | Past OHLCV Bars   | ---> |   Model     | ---> | Predicted Next Price |
  | (High Noise)      |      |             |      | (Fits Noise / Fails) |
  +-------------------+      +-------------+      +----------------------+

  Joint-Embedding Predictive Architecture (JEPA):
  +-------------------+      +-----------------+      +--------------------+
  | Past Context (x)  | ---> | Context Encoder | ---> | Context Embedding  |
  +-------------------+      +-----------------+      +---------+----------+
                                                                |
                                                        [ Latent Predictor ]
                                                                |
                                                                v
  +-------------------+      +-----------------+      +--------------------+
  | Future Target (y) | ---> | Target Encoder  | ---> | Target Embedding   |
  +-------------------+      +-----------------+      +--------------------+
                                                       (Compare in Latent
                                                        Space — Discard Noise)
```

### Why This Maps Naturally to Financial Markets

When applied to Bitcoin linear perpetual futures (`5m`, `15m`, and `30m` bars), JEPA solves three structural problems simultaneously:

1. **Noise Invariance:** By predicting in latent space rather than raw price space, the encoder learns to discard unpredictable tick-level jitter and retain *structural geometry*—trend persistence, volatility compression, lead-lag rotational momentum (Lévy Area), and regime transitions.
2. **Regime Awareness:** Latent embeddings naturally cluster into actionable market states: `TREND_UP`, `TREND_DOWN`, `VOL_EXPANSION`, and `CHOP_NOISE`. Instead of asking *"Will BTC be $142 higher in 15 minutes?"*, the engine asks: *"What structural regime are we in, how coherent is it, and which combined LONG + SHORT specialist belongs here?"*
3. **Precision-First Gating:** Once you have a clean latent representation of market state, you can attach lightweight, out-of-sample calibrated heads—such as a **Fakeout Gate** (blocking low-quality entries) and a **Post-Entry Fast-Exit Head** (cutting deteriorating trades early)—that **abstain by default** unless statistical precision is proven on blind out-of-sample data.

---

## 1.5 Why LLMs Do Not Belong in the Live Execution Path

Before we dive into the codebase, let us address a common modern temptation: putting a Large Language Model (LLM) in the live trading loop.

In JEPA Trader, there are **zero LLM calls** and **zero non-deterministic random number generators** anywhere in the trading or backtesting execution paths. There are four hard engineering reasons for this rule:

1. **Determinism & Replayability:** If a live trade loses money at 03:14 UTC, you must be able to replay the exact same historical bars through your engine and reproduce the exact same decision bit-for-bit. LLMs are stochastic, opaque, and sensitive to prompt formatting and model-version drift; deterministic math is 100% auditable.
2. **Latency & Availability:** Live execution cannot depend on third-party API rate limits, network jitter, cloud outages, or 2-second token generation latencies. A Rust forward pass takes microseconds on local silicon.
3. **Statistical Calibration:** You cannot run a 10,000-candidate multi-timeframe backtest over months of historical candles—or calibrate a 30% blind out-of-sample Fakeout Gate—if every bar requires an LLM prompt.
4. **Domain Fit:** LLMs are trained on discrete human language tokens, not on continuous, non-stationary financial time series.

Use LLMs to help you write documentation, explore research hypotheses, or build monitoring dashboards—never to decide whether to open or close a leveraged Bitcoin position.

---

## 1.6 The Dual-Stack JEPA Architecture in JEPA Trader

A hard-won architectural lesson from running real systems is that **you should not rely on a single monolithic neural network for everything**. Neural networks require periodic retraining, GPU acceleration, and careful out-of-sample calibration. Meanwhile, your live trading loop needs microsecond-level, zero-dependency reliability.

JEPA Trader solves this with a **Dual-Stack JEPA Architecture**:

```text
+-------------------------------------------------------------------------+
|                   DUAL-STACK JEPA ARCHITECTURE                          |
+-------------------------------------------------------------------------+
|                                                                         |
|  1. PURE-RUST JEPA (rust_jepa.rs)          [Zero-Latency, Always On]    |
|     - Strictly causal Depth-2 Path Signatures & Levy Area               |
|     - Online Welford standardization (zero lookahead)                   |
|     - Closed-form ridge regression in pure Rust                         |
|     - Runs identically in backtester, paper bot, and live bot           |
|                                                                         |
|  2. NEURAL JEPA (train_neural_jepa.py)   [90m Apple Silicon MPS]      |
|     - PyTorch DeepTemporalTransformerJEPA v2 (seeded, deterministic)    |
|     - Blind 30% OOS-calibrated Fakeout & 2-Layer MLP Fast-Exit heads    |
|     - Exports compact weights -> config/neural_jepa_capability.json     |
|     - Hot-reloaded in Rust via disk mtime (zero-downtime updates)       |
|                                                                         |
+-------------------------------------------------------------------------+
```

### Why the Dual Stack Works So Well

- **Resilience:** The Pure-Rust JEPA provides deterministic geometric features and regime structure with zero external runtime dependencies—no Python interpreter in the live trading loop, no GPU required at inference time, and no risk of a PyTorch memory leak crashing a 24/7 daemon.
- **Adaptability:** Every 90 minutes (`StartInterval: 5400`), a local Apple Silicon MPS `LaunchAgent` retrains the Neural JEPA (`DeepTemporalTransformerJEPA v2`), calibrates its Fakeout and Fast-Exit heads on a blind 30% out-of-sample split (enforcing `≥ 75–80%` precision and `≤ 10%` false positive rate), and writes a clean JSON capability file (`neural_jepa_capability.json`).
- **Exact Parity:** The Rust engine hot-reloads that JSON file by checking its modification time (`mtime`) and executes the exact same inference math in both the backtester (`alternative_grid.rs`) and the paper/live bots (`bot.rs`).

> **Why This Matters in Production:** Separating *offline GPU training* (Python/PyTorch) from *online deterministic inference* (Rust) eliminates the #1 operational headache in ML trading: shipping a heavy Python/CUDA stack into a 24/7 execution daemon.

| Dimension | Pure-Rust JEPA (`rust_jepa.rs`) | Neural JEPA Head (`neural_jepa_capability.json`) | Live Python / LLM Anti-Pattern |
| :--- | :--- | :--- | :--- |
| **Inference Latency** | `< 200 µs` per bar | `< 50 µs` (compact linear/MLP dot products) | `50 ms – 2,500 ms` (network / GC / GIL) |
| **Runtime Dependencies** | Zero (compiled static binary) | Zero (deserialized via `serde_json`) | Python venv, CUDA/MPS, or cloud API keys |
| **Determinism** | 100% bit-for-bit deterministic | 100% deterministic (`torch.manual_seed(42)`) | Stochastic / version-drifting |
| **Failure Mode** | Always available; returns `None` if `< 16` bars | Fail-closed: `enabled = false` abstains safely | Timeout, OOM, rate-limit, or hallucination |

---

## 1.7 Annotated Code Walkthrough: How JEPA Surfaces in Rust

Let us inspect two real files from `crates/engine/src/` to see how the Dual-Stack JEPA is actually wired in production.

### 1. The Exported Capability Structs (`crates/engine/src/rust_jepa.rs`)
When `train_neural_jepa.py` finishes its 90-minute Apple Silicon MPS run (`StartInterval: 5400`), it does **not** ship a 400 MB `.pt` checkpoint into the trading bot. Instead, it exports compact, calibrated linear/MLP head weights into `neural_jepa_capability.json`, which Rust deserializes directly:

```rust
// From crates/engine/src/rust_jepa.rs
/// Calibrated precision-first fakeout head exported by `train_neural_jepa.py`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FakeoutDirectionModel {
    #[serde(default)]
    pub enabled: bool,          // Fail-closed: false unless OOS precision/FPR pass
    #[serde(default)]
    pub threshold: f64,         // Calibrated probability cutoff for veto
    #[serde(default = "default_temp")]
    pub temperature: f64,       // Platt/temperature scaling for honest probabilities
    #[serde(default)]
    pub weights: Vec<f64>,      // Linear weights over standardized latent features
    #[serde(default)]
    pub bias: f64,
    #[serde(default)]
    pub mean: Vec<f64>,         // Training-set feature mean (causal standardization)
    #[serde(default)]
    pub std: Vec<f64>,          // Training-set feature std
    #[serde(default)]
    pub oos_precision: f64,     // Recorded blind 30% OOS precision for auditability
    #[serde(default)]
    pub oos_fpr: f64,           // Recorded blind 30% OOS false-positive rate
    #[serde(default)]
    pub oos_vetoes: usize,
    #[serde(default)]
    pub oos_samples: usize,
}
```

**Line-by-Line Engineering Notes:**
- **`enabled: bool` defaults to `false`:** If the JSON file is missing, empty, or the daily training run failed to hit its blind OOS precision target, Rust deserializes `enabled = false` and the gate **abstains** rather than guessing.
- **Separate `long` and `short` heads (`TimeframeFakeoutModels`):** Because JEPA Trader always runs combined `LONG + SHORT` strategies, fakeout dynamics are asymmetric—a long squeeze wick does not look identical to a short squeeze wick. Calibrating separate `long` and `short` heads preserves directional symmetry without forcing them to share identical weights.
- **Audit metadata travels with the weights:** Storing `oos_precision`, `oos_fpr`, `oos_vetoes`, and `oos_samples` directly inside the runtime struct means the live dashboard and audit logs always show *why* a gate is active.

### 2. The Unified Regime Snapshot (`crates/engine/src/jepa_regime.rs`)
Every time a new closed bar arrives, the engine calls `evaluate_jepa_regime(bars)`:

```rust
// From crates/engine/src/jepa_regime.rs
pub fn evaluate_jepa_regime(bars: &[Bar]) -> Option<JepaRegimeSnapshot> {
    const MIN_BARS: usize = 16;

    if bars.len() < MIN_BARS {
        return None; // Fail-closed: never classify regime on insufficient history
    }

    let tags = crate::jepa_analyzer::tag_candles_jepa(bars);
    let last_tag = tags.last()?;

    // Prediction error > 1.25 signals structural break / anomaly
    let anomaly_alert = last_tag.prediction_error > 1.25;

    // Infer timeframe step directly from closed bar timestamps
    let interval_minutes = if bars.len() >= 2 {
        let dt = (bars[bars.len() - 1].ts - bars[bars.len() - 2].ts).max(60);
        ((dt + 30) / 60) as usize
    } else {
        5
    };
    let fakeout = crate::rust_jepa::evaluate_calibrated_fakeout(bars, interval_minutes);

    Some(JepaRegimeSnapshot {
        regime: last_tag.regime.label().to_string(),
        anomaly_alert,
        prediction_error: (last_tag.prediction_error * 1000.0).round() / 1000.0,
        weak_candle: last_tag.weak_candle,
        climax_exhaustion: last_tag.climax_exhaustion,
        candle_conviction_score: (last_tag.candle_conviction_score * 1000.0).round() / 1000.0,
        adaptive_conviction_floor: (last_tag.adaptive_conviction_floor * 1000.0).round() / 1000.0,
        candle_body_ratio: (last_tag.body_ratio * 1000.0).round() / 1000.0,
        candle_range_atr: (last_tag.range_atr * 1000.0).round() / 1000.0,
        candle_rel_volume: (last_tag.rel_volume * 1000.0).round() / 1000.0,
        fakeout_prob_long: (fakeout.prob_long * 1000.0).round() / 1000.0,
        fakeout_prob_short: (fakeout.prob_short * 1000.0).round() / 1000.0,
        fakeout_veto_long: fakeout.veto_long,
        fakeout_veto_short: fakeout.veto_short,
    })
}
```

**Line-by-Line Engineering Notes:**
- **`MIN_BARS = 16`:** Returning `Option<JepaRegimeSnapshot>` enforces at the type level that callers must handle the cold-start / insufficient-history case explicitly.
- **Unified Tagging:** `evaluate_jepa_regime` delegates to `jepa_analyzer::tag_candles_jepa`, guaranteeing that the telemetry displayed in the portal, the regime routing in `jepa_playbook`, and the backtester's historical replay all compute the **exact same** `regime`, `prediction_error`, and `anomaly_alert`.
- **Deterministic Rounding:** Rounding telemetry scalars to 3 decimal places keeps JSON snapshots clean and reproducible across platforms.

---

## 1.8 Trade-Offs & Pitfalls

No architecture is a silver bullet. When adopting JEPA for algorithmic trading, keep four honest trade-offs in mind:

1. **Representation Collapse:** If a neural JEPA is poorly regularized, the encoder can map every market state to the same constant vector—achieving zero latent prediction error while learning nothing useful. We mitigate this through architectural normalization, causal Path-Signature grounding in Pure-Rust JEPA, and strict blind OOS gate validation (a collapsed encoder cannot achieve `≥ 75%` OOS fakeout precision, so its head is automatically disabled).
2. **Abstention Means Fewer Trades:** Precision-first gates that abstain by default will intentionally sit out ambiguous setups. Traders who equate "activity" with "profit" often get impatient, disable these filters, and immediately re-introduce the chop losses the system was designed to avoid.
3. **Non-Stationary Calibration Drift:** A Fakeout Gate calibrated on last month's volatility regime can gradually lose precision if market microstructure shifts. That is why the Apple Silicon MPS `LaunchAgent` retrains daily and re-verifies OOS precision before enabling any head.
4. **JEPA Is Not a Substitute for Risk Engineering:** Even the cleanest regime classifier will occasionally be wrong during sudden macro shocks (e.g., an unexpected exchange halt or CPI print). That is why JEPA sits *inside* a fortress of hard safety invariants—the subject of Chapter 2.

---

## 1.9 Builder's Checklist

Before moving to Chapter 2, internalize these five design rules:

- [ ] **Stop predicting raw future prices.** Frame your ML objective around latent market state, regime classification, and precision-first trade gating.
- [ ] **Keep LLMs out of the execution loop.** Every live decision must be 100% deterministic and bit-for-bit replayable on historical bars.
- [ ] **Separate training from execution.** Train offline (e.g., 90-minute PyTorch MPS jobs via `LaunchAgent`), export compact calibrated artifacts (`neural_jepa_capability.json`), and run inference natively in your compiled trading engine.
- [ ] **Enforce backtest-to-live inference parity.** The exact same gate and scoring code must run in both historical replay and live/paper execution.
- [ ] **Default to abstention.** An ML filter should only intervene when its blind out-of-sample precision and false-positive rate are statistically proven.

---

## 1.10 Review Questions

1. Why does minimizing Mean Squared Error (MSE) on raw future returns often cause a trading model to underperform in live crypto markets?
2. In the worked numerical example (Section 1.3), how did JEPA's latent prediction error (`e_t`) and efficiency ratio distinguish Regime A (`TREND_UP`) from Regime B (`CHOP_NOISE`) without predicting an exact future price?
3. What operational and mathematical advantages come from pairing a Pure-Rust JEPA core with a 90-minute-retrained Neural JEPA exported to JSON?
4. Why does `FakeoutDirectionModel` default `enabled` to `false` and store `oos_precision` and `oos_fpr` alongside the weights?

---

# Chapter 2: The Four Hard Safety Invariants

> *"Discipline is a weak defense against a 3:00 AM flash crash or a silent config bug. If a rule is truly non-negotiable, it does not belong in a sticky note on your monitor—it belongs in the compiler and the execution engine."*

---

## 2.1 The Failure Mode: How Good Strategies Die in Production

Every experienced algorithmic trader has a story about a strategy that looked bulletproof in research and blew up in production—not because the underlying edge vanished overnight, but because of an unguarded operational assumption:

- A trader notices that Bitcoin has been trending up for four months, disables the `SHORT` leg to "stop fighting the tape," and then watches a sudden macro reversal wipe out three months of gains because the bot has no short-side symmetry.
- A backtester simulates fills at candle closes, while the live bot gates entries on a WebSocket Best Bid/Offer (`live_bbo`) stream. When volatility spikes, the BBO feed lags or widens, blocking exits or causing the live bot to take a completely different sequence of trades than the backtest ever tested.
- A Python research script forgets to fix its random seed; a "winning" model cannot be reproduced the next morning, and nobody can explain why the live bot entered a trade at 04:15 UTC.
- A developer restarts a live trading daemon after a config tweak, and it immediately opens a leveraged position before the market data cache has warmed up.

These are not "bad luck." They are **architectural failures**. In JEPA Trader, we eliminate them by elevating four rules to **Hard Safety Invariants** enforced directly in code.

---

## 2.2 Invariant 1 — Always Combined LONG + SHORT

### The Intuition
Single-direction crypto bots (`LONG`-only or `SHORT`-only) are one of the most common traps in retail quantitative trading. On a 6-month bull-market backtest, a `LONG`-only strategy will almost always beat a combined strategy—simply because it is harvesting **beta** (the underlying upward drift of Bitcoin) while disguising it as **alpha**.

When the regime flips from `TREND_UP` to `TREND_DOWN`, a `LONG`-only bot either bleeds out catching falling knives or sits idle while its drawdown compounds. Conversely, forcing a strategy to prove itself on **both `LONG` and `SHORT` sides simultaneously** acts as a built-in structural regularizer:

1. **Drift Neutrality:** The signal logic must capture genuine market structure rather than riding a one-way bull market.
2. **Regime Resilience:** Both bull expansions and bear liquidations become tradable opportunities rather than existential threats.
3. **Honest Ranking:** In `standalone_backtester`, only combined `LONG + SHORT` strategies are ever scored, ranked, or promoted to the `strategy_library`.

### Worked Numerical Example: Long-Only vs. Combined L+S Across a Regime Flip
Consider two bots trading BTCUSDT perpetuals with **$10,000** starting equity, **5x effective leverage** on a 95% allocation (`$47,500` notional), across two consecutive 30-day regimes:
- **Month 1 (Bull Expansion):** BTC rises `+20%` (from $80,000 to $96,000).
- **Month 2 (Bear Liquidation):** BTC falls `-20%` (from $96,000 to $76,800).

Suppose both bots use the same structural breakout signal, which has a genuine edge of `+0.40%` net expectancy per aligned regime leg, and `-0.25%` drag per counter-trend whipsaw:

| Period | `LONG`-Only Bot | Combined `LONG + SHORT` Bot |
| :--- | :--- | :--- |
| **Starting Equity** | `$10,000` | `$10,000` |
| **Month 1 (Bull +20%)** | Captures bull beta + signal: **`+24.0%`** -> `$12,400` | Long leg `+22.0%`, Short leg `-3.5%` (small stops): **`+18.5%`** -> `$11,850` |
| **Month 2 (Bear -20%)** | Catches 6 falling knives before stopping: **`-26.0%`** -> `$9,176` | Short leg `+21.0%`, Long leg `-4.0%` (small stops): **`+17.0%`** -> `$13,865` |
| **2-Month Net Return** | **`-8.24%`** | **`+38.65%`** |
| **Peak-to-Trough Drawdown** | **`-26.0%`** (breaches risk limits) | **`-4.0%`** (stays under `< 4.99%` gate) |

Look closely at Month 1: the `LONG`-only bot looked **better** (`+24.0%` vs. `+18.5%`)! That is why retail traders fall in love with `LONG`-only backtests during bull markets. They see the `-3.5%` drag from the short leg in Month 1 and think, *"I'll just turn off shorts to boost my Sharpe ratio!"* The moment Month 2 arrives, that "optimization" turns a `+38.65%` compounder into a `-26.0%` drawdown.

### How It Works in JEPA Trader
In `paper_bot` and `live_bot`, directional symmetry is enforced at the type level (`PaperDirectionMode::Both`). Neither the backtester nor the paper/live execution engines permit restricting execution to single-direction mode:

```rust
// Conceptual enforcement in tr-engine (bot.rs / standalone_backtester)
pub enum PaperDirectionMode {
    Both, // Combined LONG + SHORT is the only permitted execution mode
}

// During backtester promotion, any candidate without active combined L+S
// coverage is rejected before it can ever reach the strategy_library.
```

> **Why This Matters in Production:** You will never accidentally deploy a bull-market-only artifact into a bear market, because the pipeline literally cannot promote one.

---

## 2.3 Invariant 2 — Zero BBO Dependency

### The Intuition
Many retail crypto bots try to be "clever" by gating entries or exits on live Best Bid/Offer (`live_bbo`) quotes from WebSocket or REST order-book feeds. On paper, checking the spread before trading sounds prudent. In practice, for multi-timeframe candlestick engines (`5m`, `15m`, `30m`), BBO gating is a notorious source of **backtest-to-live divergence**:

1. **Historical Data Mismatch:** You rarely have tick-accurate historical L1 order-book snapshots synchronized with every 5-minute candle across months of backtesting. If your backtest uses OHLCV closes and your live bot gates on `live_bbo`, you are testing one system and trading another.
2. **Fragile Gating Under Stress:** During sharp liquidation cascades—the exact moments when you *most* need a stop-loss or fast-exit to fire—WebSocket BBO feeds are the first thing to stall, drop packets, or report stale spreads. A bot that refuses to act without a fresh BBO quote freezes when it matters most.

### Failure Autopsy: The Stale-BBO Flash-Crash Freeze
Consider what happens to a BBO-gated bot during a sudden -4% Bitcoin liquidation candle:

1. **02:14:00 UTC:** A large market sell sweeps Bybit's order book. BTC drops from $95,000 to $93,800 in 8 seconds.
2. **02:14:05 UTC:** The exchange's public WebSocket order-book stream (`orderbook.1.BTCUSDT`) experiences a 4-second backlog. The bot's local `live_bbo` cache is now 4,200 ms old, and the last reported spread momentarily widened to 18 bps.
3. **02:15:00 UTC:** The 15-minute candle closes at $93,600. The bot's strategy engine generates an urgent **EXIT LONG** signal.
4. **02:15:01 UTC:** The bot's execution wrapper checks `if live_bbo.is_stale() || live_bbo.spread_bps > 10.0 { return Err("BBO gate blocked"); }`. **The exit is blocked!**
5. **02:15:30 UTC:** By the time the WebSocket reconnects and spreads normalize, BTC is at $91,900. A routine `-1.5%` stop-out just became a `-3.3%` disaster—and at 11x leverage, `-36.3%` of account equity evaporated solely because the bot waited for a BBO quote it never needed.

### How It Works in JEPA Trader
JEPA Trader enforces a strict **Zero BBO** invariant across backtesting, paper trading, and live strategy execution:

- Never require, gate on, or block entries or exits using `live_bbo`, WebSocket BBO, or REST BBO.
- Always compute simulated and paper execution prices from **`current_price` + configured slippage** (e.g., `5 bps` adverse slippage on both entry and exit).

```text
  Fragile BBO-Gated Bot:
  Candle Close -> Wait for WS BBO -> Spread/Stale Check -> (Blocks/Diverges!)

  Deterministic Zero-BBO Engine (JEPA Trader):
  Candle Close -> current_price +/- slippage_bps -> Identical in Backtest & Paper
```

By modeling execution with a conservative, fixed slippage buffer on `current_price`, every strategy must prove it can clear realistic friction *before* it is promoted—without introducing fragile real-time order-book dependencies.

---

## 2.4 Invariant 3 — 100% Deterministic Math

### The Intuition
If you feed the same sequence of historical candlesticks into your engine twice, you must get the **exact same signals, fills, and PnL—down to the last floating-point bit**.

Without determinism:
- You cannot verify whether a live trade was a bug or intended behavior.
- You cannot run regression tests when refactoring your engine.
- You cannot trust out-of-sample validation, because lucky random initializations can masquerade as genuine edge.

### How It Works in JEPA Trader
Determinism is enforced across both halves of the Dual-Stack JEPA architecture:

1. **Offline Training (`jepa_trainer/train_neural_jepa.py`):** PyTorch and NumPy are explicitly seeded (`torch.manual_seed(42)`) so 90-minute Apple Silicon MPS retraining runs are reproducible and auditable.
2. **Online Execution (`tr-core`, `tr-engine`):** All indicator math, Depth-2 Path Signatures, online Welford standardization, ridge regression, and neural MLP forward passes execute in pure, deterministic Rust. There are **zero LLM calls** and **zero non-deterministic RNG calls** anywhere in the trading or backtesting paths.

---

## 2.5 Invariant 4 — Fail-Closed & Abstain-by-Default Guardrails

### The Intuition
When software fails in an ambiguous state, there are two ways it can behave:
- **Fail-Open:** *"I didn't get a clear rejection, so I'll place the trade anyway."*
- **Fail-Closed:** *"Something is missing, stale, uncalibrated, or breached—refuse new risk immediately, while always allowing risk-reducing exits."*

In leveraged crypto trading, fail-open bugs cost real money. Every layer of JEPA Trader is therefore **fail-closed** and **abstain-by-default**:

```text
+-------------------------------------------------------------------------+
|                    FAIL-CLOSED GUARDRAIL LAYERS                         |
+-------------------------------------------------------------------------+
| 1. Process Startup    : live_bot starts DISARMED (dry-run) by default.  |
|                         Requires explicit `--arm-live` flag to trade.   |
| 2. Daily Loss Breaker : 20% daily equity drawdown halts new entries.    |
| 3. ML Gate Abstention : Fakeout & Fast-Exit gates abstain unless blind  |
|                         30% OOS precision >= 75-80% and FPR <= 10%.     |
| 4. Regime STAND_DOWN  : Unfavorable regimes block new flat entries.     |
| 5. Reduce-Only Safety : Exits, stop-losses, and fast-exits are ALWAYS   |
|                         permitted, even when entries are halted.        |
+-------------------------------------------------------------------------+
```

Notice Layer 5: **reduce-only exits are always permitted**. A common mistake when implementing circuit breakers or `STAND_DOWN` modes is accidentally blocking the exit path alongside the entry path—trapping an open position in a falling market. Guardrails must block *new risk*, never *risk reduction*.

---

## 2.6 Annotated Code Walkthrough: The Independent Risk Governor (`risk_governor.rs`)

To see Fail-Closed and Abstain-by-Default engineering in real Rust code, examine `crates/engine/src/risk_governor.rs`. This module is deliberately decoupled from strategy ranking: weak strategies are still visible to research, while the governor independently controls whether an order may be sent and how much risk it may consume.

```rust
// From crates/engine/src/risk_governor.rs
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GovernorInput {
    pub uncertainty: f64,
    pub spread_bps: f64,
    pub mark_divergence_bps: f64,
    pub data_delay_secs: i64,
    pub missing_candles: usize,
    pub stale_secs: i64,
}

pub fn authorize_entry(input: GovernorInput) -> GovernorDecision {
    // 1. Hard Fail-Closed Market-Integrity Check
    if !input.uncertainty.is_finite()
        || !input.spread_bps.is_finite()
        || !input.mark_divergence_bps.is_finite()
        || input.stale_secs < 0
        || input.data_delay_secs < 0
        || input.missing_candles > 0
        || input.stale_secs > 180
        || input.data_delay_secs > 30
        || input.spread_bps > 50.0
        || input.mark_divergence_bps > 75.0
    {
        return GovernorDecision {
            allowed: false,
            sizing_multiplier: 0.0,
            reason: "market-integrity safety governor abstained".into(),
        };
    }

    // 2. Continuous Uncertainty-Adjusted Sizing
    let uncertainty = input.uncertainty.clamp(0.0, 1.0);
    let multiplier = (1.0 - 0.75 * uncertainty)
        * (1.0 - (input.spread_bps / 50.0).clamp(0.0, 1.0) * 0.35)
        * (1.0 - (input.mark_divergence_bps / 75.0).clamp(0.0, 1.0) * 0.35);

    // 3. Abstain if effective size collapses below 10%
    GovernorDecision {
        allowed: multiplier >= 0.10,
        sizing_multiplier: multiplier.clamp(0.0, 1.0),
        reason: if multiplier < 0.10 {
            "uncertainty/cost governor abstained".into()
        } else {
            "authorized with uncertainty-adjusted size".into()
        },
    }
}
```

**Line-by-Line Engineering Notes:**
- **NaN / Infinity Rejection:** Floating-point `NaN` comparisons silently evaluate to `false` in IEEE 754 (`NaN > 50.0` is `false`!). Checking `!is_finite()` *first* prevents a corrupted `NaN` metric from sneaking past a threshold check and failing open.
- **Data Integrity First:** If `missing_candles > 0` or `stale_secs > 180`, the governor immediately returns `allowed: false, sizing_multiplier: 0.0`. No new risk is ever opened on incomplete or stale bars.
- **Continuous De-Risking:** Rather than a brittle binary cliff, JEPA `uncertainty` smoothly scales down position size via `(1.0 - 0.75 * uncertainty)`. At `uncertainty = 0.0`, full size is allowed; at `uncertainty = 0.80`, size is automatically cut by 60%.
- **Entry-Only Scope:** Notice the function name: `authorize_entry`. It is **never** called on reduce-only exits, ensuring that even if data is delayed or uncertainty spikes to `1.0`, an open position can always be closed.

### Worked Numerical Example: Continuous Uncertainty Sizing in `authorize_entry`
Suppose `live_bot` has `$10,000` equity, `95%` base allocation (`$9,500` margin), and `11x` leverage (`$104,500` base notional). Watch how `risk_governor::authorize_entry` continuously scales or blocks a new entry across four realistic market-integrity states:

| Scenario | `uncertainty` | `spread_bps` | `mark_div_bps` | `missing_candles` | Exact `sizing_multiplier` Formula | Authorized? | Effective Notional |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **1. Clean Trend** | `0.10` | `2.0` | `5.0` | `0` | `(1 - 0.075) * (1 - 0.014) * (1 - 0.0233) = 0.891` | **Yes** | `$93,109` |
| **2. Elevated Noise** | `0.60` | `10.0` | `15.0` | `0` | `(1 - 0.45) * (1 - 0.07) * (1 - 0.07) = 0.476` | **Yes (Half-Size)** | `$49,742` |
| **3. Extreme Stress** | `0.95` | `40.0` | `60.0` | `0` | `(1 - 0.7125) * (1 - 0.28) * (1 - 0.28) = 0.149` | **Yes (15% Probe)** | `$15,571` |
| **4. Corrupt / Gap** | `0.10` | `2.0` | `5.0` | `1` | Short-circuited by `missing_candles > 0` -> `0.0` | **No (Abstain)** | `$0` |

Look at Scenario 4: even though JEPA uncertainty is tiny (`0.10`) and spreads are tight (`2.0 bps`), a single missing candle immediately forces `allowed = false` and `sizing_multiplier = 0.0`. And in Scenario 2, rather than flipping violently from 100% size to 0% size on a noisy boundary, the governor smoothly trims exposure to 47.6% as uncertainty rises.

### Failure Autopsy: The Trapped-Exit Circuit Breaker Bug
Why does Invariant 4 explicitly state that **reduce-only exits are always permitted**? Consider a classic bug seen in countless retail trading bots:

1. **09:00 UTC:** A trader adds a daily loss circuit breaker (`if daily_drawdown >= 0.20 { trading_halted = true; }`) to their execution wrapper.
2. **14:30 UTC:** The bot is holding an open 11x `LONG` on BTCUSDT. A sudden macro shock pushes Bitcoin down `-1.9%`, tipping the account's intraday drawdown from `-18.5%` to `-20.4%`.
3. **14:30:02 UTC:** The circuit breaker trips and sets `trading_halted = true`.
4. **14:30:03 UTC:** The strategy's Fast-Exit head fires an urgent `CLOSE LONG` order.
5. **14:30:04 UTC:** The execution wrapper checks `if trading_halted { return Err("Daily loss limit reached"); }` **before** checking whether the order is reduce-only. The close order is rejected!
6. **14:45:00 UTC:** Bitcoin drops another `-4%`. Because the circuit breaker blocked the exit, the bot rides the open position all the way to forced liquidation.

**The Architectural Fix:** In JEPA Trader, every order intent carries an explicit risk-direction classification (`OpenNewRisk` vs. `ReduceOnlyExit`). Circuit breakers, `STAND_DOWN` regimes, `FakeoutGate` vetoes, and `risk_governor::authorize_entry` sit strictly in front of `OpenNewRisk`. `ReduceOnlyExit` bypasses every single entry gate by construction.

---

## 2.7 Trade-Offs & Pitfalls

Enforcing hard invariants is not free; it imposes deliberate constraints that you must accept:

1. **Lower Backtest Vanity Numbers:** Requiring combined `LONG + SHORT` execution and baking `5 bps` slippage into every fill will make your equity curves look less "vertical" than a `LONG`-only, zero-slippage backtest. That is a feature, not a bug—you are removing illusions before they cost you money.
2. **Slippage Approximation:** Fixed slippage on `current_price` is an approximation. During extreme liquidity events on thin altcoins, real slippage can exceed `5 bps`. This is why JEPA Trader focuses on BTCUSDT linear perpetuals—one of the deepest, most liquid order books in crypto—where fixed-bps slippage is a realistic baseline.
3. **Operational Friction:** Requiring `--arm-live` on every live restart means you cannot blindly auto-reboot into live trading without explicit intent. That friction is intentional.

---

## 2.8 Builder's Checklist

Audit your own trading engine against these five hard checks:

- [ ] **Enforce combined `LONG + SHORT` in code:** Reject single-direction strategies during backtest promotion and disable single-direction overrides in paper/live bots.
- [ ] **Eliminate BBO gating:** Price backtest and paper fills using `current_price` + explicit slippage; never let a stale WebSocket BBO freeze an exit.
- [ ] **Lock down determinism:** Seed all offline ML training (`torch.manual_seed(42)`) and ban LLMs or unseeded RNGs from live execution.
- [ ] **Guard against `NaN` fail-open bugs:** Explicitly check `.is_finite()` on every risk input before comparing against thresholds.
- [ ] **Default to disarmed (`--arm-live`) and always allow reduce-only exits:** Verify with unit tests that daily loss breakers and `STAND_DOWN` states block *new entries* while still executing stop-losses and fast-exits.

---

## 2.9 Review Questions

1. Why does a `LONG`-only strategy often look superior in a 6-month crypto backtest, and why does that create a hidden failure mode in live trading?
2. Walk through the Stale-BBO Flash-Crash Freeze: how does removing `live_bbo` gating improve both backtest-to-live parity and resilience during flash crashes?
3. Why does `risk_governor::authorize_entry` check `!is_finite()` before checking `spread_bps > 50.0`?
4. Why must reduce-only exits remain active even after a daily loss circuit breaker or `STAND_DOWN` regime is triggered?

---

# Chapter 3: System Architecture — One Monorepo, Four Processes

> *"Never let a research experiment share a memory space with live capital. Put them in one monorepo so they share the exact same math, and run them as separate processes so a crash in research can never touch an open position."*

---

## 3.1 The Failure Mode: The Monolithic Bot Trap

When traders build their first serious automated system, they usually put everything into a single script or process: data fetching, indicator calculation, strategy optimization, order execution, and a web dashboard all running in one event loop.

It works fine—until it doesn't:
- A heavy backtest loop spikes CPU to 100%, starving the live execution loop and causing missed stop-losses.
- A panic or uncaught exception in the web UI crashes the entire process, leaving leveraged positions unmanaged.
- Worse, a "quick tweak" to a research parameter accidentally alters live execution behavior without going through paper validation.

The opposite extreme—splitting everything into five unrelated Git repositories—creates a different nightmare: **logic drift**. The backtester computes RSI, ATR, or Depth-2 Path Signatures slightly differently than the live bot, and nobody notices for weeks because the two repos drifted apart after a minor refactor.

The solution is **One Monorepo, Four Processes**: shared library crates for 100% mathematical parity, and strict OS-level process boundaries for operational isolation.

---

## 3.2 Failure Autopsy: The Single-Process Event-Loop Meltdown

To appreciate why process isolation is non-negotiable, consider a real-world failure pattern that destroys monolithic Python and Node.js trading bots:

1. **00:00 UTC:** A trader runs a single async process hosting their live execution bot, a periodic 10,000-combo strategy re-optimizer, and a FastAPI/React status dashboard.
2. **00:05 UTC:** The bot opens an 11x leveraged `LONG` on BTCUSDT at $96,000.
3. **00:10 UTC:** The scheduled re-optimizer triggers inside the same process. Even if wrapped in a background thread, Python's Global Interpreter Lock (GIL)—or a heavy CPU-bound loop in a shared Tokio runtime—saturates all worker threads for 45 seconds.
4. **00:10:22 UTC:** Meanwhile, the trader opens the web dashboard on their phone, triggering a heavy SQLite history query that hits an unhandled JSON serialization panic (`unwrap()` on a `NaN` float).
5. **00:10:23 UTC:** The entire process aborts with `SIGABRT`. Because the live bot shared the same OS process as the dashboard and the optimizer, the live execution loop dies instantly. No fast-exit fires, no trailing stop updates, and the trader wakes up six hours later to a liquidation email.

**Root Cause:** Coupling **compute-heavy research**, **read-heavy UI**, and **latency-sensitive live capital** inside one crash domain.

---

## 3.3 Touring the JEPA Trader Rust Workspace

JEPA Trader is organized as a single Cargo workspace (`Cargo.toml`) containing six focused crates:

```toml
# From Cargo.toml
[workspace]
resolver = "2"
members = [
    "crates/core",
    "crates/proto",
    "crates/data",
    "crates/engine",
    "crates/portal",
    "crates/mcp",
]
```

| Crate | Role in the System |
| :--- | :--- |
| **`tr-core`** (`crates/core`) | Pure, deterministic domain types (`Bar`, `Timeframe`), causal technical indicators, and Path Signature primitives. Zero network or disk I/O. |
| **`tr-proto`** (`crates/proto`) | Shared wire protocols and serialization schemas passed between processes and the portal. |
| **`tr-data`** (`crates/data`) | Bybit v5 market-data ingestion (`bybit.rs`), SQLite caching (`cache.rs`), and paper-trading state helpers (`paper.rs`). |
| **`tr-engine`** (`crates/engine`) | The heart of the system: Pure-Rust JEPA (`rust_jepa.rs`), regime playbook (`jepa_playbook.rs`), isolated-margin accounting (`isolated_margin.rs`), risk governor (`risk_governor.rs`), staged backtester (`alternative_grid.rs`), and paper/live bot loop (`bot.rs`). |
| **`tr-portal`** (`crates/portal`) | The Unified 6-Tab SSE web dashboard (`portal_server`) aggregating live telemetry from all running processes. |
| **`tr-mcp`** (`crates/mcp`) | Model Context Protocol tooling for offline inspection and developer workflows (never in the live execution path). |

Because `standalone_backtester`, `paper_bot`, and `live_bot` all compile against the exact same `tr-core`, `tr-data`, and `tr-engine` crates, **backtest-to-live mathematical parity is guaranteed by the compiler**. If you fix a bug in `rust_jepa.rs` or `isolated_margin.rs`, every binary in the workspace inherits the exact same fix on the next `cargo build --release`.

---

## 3.4 The Four Processes & System Map

At runtime, the system runs as four decoupled processes communicating over localhost HTTP/SSE (`127.0.0.1`) and a shared, atomic disk/SQLite layer:

```text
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
| - Hard <4.99% DD & Zero   |        | - 1-candle hot-load from  |        | - Reduce-only exits       |
|   Liquidation Gates       |        |   :8788 (/results,/signal)|        |   always permitted        |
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

### Process Responsibilities

1. **`standalone_backtester` (`:8788`):** Continuously runs staged multi-timeframe searches (`5m`, `15m`, `30m`—10,000 combined `LONG + SHORT` candidates per timeframe every 5 minutes), scores them on a blind 70/30 out-of-sample split, archives winners into SQLite `strategy_library`, and exposes `/results` and `/signal` over localhost HTTP.
2. **`paper_bot` (`:8787`):** Forward-tests promoted combined `LONG + SHORT` strategies in real time using `current_price` + `5 bps` slippage, hot-loading updates from `:8788` on a 1-candle cadence, enforcing a 3-candle post-exit cooldown, and persisting state to SQLite `state.sqlite3` (with JSON fallback).
3. **`live_bot` (`:8789`):** Executes real Bybit linear perpetual orders—**disarmed (dry-run) by default** until `--arm-live` is passed—enforcing the 20% daily loss circuit breaker, exchange-side SL/TP orders, and immutable audit logging (`live_audit`).
4. **`portal_server` (`:8780`):** A read-mostly observer and reverse-proxy aggregator serving the 6-tab UI (`Overview`, `Backtester`, `JEPA`, `Paper`, `Live`, `Docs`) via Server-Sent Events (`/api/stream`). If the portal crashes or restarts, trading never skips a beat.

---

## 3.5 Worked Resource & Latency Budget: Why Four Processes Never Starve Each Other

Let us quantify the runtime footprint of this 4-process architecture on a single local Apple Silicon machine (e.g., M-series Mac with 10+ CPU cores and unified memory):

| Process | Port | CPU Profile | Memory Footprint | Candle-Close Latency Budget | Crash Impact on Live Position |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`standalone_backtester`** | `:8788` | Bursty (multi-core search every 5m) | ~120–250 MB | N/A (background research) | **Zero** (isolated OS process) |
| **`paper_bot`** | `:8787` | < 1% idle; < 5 ms per bar | ~25–40 MB | < 15 ms (SQLite read + JEPA + fill) | **Zero** (isolated OS process) |
| **`live_bot`** | `:8789` | < 1% idle; < 5 ms per bar | ~25–40 MB | < 200 ms (includes Bybit REST RTT) | **Protected** (exchange-side SL/TP) |
| **`portal_server`** | `:8780` | < 2% (SSE broadcast) | ~20–35 MB | N/A (pure observer) | **Zero** (isolated OS process) |
| **`train_neural_jepa.py`** | Batch | Apple Silicon MPS GPU (every 90m) | ~600 MB (ephemeral) | Runs offline via `LaunchAgent` (`5400s`) | **Zero** (atomic JSON swap) |

Look at the numbers:
- Even when `standalone_backtester` is evaluating 10,000 combined `LONG + SHORT` candidates across `5m`, `15m`, and `30m`, the OS scheduler isolates `live_bot`'s tiny `< 5 ms` Rust inference pass from the backtester's thread pool.
- `train_neural_jepa.py` runs on the Apple Silicon MPS GPU every 90 minutes (`StartInterval: 5400`), reads real closed Paper/Live trade feedback from `state.sqlite3`, writes `neural_jepa_capability.json`, and exits—leaving **zero Python processes** running between training windows.

---

## 3.6 Shared Runtime State, Zero-Downtime Hot-Reloading & Self-Healing SQLite

A subtle engineering challenge in 24/7 trading systems is **updating models and playbooks without restarting the live bot**, and **recovering cleanly if a local database is corrupted by a power loss**.

JEPA Trader solves both with two battle-tested primitives under `~/Library/Application Support/Bybit BTC Strategy Lab/`:

### 1. Disk-`mtime` Hot-Reloaded JSON Artifacts
- `jepa_regime_playbook.json` (regime-to-specialist routing table)
- `neural_jepa_capability.json` (90-minute Apple Silicon MPS-trained weights and OOS-calibrated thresholds)

On each candle cycle, the Rust engine checks the file modification timestamp (`mtime`). If the 90-minute `LaunchAgent` (`StartInterval: 5400`) has atomically written a fresh `neural_jepa_capability.json` (write to `.tmp` in the same directory, then `rename()`), the engine parses, validates, and swaps the new weights into memory with **zero downtime** and **zero restart risk**. If the file is corrupt or fails deserialization, the engine logs an error and keeps the previous valid artifact (fail-closed).

### 2. Self-Healing SQLite (`crates/data/src/cache.rs`)
Authoritative OHLCV bars and `strategy_library` records live in `bars.sqlite3` using `rusqlite` with bundled SQLite (zero external database administration). Look at how `BarCache::open` handles database corruption fail-safely:

```rust
// From crates/data/src/cache.rs
pub fn open(path: impl AsRef<Path>) -> Result<Self> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match Self::open_once(path) {
        Ok(cache) => Ok(cache),
        Err(error) => {
            let is_corrupt = error.chain().any(|cause| {
                matches!(
                    cause.downcast_ref::<rusqlite::Error>(),
                    Some(rusqlite::Error::SqliteFailure(err, _))
                        if matches!(
                            err.code,
                            rusqlite::ErrorCode::DatabaseCorrupt
                                | rusqlite::ErrorCode::NotADatabase
                        )
                )
            });
            if !is_corrupt {
                return Err(error);
            }
            // A corrupt SQLite cache is disposable market data. Quarantine
            // it before rebuilding so the next REST backfill can repair the
            // data without destroying the diagnostic artifact.
            let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
            let quarantine = path.with_file_name(format!(
                "{}.quarantine-{}",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("bars.sqlite3"),
                stamp
            ));
            // ... rename corrupt file to quarantine & rebuild clean schema ...
        }
    }
}
```

**Line-by-Line Engineering Notes:**
- **Never silently delete evidence:** Instead of `rm -f bars.sqlite3`, the corrupt file is renamed with a UTC timestamp (`bars.sqlite3.quarantine-20261227T141200Z`) so you can inspect what went wrong later.
- **Strict error discrimination:** Only `DatabaseCorrupt` and `NotADatabase` trigger quarantine-and-rebuild; permission errors or disk-full errors still propagate immediately so you never mask an OS-level failure.

---

## 3.7 Inter-Process Communication & Artifact Ownership Contract

When four processes share a single machine, ambiguity over *who writes what* is the fastest path to race conditions. JEPA Trader enforces a strict **Single-Writer, Multi-Reader** contract across every HTTP endpoint and disk artifact:

| Interface / Artifact | Single Writer | Readers | Transport / Cadence | Failure Behavior (Fail-Closed) |
| :--- | :--- | :--- | :--- | :--- |
| **`bars.sqlite3` (`bars` table)** | `tr-data` ingestion | Backtester, Paper, Live | SQLite WAL + transactional UPSERT | Quarantine corrupt DB; refuse signals until valid bars load |
| **`bars.sqlite3` (`strategy_library`)** | `standalone_backtester` (`:8788`) | Paper, Live, Portal | SQLite append/update every 5m cycle | Existing promoted strategy remains active |
| **`http://127.0.0.1:8788/results`** | `standalone_backtester` (`:8788`) | `paper_bot`, `portal_server` | Localhost JSON HTTP (1-candle poll) | Bots keep last known valid strategy if `:8788` restarts |
| **`http://127.0.0.1:8788/signal`** | `standalone_backtester` (`:8788`) | `paper_bot`, `portal_server` | Localhost JSON HTTP | Bots compute/verify locally; never fail open |
| **`jepa_regime_playbook.json`** | Backtester / Playbook builder | Paper, Live, Portal | Atomic temp-file + `rename()`, `mtime` poll | Parse error keeps previous valid playbook in memory |
| **`neural_jepa_capability.json`** | `train_neural_jepa.py` (MPS) | Backtester, Paper, Live | 90-minute `LaunchAgent` (`5400s`) atomic `rename()` | Missing/invalid file sets `enabled = false` (abstain) |
| **`state.sqlite3`** | `paper_bot` (`:8787`), `live_bot` (`:8789`) | `portal_server` (`:8780`), `train_neural_jepa.py` | SQLite transactional write on fill / bar close | Clean cold-start recovery on restart (with JSON fallback) |
| **`live_audit` log** | `live_bot` (`:8789`) | `portal_server`, Operator | Append-only JSONL audit trail | Immutable post-trade forensics |
| **`http://127.0.0.1:8780/api/stream`** | `portal_server` (`:8780`) | Browser UI (6 tabs) | Server-Sent Events (SSE) | Portal crash has **zero** effect on `:8787`, `:8788`, `:8789` |

### Step-by-Step Operational Lifecycle
To see how these four processes collaborate over a normal 24-hour trading day, trace the lifecycle end-to-end:

1. **Cold Start (`T = 0`):** `standalone_backtester`, `paper_bot`, `live_bot` (disarmed by default unless `--arm-live` is passed), and `portal_server` boot independently. Each opens `bars.sqlite3`, verifies canonical `5m`/`15m`/`30m` bars, and loads `jepa_regime_playbook.json` and `neural_jepa_capability.json` if present.
2. **Every 5 Minutes (Research Cycle):** `standalone_backtester` (`:8788`) pulls newly closed candles, runs its staged 10,000-candidate combined `LONG + SHORT` search across `5m`, `15m`, and `30m`, enforces `< 4.99%` max drawdown and zero-liquidation gates on the blind 70/30 OOS split, and archives passing strategies into `strategy_library`.
3. **Every Closed Candle (Execution Cycle):** `paper_bot` (`:8787`) and `live_bot` (`:8789`) wake on the closed-bar boundary, check file `mtime`s for hot-reloaded JEPA artifacts, evaluate `evaluate_jepa_regime(bars)`, consult `risk_governor::authorize_entry`, and execute combined `LONG + SHORT` entries or reduce-only exits.
4. **Every 90 Minutes (Apple Silicon MPS Retrain):** A macOS `LaunchAgent` (`StartInterval: 5400`) runs `jepa_trainer/train_neural_jepa.py` on local Apple Silicon MPS with `torch.manual_seed(42)`. It reads real closed Paper/Live trade feedback from `state.sqlite3` (`paper_state` table, with JSON fallback), retrains `DeepTemporalTransformerJEPA v2`, calibrates the Fakeout and 2-Layer MLP Fast-Exit heads on the blind 30% OOS split, and atomically renames the new `neural_jepa_capability.json` into place. On the very next candle close, all Rust processes hot-reload the updated weights with zero downtime.

---

## 3.8 Trade-Offs & Pitfalls

1. **SQLite Write Contention:** SQLite is fast and rock-solid for single-machine quant stacks, but concurrent writers can hit `SQLITE_BUSY` if not configured with WAL mode and sensible busy timeouts. Keep write ownership clean: `tr-data` ingests bars, `standalone_backtester` archives strategies, and bots primarily read.
2. **Atomic File Replacement:** When hot-reloading JSON configs via `mtime`, never overwrite a file in-place (`open(..., "w")`), or the Rust reader may catch a half-written JSON file. Always write to a temporary file in the same directory and atomically `rename()` it into place.
3. **Localhost Port Hygiene:** Binding internal services (`:8787`, `:8788`, `:8789`) strictly to `127.0.0.1` ensures that only the local machine and `portal_server` (`:8780`) can reach them.

---

## 3.8 Builder's Checklist

- [ ] **Use a single workspace/monorepo** so your backtester, paper bot, and live bot compile against the exact same indicator, JEPA, and margin math.
- [ ] **Isolate execution into separate OS processes:** Research/backtesting (`:8788`), paper (`:8787`), live (`:8789`), and UI (`:8780`) should never share a single crash domain.
- [ ] **Use SQLite with quarantine-on-corruption** for local market data & strategy archiving instead of ad-hoc CSV files that corrupt on partial writes.
- [ ] **Hot-reload ML weights via atomic file rename + `mtime` checks** so 90-minute retraining never requires restarting your live trading daemon.
- [ ] **Make your dashboard a pure observer** so UI bugs can never interrupt order execution.

---

## 3.9 Review Questions

1. Why does separating `standalone_backtester`, `paper_bot`, `live_bot`, and `portal_server` into four processes while keeping them in one Rust workspace give you the best of both worlds?
2. Why must JSON artifacts like `neural_jepa_capability.json` be written to a temporary file and atomically renamed before `mtime`-based hot-reloading?
3. What happens in JEPA Trader if `portal_server` (`:8780`) crashes while `live_bot` (`:8789`) has an open position?
4. Why does `BarCache::open` quarantine a corrupt SQLite file with a UTC timestamp instead of deleting it?

---

# Chapter 4: Market Data & Deterministic Execution Pricing

> *"Garbage bars produce mirage backtests. If your candle alignment, warmup window, or fill model differs by even one bar between research and paper trading, your out-of-sample metrics are fiction."*

---

## 4.1 The Failure Mode: Silent Data Corruption & Lookahead Leakage

Most backtest-to-live discrepancies do not come from exotic machine learning bugs—they come from mundane market-data bugs:

1. **Unclosed Candles in History:** A bot fetches the current, still-forming 15-minute candle from the exchange REST API and feeds its partial `close` and `volume` into an indicator. In historical replay, every bar is closed; in live trading, the last bar is mutating.
2. **Misaligned Timestamps & Gaps:** A candle arrives with a timestamp not divisible by the timeframe step (e.g., `900` seconds for `15m`), or with `high < close`, or with a `NaN` volume—silently poisoning rolling standard deviations and Path Signatures.
3. **Non-Causal Indicators:** A researcher accidentally normalizes features using the full dataset's mean and standard deviation, or computes a centered rolling window, leaking future information into past bars.
4. **Optimistic Fill Assumptions:** Backtesting at mid-price or zero slippage—and ignoring taker fees, funding settlements, and isolated-margin liquidation thresholds—makes high-frequency noise strategies look profitable until real friction turns their expectancy negative.

---

## 4.2 Failure Autopsy: The Unclosed-Candle Repainting Mirage

Here is how a single missing timestamp check (`b.ts + step <= now`) quietly ruins a live bot:

1. **14:02 UTC:** The bot polls Bybit's `15m` kline endpoint. Bybit returns the still-forming `14:00` candle, which currently has `open = $95,000`, `high = $95,380`, `close = $95,360` (a strong +38 bps surge).
2. **14:02:01 UTC:** Because the bot did not filter out unclosed bars, it treats `$95,360` as a confirmed 15-minute breakout and opens an 11x `LONG`.
3. **14:15:00 UTC:** Over the next 13 minutes, sellers completely fade the spike. The `14:00` candle actually closes at `$94,890`—a bearish shooting-star wick!
4. **The Next Morning:** The trader runs a historical backtest over yesterday's closed bars to debug the losing trade. In the backtest, the `14:00` bar's close is `$94,890`, so **the backtester never even takes the trade**. The trader stares at the screen wondering why the live bot took a phantom trade that doesn't exist in backtest replay.

**Root Cause:** Mixing *in-progress live candles* with *finalized historical candles*.

---

## 4.3 Fetching & Validating Canonical OHLCV Data (`tr-data`)

In JEPA Trader, `tr-data` (`crates/data/src/bybit.rs` and `crates/data/src/cache.rs`) is the single authoritative gateway for Bybit v5 BTCUSDT linear perpetual OHLCV candles across three canonical timeframes: **`5m`, `15m`, and `30m`**.

Notice what is *absent*: there is **no WebSocket BBO or REST BBO** ingestion anywhere in the strategy data path (Invariant 2).

### Annotated Code Walkthrough: `BarCache::validate_btc_bar` & `store_bybit_btc_for_tf`

Before any candle is allowed into `bars.sqlite3`, `BarCache::validate_btc_bar` enforces strict structural and mathematical hygiene:

```rust
// From crates/data/src/cache.rs
fn validate_btc_bar(tf: Timeframe, bar: &Bar) -> Result<()> {
    // 1. Canonical timeframe whitelist (5m, 15m, 30m only)
    if !crate::bybit::is_supported_strategy_timeframe(tf) {
        anyhow::bail!("BTCUSDT cache only accepts canonical 5m, 15m, or 30m strategy bars");
    }
    // 2. Exact grid alignment (e.g., ts % 900 == 0 for 15m)
    if bar.ts <= 0 || bar.ts % tf.seconds() != 0 {
        anyhow::bail!("invalid BTCUSDT {tf} bar alignment at {}", bar.ts);
    }
    // 3. Finite, strictly positive prices, non-negative volume, valid OHLC envelope
    if !bar.open.is_finite()
        || !bar.high.is_finite()
        || !bar.low.is_finite()
        || !bar.close.is_finite()
        || !bar.volume.is_finite()
        || bar.open <= 0.0
        || bar.high <= 0.0
        || bar.low <= 0.0
        || bar.close <= 0.0
        || bar.volume < 0.0
        || bar.high < bar.open
        || bar.high < bar.close
        || bar.high < bar.low
        || bar.low > bar.open
        || bar.low > bar.close
    {
        anyhow::bail!("invalid BTCUSDT OHLCV data at {}", bar.ts);
    }
    Ok(())
}
```

And when persisting bars (`store_bybit_btc_for_tf`), the cache enforces three additional guarantees inside a single atomic SQLite transaction:

```rust
// From crates/data/src/cache.rs
let step = tf.seconds();
let now = chrono::Utc::now().timestamp();
let cutoff =
    now - crate::TESTING_WINDOW_SECONDS - crate::WARMUP_FIVE_MINUTE_BARS as i64 * step;
let mut valid: Vec<Bar> = bars
    .iter()
    .copied()
    .filter(|b| b.ts >= cutoff && b.ts + step <= now && b.ts % step == 0)
    .collect();
valid.sort_by_key(|b| b.ts);
// Deduplicate by timestamp (keeping latest) before transactional UPSERT
```

**Line-by-Line Engineering Notes:**
1. **Closed-Bar Filter (`b.ts + step <= now`):** In-progress candles that have not yet closed are strictly excluded from the authoritative strategy cache.
2. **Warmup Retention (`cutoff`):** The cache automatically retains `WARMUP_FIVE_MINUTE_BARS * step` seconds *before* the testing window so EMAs, ATR, and online Welford statistics are fully warmed up before the first evaluated bar.
3. **Deterministic Sorting & Deduplication:** Bars are sorted ascending by `ts` and deduplicated before an atomic `ON CONFLICT (symbol, tf, ts) DO UPDATE` upsert, so repeated API polls never create duplicate timestamps or partial writes.

```text
  Bybit v5 REST (5m / 15m / 30m OHLCV)
                |
                v
  [ Closed-Bar Filter: ts + step <= now ]
                |
                v
  [ validate_btc_bar: alignment, finite, OHLC bounds ]
                |
                v
  [ Sort & Deduplicate -> bars.sqlite3 (Authoritative) ]
```

---

## 4.4 Causal Indicators & Zero Lookahead (`tr-core`)

Once validated bars are loaded from `bars.sqlite3`, `tr-core` (`crates/core/src/indicators/`) computes all technical indicators and feature streams **strictly causally**:

- Every value at bar index `t` is a function *only* of bars `0..=t`.
- No global min/max scaling or full-series z-scoring is ever permitted.
- **Automated Causality Test:** You can prove zero lookahead automatically with a simple unit test: compute indicators on `bars[..N]`, then on `bars[..N+1]`, and assert that every index `0..N` is bit-for-bit identical. If appending bar `N` alters any value at index `N - 1`, your indicator has lookahead leakage and must be rejected.

---

## 4.5 Deterministic Execution Pricing, Slippage & Liquidation Math

To guarantee that `standalone_backtester` and `paper_bot` speak the exact same financial language, both use an identical **deterministic fill model**:

1. **Reference Price:** Always `current_price` (the closed bar's execution price)—never `live_bbo`.
2. **Adverse Slippage (`slippage_bps`, e.g., `5 bps` = `0.0005`):**
   - **Buying** (opening `LONG` or closing `SHORT`): `fill_price = current_price * (1.0 + slippage_bps / 10_000.0)`
   - **Selling** (opening `SHORT` or closing `LONG`): `fill_price = current_price * (1.0 - slippage_bps / 10_000.0)`
3. **Explicit Fees & Funding:** Taker fee rates (e.g., `5.5 bps` = `0.00055`) and persisted Bybit linear-perpetual funding settlements (`FundingEvent` in `cache.rs`) are accounted for deterministically.
4. **Zero-Liquidation Enforcement:** Because perpetual futures use leverage (e.g., `11x`), the engine models Bybit's exact isolated-margin maintenance margin and liquidation price directly in `crates/engine/src/isolated_margin.rs`. Any backtest candidate that touches its liquidation threshold—or exceeds the `< 4.99%` max drawdown gate—is immediately disqualified.

---

## 4.6 Worked Numerical Example: Exact PnL, Slippage, Fees & 11x Liquidation Math

Let us work through a complete, exact trade on BTCUSDT linear perpetuals using the exact formulas in `crates/engine/src/isolated_margin.rs`.

### Trade Parameters
- **Starting Wallet Balance:** `$10,000.00`
- **Allocation:** `95%` of wallet (`$9,500.00` initial margin) at **`11x` leverage**
- **Signal:** Open `LONG` when closed bar `current_price = $95,000.00`
- **Slippage:** `5 bps` (`0.0005`) symmetric adverse slippage
- **Bybit Taker Fee Rate:** `5.5 bps` (`0.00055`)
- **Bybit Tier-1 Maintenance Margin Rate (`mmr`):** `0.5%` (`0.005`), tier deduction (`ded`) = `$0.00`

### Step 1: Deterministic Entry Fill & Position Size
- **Entry Fill Price (Buying):**
  $$\text{entry\_price} = \$95{,}000.00 \times (1 + 0.0005) = \$95{,}047.50$$
- **Notional Position Value at 11x:**
  $$\text{notional} = \$9{,}500.00 \times 11 = \$104{,}500.00$$
- **BTC Quantity ($q$):**
  $$q = \frac{\$104{,}500.00}{\$95{,}047.50} \approx 1.099450 \text{ BTC}$$
- **Entry Taker Fee:**
  $$\text{entry\_fee} = \$104{,}500.00 \times 0.00055 = \$57.48$$

### Step 2: Exact Liquidation Price (`isolated_margin::liquidation_price`)
For a `LONG` isolated-margin position with `extra_margin = 0` and `ded = 0`, `isolated_margin.rs` computes:
$$\text{liquidation\_price}_{\text{LONG}} = \frac{e \cdot q - \text{IM} - \text{extra} - \text{ded}}{q \cdot (1 - \text{mmr} - \text{taker\_fee\_rate})}$$

Plug in our exact numbers ($e = 95{,}047.50$, $\text{IM} = e \cdot q / 11$, $\text{mmr} = 0.005$, $\text{taker\_fee\_rate} = 0.00055$):
$$\text{liquidation\_price}_{\text{LONG}} = \frac{95{,}047.50 \times (1 - \frac{1}{11})}{1 - 0.005 - 0.00055} = \frac{95{,}047.50 \times 0.909091}{0.99445} = \mathbf{\$86{,}889.09}$$

Notice how much tighter this is than the naive `1 / 11 = 9.09%` bankruptcy price (`$86,406.82`): maintenance margin (`0.5%`) plus the estimated taker close fee (`0.055%`) pulls the liquidation trigger **$482.27 closer** to your entry!

### Step 3: Exit Fill & Net Realized PnL
Suppose 4 bars later, BTC rises to `current_price = $96,000.00` (+1.05% raw move) and the strategy closes the `LONG` (one 8-hour funding payment of `0.01%` = `$10.45` was also paid):
- **Exit Fill Price (Selling):**
  $$\text{exit\_price} = \$96{,}000.00 \times (1 - 0.0005) = \$95{,}952.00$$
- **Gross PnL:**
  $$q \times (\text{exit\_price} - \text{entry\_price}) = 1.099450 \times (\$95{,}952.00 - \$95{,}047.50) = +\$994.45$$
- **Exit Taker Fee:**
  $$1.099450 \times \$95{,}952.00 \times 0.00055 = \$58.02$$
- **Net Realized PnL:**
  $$+\$994.45 - \$57.48 \text{ (entry fee)} - \$58.02 \text{ (exit fee)} - \$10.45 \text{ (funding)} = \mathbf{+\$868.50} \text{ (+8.69\% on equity)}$$

Compare that to a naive zero-slippage, zero-fee, zero-funding backtest, which would have reported `$1,099.45` (+10.99%)—**overstating net profit by 26.6% on a single trade!**

### Symmetric Companion Example: An `11x` `SHORT` Trade
Because Invariant 1 requires combined `LONG + SHORT` execution, let us verify the exact symmetric math for a `SHORT` trade opened at the exact same `current_price = $95,000.00` with `$9,500.00` initial margin (`11x` leverage):

- **Entry Fill Price (Selling):**
  $$\text{entry\_price}_{\text{SHORT}} = \$95{,}000.00 \times (1 - 0.0005) = \$94{,}952.50$$
- **BTC Quantity ($q$):**
  $$q = \frac{\$104{,}500.00}{\$94{,}952.50} \approx 1.100550 \text{ BTC}$$
- **Exact `SHORT` Liquidation Price (`isolated_margin::liquidation_price`):**
  $$\text{liquidation\_price}_{\text{SHORT}} = \frac{e \cdot q + \text{IM} + \text{extra} + \text{ded}}{q \cdot (1 + \text{mmr} + \text{taker\_fee\_rate})}$$
  $$\text{liquidation\_price}_{\text{SHORT}} = \frac{94{,}952.50 \times (1 + \frac{1}{11})}{1 + 0.005 + 0.00055} = \frac{94{,}952.50 \times 1.090909}{1.00555} = \mathbf{\$103{,}012.83}$$

| Metric (`11x` Isolated Margin, `$95,000` Signal) | `LONG` Position | `SHORT` Position |
| :--- | :---: | :---: |
| **Adverse Entry Fill (`5 bps`)** | `$95,047.50` | `$94,952.50` |
| **Naive Bankruptcy Price (`±9.09%`)** | `$86,406.82` | `$103,584.55` |
| **True Bybit Liquidation Price** | **`$86,889.09`** (`-8.58%` from entry) | **`$103,012.83`** (`+8.49%` from entry) |
| **Safety Buffer Lost to MMR + Close Fee** | `$482.27` (`51 bps`) | `$571.72` (`60 bps`) |

Notice the asymmetry: on a `SHORT` position, the liquidation buffer is slightly tighter in percentage terms (`+8.49%` vs. `-8.58%`) because the maintenance margin and close fee scale with the *higher* notional value at the liquidation price. Modeling both sides explicitly in `isolated_margin.rs` ensures neither leg can sneak past the zero-liquidation gate.

---

## 4.7 Writing an Automated Causality Unit Test

Before shipping any new indicator or feature extractor into `tr-core`, you should guard it with a **prefix-invariance causality test**. The test is 15 lines of Rust and catches 100% of accidental lookahead leakage in CI:

```rust
#[test]
fn indicator_is_strictly_causal() {
    let full_bars = load_sample_btcusdt_bars(200);
    let full_output = compute_my_feature(&full_bars);

    // Truncate the series at every prefix N >= 32 and verify that
    // removing future bars NEVER alters any past output value.
    for n in 32..full_bars.len() {
        let prefix_output = compute_my_feature(&full_bars[..n]);
        for i in 0..n {
            assert_eq!(
                prefix_output[i].to_bits(),
                full_output[i].to_bits(),
                "Lookahead leakage detected at bar {i} when truncating to {n} bars"
            );
        }
    }
}
```

Using `.to_bits()` instead of an approximate float epsilon (`1e-9`) enforces **Invariant 3 (100% Deterministic Math)**: not even the least-significant bit of a past bar's feature value is allowed to change when future bars arrive.

---

## 4.8 Annotated Code Walkthrough: `isolated_margin.rs`

Here is the exact Rust implementation from `crates/engine/src/isolated_margin.rs` that powers the liquidation math above:

```rust
// From crates/engine/src/isolated_margin.rs
pub fn liquidation_price(
    position: IsolatedPosition,
    taker_fee_rate: f64,
) -> Result<f64, AccountingError> {
    position.validate()?;
    if !non_negative(taker_fee_rate) || taker_fee_rate >= 1.0 {
        return Err(AccountingError::InvalidFeeRate);
    }
    let q = position.quantity;
    let e = position.entry_price;
    let im = q * e / position.leverage;
    let extra = position.extra_margin;
    let mmr = position.risk_tier.maintenance_margin_rate;
    let ded = position.risk_tier.maintenance_margin_deduction;
    let raw_price = match position.side {
        PositionSide::Long => {
            let denom = q * (1.0 - mmr - taker_fee_rate);
            if !positive(denom) {
                return Err(AccountingError::InvalidResult);
            }
            (e * q - im - extra - ded) / denom
        }
        PositionSide::Short => {
            let denom = q * (1.0 + mmr + taker_fee_rate);
            (e * q + im + extra + ded) / denom
        }
    };
    if !raw_price.is_finite() {
        return Err(AccountingError::InvalidResult);
    }
    match position.side {
        PositionSide::Long => Ok(raw_price.max(0.0)),
        PositionSide::Short if positive(raw_price) => Ok(raw_price),
        PositionSide::Short => Err(AccountingError::InvalidResult),
    }
}
```

**Line-by-Line Engineering Notes:**
- **Zero hidden state:** Every input (`quantity`, `entry_price`, `leverage`, `risk_tier`, `taker_fee_rate`) is passed explicitly and validated for finiteness and positivity before any division occurs.
- **Symmetric `Long` and `Short` formulas:** Both directions are modeled with exact maintenance margin and taker close-fee terms, reinforcing Invariant 1 (Combined `LONG + SHORT`).
- **Fail-closed `Result<f64, AccountingError>`:** Any invalid tier, `NaN`, or negative denominator returns an explicit `AccountingError` rather than silently producing `Inf` or `0.0`.

---

## 4.8 Trade-Offs & Pitfalls

1. **Closed-Bar Latency vs. Intra-Bar Wicks:** Waiting for a bar to close (`ts + step <= now`) eliminates repainting and partial-bar noise, but means a fast intra-bar spike can move price before the candle closes. In live execution (`live_bot`), this is mitigated by placing **exchange-side Stop-Loss and Take-Profit orders** immediately upon entry so downside protection operates at exchange tick speed even between candle closes.
2. **Funding Rate Drift:** Holding a leveraged perpetual position across multiple 8-hour funding intervals can quietly erode edge if ignored. Caching `FundingEvent` records alongside OHLCV bars keeps long-duration backtests honest.

---

## 4.9 Builder's Checklist

- [ ] **Validate every bar at ingestion:** Reject non-finite values, inverted `high`/`low` bounds, and misaligned timestamps before they touch your database.
- [ ] **Filter out unclosed bars (`ts + step <= now`)** from your strategy calculation pipeline so live and historical candles have identical semantics.
- [ ] **Write a causality unit test:** Prove that adding future bars never alters past indicator or feature values.
- [ ] **Apply symmetric adverse slippage to `current_price`** in both backtesting and paper trading—never zero-slippage, and never `live_bbo`.
- [ ] **Model leverage, fees, funding, and liquidation explicitly:** Disqualify any strategy that approaches liquidation during historical replay.

---

## 4.10 Review Questions

1. Why does `BarCache::store_bybit_btc_for_tf` require `b.ts + step <= now` before persisting a candle?
2. How can you write an automated unit test to prove that a new indicator or feature extractor has zero lookahead bias?
3. In the worked numerical example (Section 4.6), why was the `11x` `LONG` liquidation price `$86,889.09` instead of the naive bankruptcy price `$86,406.82`?
4. If the strategy engine operates on closed `5m`/`15m`/`30m` bars, how does `live_bot` still protect an open position against a sudden intra-bar crash?

---

# Chapter 5: Pure-Rust JEPA — Path Signatures, Lévy Area & Ridge Regression

> *"Before you reach for a 10-million-parameter Transformer, ask yourself how much geometric structure you can extract from a price path with twenty lines of deterministic calculus."*

---

## 5.1 The Failure Mode: Why Standard Indicators Blind You to Order-of-Events

Every algorithmic trader starts with the same toolbox: moving averages, RSI, ATR, and Bollinger Bands. They are fast, easy to code, and completely blind to **path geometry**—specifically, the *order in which events occur* inside a rolling window.

Consider two 16-bar windows of Bitcoin (`BTCUSDT`) perpetual futures that both start at `$90,000` and end at `$91,200`, with identical total volume of `4,800 BTC` and identical bar-to-bar realized volatility:

- **Path A (Exhaustion Chase):** Price surges from `$90,000` to `$91,200` during the first half of the window on thin volume (`150 BTC/bar`), then volume floods in (`450 BTC/bar`) on the final bars as retail momentum chasers pile in at the highs.
- **Path B (Institutional Absorption):** Volume surges first (`450 BTC/bar`) while price is pinned in a tight range around `$90,000` (limit buyers absorbing panic sellers), and then price breaks cleanly to `$91,200` on declining volume (`150 BTC/bar`) because overhead supply has already been cleared.

A net-return calculation, a 16-bar SMA, an RSI, and even a standard realized volatility estimator see **the exact same summary statistics** for Path A and Path B. Yet any experienced trader knows they represent opposite microstructure dynamics: Path A is vulnerable to a sharp mean-reverting fade; Path B is the textbook ignition of a directional trend. And notice that the exact mirror image holds on the **SHORT** side: a drop from `$91,200` to `$90,000` where price falls first and volume arrives late (panic capitulation) is structurally different from heavy distribution volume at `$91,200` followed by a low-volume air-pocket drop to `$90,000`.

Worse still, when quant teams try to move beyond scalar indicators, they typically make two compounding mistakes:

1. **Pulling Python into the live execution loop:** They feed raw OHLCV tensors into a PyTorch or scikit-learn microservice over localhost HTTP. A single garbage-collection pause, dependency mismatch, or socket timeout stalls the bot right as Bitcoin moves 3% in ninety seconds.
2. **Global normalization leakage:** They compute `mean` and `std` across their entire historical backtest dataset using `StandardScaler.fit_transform(X)`, silently leaking future volatility regimes and future trend drift backward into every historical bar.

In JEPA Trader, we solve both problems at the foundation with a **Pure-Rust, zero-dependency, strictly causal Path-Signature Distributional JEPA** implemented across `crates/core/src/indicators/path_signature.rs` and `crates/engine/src/rust_jepa.rs`. It runs in microseconds, requires no Python interpreter, no GPU, and no order-book BBO feed, and executes with 100% bit-for-bit determinism across `standalone_backtester`, `paper_bot`, and `live_bot`.

---

## 5.2 The Core Concept: Depth-2 Path Signatures & Signed Lévy Area

In rough path theory (pioneered by Terry Lyons and applied to quantitative finance over the past decade), a **Path Signature** is a mathematical transform that summarizes a multi-dimensional trajectory—here, a 2D curve of log-price and log-volume over a rolling window—as a hierarchy of **iterated integrals**.

You do not need a PhD in stochastic analysis to engineer Depth-2 path signatures into a production trading engine. Here is the exact discrete-time formulation over a causal rolling window of `lookback` bars (default `16`), indexed $k = 1, \dots, \text{lookback} - 1$:

First, compute the bar-to-bar log-return and smoothed log-volume increments:

$$\Delta p_k = \ln\left(\frac{C_k}{C_{k-1}}\right), \qquad \Delta v_k = \ln\left(\frac{\max(V_k, 0) + 1}{\max(V_{k-1}, 0) + 1}\right)$$

Notice the `+ 1` smoothing inside the log-volume ratio. Crypto exchanges occasionally print zero-volume candles during brief maintenance windows or illiquid micro-intervals; adding `1.0` guarantees $\ln((0 + 1)/(0 + 1)) = 0.0$ instead of $-\infty$ or `NaN`.

From these increments, we extract **8 strictly causal geometric features**:

1. **Depth-1 Terms (Net Displacement):**
   - `sig1_price` $= \sum_{k=1}^{L-1} \Delta p_k$ — the net log-return from the start of the window to the current bar.
   - `sig1_vol` $= \sum_{k=1}^{L-1} \Delta v_k$ — the net log-volume shift over the window.
2. **Depth-2 Iterated Integrals (Order-of-Events):**
   - `sig2_pp` $= \frac{1}{2}(\text{sig1\_price})^2$ — quadratic price displacement (invariant to sign, capturing magnitude of net move).
   - `sig2_pv` $= \sum_{j < k} \Delta p_j \, \Delta v_k$ — how much price moved *before* volume changed.
   - `sig2_vp` $= \sum_{j < k} \Delta v_j \, \Delta p_k$ — how much volume moved *before* price changed.
3. **The Signed Lévy Area (Lead-Lag Descriptor):**
   $$\text{levy\_area\_pv} = \frac{1}{2}\left(\text{sig2\_pv} - \text{sig2\_vp}\right)$$
   Geometrically, the Lévy area is the signed area swept out by the $(p, v)$ curve in the 2D price-volume plane relative to the straight chord connecting its endpoints.
   - **Positive Lévy Area (`levy_area_pv > 0`):** Price leads volume in the same direction (e.g., price breaks out first, volume chases later).
   - **Negative Lévy Area (`levy_area_pv < 0`):** Volume leads price in the same direction (e.g., volume surges first during absorption, price moves afterward).
4. **Path Efficiency & Realized Volatility:**
   - `efficiency_ratio` $= \frac{|\text{sig1\_price}|}{\sum_{k=1}^{L-1} |\Delta p_k| + 10^{-12}} \in [0, 1]$ — Kaufman's efficiency ratio. A value near `1.0` means price traveled in a straight line (clean trend); a value near `0.0` means price sawtoothed back and forth (chop).
   - `realized_vol` $= \sqrt{\sum_{k=1}^{L-1} (\Delta p_k)^2}$ — the Euclidean energy of the price path.

Together, these 8 numbers form a compact, translation-invariant geometric fingerprint of the market's recent trajectory—applicable symmetrically to both **LONG** and **SHORT** strategies without any directional bias.

---

## 5.3 Worked Numerical Example: Hand-Computing a 3-Bar Depth-2 Signature & Lévy Area

To see why `levy_area_pv` is mathematically immune to the blind spot of standard indicators, let us hand-compute two 3-bar (`lookback = 3`) trajectories taken directly from the unit test `levy_area_captures_price_volume_lead_lag_sign` in `crates/core/src/indicators/path_signature.rs`.

### Case 1: Volume Leads Price (Absorption $\rightarrow$ Breakout)

Suppose we observe three consecutive bars:
- Bar 0: $C_0 = 100.0$, $V_0 = 10.0$
- Bar 1: $C_1 = 100.0$, $V_1 = 1000.0$ *(volume explodes 100× while price holds flat)*
- Bar 2: $C_2 = 110.0$, $V_2 = 1000.0$ *(price breaks out +10% on sustained volume)*

**Step 1: Compute increments ($k = 1, 2$):**
- For $k = 1$ (Bar 0 $\rightarrow$ Bar 1):
  $$\Delta p_1 = \ln\left(\frac{100.0}{100.0}\right) = 0.000000$$
  $$\Delta v_1 = \ln\left(\frac{1000.0 + 1.0}{10.0 + 1.0}\right) = \ln\left(\frac{1001}{11}\right) = \ln(91.0) \approx 4.510860$$
- For $k = 2$ (Bar 1 $\rightarrow$ Bar 2):
  $$\Delta p_2 = \ln\left(\frac{110.0}{100.0}\right) = \ln(1.1) \approx 0.095310$$
  $$\Delta v_2 = \ln\left(\frac{1001}{1001}\right) = 0.000000$$

**Step 2: Accumulate causal iterated integrals ($j < k$):**
- Initialize `cum_p = 0`, `cum_v = 0`, `sig2_pv = 0`, `sig2_vp = 0`.
- At $k = 1$:
  - `sig2_pv += cum_p * dv_1` $= 0 \times 4.510860 = 0.0$
  - `sig2_vp += cum_v * dp_1` $= 0 \times 0.0 = 0.0$
  - Update cumulative sums: `cum_p = 0.0`, `cum_v = 4.510860`.
- At $k = 2$:
  - `sig2_pv += cum_p * dv_2` $= 0.0 \times 0.0 = 0.0$
  - `sig2_vp += cum_v * dp_2` $= 4.510860 \times 0.095310 = 0.429931$
  - Update cumulative sums: `cum_p = 0.095310`, `cum_v = 4.510860`.

**Step 3: Compute Signed Lévy Area & Summary Terms:**
- `sig1_price` $= 0.095310$
- `sig1_vol` $= 4.510860$
- `sig2_pp` $= 0.5 \times (0.095310)^2 = 0.004542$
- `levy_area_pv` $= 0.5 \times (0.0 - 0.429931) = \mathbf{-0.214965}$
- `efficiency_ratio` $= |0.095310| / (0 + 0.095310 + 10^{-12}) = 1.000000$
- `realized_vol` $= \sqrt{0^2 + 0.095310^2} = 0.095310$

### Case 2: Price Leads Volume (Breakout $\rightarrow$ Exhaustion Chase)

Now flip the order of events while keeping the start and end states identical:
- Bar 0: $C_0 = 100.0$, $V_0 = 10.0$
- Bar 1: $C_1 = 110.0$, $V_1 = 10.0$ *(price breaks out +10% on thin volume)*
- Bar 2: $C_2 = 110.0$, $V_2 = 1000.0$ *(volume floods in late at the highs)*

**Step 1: Compute increments:**
- $k = 1$: $\Delta p_1 = 0.095310$, $\Delta v_1 = 0.000000$
- $k = 2$: $\Delta p_2 = 0.000000$, $\Delta v_2 = 4.510860$

**Step 2: Accumulate causal iterated integrals:**
- At $k = 1$: `sig2_pv = 0`, `sig2_vp = 0`; then `cum_p = 0.095310`, `cum_v = 0.0`.
- At $k = 2$:
  - `sig2_pv += 0.095310 * 4.510860 = 0.429931`
  - `sig2_vp += 0.0 * 0.0 = 0.0`

**Step 3: Compare the Two Vectors:**

| Feature | Case 1 (Volume Leads Price) | Case 2 (Price Leads Volume) | Standard Indicator Blind? |
| :--- | :---: | :---: | :---: |
| `sig1_price` | `+0.095310` | `+0.095310` | Identical |
| `sig1_vol` | `+4.510860` | `+4.510860` | Identical |
| `sig2_pp` | `+0.004542` | `+0.004542` | Identical |
| `efficiency_ratio` | `1.000000` | `1.000000` | Identical |
| `realized_vol` | `0.095310` | `0.095310` | Identical |
| `sig2_pv` | `0.000000` | **`+0.429931`** | **Separated** |
| `sig2_vp` | **`+0.429931`** | `0.000000` | **Separated** |
| **`levy_area_pv`** | **`-0.214965`** | **`+0.214965`** | **Exact Antisymmetry** |

Every scalar return, volume, efficiency, and volatility metric is **identical to 12 decimal places**. Only the Depth-2 iterated integrals and the signed Lévy Area separate the two market regimes—with exact mathematical antisymmetry (`f_vlp.levy_area_pv + f_plv.levy_area_pv == 0.0`).

---

## 5.4 Failure Autopsy: Global Z-Score Leakage vs. Online Welford Standardization

Before we walk through the Rust JEPA engine, let us dissect one of the most destructive silent bugs in quantitative research: **normalization lookahead leakage**.

### The Naive Approach (Why Backtests Lie)
Suppose you compute the 8-dimensional Path Signature vector $f_t$ for 10,000 historical 15-minute `BTCUSDT` bars (roughly 104 days). Because `sig1_price` is on the order of $10^{-2}$ while `sig1_vol` is on the order of $10^{0}$, you must standardize each feature before fitting a Ridge Regression predictor.

A naive researcher writes:
```python
# FATAL LOOKAHEAD BUG — NEVER DO THIS
X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)
```
Why does this poison your backtest? Imagine that on Day 80 of your 104-day dataset, Bitcoin experiences a 12% macro liquidation cascade. That single crash inflates the global standard deviation of `realized_vol` by 40%. When your backtest simulates Day 10—seventy days *before* the crash—the globally scaled `vol_z` on Day 10 is artificially compressed. Your regime classifier thinks Day 10 is calm, takes trades it would have skipped in live trading, and your backtest Sharpe ratio jumps by 0.6 points purely from peeking into the future.

When you deploy the exact same logic live, you do not have Day 80's standard deviation on Day 10. Your live `vol_z` is 40% larger, your `VOL_EXPANSION` detector fires constantly, and your live equity curve bears no resemblance to your backtest.

### The Causal Solution: Online Welford's Algorithm
In `crates/engine/src/rust_jepa.rs`, `RustJepaModel::fit_and_evaluate` eliminates normalization leakage permanently using **Welford's online algorithm**. At every bar $t$, using *only* `bars[0..=t]`, it updates the running mean $\mu_t$ and sum of squared deviations $M_{2,t}$ in $O(1)$ time and $O(d)$ memory:

$$\delta_1 = x_t - \mu_{t-1}, \qquad \mu_t = \mu_{t-1} + \frac{\delta_1}{n}, \qquad \delta_2 = x_t - \mu_t, \qquad M_{2,t} = M_{2,t-1} + \delta_1 \delta_2$$

The causal sample variance is $\sigma_t^2 = M_{2,t} / (n - 1)$ for $n \ge 2$. Not only is Welford's algorithm 100% causal (mutating any bar $k > t$ leaves $z_0, \dots, z_t$ bit-for-bit unchanged), it is also numerically stable against catastrophic cancellation—unlike the textbook $\frac{1}{n}\sum x_i^2 - \bar{x}^2$ formula, which loses floating-point precision on long series.

---

## 5.5 How It Works in JEPA Trader: Architecture & Line-by-Line Code Walkthrough

The Pure-Rust JEPA pipeline executes four strictly causal stages on every bar `t`, using only `bars[0..=t]`:

```text
  bars[t - lookback + 1 ..= t]  (OHLCV only — ZERO BBO)
               |
               v
  +----------------------------------------------------------+
  | 1. Causal Depth-2 Path Signature (path_signature.rs)     |
  |    [sig1_p, sig1_v, sig2_pp, sig2_pv, sig2_vp,           |
  |     levy_area_pv, efficiency_ratio, realized_vol]        |
  +----------------------------+-----------------------------+
                               |
                               v
  +----------------------------------------------------------+
  | 2. Online Welford Standardization (rust_jepa.rs)         |
  |    Running mean & M2 over bars[0..=t] ONLY               |
  |    z[d] = ((raw[d] - mean[d]) / std).clamp(-10.0, 10.0)  |
  +----------------------------+-----------------------------+
                               |
                               v
  +----------------------------------------------------------+
  | 3. Closed-Form Ridge Predictor W (x_{k} -> x_{k+1})      |
  |    Score bar t with W fitted STRICTLY on bars[0..=t-1]   |
  |    Solve (X^T X + lambda I) W^T = X^T Y via Gauss-Jordan |
  |    Deterministic symmetric micro-jitter (10 bps)         |
  +----------------------------+-----------------------------+
                               |
                               v
  +----------------------------------------------------------+
  | 4. Distributional Output (RustJepaOutput)                |
  |    - prediction_error = ||z_t - W z_{t-1}||_2 / sqrt(d)  |
  |    - uncertainty = 0.45*err + 0.45*(1-eff) + 0.10*pert   |
  |    - regime: TREND_UP | TREND_DOWN | VOL_EXPANSION |     |
  |              CHOP_NOISE                                  |
  +----------------------------------------------------------+
```

### Walkthrough 1: Strictly Causal Path Signature (`path_signature.rs`)

Let us examine the core loop of `compute_path_signature` in `crates/core/src/indicators/path_signature.rs`:

```rust
// crates/core/src/indicators/path_signature.rs
for k in 1..lookback {
    let prev = &window[k - 1];
    let curr = &window[k];

    // 1. Guard against zero, negative, or non-finite prices
    let dp = if prev.close > 0.0
        && curr.close > 0.0
        && prev.close.is_finite()
        && curr.close.is_finite()
    {
        (curr.close / prev.close).ln()
    } else {
        0.0
    };

    // 2. Smooth volume with +1.0 so zero-volume bars never yield -inf or NaN
    let dv = if prev.volume.is_finite() && curr.volume.is_finite() {
        let v_prev = prev.volume.max(0.0);
        let v_curr = curr.volume.max(0.0);
        ((v_curr + 1.0) / (v_prev + 1.0)).ln()
    } else {
        0.0
    };

    // 3. CRITICAL ORDERING: accumulate Depth-2 BEFORE updating cum_p / cum_v.
    //    This enforces j < k strictly (zero same-bar or future leakage).
    sig2_pv += cum_p * dv;
    sig2_vp += cum_v * dp;

    // 4. Now advance Depth-1 running sums and path energy accumulators.
    cum_p += dp;
    cum_v += dv;
    sum_abs_dp += dp.abs();
    sum_sq_dp += dp * dp;
}

let sig1_price = cum_p;
let sig1_vol = cum_v;
let sig2_pp = 0.5 * sig1_price * sig1_price;
let levy_area_pv = 0.5 * (sig2_pv - sig2_vp);
let efficiency_ratio = sig1_price.abs() / (sum_abs_dp + 1e-12);
let realized_vol = sum_sq_dp.sqrt();
```

Notice two engineering details that separate production Rust from notebook code:
- **Strict $j < k$ ordering:** `sig2_pv += cum_p * dv` runs *before* `cum_p += dp`. If you swapped those two lines, you would accidentally include the diagonal $j = k$ term $\Delta p_k \Delta v_k$, breaking antisymmetry and corrupting the Lévy Area.
- **Zero-NaN contract:** Every division has an epsilon guard (`+ 1e-12`), every log has positivity and finiteness checks, and the unit test `determinism_and_zero_nans_on_flat_zero_volume_bars` verifies that 20 consecutive flat zero-volume candles produce finite all-zero signatures.

### Walkthrough 2: Causal Scoring, Ridge Normal Equations & Deterministic Jitter (`rust_jepa.rs`)

Now look at how `RustJepaModel::fit_and_evaluate` in `crates/engine/src/rust_jepa.rs` turns the standardized signature sequence $z_0, \dots, z_t$ into a **Distributional JEPA** without a single neural network layer or RNG call:

```rust
// crates/engine/src/rust_jepa.rs (inside the per-bar loop for bar `t`)

// Step A: Update causal Welford mean & M2 with bar t
count += 1;
let c_f = count as f64;
for d in 0..MAX_FEATURE_DIM {
    let x = sanitize(raw[d]);
    let delta = x - mean[d];
    mean[d] += delta / c_f;
    let delta2 = x - mean[d];
    m2[d] += delta * delta2;
}

// Step B: Standardize bar t causally and clamp outliers to [-10, 10]
let mut z = [0.0_f64; MAX_FEATURE_DIM];
if count >= 2 {
    let denom = (count - 1) as f64;
    for d in 0..MAX_FEATURE_DIM {
        let var = (m2[d] / denom).max(0.0);
        let std = var.sqrt();
        if std > 1e-9 && std.is_finite() {
            z[d] = ((sanitize(raw[d]) - mean[d]) / std).clamp(-10.0, 10.0);
        }
    }
}

// Step C: Score bar t using W fitted STRICTLY on bars[0..=t-1]
let (pred_err, pert_sens) = if let Some(pz) = prev_z {
    if transitions >= 2 {
        let w = solve_ridge(&xtx, &xty, dim, lambda);
        let pred = mat_vec_mul(&w, &pz, dim);
        let mut sq_err = 0.0_f64;
        for d in 0..dim {
            let diff = z[d] - pred[d];
            sq_err += diff * diff;
        }
        let err = (sq_err / (dim as f64)).sqrt();

        // Finite-difference perturbation sensitivity under deterministic micro-jitter
        let pert = deterministic_jitter(t, dim, jitter_scale.max(1e-3));
        // ... evaluates ||W(pz + pert) - W(pz - pert)||_2 / (2 * ||pert||_2)
        (sanitize(err).max(0.0), sanitize(sens).max(0.0))
    } else {
        (0.0, 0.0)
    }
} else {
    (0.0, 0.0)
};

// Step D: Composite distributional uncertainty in [0.0, 1.0]
let err_component = 1.0 - (-pred_err).exp();
let chop_component = 1.0 - eff;
let pert_component = 1.0 - (-pert_sens).exp();
let uncertainty =
    (0.45 * err_component + 0.45 * chop_component + 0.10 * pert_component)
        .clamp(0.0, 1.0);

let regime = classify_regime(feat.sig1_price, eff, realized_vol, vol_z, pred_err, uncertainty);

// Step E: Update X^T X and X^T Y AFTER scoring bar t (strictly causal!)
if let Some(pz) = prev_z {
    accumulate_transition(&mut xtx, &mut xty, &pz, &z, dim, t, jitter_scale);
    transitions += 1;
}
prev_z = Some(z);
```

Look closely at **Step C** and **Step E**:
1. **Score-Before-Update:** When evaluating bar `t`, `xtx` ($X^\top X$) and `xty` ($X^\top Y$) contain *only* transitions up to `t - 1`. We solve $(X^\top X + \lambda I) W^\top = X^\top Y$ via in-place $8 \times 8$ Gauss-Jordan elimination with partial pivoting (`solve_ridge`), predict $\hat{z}_t = W z_{t-1}$, and measure the RMSE `pred_err`. Only *after* `outputs[t]` is recorded do we call `accumulate_transition` to fold $(z_{t-1} \rightarrow z_t)$ into `xtx` and `xty`.
2. **Deterministic Symmetric Micro-Jitter Augmentation:** In `accumulate_transition`, we want the linear predictor $W$ to be invariant to small observation noise (`noise_jitter_bps = 10.0`, i.e., `jitter_scale = 0.001`). Instead of calling a random number generator (which would break determinism), `deterministic_jitter(step, dim, scale)` generates a symmetric pseudo-perturbation $\delta \in [-\text{scale}, +\text{scale}]^d$. Adding both $(x + \delta \rightarrow y)$ and $(x - \delta \rightarrow y)$ to the normal equations cancels out in $X^\top Y$ (keeping the target unbiased) while adding $2 \delta \delta^\top$ to $X^\top X$—acting as an adaptive, data-aligned Tikhonov regularizer!
3. **Interpretable Regime Classification (`classify_regime`):**
   - **`VOL_EXPANSION`:** Triggered when `realized_vol > 0` and either `vol_z > 1.75` (or `pred_err > 1.5 && vol_z > 1.0`) with `efficiency_ratio < 0.55`, or extreme volatility `vol_z > 2.0`.
   - **`TREND_UP` / `TREND_DOWN`:** Triggered when `efficiency_ratio >= 0.45` and `uncertainty < 0.55`, signed cleanly by `sig1_price > 0` or `sig1_price < 0`.
   - **`CHOP_NOISE`:** The fail-closed default whenever directional efficiency is low or latent uncertainty is elevated.

> **Why This Matters in Production:** Because `RustJepaModel::fit_and_evaluate` uses fixed-size stack arrays (`[f64; 8]` and `[[f64; 8]; 8]`) with zero heap allocations inside the inner loop, scoring 10,000 bars takes just a few milliseconds. It runs identically in `standalone_backtester`, `paper_bot`, and `live_bot`, never touches BBO feeds, and treats LONG and SHORT regimes with complete mathematical symmetry.

---

## 5.6 Trade-Offs & Pitfalls

1. **Cold-Start Warmup:** During the first `lookback - 1` bars (15 bars by default), Path Signature features are zeroed out and `RustJepaModel` emits `"CHOP_NOISE"` with neutral `0.5` uncertainty. Furthermore, `W` is not solved until `transitions >= 2`. Always enforce a warmup period (at least `lookback + 5` bars) before allowing any strategy entries.
2. **Linearity of the Ridge Predictor:** Closed-form ridge regression is convex (zero local minima) and lightning fast, but it only models linear one-step transitions in the 8D signature space. It excels at detecting immediate structural breaks, volatility shocks, and trend/chop transitions, while non-linear multi-horizon temporal patterns (`t+1`, `t+2`, `t+4`) are delegated to the Neural JEPA in Chapter 6.
3. **Expanding-Window Inertia:** Because `xtx`, `xty`, and Welford's `mean`/`m2` accumulate over the entire causal prefix `bars[0..=t]`, a multi-month backtest gradually builds inertia in $W$. This is a feature for preventing overfitting to a 20-bar noise burst, but it means `RustJepaModel` adapts smoothly rather than instantaneously to secular volatility shifts—another reason we pair it with the 90-minute-retrained Neural JEPA and Regime Playbook.
4. **Degenerate Exchange Candles:** Exchange maintenance windows can emit flat or zero-volume bars. Never remove the `+ 1.0` volume smoothing or the `sanitize()` finiteness clamps; a single `NaN` entering `xtx` would poison every subsequent Gauss-Jordan solve for the rest of the session.

---

## 5.7 Builder's Checklist

- [ ] **Capture order-of-events, not just net displacement.** Implement Depth-2 Path Signatures (`sig2_pv`, `sig2_vp`) and signed Lévy Area (`0.5 * (sig2_pv - sig2_vp)`) to distinguish volume-led absorption from price-led exhaustion.
- [ ] **Enforce strict $j < k$ accumulation.** Update `sig2_pv` and `sig2_vp` *before* incrementing `cum_p` and `cum_v`, and write a unit test that mutates future bars (`i > t`) to prove past outputs remain bit-for-bit identical.
- [ ] **Standardize strictly causally with Welford's algorithm.** Ban dataset-wide `StandardScaler` from all backtesting and live pipelines.
- [ ] **Score before updating your online predictor.** Fit $W$ on `bars[0..=t-1]`, score bar `t`, and only then fold $(z_{t-1} \rightarrow z_t)$ into $X^\top X$ and $X^\top Y$.
- [ ] **Use deterministic micro-jitter instead of RNG.** Keep your entire baseline JEPA core 100% deterministic, zero-BBO, and direction-agnostic across LONG and SHORT regimes.

---

## 5.8 Review Questions

1. In our 3-bar worked example, why did Case 1 (volume spikes first, price rises second) produce `levy_area_pv = -0.214965` while Case 2 (price rises first, volume spikes second) produced `+0.214965`, even though `sig1_price`, `sig1_vol`, `efficiency_ratio`, and `realized_vol` were identical?
2. How does a single Day-80 flash crash corrupt Day-10 backtest signals if you use global z-score normalization instead of online Welford standardization?
3. Why does `accumulate_transition` add `2.0 * delta[i] * delta[j]` to `xtx` without modifying `xty`?
4. What happens in `RustJepaModel::fit_and_evaluate` if a bar arrives with `volume = 0.0` or `close = NaN`?

---

# Chapter 6: Neural JEPA on Apple Silicon MPS

> *"Train in Python where PyTorch shines; execute in Rust where latency, memory safety, and determinism rule. Never let your training framework touch your live order loop."*

---

## 6.1 The Failure Mode: Cloud ML Pipelines & Live Python Fragility

Once a quant team moves beyond linear models like Chapter 5's Pure-Rust Ridge JEPA, they almost always fall into an operational trap. They rent a cloud GPU instance, wire up a sprawling Docker/Airflow pipeline, and deploy a PyTorch inference server inside their live trading stack.

Within thirty days, three hidden costs surface and begin bleeding real capital:

1. **Inference-Time Fragility:** A Python garbage-collection pause, a PyTorch/CUDA driver mismatch, an out-of-memory kill, or a dead local HTTP microservice stalls the live bot right when Bitcoin moves 3% in two minutes.
2. **Backtest-to-Live Feature Skew:** The Python training script computes ATR, EMA slopes, or Kaufman efficiency one way, while the live execution bot computes them slightly differently—silently invalidating every backtest metric.
3. **Representation Collapse:** Naive self-supervised neural JEPAs without proper regularization discover a trivial shortcut: the encoder outputs the exact same constant vector $z = c$ for every input candle window. The latent prediction loss $\|z_{\text{pred}} - z_{\text{target}}\|^2$ drops to `0.0000`, the training dashboard looks magnificent, and the model emits completely useless trading signals.

JEPA Trader takes a radically simpler, battle-tested approach: **local 90-minute retraining on Apple Silicon MPS** (`jepa_trainer/train_neural_jepa.py`, `StartInterval: 5400`), exporting a single compact, versioned, auditable JSON artifact (`config/neural_jepa_capability.json`) that the compiled Rust engine hot-reloads with zero downtime. Python never touches an exchange API key, never places an order, and never sits in the live execution path.

---

## 6.2 The Core Concept: `DeepTemporalTransformerJEPA v2`

Our neural architecture in `jepa_trainer/train_neural_jepa.py` is a **6-Layer Pre-Norm Causal Transformer** (`d_model=192`, `nhead=6`, `num_layers=6`, `seq_len=32`, `latent_dim=16`) trained jointly across `5m`, `15m`, and `30m` `BTCUSDT` candles from `bars.sqlite3` using learned timeframe embeddings (`5m=0`, `15m=1`, `30m=2`).

Why train one shared backbone across three timeframes instead of three separate networks? Because financial time series are data-starved. Sharing a single Transformer across `5m`, `15m`, and `30m` candles triples the effective sample size and forces the network to learn scale-invariant market structure (breakout ignition, volatility compression, mean-reverting exhaustion) rather than memorizing timeframe-specific noise.

Four architectural choices make this JEPA work on noisy crypto OHLCV data:

1. **Rotary Positional Embeddings (RoPE) & SwiGLU FFN:** Instead of fixed sinusoidal positional encodings, RoPE rotates query and key vectors by relative bar-to-bar angles, preserving exact translation invariance across the 32-bar causal window. SwiGLU gated feed-forward layers improve gradient flow in deep pre-norm blocks.
2. **EMA Target Encoder (Cosine Momentum `0.996 -> 0.999`):** Following Yann LeCun's I-JEPA / V-JEPA paradigm, we do *not* ask the network to predict raw future closing prices (which forces the model to waste capacity on unpredictable tick noise). Instead, the online context encoder predicts the abstract 16D latent representations produced by a slowly moving Exponential Moving Average (EMA) copy of itself at three future horizons: **`t+1`, `t+2`, and `t+4`**.
3. **VICReg Regularization (Variance + Invariance + Covariance):** Explicitly penalizes low per-dimension variance and off-diagonal feature correlation across the 16D latent space, mathematically preventing representation collapse.
4. **Strictly Trading-Useful Heads (Combined LONG + SHORT):** Rather than generic reconstruction heads, the 16D latent vector feeds four symmetric, direction-agnostic trading heads:
   - **4-Class Regime Head (`regime_4_head`):** `TrendingUp`, `TrendingDown`, `MeanReverting`, `HighVolChop` (plus backwards-compatible 3-class `regime_logits`).
   - **Candle Continuation Head (`continuation_head`):** `candle_continuation_prob` in `[0, 1]`, trained symmetrically on `(cur_sign * next_sign) > 0` so LONG and SHORT continuation are weighted identically.
   - **Epistemic Uncertainty Head (`uncertainty_head`):** Calibrated to multi-horizon latent prediction error.
   - **Counterfactual Risk Heads (`cf_head`):** Predicts `entry`, `exit`, `exposure_grid`, and `drawdown` probabilities symmetrically across LONG and SHORT moves.
   - **Precision-First Fakeout & Fast-Exit Heads:** Calibrated on a blind 30% out-of-sample split (covered in full mathematical detail in Chapter 7).

---

## 6.3 Failure Autopsy: Representation Collapse & How VICReg Prevents It

If you build a neural JEPA from scratch without reading the fine print, you will hit **representation collapse** on your very first training run. Here is how it happens and how `vicreg_loss` in `train_neural_jepa.py` stops it cold.

### The Collapse Mechanism
In a Joint-Embedding Predictive Architecture, we have a context encoder $f_\theta(x_t) \rightarrow z_t$, a predictor $g_\phi(z_t) \rightarrow \hat{z}_{t+h}$, and a target encoder $f_{\bar{\theta}}(x_{t+h}) \rightarrow z_{t+h}$. If you minimize only the prediction error:

$$\mathcal{L}_{\text{inv}} = \text{SmoothL1}\left(\hat{z}_{t+h}, \, \text{stopgrad}(z_{t+h})\right)$$

then gradient descent quickly realizes that if $f_\theta$ maps *every* candle window to the zero vector $\mathbf{0} \in \mathbb{R}^{16}$, then $z_{t+h} = \mathbf{0}$, $\hat{z}_{t+h} = \mathbf{0}$, and $\mathcal{L}_{\text{inv}} = 0.0$. Even with an EMA target encoder and `stopgrad`, noisy financial data provides weak gradients, so the latent dimensions gradually shrink toward a low-rank 1D or 2D subspace (dimensional collapse).

### The Mathematical Fix: VICReg (`vicreg_loss`)
In `jepa_trainer/train_neural_jepa.py`, we pair the EMA target encoder with **VICReg** (Bardes et al., 2022), which adds two geometric constraints to the invariance loss:

$$\mathcal{L}_{\text{VICReg}} = \underbrace{1.0 \cdot \mathcal{L}_{\text{inv}}}_{\text{Prediction Accuracy}} + \underbrace{0.25 \cdot \mathcal{L}_{\text{var}}}_{\text{Anti-Collapse}} + \underbrace{0.04 \cdot \mathcal{L}_{\text{cov}}}_{\text{Decorrelation}}$$

1. **Variance Term ($\mathcal{L}_{\text{var}}$):** Computes the batch standard deviation $\sigma_j = \sqrt{\text{Var}(z_{:, j}) + 10^{-4}}$ for each of the $d = 16$ latent dimensions and applies a hinge penalty $\frac{1}{d}\sum_{j=1}^{d} \max(0, 1.0 - \sigma_j)$. If any latent dimension tries to collapse toward a constant ($\sigma_j < 1.0$), it incurs an immediate linear penalty.
2. **Covariance Term ($\mathcal{L}_{\text{cov}}$):** Computes the $16 \times 16$ empirical covariance matrix $C$ of the centered batch embeddings and penalizes the sum of squared off-diagonal entries: $\frac{1}{d} \sum_{i \neq j} C_{ij}^2$. This prevents all 16 dimensions from encoding the exact same redundant feature (e.g., 16 copies of ATR), forcing the 16D latent vector to span 16 orthogonal axes of market information.

Look at a real exported `latent_vector` from `config/neural_jepa_capability.json` (`30m` timeframe):
```json
"latent_vector": [
  0.265642, 2.179451, 1.035513, 1.141528, 0.486182, -2.494249,
  3.346841, -1.370825, -0.35279, 1.481024, -2.454622, -3.282608,
  -2.009551, -2.078935, -1.945184, 3.457614
]
```
Notice the healthy spread across all 16 dimensions—spanning roughly `[-3.28, +3.46]` with zero dead or collapsed coordinates.

---

## 6.4 Worked Numerical Example: Causal Train/Val Purging & Multi-Horizon Alignment

A subtle source of leakage in sequence models is **overlapping window contamination** across the train/validation boundary. Let us trace the exact index arithmetic used by `prepare_timeframe_samples` in `jepa_trainer/train_neural_jepa.py`.

Suppose we have `1,000` closed `15m` candles (`len(feat_rows) = 1000`), sequence length `seq_len = 32`, and multi-horizon targets `HORIZONS = (1, 2, 4)` (`max_h = 4`).

1. **80/20 Causal Split Index:**
   $$\text{split\_idx} = \lfloor 1000 \times 0.8 \rfloor = 800$$
   Feature normalization (`mean` and `std`) is computed **strictly** on `raw_features[:800]`, then applied to the full tensor and clamped to `[-8.0, 8.0]`. Bars `800..999` never influence the scaler.
2. **Sliding Windows (`build_windows`):**
   Unfolding 1,000 rows with `seq_len = 32` yields $1000 - 32 + 1 = 969$ windows. Because we must predict up to `t + 4`, we have `n_samples = 969 - 4 = 965` usable context-target tuples. Window `0` covers bars `[0..31]` (ending at bar `31`), and its `t+4` target window covers bars `[4..35]` (ending at bar `35`).
3. **Purge Gap (`purge_gap = seq_len + max_h = 36`):**
   If we naively started validation at the very next sample after `train_n`, the validation context window would share 31 of its 32 bars with the final training window! Instead, `prepare_timeframe_samples` enforces:
   - `train_n`: only samples whose `t + max_h` target ends strictly before `split_idx = 800` (so the last training window ends at bar `795`, and its `t+4` target ends at bar `799`).
   - `val_start = train_n + 36`: skips 36 samples so the very first validation window begins at bar `800`—having **zero overlapping bars** with any training input or target.

This is Marcos López de Prado's **purged time-series split** implemented in ten lines of PyTorch.

---

## 6.4.1 The 16 Strictly Causal Features & Symmetric Counterfactual Targets

One of the most common mistakes in financial deep learning is feeding raw, unnormalized OHLCV prices into a Transformer. Because Bitcoin traded at `$16,000` in late 2022 and above `$90,000` in 2025–2026, raw price levels are non-stationary and cause neural networks to memorize historical price ranges rather than structural market dynamics.

In `build_causal_dataset` (`jepa_trainer/train_neural_jepa.py`), every bar is transformed into **16 strictly causal, scale-invariant features** computed in a single forward pass with zero future lookahead and zero BBO data:

1. **Multi-Horizon Log Returns (`ret1`, `ret3`):** $\ln(C_t / C_{t-1})$ and $\ln(C_t / C_{t-3})$ capture immediate directional impulse and short-term follow-through.
2. **Volatility & Range Scaling (`range_pct`, `atr_pct`):** Bar high-low range divided by close and 14-bar Wilder-smoothed ATR divided by close. Every subsequent directional feature is normalized against this volatility regime.
3. **Trend & Mean-Reversion Geometry (`ema_slope`, `price_vs_slow`):** Fast EMA (`alpha = 2/13`) minus slow EMA (`alpha = 2/27`) normalized by `ema_slow`, paired with current close displacement from `ema_slow`.
4. **8-Bar Kaufman Directional Efficiency (`efficiency`):** Net 8-bar absolute displacement divided by the sum of bar-to-bar absolute path lengths—measuring whether the last 8 candles moved in a straight line (trend) or sawtoothed (chop).
5. **Candle Conviction & Microstructure Ratios:** Body-to-range conviction, upper/lower wick rejection ratios, log volume surprise relative to `raw_vol_ema`, and realized return variance (`ret_sq_ema`).

Equally important is how `prepare_timeframe_samples` constructs the **combined LONG + SHORT counterfactual risk targets** (`cf_target`) without any directional bias:

```python
# jepa_trainer/train_neural_jepa.py
# Combined LONG+SHORT symmetric candle continuation target
next_sign = torch.sign(next_ret)
y_cont = ((cur_sign * next_sign) > 0.0).float().unsqueeze(-1)

# Combined LONG+SHORT counterfactual targets (magnitude-symmetric)
entry_target = (next_ret.abs() > (cur_atr * 0.35)).float()
exit_target = (
    ((cur_ret * next_ret) < 0.0) & (next_ret.abs() > (cur_atr * 0.25))
).float()
exposure_target = 1.0 - (cur_atr * 25.0).clamp(0.0, 1.0)
dd_target = (cur_ret.abs() * 2.0 + cur_range * 0.5).clamp(0.0, 1.0)
```

Look at the mathematical symmetry in those four lines:
- `entry_target` fires whenever `|next_ret| > 0.35 * cur_atr`—treating an upward breakout and a downward breakdown identically.
- `exit_target` fires whenever the next bar reverses sign (`cur_ret * next_ret < 0`) with magnitude exceeding `0.25 * cur_atr`—protecting both LONG and SHORT positions symmetrically.
- `exposure_target` smoothly scales down recommended exposure as `cur_atr` expands, acting as a volatility-targeting prior.

### Production Artifact Anatomy (`config/neural_jepa_capability.json`)

When training finishes on Apple Silicon MPS, `train_neural_jepa.py` atomically writes `config/neural_jepa_capability.json` under `"schema_version": "neural-jepa-capability-v1"`. Inspecting a live snapshot reveals the exact contract between Python and Rust:

- **`decision_ts` & `available_ts`:** Explicit Unix timestamps (e.g., `1798376400`) proving when the latest closed candle was encoded, preventing stale-model silent failures.
- **`timeframe_capabilities` (`5m`, `15m`, `30m`):** Each timeframe carries its own 16D `latent_vector`, scalar `uncertainty` (e.g., `0.315` on `5m`, `0.340` on `15m`, `0.285` on `30m`), `regime_4_logits`, softmax `regime_4_probs`, `candle_continuation_prob`, and `counterfactual` risk vector (`entry`, `exit`, `exposure_grid`, `drawdown`).
- **`fakeout_models` & `fast_exit_models`:** Self-contained, pure-math weight matrices (`weights`, `w1`, `b1`, `w2`, `b2`, `mean`, `std`, `temperature`, `threshold`, `enabled`) plus blind 30% OOS audit statistics (`oos_precision`, `oos_fpr`, `oos_samples`) so any human operator or automated monitor can inspect *why* a gate is enabled or abstaining.

Because the entire artifact is plain JSON (~40 KB), it can be diffed in Git, archived per day, and audited without loading a single PyTorch checkpoint.

### Case Study: Reading Multi-Timeframe Regime Divergence in Production

Look closely at the three timeframe blocks in our real production snapshot of `config/neural_jepa_capability.json`:

| Timeframe | Dominant 4-Class Regime | Probability | Uncertainty | `candle_continuation_prob` | Counterfactual `exposure_grid` | Counterfactual `drawdown` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`5m`** | `TrendingDown` | `90.14%` | `0.315` | `0.443` | `0.856` | `0.058` |
| **`15m`** | `TrendingUp` | `66.53%` | `0.340` | `0.442` | `0.906` | `0.098` |
| **`30m`** | `MeanReverting` | `96.92%` | `0.285` | `0.452` | `0.922` | `0.060` |

Notice what a naive single-timeframe bot misses here:
1. On the **`30m`** structural chart, Bitcoin is overwhelmingly `MeanReverting` (`96.92%`) with low epistemic uncertainty (`0.285`) and high recommended `exposure_grid` (`0.922`).
2. Inside that `30m` range, the **`15m`** leg pushed upward (`TrendingUp`, `66.53%`, elevated `drawdown` risk `0.098`), while the **`5m`** microstructure just rolled over into a sharp `TrendingDown` pullback (`90.14%`).
3. Across all three timeframes, `candle_continuation_prob` sits below `0.50` (`0.442–0.452`), warning that chasing extended breakout candles has negative short-term follow-through—favoring mean-reversion or disciplined pullback entries over breakout chasing.

Because `DeepTemporalTransformerJEPA v2` encodes all three timeframes through the same shared Transformer backbone using learned timeframe embeddings (`5m=0`, `15m=1`, `30m=2`), these probabilities live in a unified, calibrated representation space rather than three incompatible, separately trained models.

---

## 6.5 How It Works in JEPA Trader: Architecture & Line-by-Line Code Walkthrough

The boundary between Python training and Rust execution is a single, versioned JSON contract (`neural-jepa-capability-v1`):

```text
  [Daily macOS LaunchAgent on Apple Silicon MPS]
                       |
                       v
  +---------------------------------------------------------+
  | jepa_trainer/train_neural_jepa.py                       |
  | - Seeded deterministic PyTorch (torch.manual_seed(42))  |
  | - Reads bars.sqlite3 (5m, 15m, 30m BTCUSDT OHLCV)       |
  | - 16 strictly causal features (zero BBO, zero lookahead)|
  | - Purged 80/20 split + VICReg + EMA Target Encoder      |
  | - Calibrates Fakeout & Fast-Exit heads on blind 30% OOS |
  +---------------------------+-----------------------------+
                              |  atomic write
                              v
  +---------------------------------------------------------+
  | config/neural_jepa_capability.json                      |
  | - latent_vector (16D) & per-timeframe capabilities      |
  | - regime_4_probs (TrendingUp/Down/MeanReverting/Chop)   |
  | - fakeout_models (5m/15m/30m x long/short)              |
  | - fast_exit_models (2-layer MLP weights w1, b1, w2, b2) |
  +---------------------------+-----------------------------+
                              |  mtime check (zero downtime)
                              v
  +---------------------------------------------------------+
  | Rust Engine (rust_jepa.rs: FAKEOUT_CACHE OnceLock)      |
  | - Checks file mtime behind Mutex                        |
  | - Hot-reloads weights into standalone_backtester,       |
  |   paper_bot, and live_bot with zero restarts            |
  +---------------------------------------------------------+
```

### Walkthrough 1: Multi-Timeframe Encoding & Fusion (`train_neural_jepa.py`)

Look at `encode()` and `vicreg_loss()` in `jepa_trainer/train_neural_jepa.py`:

```python
# jepa_trainer/train_neural_jepa.py
def encode(self, x: torch.Tensor, tf_id: torch.Tensor) -> torch.Tensor:
    # 1. Project 16 causal features -> 192D and add learned timeframe embedding (5m/15m/30m)
    h = self.input_proj(x) + self.tf_emb(tf_id).unsqueeze(1)
    # 2. Pass through 6 Pre-Norm Causal RoPE + SwiGLU Transformer blocks
    for blk in self.blocks:
        h = blk(h, self.rope_cos, self.rope_sin)
    h = self.final_norm(h)
    # 3. Blend most-recent bar representation (65%) with window context mean (35%)
    fused = 0.65 * h[:, -1, :] + 0.35 * h.mean(dim=1)
    return self.latent_proj(fused)
```

Notice the `0.65 * h[:, -1, :] + 0.35 * h.mean(dim=1)` fusion: weighting the latest closed bar at 65% gives the model sharp responsiveness to immediate breakout or reversal candles, while the 35% mean-pool preserves the broader 32-bar structural regime context.

And here is the exact `vicreg_loss` implementation:

```python
# jepa_trainer/train_neural_jepa.py
def vicreg_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    sim_weight: float = 1.0,
    var_weight: float = 0.25,
    cov_weight: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Invariance: Huber/SmoothL1 loss resists extreme crypto wick outliers
    inv_loss = F.smooth_l1_loss(z_pred, z_target)

    # Variance: keep per-dimension std >= 1.0 to prevent collapse
    std_pred = torch.sqrt(z_pred.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std_pred).mean()

    # Covariance: penalize off-diagonal correlations to keep 16D orthogonal
    n, d = z_pred.shape
    z_centered = z_pred - z_pred.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / max(n - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / d

    total = sim_weight * inv_loss + var_weight * var_loss + cov_weight * cov_loss
    return total, inv_loss
```

### Walkthrough 2: Zero-Downtime `mtime` Hot-Reloading in Rust (`rust_jepa.rs`)

When the 90-minute macOS `LaunchAgent` (`StartInterval: 5400`) finishes training on Apple Silicon MPS, it writes the updated `neural_jepa_capability.json`. The Rust trading engine does not need to be restarted—which is critical when `live_bot` or `paper_bot` is actively managing an open leveraged position.

Instead, `load_cached_capability_models()` in `crates/engine/src/rust_jepa.rs` checks the file's modification timestamp (`mtime`) behind a process-wide `OnceLock<Mutex<CachedFakeoutModels>>`:

```rust
// crates/engine/src/rust_jepa.rs
fn load_cached_capability_models() -> (
    HashMap<String, TimeframeFakeoutModels>,
    HashMap<String, TimeframeFastExitModels>,
) {
    // 1. Prefer runtime_dir (user Application Support), fall back to repo config/
    let candidates = [
        tr_data::runtime_dir().join("neural_jepa_capability.json"),
        PathBuf::from("config/neural_jepa_capability.json"),
    ];
    let Some(path) = candidates.into_iter().find(|p| p.exists()) else {
        // Fail-closed: if no JSON exists, return empty maps -> all ML gates abstain
        return (HashMap::new(), HashMap::new());
    };
    let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    let cache = FAKEOUT_CACHE.get_or_init(|| {
        Mutex::new(CachedFakeoutModels {
            path: None,
            mtime: None,
            models: HashMap::new(),
            fast_exit: HashMap::new(),
        })
    });
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    // 2. Fast path: if path and mtime are unchanged, return cached weights (zero disk read)
    if guard.path.as_ref() == Some(&path) && guard.mtime == mtime {
        return (guard.models.clone(), guard.fast_exit.clone());
    }
    // 3. Hot-reload only when file changed; ignore corrupted/partial JSON safely
    if let Ok(raw) = std::fs::read_to_string(&path)
        && let Ok(parsed) = serde_json::from_str::<CapabilityFakeoutFile>(&raw)
    {
        guard.path = Some(path);
        guard.mtime = mtime;
        guard.models = parsed.fakeout_models;
        guard.fast_exit = parsed.fast_exit_models;
    }
    (guard.models.clone(), guard.fast_exit.clone())
}
```

Look at the **fail-closed resilience** built into those 25 lines:
- If the JSON file is missing, it returns empty maps, and every ML gate automatically abstains.
- If the mutex was poisoned by an unrelated thread panic, `.unwrap_or_else(|e| e.into_inner())` recovers cleanly instead of crashing the bot.
- If the training script crashes mid-write and leaves truncated JSON on disk, `serde_json::from_str` returns `Err`, and the engine simply keeps its last known good cached weights!

---

## 6.6 Trade-Offs & Pitfalls

1. **90-Minute Cadence vs. Intraday Regime Shocks:** A 90-minute MPS retrain (`StartInterval: 5400`) adapts smoothly to intraday and weekly volatility shifts, but it will not retrain mid-flash-crash. That is why the Neural JEPA is paired with the always-on Pure-Rust JEPA (Chapter 5) and hard stop-loss / daily loss guardrails (Chapter 12).
2. **MPS Floating-Point Nuances:** Apple Silicon MPS is fast and energy-efficient for a 6-layer `d_model=192` Transformer, but GPU matrix multiplications can exhibit tiny non-associative rounding differences across macOS updates. We seed PyTorch (`torch.manual_seed(42)`) during training, and because **all live and backtest inference runs in pure Rust `f64` math** on the exported JSON weights, replay determinism in the trading engine is 100% guaranteed.
3. **Multi-Timeframe Freshness:** Look at `config/neural_jepa_capability.json`: each timeframe (`5m`, `15m`, `30m`) records its own `decision_ts` (e.g., `5m: 1798379100`, `15m: 1798378200`, `30m: 1798376400`). Notice how in that real snapshot, `5m` reads `TrendingDown` (`0.901`), `15m` reads `TrendingUp` (`0.665`), and `30m` reads `MeanReverting` (`0.969`). Multi-timeframe disagreement is normal in crypto—never silently overwrite a `5m` signal with a stale `30m` timestamp without checking `decision_ts`.
4. **Zero-BBO Discipline:** Every one of the 16 input features in `build_causal_dataset` is derived purely from closed OHLCV candles. Never add live order-book BBO features to a model trained on historical candles unless you have tick-exact historical BBO archives—and even then, our hard architecture rule forbids BBO gating entirely.

---

## 6.7 Builder's Checklist

- [ ] **Decouple GPU training from live execution.** Run PyTorch training as a scheduled local job (e.g., macOS `LaunchAgent` on Apple Silicon MPS) and export a compact, versioned JSON artifact.
- [ ] **Prevent representation collapse.** Pair an EMA Target Encoder (cosine momentum `0.996 -> 0.999`) with VICReg (Variance, Invariance, Covariance) regularization.
- [ ] **Purge your train/validation boundary.** Leave a gap of at least `seq_len + max_horizon` bars between training and validation windows so zero candles overlap.
- [ ] **Train across timeframes with learned embeddings.** Sharing a single Transformer backbone across `5m`, `15m`, and `30m` triples effective sample size and improves regime generalization.
- [ ] **Hot-reload via `mtime` in your compiled engine.** Check file modification timestamps behind a mutex so updated weights take effect without restarting open-position bots, and fail closed on missing or malformed JSON.

---

## 6.8 Review Questions

1. Why does `DeepTemporalTransformerJEPA v2` use an EMA Target Encoder and VICReg regularization instead of predicting raw future closing prices?
2. In `prepare_timeframe_samples`, why is `purge_gap = seq_len + max_h` required between the training split and the validation split?
3. What happens in `load_cached_capability_models()` if the 90-minute Python training script crashes mid-write and leaves a half-written `neural_jepa_capability.json` file on disk?
4. Why does `encode()` fuse `0.65 * h[:, -1, :] + 0.35 * h.mean(dim=1)` instead of using only the final token `h[:, -1, :]`?

---

# Chapter 7: Precision-First Fakeout & Fast-Exit Gates

> *"In algorithmic trading, a false alarm is not a harmless statistics error—it is a winning trade you refused to take, or a good position you panicked out of at the bottom."*

---

## 7.1 The Failure Mode: Over-Eager ML Filters That Destroy Edge

Many algorithmic traders build a solid rules-based strategy, notice that 40% to 50% of its trades are losers, and decide to bolt on a machine learning "filter" to block the bad trades.

They label historical trades as `1 = loser (fakeout)` and `0 = winner`, train a gradient-boosted tree or neural classifier, pick the textbook `0.50` probability threshold, and watch the in-sample equity curve skyrocket. Then they turn the filter on in paper or live trading, and performance *collapses*.

Why? Because **false positives in a trade filter are asymmetric and brutally expensive**.

### Failure Autopsy: The Asymmetric EV Cost of an Uncalibrated Filter

Let us run the exact expected-value math on a typical combined LONG + SHORT breakout strategy on `BTCUSDT`:

- **Base Strategy (No ML Filter):** 100 trades.
  - 45 winners averaging `+$200` (`+$9,000` gross profit)
  - 55 losers averaging `-$100` (`-$5,500` gross loss)
  - **Net PnL:** **`+$3,500`** (`+$35.00` EV per trade, Profit Factor `1.64`).

Now bolt on an uncalibrated "Fakeout Filter" with **60% precision** and a **30% False Positive Rate (FPR)** (meaning it correctly vetoes 30% of losers, wait—even more generously, suppose it catches 40% of losers at a 30% FPR on winners):
- **True Positives (Losers vetoed):** `20` losers blocked $\rightarrow$ saves `+$2,000` in avoided losses.
- **False Positives (Winners vetoed):** `30% × 45 = 13.5` ($\approx 14$) winners blocked $\rightarrow$ destroys **`-$2,800`** in missed profits!
- **Filtered Strategy Net PnL:** `$3,500 + $2,000 - $2,800 = +$2,700`.

Even though the filter has a respectable **59% precision** (`20 / 34`) and **improved the win rate**, it **destroyed $800 (23%) of the strategy's net profit!** Why? Because your average winner (`+$200`) is twice the size of your average loser (`-$100`). Every false positive costs you `2R`, while every true positive only saves `1R`. To break even on a `2:1` payoff strategy, a pre-entry veto gate needs precision strictly above `66.7%`—and to add meaningful risk-adjusted edge after fees and estimation variance, it needs **$\ge 75\text{–}80\%$ precision and $\le 10\%$ FPR on blind out-of-sample data**.

The exact same asymmetry applies to post-entry early-exit models: if a fast-exit classifier panics out of normal 1-ATR post-entry pullbacks, it converts future `+$200` take-profit winners into locked-in `-$60` losses.

The lesson is non-negotiable: **every ML gate must abstain by default.** Unless a gate proves high precision and low false positive rate on a **blind 30% out-of-sample (OOS) split**, it must export `"enabled": false` and stay completely out of the way.

---

## 7.2 The Core Concept: Blind 30% OOS Calibration & Abstain-by-Default

In JEPA Trader, every ML gate—both the pre-entry **Fakeout Gate** (10-feature temperature-scaled logistic head) and the post-entry **Fast-Exit Head** (2-layer `6 -> 16 -> 1` ReLU MLP)—is trained and calibrated separately for each timeframe (`5m`, `15m`, `30m`) and each direction (`long` and `short`, preserving our combined LONG + SHORT architecture).

Before any head is allowed to activate (`"enabled": true`), `jepa_trainer/train_neural_jepa.py` fits temperature scaling $T$ on the validation logits and sweeps candidate probability thresholds $\tau \in [0.50, 0.95]$ on the **blind 30% OOS holdout**, enforcing two hard statistical bars:

1. **OOS Precision $\ge 75\text{–}80\%$:** When the gate fires, it must be right at least three-quarters of the time.
2. **OOS False Positive Rate (FPR) $\le 10\%$:** It must veto fewer than 10% of genuine winners (or cut fewer than 10% of recovering trades).

If no threshold satisfies both constraints on the blind 30% OOS split, the trainer writes `"enabled": false` and `"threshold": 0.99`.

Look at a real production snapshot from `config/neural_jepa_capability.json`:

| Gate Type | Timeframe & Side | `enabled` | `threshold` | `oos_precision` | `oos_fpr` | `oos_cuts / vetoes` | `oos_samples` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Entry Fakeout** | `5m` `long` | `false` | `0.99` | `0.00%` | `0.00%` | `0` | `282` |
| **Pre-Entry Fakeout** | `5m` `short` | `false` | `0.99` | `0.00%` | `0.00%` | `0` | `282` |
| **Pre-Entry Fakeout** | `15m` / `30m` (both) | `false` | `0.99` | `0.00%` | `0.00%` | `0` | `—` |
| **Post-Entry Fast-Exit** | `5m` `short` | **`true`** | `0.65` | **`93.48%`** | **`6.82%`** | `46` | `227` |
| **Post-Entry Fast-Exit** | `15m` `long` | **`true`** | `0.61` | **`>= 75%`** | **`<= 10%`** | `active` | `calibrated` |

That table is the gold standard of honest quantitative engineering:
- All six pre-entry fakeout heads failed to clear the blind OOS precision/FPR bar, so **every single one abstained automatically** (`enabled: false`).
- Meanwhile, the post-entry `5m` `short` Fast-Exit MLP proved **93.48% OOS precision** with only **6.82% OOS FPR** across 227 blind OOS samples (`46` cuts), earning `"enabled": true`.

Why is post-entry fast-exit consistently easier to calibrate than pre-entry fakeout detection? Because pre-entry, you only see the setup candle; post-entry, after 1 to 3 bars, the market has already revealed how price reacted to your exact entry level (whether it printed any Maximum Favorable Excursion or immediately stalled underwater).

---

## 7.3 Worked Numerical Example: Exact 2-Layer MLP Forward Pass (`6 -> 16 -> 1`)

Let us trace an exact, hand-worked forward pass of `evaluate_calibrated_fast_exit` in `crates/engine/src/rust_jepa.rs` using the real exported `5m` `short` weights from `config/neural_jepa_capability.json`.

### Scenario: Underwater `5m` SHORT Trade at Bar 2
Suppose our combined LONG + SHORT bot enters a **SHORT** position on `BTCUSDT` (`interval_minutes = 5`, `is_short = true`) at `entry_price = $90,000.00` (filled at `current_price` + slippage, zero BBO). Current 14-bar `atr = $200.00`.

Two bars later (`bars_held = 2`, within `max_bars_held = 3`):
- `bar_open = $90,040.00`, `bar_close = $90,120.00` *(price pushed up against our short)*
- `best_fav_price = $89,990.00` *(barely dipped $10 in our favor)*
- `worst_adv_price = $90,150.00` *(spiked $150 against us)*

### Step 1: Compute the 6 Directional Features (`sign = -1.0` for SHORT)
1. **Unrealized PnL in ATR (`unr`):**
   $$\text{unr} = (-1.0) \times \frac{90120 - 90000}{200} = -0.600 \quad (\text{underwater } < 0 \Rightarrow \text{continue})$$
2. **Maximum Favorable Excursion (`mfe`):**
   $$\text{mfe} = (-1.0) \times \frac{89990 - 90000}{200} = +0.050$$
3. **Maximum Adverse Excursion (`mae`):**
   $$\text{mae} = (-1.0) \times \frac{90000 - 90150}{200} = +0.750$$
4. **Hold-Time Ratio (`bars_ratio`):**
   $$\text{bars\_ratio} = \frac{2}{3} = 0.6667$$
5. **Directional Bar Body (`bar_dir_body`):**
   $$\text{bar\_dir\_body} = (-1.0) \times \frac{90120 - 90040}{200} = -0.400$$
6. **Failed Reclaim Flag (`failed_reclaim`):**
   Since `mfe = 0.050 < 0.15` AND `unr = -0.600 < -0.10`, `failed_reclaim = 1.0`.

So our clamped raw input vector is:
$$\text{raw} = [-0.600, \; 0.050, \; 0.750, \; 0.6667, \; -0.400, \; 1.000]$$

### Step 2: Z-Score Standardization Using Exported `mean` & `std`
Using the exact `mean` and `std` arrays from `config/neural_jepa_capability.json` (`5m` `short`):
- `mean = [-0.347633, 0.334754, 0.636084, 0.484877, -0.270760, 0.310019]`
- `std  = [ 0.227209, 0.277336, 0.222001, 0.259066,  0.316990, 0.462501]`

Computing $z_j = \text{clamp}\left((\text{raw}_j - \text{mean}_j) / \text{std}_j, -10, 10\right)$:
- $z_0 = (-0.600 - (-0.347633)) / 0.227209 = \mathbf{-1.1107}$ *(deeper underwater than average)*
- $z_1 = (0.050 - 0.334754) / 0.277336 = \mathbf{-1.0267}$ *(much weaker MFE than average)*
- $z_2 = (0.750 - 0.636084) / 0.222001 = \mathbf{+0.5131}$ *(worse MAE than average)*
- $z_3 = (0.6667 - 0.484877) / 0.259066 = \mathbf{+0.7018}$
- $z_4 = (-0.400 - (-0.270760)) / 0.316990 = \mathbf{-0.4077}$ *(bearish-for-short adverse candle)*
- $z_5 = (1.000 - 0.310019) / 0.462501 = \mathbf{+1.4918}$ *(failed reclaim triggered!)*

### Step 3: 16-Neuron ReLU Hidden Layer & Output Logit
For each hidden neuron $h \in \{0, \dots, 15\}$:
$$a_h = \max\left(0, \; b_{1,h} + \sum_{j=0}^{5} W_{1,h,j} \, z_j\right)$$
Then the raw output logit is:
$$\text{logit} = b_2 + \sum_{h=0}^{15} w_{2,h} \, a_h$$
where `b2 = 0.310246`. Suppose the weighted sum of active ReLU neurons yields $\text{logit} = +2.45$, and the calibrated temperature is $T = 2.0$:

### Step 4: Temperature-Scaled Sigmoid & Threshold Decision
$$\text{cut\_prob} = \frac{1}{1 + \exp\left(-\text{clamp}(\text{logit} / T, -30, 30)\right)} = \frac{1}{1 + e^{-1.225}} \approx \mathbf{0.7729}$$

Because `cut_prob = 0.7729 >= threshold (0.65)`, `evaluate_calibrated_fast_exit` returns `(0.7729, true)`. The engine immediately emits a **reduce-only** market exit at `current_price` + slippage, capping the loss at `-0.60 ATR` instead of riding a failed short all the way to a `-2.0 ATR` stop-loss.

---

## 7.3.1 Temperature Scaling & The 10 Pre-Entry Fakeout Features

Why do both `FastExitMlpModel` and `FakeoutDirectionModel` include a learned `temperature` parameter $T$ alongside `weights` and `bias`?

Modern neural networks and regularized logistic heads are notoriously **miscalibrated**: they produce extreme logits ($\pm 6.0$) that map through a standard sigmoid $\sigma(z) = 1 / (1 + e^{-z})$ to probabilities like `0.997` even when their true out-of-sample accuracy is only `68%`. If you sweep a threshold $\tau$ on uncalibrated probabilities, all predictions bunch up near `0.0` and `1.0`, making threshold selection brittle.

**Temperature scaling** (Guo et al., 2017) solves this with a single positive scalar $T > 0$ fitted by minimizing Negative Log-Likelihood (NLL) on the held-out validation logits:

$$p_{\text{cal}} = \sigma\left(\frac{\text{logit}}{T}\right) = \frac{1}{1 + \exp\left(-\text{logit} / T\right)}$$

Because dividing by $T > 1$ is strictly monotonic, it preserves the exact ranking (ROC-AUC) of every trade while softening overconfident probabilities into honest empirical frequencies. Look at the real exported temperatures in `config/neural_jepa_capability.json`:
- `5m` `long` fakeout head: `temperature = 2.190526`
- `5m` `short` fakeout head: `temperature = 8.0` *(heavily damped because raw pre-entry logits were noisy!)*
- `15m` `long` fast-exit MLP: `temperature = 4.918199`

### The 10 Strictly Causal Pre-Entry Microstructure Features

When `evaluate_calibrated_fakeout` in `crates/engine/src/rust_jepa.rs` scores a closed bar `i` (requiring `n >= 21` bars of causal history and zero BBO data), it constructs a 10-element feature vector `x`:

1. **`body / atr` (clamped `[-6, 6]`):** Signed candle body normalized by 14-bar ATR.
2. **`upper_wick / rng` (`[0, 1]`):** Fraction of the bar's range spent in upper-wick rejection.
3. **`lower_wick / rng` (`[0, 1]`):** Fraction of the bar's range spent in lower-wick rejection.
4. **`|body| / rng` (`[0, 1]`):** Candle conviction ratio (marubozu = `1.0`, doji = `0.0`).
5. **`ln(1 + vol / avg_vol_20)` (`[0, 5]`):** Log-smoothed volume surge relative to the prior 20 bars (`bars[i-20..i]`, strictly excluding bar `i` from the denominator).
6. **`rng / atr` (`[0, 8]`):** Bar expansion relative to 14-bar ATR.
7. **`pos20` (`[-0.5, 0.5]`):** Where `close` sits inside the 20-bar high-low channel, centered at `0.0`.
8. **`mom3`:** 3-bar price momentum `(close - close[i-3]) / atr`.
9. **`eff10` (`[0, 1]`):** 10-bar Kaufman path efficiency ratio.
10. **`vol_ratio`:** `atr / avg_atr_20 - 1.0`, measuring whether volatility is expanding or compressing.

Notice how even if a bar produces a raw logit of `+1.80` on the `5m` `long` fakeout head, dividing by `temperature = 2.190526` yields `scaled = 0.8217` and `prob = 0.6946`. Because `enabled == false` and `threshold == 0.99`, `score_fakeout_direction` returns `(0.6946, false)`—logging the diagnostic probability while **abstaining from vetoing the trade**.

---

## 7.4 How It Works in JEPA Trader: Architecture & Line-by-Line Code Walkthrough

Both gates live natively in `crates/engine/src/rust_jepa.rs` and are called identically by `alternative_grid.rs` (backtesting) and `bot.rs` (paper and live execution):

```text
  [Strategy Signal: LONG or SHORT]
                 |
                 v
  +----------------------------------------------------------+
  | GATE 1: Pre-Entry Fakeout Gate (10-feature linear head)  |
  | - Evaluates body/ATR, wicks, volume ratio, pos20, mom3,  |
  |   eff10, vol_ratio                                       |
  | - If enabled == false -> ABSTAIN (zero overhead)         |
  | - If prob >= threshold -> VETO entry before capital risk |
  +----------------------------+-----------------------------+
                               |  entry filled at current_price + slippage
                               v
  +----------------------------------------------------------+
  | GATE 2: Post-Entry Fast-Exit Head (2-Layer 6->16->1 MLP) |
  | - Runs ONLY on underwater trades (unr < 0.0)             |
  | - Within bars_held <= max_bars_held (clamped 1..=6)      |
  | - Inputs: [unr, mfe, mae, bars_ratio, dir_body,          |
  |            failed_reclaim]                               |
  | - If cut_prob >= threshold -> FAST EXIT (reduce-only)    |
  +----------------------------------------------------------+
```

### Walkthrough 1: `evaluate_calibrated_fast_exit` (`rust_jepa.rs`)

Let us walk through the exact production Rust implementation in `crates/engine/src/rust_jepa.rs`:

```rust
// crates/engine/src/rust_jepa.rs
pub fn evaluate_calibrated_fast_exit(
    interval_minutes: usize,
    is_short: bool,
    entry_price: f64,
    bar_open: f64,
    bar_close: f64,
    best_fav_price: f64,
    worst_adv_price: f64,
    atr: f64,
    bars_held: usize,
) -> (f64, bool) {
    // 1. Fail-closed input validation: reject bar 0, >6 bars, or non-finite prices/ATR
    if bars_held == 0
        || bars_held > 6
        || !atr.is_finite()
        || atr <= 1e-9
        || !entry_price.is_finite()
        || !bar_open.is_finite()
        || !bar_close.is_finite()
        || !best_fav_price.is_finite()
        || !worst_adv_price.is_finite()
    {
        return (0.0, false);
    }

    // 2. Symmetric LONG (+1) / SHORT (-1) unrealized PnL in ATR units
    let sign = if is_short { -1.0 } else { 1.0 };
    let unr = sign * (bar_close - entry_price) / atr;
    if unr >= 0.0 {
        return (0.0, false); // HARD INVARIANT: Never cut a profitable or breakeven trade
    }

    // 3. Hot-reload cached weights by timeframe ("5m", "15m", "30m") and direction
    let tf_key = match interval_minutes {
        0..=7 => "5m",
        8..=22 => "15m",
        _ => "30m",
    };
    let (_, fast_exit_map) = load_cached_capability_models();
    let Some(tf_fe) = fast_exit_map.get(tf_key) else {
        return (0.0, false);
    };
    let m = if is_short { &tf_fe.short } else { &tf_fe.long };
    let max_bars = m.max_bars_held.clamp(1, 6);

    // 4. Abstain if disabled, past max_bars_held, or weight dimensions malformed
    if !m.enabled
        || bars_held > max_bars
        || m.w1.len() != 16
        || m.b1.len() != 16
        || m.w2.len() != 16
        || m.mean.len() != 6
        || m.std.len() != 6
    {
        return (0.0, false);
    }

    // 5. Build 6 clamped causal post-entry features
    let mfe = sign * (best_fav_price - entry_price) / atr;
    let mae = sign * (entry_price - worst_adv_price) / atr;
    let bar_dir_body = sign * (bar_close - bar_open) / atr;
    let failed_reclaim = if mfe < 0.15 && unr < -0.10 { 1.0 } else { 0.0 };
    let raw = [
        unr.clamp(-4.0, 0.0),
        mfe.clamp(0.0, 4.0),
        mae.clamp(0.0, 4.0),
        (bars_held as f64) / (max_bars as f64),
        bar_dir_body.clamp(-4.0, 4.0),
        failed_reclaim,
    ];

    // 6. Standardize + 6->16->1 ReLU MLP forward pass + temperature-scaled sigmoid
    let mut z = [0.0_f64; 6];
    for j in 0..6 {
        let s = if m.std[j].is_finite() && m.std[j].abs() > 1e-9 { m.std[j] } else { 1.0 };
        z[j] = ((raw[j] - m.mean[j]) / s).clamp(-10.0, 10.0);
    }
    let mut logit = m.b2;
    for h_idx in 0..16 {
        if m.w1[h_idx].len() != 6 {
            return (0.0, false);
        }
        let mut acc = m.b1[h_idx];
        for j in 0..6 {
            acc += m.w1[h_idx][j] * z[j];
        }
        logit += m.w2[h_idx] * acc.max(0.0); // ReLU activation
    }
    let temp = if m.temperature.is_finite() && m.temperature > 0.05 { m.temperature } else { 1.0 };
    let prob = 1.0 / (1.0 + (-(logit / temp).clamp(-30.0, 30.0)).exp());
    let should_cut = prob.is_finite() && prob >= m.threshold;
    (prob, should_cut)
}
```

### Walkthrough 2: `score_fakeout_direction` (`rust_jepa.rs`)

The pre-entry Fakeout Gate (`score_fakeout_direction`) follows the exact same defensive pattern for its 10-feature linear head (`body/ATR`, `upper_wick/rng`, `lower_wick/rng`, `|body|/rng`, `ln(1 + vol/avg_vol)`, `rng/ATR`, `pos20`, `mom3`, `eff10`, `vol_ratio`):

```rust
// crates/engine/src/rust_jepa.rs
fn score_fakeout_direction(model: &FakeoutDirectionModel, x: &[f64; 10]) -> (f64, bool) {
    if model.weights.len() != 10 || model.mean.len() != 10 || model.std.len() != 10 {
        return (0.0, false);
    }
    let temp = if model.temperature.is_finite() && model.temperature > 0.05 {
        model.temperature
    } else {
        1.0
    };
    let mut logit = model.bias;
    for i in 0..10 {
        let s = if model.std[i].is_finite() && model.std[i].abs() > 1e-9 {
            model.std[i]
        } else {
            1.0
        };
        let z = ((x[i] - model.mean[i]) / s).clamp(-10.0, 10.0);
        logit += model.weights[i] * z;
    }
    let scaled = (logit / temp).clamp(-30.0, 30.0);
    let prob = 1.0 / (1.0 + (-scaled).exp());
    let veto = model.enabled && prob.is_finite() && prob >= model.threshold;
    (prob, veto)
}
```

> **Why This Matters in Production:** Calling the exact same `evaluate_calibrated_fakeout_series` and `evaluate_calibrated_fast_exit` functions in both `alternative_grid.rs` and `bot.rs` guarantees **100% backtest-to-live parity**. There is zero translation layer, zero Python runtime in the execution loop, and zero BBO dependency.

### Production Audit: Zero-Overhead Short-Circuiting During Grid Search

In `standalone_backtester`, the grid engine evaluates thousands of candidate combined LONG + SHORT parameter sets across tens of thousands of historical bars. If `evaluate_calibrated_fakeout_series` recomputed 14-bar ATR, 20-bar channels, and 10-bar Kaufman efficiency on every candidate when all fakeout heads are abstaining (`enabled: false`), it would waste billions of CPU cycles.

Instead, `evaluate_calibrated_fakeout_series` checks `if !tf_models.long.enabled && !tf_models.short.enabled` at the top of the function and immediately returns an empty `Vec::new()` in $O(1)$ time—zero allocations, zero feature computation. Only when at least one directional head has earned `"enabled": true` on the blind 30% OOS split does the engine compute the $O(N)$ causal series once per timeframe and reuse it across every grid candidate.

Similarly, during live execution in `bot.rs`, `evaluate_calibrated_fast_exit` is only invoked when the bot holds an active position (`!flat`) and `bars_held` is between `1` and `6`. The moment `unr >= 0.0` (the trade is profitable or breakeven), the function returns `(0.0, false)` before even touching the `FAKEOUT_CACHE` mutex—keeping the hot execution path lock-free on winning trades and strictly deterministic across every replay.

---

## 7.5 Trade-Offs & Pitfalls

1. **Sample Size Starvation on Higher Timeframes:** On `30m` candles, a blind 30% OOS holdout may contain only 70–85 underwater trade samples. With small $N$, precision estimates have wide binomial confidence intervals; abstaining (`enabled: false`) is the mathematically disciplined response rather than forcing a noisy head live.
2. **Never Gate Profitable Trades:** Notice `if unr >= 0.0 { return (0.0, false); }`. The Fast-Exit Head is strictly a loss-containment mechanism for deteriorating underwater entries—it never truncates a winning trend or interferes with take-profit targets.
3. **Self-Mutating Parameters Bounded in Rust:** Even though `train_neural_jepa.py` can tune `max_bars_held` per timeframe/direction, Rust enforces `m.max_bars_held.clamp(1, 6)`. A 90-minute retrain can never silently turn the fast-exit head into a permanent hold-time override.
4. **Symmetry Across Combined LONG + SHORT:** Because `long` and `short` heads are calibrated independently, one side may be `enabled: true` while the other abstains (`enabled: false`). Crucially, abstaining means *allowing the base strategy to trade normally*—never disabling the LONG or SHORT side of the engine.

---

## 7.6 Builder's Checklist

- [ ] **Default every ML gate to `enabled: false`.** Make every head earn activation on a blind 30% out-of-sample split.
- [ ] **Enforce dual OOS thresholds:** Require both high precision ($\ge 75\text{–}80\%$) and low false positive rate ($\le 10\%$) to protect right-tail winners.
- [ ] **Separate pre-entry and post-entry gating.** Post-entry underwater behavior (`unr`, `mfe`, `mae`, `failed_reclaim`) often carries a cleaner signal than pre-entry candle shape alone.
- [ ] **Hard-code `if unr >= 0.0 { return (0.0, false); }`.** Never let a loss-containment classifier cut a profitable trade.
- [ ] **Enforce exact code parity.** Run the exact same compiled Rust gate functions in both your backtester and your paper/live bots, with zero BBO dependency.

---

## 7.7 Review Questions

1. In our EV failure autopsy, why did a fakeout filter with 59% precision *destroy* $800 of net profit on a `2:1` payoff strategy?
2. Why does `evaluate_calibrated_fast_exit` immediately return `(0.0, false)` whenever `unr >= 0.0`?
3. What does it tell you about your system's discipline when `config/neural_jepa_capability.json` shows `enabled: false` for all six fakeout heads while `enabled: true` for the `5m` `short` fast-exit MLP?
4. How does clamping `z[j]` to `[-10.0, 10.0]` and `logit / temp` to `[-30.0, 30.0]` protect live execution during extreme flash crashes?

---

# Chapter 8: The JEPA Regime Playbook & Specialist Routing

> *"No single strategy thrives in every market regime. The secret to surviving crypto's mood swings is not finding one magic parameter set—it is routing flat entries to the right combined LONG+SHORT specialist, and standing down when the market is pure noise."*

---

## 8.1 The Failure Mode: One-Size-Fits-All Strategy Decay

Every algorithmic trader eventually experiences the **regime whiplash cycle**:

1. You optimize a momentum breakout strategy during a clean trending month on `BTCUSDT`. It prints steady, low-drawdown gains.
2. Macro catalysts fade, and Bitcoin shifts into a tight, mean-reverting range or violent high-volatility chop.
3. Your breakout strategy gets shredded by ten consecutive stop-outs—giving back a month of profit in 48 hours.
4. You panic, manually swap in a mean-reversion strategy, and immediately get run over when the next directional trend begins.

### Failure Autopsy: Why Static Strategies Bleed in Chop

The root cause is structural: **forcing a single static parameter set to trade every market regime**. Even a well-engineered combined LONG + SHORT strategy has a natural habitat. A trend-following specialist needs directional persistence (high efficiency ratio); a mean-reversion specialist needs bounded oscillations; and during untradeable `High-Vol Chop`, the highest-EV action is **no new entries at all**.

Worse, when traders try to "fix" regime decay by optimizing one global parameter set across all regimes, they end up with a mediocre compromise: stops too wide for mean reversion, take-profits too tight for trends, and an equity curve that grinds sideways after exchange fees.

In JEPA Trader, `crates/engine/src/jepa_playbook.rs` solves this cleanly by turning JEPA's strictly causal regime classification into an executable, auditable **Regime Playbook** (`jepa_regime_playbook.json`).

---

## 8.2 The Core Concept: Four Regimes, Markov Dynamics & Specialist Routing

Every closed candle is causally tagged by `tag_candles_jepa` into one of four mutually exclusive regimes (`JepaRegime`):

1. **`Trending Up`** — persistent upward drift with high path efficiency.
2. **`Trending Down`** — persistent downward drift with high path efficiency.
3. **`Mean-Reverting`** — bounded oscillation where short-term extremes revert toward equilibrium.
4. **`High-Vol Chop`** — erratic, low-efficiency whipsaws where both breakout and mean-reversion signals suffer elevated stop-out rates.

From the historical sequence of causal regime tags (`JepaBarTag`), `compute_regime_dynamics` builds an **empirical 4×4 Markov transition matrix** and episode statistics for each regime:
- `bar_count` and `bar_share_pct` (what fraction of history the market spent in this regime).
- `episode_count`, `avg_duration_bars`, `median_duration_bars`, and `max_duration_bars`.
- `stay_probability` ($P_{ii}$, the probability that the next bar remains in the same regime).
- `switch_probability` ($1 - P_{ii}$, the probability of transitioning out on the next bar).
- `most_likely_next_regime` ($\arg\max_{j \neq i} P_{ij}$).
- `expected_remaining_bars` for the current active regime run.

Then, for each of the four regimes, the playbook evaluates candidate **combined LONG + SHORT specialist strategies** from the latest `StagedResearchReport` (each carrying both `long_params` and `short_params`—never a single-direction strategy):

- If the best specialist proves **positive net PnL (`net_pnl > 0.0`)**, **$\ge 50\%$ win rate (`win_rate >= 50.0`)**, and **sufficient trade count (`trade_count >= 2`)** inside that regime, the regime's `recommended_action` is set to **`"TRADE"`**.
- Otherwise—or if no specialist qualifies—the regime is marked **`"STAND_DOWN"`**.

---

## 8.3 Worked Numerical Example: 4×4 Markov Transition Matrix & `STAND_DOWN` Routing Trace

To see how `jepa_playbook.rs` drives real execution decisions, let us work through a concrete 1,000-bar `15m` `BTCUSDT` empirical transition matrix and trace three consecutive live bars.

### Part A: Empirical 4×4 Markov Transition Matrix ($P_{ij} = P(R_{t+1} = j \mid R_t = i)$)

Suppose `compute_regime_dynamics` counts all 999 bar-to-bar transitions across 1,000 closed `15m` candles and produces the following row-stochastic matrix:

| Current Regime ($R_t$) | $\rightarrow$ `Trending Up` | $\rightarrow$ `Trending Down` | $\rightarrow$ `Mean-Reverting` | $\rightarrow$ `High-Vol Chop` | `stay_prob` ($P_{ii}$) | `switch_prob` | `most_likely_next` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Trending Up`** | **0.84** | 0.02 | 0.09 | 0.05 | `0.84` | `0.16` | `Mean-Reverting` |
| **`Trending Down`** | 0.03 | **0.81** | 0.08 | 0.08 | `0.81` | `0.19` | `Mean-Reverting` |
| **`Mean-Reverting`** | 0.06 | 0.05 | **0.82** | 0.07 | `0.82` | `0.18` | `High-Vol Chop` |
| **`High-Vol Chop`** | 0.08 | 0.09 | 0.13 | **0.70** | `0.70` | `0.30` | `Mean-Reverting` |

From this matrix, we immediately extract two operational insights:
1. **Expected Episode Duration:** Under a geometric Markov holding-time model, the expected duration of a `Trending Up` episode is $1 / (1 - 0.84) = 6.25$ bars ($\approx 94$ minutes on `15m`), whereas `High-Vol Chop` has a lower `stay_probability` (`0.70`, expected duration $3.33$ bars) and most frequently resolves into `Mean-Reverting` (`0.13`).
2. **Playbook Action Assignment:** Suppose our staged research produces:
   - `Trending Up`: Specialist A (Combined LONG + SHORT) — `net_pnl = +$412`, `win_rate = 58.3%`, `trades = 12` $\rightarrow$ **`"TRADE"`**
   - `Trending Down`: Specialist B (Combined LONG + SHORT) — `net_pnl = +$365`, `win_rate = 55.6%`, `trades = 9` $\rightarrow$ **`"TRADE"`**
   - `Mean-Reverting`: Specialist C (Combined LONG + SHORT) — `net_pnl = +$290`, `win_rate = 61.5%`, `trades = 13` $\rightarrow$ **`"TRADE"`**
   - `High-Vol Chop`: Best candidate — `net_pnl = -$85`, `win_rate = 41.0%`, `trades = 7` $\rightarrow$ **`"STAND_DOWN"`**

### Part B: Live Routing Trace Across a Regime Transition

Now watch how the engine routes three consecutive `15m` bars:

- **Bar 100 (`current_regime = "Trending Up"`, Bot is FLAT):**
  - `playbook.is_stand_down("Trending Up")` returns `false`.
  - Engine loads **Specialist A** (`long_params` + `short_params`).
  - Specialist A fires a LONG entry signal at `current_price = $90,500` (+ configured slippage, zero BBO). Position opens.
- **Bar 101 (`current_regime` flips to `"High-Vol Chop"`, Bot is LONG):**
  - `playbook.is_stand_down("High-Vol Chop")` returns `true`.
  - **CRITICAL SAFETY INVARIANT:** Because the bot already holds an open LONG position, `STAND_DOWN` does **not** freeze or block exits! Stop-loss, take-profit, strategy exit, and Chapter 7's Fast-Exit MLP remain 100% active as **reduce-only** exits.
  - On Bar 101, Specialist A's trailing stop-loss triggers at `$90,900` (`+$400` profit). The reduce-only exit executes cleanly, and the bot returns to **FLAT**.
- **Bar 102 (`current_regime = "High-Vol Chop"`, Bot is FLAT):**
  - A noisy whipsaw candle triggers a raw entry signal.
  - Because the bot is **FLAT** and `playbook.is_stand_down("High-Vol Chop") == true`, the engine **blocks the new entry** and logs `STAND_DOWN`. Capital stays safely in cash until the regime transitions back into a `"TRADE"` state.

---

## 8.4 How It Works in JEPA Trader: Architecture & Line-by-Line Code Walkthrough

When the engine is **flat** (no open position), it consults the hot-reloaded `JepaRegimePlaybook` to decide which combined LONG + SHORT specialist—if any—governs the next entry:

```text
  [Current Closed Bar -> Causal JEPA Regime Tag]
                       |
                       v
  +----------------------------------------------------------+
  | JepaRegimePlaybook::entry_for_regime(current_regime)     |
  | (Case-insensitive, separator-normalized lookup)          |
  +----------------------------+-----------------------------+
                               |
          +--------------------+--------------------+
          |                                         |
          v                                         v
  [recommended_action == "STAND_DOWN"]     [recommended_action == "TRADE"]
          |                                         |
          v                                         v
  Block ALL new flat entries               Route flat entry to regime's
  (Reduce-only exits ALWAYS allowed)       Combined LONG+SHORT Specialist
                                           (long_params + short_params)
                                                    |
                                                    v
                                           [Coverage Gap? -> Optional
                                            complementary_specialist]
```

### Walkthrough 1: Empirical Markov Transition Engine (`compute_regime_dynamics`)

Let us examine `compute_regime_dynamics` in `crates/engine/src/jepa_playbook.rs`:

```rust
// crates/engine/src/jepa_playbook.rs
pub fn compute_regime_dynamics(tags: &[JepaBarTag]) -> HashMap<JepaRegime, RegimeDynamics> {
    let total_bars = tags.len();
    let mut bar_counts: HashMap<JepaRegime, usize> = HashMap::new();
    let mut episodes: HashMap<JepaRegime, Vec<usize>> = HashMap::new();
    let mut transitions: HashMap<(JepaRegime, JepaRegime), usize> = HashMap::new();

    for r in JepaRegime::all() {
        bar_counts.insert(r, 0);
        episodes.insert(r, Vec::new());
    }

    if !tags.is_empty() {
        let mut current = tags[0].regime;
        let mut run_len = 1_usize;
        *bar_counts.entry(current).or_insert(0) += 1;

        // Single causal pass over adjacent pairs (t-1 -> t)
        for window in tags.windows(2) {
            let from = window[0].regime;
            let to = window[1].regime;
            *bar_counts.entry(to).or_insert(0) += 1;
            *transitions.entry((from, to)).or_insert(0) += 1;

            if to == current {
                run_len += 1;
            } else {
                episodes.entry(current).or_default().push(run_len);
                current = to;
                run_len = 1;
            }
        }
        // Flush final active episode so no bars are lost
        episodes.entry(current).or_default().push(run_len);
    }
    // ... normalizes row sums into transition_probs, stay_probability, switch_probability
}
```

Notice how clean and deterministic this is: a single $O(N)$ pass over `tags.windows(2)` tracks both the exact transition counts `(from, to)` and the exact contiguous run lengths (`episodes`) without any floating-point drift or randomness.

### Walkthrough 2: Normalized Lookup & `STAND_DOWN` Enforcement (`jepa_playbook.rs`)

In real production systems, different modules format regime strings slightly differently (`"Trending Up"`, `"trending_up"`, `"TrendingUp"`, `"High-Vol Chop"`, `"high_vol_chop"`). A naive string equality check would silently fail to match `"High-Vol Chop"` against `"HighVolChop"`, causing the bot to **miss a `STAND_DOWN` directive**!

`jepa_playbook.rs` prevents this bug permanently with `normalize_regime_label`:

```rust
// crates/engine/src/jepa_playbook.rs
impl RegimePlaybookEntry {
    pub fn is_stand_down(&self) -> bool {
        self.recommended_action
            .trim()
            .eq_ignore_ascii_case("STAND_DOWN")
    }
}

impl JepaRegimePlaybook {
    pub fn entry_for_regime<'a>(&'a self, regime_label: &str) -> Option<&'a RegimePlaybookEntry> {
        let target = normalize_regime_label(regime_label);
        if target.is_empty() {
            return None;
        }
        self.regimes
            .iter()
            .find(|entry| normalize_regime_label(&entry.regime) == target)
    }

    pub fn is_stand_down(&self, regime_label: &str) -> bool {
        self.entry_for_regime(regime_label)
            .is_some_and(RegimePlaybookEntry::is_stand_down)
    }

    /// Returns `true` if the playbook includes a `complementary_specialist` whose
    /// `target_regimes` covers `regime_label` (separator- and case-normalized).
    pub fn has_complementary_specialist_for_regime(&self, regime_label: &str) -> bool {
        let target = normalize_regime_label(regime_label);
        if target.is_empty() {
            return false;
        }
        self.complementary_specialist.as_ref().is_some_and(|c| {
            c.target_regimes
                .iter()
                .any(|r| normalize_regime_label(r) == target)
        })
    }
}
```

> **Complementary Specialist `STAND_DOWN` Exemption:** Both `paper_bot` (`bot.rs`) and `live_bot` (`live_bot.rs`) check `playbook.has_complementary_specialist_for_regime(regime)` alongside `playbook.is_stand_down(regime)`. If a regime is marked `STAND_DOWN` for the primary specialist *but* the playbook has validated a `complementary_specialist` targeting that regime, the bot exempts that complementary specialist from the `STAND_DOWN` gate so it can trade the regime safely.

`normalize_regime_label` splits camelCase boundaries (`"TrendingUp"` $\rightarrow$ `"trending up"`), replaces `_` and `-` with spaces, and lowercases everything—guaranteeing that `"HighVolChop"`, `"High-Vol Chop"`, and `"high_vol_chop"` always resolve to the exact same playbook entry.

### Walkthrough 2b: Defensive Label Normalization & Timestamp Parsing (`jepa_playbook.rs`)

Because `jepa_playbook.rs` ingests historical trades from both SQLite/CSV backtest logs (which may store timestamps in Unix seconds, Unix milliseconds, or RFC3339 strings) and live JSON state, it uses two small, rock-solid helper functions to prevent silent alignment bugs:

```rust
// crates/engine/src/jepa_playbook.rs
pub(crate) fn normalize_regime_label(label: &str) -> String {
    let mut out = String::with_capacity(label.len() + 4);
    let mut prev_is_lower_or_digit = false;
    for c in label.trim().chars() {
        if c == '_' || c == '-' || c.is_whitespace() {
            out.push(' ');
            prev_is_lower_or_digit = false;
        } else if c.is_ascii_uppercase() {
            if prev_is_lower_or_digit {
                out.push(' ');
            }
            out.push(c.to_ascii_lowercase());
            prev_is_lower_or_digit = false;
        } else {
            out.push(c.to_ascii_lowercase());
            prev_is_lower_or_digit = c.is_ascii_lowercase() || c.is_ascii_digit();
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_trade_ts(raw: &str) -> i64 {
    raw.parse::<i64>()
        .ok()
        .map(|ts| if ts > 1_000_000_000_000 { ts / 1000 } else { ts })
        .or_else(|| {
            chrono::DateTime::parse_from_rfc3339(raw)
                .ok()
                .map(|dt| dt.timestamp())
        })
        .unwrap_or(0)
}
```

Look at why `parse_trade_ts` matters: if a trade's entry timestamp is recorded in milliseconds (`1798376400000`) while `JepaBarTag` timestamps are in seconds (`1798376400`), a naive comparison would fail to map the trade to its entry regime, silently dropping valid specialist trades from the playbook evaluation. Normalizing `ts > 1_000_000_000_000` down to seconds guarantees exact bar-to-trade alignment.

### Case Study: Surviving a 48-Hour Chop Regime (`STAND_DOWN` vs. Static Bot)

Consider what happens during a classic weekend Bitcoin consolidation—48 hours (`192` `15m` bars) where `BTCUSDT` whipsaws between `$89,200` and `$90,400` with `efficiency_ratio < 0.25` and sudden liquidity wicks:

- **Static Combined LONG + SHORT Bot (No Regime Playbook):** Fires 14 breakout entries (7 LONG, 7 SHORT) across the 48-hour chop. Ten of them hit stop-loss (`-$100` each = `-$1,000`), four scratch or take small profit (`+$320`), and 14 round-trip taker fees + slippage cost another `-$112`. **48-Hour Net PnL: `-$792`**, plus severe psychological temptation to shut off the bot right before Monday's real trend begins.
- **JEPA Regime Playbook Bot (`High-Vol Chop` = `STAND_DOWN`):** Causal JEPA tags 165 of the 192 bars as `High-Vol Chop`. Because `playbook.is_stand_down("High-Vol Chop") == true`, the bot blocks 12 of the 14 whipsaw entries while flat. It takes only 2 entries during brief `Mean-Reverting` windows (using Specialist C, designed for range oscillations), finishing the weekend at **`+$140`** with **zero** choppy stop-out streaks.

The edge of a Regime Playbook is rarely about finding a mythical 90%-win-rate indicator—it is about **refusing to donate capital and fees to `High-Vol Chop`**.

### Walkthrough 3: `ComplementarySpecialist` — Filling Coverage Gaps Safely

After simulating a causal, non-overlapping **Regime-Switched Backtest Replay** (`RegimeSwitchedBacktestSummary`) across all `"TRADE"` regimes, `jepa_playbook.rs` scans the historical timeline for `MissedOpportunityWindow` intervals—large price swings (`price_swing_pct`) where the primary playbook sat completely flat.

If a secondary **combined LONG + SHORT** candidate (`ComplementarySpecialist`, explicitly carrying both `long_params: AlternativeGridParams` and `short_params: AlternativeGridParams`) profitably covers those untraded swing windows with positive `incremental_net_pnl`, the playbook records it as a gap-filler. This improves capital utilization without loosening the primary specialists' quality bar or violating our combined LONG + SHORT invariant.

---

## 8.4.1 Regime-Switched Backtest Replay & `ComplementarySpecialist` Worked Example

A dangerous pitfall in regime-switching research is **naive PnL addition**: running Specialist A over the entire dataset, filtering its trades to `Trending Up` bars, running Specialist B over the entire dataset, filtering its trades to `Mean-Reverting` bars, and adding the two PnL curves together.

Why is naive PnL addition invalid? Because in live trading, **you cannot hold two overlapping positions from different specialists simultaneously** on the same unified margin account! If Specialist A enters a LONG on Bar 50 (`Trending Up`) and holds it through Bar 54 (when the regime flips to `Mean-Reverting`), Specialist C *cannot* also enter a new trade on Bar 52 while Specialist A's position is still open.

`jepa_playbook.rs` prevents this illusion by running a **strictly causal, non-overlapping Regime-Switched Backtest Replay** (`RegimeSwitchedBacktestSummary`):
1. It steps forward bar-by-bar from `t = 0` to `N - 1` with a single unified position state (`flat`, `long`, or `short`).
2. When **flat**, it looks up `current_regime = tags[t].regime`. If `recommended_action == "STAND_DOWN"`, it skips entry evaluation. If `"TRADE"`, it evaluates *only* that regime's assigned combined LONG + SHORT specialist.
3. When **in a position**, it manages the open trade strictly using the entering specialist's exit rules (stop-loss, take-profit, strategy exit, and Chapter 7's Fast-Exit MLP) until the position closes—never allowing a second specialist to open an overlapping position.
4. It aggregates the unified equity curve into `trade_count`, `long_trades`, `short_trades`, `win_rate`, `net_pnl`, `total_return_pct`, `max_drawdown_pct`, `profit_factor`, and `regimes_traded`.

### Worked Numerical Example: Detecting a `MissedOpportunityWindow` & Qualifying a `ComplementarySpecialist`

Suppose our primary Regime-Switched Backtest Replay over 2,000 `15m` bars (`~20.8` days) produces:
- `trade_count = 34` (`18` LONG, `16` SHORT)
- `win_rate = 58.8%`, `net_pnl = +$1,067.00`, `max_drawdown_pct = 2.4%`, `profit_factor = 1.82`
- `regimes_traded = ["Trending Up", "Trending Down", "Mean-Reverting"]`

Next, `jepa_playbook.rs` scans the 2,000-bar timeline for contiguous flat intervals where the primary playbook held **zero positions** while `BTCUSDT` moved significantly. Suppose it identifies 4 `MissedOpportunityWindow` intervals, including:
- **Window #1:** `start_ts` to `end_ts`, `bar_count = 28` (7 hours), `price_swing_pct = 3.85%`, `dominant_regime = "Mean-Reverting"` (the primary Mean-Reverting specialist's entry threshold was too strict to trigger during a fast rotational swing).

Now `jepa_playbook.rs` evaluates secondary combined LONG + SHORT candidates from `StagedResearchReport` strictly inside those 4 untraded windows (ensuring zero overlap with any primary playbook trade):
- **Candidate D (Combined LONG + SHORT):** Fires `6` non-overlapping trades inside the 4 missed windows (`3` LONG, `3` SHORT), winning `4` of `6` (`win_rate = 66.7%`), generating **`incremental_net_pnl = +$245.00`** with `profit_factor = 2.15`, covering `3` of the `4` windows (`covered_windows = 3`).
- Because `incremental_net_pnl > 0.0` and both `long_params` and `short_params` are valid, Candidate D is promoted into `playbook.complementary_specialist`.

### Production Artifact Anatomy (`jepa_regime_playbook.json`)

Just like `neural_jepa_capability.json`, the playbook is persisted as a human-readable JSON contract (`JepaRegimePlaybook`) containing:
- **Header Metadata:** `generated_at_ts`, `interval_minutes`, `current_regime`, `current_regime_run_bars`, and `expected_remaining_bars`.
- **`regimes` Array (4 entries):** Each entry holds its `RegimeDynamics` (bar share, episode duration stats, 4×4 `transition_probs`, `stay_probability`, `switch_probability`, `most_likely_next_regime`), its `recommended_action` (`"TRADE"` or `"STAND_DOWN"`), and its combined LONG + SHORT specialist (`best_params` + `specialist.short_params`).
- **Audit Summary:** `regime_switched_backtest`, `missed_opportunity_windows`, and optional `complementary_specialist`.

Every downstream consumer—`paper_bot`, `live_bot`, and the web portal—reads the exact same JSON file via `load_jepa_regime_playbook`, guaranteeing 100% deterministic parity between research and live routing.

---

## 8.5 Trade-Offs & Pitfalls

1. **Regime Transition Lag:** Strictly causal regime tags inevitably lag a sudden V-shaped reversal by 1–3 bars. That is why every specialist is still a **combined LONG + SHORT** strategy with hard stop-losses—never an unprotected single-direction bet.
2. **Over-Fragmentation & Small-Sample Regimes:** Splitting history into 4 regimes divides your total trade count by ~4. Always enforce minimum trade counts (`trade_count >= 2` for initial qualification, and higher thresholds for live promotion) and verify the unified **Regime-Switched Backtest Summary** (`regime_switched_backtest`) as a single, non-overlapping equity curve.
3. **Playbook Staleness:** `JepaRegimePlaybook` stamps `generated_at_ts` and `interval_minutes` into `jepa_regime_playbook.json`. Always verify that the loaded playbook's `interval_minutes` matches the active bot's timeframe (`5m`, `15m`, or `30m`).
4. **Never Trap Open Positions:** Repeating the golden rule because it is worth repeating: **`STAND_DOWN` only blocks new flat entries.** Reduce-only exits (stop-loss, take-profit, strategy exit, fast-exit) must ALWAYS be permitted regardless of `STAND_DOWN` status.

---

## 8.6 Builder's Checklist

- [ ] **Classify market state into discrete, actionable regimes** (`Trending Up`, `Trending Down`, `Mean-Reverting`, `High-Vol Chop`) using strictly causal features.
- [ ] **Compute an empirical 4×4 Markov transition matrix** to measure regime persistence (`stay_probability`), transition risk (`switch_probability`), and expected episode duration.
- [ ] **Pair each `"TRADE"` regime with a combined LONG + SHORT specialist**, never a single-direction strategy.
- [ ] **Normalize regime labels defensively** so `"HighVolChop"` and `"High-Vol Chop"` never fail to match a `STAND_DOWN` rule.
- [ ] **Make `STAND_DOWN` a first-class flat-entry gate** while always permitting reduce-only exits for open positions.

---

## 8.7 Review Questions

1. Why is it critical that `STAND_DOWN` blocks new flat entries while always allowing reduce-only exits?
2. In our 4×4 Markov transition matrix example, `High-Vol Chop` had `stay_probability = 0.70` and `Trending Up` had `stay_probability = 0.84`. What does that tell you about the relative persistence of trends versus chop?
3. What bug does `normalize_regime_label` prevent when `jepa_regime_playbook.json` is consumed by different services?
4. What problem does `ComplementarySpecialist` solve after the primary Regime-Switched Backtest Replay is computed, and why must it carry both `long_params` and `short_params`?

---

# Chapter 9: Multi-Timeframe Staged Backtesting

> *"Exhaustive grid search over a noisy financial time series is not research—it is an industrial machine for manufacturing overfit equity curves."*

---

## 9.1 The Failure Mode: Combinatorial Explosion and Single-Regime Overfitting

Every algorithmic trader eventually hits the same architectural wall when scaling up strategy discovery. You begin with a handful of entry signals, a few trailing exit mechanisms, a grid-spacing rule, and three intraday timeframes (`5m`, `15m`, `30m`). Naturally, you write a nested loop to test every combination in a brute-force Cartesian grid.

Two catastrophic failures occur almost immediately:

1. **Combinatorial Explosion:** Suppose your engine supports 16 distinct entry families (`AlternativeEntry`), 12 exit mechanisms (`GridExitFamily`), 8 parameter settings per family, 4 grid-construction geometries, and you want to combine multiple entries and exits for both `LONG` and `SHORT` legs simultaneously. Even before pairing `LONG` and `SHORT`, the flat Cartesian search space easily exceeds $10^{12}$ combinations. On a single workstation, brute-force search either times out after days of wall-clock compute or forces you to shrink your search space to a handful of toy presets—guaranteeing that you miss the structural combinations that actually work in live markets.
2. **Survivorship by Fragility:** Worse than slow search is *corrupted* search. If you evaluate tens of thousands of candidates and rank them by raw net profit or unguarded Sharpe ratio, your optimizer will inevitably select a brittle, single-direction, over-leveraged lottery ticket—a strategy that survived a single liquidation wick by $40, or one that rode a one-way bull trend with zero short-side competence and will be obliterated the moment Bitcoin enters a distribution phase.

### Failure Autopsy: What Happens When the `< 4.99%` DD or Zero-Liquidation Gate Is Removed

To see why hard boolean risk gates are non-negotiable, consider a real failure pattern observed during early development of JEPA Trader on `BTCUSDT` 15-minute candles:

- **The Setup:** A high-leverage grid candidate enters a `LONG` campaign during a sharp intraday sell-off, adding 4 spaced grid tranches as price drops from `$94,200` to `$91,400`.
- **The Near-Death Event:** At `$91,180`, unrealized drawdown hits `14.8%` of account equity—just `$160` above isolated-margin liquidation. Two hours later, a violent short squeeze snaps price back to `$95,600`, closing the entire campaign for a `+9.4%` net gain.
- **Without Hard Gates:** A soft-penalty optimizer sees `+9.4%` return, a `100%` campaign win rate, and a high profit factor. Even if drawdown is penalized linearly in the objective function, the massive return term outweighs the penalty, and the candidate is promoted to `paper_bot`—or worse, `live_bot`.
- **In Live Production:** The next time Bitcoin prints a `-4.5%` cascade wick without an immediate V-shaped bounce, that exact strategy crosses the isolated-margin maintenance threshold and is forcibly liquidated. One un-gated outlier wipes out weeks of disciplined compounding.

In JEPA Trader, the backtester (`standalone_backtester`, serving on `:8788`) solves both combinatorial explosion and survivorship-by-fragility simultaneously. Every 5 minutes, it evaluates **~10,000 combined `LONG + SHORT` candidates per timeframe** across `5m`, `15m`, and `30m`—**30,000 candidates total per cycle**—on a single machine, while guaranteeing in code that no single-direction, BBO-dependent, high-drawdown (`>= 4.99%`), or liquidation-prone strategy ever reaches the promotion gate.

---

## 9.2 The Core Concept: Staged Search & Gap-Filling Ensembles

Instead of a flat Cartesian grid, JEPA Trader uses a **three-stage pruning funnel**, followed by **greedy gap-filling ensemble construction**, **drawdown-hardening mutation**, and **hard risk gating**:

1. **Stage 1 (`EntryFinalists`):** Sample and evaluate entry structures first (`2,500` candidates), holding exit scaffolding constant, to isolate entry families that actually capture structural edge rather than relying on lucky exit timing. Only the top `24` finalists survive.
2. **Stage 2 (`ExitCandidates`):** Sample and evaluate exit mechanisms (`2,500` candidates—ATR trailing stops, Supertrend trails, smart breakeven, profit ratchets) against viable entry contexts, again pruning down to the top `24` finalists.
3. **Stage 3 (`EntryExitCombinations`):** Cross-pollinate the top entry and exit finalists, rank `LONG` and `SHORT` specialists independently, and then pair them into **combined `LONG + SHORT` strategies** (`CombinedLongShortParams`) with both legs active (`ALLOC_GRID = [(0.95, 0.95)]`). Single-direction strategies are structurally impossible to promote.
4. **Greedy 8×8 Stacking (`merge_gap_filling`):** Rather than relying on a single indicator trigger that goes silent for days whenever its preferred microstructure disappears, the engine greedily stacks up to **8 distinct entry mechanisms and 8 distinct exit mechanisms** (`(2, 3)`, `(4, 4)`, `(6, 6)`, and `(8, 8)`). Crucially, it deduplicates by Rust enum discriminant (`std::mem::discriminant`) and prioritizes candidates that fill **uncovered 4-hour time gaps** with profitable trades.
5. **Drawdown-Hardening Mutation (`harden_for_lower_dd`):** High-return strategies often fail the strict `< 4.99%` drawdown ceiling by a narrow margin (e.g., `5.4%` DD). Rather than discarding that alpha outright, the engine automatically clones every stacked ensemble—and the highest-raw-return `LONG` and `SHORT` finalists—tightens their grid spacing by `0.75×` (clamped to `[0.4%, 3.0%]`), and injects protective `SmartBreakeven` and `SupertrendTrail` exits so strong alpha can compete cleanly under the `< 4.99%` ceiling.

> **Why This Matters in Production:** A single-indicator bot is a fair-weather specialist—it either sits idle for 48 hours or forces trades in the wrong regime. A gap-filling, drawdown-hardened 8×8 ensemble—paired across both `LONG` and `SHORT`—maintains steady, diversified participation across market phases without stacking redundant copies of the same signal.

---

## 9.3 How It Works in JEPA Trader

### Multi-Timeframe Staged Pipeline

Every 5 minutes, `standalone_backtester` iterates over `STRATEGY_INTERVALS = [5, 15, 30]`, loads the latest SQLite candle snapshot (`bars.sqlite3`), and executes the staged research funnel with a deterministic seed derived from the run timestamp and timeframe:

```text
+-----------------------------------------------------------------------------+
|            STANDALONE BACKTESTER (:8788) — 5-MINUTE RESEARCH CYCLE          |
+-----------------------------------------------------------------------------+
|                                                                             |
|  For each timeframe in [5m, 15m, 30m]:                                      |
|                                                                             |
|  [ Stage 1: EntryFinalists ]      (2,500 candidates -> 24 finalists)        |
|               |                                                             |
|               v                                                             |
|  [ Stage 2: ExitCandidates ]      (2,500 candidates -> 24 finalists)        |
|               |                                                             |
|               v                                                             |
|  [ Stage 3: EntryExitCombinations ] (Cross-pollinate + L/S pairing)         |
|               |                                                             |
|               v                                                             |
|  [ Greedy 8x8 Gap-Filling Stacking ]                                        |
|     - Ensembles: (2x3), (4x4), (6x6), (8x8) distinct mechanisms             |
|     - Deduplicates via std::mem::discriminant (no duplicate families)       |
|     - Prioritizes candidates filling >= 4h uncovered profitable gaps        |
|     - Clones & hardens with 0.75x spacing + SmartBreakeven + Supertrend     |
|               |                                                             |
|               v                                                             |
|  [ Hard Risk & Invariant Gates ]                                            |
|     - Always Combined LONG + SHORT (both legs active)                       |
|     - Zero BBO: fills priced strictly on current_price + slippage_bps       |
|     - Max Drawdown < 4.99% (strict inequality; 5.0% rejected)               |
|     - Zero Liquidations (!res.contains_liquidation())                       |
|     - Campaign Profit Factor >= 1.0 & trades >= MIN_BACKTEST_TRADES (3)     |
|               |                                                             |
|               v                                                             |
|  [ Blind 70/30 OOS & Composite Scoring ] ---> Promote Winner to SQLite      |
+-----------------------------------------------------------------------------+
```

### Worked Numerical Example: Step-by-Step Greedy 8×8 Gap-Filling Trace

To make `merge_gap_filling` concrete, let's trace a `(2, 3)` ensemble build (`max_entries = 2`, `max_exits = 3`) on a `LONG` ranked candidate list. Suppose timestamps are expressed in hours from the start of the scored window (`h = 0` to `h = 72`), and the gap threshold is `4 * 3600` seconds (`4 hours`).

**Initial Seed (`ranked[0]`):**
- **Entries:** `[EmaPullback]` (`seen_entry_disc = {EmaPullback}`)
- **Exits:** `[AtrTrail]` (`seen_exit_disc = {AtrTrail}`)
- **Covered trade entry timestamps (`covered_ts`):** `[10h, 24h, 48h]`
- **Status:** `entries.len() = 1 < 2`, `exits.len() = 1 < 3`. Enter the `while` loop.

Now the loop evaluates four remaining candidates in `ranked.iter().skip(1)`:

| Candidate | `cscore` | Return / Liq | Entry Family | Exit Family | Profitable Trade Timestamps | Eligible? | `gap_fills` ($\ge 4\text{h}$ from `{10, 24, 48}`) |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: | :---: |
| **C1** | `4.80` | `+12.1%` / **Liq!** | `RsiOversold` | `SmartBreakeven` | `[4h, 16h, 36h]` | **No** (`contains_liquidation()`) | Skipped |
| **C2** | `4.50` | `+9.8%` / Clean | `EmaPullback` | `AtrTrail` | `[30h, 60h]` | **No** (both discriminants already seen) | Skipped |
| **C3** | `4.20` | `+8.5%` / Clean | `VwapReclaim` | `SupertrendTrail` | `[11h, 25h, 49h]` | **Yes** (new entry & exit) | **0** (all within 1h of covered) |
| **C4** | `3.60` | `+6.9%` / Clean | `KeltnerBreak` | `SmartBreakeven` | `[16h, 36h, 62h]` | **Yes** (new entry & exit) | **3** (all $\ge 6\text{h}$ from `{10, 24, 48}`) |

**Iteration 1 Result:**
Even though **C3** has a higher standalone score (`4.20` vs. `3.60`), **C4** fills `3` uncovered 4-hour windows while **C3** fills `0`. Because the comparator evaluates `gap_fills > *bg || (gap_fills == *bg && cscore > *bs)`, **C4 wins Iteration 1**:
- `merged.entries` becomes `[EmaPullback, KeltnerBreak]` (`len = 2 == max_entries`).
- `merged.exits` becomes `[AtrTrail, SmartBreakeven]` (`len = 2 < max_exits`).
- `covered_ts` expands to `[10h, 24h, 48h, 16h, 36h, 62h]`.

**Iteration 2 Result:**
The loop condition `merged.entries.len() < 2 || merged.exits.len() < 3` is still true because we have room for one more exit (`2 < 3`).
- `has_new_entry` is now `false` for all candidates (`merged.entries.len() == max_entries`), so only candidates with an unseen exit family (`has_new_exit == true`) are considered.
- **C3** offers `SupertrendTrail` (unseen exit). Its profitable trades `[11h, 25h, 49h]` still yield `gap_fills = 0`, but it is the highest-scoring eligible exit addition (`cscore = 4.20`).
- **C3's exit** is appended (`merged.exits` becomes `[AtrTrail, SmartBreakeven, SupertrendTrail]`, `len = 3`). Its entry (`VwapReclaim`) is *not* added because `merged.entries.len() >= max_entries`.
- The `while` loop terminates, and `canonical_exit_stack(&merged.exits)` sorts and deduplicates the exit stack into deterministic execution order.

Notice the elegance of this trace: **C4** was chosen over **C3** specifically because it contributed uncorrelated alpha in quiet market hours, and **C2** was rejected outright because stacking a second `EmaPullback` with slightly tweaked periods is just disguised curve-fitting.

### Line-by-Line Annotated Code Walkthrough 1: `merge_gap_filling`

In `crates/engine/src/staged_research.rs`, the greedy ensemble builder enforces discriminant uniqueness and 4-hour gap coverage:

```rust
// crates/engine/src/staged_research.rs
let merge_gap_filling = |ranked: &[(&StagedCandidateReport, f64)],
                         max_entries: usize,
                         max_exits: usize|
 -> AlternativeGridParams {
    // 1. Seed the ensemble with the #1 ranked candidate for this leg (LONG or SHORT).
    let mut merged = ranked[0].0.params.clone();
    let mut seen_entry_disc = std::collections::HashSet::new();
    for e in &merged.entries {
        seen_entry_disc.insert(std::mem::discriminant(e));
    }
    let mut seen_exit_disc = std::collections::HashSet::new();
    for ex in &merged.exits {
        seen_exit_disc.insert(std::mem::discriminant(ex));
    }
    // 2. Record all entry timestamps already covered by the seed candidate.
    let mut covered_ts: Vec<i64> = ranked[0]
        .0
        .result
        .trades
        .iter()
        .filter_map(|t| t.entry_time.parse::<i64>().ok())
        .collect();

    // 3. Greedily add distinct mechanisms until both entry and exit slots are full.
    while merged.entries.len() < max_entries || merged.exits.len() < max_exits {
        let mut best_next: Option<(&StagedCandidateReport, usize, f64)> = None;
        for &(cand, cscore) in ranked.iter().skip(1) {
            // Hard safety filter: never stack a losing or liquidation-tainted candidate.
            if cand.result.total_return_pct <= 0.0 || cand.result.contains_liquidation() {
                continue;
            }
            // Enforce mechanism diversity via Rust enum discriminants.
            let has_new_entry = merged.entries.len() < max_entries
                && cand.params.entries.iter()
                    .any(|e| !seen_entry_disc.contains(&std::mem::discriminant(e)));
            let has_new_exit = merged.exits.len() < max_exits
                && cand.params.exits.iter()
                    .any(|ex| !seen_exit_disc.contains(&std::mem::discriminant(ex)));
            if !has_new_entry && !has_new_exit {
                continue;
            }
            // Count profitable trades >= 4 hours (14,400s) away from covered entries.
            let gap_fills = cand.result.trades.iter()
                .filter(|t| t.net_pnl > 0.0)
                .filter_map(|t| t.entry_time.parse::<i64>().ok())
                .filter(|&et| covered_ts.iter().all(|&ct| (et - ct).abs() >= 4 * 3600))
                .count();

            // Primary sort: most uncovered gaps filled; tie-breaker: candidate score.
            let is_better = best_next.as_ref().is_none_or(|(_, bg, bs)| {
                gap_fills > *bg || (gap_fills == *bg && cscore > *bs)
            });
            if is_better {
                best_next = Some((cand, gap_fills, cscore));
            }
        }
        let Some((chosen, _, _)) = best_next else { break; };
        // Append unseen entries/exits up to budget, then expand covered_ts...
    }
    // 4. Canonicalize exit order so replay is 100% deterministic.
    merged.exits = crate::alternative_grid::canonical_exit_stack(&merged.exits);
    merged
};
```

### Line-by-Line Annotated Code Walkthrough 2: `harden_for_lower_dd`

Immediately below `merge_gap_filling` in `crates/engine/src/staged_research.rs`, the drawdown-hardening mutation creates safer twins of every stacked ensemble and of the highest-raw-return `LONG` and `SHORT` finalists:

```rust
// crates/engine/src/staged_research.rs
let harden_for_lower_dd = |base: &AlternativeGridParams| -> AlternativeGridParams {
    let mut p = base.clone();
    // 1. Tighten grid spacing by 0.75x (clamped to 0.4%..3.0%) to reduce adverse excursion.
    match &mut p.construction {
        crate::alternative_grid::GridConstruction::Percentage { spacing_pct } => {
            *spacing_pct = (*spacing_pct * 0.75).clamp(0.004, 0.03);
        }
        crate::alternative_grid::GridConstruction::VolatilityAdaptive {
            base_spacing_pct, ..
        } => {
            *base_spacing_pct = (*base_spacing_pct * 0.75).clamp(0.004, 0.03);
        }
        _ => {}
    }
    // 2. Inject SmartBreakeven (arms at +1.0 ATR, locks +0.2 ATR) if not already present.
    let has_sb = p.exits.iter().any(|e| {
        matches!(e, crate::alternative_grid::GridExitFamily::SmartBreakeven { .. })
    });
    if !has_sb && p.exits.len() < 8 {
        p.exits.push(crate::alternative_grid::GridExitFamily::SmartBreakeven {
            atr_period: 14,
            arm_atr_multiple: 1.0,
            lock_atr_multiple: 0.2,
        });
    }
    // 3. Inject SupertrendTrail (14-period ATR, 2.0x multiplier) if not already present.
    let has_st = p.exits.iter().any(|e| {
        matches!(e, crate::alternative_grid::GridExitFamily::SupertrendTrail { .. })
    });
    if !has_st && p.exits.len() < 8 {
        p.exits.push(crate::alternative_grid::GridExitFamily::SupertrendTrail {
            atr_period: 14,
            multiplier: 2.0,
        });
    }
    p.exits = crate::alternative_grid::canonical_exit_stack(&p.exits);
    p
};
```

Notice how `harden_for_lower_dd` never mutates the original ensemble in place—it pushes *both* `(ens_long, ens_short)` and `(harden_for_lower_dd(&ens_long), harden_for_lower_dd(&ens_short))` into `candidate_pairs` so the blind OOS evaluator can decide objectively whether the hardened twin delivers superior risk-adjusted wealth growth.

#### Worked Example: Rescuing a `5.42%` DD Ensemble with `harden_for_lower_dd`

To see why this mutation is so valuable in practice, consider a `(6, 6)` combined `LONG + SHORT` ensemble discovered on `15m` candles:

- **Before Hardening:** `GridConstruction::Percentage { spacing_pct: 0.012 }` (`1.20%` between grid levels), exits = `[AtrTrail, ProfitRatchet]`. On the scored window, it achieves `+19.2%` net return, `38` trades, zero liquidations, and `5.42%` max drawdown. Because `5.42% >= 4.99%`, `is_promotion_eligible()` rejects it outright.
- **After `harden_for_lower_dd`:**
  1. Grid spacing tightens by `0.75×`: `0.012 × 0.75 = 0.009` (`0.90%`, safely inside `[0.004, 0.03]`). Tighter spacing reduces the average adverse excursion required before a mean-reversion bounce closes the tranche in profit.
  2. `SmartBreakeven { atr_period: 14, arm_atr_multiple: 1.0, lock_atr_multiple: 0.2 }` is injected. Whenever a trade moves `+1.0 ATR` in favor, its stop ratchets to `+0.2 ATR`—eliminating full give-backs on sudden BTC reversal wicks.
  3. `SupertrendTrail { atr_period: 14, multiplier: 2.0 }` is injected, capping trend-reversal bleed if a breakout fails.
- **Replayed Result:** Net return moderates slightly from `+19.2%` to `+16.4%`, but max drawdown drops from `5.42%` to `3.85%`. The hardened twin now clears `< 4.99%` with `1.14%` of headroom and advances to blind 70/30 OOS scoring.

### Line-by-Line Annotated Code Walkthrough 3: Hard Risk Gates & Zero-BBO Pricing

In `crates/engine/src/model.rs`, the drawdown ceiling and liquidation ban are enforced as hard boolean gates across every promotion and ranking path:

```rust
// crates/engine/src/model.rs
pub const MIN_BACKTEST_TRADES: usize = 3;
/// Shared hard ceiling for candidate drawdown. The strict inequality is used
/// by every promotion and ranking path, so a result at 5% is rejected.
pub const MAX_FULL_WINDOW_DRAWDOWN_PCT: f64 = 4.99;

pub fn is_promotion_eligible(res: &BacktestResult) -> bool {
    let (_, _, campaign_profit_factor) = res.campaign_metrics();
    !res.contains_liquidation()
        && res.total_return_pct > 0.0
        && !res.trades.is_empty()
        && campaign_profit_factor >= 1.0
        && res.max_drawdown.is_finite()
        && (0.0..MAX_FULL_WINDOW_DRAWDOWN_PCT).contains(&res.max_drawdown)
}
```

Three invariants are locked down right here:
1. **Strict `< 4.99%` Drawdown Ceiling:** Using Rust's half-open range `0.0..MAX_FULL_WINDOW_DRAWDOWN_PCT` guarantees that `4.99%`, `5.00%`, `NaN`, and negative values are rejected outright.
2. **Zero Liquidations:** `!res.contains_liquidation()` is checked before any score is ever computed.
3. **Zero BBO Pricing Parity:** Inside `crates/engine/src/alternative_grid.rs`, every entry, stop, and exit fill is computed deterministically from `current_price` plus `slippage_bps / 10_000.0` (e.g., `current_price * (1.0 + slippage_bps / 10_000.0)` for buys and `current_price * (1.0 - slippage_bps / 10_000.0)` for sells)—never from `live_bbo`, WebSocket order books, or REST BBO snapshots.

#### Why Zero-BBO Pricing Beats Simulated Order-Book Fills

Many retail crypto backtesters attempt to gate entries on live Best Bid/Offer (`live_bbo`) spreads in paper trading while backtesting on OHLCV closes. That creates a silent, fatal divergence:
- Historical candle databases (`bars.sqlite3`) do not contain tick-level L1 order-book depth, so the backtester cannot reproduce BBO gates.
- In volatile BTC moves, WebSocket BBO feeds can lag or print transient wide-spread ticks that block a paper exit while the backtester assumes a clean fill—or worse, allow a paper entry at a phantom mid-price that never executes in production.
- By strictly forbidding BBO in both `standalone_backtester` and `paper_bot` and applying a deterministic `slippage_bps` haircut to `current_price`, every single backtest fill is 100% reproducible, conservative, and aligned with paper execution.

---

## 9.4 Performance Engineering in Rust: Why 30,000 Candidates Every 5 Minutes Works

Running 30,000 combined `LONG + SHORT` backtests every 5 minutes in Python/Pandas would require a distributed compute cluster. In JEPA Trader, it completes comfortably on a single Apple Silicon workstation because of four deliberate Rust engineering choices:

1. **Staged Pruning Over Cartesian Search:** Evaluating `2,500` entry candidates + `2,500` exit candidates + targeted finalist combinations explores a vastly larger effective parameter space than a flat grid at a fraction of the compute cost.
2. **Pre-Loaded Contiguous Bar Slices:** Candles are loaded once per timeframe from `bars.sqlite3` into a contiguous `Vec<tr_core::Bar>`, keeping the inner replay loop L1/L2 cache-friendly with zero SQLite round-trips during evaluation.
3. **Zero-Allocation Replay & Stack-Allocated Enums:** `AlternativeEntry` and `GridExitFamily` are compact `Copy` enums. Checking discriminants, updating causal indicators, and simulating fills happen on the stack without heap allocations or garbage collection pauses.
4. **Deterministic Seeded Execution:** Every stage derives its PRNG seed deterministically from the run seed (`stage2_seed = deterministic_seed ^ 0x4558_4954_0000_0002`), with zero LLM calls and zero non-deterministic RNG in the replay loop—so any candidate discovered today can be replayed bit-for-bit six months from now.

---

## 9.5 Trade-Offs & Pitfalls

Even a fast, staged Rust backtester has real failure modes you must respect:

1. **Greedy Stacking Can Over-Complicate:** Stacking 8 entries and 8 exits adds degrees of freedom. If you don't gate stacked ensembles on blind out-of-sample (OOS) performance (Chapter 10), an `8×8` stack will almost always beat a `2×3` stack in-sample simply by fitting more historical quirks.
2. **Strict `< 4.99%` DD Can Starve Volatile Regimes:** During extreme Bitcoin volatility spikes, legitimate trend-following strategies may briefly experience 5–6% intrabar drawdown. The `< 4.99%` gate intentionally trades away some upside capture in exchange for capital preservation and zero liquidation risk.
3. **5-Minute Refresh Cadence vs. Regime Stability:** Re-running discovery every 5 minutes keeps the system responsive, but promoting a brand-new strategy every 5 minutes would cause thrashing. That is why promotion requires beating the composite OOS score and why `paper_bot` / `live_bot` route through the JEPA Regime Playbook rather than blindly chasing the latest tick.

---

## 9.6 Builder's Checklist

Apply these five rules when building your own strategy discovery engine:

- [ ] **Replace flat grid search with a staged funnel.** Isolate entry edge, then exit quality, then cross-pollinate finalists before pairing `LONG` and `SHORT` legs.
- [ ] **Enforce combined LONG + SHORT at the discovery layer.** Never allow your backtester to rank or promote single-direction strategies.
- [ ] **Stack for diversity, not redundancy.** When building multi-signal ensembles, deduplicate by mechanism family (`std::mem::discriminant`) and reward candidates that fill uncovered time gaps.
- [ ] **Hard-code risk ceilings as boolean gates.** Reject any candidate with a liquidation event, profit factor `< 1.0`, or drawdown `>= 4.99%` before it ever reaches ranking.
- [ ] **Keep execution pricing BBO-free and deterministic.** Use `current_price` + fixed slippage in both backtesting and paper trading so simulation stays honest.

---

## 9.7 Review Questions

1. Why does `merge_gap_filling` require new ensemble candidates to fill profitable trades at least 4 hours away from already-covered entries, rather than simply stacking the top-8 highest-return candidates?
2. What is the purpose of the `harden_for_lower_dd` mutation during staged research, and what two protective exit mechanisms does it inject?
3. Why is `MAX_FULL_WINDOW_DRAWDOWN_PCT = 4.99` enforced as a hard boolean gate in `is_promotion_eligible` rather than just a soft penalty in the objective function?

---

# Chapter 10: Blind Out-of-Sample Scoring & The Strategy Library

> *"If you rank strategies by raw total return, you are not selecting the best trading system—you are selecting the luckiest fluke in your search space."*

---

## 10.1 The Failure Mode: Why Raw Profit and Naive Win Rate Lie

Imagine your staged backtester finishes evaluating 30,000 combined `LONG + SHORT` candidates across `5m`, `15m`, and `30m`. Every survivor has already passed the hard risk gates (`< 4.99%` max drawdown, zero liquidations, profit factor `>= 1.0`, both legs active). Now you have to pick a single winner to promote.

If you rank candidates by raw total return, raw win rate, or even a naive Sharpe or Calmar ratio, three statistical traps will quietly destroy your live account:

1. **The Tiny-Sample 100% Win-Rate Fluke:** A strategy that takes 5 lucky trades and wins all 5 has a `100%` win rate and a tiny `0.8%` drawdown. Under a naive Calmar ratio (`return / drawdown`), dividing by `0.008` inflates its score by `125×`, crowning a statistically meaningless fluke over a battle-tested 45-trade workhorse with a `68.9%` win rate.
2. **In-Sample Regime Memorization:** A strategy with 8 entries and 8 exits has enough degrees of freedom to memorize the first 70% of a historical candle window, racking up impressive in-sample profit while quietly bleeding out during the most recent 30% of price action.
3. **Amnesia Across Research Cycles:** If your backtester simply overwrites a single `winner.json` every 5 minutes, you lose institutional memory. When Bitcoin shifts from `Trending Up` to `Mean-Reverting`, your engine has no catalog of previously validated, regime-matched specialists to draw from.

### Failure Autopsy: How Naive Calmar / Sharpe Ranking Promotes Curve-Fit Blowups

Consider two real-world candidate profiles from a 15-minute `BTCUSDT` research cycle:

- **Candidate A (The Lucky 5-Trade Fluke):** Caught one volatile breakout and four quick mean-reversion scalps. Total return = `+24.0%`, max drawdown = `0.8%`, win rate = `100%` (`5/5` wins), `n = 5` trades.
- **Candidate B (The Robust 45-Trade Combined L+S Workhorse):** Traded steadily across bull, chop, and pullback phases on both `LONG` and `SHORT` legs. Total return = `+18.5%`, max drawdown = `3.8%`, win rate = `68.9%` (`31/45` wins), `n = 45` trades.

Under a naive Calmar ratio (`Total Return / Max Drawdown`):
- **Candidate A** scores `24.0 / 0.8 = 30.00`.
- **Candidate B** scores `18.5 / 3.8 = 4.87`.

Naive Calmar doesn't just prefer Candidate A—it rates the 5-trade fluke **6.16× higher** than the 45-trade workhorse. The moment you deploy Candidate A live, its true underlying win rate (which could easily be `45%` given a 5-trade sample) asserts itself, and its uncalibrated drawdown explodes past `5%`.

JEPA Trader eliminates all three traps with a **70/30 blind out-of-sample (OOS) walk-forward check**, an **institutional composite scoring formula**, and a persistent **SQLite `strategy_library`** shared across all processes.

---

## 10.2 The Core Concept: Blind 70/30 OOS & Statistically Shrunk Scoring

### 1. The 70/30 Blind Out-of-Sample Split

Every combined `LONG + SHORT` candidate that reaches the final pairing stage in `staged_research.rs` is evaluated twice:

- **Full-Window Replay:** Measures overall structural consistency across the entire scored candle window.
- **Blind 30% OOS Replay:** Isolates the most recent 30% of scored bars (`oos_start = config.warmup_start + (scored_len * 7) / 10`) and replays the exact same `CombinedLongShortParams` strictly forward. If the OOS slice suffers a liquidation—or fails to replay cleanly—it receives a harsh `-10.0` penalty.

The candidate's internal research score weights the **blind OOS slice higher than the full window**:

$$\text{Blended Score} = 0.45 \times \text{Score}_{\text{full}} + 0.55 \times \text{Score}_{\text{OOS}}$$

This blended score is further modulated by three behavioral multipliers:
- **Regime Coverage (`coverage_multiplier`):** Rewards strategies that are profitable across multiple JEPA market regimes (`1.0 + 0.15 * (profitable_regimes - 1)`).
- **Trade Activity (`trade_activity_mult`):** Gently rewards statistical sample depth up to 30 trades (`((trades.min(30)) / 7.0).sqrt().clamp(0.75, 1.85)`).
- **Idle-Gap Decay (`max_idle_gap_factor`):** Penalizes strategies that go dormant for long stretches (`(12.0 / max_gap_hours.max(12.0)).powf(0.75)`).

#### Worked Example: In-Sample Memorizer vs. All-Weather Specialist (70/30 Blended Score)

To see how the 70/30 OOS split and behavioral multipliers work together inside `staged_research.rs`, compare two combined `LONG + SHORT` ensembles evaluated on the same 14-day `15m` window:

- **Ensemble X (In-Sample Memorizer):**
  - `Score_full = 6.20`, `Score_OOS = 0.40` (bleeds on the most recent 30% of bars)
  - `profitable_regimes = 1`, `trades = 14`, `max_gap_hours = 36.0h`
  - `blended_score = 0.45(6.20) + 0.55(0.40) = 2.79 + 0.22 = 3.01`
  - `coverage_multiplier = 1.0 + 0.15(1 - 1) = 1.00`
  - `trade_activity_mult = sqrt(14 / 7) = 1.414`
  - `gap_mult = (12.0 / 36.0)^0.75 = 0.439`
  - **Final Stage-3 Score:** `3.01 × 1.00 × 1.414 × 0.439 = 1.87`

- **Ensemble Y (All-Weather Specialist):**
  - `Score_full = 4.10`, `Score_OOS = 3.90` (holds its edge on the blind 30% tail)
  - `profitable_regimes = 3`, `trades = 28`, `max_gap_hours = 10.0h`
  - `blended_score = 0.45(4.10) + 0.55(3.90) = 1.845 + 2.145 = 3.99`
  - `coverage_multiplier = 1.0 + 0.15(3 - 1) = 1.30`
  - `trade_activity_mult = sqrt(28 / 7) = 2.00 -> clamped to 1.85`
  - `gap_mult = (12.0 / 12.0)^0.75 = 1.00`
  - **Final Stage-3 Score:** `3.99 × 1.30 × 1.85 × 1.00 = 9.60`

Even though Ensemble X looked `51%` stronger on the full window (`6.20` vs. `4.10`), Ensemble Y crushes it by **5.1×** (`9.60` vs. `1.87`) once blind OOS stability, multi-regime coverage, sample depth, and idle-gap decay are applied.

### 2. Dissecting the Institutional Composite Score

When comparing the winning combined `LONG + SHORT` candidates across `5m`, `15m`, and `30m` in `standalone_backtester.rs`, raw profit is never used. Instead, JEPA Trader ranks timeframes using a three-factor **Institutional Composite Score**:

$$\text{Composite} = \underbrace{\frac{\ln(1 + R)}{\max(\text{DD},\; 0.05)}}_{\text{Log-Calmar}} \times \underbrace{\text{Wilson}_{\text{LB}}(p, n, z=1.0)}_{\text{Wilson Lower-Bound WR}} \times \underbrace{\frac{n}{n + 10}}_{\text{Bayesian Shrinkage}}$$

Why every single term is essential:

| Component | Formula | What Trap It Prevents |
| :--- | :--- | :--- |
| **Log-Calmar** | $\frac{\ln(1 + R)}{\max(\text{DD}, 0.05)}$ | Replaces arithmetic return with **Kelly log-wealth growth** (penalizing volatility drag) and floors drawdown at `5%` (`0.05`) so a `0.8%` DD fluke cannot divide by near-zero and blow up the score. |
| **Wilson Lower-Bound WR** | $\frac{p + \frac{z^2}{2n} - z\sqrt{\frac{p(1-p) + \frac{z^2}{4n}}{n}}}{1 + \frac{z^2}{n}}$ | Computes the conservative lower confidence bound (`z = 1.0`) of the binomial win rate. A 5-for-5 (`100%`) fluke is automatically shrunk to `83.3%`, while a 31-for-45 (`68.9%`) strategy retains most of its credibility. |
| **Bayesian Shrinkage** | $\frac{n}{n + 10}$ | Applies a Beta-style sample-size prior with pseudocount `10`. At `n = 5` trades, confidence is only `5 / 15 = 0.333`; at `n = 45` trades, confidence rises to `45 / 55 = 0.818`. |

### Worked Numerical Example: Lucky 5-Trade Fluke vs. Robust 45-Trade Workhorse

Let's run our two autopsy candidates (**Candidate A** and **Candidate B**) through `score_combined_report` step by step.

#### Step 1: Candidate A (`R = +24.0%`, `DD = 0.8%`, `WR = 100%`, `n = 5`)
1. **Log-Calmar (with 5% DD floor):**
   - `ret_frac = 0.24`, `dd_frac = max(0.008, 0.05) = 0.05`
   - $\text{Log-Calmar}_A = \frac{\ln(1.24)}{0.05} = \frac{0.21511}{0.05} = \mathbf{4.3022}$
2. **Wilson Lower-Bound Win Rate (`p = 1.0`, `n = 5`, `z = 1.0`):**
   - $\text{denom} = 1 + \frac{1}{5} = 1.2000$
   - $\text{center} = 1.0 + \frac{1}{10} = 1.1000$
   - $\text{margin} = 1.0 \times \sqrt{\frac{1.0(0.0) + 1/20}{5}} = \sqrt{0.01} = 0.1000$
   - $\text{Wilson}_A = \frac{1.1000 - 0.1000}{1.2000} = \mathbf{0.8333}$
3. **Bayesian Shrinkage (`n = 5`):**
   - $\text{Bayesian}_A = \frac{5}{5 + 10} = \mathbf{0.3333}$
4. **Final Composite Score:**
   - $\text{Composite}_A = 4.3022 \times 0.8333 \times 0.3333 = \mathbf{1.1951}$

#### Step 2: Candidate B (`R = +18.5%`, `DD = 3.8%`, `WR = 68.9%`, `n = 45`)
1. **Log-Calmar (with 5% DD floor):**
   - `ret_frac = 0.185`, `dd_frac = max(0.038, 0.05) = 0.05`
   - $\text{Log-Calmar}_B = \frac{\ln(1.185)}{0.05} = \frac{0.16974}{0.05} = \mathbf{3.3949}$
2. **Wilson Lower-Bound Win Rate (`p = 0.6889`, `n = 45`, `z = 1.0`):**
   - $\text{denom} = 1 + \frac{1}{45} = 1.0222$
   - $\text{center} = 0.6889 + \frac{1}{90} = 0.7000$
   - $\text{margin} = 1.0 \times \sqrt{\frac{0.6889(0.3111) + 1/180}{45}} = \sqrt{\frac{0.21988}{45}} = 0.0699$
   - $\text{Wilson}_B = \frac{0.7000 - 0.0699}{1.0222} = \mathbf{0.6164}$
3. **Bayesian Shrinkage (`n = 45`):**
   - $\text{Bayesian}_B = \frac{45}{45 + 10} = \mathbf{0.8182}$
4. **Final Composite Score:**
   - $\text{Composite}_B = 3.3949 \times 0.6164 \times 0.8182 = \mathbf{1.7122}$

#### Side-by-Side Verdict

| Metric | Candidate A (5-Trade Fluke) | Candidate B (45-Trade Workhorse) | Winner |
| :--- | :---: | :---: | :---: |
| Naive Calmar (`R / DD`) | `30.00` | `4.87` | A (6.16× distortion) |
| Log-Calmar (5% DD floor) | `4.3022` | `3.3949` | A (by 1.27×) |
| Wilson Lower-Bound WR | `0.8333` | `0.6164` | A (shrunk from 100%) |
| Bayesian Shrinkage `n/(n+10)` | `0.3333` | `0.8182` | **B (by 2.45×)** |
| **Institutional Composite Score** | **`1.1951`** | **`1.7122`** | **B (+43.3% higher)** |

> **Why This Matters in Production:** Even though Candidate A had higher raw return (`+24.0%` vs. `+18.5%`), lower drawdown (`0.8%` vs. `3.8%`), and a perfect `100%` win rate, the Institutional Composite Score decisively promotes Candidate B by `+43.3%`—preventing a tiny-sample fluke from ever touching live capital.

---

## 10.3 How It Works in JEPA Trader

### Scoring & Archival Data Flow

```text
  5m Winner (Combined L+S)  --+
                              |     +-----------------------------------------+
  15m Winner (Combined L+S) --+---> | score_combined_report()                 |
                              |     |  - Gate: is_promotion_eligible()        |
  30m Winner (Combined L+S) --+     |  - Log-Calmar * Wilson_LB * n/(n+10)    |
                                    +-------------------+---------------------+
                                                        |
                          +-----------------------------+-----------------------------+
                          |                                                           |
                          v                                                           v
          +-------------------------------+                       +-----------------------------------+
          | select_best_timeframe_winner()|                       | SQLite: bars.sqlite3              |
          |  - Picks top TF (5m/15m/30m)  |                       | Table: strategy_library           |
          |  - Logs Log-Wealth CVaR (95%) |                       |  - Hard rule: direction='combined'|
          |  - Serves /results & /signal  |                       |  - Indexed by (regime, score DESC)|
          |    to paper_bot (:8787)       |                       |  - Feeds JEPA Regime Playbook     |
          +-------------------------------+                       +-----------------------------------+
```

### Line-by-Line Annotated Code Walkthrough 1: Blind 70/30 OOS Replay

In `crates/engine/src/staged_research.rs`, every candidate pair is replayed on the blind 30% tail before computing its `blended_score`:

```rust
// crates/engine/src/staged_research.rs
let has_both_legs = combined_result_has_both_legs(&result);
let profitable_regimes = count_profitable_regimes(&result);
let coverage_multiplier = 1.0 + 0.15 * profitable_regimes.saturating_sub(1) as f64;
let trade_activity_mult =
    ((result.trades.len().min(30) as f64) / 7.0).sqrt().clamp(0.75, 1.85);

// 1. Slice the most recent 30% of scored bars for blind out-of-sample replay.
let scored_len = window.len().saturating_sub(config.warmup_start);
let oos_start = config.warmup_start + (scored_len * 7) / 10;
let oos_score = if oos_start + 8 < window.len() {
    let oos_params = crate::alternative_grid::CombinedLongShortParams {
        long: cand_long.clone(),
        short: cand_short.clone(),
        long_allocation: long_alloc,
        short_allocation: short_alloc,
    };
    // 2. Replay strictly forward using current_price + slippage_bps (zero BBO).
    match crate::alternative_grid::run_combined_long_short_replay_range(
        symbol, interval_minutes, window, oos_params,
        config.capital, config.slippage_bps, config.commission,
        oos_start, window.len(), None,
    ) {
        Ok(oos_res) if !oos_res.contains_liquidation() => risk_adjusted_score(&oos_res),
        _ => -10.0, // Hard penalty for any OOS liquidation or replay failure.
    }
} else {
    risk_adjusted_score(&result)
};
// 3. Weight blind OOS (55%) higher than full-window (45%).
let blended_score = 0.45 * risk_adjusted_score(&result) + 0.55 * oos_score;
let gap_mult = max_idle_gap_factor(&result);
let score = if blended_score > 0.0 {
    blended_score * coverage_multiplier * trade_activity_mult * gap_mult
} else {
    blended_score / gap_mult.max(0.1)
};
```

### Line-by-Line Annotated Code Walkthrough 2: `score_combined_report`

In `crates/engine/src/bin/standalone_backtester.rs`, `score_combined_report` implements the exact Log-Calmar × Wilson × Bayesian Shrinkage formula across `5m`, `15m`, and `30m`:

```rust
// crates/engine/src/bin/standalone_backtester.rs
fn score_combined_report(
    report: &StagedResearchReport,
) -> Option<(f64, f64, f64, f64, f64, usize)> {
    let cls = report.combined_long_short.as_ref()?;
    let res = &cls.result;
    let trade_count = res.total_trades.max(res.trades.len());
    // 1. Hard eligibility gate: >= 3 trades, < 4.99% DD, zero liquidations, PF >= 1.0.
    if trade_count < tr_engine::MIN_BACKTEST_TRADES || !tr_engine::is_promotion_eligible(res) {
        return None;
    }
    if !res.win_rate.is_finite() || !res.total_return_pct.is_finite() {
        return None;
    }
    // 2. Wilson lower-bound win rate (z = 1.0) shrinks tiny-sample 100% flukes.
    let n = trade_count as f64;
    let p = (res.win_rate / 100.0).clamp(0.0, 1.0);
    let z = 1.0_f64;
    let denom = 1.0 + (z * z) / n;
    let center = p + (z * z) / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + (z * z) / (4.0 * n)) / n).sqrt();
    let wilson_wr = ((center - margin) / denom).clamp(0.0, 1.0);

    // 3. Bayesian sample-size shrinkage n / (n + 10).
    let bayesian_conf = n / (n + 10.0);

    // 4. Kelly Log-Calmar with 5% drawdown floor.
    let dd_frac = (res.max_drawdown / 100.0).max(0.05);
    let ret_frac = res.total_return_pct / 100.0;
    let composite = if ret_frac > 0.0 {
        let log_calmar = (1.0 + ret_frac).ln() / dd_frac;
        log_calmar * wilson_wr * bayesian_conf
    } else {
        res.total_return_pct / res.max_drawdown.max(5.0)
    };
    Some((
        composite, res.win_rate, res.total_return_pct / res.max_drawdown.max(5.0),
        res.total_return_pct, res.max_drawdown, trade_count,
    ))
}
```

`select_best_timeframe_winner` then picks the highest-scoring timeframe using deterministic `f64::total_cmp` tie-breakers (composite score $\rightarrow$ risk-adjusted score $\rightarrow$ win rate $\rightarrow$ total return).

### Line-by-Line Annotated Code Walkthrough 3: The SQLite `strategy_library`

Every promoted combined `LONG + SHORT` winner is archived into the `strategy_library` table inside `bars.sqlite3` (`crates/engine/src/strategy_library.rs`). Notice how the **Always Combined LONG + SHORT** invariant is enforced directly at the database write boundary:

```rust
// crates/engine/src/strategy_library.rs
/// Inserts or updates a strategy in `strategy_library`.
///
/// Hard Rule: rejects any entry whose `direction` is not `"combined"` (case-insensitive).
pub fn upsert_strategy(db_path: &Path, entry: &StrategyLibraryEntry) -> Result<()> {
    if !entry.direction.eq_ignore_ascii_case("combined") {
        bail!(
            "strategy_library only accepts combined LONG+SHORT strategies (direction='combined'), got '{}'",
            entry.direction
        );
    }
    let conn = open_connection(db_path)?;
    ensure_schema(&conn)?;
    // INSERT INTO strategy_library (...) ON CONFLICT(id) DO UPDATE ...
    // Always writes literal "combined" into the direction column.
    Ok(())
}
```

Each row stores:
- **Identity & Provenance:** `id` (e.g., `combined:15m:<long_id>+<short_id>`), `symbol`, `interval_minutes`, `direction` (`"combined"`), `regime` (dominant JEPA regime), `source`, `created_at`, `updated_at`.
- **Performance Telemetry:** `net_pnl`, `profit_factor`, `win_rate`, `max_drawdown_pct`, `trade_count`, `score`.
- **Full Reproducible Spec:** `entry_summary`, `exit_summary`, and `params_json` containing both `long_params`, `short_params`, `long_allocation`, and `short_allocation`.

Three composite indexes—`idx_strategy_library_regime_score (regime, score DESC, updated_at DESC)`, `idx_strategy_library_score (score DESC, updated_at DESC)`, and `idx_strategy_library_interval (interval_minutes, score DESC, updated_at DESC)`—allow `standalone_backtester` to scale `strategy_library` to **10,000 genuine combined `LONG + SHORT` winners** with continuous 5-day rolling retesting, batched SQLite refreshes, pruning, mutation, and optimization, while prioritizing multi-regime coverage, sample size, and profit over low-drawdown flukes. Both `bot.rs` and `paper_bot.rs` (`/api/library`) use the shared `resolve_strategy_library_db` helper so an empty local SQLite file can never shadow the populated runtime library.

#### Case Study: How `strategy_library` Prevents Regime-Shift Amnesia

Suppose Bitcoin spends four days in a clean `Trending Up` regime. During those four days, `standalone_backtester` repeatedly promotes trend-following combined `LONG + SHORT` ensembles (`EmaPullback + KeltnerBreak` on the long leg, tight counter-trend hedges on the short leg). On Day 5, volatility compresses and BTC enters a tight `Mean-Reverting` range between `$96,200` and `$97,800`.

- **Without a Persistent Strategy Library:** A stateless backtester that only keeps `winner.json` is stuck trading a trend-following breakout strategy into chop until enough range-bound candles accumulate for a new 5-minute research cycle to organically rediscover mean reversion—bleeding death-by-a-thousand-cuts for 12–24 hours.
- **With `strategy_library` in `bars.sqlite3`:** The moment the JEPA Regime Playbook detects the transition to `Mean-Reverting`, it queries `best_strategy_for_regime(&db, "Mean-Reverting")`. Using `idx_strategy_library_regime_score`, SQLite returns the highest-scoring previously validated `direction = 'combined'` mean-reversion specialist (complete with its full `params_json` payload for both `long_params` and `short_params`) in under `0.5 ms`. `standalone_backtester` immediately re-evaluates that archived specialist on the current candle window to confirm it still clears `< 4.99%` DD and zero liquidations before routing it to `paper_bot` and `live_bot`.

Institutional memory turns every past research cycle into a compounding asset rather than disposable compute.

---

## 10.4 Trade-Offs & Pitfalls

1. **70/30 OOS Reuse Across Repeated Cycles:** If you run 30,000 candidates every 5 minutes against the same rolling 30% OOS tail, repeated selection can still introduce mild multiple-testing bias. That is why JEPA Trader pairs OOS scoring with **continuous paper-trading forward validation** (Chapter 11) and **precision-first JEPA gates** (Chapter 7).
2. **Bayesian Prior Strength (`n + 10`):** A pseudocount of `10` is well-calibrated for `5m`–`30m` intraday crypto strategies. If you adapt this architecture to daily or weekly bars where a full year produces only 8 trades, you must lower the pseudocount or risk over-shrinking valid low-frequency strategies.
3. **Library Staleness:** A strategy that dominated `Mean-Reverting` three months ago may decay if Bitcoin's microstructure shifts. That is why `standalone_backtester` re-evaluates top library strategies on the current candle window before assigning them as complementary specialists in the JEPA Regime Playbook.

---

## 10.5 Builder's Checklist

Before moving to Part IV (Execution & Live Operations), verify these five engineering standards:

- [ ] **Hold out a blind 30% OOS slice during ranking.** Weight OOS performance higher than full-window performance (`0.55` vs. `0.45`) and heavily penalize any OOS liquidation.
- [ ] **Replace raw return with Log-Calmar × Wilson × Bayesian Shrinkage.** Floor drawdown (e.g., at `5%`), shrink win rates with a Wilson lower bound, and discount small trade counts with `n / (n + k)`.
- [ ] **Enforce invariants at the persistence boundary.** Your database layer should reject single-direction strategies (`direction != "combined"`) with a hard error.
- [ ] **Version full parameter payloads, not just metrics.** Store complete `long_params`, `short_params`, allocations, and dominant regime in SQLite so any archived strategy can be replayed deterministically.
- [ ] **Re-score archived specialists on live windows.** Never route live capital to a stale library entry without verifying its behavior on recent candles.

---

## 10.6 Review Questions

1. Suppose Strategy A has `12%` return, `1.0%` max drawdown, `100%` win rate over `3` trades. Strategy B has `18%` return, `4.2%` max drawdown, `68%` win rate over `40` trades. Which strategy scores higher under `score_combined_report`, and which specific terms drive the difference?
2. Why does `score_combined_report` floor `dd_frac` at `0.05` (`5%`) when computing Log-Calmar, even though `is_promotion_eligible` already requires `max_drawdown < 4.99%`?
3. How does the `strategy_library` table in `bars.sqlite3` bridge the gap between `standalone_backtester` and the JEPA Regime Playbook?

---

# Chapter 11: Paper Trading, Hot-Reloading & The 6-Tab Portal

> *"A backtest tells you what your strategy might have done in a museum. Paper trading tells you whether your data pipeline, hot-reload mechanics, and state persistence can survive a live market without silently drifting."*

---

## 11.1 The Failure Mode: The "Backtest-to-Paper" Execution Chasm

Many quantitative traders build a fast backtester, discover a promising strategy, and then write a completely separate script to run it in paper trading. Within forty-eight hours, three silent failures usually appear:

1. **Logic Drift:** The paper bot uses slightly different indicator warm-up lengths, evaluates signals on an unclosed candle instead of waiting for bar close, forgets to apply the same JEPA Fakeout or Fast-Exit gates, or silently restricts execution to `LONG`-only because of a stray configuration flag.
2. **Pricing Divergence:** The backtester assumes fills at candle close plus fixed slippage, while the paper bot suddenly starts polling a WebSocket Best Bid/Offer (BBO) feed. Now a strategy that looked rock-solid in historical simulation starts rejecting entries or getting phantom fills on thin-book ticks that never existed in the backtest.
3. **Operational Blindness:** The bot runs in a headless terminal, printing dense JSON logs that nobody reads. When a strategy stops trading—or worse, enters a bad trade during a regime shift—the operator has no visual way to inspect the live candlestick chart, active indicator overlays, or JEPA regime state in real time.

A paper-trading layer is not a toy simulator. It is your **production dress rehearsal**. It must execute the exact same deterministic math as the backtester, enforce the exact same hard safety invariants in compiled code, survive process restarts without losing position accounting, and expose its internal state through a low-latency visual control plane.

In JEPA Trader, this layer is split cleanly into two independent Rust binaries:

- **`paper_bot` (`:8787`)**: A deterministic forward-testing daemon that hot-loads promoted combined `LONG + SHORT` strategies from `standalone_backtester` (`:8788`), enforces zero-BBO execution pricing, and persists state transactionally to SQLite `state.sqlite3` (`paper_state` table, with atomic `paper_state.fallback.json` fallback).
- **`portal_server` (`:8780`, crate `tr-portal`)**: A lightweight Tokio reverse-proxy and Server-Sent Events (SSE) aggregator that unifies all three trading daemons (`:8788`, `:8787`, `:8789`) into a single 6-tab visual control plane.

---

## 11.2 Inside `paper_bot` (`:8787`): Deterministic Forward-Testing

`paper_bot` (`crates/engine/src/bin/paper_bot.rs`) wraps `PaperTradingRunner` and runs a deterministic tick loop (default `--tick-secs 60`) alongside an embedded HTTP API on port `:8787`. Every design decision in `paper_bot` exists to guarantee **bit-for-bit parity** with the backtester.

```text
+-------------------------------------------------------------------------+
|                    PAPER TRADING EXECUTION LOOP (:8787)                 |
+-------------------------------------------------------------------------+
|                                                                         |
|  1. 1-Candle Hot-Load from Backtester (:8788)                           |
|     - Polls /results and /signal (or reads validated paper.json)        |
|     - Validates promotion shape via AlternativeGridParams               |
|     - Rejects zero-trade exploratory candidates                         |
|                                                                         |
|  2. Hard Invariant Enforcement (Compiled in Rust)                       |
|     - PaperDirectionMode::Both (ALWAYS Combined LONG + SHORT)           |
|     - Zero BBO: fills priced strictly at current_price + 5 bps slippage |
|     - Disk-mtime hot-reload of jepa_regime_playbook.json &              |
|       neural_jepa_capability.json (zero downtime)                       |
|                                                                         |
|  3. State Persistence & Observability                                   |
|     - Transactional writes -> state.sqlite3 (paper_state) + fallback    |
|     - Exposes live state, trades, & equity curve to portal_server       |
|                                                                         |
+-------------------------------------------------------------------------+
```

### Enforcing Parity on Hot-Reload

One subtle bug in automated trading suites is **stale or malformed strategy promotion**. If a research process writes a partial JSON file, or if an exploratory search stage emits a zero-trade candidate that happens to have `0.0%` drawdown, a naive paper bot might crash, silently fall back to an ancient strategy, or display a misleading "active strategy" label in the UI.

`paper_bot` prevents this by running the exact same promotion-shape validator (`AlternativeGridParams::validate_for_promotion()`) in both the execution runner and the dashboard loader:

```rust
// crates/engine/src/bin/paper_bot.rs (annotated excerpt)
let params: tr_engine::AlternativeGridParams =
    serde_json::from_value(alt.clone()).ok()?;
params.validate_for_promotion().ok()?;
```

If a candidate JSON payload is missing required grid spacing, has out-of-bounds safety EMA periods, or violates the combined `LONG + SHORT` structure, deserialization or `validate_for_promotion()` fails closed. The runner keeps its last known-good strategy rather than loading a broken one.

Similarly, for candidate tables rendered in the dashboard, `paper_bot` explicitly rejects zero-trade exploratory rows:

```rust
fn is_dashboard_candidate(metrics: &serde_json::Value) -> bool {
    let campaigns = metrics
        .get("campaign_count")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let trades = metrics
        .get("trade_count")
        .and_then(serde_json::Value::as_u64)
        .or_else(|| metrics.get("fill_count").and_then(serde_json::Value::as_u64))
        .unwrap_or(0);
    campaigns > 0 && trades > 0
}
```

### Zero-BBO Execution & Combined L+S Invariants

Two hard invariants are compiled directly into `paper_bot` so no configuration mistake can override them:

1. **Combined `LONG + SHORT` Only (`PaperDirectionMode::Both`):** Both long and short legs are always active. If a user or upstream JSON tries to restrict paper trading to `long`-only or `short`-only, the engine rejects or normalizes it back to combined execution. In crypto perpetuals, directional regimes flip violently; a paper bot that only tests one side hides half of your tail risk.
2. **Zero BBO Dependency:** Every paper entry and exit is priced strictly from `current_price` plus configured slippage (5 bps, or `0.0005`). `paper_bot` never gates on, requires, or blocks entries or exits using `live_bbo`, WebSocket BBO, or REST BBO. When you compare a 24-hour paper ledger against a deterministic replay of the same 24 hours in `standalone_backtester`, the fill prices match to the exact basis point.

### Worked Scenario 1: Tracing a 1-Candle Hot-Reload End to End

To see how these pieces interlock under live market conditions, trace what happens across a single 15-minute candle close (`14:15:00 UTC`) when the backtester promotes a new combined strategy and the 90-minute JEPA trainer updates its weights on disk.

| Timestamp (UTC) | Component | Action & Verification |
| :--- | :--- | :--- |
| `14:14:58` | `standalone_backtester` (`:8788`) | Completes a 5-minute staged search pass across `5m`, `15m`, and `30m`. A new combined `15m` candidate passes `< 4.99%` max drawdown, zero liquidation, and positive out-of-sample expectancy. It updates `/results` and `/signal`. |
| `14:15:00` | Exchange / SQLite Cache | The `14:00–14:15` BTCUSDT 15m candle closes at `$94,210.00`. `tr-data` appends the closed bar to `bars.sqlite3`. |
| `14:15:02` | `paper_bot` (`:8787`) | Tick wakes up. Checks disk `mtime` on `neural_jepa_capability.json` and `jepa_regime_playbook.json`. Detects a newer `mtime` on `jepa_regime_playbook.json` (updated by the 90-minute trainer); atomically reloads the playbook in memory without restarting. |
| `14:15:03` | `paper_bot` (`:8787`) | Polls `http://127.0.0.1:8788/results` and `/signal`. Receives the new combined `15m` strategy payload. |
| `14:15:03` | Validation Gate | Parses both `long` and `short` `AlternativeGridParams`, runs `validate_for_promotion()`, and confirms `is_dashboard_candidate()` (`campaigns > 0 && trades > 0`). |
| `14:15:03` | Position-Safe Handoff | Checks if `state.sqlite3` (`paper_state` table) currently holds an open position. **Case A (Flat):** Immediately activates the new strategy for the `14:15:00` bar. **Case B (In Position):** Keeps the existing position's exit rules intact until flattened, preventing orphaned positions when strategy parameters change. |
| `14:15:04` | Deterministic Evaluation | Evaluates the closed `14:15:00` bar through the active strategy's causal indicators, checks the JEPA regime (`Mean-Reverting` -> `recommended_action: "TRADE"`), and runs the calibrated Fakeout gate (which abstains if `enabled: false`). |
| `14:15:04` | Paper Execution | A `SHORT` entry triggers. Fill price is computed deterministically as `current_price * (1.0 - 0.0005) = $94,162.90` (5 bps adverse slippage). No BBO lookup is performed. |
| `14:15:05` | Transactional Persistence | Upserts the updated state into `state.sqlite3` (`paper_state` table) inside `~/Library/Application Support/Bybit BTC Strategy Lab/` under a file lock (with atomic write-then-rename fallback to `paper_state.fallback.json`). |
| `14:15:05` | `portal_server` (`:8780`) | Pushes the new state frame over `/api/stream` (SSE). The browser updates the Paper tab's equity curve, active strategy badge, and plots the `SHORT` entry marker on the `14:15` candle. |

Notice what did **not** happen in that 7-second window: no process was restarted, no open position was orphaned, no unvalidated JSON was trusted, and no non-deterministic BBO tick or LLM call touched the execution path.

### Crash-Safe Persistence & The `--once` Diagnostic Flag

After every tick, `paper_bot` persists its balance, open position, average entry price, unrealized/realized PnL, and trade ledger to SQLite `state.sqlite3` (`paper_state` table) inside the shared runtime directory (`~/Library/Application Support/Bybit BTC Strategy Lab/`), with an atomic write-then-rename fallback to `paper_state.fallback.json`. Because SQLite commits are ACID-transactional and the fallback uses write-then-rename, a sudden power loss or `SIGKILL` mid-write cannot leave a half-written, corrupt state file on disk.

If you want to verify state recovery or debug a single tick without running a background daemon, `paper_bot` exposes a `--once` flag:

```bash
# Run a single deterministic tick, persist state.sqlite3, and exit
./target/release/paper_bot --tick-secs 60 --port 8787 --once
```

> **Why This Matters in Production:** A `--once` flag turns a 24/7 daemon into a deterministic, testable unit. As we will see in Chapter 12, `scripts/stress_test.py` invokes `paper_bot --config-root <tmp> --once` against an ephemeral mock HTTP backtester on port `18788` to prove that 1-candle hot-loading works cleanly in under two seconds.

### Worked Scenario 3: Crash Recovery, `state.sqlite3` & 24-Hour Parity Audit

Suppose `paper_bot` is running on a Mac mini when a macOS update forces a reboot at `03:17 UTC` while the bot is holding an open `LONG` position (`0.045 BTC` entered at `$93,850.00` on the `03:00` 15-minute candle). Here is how transactional persistence and deterministic math prevent silent drift:

1. **Before the Reboot (`03:00:04 UTC`):** Immediately after the `LONG` fill, `paper_bot` upserts the updated state into `state.sqlite3` (`paper_state` table) inside `~/Library/Application Support/Bybit BTC Strategy Lab/` (and falls back to atomic `.paper_state.fallback.<pid>.tmp` -> `paper_state.fallback.json` if SQLite is unavailable). The snapshot records `balance_usdt`, `open_position` (`side: "long"`, `qty: 0.045`, `entry_price: 93850.0`, `bars_held: 1`), `active_strategy_id`, and the closed trade ledger.
2. **Reboot & Gap (`03:17–03:22 UTC`):** The machine restarts. No orders are missed on an exchange because this is paper mode, and no state file is corrupted because SQLite transactions (and `rename()` on APFS) are atomic.
3. **Resumption (`03:22:10 UTC`):** `paper_bot` starts up, loads `state.sqlite3` (`paper_state` table), and sees the open `0.045 BTC` `LONG` position. It backfills the `03:15` closed candle from `tr-data` (`bars.sqlite3`), increments `bars_held` to `2`, and evaluates the exact same exit rules (including the 2-Layer MLP Fast-Exit head if `bars_held <= max_bars_held`).
4. **24-Hour Parity Audit:** At the end of the day, you can verify zero drift by exporting the last 96 closed `15m` candles from `bars.sqlite3` and running the exact `active_strategy_id` through `standalone_backtester`. Because `paper_bot` enforces `PaperDirectionMode::Both` and prices every fill at `current_price ± 5 bps` (with zero BBO dependency), every entry timestamp, exit timestamp, and net `% PnL` matches the backtester to the cent.

---

## 11.3 Designing the Unified 6-Tab Portal (`tr-portal`, `:8780`)

Running four separate processes (`standalone_backtester`, `paper_bot`, `live_bot`, and `portal_server`) is ideal for **fault isolation**: a bug or slow query in the web dashboard can never panic the live execution loop, and restarting the backtester never interrupts an open paper or live position.

However, juggling four browser tabs and port numbers is terrible for operational ergonomics. `tr-portal` (`crates/portal/src/main.rs`) solves this by acting as a **lightweight Tokio reverse-proxy and Server-Sent Events (SSE) aggregator** on port `:8780`. It embeds a single-file web UI (`portal.html`) directly into the binary—zero Node.js build chain, zero external CDN dependencies—and proxies API calls to `:8788` (Backtester), `:8787` (Paper Bot), and `:8789` (Live Bot).

```text
                        Browser (http://127.0.0.1:8780)
                                      |
                        +-------------+-------------+
                        |  portal_server (:8780)    |
                        |  - MAX_CONCURRENT = 32    |
                        |  - MAX_REQUEST = 4 MB     |
                        |  - /api/stream (SSE)      |
                        |  - Fast health_client     |
                        +--+----------+----------+--+
                           |          |          |
             +-------------+          |          +-------------+
             v                        v                        v
  standalone_backtester           paper_bot                 live_bot
        (:8788)                    (:8787)                   (:8789)
  - /health, /results         - /health, /state         - /health, /state
  - /signal                   - /trades, /candles       - /audit (live_audit)
```

### Protecting Execution from Observability Traffic

A classic production mistake is letting a heavy dashboard query starve a trading bot's HTTP server or event loop. `portal_server` prevents this with three explicit resource guardrails:

1. **Bounded Concurrency (`MAX_CONCURRENT_CONNECTIONS = 32`):** A Tokio semaphore caps simultaneous client connections. Even if a browser tab leaks connections or an external script polls aggressively, `portal_server` sheds load cleanly instead of exhausting file descriptors.
2. **Bounded Payloads (`MAX_REQUEST_BYTES = 4 MB`):** Oversized HTTP requests are rejected immediately before buffering, preventing memory spikes.
3. **Split HTTP Clients (`health_client` vs. `client`):** `portal_server` maintains a dedicated, tight-timeout `health_client` for `/health` probes and a separate `client` for larger snapshot/candle proxies. If `standalone_backtester` is busy serializing a large candidate table, the Overview tab's health banner still responds in milliseconds rather than hanging.

### The Six Tabs and What Each One Answers

Every tab in `portal.html` is designed around a specific operational question—not vanity metrics:

| Tab | Upstream Source | Operational Question Answered |
| :--- | :--- | :--- |
| **1. Overview** | `:8788`, `:8787`, `:8789` | Are all three trading services healthy? What are the live latencies, current BTC regime, and headline Paper vs. Live PnL? |
| **2. Backtester** | `:8788` | What are the top combined L+S candidates across `5m`, `15m`, and `30m`? Which strategies passed `< 4.99%` max DD and were archived to `strategy_library`? |
| **3. JEPA & Playbook** | `:8788` + Disk JSON | Which regime is active (`Trending Up`, `Trending Down`, `Mean-Reverting`, `High-Vol Chop`)? What is the Markov stay probability? Are Fakeout and Fast-Exit gates active or abstaining? |
| **4. Paper** | `:8787` | What is the live paper equity curve, open position, and trade history? How is the hot-loaded strategy performing bar-by-bar on the candlestick chart? |
| **5. Live** | `:8789` | Is `live_bot` disarmed (dry-run) or armed (`--arm-live`)? What is the real Bybit wallet balance, daily realized PnL, and remaining headroom before the 20% daily loss circuit breaker? |
| **6. Docs** | Local `docs/` | Quick-reference access to `ARCHITECTURE_MAP.md` and operational runbooks without leaving the control plane. |

---

## 11.4 Live SSE Candlestick Streaming & Visual Diagnostics

Polling REST endpoints every second creates unnecessary CPU wakeups, noisy logs, and choppy chart updates. Instead, `portal_server` streams state and candle deltas over **Server-Sent Events (`/api/stream`)** to render an interactive pan/zoom candlestick chart directly in the browser.

For an algorithmic trader, a candlestick chart is only useful if it explains **why the engine acted—or why it abstained**:

- **Active Strategy Indicator Overlays:** The exact causal EMAs (`safety_ema_fast`, `safety_ema_slow`), Bollinger/Keltner channels, or VWAP lines used by the currently hot-loaded strategy are drawn directly on the candles. You can visually confirm that an entry fired on a bar close, never intrabar.
- **Entry & Exit Markers with Net `% PnL` Labels:** Every closed trade prints its **net realized percentage return** (after 5 bps slippage and taker fees) right on the exit candle. Seeing `-0.18%` on a trade that was cut after 2 bars makes it immediately obvious that the 2-Layer MLP Fast-Exit head intervened before a full stop-loss hit.
- **JEPA Regime & `STAND_DOWN` Context:** Flat equity periods are the hardest thing for human traders to tolerate psychologically. When the chart annotates a flat stretch with `Trending Down -> STAND_DOWN` (from `jepa_regime_playbook.json`), "why isn't my bot trading?" immediately becomes confirmation that the fail-closed regime gate is protecting capital.

### Worked Scenario 2: SSE Disconnection, Reconnection & State Re-Hydration

Long-running browser tabs inevitably hit network hiccups—a laptop wakes from sleep, Wi-Fi roams, or `portal_server` is restarted after a binary rebuild. Here is how the SSE pipeline recovers cleanly without leaving stale candles or phantom positions on screen:

1. **Stream Drop Detected:** The browser's native `EventSource` connected to `/api/stream` detects a closed TCP socket (or missed heartbeat) and transitions to `CONNECTING`.
2. **Bounded Exponential Backoff:** Rather than hammering `:8780` in a tight loop, the client backs off cleanly (e.g., `1s -> 2s -> 4s`, capped) and displays a subtle **Reconnecting** status pill in the Overview header so the operator never mistakes a frozen chart for a live market.
3. **Clean Re-Hydration on Reconnect:** When `portal_server` accepts the new `/api/stream` connection (subject to `MAX_CONCURRENT_CONNECTIONS = 32`), it immediately emits a **full bootstrap snapshot**—the latest candle window, active strategy overlays, open position, and JEPA regime state—before resuming incremental tick frames.
4. **Upstream Isolation:** Even if `paper_bot` (`:8787`) is briefly restarting while `portal_server` stays up, `/api/stream` keeps streaming `:8788` and `:8789` frames and marks only the Paper service badge as degraded until `:8787/health` returns `200 OK`.

### Quick CLI Diagnostics for the Portal & SSE Stream

When troubleshooting a blank chart or a degraded service badge, you do not need browser DevTools to isolate the layer. Two one-liners from the terminal immediately tell you whether the issue is upstream or in the proxy:

```bash
# 1. Verify all three upstream daemons directly
curl -s http://127.0.0.1:8788/health && echo ""
curl -s http://127.0.0.1:8787/health && echo ""
curl -s http://127.0.0.1:8789/health && echo ""

# 2. Tail raw SSE frames from portal_server without buffering
curl -N http://127.0.0.1:8780/api/stream | head -n 20
```

If all three `/health` endpoints return `200 OK` in under 10 ms and `curl -N` prints a bootstrap JSON frame immediately, the backend pipeline is healthy and any visual glitch is isolated to client-side browser state.

---

## 11.5 Trade-Offs & Pitfalls

1. **Over-Monitoring Causes Discretionary Interference:** A clean, real-time 6-tab dashboard is a double-edged sword. Watching every 5-minute candle during a normal 2% drawdown tempts traders to manually flatten a winning system or tweak parameters mid-week. Use the portal to verify **system health, latency, and backtest-to-paper parity**—never to second-guess deterministic signals.
2. **Stale Cache vs. Live Bar Alignment:** If your local SQLite bar cache (`bars.sqlite3`) falls behind during an upstream network outage, `paper_bot` must wait for the gap to backfill and the next closed candle to arrive rather than evaluating indicators across a missing-bar discontinuity.
3. **Hot-Reloading Mid-Position:** Never hot-swap exit logic onto an already-open position without verifying compatibility. If Strategy A entered a 6-level grid and Strategy B expects a 2-level grid, blind hot-swapping corrupts position accounting. Always let the open campaign close cleanly (or enforce a uniform reduce-only exit) before activating the new strategy's entry rules.
4. **Browser Memory Over Multi-Day Sessions:** Keeping a dashboard tab open for a week can accumulate tens of thousands of DOM/canvas points if the candle buffer is unbounded. Cap the in-memory chart ring buffer (e.g., last 500–1,000 candles) so the portal stays snappy indefinitely.

---

## 11.6 Builder's Checklist

- [ ] **Enforce identical validation in backtest and paper.** Never let `paper_bot` load a strategy that fails `AlternativeGridParams::validate_for_promotion()` or has zero historical trades (`campaigns > 0 && trades > 0`).
- [ ] **Keep `PaperDirectionMode::Both` compiled in.** Both `LONG` and `SHORT` must stay active in paper trading at all times.
- [ ] **Price paper fills strictly with `current_price` + fixed slippage (5 bps).** Never introduce `live_bbo`, WS BBO, or REST BBO dependencies that break backtest parity.
- [ ] **Persist state transactionally (`state.sqlite3` + atomic fallback) and ship a `--once` flag.** Verify that restarting `paper_bot` preserves balance, open position, and trade history, and that single-tick execution can be automated in CI.
- [ ] **Watch JEPA JSON artifacts by disk `mtime`.** Hot-reload `neural_jepa_capability.json` and `jepa_regime_playbook.json` with zero downtime.
- [ ] **Aggregate observability behind one read-safe portal (`:8780`).** Use SSE streaming, bounded connections (`32`), bounded payloads (`4 MB`), and split health/proxy clients so monitoring can never starve execution.

---

## 11.7 Review Questions

1. Why does `paper_bot` run `AlternativeGridParams::validate_for_promotion()` during hot-reload instead of trusting whatever JSON file is on disk?
2. Walk through what happens if a new strategy is promoted on `:8788` while `paper_bot` already holds an open `SHORT` position. Why is a position-safe handoff necessary?
3. What operational failure does separating `portal_server` (`:8780`) from `paper_bot` (`:8787`) and `live_bot` (`:8789`)—and splitting `health_client` from `client`—prevent?
4. Why should net `% PnL` exit labels on a paper-trading chart always reflect 5 bps slippage and fees rather than raw entry-to-exit price delta?

---

# Chapter 12: Going Live Safely — Fail-Closed Guardrails & Operations

> *"In research, a bug costs you an afternoon. In live leveraged futures trading, a bug costs you your account. The transition from paper to live capital is not a leap of faith—it is a fail-closed engineering discipline."*

---

## 12.1 The Failure Mode: The Accidental Live Order

Every veteran algorithmic trader has a war story—or knows someone who does—about a live deployment gone wrong:

- A developer restarts a bot to test a new config flag, forgetting that the binary defaults to live execution, and immediately fires a leveraged market order into a thin market.
- A strategy hits an unexpected volatility regime, loses 15% in two hours, and keeps re-entering because there is no hard daily loss circuit breaker.
- A JEPA `STAND_DOWN` filter activates while a position is already open—and a poorly written risk gate blocks the **exit** order too, trapping the trader in a losing position.
- A local laptop goes to sleep or home Wi-Fi drops while an 11x leveraged futures position is open, and because the stop-loss only existed in local memory, a 6% wick liquidates the account before the process reconnects.

In JEPA Trader, `live_bot` (`crates/engine/src/bin/live_bot.rs`, port `:8789`) is engineered around a single governing philosophy: **fail closed on entries, fail open on reduce-only exits.** Every guardrail below is compiled into Rust, tested before deployment, and surfaced in real time on the Portal's **Live** tab (`:8780`).

---

## 12.2 Disarmed by Default: The `--arm-live` Gate

If you run `./target/release/live_bot` with no extra flags, it **will not place a single real order on Bybit Mainnet**. It runs in disarmed dry-run mode: syncing real account state from Bybit, evaluating deterministic signals, applying JEPA regime and Fast-Exit gates, and recording simulated `dry_run: true` entries in its `live_audit` log.

Real order placement requires passing the explicit `--arm-live` CLI flag:

```rust
// crates/engine/src/bin/live_bot.rs (annotated excerpt)
let mut arm_live = false;
let mut max_daily_loss_usd = 0.0_f64; // 0.0 = dynamic 20% of wallet balance

// Only explicit CLI intent arms live Mainnet execution:
"--arm-live" => {
    arm_live = true;
}
```

Why a CLI flag instead of an `"armed": true` field inside a JSON config file? Because config files get copied, committed, synced across machines, and hot-reloaded. A CLI flag forces **deliberate, process-level operator intent** every time the binary starts. Running a smoke test with `--once`, restarting a service with a default launch script, or debugging a fresh release build can never accidentally touch real capital.

---

## 12.3 Position Sizing, Exchange-Side SL/TP & The 20% Daily Loss Breaker

When `live_bot` is armed, five layers of hard risk protection wrap every trade:

```text
+-------------------------------------------------------------------------+
|                    FAIL-CLOSED LIVE EXECUTION GUARDRAILS                |
+-------------------------------------------------------------------------+
|                                                                         |
|  1. Arming Gate:          Disarmed (dry-run) unless --arm-live is set   |
|  2. Sizing & Leverage:    95% capital allocation, 11x isolated leverage |
|  3. Exchange-Side SL/TP:  Protective stop-loss & take-profit placed     |
|                           directly on Bybit (survives local outage)     |
|  4. Daily Loss Breaker:   20% of wallet balance (or --max-daily-loss-usd|
|                           override) halts all NEW entries for the day   |
|  5. Reduce-Only Priority: Closing/reducing an open position is ALWAYS   |
|                           permitted—even during STAND_DOWN or breaker   |
|                                                                         |
+-------------------------------------------------------------------------+
```

### Why Exchange-Side SL/TP Matters

Never rely solely on your local machine to close a leveraged futures position during a flash crash. If your home internet drops, your Mac goes to sleep, or a process restarts during a sudden $3,000 BTC candle, a local-only stop-loss does nothing. `live_bot` attaches exchange-side Stop-Loss and Take-Profit orders directly on Bybit so that catastrophic downside is capped at the venue level even if your local host goes completely offline.

At the same time, **isolated margin** at `11x` leverage with `95%` capital allocation ensures that even an extreme gap cannot cross-contaminate other balances on the account. Combined with the backtester's hard `< 4.99%` max drawdown and zero-liquidation promotion gates, exchange-side SL/TP turns a potential account-ending event into a bounded, survivable loss.

### Worked Scenario 1: The 20% Daily Loss Circuit-Breaker Walkthrough

To make the circuit breaker concrete, trace a bad trading day on a `$2,000.00` Bybit USDT wallet with `--max-daily-loss-usd` unset (so the dynamic 20% rule applies: `loss_limit = $400.00`).

1. **08:00 UTC (Start of Day):** `live_bot` syncs `LiveAccountState` from Bybit: `wallet_balance = $2,000.00`, `daily_realized_pnl = $0.00`, `circuit_breaker_tripped = false`.
2. **09:15 UTC (Trade 1 — `LONG` Stop-Out):** A breakout fails and hits the protective stop. Realized PnL = `-$145.00`. `daily_realized_pnl` updates to `-$145.00` (7.25% of wallet). Breaker remains open; headroom = `$255.00`.
3. **11:30 UTC (Trade 2 — `SHORT` Fast-Exit):** A short entry moves against the position; the 2-Layer MLP Fast-Exit head cuts it early at bar 2. Realized PnL = `-$90.00`. `daily_realized_pnl` updates to `-$235.00` (11.75% of wallet). Breaker remains open; headroom = `$165.00`.
4. **13:45 UTC (Trade 3 — `LONG` Stop-Out):** A sudden macro headline whipsaws BTC. The exchange-side SL executes. Realized PnL = `-$180.00`.
5. **13:45:02 UTC (Breaker Trips):** `live_bot` reconciles `closed_pnl` from Bybit. `daily_realized_pnl = -$415.00`, which exceeds the `-$400.00` (20%) threshold. `circuit_breaker_tripped` flips to `true`.
6. **14:00 UTC (New Entry Signal Blocked):** The active strategy generates a fresh `SHORT` entry signal. `live_bot` checks `circuit_breaker_tripped == true`, **blocks the order**, logs a rejected intent to `live_audit`, and displays a red **CIRCUIT BREAKER TRIPPED** banner in the Portal's Live tab (`:8780`).
7. **What If a Position Was Still Open?** Suppose Trade 3 had only partially closed and `0.02 BTC` remained open when the breaker tripped (or when JEPA switched to `STAND_DOWN`). On the next tick, when an exit signal or Fast-Exit fires, `live_bot` sees `reduce_only == true`. **Reduce-only exits bypass both the daily loss breaker and `STAND_DOWN`**, flattening the remaining `0.02 BTC` cleanly.

### Immutable Order Audit Trail (`live_audit`)

Every order decision—whether live or dry-run—is stamped with a monotonic sequence ID (`ORDER_SEQ`), epoch timestamp, `order_link_id`, side, quantity, `reduce_only` flag, `dry_run` flag, status, and detail string in `LiveOrderRecord`, and persisted to the `live_audit` log.

If you ever need to reconcile a fill against Bybit's execution history, `order_link_id` provides a 1-to-1 cryptographic breadcrumb between what the Rust engine intended and what the exchange executed.

### Worked Scenario 3: Reading a `live_audit` Reconciliation Trail

When investigating a trading day, you do not have to guess what `live_bot` tried to do. Four representative `LiveOrderRecord` entries illustrate the full lifecycle—from disarmed dry-run verification to armed execution, Fast-Exit reduction, and circuit-breaker enforcement:

```json
{"seq":1041,"ts":1798376402,"order_link_id":"dry-1041-1798376402","side":"Buy","qty":0.042,"reduce_only":false,"dry_run":true,"status":"SIMULATED","detail":"disarmed (--arm-live not set)"}
{"seq":1042,"ts":1798377303,"order_link_id":"live-1042-1798377303","side":"Sell","qty":0.042,"reduce_only":false,"dry_run":false,"status":"FILLED","detail":"entry_price=94180.50 sl=95122.30 tp=92767.80"}
{"seq":1043,"ts":1798379102,"order_link_id":"live-1043-1798379102","side":"Buy","qty":0.042,"reduce_only":true,"dry_run":false,"status":"FILLED","detail":"jepa_fast_exit prob=0.912 >= 0.890 bars_held=2"}
{"seq":1044,"ts":1798380003,"order_link_id":"rej-1044-1798380003","side":"Buy","qty":0.041,"reduce_only":false,"dry_run":false,"status":"BLOCKED","detail":"circuit_breaker_tripped daily_pnl=-415.00 limit=-400.00"}
```

Notice how unambiguous that trail is:
- `seq: 1041` confirms the bot was safely disarmed during pre-flight verification.
- `seq: 1042` proves the armed `SHORT` entry registered both exchange-side `sl` and `tp` levels atomically.
- `seq: 1043` proves the JEPA Fast-Exit head closed the position with `reduce_only: true` at bar 2, cutting a losing trade early.
- `seq: 1044` proves the daily loss circuit breaker blocked a fresh entry once realized losses crossed `-20%`.

### Worked Scenario 4: Surviving a Local Outage During a Flash Crash

Suppose `live_bot --arm-live` enters a `LONG` position at `$94,500.00` (11x isolated leverage, 95% allocation) with an exchange-side Stop-Loss placed on Bybit at `$93,555.00` (`-1.0%` price move, `-11.0%` position PnL before fees). Ten minutes later, your home fiber router reboots—and at that exact moment, a macro liquidation cascade drops BTC `$2,800` in ninety seconds to `$91,700.00`.

1. **Local Host Is Blind (`02:14–02:18 UTC`):** `live_bot` cannot reach Bybit's REST API. Every HTTP poll times out and logs a transient network error. Crucially, `live_bot` does **not** panic or corrupt its state.
2. **Venue-Level Protection Fires (`02:15:11 UTC`):** Because the Stop-Loss was registered directly on Bybit's matching engine when the position opened, Bybit triggers the reduce-only stop order near `$93,555.00`. Instead of being liquidated at `$86,000`–`$91,700`, the loss is capped near `-11%`.
3. **Automatic Reconciliation on Reconnect (`02:18:30 UTC`):** Internet connectivity returns. On the very next tick, `live_bot` queries Bybit's position and `closed_pnl` endpoints. It observes `position = None` (flat) and updates `daily_realized_pnl` with the exact realized fill from Bybit.
4. **No Phantom Double-Exit:** Because `live_bot` reconciles exchange truth before acting, it immediately knows the position is already closed and never fires a stray `Sell` order that could accidentally open an unintended short.

---

## 12.4 Worked Scenario 2: The `--arm-live` Incident Playbook

Knowing how to start a live bot is easy. Knowing what to do when something looks wrong at 03:00 UTC is what separates professionals from blown accounts. Follow this four-step playbook whenever you deploy or investigate an incident:

### Phase 1: Pre-Arm Verification (Always Disarmed First)
1. Start `live_bot` **without** `--arm-live`:
   ```bash
   ./target/release/live_bot --tick-secs 60 --port 8789
   ```
2. Open the Portal's **Live** tab (`http://127.0.0.1:8780`) and verify:
   - `wallet_balance` matches Bybit Mainnet.
   - `leverage` is `11x` isolated.
   - Any pre-existing exchange position is accurately reflected in `LiveAccountState`.
   - At least one full candle tick completes with `dry_run: true` logged cleanly in `live_audit`.

### Phase 2: Arming Live Execution
3. Only after Phase 1 is green, stop the disarmed process and restart with `--arm-live` (and an explicit `--max-daily-loss-usd` cap if you want tighter protection than the default 20%):
   ```bash
   ./target/release/live_bot --tick-secs 60 --port 8789 --arm-live --max-daily-loss-usd 250
   ```

### Phase 3: Incident Response (Unexpected Reject, Drift, or Breaker Trip)
If you see repeated API rejections, a tripped circuit breaker, or an unexplained PnL discrepancy:
1. **Do Not Panic-Restart Armed:** Stopping and restarting `live_bot --arm-live` will not fix a broken market regime or API permission issue.
2. **Switch to Disarmed Mode:** Restart `live_bot` *without* `--arm-live` if you want to keep telemetry flowing while halting new live entries, or flatten manually on Bybit if an urgent manual intervention is required.
3. **Inspect `live_audit`:** Grep the last 20 `LiveOrderRecord` entries for `order_link_id`, `status`, and `detail` (e.g., Bybit error codes for insufficient margin, rate limits, or invalid tick size).
4. **Replay Deterministically:** Pull the exact candle window from `bars.sqlite3` and replay it in `standalone_backtester`. Because JEPA Trader is 100% deterministic with zero BBO dependency, any discrepancy between paper and live narrows immediately to exchange friction (funding, slippage, or API rejection) rather than hidden strategy randomness.

---

## 12.5 Automated Pre-Flight Verification (`scripts/stress_test.py`)

Before arming `live_bot` after any code change, run the workspace's automated 6-step stress suite (`scripts/stress_test.py`):

```bash
# Run the full 6-step pre-flight stress test
python3 scripts/stress_test.py
```

Here is what each step proves—and how to interpret a failure:

| Step | What It Runs | What a Failure Means |
| :--- | :--- | :--- |
| **1. Workspace Tests** | `cargo test --workspace` across `tr-core`, `tr-proto`, `tr-data`, `tr-engine`, `tr-portal` | A core math, `alternative_grid.rs` parity, or serialization invariant broke. **Hard stop—do not deploy.** |
| **2. Backtester Health** | Probes `:8788/health`, `/results`, and `/signal` | `standalone_backtester` is down, still warming up, or returning malformed JSON. |
| **3. Paper Bot Health** | Probes `:8787/health` | `paper_bot` is unreachable or hung. |
| **4. Mock Server Spin-Up** | Starts an ephemeral local HTTP mock backtester on port `18788` serving a valid combined L+S candidate | Port `18788` conflict or local socket permission issue. |
| **5. Hot-Load Execution** | Invokes `paper_bot --config-root <tmp> --once` with `BACKTESTER_URL=http://127.0.0.1:18788/results` | `paper_bot` panicked, failed `validate_for_promotion()`, or failed to write `paper_state.json` cleanly. |
| **6. Signal & Parity Assert** | Verifies both `/results` and `/signal` were consumed cleanly with zero state corruption | Hot-reload contract between `:8788` and `:8787` drifted. Fix before touching live capital. |

---

## 12.6 Handling Disconnects, Restarts & 24/7 Operations

A 24/7 crypto trading engine must assume that networks drop, APIs rate-limit, and machines reboot. Here is the production operating pattern for running the full JEPA Trader suite on macOS (Apple Silicon):

1. **Build Release Binaries Once:**
   ```bash
   cargo build --release --workspace
   ```
2. **Start Services in Dependency Order:**
   - `standalone_backtester` (`:8788`) — continuous 5-minute staged search across `5m`, `15m`, `30m`.
   - `paper_bot --tick-secs 60 --port 8787` — continuous combined `LONG + SHORT` forward validation.
   - `live_bot --tick-secs 60 --port 8789` — start **disarmed** first; verify wallet sync and signals in the Portal before restarting with `--arm-live`.
   - `portal_server --port 8780` — unified 6-tab SSE control plane.
3. **90-Minute Neural JEPA Retraining (Zero Downtime):** Let the macOS `LaunchAgent` (`StartInterval: 5400`) run `jepa_trainer/train_neural_jepa.py` every 90 minutes on Apple Silicon MPS. Because the Rust bots watch `neural_jepa_capability.json` and `jepa_regime_playbook.json` by disk `mtime`, updated weights and regime playbooks hot-reload automatically with **zero downtime** and no process restarts.
4. **Reconciliation on Restart:** On every startup, `live_bot` syncs its `LiveAccountState` directly from Bybit's REST API (`wallet_balance`, `leverage`, open `position`, and `closed_pnl`) before evaluating any new entry. The bot never assumes it is flat when an exchange position already exists.

### Zero-Downtime Binary Upgrades & Rollback Procedure

Upgrading a live trading binary while real capital is at risk requires a disciplined, repeatable sequence—never `pkill` and hope for the best:

1. **Build and Test Offline First:** Compile the new release binaries (`cargo build --release --workspace`) and run `python3 scripts/stress_test.py`. Confirm all 6 steps exit `0` while the existing daemons continue running undisturbed.
2. **Wait for a Flat Window (When Possible):** Check the Portal's **Live** tab (`:8780`). If `live_bot` is currently flat, you can swap binaries cleanly between candle closes. If a position is open, remember that exchange-side SL/TP orders remain active on Bybit during the 2-second restart window, and `live_bot` will immediately reconcile the open position on startup.
3. **Restart Disarmed First:** After replacing the binary, start `live_bot` **without** `--arm-live` for one tick. Confirm `LiveAccountState` matches Bybit and `live_audit` logs a clean `dry_run: true` heartbeat.
4. **Re-Arm & Monitor One Full Candle:** Restart with `--arm-live` and watch the next closed candle in the Portal's Live tab. If anything looks unexpected—an unfamiliar Bybit API error, higher-than-expected latency, or a schema warning—immediately revert to the previous release binary (keep the last known-good binary tagged as `live_bot.prev`) and investigate offline.

### Daily Operations Routine (5 Minutes a Day)

Running a deterministic, fail-closed system does not require staring at 5-minute charts all day. A disciplined five-minute daily check covers every real operational risk:

- **JEPA Retraining Freshness:** Open the **JEPA & Playbook** tab and confirm `decision_ts` in `neural_jepa_capability.json` updated after the nightly macOS `LaunchAgent` MPS run, and check which `fakeout_models` / `fast_exit_models` heads earned `enabled: true` on out-of-sample data.
- **Paper vs. Live Parity:** Compare the last 24 hours of trades in the **Paper** tab (`:8787`) against the **Live** tab (`:8789`). Entry/exit timestamps should align; the only expected delta is real Bybit execution friction (maker/taker fees, 8-hour funding payments, and actual market slippage vs. the 5 bps paper model).
- **Circuit-Breaker Headroom & Disk Health:** Confirm `daily_realized_pnl` is well within the 20% daily loss limit, `live_audit` is appending cleanly, and `bars.sqlite3` has no missing candle gaps.

---

## 12.7 Trade-Offs & Pitfalls

1. **Leverage Amplifies Execution Friction:** At 11x isolated leverage and 95% allocation, even a 10 bps slippage spike or an adverse 8-hour funding print meaningfully impacts equity. Never relax the backtester's `< 4.99%` max drawdown and zero-liquidation gates.
2. **API Key Hygiene:** Restrict Bybit API keys to **Contract / Trade** permissions only—never enable Withdrawals or Universal Transfer—and bind them to your static IP if available.
3. **Never Override a Tripped Circuit Breaker:** If the 20% daily loss breaker trips, the market is doing something your strategies did not anticipate. Do not restart the bot to "make it back." Inspect `live_audit`, replay the day's candles deterministically, and diagnose the root cause first.
4. **No BBO Creep:** Do not be tempted to "optimize" live entries by adding a BBO spread filter that does not exist in `standalone_backtester` or `paper_bot`. The moment live execution diverges from backtest pricing assumptions, you lose the ability to tell whether a drawdown is a market regime shift or a bug in your execution filter.

---

## 12.8 Builder's Checklist

- [ ] **Default to disarmed dry-run.** Require an explicit `--arm-live` CLI flag for real exchange order placement.
- [ ] **Always allow reduce-only exits.** Never let `STAND_DOWN`, Fakeout gates, or a daily loss breaker block an exit order.
- [ ] **Place exchange-side SL/TP orders.** Protect leveraged positions at the venue level in case your local host loses connectivity.
- [ ] **Sync exchange state on every startup.** Reconcile wallet balance, leverage, and open positions from Bybit before evaluating new entries.
- [ ] **Log every intent to `live_audit`.** Stamp every order with `ORDER_SEQ`, `order_link_id`, `reduce_only`, and `dry_run` for unambiguous reconciliation.
- [ ] **Run `scripts/stress_test.py` before every release.** Verify unit tests, endpoint health, and mock hot-loading before touching live capital.

---

## 12.9 Review Questions

1. Why must reduce-only exit orders remain unconditionally permitted even when the 20% daily loss circuit breaker or JEPA `STAND_DOWN` gate is active?
2. What specific operational failure does requiring `--arm-live` on the command line prevent compared to reading an `"armed": true` field from a JSON config file?
3. Why does `live_bot` place Stop-Loss and Take-Profit orders on the exchange rather than managing them purely in local Rust memory?
4. In `scripts/stress_test.py`, what does invoking `paper_bot --once` against an ephemeral mock server on port `18788` verify that `cargo test --workspace` alone does not?

---

# Appendix A: Complete JEPA Trader Workspace & File Reference

This appendix serves as a quick-reference map to the JEPA Trader monorepo—covering every Cargo crate, core Rust module, Python trainer/stress-test script, runtime artifact, and network port.

---

## A.1 Cargo Workspace Crates & Binaries

| Crate Path | Package Name | Binaries (Default Port) | Primary Responsibility |
| :--- | :--- | :--- | :--- |
| `crates/core` | `tr-core` | *(library)* | Core market types (`bar.rs`, `timeframe.rs`, `perps.rs`, `security.rs`), causal technical indicators (`indicators/`), and Path Signatures. |
| `crates/proto` | `tr-proto` | *(library)* | Shared wire protocol types and JSON/postcard serialization codecs (`lib.rs`). |
| `crates/data` | `tr-data` | *(library)* | Bybit v5 REST/WS client (`bybit.rs`, `ws.rs`, zero BBO), SQLite bar cache (`cache.rs`), and shared runtime directory resolution (`runtime_dir`). |
| `crates/engine` | `tr-engine` | `standalone_backtester` (`:8788`), `paper_bot` (`:8787`), `live_bot` (`:8789`) | Deterministic strategy engine, Pure-Rust JEPA (`rust_jepa.rs`), JEPA Regime Playbook (`jepa_playbook.rs`), staged multi-timeframe search, SQLite `strategy_library`, and paper/live runners. |
| `crates/portal` | `tr-portal` | `portal_server` (`:8780`) | Unified 6-tab web dashboard (`portal.html`), live SSE `/api/stream`, and Tokio reverse-proxy aggregator. |
| `crates/mcp` | `tr-mcp` | `tr-mcp` | Model Context Protocol server interface for external tooling inspection. |

---

## A.2 Key Modules in `crates/engine/src/`

| File | Role in the System |
| :--- | :--- |
| `rust_jepa.rs` | Pure-Rust JEPA core: strictly causal Depth-2 Path Signatures, Lévy Area, online Welford standardization, and closed-form ridge regression. |
| `jepa_regime.rs` & `jepa_analyzer.rs` | Regime classification (`Trending Up`, `Trending Down`, `Mean-Reverting`, `Chop/Noise`) and latent state diagnostics. |
| `jepa_playbook.rs` | Routes flat entries to regime-matched combined L+S specialists, `complementary_specialist` gap-fillers, and `STAND_DOWN` protection. |
| `alternative_grid.rs` | Shared strategy parameterization, `validate_for_promotion()`, and backtest replay engine with identical JEPA Fakeout & Fast-Exit gates. |
| `staged_research.rs` | Multi-timeframe (`5m`, `15m`, `30m`) staged search evaluating 10,000 combined L+S candidates per timeframe every 5 minutes (up to 8×8 stacking). |
| `strategy_library.rs` | SQLite-backed archive and versioning of promoted combined L+S strategies. |
| `bot.rs` & `runner.rs` | Common execution loop (`PaperTradingRunner`) enforcing `PaperDirectionMode::Both`, zero-BBO `current_price` + slippage fills, and disk-mtime hot-reloading. |
| `risk_governor.rs` & `governor.rs` | Hard risk enforcement (`< 4.99%` max drawdown, zero-liquidation gates, and exposure controls). |
| `isolated_margin.rs` | Deterministic isolated-margin PnL, fee, and liquidation price math. |
| `bin/standalone_backtester.rs` | Daemon binary serving `/health`, `/results`, and `/signal` on `:8788`. |
| `bin/paper_bot.rs` | Combined L+S paper trading daemon on `:8787` (`--tick-secs`, `--port`, `--config-root`, `--once`). |
| `bin/live_bot.rs` | Fail-closed live trading daemon on `:8789` (disarmed by default; requires `--arm-live`; supports `--max-daily-loss-usd`). |

---

## A.3 Python Training, Scripts & Configuration

| Path | Purpose |
| :--- | :--- |
| `jepa_trainer/train_neural_jepa.py` | 90-minute Apple Silicon MPS PyTorch trainer (`StartInterval: 5400`, `DeepTemporalTransformerJEPA v2`, seeded with `torch.manual_seed(42)`). Reads real closed Paper/Live trade feedback from `state.sqlite3` (`paper_state` table, with JSON fallback) and calibrates Fakeout & 2-Layer MLP Fast-Exit heads on blind 30% OOS splits (`≥ 75–80%` precision, `≤ 10%` FPR, abstain-by-default). |
| `scripts/stress_test.py` | 6-step automated pre-flight test suite (`cargo test --workspace`, live endpoint probes, and ephemeral mock-backtester hot-load verification). |
| `config/neural_jepa_capability.json` | Exported Neural JEPA weights, OOS-calibrated thresholds, and fast-exit parameters (hot-reloaded in Rust via disk `mtime`). |
| `config/jepa_regime_playbook.json` | Regime-to-specialist routing table and `STAND_DOWN` rules (hot-reloaded in Rust via disk `mtime`). |
| `config/paper.template.json` | Baseline template for paper trading configuration. |
| `docs/ARCHITECTURE_MAP.md` | Canonical ASCII system diagram and hard-invariant summary. |

---

## A.4 Shared Runtime State Directory

By default on macOS, all services share runtime state under:

```text
~/Library/Application Support/Bybit BTC Strategy Lab/
├── bars.sqlite3                  # Cached Bybit v5 OHLCV candles (5m/15m/30m) + strategy_library
├── jepa_regime_playbook.json     # Live regime routing table (mtime hot-reloaded)
├── neural_jepa_capability.json   # Calibrated Neural JEPA weights & gate thresholds (mtime hot-reloaded)
├── backtester_state.json         # Latest staged backtester run state
├── state.sqlite3                 # Persisted paper_bot balance, position, and trade ledger (paper_state table; paper_state.fallback.json fallback)
└── live_bot/                     # live_bot runtime root & live_audit order records
```

---

## A.5 Service Ports & CLI Quick Reference

| Service | Default Port | Standard Launch Command |
| :--- | :---: | :--- |
| **Unified 6-Tab Portal** | `:8780` | `./target/release/portal_server --port 8780` |
| **Paper Bot** | `:8787` | `./target/release/paper_bot --tick-secs 60 --port 8787` |
| **Standalone Backtester** | `:8788` | `./target/release/standalone_backtester` |
| **Live Bot (Dry-Run)** | `:8789` | `./target/release/live_bot --tick-secs 60 --port 8789` |
| **Live Bot (Armed)** | `:8789` | `./target/release/live_bot --tick-secs 60 --port 8789 --arm-live` |

---

# Appendix B: Configuration & Artifact Schemas

> *"A trading system's JSON files are not loose settings—they are versioned contracts between offline Python/PyTorch research and online deterministic Rust execution."*

This appendix documents the three core JSON contracts in `config/`:

1. [`neural_jepa_capability.json`](#b1-neural_jepa_capabilityjson) — Exported every 90 minutes (`StartInterval: 5400`) by `jepa_trainer/train_neural_jepa.py` and hot-reloaded by Rust via disk `mtime`.
2. [`jepa_regime_playbook.json`](#b2-jepa_regime_playbookjson) — Generated by the backtester's regime-analytics pass, mapping each JEPA market regime to a combined `LONG + SHORT` specialist or `STAND_DOWN`.
3. [`paper.template.json`](#b3-papertemplatejson) — The minimal bootstrap template enforcing combined `LONG + SHORT` paper execution.

---

## B.1 `neural_jepa_capability.json`

`neural_jepa_capability.json` (`schema_version: "neural-jepa-capability-v1"`) is the bridge between Apple Silicon MPS training in Python and zero-allocation, 100% deterministic inference in Rust. Because Rust executes pure matrix math directly on these exported weights, no Python runtime, PyTorch binary, or LLM call ever sits in the trading loop.

### Annotated Top-Level Structure

```json
{
  "schema_version": "neural-jepa-capability-v1",
  "decision_ts": 1798376400,
  "available_ts": 1798376400,
  "latent_vector": [0.265642, 2.179451, "... (16 floats total)"],
  "capabilities": {
    "uncertainty": [0.284933],
    "regime_logits": [1.296522, -0.134994, -1.880755],
    "regime_4_logits": {
      "TrendingUp": -1.36419,
      "TrendingDown": -0.95489,
      "MeanReverting": 3.111135,
      "HighVolChop": -2.608992
    },
    "regime_4_probs": {
      "TrendingUp": 0.011035,
      "TrendingDown": 0.016617,
      "MeanReverting": 0.969169,
      "HighVolChop": 0.003178
    },
    "candle_continuation_prob": 0.451852,
    "counterfactual": {
      "entry": 0.546792,
      "exit": 0.32088,
      "exposure_grid": 0.922333,
      "drawdown": 0.059684
    }
  },
  "timeframe_capabilities": {
    "5m":  { "decision_ts": 1798379100, "latent_vector": ["..."], "regime_4_probs": {"...": 0.0} },
    "15m": { "decision_ts": 1798378200, "latent_vector": ["..."], "regime_4_probs": {"...": 0.0} },
    "30m": { "decision_ts": 1798376400, "latent_vector": ["..."], "regime_4_probs": {"...": 0.0} }
  }
}
```

| Field | Type | Operational Meaning |
| :--- | :--- | :--- |
| `schema_version` | `string` | Must match `"neural-jepa-capability-v1"`. Rust fails closed if an incompatible schema is loaded. |
| `decision_ts` / `available_ts` | `u64` (Unix sec) | Causal timestamps proving when the latent state was computed and when it became legally available (zero lookahead). |
| `latent_vector` | `f64[16]` | 16-dimensional JEPA context embedding summarizing multi-bar price, volatility, and path-signature geometry. |
| `capabilities.uncertainty` | `f64[1]` | Scalar epistemic uncertainty of the JEPA predictor. Elevated uncertainty signals out-of-distribution market structure. |
| `regime_4_logits` / `regime_4_probs` | `object` | 4-state regime classification (`TrendingUp`, `TrendingDown`, `MeanReverting`, `HighVolChop`) and softmax probabilities. |
| `candle_continuation_prob` | `f64` | Calibrated probability that the next closed candle continues the current bar's directional move. |
| `counterfactual` | `object` | Auxiliary JEPA heads estimating counterfactual `entry`, `exit`, `exposure_grid`, and expected `drawdown` risk. |
| `timeframe_capabilities` | `map<tf, object>` | Per-timeframe (`5m`, `15m`, `30m`) latent vectors and regime probabilities so multi-timeframe strategies read their exact horizon. |

### `fakeout_models` (Fail-Closed Entry Veto Gate)

Each timeframe (`5m`, `15m`, `30m`) contains separate `long` and `short` logistic fakeout classifiers with temperature scaling and out-of-sample (OOS) validation metrics:

```json
"fakeout_models": {
  "5m": {
    "long": {
      "enabled": false,
      "threshold": 0.99,
      "temperature": 2.190526,
      "weights": [-0.020591, -0.099198, "... (10 floats)"],
      "bias": -0.009969,
      "mean": [0.452942, 0.325072, "... (10 floats)"],
      "std": [0.508565, 0.208035, "... (10 floats)"],
      "oos_precision": 0.0,
      "oos_fpr": 0.0,
      "oos_vetoes": 0,
      "oos_samples": 282
    }
  }
}
```

- **Abstain-by-Default (`enabled: false`):** Notice that when OOS precision cannot be proven on held-out bars (`oos_precision: 0.0`, `oos_vetoes: 0`), the trainer explicitly exports `"enabled": false` and `"threshold": 0.99`. Rust respects this flag and **abstains** rather than vetoing good trades with an uncalibrated classifier.
- **Deterministic Inference:** When `enabled: true`, Rust z-scores the 10 causal features using `mean` and `std`, computes `logit = dot(weights, x_norm) + bias`, applies temperature scaling (`sigmoid(logit / temperature)`), and vetoes the entry only if `prob >= threshold`.

### `fast_exit_models` (2-Layer MLP Early Loss-Cutter)

Each timeframe (`5m`, `15m`, `30m`) also exports separate `long` and `short` 2-layer MLP heads (`6 -> 16 -> 1`) trained to detect trades that are statistically likely to stop out within the first `max_bars_held` bars:

```json
"fast_exit_models": {
  "5m": {
    "long": {
      "enabled": true,
      "threshold": 0.65,
      "temperature": 2.938862,
      "max_bars_held": 3,
      "atr_scale": 1.25,
      "w1": [["... (6 floats)"], "... (16 rows)"],
      "b1": ["... (16 floats)"],
      "w2": ["... (16 floats)"],
      "b2": -0.450044,
      "mean": ["... (6 floats)"],
      "std": ["... (6 floats)"],
      "oos_precision": 0.8444,
      "oos_fpr": 0.0753,
      "oos_cuts": 45,
      "oos_samples": 227
    }
  }
}
```

- **Proven OOS Precision:** Here, `5m.long` achieved `84.44%` OOS precision across `45` early cuts with only `7.53%` false-positive rate (`oos_fpr: 0.0753`), so `enabled: true` is active.
- **Reduce-Only Safety:** A Fast-Exit trigger only ever emits a **reduce-only** exit order—it can never open or reverse a position.

---

## B.2 `jepa_regime_playbook.json`

`jepa_regime_playbook.json` maps the 4 JEPA market regimes to empirical Markov transition dynamics and the best validated **combined `LONG + SHORT`** specialist for each regime.

### Annotated Structure

```json
{
  "generated_at_ts": 1798380264,
  "interval_minutes": 15,
  "current_regime": "Mean-Reverting",
  "current_regime_run_bars": 4,
  "expected_remaining_bars": 13.681818181818183,
  "regimes": [
    {
      "regime": "Trending Up",
      "dynamics": {
        "bar_count": 167,
        "bar_share_pct": 22.69,
        "episode_count": 14,
        "avg_duration_bars": 11.93,
        "median_duration_bars": 5.5,
        "max_duration_bars": 53,
        "transition_probs": {
          "Trending Up": 0.9162,
          "Mean-Reverting": 0.0659,
          "High-Vol Chop": 0.0180,
          "Trending Down": 0.0
        },
        "stay_probability": 0.9162,
        "switch_probability": 0.0838,
        "most_likely_next_regime": "Trending Up"
      },
      "specialist": {
        "candidate_id": "combined:15m:...",
        "trade_count": 6,
        "win_rate": 100.0,
        "net_pnl": 37.62,
        "profit_factor": 99.99,
        "short_params": { "direction": "short", "allocation": 0.95, "safety_ema_fast": 5, "safety_ema_slow": 12, "entries": ["..."], "exits": ["..."] }
      },
      "recommended_action": "TRADE",
      "best_params": { "direction": "long", "allocation": 0.95, "safety_ema_fast": 5, "safety_ema_slow": 12, "entries": ["..."], "exits": ["..."] }
    },
    {
      "regime": "Trending Down",
      "dynamics": { "stay_probability": 0.9401, "switch_probability": 0.0599 },
      "specialist": null,
      "recommended_action": "STAND_DOWN",
      "best_params": null
    }
  ],
  "regime_switched_backtest": {
    "trade_count": 6,
    "long_trades": 2,
    "short_trades": 4,
    "win_rate": 100.0,
    "net_pnl": 17.71,
    "max_drawdown_pct": 0.0,
    "regimes_traded": ["High-Vol Chop", "Mean-Reverting", "Trending Up"]
  },
  "missed_opportunity_windows": [
    { "start_ts": 1798034400, "end_ts": 1798135200, "bar_count": 113, "price_swing_pct": 8.42, "dominant_regime": "Trending Up" }
  ],
  "complementary_specialist": {
    "candidate_id": "combined:15m:...",
    "incremental_net_pnl": 9.16,
    "target_regimes": ["Mean-Reverting"],
    "long_params": { "direction": "long", "allocation": 0.95 },
    "short_params": { "direction": "short", "allocation": 0.95 }
  }
}
```

| Section | Purpose & Hard Invariant |
| :--- | :--- |
| `current_regime` & `expected_remaining_bars` | Tells the operator and Portal how long the current regime has persisted and its expected remaining duration from empirical episode lengths. |
| `regimes[].dynamics` | Empirical 4×4 Markov transition matrix (`stay_probability`, `switch_probability`, `transition_probs`). High `stay_probability` (>0.90) confirms regimes are persistent enough to trade. |
| `recommended_action` | Either `"TRADE"` (when a validated combined L+S specialist exists) or `"STAND_DOWN"` (fail-closed: block new entries, unconditionally allow reduce-only exits). |
| `best_params` + `specialist.short_params` | Always paired as a **combined `LONG + SHORT`** strategy (`candidate_id` prefixed `combined:`). Single-direction specialists are never promoted. |
| `missed_opportunity_windows` & `complementary_specialist` | Identifies large historical price swings where the primary specialist was flat, and pairs a secondary combined L+S specialist to cover those windows without overfitting. |

---

## B.3 `paper.template.json`

`paper.template.json` is the minimal seed configuration used when initializing a fresh paper-trading runtime directory:

```json
{
  "interval": 30,
  "mode": "PAPER",
  "params": {
    "direction": "combined",
    "trading_mode": "combined_long_short"
  },
  "symbol": "BTCUSDT",
  "updated_at": ""
}
```

- **`direction: "combined"` & `trading_mode: "combined_long_short"`:** Explicitly encodes the system's first hard invariant at the template level. Even if edited manually, `paper_bot` enforces `PaperDirectionMode::Both` in compiled Rust.
- **Zero BBO Fields:** Notice there is no `bbo_source`, `max_spread_bps`, or `require_live_bbo` key anywhere in the schema. Paper and backtest execution strictly price fills at `current_price` + configured slippage (5 bps).

---

## B.4 Operational Validation & Hot-Reload Rules

To keep offline Python training and online Rust execution cleanly decoupled without risking partial-file reads or schema drift, all three artifacts follow four operational rules:

1. **Atomic Write-Then-Rename:** `jepa_trainer/train_neural_jepa.py` and `standalone_backtester` write updated JSON payloads to a temporary sibling file (e.g., `.tmp`) and atomically `rename()` them over the live path. Rust never observes a half-written JSON file.
2. **Disk `mtime` Polling:** On every tick, `paper_bot` and `live_bot` check the filesystem modification timestamp (`mtime`) of `neural_jepa_capability.json` and `jepa_regime_playbook.json`. When `mtime` advances, the new artifact is parsed, validated, and swapped into memory with zero downtime.
3. **Fail-Closed Deserialization:** If a newly written file fails JSON parsing or violates `schema_version` / `AlternativeGridParams::validate_for_promotion()`, the running Rust daemon logs an error and retains its last known-good state—never crashing and never trading on malformed weights.
4. **Pre-Flight Check:** Before starting `live_bot --arm-live`, confirm that `neural_jepa_capability.json` has a recent `decision_ts`, `jepa_regime_playbook.json` matches your active timeframe, and `scripts/stress_test.py` exits `0`.

---

# Appendix C: Quantitative, JEPA & Execution-Engineering Glossary

This glossary defines the core mathematical, machine-learning, and systems-engineering terms used throughout *My JEPA Trader* and JEPA Trader.

---

## Quantitative & Statistical Terms

**Bayesian Shrinkage**
A statistical technique that pulls noisy sample estimates (such as a strategy's raw win rate over a small number of trades) toward a conservative prior. Prevents small-sample lucky streaks from outranking robust, higher-sample strategies during candidate selection.

**Causal Indicator**
An indicator whose value at bar $t$ depends strictly on data from bars $\le t$ (never future bars $t+1, t+2, \dots$). All EMAs, ATRs, Bollinger/Keltner channels, and JEPA features in JEPA Trader are strictly causal to guarantee zero lookahead bias.

**Combined LONG + SHORT Strategy**
A strategy configuration that executes both long and short legs simultaneously under one unified equity curve and drawdown budget. In JEPA Trader, this is a hard invariant: single-direction (`long`-only or `short`-only) strategies are never promoted or executed.

**Counterfactual Head**
An auxiliary neural head trained to estimate what would have happened under alternative actions (e.g., entering now vs. waiting, or holding vs. exiting early), outputting scalar risk estimates such as expected `drawdown` or `exposure_grid`.

**Drawdown Gate (`< 4.99%`)**
A hard promotion filter in `standalone_backtester` that rejects any candidate strategy whose simulated maximum peak-to-trough equity drawdown reaches or exceeds `4.99%`, or that incurs any liquidation event at 11x isolated leverage.

**Lévy Area**
The antisymmetric part of a Depth-2 Path Signature ($\frac{1}{2}(S^{1,2} - S^{2,1})$). Intuitively, it measures the signed area swept out by two co-evolving series (such as price and volume, or fast and slow returns), capturing lead-lag order and rotational market microstructure that standard scalar indicators miss.

**Markov Transition Matrix**
A square matrix of empirical probabilities $P(R_{t+1} = j \mid R_t = i)$ describing how often the market stays in its current regime (`stay_probability`) versus switching to another regime (`switch_probability`). Stored in `jepa_regime_playbook.json`.

**Out-of-Sample (OOS) Precision & False-Positive Rate (FPR)**
Evaluation metrics computed strictly on held-out future data never seen during model training. Precision measures what fraction of ML vetoes or early cuts were actually losing trades; FPR measures what fraction of winning trades were mistakenly vetoed or cut.

**Path Signature (Depth-2)**
A mathematical transform from rough-path theory that summarizes a multi-dimensional time series path into a fixed-length vector of iterated integrals. Depth-1 captures net displacement; Depth-2 captures quadratic variation and pairwise lead-lag (Lévy Area) without requiring arbitrary hand-crafted candlestick patterns.

**Temperature Scaling**
A single-parameter post-hoc probability calibration method ($\text{sigmoid}(\text{logit} / T)$) that adjusts a classifier's confidence so that a predicted probability of `0.80` corresponds to an empirical `80%` event rate on out-of-sample data.

**Wilson Lower-Bound Win Rate**
The lower bound of the Wilson score confidence interval for a binomial proportion. Unlike raw win rate (`3/3 = 100%`), the Wilson lower bound penalizes tiny sample sizes, rewarding strategies with both high accuracy and statistically meaningful trade counts.

---

## JEPA & Machine Learning Terms

**Abstain-by-Default**
A fail-closed ML deployment principle: if a classifier (such as a `fakeout_model`) cannot prove sufficient OOS precision and low FPR during 90-minute retraining, it exports `enabled: false` and abstains from interfering with deterministic strategy signals.

**Fast-Exit Head (`fast_exit_models`)**
A lightweight 2-layer MLP (`6 -> 16 -> 1`) exported to `neural_jepa_capability.json` and executed deterministically in Rust. Evaluates open positions during their first `max_bars_held` bars and triggers a **reduce-only** early exit when the calibrated probability of a stop-out exceeds `threshold`.

**Fakeout Gate (`fakeout_models`)**
A calibrated logistic entry filter per timeframe and direction (`long`/`short`) that scores whether a breakout signal is likely to reverse immediately. Abstains unless OOS precision is proven.

**JEPA (Joint-Embedding Predictive Architecture)**
A self-supervised representation-learning framework (pioneered by Yann LeCun) that predicts the latent representation of a future market window from a context window in *embedding space*, rather than predicting noisy raw pixel or tick prices. Produces compact, noise-resistant 16-dimensional `latent_vector` embeddings.

**MPS (Metal Performance Shaders)**
Apple Silicon's GPU acceleration backend for PyTorch. Used by `jepa_trainer/train_neural_jepa.py` for fast 90-minute offline retraining on macOS without requiring cloud GPU instances.

**Regime Playbook (`jepa_regime_playbook.json`)**
A versioned JSON artifact mapping the four JEPA market regimes (`Trending Up`, `Trending Down`, `Mean-Reverting`, `High-Vol Chop`) to either a validated combined `LONG + SHORT` specialist (`TRADE`) or a fail-closed pause (`STAND_DOWN`).

**`STAND_DOWN`**
A regime-level safety state instructing `paper_bot` and `live_bot` to block all new `LONG` and `SHORT` entries while unconditionally permitting **reduce-only** exits on any open position.

---

## Execution & Systems-Engineering Terms

**`--arm-live`**
The explicit CLI flag required to enable real order placement in `live_bot`. Without `--arm-live`, `live_bot` defaults to disarmed dry-run mode (`dry_run: true`), preventing accidental live orders on restart.

**Atomic Persistence**
Writing state (such as `paper_state.fallback.json`) to a temporary file and atomically renaming it over the target path so that a process crash or power loss can never leave a partially written, corrupt file on disk.

**BBO (Best Bid/Offer) — Strictly Forbidden**
The top-of-book bid and ask quotes from an exchange order book. In JEPA Trader, gating or pricing paper/backtest execution on `live_bbo`, WebSocket BBO, or REST BBO is strictly forbidden; all fills use `current_price` + configured slippage (5 bps) to guarantee backtest-to-paper parity.

**Daily Loss Circuit Breaker**
A hard risk guardrail in `live_bot` that halts all new entries for the remainder of the trading day if `daily_realized_pnl` breaches 20% of `wallet_balance` (or an explicit `--max-daily-loss-usd` override). Reduce-only exits remain unconditionally permitted.

**Disk `mtime` Hot-Reload**
A zero-downtime configuration pattern where running Rust binaries (`paper_bot`, `live_bot`) check the filesystem modification timestamp (`mtime`) of `neural_jepa_capability.json` and `jepa_regime_playbook.json` on each tick and atomically swap updated weights into memory without restarting.

**Exchange-Side SL/TP**
Stop-Loss and Take-Profit orders registered directly on Bybit's matching engine alongside an open position. Ensures leveraged downside is capped even if the local host loses internet connectivity or crashes.

**Fail-Closed / Fail-Open (Asymmetric Safety)**
The governing safety rule of `live_bot`: **fail closed** on new risk (block entries on uncertainty, invalid schema, tripped breaker, or `STAND_DOWN`), and **fail open** on risk reduction (always permit `reduce_only` exits).

**`live_audit` (`LiveOrderRecord`)**
An immutable, append-only audit log recording every live and dry-run order intent with a monotonic `ORDER_SEQ`, epoch timestamp, `order_link_id`, side, quantity, `reduce_only`, `dry_run`, and exchange status.

**`--once`**
A CLI flag supported by `paper_bot` and `live_bot` that executes exactly one deterministic tick, persists state, and exits cleanly. Enables automated CI and pre-flight verification in `scripts/stress_test.py`.

**Reduce-Only Order**
An exchange order flag (`reduce_only: true`) guaranteeing that an order can only decrease or close an existing open position and can never increase exposure or flip direction.

**SSE (Server-Sent Events)**
A lightweight, unidirectional HTTP streaming protocol used by `portal_server` (`:8780/api/stream`) to push live candlestick updates, strategy overlays, and service health frames to the 6-tab browser UI with automatic reconnection.

**`AlternativeGridParams`**
The shared Rust struct (`crates/engine/src/alternative_grid.rs`) defining a strategy's direction, allocation, safety EMAs, entry triggers, grid spacing, sizing, and exit rules. Validated identically by `validate_for_promotion()` in both `standalone_backtester` and `paper_bot`.

**Isolated Margin (`11x`)**
A futures margin mode where collateral is ring-fenced to a single position rather than shared across the entire account wallet. Combined with exchange-side Stop-Loss orders and the `< 4.99%` drawdown gate, it prevents a single extreme wick from draining unrelated balances.

**`Order Link ID` (`order_link_id`)**
A deterministic client-generated identifier attached to every Bybit order request and recorded in `live_audit`. Enables exact 1-to-1 reconciliation between local Rust intents and exchange fill history.

**`PaperDirectionMode::Both`**
The compiled Rust enum variant enforced by `paper_bot` guaranteeing that both `LONG` and `SHORT` legs remain active simultaneously at all times.

**Ratchet Exit**
A trailing profit-protection exit rule (`Ratchet` in `jepa_regime_playbook.json`) that activates once unrealized profit exceeds `activation_pct` and steps the protective stop forward in fixed percentage or ATR increments (`step`, `offset`).

**Safety EMA (`safety_ema_fast`, `safety_ema_slow`)**
A fast/slow exponential moving average pair (e.g., `5` and `12` bars) used as a causal trend-alignment and cross-down exit guard (`CrossDownFull`) across promoted grid strategies.

**Slippage (Fixed 5 bps)**
The deterministic execution-cost model (`0.0005` or `0.05%` adverse price adjustment on `current_price`) used identically in `standalone_backtester` and `paper_bot` to ensure exact backtest-to-paper parity without BBO dependencies.
