use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use serde::Serialize;
use tr_data::{BYBIT_SYMBOL, BybitClient};
use tr_engine::PaperTradingRunner;

const DASHBOARD_HTML: &str = include_str!("live_bot_dashboard.html");
static ORDER_SEQ: AtomicU64 = AtomicU64::new(1);

struct Config {
    config_root: PathBuf,
    tick_secs: u64,
    port: u16,
    arm_live: bool,
    max_daily_loss_usd: f64,
    once: bool,
}

#[derive(Debug, Clone, Serialize)]
struct LivePositionState {
    side: String,
    is_long: bool,
    qty: f64,
    entry_price: f64,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
struct LiveOrderRecord {
    ts: u64,
    order_link_id: String,
    side: String,
    qty: f64,
    reduce_only: bool,
    dry_run: bool,
    status: String,
    detail: String,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
struct EquityPoint {
    ts: u64,
    equity: f64,
}

#[derive(Debug, Clone, Serialize)]
struct LiveAccountState {
    armed: bool,
    live_enabled: bool,
    circuit_breaker_tripped: bool,
    max_daily_loss_usd: f64,
    daily_realized_pnl: f64,
    wallet_balance: Option<f64>,
    leverage: Option<f64>,
    position: Option<LivePositionState>,
    closed_pnl: Vec<serde_json::Value>,
    orders: Vec<LiveOrderRecord>,
    equity_history: Vec<EquityPoint>,
    last_sync_ts: u64,
    last_error: Option<String>,
}

impl LiveAccountState {
    fn new(armed: bool, max_daily_loss_usd: f64) -> Self {
        Self {
            armed,
            live_enabled: armed,
            circuit_breaker_tripped: false,
            max_daily_loss_usd,
            daily_realized_pnl: 0.0,
            wallet_balance: None,
            leverage: None,
            position: None,
            closed_pnl: Vec::new(),
            orders: Vec::new(),
            equity_history: Vec::new(),
            last_sync_ts: 0,
            last_error: None,
        }
    }
}

struct ActiveGuard(Arc<AtomicUsize>);
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn parse_args() -> Result<Option<Config>, String> {
    let mut config_root = tr_data::runtime_dir().join("live_bot");
    let mut tick_secs = 60_u64;
    let mut port = 8789_u16;
    let mut arm_live = false;
    let mut max_daily_loss_usd = 0.0_f64; // 0.0 = dynamic 20% of wallet balance
    let mut once = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: live_bot [--config-root PATH] [--tick-secs N] [--port PORT] [--arm-live] [--max-daily-loss-usd USD] [--once]\n\
                     \n\
                     Options:\n\
                     \x20 --config-root PATH        Runtime/state directory (default: {})\n\
                     \x20 --tick-secs N             Tick interval in seconds (default: 60)\n\
                     \x20 --port PORT               Local web GUI port (default: 8789)\n\
                     \x20 --arm-live                ARM real Bybit Mainnet order placement (default: disarmed dry-run)\n\
                     \x20 --max-daily-loss-usd USD  Hard daily realized loss circuit breaker in USD (default: 20% of wallet balance)\n\
                     \x20 --once                    Run one forced tick, sync Bybit account, and exit",
                    config_root.display()
                );
                return Ok(None);
            }
            "--config-root" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--config-root requires a path".to_string())?;
                config_root = PathBuf::from(value);
            }
            "--tick-secs" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--tick-secs requires an integer".to_string())?;
                tick_secs = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --tick-secs value: {value}"))?
                    .clamp(5, 3600);
            }
            "--port" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--port requires a port number".to_string())?;
                port = value
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port value: {value}"))?;
            }
            "--arm-live" => {
                arm_live = true;
            }
            "--max-daily-loss-usd" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--max-daily-loss-usd requires a number".to_string())?;
                max_daily_loss_usd = value
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --max-daily-loss-usd value: {value}"))?;
                if !max_daily_loss_usd.is_finite() || max_daily_loss_usd <= 0.0 {
                    return Err("--max-daily-loss-usd must be positive".to_string());
                }
            }
            "--once" => {
                once = true;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(Some(Config {
        config_root,
        tick_secs,
        port,
        arm_live,
        max_daily_loss_usd,
        once,
    }))
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn now_epoch_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn to_milli_lots(qty: f64) -> i64 {
    if !qty.is_finite() || qty <= 0.0 {
        return 0;
    }
    ((qty * 1000.0) + 1e-9).floor() as i64
}

fn round_btc_qty(qty: f64) -> f64 {
    (to_milli_lots(qty) as f64) / 1000.0
}

/// Sizes live orders directly from 95% of live Bybit wallet balance (`EXECUTION_ALLOCATION`)
/// multiplied by live leverage (falling back to `ISOLATED_LEVERAGE`).
fn compute_live_target_qty(
    wallet_balance: Option<f64>,
    leverage: Option<f64>,
    ref_price: f64,
    fallback_qty: f64,
) -> f64 {
    if !ref_price.is_finite() || ref_price <= 0.0 {
        return 0.0;
    }
    let raw_qty = match wallet_balance.filter(|wb| wb.is_finite() && *wb > 0.0) {
        Some(wb) => {
            let lev = leverage
                .filter(|l| l.is_finite() && *l > 0.0)
                .unwrap_or(tr_data::ISOLATED_LEVERAGE as f64)
                .min(tr_data::ISOLATED_LEVERAGE as f64);
            let desired_notional = wb * tr_data::EXECUTION_ALLOCATION * lev;
            desired_notional / ref_price
        }
        None => fallback_qty,
    };
    round_btc_qty(raw_qty)
}

fn next_order_link_id(prefix: &str) -> String {
    let seq = ORDER_SEQ.fetch_add(1, Ordering::Relaxed);
    let ms = now_epoch_millis();
    let pid = std::process::id() % 10_000;
    format!("lb-{prefix}-{ms}-{pid}-{seq}")
}

fn sync_strategy_from_paper_root(live_root: &std::path::Path) {
    let src = tr_data::runtime_dir()
        .join("strategies")
        .join("US-BTCUSDT")
        .join("paper.json");
    let dst_dir = live_root.join("strategies").join("US-BTCUSDT");
    let dst = dst_dir.join("paper.json");
    if !src.exists() {
        return;
    }
    if let (Ok(c_src), Ok(c_dst)) = (std::fs::canonicalize(&src), std::fs::canonicalize(&dst)) {
        if c_src == c_dst {
            return;
        }
    }
    if let Ok(bytes) = std::fs::read(&src) {
        if let Ok(existing) = std::fs::read(&dst) {
            if existing == bytes {
                return;
            }
        }
        if serde_json::from_slice::<serde_json::Value>(&bytes).is_ok() {
            let _ = std::fs::create_dir_all(&dst_dir);
            let tmp = dst_dir.join(format!("paper.json.tmp.{}", std::process::id()));
            if std::fs::write(&tmp, &bytes).is_ok() {
                let _ = std::fs::rename(&tmp, &dst);
            }
        }
    }
}

fn last_completed_chart_candle(
    candles: &[tr_engine::runner::ChartCandle],
) -> Option<&tr_engine::runner::ChartCandle> {
    if candles.len() >= 2 {
        candles.get(candles.len() - 2)
    } else {
        candles.last()
    }
}

/// Defense-in-depth uptrend detector for `live_bot`: returns `true` if either
/// the latest completed chart candle satisfies `is_uptrend(close, ema_fast, ema_slow)` OR
/// the JEPA regime label indicates an uptrend/bullish regime.
fn snapshot_is_uptrend(snap: &tr_engine::BotSnapshot) -> bool {
    let ema_uptrend = last_completed_chart_candle(&snap.chart_candles)
        .and_then(|c| Some((c.close, c.ema_fast?, c.ema_slow?)))
        .is_some_and(|(close, ef, es)| tr_engine::is_uptrend(close, ef, es));
    let jepa_uptrend = snap
        .jepa_regime
        .as_ref()
        .is_some_and(|r| tr_engine::is_jepa_uptrend(&r.regime));
    ema_uptrend || jepa_uptrend
}

/// Returns `true` when an opening/scale-in order (`!reduce_only`) must be
/// blocked because it attempts to open or increase a SHORT during an uptrend.
/// Reduce-only closes are NEVER blocked.
fn should_block_opening_short(
    is_buy: bool,
    reduce_only: bool,
    snap: &tr_engine::BotSnapshot,
) -> bool {
    !reduce_only && !is_buy && snapshot_is_uptrend(snap)
}

/// Defense-in-depth downtrend detector for `live_bot`: returns `true` if either
/// the latest chart candle satisfies `is_downtrend(close, ema_fast, ema_slow)` OR
/// the JEPA regime label indicates a downtrend/bearish regime.
fn snapshot_is_downtrend(snap: &tr_engine::BotSnapshot) -> bool {
    let ema_downtrend = last_completed_chart_candle(&snap.chart_candles)
        .and_then(|c| Some((c.close, c.ema_fast?, c.ema_slow?)))
        .is_some_and(|(close, ef, es)| tr_engine::is_downtrend(close, ef, es));
    let jepa_downtrend = snap
        .jepa_regime
        .as_ref()
        .is_some_and(|r| tr_engine::is_jepa_downtrend(&r.regime));
    ema_downtrend || jepa_downtrend
}

/// Returns `true` when an opening/scale-in order (`!reduce_only`) must be
/// blocked because it attempts to open or increase a LONG during a downtrend.
/// Reduce-only closes are NEVER blocked.
fn should_block_opening_long(
    is_buy: bool,
    reduce_only: bool,
    snap: &tr_engine::BotSnapshot,
) -> bool {
    !reduce_only && is_buy && snapshot_is_downtrend(snap)
}

/// Defense-in-depth weak-candle gate for `live_bot`: returns `true` when the
/// JEPA regime snapshot flags the latest candle as weak (`weak_candle == true`).
/// Used only on opening / flip-open / scale-in paths; reduce-only closes are
/// NEVER blocked.
fn should_block_opening_weak_candle(snapshot: &tr_engine::BotSnapshot) -> bool {
    snapshot.jepa_regime.as_ref().is_some_and(|r| r.weak_candle)
}

/// Defense-in-depth climax/exhaustion gate for `live_bot`: returns `true` when
/// the JEPA regime snapshot flags the latest candle as a climax exhaustion spike
/// (`climax_exhaustion == true`). Used only on opening / flip-open / scale-in
/// paths; reduce-only closes are NEVER blocked.
fn should_block_opening_climax_exhaustion(snapshot: &tr_engine::BotSnapshot) -> bool {
    snapshot
        .jepa_regime
        .as_ref()
        .is_some_and(|r| r.climax_exhaustion)
}

/// Loads `jepa_regime_playbook.json` from `config_root` (falling back to
/// `tr_data::runtime_dir()`).
fn load_active_jepa_playbook(
    config_root: &std::path::Path,
) -> Option<tr_engine::jepa_playbook::JepaRegimePlaybook> {
    let config_path = config_root.join("jepa_regime_playbook.json");
    let runtime_path = tr_data::runtime_dir().join("jepa_regime_playbook.json");
    let config_mtime = std::fs::metadata(&config_path).and_then(|m| m.modified()).ok();
    let runtime_mtime = std::fs::metadata(&runtime_path).and_then(|m| m.modified()).ok();
    let path = match (config_mtime, runtime_mtime) {
        (Some(cm), Some(rm)) => {
            if rm >= cm {
                runtime_path
            } else {
                config_path
            }
        }
        (Some(_), None) => config_path,
        (None, Some(_)) | (None, None) => runtime_path,
    };
    tr_engine::jepa_playbook::load_jepa_regime_playbook(&path)
}

/// Defense-in-depth JEPA playbook `STAND_DOWN` gate for `live_bot`: returns
/// `Some(regime)` when an opening/flip-open/scale-in order (`!reduce_only`)
/// must be blocked because the loaded playbook recommends `STAND_DOWN` for
/// the current JEPA regime and matches `snap.active_interval` (or has
/// `interval_minutes == 0`). Reduce-only closes are NEVER blocked.
fn should_block_opening_playbook_stand_down(
    reduce_only: bool,
    snap: &tr_engine::BotSnapshot,
    playbook: Option<&tr_engine::jepa_playbook::JepaRegimePlaybook>,
) -> Option<String> {
    if reduce_only {
        return None;
    }
    let playbook = playbook?;
    if playbook.interval_minutes != 0 && playbook.interval_minutes != snap.active_interval {
        return None;
    }
    let regime = snap.jepa_regime.as_ref()?.regime.as_str();
    if playbook.is_stand_down(regime)
        && !playbook.has_complementary_specialist_for_regime(regime)
    {
        Some(regime.to_string())
    } else {
        None
    }
}

/// Defense-in-depth calibrated JEPA fakeout gate for `live_bot`: returns
/// `Some(prob)` when an opening/flip-open/scale-in order (`!reduce_only`)
/// must be blocked because the calibrated JEPA fakeout head vetoed that
/// direction. Reduce-only closes are NEVER blocked.
fn should_block_opening_fakeout(
    reduce_only: bool,
    is_buy: bool,
    snap: &tr_engine::BotSnapshot,
) -> Option<f64> {
    if reduce_only {
        return None;
    }
    let jr = snap.jepa_regime.as_ref()?;
    let (veto, prob) = if is_buy {
        (jr.fakeout_veto_long, jr.fakeout_prob_long)
    } else {
        (jr.fakeout_veto_short, jr.fakeout_prob_short)
    };
    veto.then_some(prob)
}

fn desired_position_from_snapshot(snap: &tr_engine::BotSnapshot) -> Result<Option<(bool, f64, f64)>, String> {
    let Some(pos) = snap.positions.get(BYBIT_SYMBOL).filter(|p| p.qty > 0.0) else {
        return Ok(None);
    };
    let Some(strat) = pos.strategy_snapshot.as_ref() else {
        return Err("open strategy position missing strategy_snapshot direction".to_string());
    };
    let dir_str = format!("{:?}", strat.params.direction);
    let is_long = if dir_str.eq_ignore_ascii_case("long") {
        true
    } else if dir_str.eq_ignore_ascii_case("short") {
        false
    } else {
        return Err(format!("unrecognized strategy direction: {dir_str}"));
    };
    let ref_price = snap
        .mark_price
        .filter(|p| p.is_finite() && *p > 0.0)
        .ok_or_else(|| "missing fresh mark_price for notional cap sizing".to_string())?;
    Ok(Some((is_long, pos.qty, ref_price)))
}

fn compute_daily_realized_pnl(closed_rows: &[serde_json::Value]) -> Result<f64, String> {
    let now_ms = chrono::Utc::now().timestamp_millis();
    let day_start_ms = now_ms - (now_ms % 86_400_000);
    let mut sum = 0.0_f64;
    for (idx, row) in closed_rows.iter().enumerate() {
        let updated_ms = row
            .get("updatedTime")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<i64>().ok())
            .ok_or_else(|| format!("closed_pnl row {idx} missing valid updatedTime"))?;
        if updated_ms < day_start_ms {
            continue;
        }
        let pnl = row
            .get("closedPnl")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("closed_pnl row {idx} missing valid closedPnl"))?;
        sum += pnl;
    }
    Ok(sum)
}

fn audit_log_path(config_root: &std::path::Path) -> PathBuf {
    config_root.join("live_audit.jsonl")
}

fn append_audit_event(config_root: &std::path::Path, event_type: &str, payload: serde_json::Value) {
    use std::io::Write;
    let ts_iso = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let line = serde_json::json!({
        "ts": ts_iso,
        "event": event_type,
        "data": payload
    });
    if let Err(e) = std::fs::create_dir_all(config_root) {
        eprintln!("[live_bot] failed to create audit dir {}: {e}", config_root.display());
    }
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(audit_log_path(config_root))
    {
        Ok(mut f) => {
            if let Err(e) = writeln!(f, "{line}") {
                eprintln!("[live_bot] failed to write audit event: {e}");
            }
        }
        Err(e) => eprintln!("[live_bot] failed to open audit log: {e}"),
    }
    println!("[{ts_iso}] [{event_type}] {payload}");
}

fn load_recent_equity_from_audit(config_root: &std::path::Path) -> Vec<EquityPoint> {
    let Ok(raw) = std::fs::read_to_string(audit_log_path(config_root)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in raw.lines() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            if v.get("event").and_then(|e| e.as_str()) == Some("EQUITY") {
                if let Some(data) = v.get("data") {
                    if let Ok(pt) = serde_json::from_value::<EquityPoint>(data.clone()) {
                        if pt.equity.is_finite() {
                            out.push(pt);
                        }
                    }
                }
            }
        }
    }
    if out.len() > 720 {
        out.drain(0..out.len() - 720);
    }
    out
}

fn load_recent_orders_from_audit(config_root: &std::path::Path) -> Vec<LiveOrderRecord> {
    let Ok(raw) = std::fs::read_to_string(audit_log_path(config_root)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in raw.lines() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            if v.get("event").and_then(|e| e.as_str()) == Some("ORDER") {
                if let Some(data) = v.get("data") {
                    if let Ok(rec) = serde_json::from_value::<LiveOrderRecord>(data.clone()) {
                        out.push(rec);
                    }
                }
            }
        }
    }
    if out.len() > 100 {
        out.drain(0..out.len() - 100);
    }
    out
}

fn record_order(
    config_root: &std::path::Path,
    live_state: &Arc<RwLock<LiveAccountState>>,
    record: LiveOrderRecord,
) {
    append_audit_event(
        config_root,
        "ORDER",
        serde_json::to_value(&record).unwrap_or_else(|_| serde_json::json!({})),
    );
    if let Ok(mut st) = live_state.write() {
        st.orders.push(record);
        if st.orders.len() > 100 {
            let excess = st.orders.len() - 100;
            st.orders.drain(0..excess);
        }
    }
}

fn should_execute_live_order(cli_armed: bool, is_armed: bool, reduce_only: bool) -> bool {
    cli_armed && (is_armed || reduce_only)
}

async fn apply_live_protective_stops(
    config_root: &std::path::Path,
    client: &BybitClient,
    armed: &Arc<AtomicBool>,
    cli_armed: bool,
    live_state: &Arc<RwLock<LiveAccountState>>,
    snap: &tr_engine::BotSnapshot,
    ref_price: f64,
    desired_is_long: bool,
    reason: &str,
) {
    if !(cli_armed && armed.load(Ordering::SeqCst)) {
        return;
    }
    let Some(params) = snap
        .positions
        .get(BYBIT_SYMBOL)
        .and_then(|p| p.strategy_snapshot.as_ref())
        .map(|s| &s.params)
    else {
        return;
    };
    let sl_pct = params.stop_loss_pct;
    let tp_pct = params.take_profit_pct;
    if !sl_pct.is_finite() || sl_pct <= 0.0 || !tp_pct.is_finite() || tp_pct <= 0.0 {
        return;
    }
    let scaled_tp = tr_engine::exits::scale_tp_value(tp_pct);
    let mut last_err = None;
    for attempt in 0..3u64 {
        match client
            .set_live_protective_stops_armed(true, ref_price, sl_pct, scaled_tp, desired_is_long)
            .await
        {
            Ok(()) => {
                last_err = None;
                break;
            }
            Err(err) => {
                last_err = Some(err.to_string());
                if attempt < 2 {
                    tokio::time::sleep(Duration::from_millis(500 * (attempt + 1))).await;
                }
            }
        }
    }
    if let Some(msg) = last_err {
        // Fail-safe: disarm new entries (reduce_only closes remain permitted) and
        // surface the unprotected-position error on live_state for dashboard/status visibility.
        armed.store(false, Ordering::SeqCst);
        let err_summary = format!("PROTECTIVE_STOP_ERROR ({reason}): {msg}");
        if let Ok(mut st) = live_state.write() {
            st.armed = false;
            st.last_error = Some(err_summary);
        }
        eprintln!("[live_bot PROTECTIVE_STOP ERROR] ({reason}): {msg} — disarmed new entries");
        append_audit_event(
            config_root,
            "PROTECTIVE_STOP_ERROR",
            serde_json::json!({
                "reason": reason,
                "ref_price": ref_price,
                "stop_loss_pct": sl_pct,
                "take_profit_pct": scaled_tp,
                "is_long": desired_is_long,
                "disarmed": true,
                "error": msg,
            }),
        );
    }
}

async fn execute_or_dry_run_order(
    config_root: &std::path::Path,
    client: &BybitClient,
    armed: &Arc<AtomicBool>,
    cli_armed: bool,
    live_state: &Arc<RwLock<LiveAccountState>>,
    is_buy: bool,
    qty: f64,
    reduce_only: bool,
    reason: &str,
) -> Result<bool, String> {
    let rounded_qty = round_btc_qty(qty);
    if rounded_qty < 0.001 {
        return Ok(false);
    }
    let ts = now_epoch_secs();
    let side_str = if is_buy { "Buy" } else { "Sell" };
    let link_id = next_order_link_id(if reduce_only { "ro" } else { "en" });
    let is_armed = armed.load(Ordering::SeqCst);
    let execute_live = should_execute_live_order(cli_armed, is_armed, reduce_only);
    if !execute_live {
        println!(
            "[live_bot DRY-RUN] {} {:.3} BTC (reduceOnly={}) reason={}",
            side_str, rounded_qty, reduce_only, reason
        );
        record_order(
            config_root,
            live_state,
            LiveOrderRecord {
                ts,
                order_link_id: link_id,
                side: side_str.to_string(),
                qty: rounded_qty,
                reduce_only,
                dry_run: true,
                status: "DRY_RUN".to_string(),
                detail: reason.to_string(),
            },
        );
        return Ok(true);
    }

    match client
        .place_live_market_order(true, is_buy, rounded_qty, reduce_only, &link_id)
        .await
    {
        Ok(resp) => {
            let order_id = resp["result"]["orderId"]
                .as_str()
                .unwrap_or("unknown")
                .to_string();
            println!(
                "[live_bot LIVE FILL] {} {:.3} BTC (reduceOnly={}) orderId={} reason={}",
                side_str, rounded_qty, reduce_only, order_id, reason
            );
            record_order(
                config_root,
                live_state,
                LiveOrderRecord {
                    ts,
                    order_link_id: link_id,
                    side: side_str.to_string(),
                    qty: rounded_qty,
                    reduce_only,
                    dry_run: false,
                    status: "FILLED".to_string(),
                    detail: format!("orderId={order_id} · {reason}"),
                },
            );
            Ok(true)
        }
        Err(err) => {
            let msg = err.to_string();
            eprintln!(
                "[live_bot LIVE ERROR] {} {:.3} BTC (reduceOnly={}): {msg}",
                side_str, rounded_qty, reduce_only
            );
            record_order(
                config_root,
                live_state,
                LiveOrderRecord {
                    ts,
                    order_link_id: link_id,
                    side: side_str.to_string(),
                    qty: rounded_qty,
                    reduce_only,
                    dry_run: false,
                    status: "ERROR".to_string(),
                    detail: msg.clone(),
                },
            );
            Err(msg)
        }
    }
}

fn resolve_effective_max_daily_loss_usd(
    max_daily_loss_usd: f64,
    wallet_balance: Option<f64>,
) -> f64 {
    if max_daily_loss_usd.is_finite() && max_daily_loss_usd > 0.0 {
        max_daily_loss_usd
    } else if let Some(wb) = wallet_balance.filter(|b| b.is_finite() && *b > 0.0) {
        wb * 0.20
    } else {
        0.0
    }
}

fn last_strategy_qty_path(config_root: &std::path::Path) -> PathBuf {
    config_root.join("live_last_entry.json")
}

fn load_last_strategy_qty(config_root: &std::path::Path) -> Option<(String, f64)> {
    let raw = std::fs::read_to_string(last_strategy_qty_path(config_root)).ok()?;
    serde_json::from_str::<(String, f64)>(&raw).ok()
}

fn save_last_strategy_qty(config_root: &std::path::Path, entry_time: &str, qty: f64) {
    if entry_time.is_empty() || !qty.is_finite() {
        return;
    }
    if let Ok(json) = serde_json::to_string(&(entry_time, qty)) {
        let dest = last_strategy_qty_path(config_root);
        let tmp = dest.with_extension(format!("json.tmp.{}", std::process::id()));
        if let Err(e) = std::fs::write(&tmp, &json).and_then(|_| std::fs::rename(&tmp, &dest)) {
            let _ = std::fs::remove_file(&tmp);
            eprintln!("[live_bot] failed to persist live_last_entry.json: {e}");
        }
    }
}

async fn sync_and_reconcile_once(
    config_root: &std::path::Path,
    client: &BybitClient,
    runner: &PaperTradingRunner,
    armed: &Arc<AtomicBool>,
    cli_armed: bool,
    live_state: &Arc<RwLock<LiveAccountState>>,
    exec_lock: &Arc<tokio::sync::Mutex<()>>,
    last_strategy_qty: &Arc<RwLock<Option<(String, f64)>>>,
    tick_secs: u64,
    max_daily_loss_usd: f64,
) {
    let _guard = exec_lock.lock().await;
    let mut errors: Vec<String> = Vec::new();

    let wallet_balance = match client.live_wallet_balance().await {
        Ok(b) => Some(b),
        Err(e) => {
            errors.push(format!("wallet_balance: {e}"));
            None
        }
    };
    let (pos_fetch_ok, live_pos, leverage) = match client.live_btc_position_and_leverage().await {
        Ok((p, lev)) => (true, p, lev),
        Err(e) => {
            errors.push(format!("position: {e}"));
            (false, None, None)
        }
    };
    let (closed_pnl_opt, daily_pnl_opt) = match client.fetch_closed_pnl(200).await {
        Ok(rows) => match compute_daily_realized_pnl(&rows) {
            Ok(dpnl) => (Some(rows), Some(dpnl)),
            Err(e) => {
                errors.push(format!("closed_pnl_parse: {e}"));
                (None, None)
            }
        },
        Err(e) => {
            errors.push(format!("closed_pnl: {e}"));
            (None, None)
        }
    };

    let effective_max_daily_loss_usd =
        resolve_effective_max_daily_loss_usd(max_daily_loss_usd, wallet_balance);

    let is_armed_now = armed.load(Ordering::SeqCst);
    let mut circuit_tripped = live_state
        .read()
        .is_ok_and(|st| st.circuit_breaker_tripped);
    let unrealized_loss = match (live_pos, runner.get_snapshot().mark_price) {
        (Some((is_long, qty, entry_px)), Some(mark))
            if qty.is_finite() && entry_px.is_finite() && mark.is_finite() && mark > 0.0 =>
        {
            let dir = if is_long { 1.0 } else { -1.0 };
            ((mark - entry_px) * qty * dir).min(0.0)
        }
        _ => 0.0,
    };
    if let Some(dpnl) = daily_pnl_opt {
        let effective_daily_pnl = dpnl + unrealized_loss;
        if is_armed_now
            && effective_max_daily_loss_usd.is_finite()
            && effective_max_daily_loss_usd > 0.0
            && effective_daily_pnl <= -effective_max_daily_loss_usd
        {
            circuit_tripped = true;
            if armed.swap(false, Ordering::SeqCst) {
                append_audit_event(
                    config_root,
                    "CIRCUIT_BREAKER",
                    serde_json::json!({
                        "daily_realized_pnl": dpnl,
                        "max_daily_loss_usd": effective_max_daily_loss_usd,
                        "max_daily_loss_pct": 20.0,
                        "action": "DISARMED"
                    }),
                );
            }
        }
    }

    let last_error = if errors.is_empty() {
        None
    } else {
        Some(errors.join(" | "))
    };

    if let Ok(mut st) = live_state.write() {
        st.armed = armed.load(Ordering::SeqCst);
        if effective_max_daily_loss_usd.is_finite() {
            st.max_daily_loss_usd = effective_max_daily_loss_usd;
        }
        st.circuit_breaker_tripped |= circuit_tripped;
        if let Some(dpnl) = daily_pnl_opt {
            st.daily_realized_pnl = dpnl;
        }
        if let Some(wb) = wallet_balance {
            st.wallet_balance = Some(wb);
            let now_ts = now_epoch_secs();
            let should_sample = st
                .equity_history
                .last()
                .map(|last| now_ts.saturating_sub(last.ts) >= 120)
                .unwrap_or(true);
            if should_sample && wb.is_finite() {
                let pt = EquityPoint { ts: now_ts, equity: wb };
                st.equity_history.push(pt.clone());
                if st.equity_history.len() > 720 {
                    let excess = st.equity_history.len() - 720;
                    st.equity_history.drain(0..excess);
                }
                append_audit_event(
                    config_root,
                    "EQUITY",
                    serde_json::to_value(&pt).unwrap_or_else(|_| serde_json::json!({})),
                );
            }
        }
        if let Some(lev) = leverage {
            st.leverage = Some(lev);
        }
        if pos_fetch_ok {
            st.position = live_pos.map(|(is_long, qty, entry_price)| LivePositionState {
                side: if is_long { "LONG" } else { "SHORT" }.to_string(),
                is_long,
                qty,
                entry_price,
            });
        }
        if let Some(rows) = closed_pnl_opt {
            st.closed_pnl = rows;
        }
        st.last_sync_ts = now_epoch_secs();
        st.last_error = last_error.clone();
    }

    let snap = runner.get_snapshot();
    let max_stale_secs = tick_secs.saturating_mul(3).max(180);
    let tick_age_secs = now_epoch_secs().saturating_sub(snap.last_tick_ts.max(0) as u64);
    let skip_reason: Option<&str> = if last_error.is_some() {
        Some("sync_error")
    } else if is_armed_now && circuit_tripped && live_pos.is_none() {
        Some("circuit_breaker")
    } else if !snap.running {
        Some("runner_stopped")
    } else if snap.tick_count == 0 || snap.last_tick_ts <= 0 {
        Some("awaiting_first_tick")
    } else if tick_age_secs > max_stale_secs {
        Some("stale_tick")
    } else if snap.status_message.contains("PAPER PAUSED") {
        Some("paper_paused")
    } else {
        None
    };

    append_audit_event(
        config_root,
        "TICK",
        serde_json::json!({
            "tick_count": snap.tick_count,
            "armed": armed.load(Ordering::SeqCst),
            "wallet_balance": wallet_balance,
            "leverage": leverage,
            "daily_realized_pnl": daily_pnl_opt,
            "live_pos": live_pos.map(|(l, q, p)| serde_json::json!({"side": if l {"LONG"} else {"SHORT"}, "qty": q, "entry": p})),
            "skip_reason": skip_reason,
            "error": last_error
        }),
    );

    if skip_reason.is_some() {
        return;
    }

    let desired = match desired_position_from_snapshot(&snap) {
        Ok(d) => d,
        Err(e) => {
            if let Ok(mut st) = live_state.write() {
                st.last_error = Some(e);
            }
            return;
        }
    };

    let jepa_playbook = load_active_jepa_playbook(config_root);

    match (desired, live_pos) {
        (None, Some((live_is_long, live_qty, _))) if round_btc_qty(live_qty) >= 0.001 => {
            let _ = execute_or_dry_run_order(
                config_root,
                client,
                armed,
                cli_armed,
                live_state,
                !live_is_long,
                live_qty,
                true,
                "STRATEGY_FLAT_CLOSE",
            )
            .await;
        }
        (Some((want_long, want_qty, ref_price)), None) => {
            if circuit_tripped {
                append_audit_event(
                    config_root,
                    "BLOCKED_CIRCUIT_BREAKER",
                    serde_json::json!({
                        "reason": "STRATEGY_ENTRY",
                        "want_qty": want_qty,
                    }),
                );
                return;
            }
            let cur_entry_time = snap
                .positions
                .get(tr_data::BYBIT_SYMBOL)
                .map(|p| p.entry_time.as_str())
                .unwrap_or("");
            if !cur_entry_time.is_empty()
                && last_strategy_qty
                    .read()
                    .ok()
                    .and_then(|g| g.clone())
                    .is_some_and(|(et, _)| et == cur_entry_time)
            {
                // Exchange-side SL/TP already closed this exact entry_time on Bybit;
                // do not re-open it while waiting for the shadow paper runner to flatten.
                return;
            }
            if should_block_opening_short(want_long, false, &snap) {
                eprintln!("[live_bot BLOCKED_SHORT_IN_UPTREND] Refused STRATEGY_ENTRY short in uptrend");
                append_audit_event(
                    config_root,
                    "BLOCKED_SHORT_IN_UPTREND",
                    serde_json::json!({
                        "reason": "STRATEGY_ENTRY",
                        "want_qty": want_qty,
                        "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                    }),
                );
                return;
            }
            if should_block_opening_long(want_long, false, &snap) {
                eprintln!("[live_bot BLOCKED_LONG_IN_DOWNTREND] Refused STRATEGY_ENTRY long in downtrend");
                append_audit_event(
                    config_root,
                    "BLOCKED_LONG_IN_DOWNTREND",
                    serde_json::json!({
                        "reason": "STRATEGY_ENTRY",
                        "want_qty": want_qty,
                        "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                    }),
                );
                return;
            }
            if should_block_opening_weak_candle(&snap) {
                eprintln!("[live_bot BLOCKED_WEAK_CANDLE] Refused STRATEGY_ENTRY on weak candle");
                append_audit_event(
                    config_root,
                    "BLOCKED_WEAK_CANDLE",
                    serde_json::json!({
                        "reason": "STRATEGY_ENTRY",
                        "want_qty": want_qty,
                        "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                    }),
                );
                return;
            }
            if should_block_opening_climax_exhaustion(&snap) {
                eprintln!("[live_bot BLOCKED_CLIMAX_EXHAUSTION] Refused STRATEGY_ENTRY on climax exhaustion candle");
                append_audit_event(
                    config_root,
                    "BLOCKED_CLIMAX_EXHAUSTION",
                    serde_json::json!({
                        "reason": "STRATEGY_ENTRY",
                        "want_qty": want_qty,
                        "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                    }),
                );
                return;
            }
            if let Some(regime) = should_block_opening_playbook_stand_down(
                false,
                &snap,
                jepa_playbook.as_ref(),
            ) {
                eprintln!("[live_bot BLOCKED_PLAYBOOK_STAND_DOWN] Refused STRATEGY_ENTRY in STAND_DOWN regime ({regime})");
                append_audit_event(
                    config_root,
                    "BLOCKED_PLAYBOOK_STAND_DOWN",
                    serde_json::json!({
                        "reason": "STRATEGY_ENTRY",
                        "want_qty": want_qty,
                        "jepa_regime": regime,
                    }),
                );
                return;
            }
            if let Some(prob) = should_block_opening_fakeout(false, want_long, &snap) {
                eprintln!("[live_bot BLOCKED_JEPA_FAKEOUT] Refused STRATEGY_ENTRY (fakeout_prob={prob:.3})");
                append_audit_event(
                    config_root,
                    "BLOCKED_JEPA_FAKEOUT",
                    serde_json::json!({
                        "reason": "STRATEGY_ENTRY",
                        "want_qty": want_qty,
                        "want_long": want_long,
                        "fakeout_prob": prob,
                    }),
                );
                return;
            }
            let target_qty = compute_live_target_qty(
                wallet_balance,
                leverage,
                ref_price,
                want_qty,
            );
            if target_qty >= 0.001 {
                if matches!(
                    execute_or_dry_run_order(
                        config_root,
                        client,
                        armed,
                        cli_armed,
                        live_state,
                        want_long,
                        target_qty,
                        false,
                        "STRATEGY_ENTRY",
                    )
                    .await,
                    Ok(true)
                ) {
                    apply_live_protective_stops(
                        config_root,
                        client,
                        armed,
                        cli_armed,
                        live_state,
                        &snap,
                        ref_price,
                        want_long,
                        "STRATEGY_ENTRY",
                    )
                    .await;
                    let pos_entry_key = snap
                        .positions
                        .get(BYBIT_SYMBOL)
                        .map(|p| p.entry_time.clone())
                        .unwrap_or_default();
                    if let Ok(mut prev) = last_strategy_qty.write() {
                        save_last_strategy_qty(config_root, &pos_entry_key, want_qty);
                        *prev = Some((pos_entry_key, want_qty));
                    }
                }
            }
        }
        (Some((want_long, want_qty, ref_price)), Some((live_is_long, live_qty, _))) => {
            if want_long != live_is_long {
                // Close existing side first; ONLY open opposite side if close succeeds, exchange confirms flat, & breaker not breached
                let close_was_armed = armed.load(Ordering::SeqCst);
                let close_res = execute_or_dry_run_order(
                    config_root,
                    client,
                    armed,
                    cli_armed,
                    live_state,
                    !live_is_long,
                    live_qty,
                    true,
                    "STRATEGY_FLIP_CLOSE",
                )
                .await;
                if close_res.is_err() {
                    return;
                }
                if circuit_tripped {
                    append_audit_event(
                        config_root,
                        "BLOCKED_CIRCUIT_BREAKER",
                        serde_json::json!({
                            "reason": "STRATEGY_FLIP_OPEN",
                            "want_qty": want_qty,
                        }),
                    );
                    return;
                }
                if close_was_armed && !armed.load(Ordering::SeqCst) {
                    return;
                }
                let mut flip_wallet_balance = wallet_balance;
                if armed.load(Ordering::SeqCst) {
                    match client.live_btc_position_details().await {
                        Ok(Some((_, rem, _))) if to_milli_lots(rem) >= 1 => {
                            eprintln!("[live_bot FLIP ABORT] Remaining position {rem:.4} BTC after flip close");
                            return;
                        }
                        Err(e) => {
                            eprintln!("[live_bot FLIP ABORT] Failed to verify flat after flip close: {e}");
                            return;
                        }
                        _ => {}
                    }
                    // Re-check daily loss circuit breaker after flip close
                    match client.fetch_closed_pnl(200).await.and_then(|rows| {
                        compute_daily_realized_pnl(&rows).map_err(|e| anyhow::anyhow!(e))
                    }) {
                        Ok(dpnl)
                            if effective_max_daily_loss_usd.is_finite()
                                && effective_max_daily_loss_usd > 0.0
                                && dpnl <= -effective_max_daily_loss_usd =>
                        {
                            armed.store(false, Ordering::SeqCst);
                            if let Ok(mut st) = live_state.write() {
                                st.armed = false;
                                st.circuit_breaker_tripped = true;
                                st.daily_realized_pnl = dpnl;
                            }
                            append_audit_event(
                                config_root,
                                "CIRCUIT_BREAKER",
                                serde_json::json!({
                                    "daily_realized_pnl": dpnl,
                                    "max_daily_loss_usd": effective_max_daily_loss_usd,
                                    "max_daily_loss_pct": 20.0,
                                    "action": "DISARMED_AFTER_FLIP_CLOSE"
                                }),
                            );
                            eprintln!("[live_bot FLIP ABORT] Daily loss ${dpnl:.2} breached -${effective_max_daily_loss_usd:.2} after close — DISARMED");
                            return;
                        }
                        Err(e) => {
                            eprintln!("[live_bot FLIP ABORT] Failed to re-check closed_pnl after close: {e}");
                            return;
                        }
                        _ => {}
                    }
                    // Re-fetch post-close wallet balance before sizing STRATEGY_FLIP_OPEN
                    if cli_armed {
                        match client.live_wallet_balance().await {
                            Ok(wb) if wb.is_finite() && wb > 0.0 => {
                                flip_wallet_balance = Some(wb);
                                if let Ok(mut st) = live_state.write() {
                                    st.wallet_balance = Some(wb);
                                }
                            }
                            Ok(_) => {}
                            Err(e) => {
                                eprintln!("[live_bot FLIP] Failed to re-fetch wallet balance after close (using pre-close balance): {e}");
                            }
                        }
                    }
                }
                if should_block_opening_short(want_long, false, &snap) {
                    eprintln!("[live_bot BLOCKED_SHORT_IN_UPTREND] Refused STRATEGY_FLIP_OPEN short in uptrend");
                    append_audit_event(
                        config_root,
                        "BLOCKED_SHORT_IN_UPTREND",
                        serde_json::json!({
                            "reason": "STRATEGY_FLIP_OPEN",
                            "want_qty": want_qty,
                            "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                        }),
                    );
                    return;
                }
                if should_block_opening_long(want_long, false, &snap) {
                    eprintln!("[live_bot BLOCKED_LONG_IN_DOWNTREND] Refused STRATEGY_FLIP_OPEN long in downtrend");
                    append_audit_event(
                        config_root,
                        "BLOCKED_LONG_IN_DOWNTREND",
                        serde_json::json!({
                            "reason": "STRATEGY_FLIP_OPEN",
                            "want_qty": want_qty,
                            "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                        }),
                    );
                    return;
                }
                if should_block_opening_weak_candle(&snap) {
                    eprintln!("[live_bot BLOCKED_WEAK_CANDLE] Refused STRATEGY_FLIP_OPEN on weak candle");
                    append_audit_event(
                        config_root,
                        "BLOCKED_WEAK_CANDLE",
                        serde_json::json!({
                            "reason": "STRATEGY_FLIP_OPEN",
                            "want_qty": want_qty,
                            "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                        }),
                    );
                    return;
                }
                if should_block_opening_climax_exhaustion(&snap) {
                    eprintln!("[live_bot BLOCKED_CLIMAX_EXHAUSTION] Refused STRATEGY_FLIP_OPEN on climax exhaustion candle");
                    append_audit_event(
                        config_root,
                        "BLOCKED_CLIMAX_EXHAUSTION",
                        serde_json::json!({
                            "reason": "STRATEGY_FLIP_OPEN",
                            "want_qty": want_qty,
                            "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                        }),
                    );
                    return;
                }
                if let Some(regime) = should_block_opening_playbook_stand_down(
                    false,
                    &snap,
                    jepa_playbook.as_ref(),
                ) {
                    eprintln!("[live_bot BLOCKED_PLAYBOOK_STAND_DOWN] Refused STRATEGY_FLIP_OPEN in STAND_DOWN regime ({regime})");
                    append_audit_event(
                        config_root,
                        "BLOCKED_PLAYBOOK_STAND_DOWN",
                        serde_json::json!({
                            "reason": "STRATEGY_FLIP_OPEN",
                            "want_qty": want_qty,
                            "jepa_regime": regime,
                        }),
                    );
                    return;
                }
                if let Some(prob) = should_block_opening_fakeout(false, want_long, &snap) {
                    eprintln!("[live_bot BLOCKED_JEPA_FAKEOUT] Refused STRATEGY_FLIP_OPEN (fakeout_prob={prob:.3})");
                    append_audit_event(
                        config_root,
                        "BLOCKED_JEPA_FAKEOUT",
                        serde_json::json!({
                            "reason": "STRATEGY_FLIP_OPEN",
                            "want_qty": want_qty,
                            "want_long": want_long,
                            "fakeout_prob": prob,
                        }),
                    );
                    return;
                }
                let target_qty = compute_live_target_qty(
                    flip_wallet_balance,
                    leverage,
                    ref_price,
                    want_qty,
                );
                if target_qty >= 0.001 {
                    if matches!(
                        execute_or_dry_run_order(
                            config_root,
                            client,
                            armed,
                            cli_armed,
                            live_state,
                            want_long,
                            target_qty,
                            false,
                            "STRATEGY_FLIP_OPEN",
                        )
                        .await,
                        Ok(true)
                    ) {
                        apply_live_protective_stops(
                            config_root,
                            client,
                            armed,
                            cli_armed,
                            live_state,
                            &snap,
                            ref_price,
                            want_long,
                            "STRATEGY_FLIP_OPEN",
                        )
                        .await;
                        let pos_entry_key = snap
                            .positions
                            .get(BYBIT_SYMBOL)
                            .map(|p| p.entry_time.clone())
                            .unwrap_or_default();
                        if let Ok(mut prev) = last_strategy_qty.write() {
                            save_last_strategy_qty(config_root, &pos_entry_key, want_qty);
                            *prev = Some((pos_entry_key, want_qty));
                        }
                    }
                }
            } else {
                // Only adjust same-side size if the strategy's own position qty changed
                // (prevents fee-churning when BTC price drifts across a 0.001 BTC notional-cap boundary)
                let pos_entry_key = snap
                    .positions
                    .get(BYBIT_SYMBOL)
                    .map(|p| p.entry_time.clone())
                    .unwrap_or_default();
                let strat_qty_changed = {
                    let mut seeded = false;
                    let changed = if let Ok(mut prev) = last_strategy_qty.write() {
                        match &*prev {
                            Some((k, q)) => *k != pos_entry_key || (*q - want_qty).abs() >= 1e-6,
                            None => {
                                *prev = Some((pos_entry_key.clone(), want_qty));
                                seeded = true;
                                false
                            }
                        }
                    } else {
                        false
                    };
                    if seeded {
                        append_audit_event(
                            config_root,
                            "SEED_STRATEGY_QTY",
                            serde_json::json!({
                                "entry_time": pos_entry_key,
                                "want_qty": want_qty,
                                "live_qty": live_qty,
                            }),
                        );
                    }
                    changed
                };
                if strat_qty_changed {
                    let full_live_qty = compute_live_target_qty(
                        wallet_balance,
                        leverage,
                        ref_price,
                        want_qty,
                    );
                    let scale = snap
                        .positions
                        .get(BYBIT_SYMBOL)
                        .filter(|p| p.initial_qty.is_finite() && p.initial_qty > 0.0)
                        .map(|p| (p.qty / p.initial_qty).clamp(0.0, 1.0))
                        .unwrap_or(1.0);
                    let want_lots = to_milli_lots(round_btc_qty(full_live_qty * scale));
                    let live_lots = to_milli_lots(live_qty);
                    let delta_lots = want_lots - live_lots;
                    let resize_ok = if delta_lots <= -1 {
                        execute_or_dry_run_order(
                            config_root,
                            client,
                            armed,
                            cli_armed,
                            live_state,
                            !live_is_long,
                            ((-delta_lots) as f64) / 1000.0,
                            true,
                            "STRATEGY_PARTIAL_EXIT",
                        )
                        .await
                        .is_ok()
                    } else if delta_lots >= 1 {
                        if circuit_tripped {
                            append_audit_event(
                                config_root,
                                "BLOCKED_CIRCUIT_BREAKER",
                                serde_json::json!({
                                    "reason": "STRATEGY_SCALE_IN",
                                    "delta_btc": (delta_lots as f64) / 1000.0,
                                }),
                            );
                            false
                        } else if should_block_opening_short(want_long, false, &snap) {
                            eprintln!("[live_bot BLOCKED_SHORT_IN_UPTREND] Refused STRATEGY_SCALE_IN short in uptrend");
                            append_audit_event(
                                config_root,
                                "BLOCKED_SHORT_IN_UPTREND",
                                serde_json::json!({
                                    "reason": "STRATEGY_SCALE_IN",
                                    "delta_btc": (delta_lots as f64) / 1000.0,
                                    "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                                }),
                            );
                            false
                        } else if should_block_opening_long(want_long, false, &snap) {
                            eprintln!("[live_bot BLOCKED_LONG_IN_DOWNTREND] Refused STRATEGY_SCALE_IN long in downtrend");
                            append_audit_event(
                                config_root,
                                "BLOCKED_LONG_IN_DOWNTREND",
                                serde_json::json!({
                                    "reason": "STRATEGY_SCALE_IN",
                                    "delta_btc": (delta_lots as f64) / 1000.0,
                                    "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                                }),
                            );
                            false
                        } else if should_block_opening_weak_candle(&snap) {
                            eprintln!("[live_bot BLOCKED_WEAK_CANDLE] Refused STRATEGY_SCALE_IN on weak candle");
                            append_audit_event(
                                config_root,
                                "BLOCKED_WEAK_CANDLE",
                                serde_json::json!({
                                    "reason": "STRATEGY_SCALE_IN",
                                    "delta_btc": (delta_lots as f64) / 1000.0,
                                    "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                                }),
                            );
                            false
                        } else if should_block_opening_climax_exhaustion(&snap) {
                            eprintln!("[live_bot BLOCKED_CLIMAX_EXHAUSTION] Refused STRATEGY_SCALE_IN on climax exhaustion candle");
                            append_audit_event(
                                config_root,
                                "BLOCKED_CLIMAX_EXHAUSTION",
                                serde_json::json!({
                                    "reason": "STRATEGY_SCALE_IN",
                                    "delta_btc": (delta_lots as f64) / 1000.0,
                                    "jepa_regime": snap.jepa_regime.as_ref().map(|r| r.regime.as_str()),
                                }),
                            );
                            false
                        } else if let Some(regime) = should_block_opening_playbook_stand_down(
                            false,
                            &snap,
                            jepa_playbook.as_ref(),
                        ) {
                            eprintln!("[live_bot BLOCKED_PLAYBOOK_STAND_DOWN] Refused STRATEGY_SCALE_IN in STAND_DOWN regime ({regime})");
                            append_audit_event(
                                config_root,
                                "BLOCKED_PLAYBOOK_STAND_DOWN",
                                serde_json::json!({
                                    "reason": "STRATEGY_SCALE_IN",
                                    "delta_btc": (delta_lots as f64) / 1000.0,
                                    "jepa_regime": regime,
                                }),
                            );
                            false
                        } else if let Some(prob) = should_block_opening_fakeout(false, want_long, &snap) {
                            eprintln!("[live_bot BLOCKED_JEPA_FAKEOUT] Refused STRATEGY_SCALE_IN (fakeout_prob={prob:.3})");
                            append_audit_event(
                                config_root,
                                "BLOCKED_JEPA_FAKEOUT",
                                serde_json::json!({
                                    "reason": "STRATEGY_SCALE_IN",
                                    "delta_btc": (delta_lots as f64) / 1000.0,
                                    "want_long": want_long,
                                    "fakeout_prob": prob,
                                }),
                            );
                            false
                        } else {
                            match execute_or_dry_run_order(
                                config_root,
                                client,
                                armed,
                                cli_armed,
                                live_state,
                                want_long,
                                (delta_lots as f64) / 1000.0,
                                false,
                                "STRATEGY_SCALE_IN",
                            )
                            .await
                            {
                                Ok(executed) => {
                                    if executed {
                                        apply_live_protective_stops(
                                            config_root,
                                            client,
                                            armed,
                                            cli_armed,
                                            live_state,
                                            &snap,
                                            ref_price,
                                            want_long,
                                            "STRATEGY_SCALE_IN",
                                        )
                                        .await;
                                    }
                                    true
                                }
                                Err(_) => false,
                            }
                        }
                    } else {
                        true
                    };
                    if resize_ok {
                        if let Ok(mut prev) = last_strategy_qty.write() {
                            save_last_strategy_qty(config_root, &pos_entry_key, want_qty);
                            *prev = Some((pos_entry_key, want_qty));
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn spawn_web_gui(
    port: u16,
    allow_live_flatten: bool,
    config_root: PathBuf,
    runner: PaperTradingRunner,
    client: Arc<BybitClient>,
    armed: Arc<AtomicBool>,
    live_state: Arc<RwLock<LiveAccountState>>,
    exec_lock: Arc<tokio::sync::Mutex<()>>,
    rt_handle: tokio::runtime::Handle,
) {
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let addr = format!("127.0.0.1:{port}");
        let Ok(listener) = TcpListener::bind(&addr) else {
            eprintln!("live_bot: failed to bind web GUI on http://{addr}");
            return;
        };
        println!("live_bot web GUI listening on http://{addr}");
        let active = Arc::new(AtomicUsize::new(0));
        for stream in listener.incoming().flatten() {
            if active.fetch_add(1, Ordering::Relaxed) >= 32 {
                active.fetch_sub(1, Ordering::Relaxed);
                continue;
            }
            let guard = ActiveGuard(Arc::clone(&active));
            let config_root = config_root.clone();
            let runner = runner.clone();
            let client = Arc::clone(&client);
            let armed = Arc::clone(&armed);
            let live_state = Arc::clone(&live_state);
            let exec_lock = Arc::clone(&exec_lock);
            let rt_handle = rt_handle.clone();
            std::thread::spawn(move || {
                let _guard = guard;
                let mut stream = stream;
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                let mut req_bytes = Vec::with_capacity(2048);
                let mut chunk = [0u8; 1024];
                let mut headers_complete = false;
                let mut oversized = false;
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            req_bytes.extend_from_slice(&chunk[..n]);
                            if req_bytes.windows(4).any(|w| w == b"\r\n\r\n") {
                                headers_complete = true;
                                break;
                            }
                            if req_bytes.len() >= 16_384 {
                                oversized = true;
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                if req_bytes.is_empty() {
                    return;
                }
                let req = String::from_utf8_lossy(&req_bytes);
                let header_block = req.split("\r\n\r\n").next().unwrap_or("");
                let first_line = header_block.lines().next().unwrap_or("");
                let is_post = first_line.starts_with("POST ");
                let expected_origin = format!("http://127.0.0.1:{port}");
                let expected_localhost_origin = format!("http://localhost:{port}");
                let origins: Vec<&str> = header_block
                    .lines()
                    .skip(1)
                    .filter_map(|line| {
                        let lower = line.to_ascii_lowercase();
                        if lower.starts_with("origin:") {
                            Some(line[7..].trim())
                        } else {
                            None
                        }
                    })
                    .collect();
                let origin_ok = !is_post
                    || origins.is_empty()
                    || (origins.len() == 1
                        && (origins[0].eq_ignore_ascii_case(&expected_origin)
                            || origins[0].eq_ignore_ascii_case(&expected_localhost_origin)));

                let (status, ctype, body) = if oversized {
                    (
                        "431 Request Header Fields Too Large",
                        "application/json",
                        r#"{"ok":false,"error":"headers too large"}"#.to_string(),
                    )
                } else if !headers_complete {
                    (
                        "400 Bad Request",
                        "application/json",
                        r#"{"ok":false,"error":"incomplete headers"}"#.to_string(),
                    )
                } else if !origin_ok {
                    (
                        "403 Forbidden",
                        "application/json",
                        r#"{"ok":false,"error":"forbidden origin"}"#.to_string(),
                    )
                } else if first_line.starts_with("POST /api/start ") {
                    runner.start();
                    append_audit_event(&config_root, "CONTROL", serde_json::json!({"action": "start"}));
                    ("200 OK", "application/json", r#"{"ok":true}"#.to_string())
                } else if first_line.starts_with("POST /api/stop ") {
                    runner.stop();
                    append_audit_event(&config_root, "CONTROL", serde_json::json!({"action": "stop"}));
                    ("200 OK", "application/json", r#"{"ok":true}"#.to_string())
                } else if first_line.starts_with("POST /api/disarm ") {
                    armed.store(false, Ordering::SeqCst);
                    if let Ok(mut st) = live_state.write() {
                        st.armed = false;
                    }
                    append_audit_event(&config_root, "CONTROL", serde_json::json!({"action": "disarm"}));
                    ("200 OK", "application/json", r#"{"ok":true,"armed":false}"#.to_string())
                } else if first_line.starts_with("POST /api/reset ") {
                    let mut reset_bal: Option<f64> = None;
                    if let Ok(mut st) = live_state.write() {
                        st.circuit_breaker_tripped = false;
                        st.daily_realized_pnl = 0.0;
                        st.last_error = None;
                        st.orders.clear();
                        st.equity_history.clear();
                        st.closed_pnl.clear();
                        reset_bal = st.wallet_balance.filter(|b| b.is_finite() && *b > 0.0);
                    }
                    if let Some(bal) = reset_bal {
                        runner.reset_balance(bal);
                    }
                    append_audit_event(
                        &config_root,
                        "CONTROL",
                        serde_json::json!({"action": "reset", "reset_balance": reset_bal}),
                    );
                    (
                        "200 OK",
                        "application/json",
                        serde_json::json!({
                            "ok": true,
                            "reset": true,
                            "circuit_breaker_tripped": false,
                            "reset_balance": reset_bal
                        })
                        .to_string(),
                    )
                } else if first_line.starts_with("POST /api/flatten ") {
                    armed.store(false, Ordering::SeqCst);
                    if let Ok(mut st) = live_state.write() {
                        st.armed = false;
                    }
                    runner.stop();
                    let flatten_res: Result<String, String> = rt_handle.block_on(async {
                        let _exec = exec_lock.lock().await;
                        match client.live_btc_position_details().await {
                            Ok(Some((is_long, qty, _))) if round_btc_qty(qty) >= 0.001 => {
                                let rounded = round_btc_qty(qty);
                                let link_id = next_order_link_id("flat");
                                if !allow_live_flatten {
                                    record_order(
                                        &config_root,
                                        &live_state,
                                        LiveOrderRecord {
                                            ts: now_epoch_secs(),
                                            order_link_id: link_id,
                                            side: if !is_long { "Buy" } else { "Sell" }.to_string(),
                                            qty: rounded,
                                            reduce_only: true,
                                            dry_run: true,
                                            status: "DRY_RUN".to_string(),
                                            detail: "EMERGENCY_FLATTEN (disarmed)".to_string(),
                                        },
                                    );
                                    return Ok(format!("Dry-run flatten {:.3} BTC (bot was disarmed)", rounded));
                                }
                                match client
                                    .place_live_market_order(true, !is_long, rounded, true, &link_id)
                                    .await
                                {
                                    Ok(resp) => {
                                        let oid = resp["result"]["orderId"].as_str().unwrap_or("unknown");
                                        record_order(
                                            &config_root,
                                            &live_state,
                                            LiveOrderRecord {
                                                ts: now_epoch_secs(),
                                                order_link_id: link_id,
                                                side: if !is_long { "Buy" } else { "Sell" }.to_string(),
                                                qty: rounded,
                                                reduce_only: true,
                                                dry_run: false,
                                                status: "FILLED".to_string(),
                                                detail: format!("orderId={oid} · EMERGENCY_FLATTEN"),
                                            },
                                        );
                                        if let Ok(mut st) = live_state.write() {
                                            st.position = None;
                                        }
                                        Ok(format!("Flattened {:.3} BTC (orderId={oid})", rounded))
                                    }
                                    Err(e) => {
                                        let msg = format!("Flatten order failed (bot is now DISARMED; check Bybit manually): {e}");
                                        record_order(
                                            &config_root,
                                            &live_state,
                                            LiveOrderRecord {
                                                ts: now_epoch_secs(),
                                                order_link_id: link_id,
                                                side: if !is_long { "Buy" } else { "Sell" }.to_string(),
                                                qty: rounded,
                                                reduce_only: true,
                                                dry_run: false,
                                                status: "ERROR".to_string(),
                                                detail: msg.clone(),
                                            },
                                        );
                                        if let Ok(mut st) = live_state.write() {
                                            st.last_error = Some(msg.clone());
                                        }
                                        Err(msg)
                                    }
                                }
                            }
                            Ok(_) => Ok("Already flat".to_string()),
                            Err(e) => {
                                let msg = format!("Failed to query live position (bot is now DISARMED): {e}");
                                if let Ok(mut st) = live_state.write() {
                                    st.last_error = Some(msg.clone());
                                }
                                Err(msg)
                            }
                        }
                    });
                    match flatten_res {
                        Ok(msg) => (
                            "200 OK",
                            "application/json",
                            serde_json::json!({"ok": true, "message": msg}).to_string(),
                        ),
                        Err(err) => (
                            "502 Bad Gateway",
                            "application/json",
                            serde_json::json!({"ok": false, "error": err}).to_string(),
                        ),
                    }
                } else if first_line.starts_with("GET /api/library ")
                    || first_line.starts_with("GET /api/library?")
                {
                    let db_path = tr_data::runtime_dir().join("bars.sqlite3");
                    match tr_engine::strategy_library::list_strategies(&db_path, None, 100) {
                        Ok(entries) => (
                            "200 OK",
                            "application/json",
                            serde_json::json!({
                                "count": entries.len(),
                                "strategies": entries,
                            })
                            .to_string(),
                        ),
                        Err(err) => (
                            "500 Internal Server Error",
                            "application/json",
                            serde_json::json!({
                                "error": err.to_string(),
                            })
                            .to_string(),
                        ),
                    }
                } else if first_line.starts_with("GET /api/snapshot ")
                    || first_line.starts_with("GET /api/status ")
                {
                    let snap = runner.get_snapshot();
                    let active_strategy = format_active_strategy(&config_root, &snap);
                    let mut v = serde_json::to_value(&snap).unwrap_or_else(|_| serde_json::json!({}));
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert("active_strategy".into(), serde_json::json!(active_strategy));
                        if let Ok(st) = live_state.read() {
                            obj.insert(
                                "live_account".into(),
                                serde_json::to_value(&*st).unwrap_or_else(|_| serde_json::json!({})),
                            );
                        }
                    }
                    (
                        "200 OK",
                        "application/json",
                        serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_string()),
                    )
                } else if first_line.starts_with("GET / ") {
                    ("200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.to_string())
                } else {
                    ("404 Not Found", "application/json", r#"{"ok":false,"error":"not found"}"#.to_string())
                };

                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            });
        }
    });
}

fn summarize_variants(items: &[serde_json::Value]) -> String {
    items
        .iter()
        .map(|v| {
            v.as_object()
                .and_then(|o| o.keys().next().cloned())
                .or_else(|| v.as_str().map(str::to_string))
                .unwrap_or_else(|| "?".into())
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

fn format_alt_params_summary(alt: &serde_json::Value) -> Option<String> {
    let entries = summarize_variants(alt.get("entries")?.as_array()?);
    let exits = summarize_variants(alt.get("exits")?.as_array()?);
    let fast = alt
        .get("safety_ema_fast")
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let slow = alt
        .get("safety_ema_slow")
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    Some(format!(
        "Entries: [{entries}] · Exits: [{exits}] · Safety EMA: {fast}/{slow}"
    ))
}

fn format_active_strategy(config_root: &std::path::Path, snap: &tr_engine::BotSnapshot) -> String {
    let paper_path = config_root
        .join("strategies")
        .join("US-BTCUSDT")
        .join("paper.json");
    let from_paper = std::fs::read_to_string(&paper_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|v| {
            let alt = v.get("alternative_params")?;
            let params: tr_engine::AlternativeGridParams =
                serde_json::from_value(alt.clone()).ok()?;
            params.validate_for_promotion().ok()?;
            format_alt_params_summary(alt)
        });
    if let Some(s) = from_paper {
        return s;
    }
    if let Some(alt_params) = snap.active_paper_alternative_params.as_ref() {
        if let Ok(alt_val) = serde_json::to_value(alt_params) {
            if let Some(s) = format_alt_params_summary(&alt_val) {
                return s;
            }
        }
    }
    "No active alternative_params in paper.json".into()
}

fn main() {
    let cfg = match parse_args() {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(2);
        }
    };

    sync_strategy_from_paper_root(&cfg.config_root);

    let mode_label = if cfg.arm_live {
        "ARMED (Live Bybit v5 Mainnet orders enabled)"
    } else {
        "DISARMED (DRY-RUN — pass --arm-live to place real orders)"
    };
    println!(
        "Starting live_bot | mode={} | max_daily_loss=${:.2} | port={}",
        mode_label, cfg.max_daily_loss_usd, cfg.port
    );

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build tokio runtime");

    let client = Arc::new(BybitClient::new());
    let armed = Arc::new(AtomicBool::new(cfg.arm_live));
    let mut initial_state = LiveAccountState::new(cfg.arm_live, cfg.max_daily_loss_usd);
    initial_state.orders = load_recent_orders_from_audit(&cfg.config_root);
    initial_state.equity_history = load_recent_equity_from_audit(&cfg.config_root);
    let live_state = Arc::new(RwLock::new(initial_state));
    append_audit_event(
        &cfg.config_root,
        "STARTUP",
        serde_json::json!({
            "armed": cfg.arm_live,
            "max_daily_loss_usd": cfg.max_daily_loss_usd,
            "port": cfg.port,
            "audit_log": audit_log_path(&cfg.config_root).display().to_string()
        }),
    );
    let exec_lock = Arc::new(tokio::sync::Mutex::new(()));
    let last_strategy_qty: Arc<RwLock<Option<(String, f64)>>> =
        Arc::new(RwLock::new(load_last_strategy_qty(&cfg.config_root)));

    let runner = PaperTradingRunner::spawn(cfg.config_root.clone(), cfg.tick_secs);

    if cfg.once {
        runner.force_tick();
        for _ in 0..20 {
            if runner.get_snapshot().tick_count > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        rt.block_on(sync_and_reconcile_once(
            &cfg.config_root,
            &client,
            &runner,
            &armed,
            cfg.arm_live,
            &live_state,
            &exec_lock,
            &last_strategy_qty,
            cfg.tick_secs,
            cfg.max_daily_loss_usd,
        ));
        if let Ok(st) = live_state.read() {
            println!(
                "live_bot --once: wallet={:?} pos={:?} daily_pnl={:.2} armed={} err={:?}",
                st.wallet_balance, st.position, st.daily_realized_pnl, st.armed, st.last_error
            );
        }
        let _ = runner.shutdown();
        return;
    }

    spawn_web_gui(
        cfg.port,
        cfg.arm_live,
        cfg.config_root.clone(),
        runner.clone(),
        Arc::clone(&client),
        Arc::clone(&armed),
        Arc::clone(&live_state),
        Arc::clone(&exec_lock),
        rt.handle().clone(),
    );

    rt.block_on(async {
        let mut interrupt =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).ok();
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        let mut last_seen_desired: Option<(bool, i64)> = None;
        let mut last_full_sync = tokio::time::Instant::now();
        let mut first_run = true;
        loop {
            let current_desired = desired_position_from_snapshot(&runner.get_snapshot())
                .ok()
                .flatten()
                .map(|(is_long, qty, _)| (is_long, to_milli_lots(qty)));
            let desired_changed = current_desired != last_seen_desired;
            let full_sync_due =
                first_run || last_full_sync.elapsed() >= Duration::from_secs(cfg.tick_secs);

            if desired_changed || full_sync_due {
                sync_strategy_from_paper_root(&cfg.config_root);
                sync_and_reconcile_once(
                    &cfg.config_root,
                    &client,
                    &runner,
                    &armed,
                    cfg.arm_live,
                    &live_state,
                    &exec_lock,
                    &last_strategy_qty,
                    cfg.tick_secs,
                    cfg.max_daily_loss_usd,
                )
                .await;
                let had_sync_error = live_state
                    .read()
                    .map(|st| st.last_error.is_some())
                    .unwrap_or(false);
                if !had_sync_error {
                    last_seen_desired = desired_position_from_snapshot(&runner.get_snapshot())
                        .ok()
                        .flatten()
                        .map(|(is_long, qty, _)| (is_long, to_milli_lots(qty)));
                }
                if full_sync_due {
                    last_full_sync = tokio::time::Instant::now();
                    first_run = false;
                }
            }

            tokio::select! {
                _ = async {
                    if let Some(sig) = interrupt.as_mut() {
                        sig.recv().await;
                    } else {
                        let _ = tokio::signal::ctrl_c().await;
                    }
                } => {
                    println!("shutdown requested (SIGINT); stopping live bot");
                    if !runner.shutdown() {
                        eprintln!("warning: paper runner shutdown was not acknowledged");
                    }
                    break;
                }
                _ = async {
                    if let Some(sig) = terminate.as_mut() {
                        sig.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    println!("termination requested (SIGTERM); stopping live bot");
                    if !runner.shutdown() {
                        eprintln!("warning: paper runner shutdown was not acknowledged");
                    }
                    break;
                }
                _ = tokio::time::sleep(Duration::from_secs(2)) => {}
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use tr_engine::model::{PaperPosition, StrategyParams, TradeDirection, TradeStrategySnapshot};

    fn make_snapshot_with_position(direction: TradeDirection, qty: f64) -> tr_engine::BotSnapshot {
        let tmp = std::env::temp_dir().join(format!(
            "live-bot-test-{}-{:?}",
            std::process::id(),
            direction
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let bot = tr_engine::PaperTradingBot::new(tmp.clone());
        let mut snap = tr_engine::BotSnapshot::from_bot(&bot, 1, 1);
        let _ = std::fs::remove_dir_all(&tmp);
        snap.mark_price = Some(70_000.0);
        let mut params = StrategyParams::default();
        params.direction = direction;
        snap.positions.insert(
            BYBIT_SYMBOL.to_string(),
            PaperPosition {
                symbol: BYBIT_SYMBOL.to_string(),
                qty,
                initial_qty: qty,
                entry_price: 70_000.0,
                entry_fee: 0.0,
                peak_price: 70_000.0,
                trailing_armed: false,
                trailing_stop_price: None,
                entry_time: "2026-01-01T00:00:00Z".to_string(),
                strategy_snapshot: Some(TradeStrategySnapshot {
                    symbol: BYBIT_SYMBOL.to_string(),
                    interval: 35,
                    params,
                    target_cap_pct: 2.0,
                    stop_cap_pct: 1.0,
                    signal_time: None,
                }),
                exit_stage: 0,
                last_exit_bar_time: None,
                realized_gross_pnl: 0.0,
                realized_costs: 0.0,
                applied_funding_ts: Vec::new(),
                funding_pnl: 0.0,
            },
        );
        snap
    }

    #[test]
    fn desired_position_accepts_long_and_short_under_combined_strategy_and_rejects_combined() {
        let long_snap = make_snapshot_with_position(TradeDirection::Long, 0.05);
        let long_res = desired_position_from_snapshot(&long_snap).expect("LONG should be accepted");
        assert_eq!(long_res, Some((true, 0.05, 70_000.0)));

        let short_snap = make_snapshot_with_position(TradeDirection::Short, 0.04);
        let short_res =
            desired_position_from_snapshot(&short_snap).expect("SHORT should be accepted");
        assert_eq!(short_res, Some((false, 0.04, 70_000.0)));

        let combined_snap = make_snapshot_with_position(TradeDirection::Combined, 0.03);
        let err = desired_position_from_snapshot(&combined_snap)
            .expect_err("Combined position direction must be rejected");
        assert!(err.contains("unrecognized strategy direction"));
    }

    #[test]
    fn live_bot_blocks_opening_short_in_uptrend_but_allows_long_downtrend_and_closes() {
        // 1. EMA uptrend blocks opening short, allows long, allows reduce-only close
        let mut up_snap = make_snapshot_with_position(TradeDirection::Short, 0.01);
        up_snap.chart_candles.push(tr_engine::runner::ChartCandle {
            ts: 1_700_000_000,
            open: 70_000.0,
            high: 70_500.0,
            low: 69_900.0,
            close: 70_400.0,
            ema_fast: Some(70_200.0),
            ema_slow: Some(69_800.0),
        });
        assert!(should_block_opening_short(false, false, &up_snap)); // opening SHORT blocked
        assert!(!should_block_opening_short(true, false, &up_snap)); // opening LONG allowed
        assert!(!should_block_opening_short(false, true, &up_snap)); // reduce-only Sell allowed
        assert!(!should_block_opening_short(true, true, &up_snap)); // reduce-only Buy (close short) allowed

        // 2. JEPA Trending-Up / Bullish regime blocks opening short even without EMA uptrend
        let mut jepa_snap = make_snapshot_with_position(TradeDirection::Short, 0.01);
        jepa_snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            regime: "Trending-Up".to_string(),
            anomaly_alert: false,
            prediction_error: 0.1,
            ..Default::default()
        });
        assert!(should_block_opening_short(false, false, &jepa_snap));
        assert!(!should_block_opening_short(true, false, &jepa_snap));
        assert!(!should_block_opening_short(true, true, &jepa_snap));

        // 3. Downtrend allows opening short
        let mut down_snap = make_snapshot_with_position(TradeDirection::Short, 0.01);
        down_snap.chart_candles.push(tr_engine::runner::ChartCandle {
            ts: 1_700_000_000,
            open: 70_000.0,
            high: 70_100.0,
            low: 69_400.0,
            close: 69_500.0,
            ema_fast: Some(69_700.0),
            ema_slow: Some(70_100.0),
        });
        down_snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            regime: "Trending-Down".to_string(),
            anomaly_alert: false,
            prediction_error: 0.1,
            ..Default::default()
        });
        assert!(!should_block_opening_short(false, false, &down_snap));
    }

    #[test]
    fn live_bot_blocks_opening_long_in_downtrend_but_allows_short_uptrend_and_closes() {
        // 1. EMA downtrend blocks opening long, allows short, allows reduce-only close
        let mut down_snap = make_snapshot_with_position(TradeDirection::Long, 0.01);
        down_snap.chart_candles.push(tr_engine::runner::ChartCandle {
            ts: 1_700_000_000,
            open: 70_000.0,
            high: 70_100.0,
            low: 69_400.0,
            close: 69_500.0,
            ema_fast: Some(69_700.0),
            ema_slow: Some(70_100.0),
        });
        assert!(should_block_opening_long(true, false, &down_snap)); // opening LONG blocked
        assert!(!should_block_opening_long(false, false, &down_snap)); // opening SHORT allowed
        assert!(!should_block_opening_long(true, true, &down_snap)); // reduce-only Buy allowed
        assert!(!should_block_opening_long(false, true, &down_snap)); // reduce-only Sell (close long) allowed

        // 2. JEPA Trending-Down / Bearish regime blocks opening long even without EMA downtrend
        let mut jepa_snap = make_snapshot_with_position(TradeDirection::Long, 0.01);
        jepa_snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            regime: "Trending-Down".to_string(),
            anomaly_alert: false,
            prediction_error: 0.1,
            ..Default::default()
        });
        assert!(should_block_opening_long(true, false, &jepa_snap));
        assert!(!should_block_opening_long(false, false, &jepa_snap));
        assert!(!should_block_opening_long(false, true, &jepa_snap));

        // 3. Uptrend allows opening long
        let mut up_snap = make_snapshot_with_position(TradeDirection::Long, 0.01);
        up_snap.chart_candles.push(tr_engine::runner::ChartCandle {
            ts: 1_700_000_000,
            open: 70_000.0,
            high: 70_500.0,
            low: 69_900.0,
            close: 70_400.0,
            ema_fast: Some(70_200.0),
            ema_slow: Some(69_800.0),
        });
        up_snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            regime: "Trending-Up".to_string(),
            anomaly_alert: false,
            prediction_error: 0.1,
            ..Default::default()
        });
        assert!(!should_block_opening_long(true, false, &up_snap));
    }

    #[test]
    fn live_bot_blocks_opening_on_weak_candle() {
        let mut snap = make_snapshot_with_position(TradeDirection::Long, 0.01);

        // None -> allowed
        snap.jepa_regime = None;
        assert!(!should_block_opening_weak_candle(&snap));

        // weak_candle == false -> allowed
        snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            weak_candle: false,
            ..Default::default()
        });
        assert!(!should_block_opening_weak_candle(&snap));

        // weak_candle == true -> blocked
        snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            weak_candle: true,
            ..Default::default()
        });
        assert!(should_block_opening_weak_candle(&snap));
    }

    #[test]
    fn live_bot_blocks_opening_on_climax_exhaustion() {
        let mut snap = make_snapshot_with_position(TradeDirection::Long, 0.01);

        // None -> allowed
        snap.jepa_regime = None;
        assert!(!should_block_opening_climax_exhaustion(&snap));

        // climax_exhaustion == false -> allowed
        snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            climax_exhaustion: false,
            ..Default::default()
        });
        assert!(!should_block_opening_climax_exhaustion(&snap));

        // climax_exhaustion == true -> blocked
        snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            climax_exhaustion: true,
            ..Default::default()
        });
        assert!(should_block_opening_climax_exhaustion(&snap));
    }

    #[test]
    fn live_bot_playbook_stand_down_blocks_opening_but_allows_reduce_only() {
        let mut snap = make_snapshot_with_position(TradeDirection::Long, 0.01);
        snap.active_interval = 30;
        snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            regime: "High-Vol Chop".to_string(),
            ..Default::default()
        });

        let stand_down_entry = tr_engine::jepa_playbook::RegimePlaybookEntry {
            regime: "high_vol_chop".to_string(),
            dynamics: Default::default(),
            specialist: None,
            recommended_action: "STAND_DOWN".to_string(),
            best_params: None,
        };

        let matching_playbook = tr_engine::jepa_playbook::JepaRegimePlaybook {
            interval_minutes: 30,
            regimes: vec![stand_down_entry.clone()],
            ..Default::default()
        };
        // Opening order in STAND_DOWN regime is blocked
        assert_eq!(
            should_block_opening_playbook_stand_down(false, &snap, Some(&matching_playbook)),
            Some("High-Vol Chop".to_string())
        );
        // Reduce-only exit in STAND_DOWN regime is ALWAYS allowed
        assert_eq!(
            should_block_opening_playbook_stand_down(true, &snap, Some(&matching_playbook)),
            None
        );

        // Mismatched interval playbook (e.g. 5m playbook vs 30m bot) does NOT block
        let mismatched_playbook = tr_engine::jepa_playbook::JepaRegimePlaybook {
            interval_minutes: 5,
            regimes: vec![stand_down_entry.clone()],
            ..Default::default()
        };
        assert_eq!(
            should_block_opening_playbook_stand_down(false, &snap, Some(&mismatched_playbook)),
            None
        );

        // Wildcard interval_minutes == 0 applies to any bot interval
        let wildcard_playbook = tr_engine::jepa_playbook::JepaRegimePlaybook {
            interval_minutes: 0,
            regimes: vec![stand_down_entry.clone()],
            ..Default::default()
        };
        assert_eq!(
            should_block_opening_playbook_stand_down(false, &snap, Some(&wildcard_playbook)),
            Some("High-Vol Chop".to_string())
        );
        assert_eq!(
            should_block_opening_playbook_stand_down(true, &snap, Some(&wildcard_playbook)),
            None
        );

        // Complementary specialist covering this STAND_DOWN regime exempts it from blocking
        let comp_covering_playbook = tr_engine::jepa_playbook::JepaRegimePlaybook {
            interval_minutes: 30,
            regimes: vec![stand_down_entry.clone()],
            complementary_specialist: Some(tr_engine::jepa_playbook::ComplementarySpecialist {
                candidate_id: "comp_1".to_string(),
                target_regimes: vec!["high_vol_chop".to_string()],
                long_params: Default::default(),
                short_params: Default::default(),
                incremental_net_pnl: 100.0,
                trade_count: 10,
                win_rate: 0.6,
                profit_factor: 1.5,
                covered_windows: 2,
            }),
            ..Default::default()
        };
        assert_eq!(
            should_block_opening_playbook_stand_down(false, &snap, Some(&comp_covering_playbook)),
            None
        );

        // Complementary specialist covering a DIFFERENT regime does NOT exempt this STAND_DOWN regime
        let comp_other_playbook = tr_engine::jepa_playbook::JepaRegimePlaybook {
            interval_minutes: 30,
            regimes: vec![stand_down_entry],
            complementary_specialist: Some(tr_engine::jepa_playbook::ComplementarySpecialist {
                candidate_id: "comp_2".to_string(),
                target_regimes: vec!["mean_reverting".to_string()],
                long_params: Default::default(),
                short_params: Default::default(),
                incremental_net_pnl: 100.0,
                trade_count: 10,
                win_rate: 0.6,
                profit_factor: 1.5,
                covered_windows: 2,
            }),
            ..Default::default()
        };
        assert_eq!(
            should_block_opening_playbook_stand_down(false, &snap, Some(&comp_other_playbook)),
            Some("High-Vol Chop".to_string())
        );
    }

    #[test]
    fn live_bot_fakeout_gate_blocks_only_matching_opening_direction() {
        let mut snap = make_snapshot_with_position(TradeDirection::Long, 0.01);
        snap.jepa_regime = Some(tr_engine::jepa_regime::JepaRegimeSnapshot {
            fakeout_prob_long: 0.88,
            fakeout_prob_short: 0.22,
            fakeout_veto_long: true,
            fakeout_veto_short: false,
            ..Default::default()
        });
        assert_eq!(should_block_opening_fakeout(false, true, &snap), Some(0.88));
        assert_eq!(should_block_opening_fakeout(false, false, &snap), None);
        assert_eq!(should_block_opening_fakeout(true, true, &snap), None);
    }

    #[test]
    fn live_bot_dynamic_daily_loss_and_95pct_sizing_edge_cases() {
        // Default 0.0 uses 20% of wallet balance; missing/invalid wallet fails closed (0.0)
        assert!((resolve_effective_max_daily_loss_usd(0.0, Some(1000.0)) - 200.0).abs() < 1e-9);
        assert_eq!(resolve_effective_max_daily_loss_usd(0.0, None), 0.0);
        assert_eq!(resolve_effective_max_daily_loss_usd(0.0, Some(f64::NAN)), 0.0);
        // Explicit positive override is respected
        assert!((resolve_effective_max_daily_loss_usd(50.0, Some(1000.0)) - 50.0).abs() < 1e-9);

        // 95% wallet allocation * leverage / ref_price, rounded down to 0.001 BTC
        let qty = compute_live_target_qty(Some(1000.0), Some(10.0), 100_000.0, 0.01);
        assert!((qty - 0.095).abs() < 1e-9);
        // Invalid ref_price returns 0.0
        assert_eq!(compute_live_target_qty(Some(1000.0), Some(10.0), 0.0, 0.01), 0.0);
        assert_eq!(compute_live_target_qty(Some(1000.0), Some(10.0), f64::NAN, 0.01), 0.0);
    }

    #[test]
    fn reduce_only_exits_permitted_when_cli_armed_and_disarmed_but_blocked_when_not_cli_armed() {
        // Started with --arm-live, currently armed: both opening and reduce-only execute live
        assert!(should_execute_live_order(true, true, false));
        assert!(should_execute_live_order(true, true, true));

        // Started with --arm-live, later disarmed (/api/disarm or circuit breaker):
        // reduce-only exits MUST still execute live; opening orders stay DRY_RUN
        assert!(should_execute_live_order(true, false, true));
        assert!(!should_execute_live_order(true, false, false));

        // Started in pure dry-run mode (!cli_armed): ALL orders stay DRY_RUN
        assert!(!should_execute_live_order(false, false, true));
        assert!(!should_execute_live_order(false, false, false));
        assert!(!should_execute_live_order(false, true, true));
        assert!(!should_execute_live_order(false, true, false));
    }
}
