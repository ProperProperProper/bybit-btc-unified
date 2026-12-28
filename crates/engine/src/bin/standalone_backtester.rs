//! Standalone offline backtester portal. It never starts or controls paper_bot.
use anyhow::{Context, Result, anyhow};
use serde::Serialize;
use std::{
    env,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tr_data::BarCache;
use tr_engine::randomized_research::RandomizedResearchBounds;
use tr_engine::staged_research::{
    ResearchStageKind, StagedResearchConfig, StagedResearchReport,
    run_staged_research_with_seed_winner_progress_in_dir_for_interval,
};

#[derive(Clone, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum RunState {
    Idle,
    Running {
        stage: String,
        completed: usize,
        total: usize,
    },
    Complete {
        run_id: String,
    },
    Failed {
        error: String,
    },
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
struct TimeframeComparisonEntry {
    interval_minutes: usize,
    win_rate: f64,
    total_return_pct: f64,
    max_drawdown: f64,
    risk_adjusted_score: f64,
    trades: usize,
    selected: bool,
}

#[derive(Clone)]
struct AppState {
    state: RunState,
    report: Option<StagedResearchReport>,
    candles: Vec<tr_core::Bar>,
    jepa_analysis: Option<tr_engine::JepaAnalysisReport>,
    jepa_playbook: Option<tr_engine::JepaRegimePlaybook>,
    timeframe_comparison: Vec<TimeframeComparisonEntry>,
    strategy_bag_count: usize,
    next_run_at: Option<Instant>,
}

fn strategy_bag_path(db: &std::path::Path) -> PathBuf {
    db.parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("learned_strategies.json")
}

#[derive(Serialize)]
struct ChartCandle {
    ts: i64,
    o: f64,
    h: f64,
    l: f64,
    c: f64,
    v: f64,
    ema_fast: f64,
    ema_slow: f64,
}

#[derive(Serialize)]
struct ChartPayload {
    fast_period: usize,
    slow_period: usize,
    total_candles: usize,
    winning_candidate_id: Option<String>,
    candles: Vec<ChartCandle>,
}

fn compute_ema(closes: &[f64], period: usize) -> Vec<f64> {
    if closes.is_empty() {
        return Vec::new();
    }
    let p = period.max(1);
    let alpha = 2.0 / (p as f64 + 1.0);
    let mut out = Vec::with_capacity(closes.len());
    let mut ema = closes[0];
    out.push(ema);
    for &c in &closes[1..] {
        ema = alpha * c + (1.0 - alpha) * ema;
        out.push(ema);
    }
    out
}

fn winning_ema_periods(report: &StagedResearchReport) -> (usize, usize) {
    if let Some(cls) = report.combined_long_short.as_ref() {
        return (
            cls.long_params.safety_ema_fast,
            cls.long_params.safety_ema_slow,
        );
    }
    (12, 26)
}

fn reply<T: Serialize>(mut stream: TcpStream, status: &str, value: &T) -> Result<()> {
    let body = serde_json::to_string(value)?;
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    Ok(())
}
fn html(mut stream: TcpStream, status: &str, body: &str) -> Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    Ok(())
}
#[derive(serde::Serialize, serde::Deserialize)]
struct PersistedBacktestState {
    report: StagedResearchReport,
    jepa_analysis: Option<tr_engine::JepaAnalysisReport>,
    #[serde(default)]
    timeframe_comparison: Vec<TimeframeComparisonEntry>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct BacktestHistoryEntry {
    ts: i64,
    run_id: String,
    winning_candidate_id: String,
    total_return_pct: f64,
    max_drawdown: f64,
    win_rate: f64,
    trades: usize,
}

fn persisted_report_path() -> PathBuf {
    PathBuf::from("config").join("latest_backtest_report.json")
}

fn history_log_path() -> PathBuf {
    PathBuf::from("config").join("backtest_history.jsonl")
}

fn append_history_entry(report: &StagedResearchReport) {
    let Some(cls) = report.combined_long_short.as_ref() else {
        return;
    };
    let entry = BacktestHistoryEntry {
        ts: chrono::Utc::now().timestamp(),
        run_id: report.run_id.clone(),
        winning_candidate_id: format!(
            "combined:{}+{}",
            cls.best_long_candidate_id, cls.best_short_candidate_id
        ),
        total_return_pct: cls.result.total_return_pct,
        max_drawdown: cls.result.max_drawdown,
        win_rate: cls.result.win_rate,
        trades: cls.result.trades.len(),
    };
    let path = history_log_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(line) = serde_json::to_string(&entry)
        && let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    {
        if let Err(e) = writeln!(f, "{line}") {
            eprintln!("warning: failed to append history: {e}");
        }
    }
}

fn load_history_entries(limit: usize) -> Vec<BacktestHistoryEntry> {
    let Ok(raw) = std::fs::read_to_string(history_log_path()) else {
        return Vec::new();
    };
    let mut entries: Vec<BacktestHistoryEntry> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<BacktestHistoryEntry>(l).ok())
        .collect();
    if entries.len() > limit {
        entries.drain(0..entries.len() - limit);
    }
    entries.reverse();
    entries
}

fn save_persisted_state(
    report: &StagedResearchReport,
    jepa_analysis: &Option<tr_engine::JepaAnalysisReport>,
    timeframe_comparison: &[TimeframeComparisonEntry],
) {
    let path = persisted_report_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let payload = PersistedBacktestState {
        report: report.clone(),
        jepa_analysis: jepa_analysis.clone(),
        timeframe_comparison: timeframe_comparison.to_vec(),
    };
    if let Ok(json) = serde_json::to_string(&payload) {
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        if let Err(e) = std::fs::write(&tmp, &json).and_then(|_| std::fs::rename(&tmp, &path)) {
            let _ = std::fs::remove_file(&tmp);
            eprintln!("warning: failed to persist backtest state: {e}");
        }
    }
}

fn load_persisted_state() -> Option<PersistedBacktestState> {
    let raw = std::fs::read_to_string(persisted_report_path()).ok()?;
    serde_json::from_str(&raw).ok()
}

fn timeframe_from_interval_minutes(interval_minutes: usize) -> tr_core::Timeframe {
    match interval_minutes {
        5 => tr_core::Timeframe::M5,
        15 => tr_core::Timeframe::M15,
        _ => tr_core::Timeframe::M30,
    }
}

fn score_combined_result(
    res: &tr_engine::BacktestResult,
    candles: &[tr_core::Bar],
    warmup_start: usize,
) -> Option<(f64, f64, f64, f64, f64, usize)> {
    let trade_count = res.total_trades.max(res.trades.len());
    if trade_count < tr_engine::MIN_BACKTEST_TRADES || !tr_engine::is_promotion_eligible(res) {
        return None;
    }
    if !res.win_rate.is_finite() || !res.total_return_pct.is_finite() {
        return None;
    }
    let win_rate = res.win_rate;
    let total_return_pct = res.total_return_pct;
    let max_drawdown = if res.max_drawdown.is_finite() {
        res.max_drawdown
    } else {
        100.0
    };
    let risk_adjusted = total_return_pct / max_drawdown.max(5.0);
    if !risk_adjusted.is_finite() {
        return None;
    }
    // Regime-coverage multiplier from causal JEPA tags over the scored window.
    // Rewards strategies that trade and profit across as many observed JEPA
    // regimes as possible rather than single-regime flukes.
    let regime_mult = if !candles.is_empty() && !res.trades.is_empty() {
        let tags = tr_engine::jepa_analyzer::tag_candles_jepa(candles);
        let warmup = warmup_start.min(tags.len());
        let mut observed = std::collections::HashSet::new();
        let mut ts_to_regime = std::collections::HashMap::with_capacity(tags.len());
        for (idx, tag) in tags.iter().enumerate() {
            ts_to_regime.insert(tag.ts, tag.regime);
            if idx >= warmup {
                observed.insert(tag.regime);
            }
        }
        let observed_count = observed.len();
        if observed_count > 0 {
            let mut pnl_by_regime: std::collections::HashMap<
                tr_engine::jepa_analyzer::JepaRegime,
                f64,
            > = std::collections::HashMap::new();
            for trade in &res.trades {
                if let Ok(et) = trade.entry_time.parse::<i64>()
                    && let Some(&reg) = ts_to_regime.get(&et)
                {
                    *pnl_by_regime.entry(reg).or_insert(0.0) += trade.net_pnl;
                }
            }
            let traded_ratio = (pnl_by_regime.len() as f64 / observed_count as f64).clamp(0.0, 1.0);
            let prof_ratio = (pnl_by_regime.values().filter(|&&p| p > 0.0).count() as f64
                / observed_count as f64)
                .clamp(0.0, 1.0);
            0.35 + 0.65 * traded_ratio + 0.50 * prof_ratio
        } else {
            1.0
        }
    } else {
        1.0
    };

    // Institutional composite score:
    //   Log-Calmar (Kelly log-wealth growth / max(DD, 5%))
    //   * Wilson lower-bound win rate (z = 1.0, penalizes tiny-sample 100% flukes)
    //   * Bayesian sample-size shrinkage n / (n + 10)
    //   * JEPA regime coverage multiplier
    let n = trade_count as f64;
    let p = (win_rate / 100.0).clamp(0.0, 1.0);
    let z = 1.0_f64;
    let denom = 1.0 + (z * z) / n;
    let center = p + (z * z) / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + (z * z) / (4.0 * n)) / n).sqrt();
    let wilson_wr = ((center - margin) / denom).clamp(0.0, 1.0);
    let bayesian_conf = n / (n + 10.0);
    let dd_frac = (max_drawdown / 100.0).max(0.05);
    let ret_frac = total_return_pct / 100.0;
    let composite = if ret_frac > 0.0 {
        let log_calmar = (1.0 + ret_frac).ln() / dd_frac;
        log_calmar * wilson_wr * bayesian_conf * regime_mult
    } else {
        risk_adjusted
    };
    Some((
        composite,
        win_rate,
        risk_adjusted,
        total_return_pct,
        max_drawdown,
        trade_count,
    ))
}

fn score_combined_report(
    report: &StagedResearchReport,
    candles: &[tr_core::Bar],
) -> Option<(f64, f64, f64, f64, f64, usize)> {
    let cls = report.combined_long_short.as_ref()?;
    score_combined_result(&cls.result, candles, report.config.warmup_start)
}

fn has_both_long_and_short_legs(res: &tr_engine::BacktestResult) -> bool {
    let mut has_long = false;
    let mut has_short = false;
    for t in &res.trades {
        if let Some(snap) = t.strategy_snapshot.as_ref() {
            match snap.params.direction {
                tr_engine::TradeDirection::Long => has_long = true,
                tr_engine::TradeDirection::Short => has_short = true,
                tr_engine::TradeDirection::Combined => {}
            }
        }
        if has_long && has_short {
            return true;
        }
    }
    false
}

/// Computes unified `(net_pnl, profit_factor, win_rate, max_drawdown_pct, trade_count, score)`
/// for both newly discovered and refreshed archived `strategy_library` entries.
fn compute_strategy_library_metrics(
    res: &tr_engine::BacktestResult,
) -> (f64, f64, f64, f64, usize, f64) {
    let net_pnl: f64 = res.trades.iter().map(|t| t.net_pnl).sum();
    let gross_profit: f64 = res
        .trades
        .iter()
        .filter(|t| t.net_pnl > 0.0)
        .map(|t| t.net_pnl)
        .sum();
    let gross_loss: f64 = res
        .trades
        .iter()
        .filter(|t| t.net_pnl < 0.0)
        .map(|t| t.net_pnl.abs())
        .sum();
    let profit_factor = if gross_loss > 1e-9 {
        gross_profit / gross_loss
    } else if gross_profit > 0.0 {
        99.0
    } else {
        0.0
    };
    let win_rate = if res.win_rate.is_finite() {
        res.win_rate
    } else {
        0.0
    };
    let max_dd = if res.max_drawdown.is_finite() {
        res.max_drawdown
    } else {
        100.0
    };
    let trade_count = res.total_trades.max(res.trades.len());
    let n_f = trade_count as f64;
    let score = if tr_engine::is_promotion_eligible(res)
        && res.total_return_pct.is_finite()
        && res.win_rate.is_finite()
    {
        let dd = max_dd.max(5.0);
        (res.total_return_pct / dd) * (n_f / (n_f + 10.0)) * (win_rate / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (net_pnl, profit_factor, win_rate, max_dd, trade_count, score)
}

type LibraryCandidate = (
    String,
    tr_engine::AlternativeGridParams,
    tr_engine::AlternativeGridParams,
    Vec<tr_engine::Trade>,
);

/// Number of top eligible archived combined strategies per timeframe to mutate & optimize
/// via `optimize_combined_strategy` (`fine_tune_combined_winner` + `micro_mutate_params`).
const TOP_ARCHIVED_TO_OPTIMIZE: usize = 5;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Loads the highest-scoring archived combined strategy's LONG params for `interval_minutes`
/// to seed staged research with proven winners from `strategy_library`.
fn load_best_archived_seed_for_interval(
    db: &Path,
    interval_minutes: usize,
) -> Option<tr_engine::AlternativeGridParams> {
    let entries =
        tr_engine::strategy_library::list_strategies_for_interval(db, interval_minutes as u32, 50)
            .ok()?;
    for entry in entries {
        if !entry.direction.eq_ignore_ascii_case("combined")
            || entry.interval_minutes as usize != interval_minutes
            || entry.score <= 0.0
        {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&entry.params_json) else {
            continue;
        };
        let Ok(mut long_p) = serde_json::from_value::<tr_engine::AlternativeGridParams>(
            val.get("long_params").cloned().unwrap_or_default(),
        ) else {
            continue;
        };
        long_p.direction = tr_engine::TradeDirection::Combined;
        if long_p.validate_for_promotion().is_ok() {
            return Some(long_p);
        }
    }
    None
}

/// Retests up to `MAX_STRATEGY_LIBRARY_ENTRIES` (10,000) archived `combined` strategies for
/// `interval_minutes` on the latest scored candle window, refreshes their SQLite metrics/scores,
/// mutates & optimizes the top archived winners via `optimize_combined_strategy`, and lets any
/// eligible combined LONG+SHORT archived or evolved strategy compete with `report.combined_long_short`.
fn retest_and_compete_archived_strategies(
    db: &Path,
    interval_minutes: usize,
    candles: &[tr_core::Bar],
    report: &mut StagedResearchReport,
) -> Vec<LibraryCandidate> {
    let mut library_candidates = Vec::new();
    let Ok(entries) = tr_engine::strategy_library::list_strategies_for_interval(
        db,
        interval_minutes as u32,
        tr_engine::MAX_STRATEGY_LIBRARY_ENTRIES,
    ) else {
        return library_candidates;
    };
    let score_start = report.config.warmup_start.min(candles.len());
    let score_end = candles.len();
    let mut best_score = score_combined_report(report, candles).map(|m| m.0);
    let mut refreshed_entries: Vec<tr_engine::StrategyLibraryEntry> = Vec::new();
    let mut optimization_pool: Vec<(
        f64,
        f64,
        tr_engine::StrategyLibraryEntry,
        tr_engine::AlternativeGridParams,
        tr_engine::AlternativeGridParams,
        f64,
        f64,
        tr_engine::BacktestResult,
    )> = Vec::new();

    for entry in entries {
        if !entry.direction.eq_ignore_ascii_case("combined")
            || entry.interval_minutes as usize != interval_minutes
        {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&entry.params_json) else {
            continue;
        };
        let (Ok(mut long_p), Ok(mut short_p)) = (
            serde_json::from_value::<tr_engine::AlternativeGridParams>(
                val.get("long_params").cloned().unwrap_or_default(),
            ),
            serde_json::from_value::<tr_engine::AlternativeGridParams>(
                val.get("short_params").cloned().unwrap_or_default(),
            ),
        ) else {
            continue;
        };
        long_p.direction = tr_engine::TradeDirection::Combined;
        short_p.direction = tr_engine::TradeDirection::Combined;
        if long_p.validate_for_promotion().is_err() || short_p.validate_for_promotion().is_err() {
            continue;
        }
        long_p.direction = tr_engine::TradeDirection::Long;
        short_p.direction = tr_engine::TradeDirection::Short;
        let long_allocation = val
            .get("long_allocation")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
            .unwrap_or_else(|| long_p.allocation.unwrap_or(0.95));
        let short_allocation = val
            .get("short_allocation")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
            .unwrap_or_else(|| short_p.allocation.unwrap_or(0.95));
        let combined_params = tr_engine::alternative_grid::CombinedLongShortParams {
            long: long_p.clone(),
            short: short_p.clone(),
            long_allocation,
            short_allocation,
        };
        if let Ok(res) = tr_engine::alternative_grid::run_combined_long_short_replay_range(
            "BTCUSDT",
            interval_minutes,
            candles,
            combined_params,
            report.config.capital,
            report.config.slippage_bps,
            report.config.commission,
            score_start,
            score_end,
            None,
        ) {
            let (fresh_net_pnl, fresh_pf, fresh_wr, fresh_dd, tc, fresh_score) =
                compute_strategy_library_metrics(&res);
            let mut refreshed = entry.clone();
            refreshed.net_pnl = fresh_net_pnl;
            refreshed.profit_factor = fresh_pf;
            refreshed.win_rate = fresh_wr;
            refreshed.max_drawdown_pct = fresh_dd;
            refreshed.trade_count = tc;
            refreshed.score = fresh_score;
            refreshed.updated_at = chrono::Utc::now().to_rfc3339();
            refreshed_entries.push(refreshed.clone());
            if has_both_long_and_short_legs(&res)
                && let Some(cand_metrics) =
                    score_combined_result(&res, candles, report.config.warmup_start)
            {
                optimization_pool.push((
                    cand_metrics.0,
                    fresh_score,
                    refreshed.clone(),
                    long_p.clone(),
                    short_p.clone(),
                    long_allocation,
                    short_allocation,
                    res.clone(),
                ));
                if best_score.is_none_or(|curr| cand_metrics.0 > curr) {
                    eprintln!(
                        "[backtester] archived strategy {} beat {}m winner (score {:.4} > {:.4}, ret={:.2}%, dd={:.2}%, trades={})",
                        entry.id,
                        interval_minutes,
                        cand_metrics.0,
                        best_score.unwrap_or(f64::NEG_INFINITY),
                        res.total_return_pct,
                        res.max_drawdown,
                        tc,
                    );
                    best_score = Some(cand_metrics.0);
                    report.combined_long_short =
                        Some(tr_engine::staged_research::CombinedLongShortReport {
                            best_long_candidate_id: format!("archived:{}:long", entry.id),
                            best_short_candidate_id: format!("archived:{}:short", entry.id),
                            long_params: long_p.clone(),
                            short_params: short_p.clone(),
                            long_allocation,
                            short_allocation,
                            result: res.clone(),
                        });
                }
            }
            if !res.trades.is_empty() {
                library_candidates.push((entry.id, long_p, short_p, res.trades));
            }
        }
    }

    if !refreshed_entries.is_empty()
        && let Err(e) = tr_engine::upsert_strategies_batch(db, &refreshed_entries)
    {
        eprintln!(
            "[backtester] failed to batch-refresh {} archived {}m strategies: {e}",
            refreshed_entries.len(),
            interval_minutes,
        );
    }

    // Mutate & optimize the top archived genuine winners via fine_tune_combined_winner
    // (`micro_mutate_params` across both LONG and SHORT legs) to continuously evolve better winners.
    optimization_pool.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (
        parent_rank_score,
        parent_lib_score,
        parent_entry,
        parent_long,
        parent_short,
        long_allocation,
        short_allocation,
        parent_res,
    ) in optimization_pool
        .into_iter()
        .take(TOP_ARCHIVED_TO_OPTIMIZE)
    {
        let (opt_long, opt_short, opt_res) =
            tr_engine::staged_research::optimize_combined_strategy(
                "BTCUSDT",
                interval_minutes,
                candles,
                report.config,
                parent_long,
                parent_short,
                long_allocation,
                short_allocation,
                parent_res,
            );
        if !tr_engine::is_promotion_eligible(&opt_res) || !has_both_long_and_short_legs(&opt_res) {
            continue;
        }
        let Some(opt_metrics) =
            score_combined_result(&opt_res, candles, report.config.warmup_start)
        else {
            continue;
        };
        let (opt_net_pnl, opt_pf, opt_wr, opt_dd, opt_tc, opt_lib_score) =
            compute_strategy_library_metrics(&opt_res);
        let improved = opt_metrics.0 > parent_rank_score + 1e-9
            || (opt_lib_score > parent_lib_score + 1e-9 && opt_metrics.0 >= parent_rank_score);
        if !improved {
            continue;
        }
        let params_json = serde_json::to_string(&serde_json::json!({
            "long_params": opt_long,
            "short_params": opt_short,
            "long_allocation": long_allocation,
            "short_allocation": short_allocation,
        }))
        .unwrap_or_else(|_| "{}".to_string());
        let evolved_id = format!(
            "evolved:{}m:{:016x}",
            interval_minutes,
            fnv1a_64(params_json.as_bytes())
        );
        let now_iso = chrono::Utc::now().to_rfc3339();
        let evolved_entry = tr_engine::StrategyLibraryEntry {
            id: evolved_id.clone(),
            symbol: "BTCUSDT".to_string(),
            interval_minutes: interval_minutes as u32,
            direction: "combined".to_string(),
            regime: parent_entry.regime.clone(),
            entry_summary: format!("{:?}", opt_long.entries),
            exit_summary: format!("{:?}", opt_long.exits),
            net_pnl: opt_net_pnl,
            profit_factor: opt_pf,
            win_rate: opt_wr,
            max_drawdown_pct: opt_dd,
            trade_count: opt_tc,
            score: opt_lib_score,
            params_json,
            source: format!("standalone_backtester:evolved:{interval_minutes}m"),
            created_at: now_iso.clone(),
            updated_at: now_iso,
        };
        if let Err(e) = tr_engine::upsert_strategy(db, &evolved_entry) {
            eprintln!(
                "[backtester] failed to upsert evolved strategy {}: {e}",
                evolved_id
            );
        }
        if best_score.is_none_or(|curr| opt_metrics.0 > curr) {
            eprintln!(
                "[backtester] evolved strategy {} (from {}) beat {}m winner (score {:.4} > {:.4}, ret={:.2}%, dd={:.2}%, trades={})",
                evolved_id,
                parent_entry.id,
                interval_minutes,
                opt_metrics.0,
                best_score.unwrap_or(f64::NEG_INFINITY),
                opt_res.total_return_pct,
                opt_res.max_drawdown,
                opt_tc,
            );
            best_score = Some(opt_metrics.0);
            report.combined_long_short =
                Some(tr_engine::staged_research::CombinedLongShortReport {
                    best_long_candidate_id: format!("evolved:{}:long", evolved_id),
                    best_short_candidate_id: format!("evolved:{}:short", evolved_id),
                    long_params: opt_long.clone(),
                    short_params: opt_short.clone(),
                    long_allocation,
                    short_allocation,
                    result: opt_res.clone(),
                });
        }
        if !opt_res.trades.is_empty() {
            library_candidates.push((evolved_id, opt_long, opt_short, opt_res.trades));
        }
    }
    library_candidates
}

fn select_best_timeframe_winner(
    candidates: Vec<(usize, Vec<tr_core::Bar>, StagedResearchReport)>,
) -> Result<(
    Vec<tr_core::Bar>,
    StagedResearchReport,
    Vec<TimeframeComparisonEntry>,
)> {
    let mut scored: Vec<(
        usize,
        Vec<tr_core::Bar>,
        StagedResearchReport,
        (f64, f64, f64, f64, f64, usize),
    )> = Vec::new();
    for (interval_minutes, candles, report) in candidates {
        if let Some(metrics) = score_combined_report(&report, &candles) {
            scored.push((interval_minutes, candles, report, metrics));
        }
    }
    if scored.is_empty() {
        return Err(anyhow!(
            "no timeframe (5m, 15m, 30m) produced a valid combined long+short strategy"
        ));
    }
    let best_idx = scored
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.3.0
                .total_cmp(&b.3.0)
                .then_with(|| a.3.2.total_cmp(&b.3.2))
                .then_with(|| a.3.1.total_cmp(&b.3.1))
                .then_with(|| a.3.3.total_cmp(&b.3.3))
        })
        .map(|(idx, _)| idx)
        .expect("non-empty scored candidates");

    let comparison: Vec<TimeframeComparisonEntry> = scored
        .iter()
        .enumerate()
        .map(|(idx, (interval_minutes, _, _, (_comp, wr, ras, ret, dd, trades)))| {
            TimeframeComparisonEntry {
                interval_minutes: *interval_minutes,
                win_rate: *wr,
                total_return_pct: *ret,
                max_drawdown: *dd,
                risk_adjusted_score: *ras,
                trades: *trades,
                selected: idx == best_idx,
            }
        })
        .collect();

    let (_, winning_candles, winning_report, _) = scored.swap_remove(best_idx);
    Ok((winning_candles, winning_report, comparison))
}

fn load_snapshot_for_tf(path: &Path, tf: tr_core::Timeframe) -> Result<Vec<tr_core::Bar>> {
    let required = tr_data::bybit::required_bars_for_timeframe(tf)?;
    let step = tf.seconds();
    let mut cache = BarCache::open(path).context("open market cache")?;
    let now = chrono::Utc::now().timestamp();
    let cached_bars = cache.load("BTCUSDT", tf, required).unwrap_or_default();
    let cached_valid = cached_bars.len() == required
        && cached_bars.windows(2).all(|p| p[1].ts - p[0].ts == step);
    if cached_valid
        && cached_bars
            .last()
            .map(|b| now - b.ts < step)
            .unwrap_or(false)
    {
        return Ok(cached_bars);
    }

    let rt = tokio::runtime::Runtime::new().context("create tokio runtime")?;
    let fetched = rt
        .block_on(tr_data::bybit::BybitClient::new().fetch_recent_candles_for_tf(tf, required))
        .with_context(|| format!("fetch recent {} BTCUSDT candles from Bybit", tf.label()))
        .and_then(|raw_bars| {
            let candles = tr_data::markets::Markets::production_candles_for_tf(tf, &raw_bars, now)
                .with_context(|| format!("validate {} candles", tf.label()))?;
            if candles.len() < required {
                return Err(anyhow!(
                    "fetched only {} {} candles, need {required}",
                    candles.len(),
                    tf.label()
                ));
            }
            let trailing = candles[candles.len() - required..].to_vec();
            cache
                .store_bybit_btc_for_tf(tf, &trailing)
                .with_context(|| format!("store {} candles into cache", tf.label()))?;
            if tf == tr_core::Timeframe::M30 {
                let _ = cache.freeze_24h_snapshot(&trailing, now);
            }
            Ok(trailing)
        });
    match fetched {
        Ok(bars) => Ok(bars),
        Err(err) => {
            if cached_valid {
                eprintln!(
                    "warning: live Bybit {} refresh failed ({err}); falling back to cached bars",
                    tf.label()
                );
                return Ok(cached_bars);
            }
            Err(err)
        }
    }
}

fn start(state: Arc<Mutex<AppState>>, db: PathBuf) {
    let go = {
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(s.state, RunState::Running { .. }) {
            false
        } else {
            s.state = RunState::Running {
                stage: "loading_snapshot".into(),
                completed: 0,
                total: 3,
            };
            true
        }
    };
    if !go {
        return;
    }
    state.lock().unwrap_or_else(|e| e.into_inner()).next_run_at = None;
    thread::spawn(move || {
        let result = (|| -> Result<(
            Vec<tr_core::Bar>,
            StagedResearchReport,
            Vec<TimeframeComparisonEntry>,
            Vec<LibraryCandidate>,
        )> {
            let bag = tr_engine::load_strategy_bag(&strategy_bag_path(&db));
            let seed_winner_owned = bag
                .entries
                .iter()
                .max_by(|a, b| {
                    let score_a = a.total_return_pct / a.max_drawdown.abs().max(1.0);
                    let score_b = b.total_return_pct / b.max_drawdown.abs().max(1.0);
                    score_a.total_cmp(&score_b)
                })
                .map(|entry| {
                    let mut params = entry.params.clone();
                    if let Some(imp) = entry.improvement.as_ref() {
                        if imp.suggested_stop_loss_pct.is_finite()
                            && imp.suggested_stop_loss_pct > 0.0
                        {
                            let sl = imp.suggested_stop_loss_pct.clamp(0.002, 0.05);
                            match &mut params.construction {
                                tr_engine::alternative_grid::GridConstruction::Percentage {
                                    spacing_pct,
                                } => *spacing_pct = sl,
                                tr_engine::alternative_grid::GridConstruction::VolatilityAdaptive {
                                    base_spacing_pct,
                                    ..
                                } => *base_spacing_pct = sl,
                                _ => {}
                            }
                        }
                        if imp.suggested_atr_multiplier.is_finite()
                            && imp.suggested_atr_multiplier > 0.0
                        {
                            let atr_m = imp.suggested_atr_multiplier.clamp(0.5, 5.0);
                            if let tr_engine::alternative_grid::GridConstruction::AtrSpaced {
                                multiplier,
                                ..
                            } = &mut params.construction
                            {
                                *multiplier = atr_m;
                            }
                            for exit in &mut params.exits {
                                match exit {
                                    tr_engine::alternative_grid::GridExitFamily::AtrTrailing {
                                        multiplier,
                                        ..
                                    }
                                    | tr_engine::alternative_grid::GridExitFamily::SupertrendTrail {
                                        multiplier,
                                        ..
                                    } => *multiplier = atr_m,
                                    tr_engine::alternative_grid::GridExitFamily::Ratchet {
                                        offset,
                                        mode: tr_engine::alternative_grid::RatchetMode::Atr,
                                        ..
                                    } => *offset = atr_m,
                                    _ => {}
                                }
                            }
                        }
                        if imp.suggested_trailing_stop_pct.is_finite()
                            && imp.suggested_trailing_stop_pct > 0.0
                        {
                            let trail = imp.suggested_trailing_stop_pct.clamp(0.002, 0.05);
                            for exit in &mut params.exits {
                                if let tr_engine::alternative_grid::GridExitFamily::Ratchet {
                                    offset,
                                    mode: tr_engine::alternative_grid::RatchetMode::Percentage,
                                    ..
                                } = exit
                                {
                                    *offset = trail;
                                }
                            }
                        }
                    }
                    if params.validate_for_promotion().is_ok() {
                        params
                    } else {
                        entry.params.clone()
                    }
                });
            let seed_winner = seed_winner_owned.as_ref();
            let mut interval_results = Vec::new();
            let mut candidates_by_interval: std::collections::HashMap<usize, Vec<LibraryCandidate>> =
                std::collections::HashMap::new();
            for (tf, interval_minutes) in [
                (tr_core::Timeframe::M5, 5usize),
                (tr_core::Timeframe::M15, 15usize),
                (tr_core::Timeframe::M30, 30usize),
            ] {
                let candles = match load_snapshot_for_tf(&db, tf) {
                    Ok(bars) => bars,
                    Err(err) => {
                        eprintln!(
                            "warning: skipping {interval_minutes}m timeframe because data fetch failed: {err}"
                        );
                        continue;
                    }
                };
                let progress_state = state.clone();
                let progress = move |stage: ResearchStageKind, done: usize, total: usize| {
                    let mut s = progress_state.lock().unwrap_or_else(|e| e.into_inner());
                    if let RunState::Running {
                        stage: current,
                        completed,
                        total: all,
                    } = &mut s.state
                    {
                        *current = format!("{}m:{}", interval_minutes, stage.label());
                        *completed = done;
                        *all = total;
                    }
                };
                let mut research_cfg = StagedResearchConfig::default();
                research_cfg.candidates_per_stage = 2_500;
                research_cfg.finalists_per_stage = 24;
                research_cfg.seed = (chrono::Utc::now().timestamp() as u64)
                    ^ ((interval_minutes as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let interval_seed = load_best_archived_seed_for_interval(&db, interval_minutes);
                let effective_seed = interval_seed.as_ref().or(seed_winner);
                match run_staged_research_with_seed_winner_progress_in_dir_for_interval(
                    "BTCUSDT",
                    &candles,
                    research_cfg,
                    RandomizedResearchBounds::default(),
                    effective_seed,
                    Some(&progress),
                    std::path::Path::new("config"),
                    interval_minutes,
                ) {
                    Ok(mut report) => {
                        if let Some(cls) = report.combined_long_short.as_ref() {
                            let combined_candidate = tr_engine::StagedCandidateReport {
                                candidate_id: format!(
                                    "combined:{}+{}",
                                    cls.best_long_candidate_id, cls.best_short_candidate_id
                                ),
                                generation_seed: 0,
                                strategy_spec_hash: format!(
                                    "combined-{}m-{}-{}",
                                    interval_minutes,
                                    cls.best_long_candidate_id
                                        .rsplit(':')
                                        .next()
                                        .unwrap_or("long"),
                                    cls.best_short_candidate_id
                                        .rsplit(':')
                                        .next()
                                        .unwrap_or("short"),
                                ),
                                parent_candidate_ids: vec![
                                    cls.best_long_candidate_id.clone(),
                                    cls.best_short_candidate_id.clone(),
                                ],
                                params: cls.long_params.clone(),
                                result: cls.result.clone(),
                                robustness_result: None,
                                selected_as_finalist: true,
                                jepa_risk_score: None,
                                jepa_risk_directive: None,
                                family: tr_engine::staged_research::CandidateFamily::Custom,
                            };
                            let analysis = tr_engine::analyze_winner_with_jepa(
                                &report.run_id,
                                &combined_candidate,
                                &candles,
                            );
                            let bag_path = strategy_bag_path(&db);
                            if let Err(e) = tr_engine::jepa_analyzer::update_strategy_bag_with_short(
                                &bag_path,
                                &analysis,
                                &combined_candidate,
                                Some(&cls.short_params),
                            ) {
                                eprintln!("[backtester] failed to update strategy bag: {e}");
                            }
                            let dominant_regime = analysis
                                .regime_counts
                                .iter()
                                .max_by_key(|(_, count)| *count)
                                .map(|(regime, _)| regime.clone())
                                .unwrap_or_else(|| "All".to_string());
                            if tr_engine::is_promotion_eligible(&cls.result)
                                && has_both_long_and_short_legs(&cls.result)
                            {
                                let (
                                    net_pnl,
                                    profit_factor,
                                    win_rate,
                                    max_drawdown_pct,
                                    trade_count,
                                    score,
                                ) = compute_strategy_library_metrics(&cls.result);
                                let now_iso = chrono::Utc::now().to_rfc3339();
                                let lib_entry = tr_engine::StrategyLibraryEntry {
                                    id: format!(
                                        "combined:{}m:{}+{}",
                                        interval_minutes,
                                        cls.best_long_candidate_id,
                                        cls.best_short_candidate_id
                                    ),
                                    symbol: "BTCUSDT".to_string(),
                                    interval_minutes: interval_minutes as u32,
                                    direction: "combined".to_string(),
                                    regime: dominant_regime,
                                    entry_summary: format!("{:?}", combined_candidate.params.entries),
                                    exit_summary: format!("{:?}", combined_candidate.params.exits),
                                    net_pnl,
                                    profit_factor,
                                    win_rate,
                                    max_drawdown_pct,
                                    trade_count,
                                    score,
                                    params_json: serde_json::to_string(&serde_json::json!({
                                        "long_params": cls.long_params,
                                        "short_params": cls.short_params,
                                        "long_allocation": cls.long_allocation,
                                        "short_allocation": cls.short_allocation,
                                    }))
                                    .unwrap_or_else(|_| "{}".to_string()),
                                    source: format!("standalone_backtester:{interval_minutes}m"),
                                    created_at: now_iso.clone(),
                                    updated_at: now_iso,
                                };
                                if let Err(err) = tr_engine::upsert_strategy(&db, &lib_entry) {
                                    eprintln!(
                                        "warning: failed to upsert {interval_minutes}m strategy_library entry: {err}"
                                    );
                                }
                            }
                        }
                        let tf_library_candidates = retest_and_compete_archived_strategies(
                            &db,
                            interval_minutes,
                            &candles,
                            &mut report,
                        );
                        candidates_by_interval.insert(interval_minutes, tf_library_candidates);
                        interval_results.push((interval_minutes, candles, report));
                    }
                    Err(err) => {
                        eprintln!(
                            "warning: staged research failed for {interval_minutes}m: {err}"
                        );
                    }
                }
            }
            select_best_timeframe_winner(interval_results).map(|(c, r, cmp)| {
                let lib_cands = candidates_by_interval
                    .remove(&r.window.interval_minutes)
                    .unwrap_or_default();
                (c, r, cmp, lib_cands)
            })
        })();
        match result {
            Ok((candles, report, timeframe_comparison, library_candidates)) => {
                let id = report.run_id.clone();
                let mut jepa_analysis = None;
                let mut bag_count = state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .strategy_bag_count;
                if let Some(cls) = report.combined_long_short.as_ref() {
                    let combined_candidate = tr_engine::StagedCandidateReport {
                        candidate_id: format!(
                            "combined:{}+{}",
                            cls.best_long_candidate_id, cls.best_short_candidate_id
                        ),
                        generation_seed: 0,
                        strategy_spec_hash: String::new(),
                        parent_candidate_ids: vec![
                            cls.best_long_candidate_id.clone(),
                            cls.best_short_candidate_id.clone(),
                        ],
                        params: cls.long_params.clone(),
                        result: cls.result.clone(),
                        robustness_result: None,
                        selected_as_finalist: true,
                        jepa_risk_score: None,
                        jepa_risk_directive: None,
                        family: tr_engine::staged_research::CandidateFamily::Custom,
                    };
                    let analysis =
                        tr_engine::analyze_winner_with_jepa(&id, &combined_candidate, &candles);
                    let bag_path = strategy_bag_path(&db);
                    bag_count = tr_engine::load_strategy_bag(&bag_path).entries.len();
                    jepa_analysis = Some(analysis);
                }
                let rust_jepa_outputs = tr_engine::RustJepaModel::fit_and_evaluate(
                    &candles,
                    tr_engine::RustJepaConfig::default(),
                );
                if let Some(latest) = rust_jepa_outputs.last() {
                    eprintln!(
                        "[rust-jepa] run_id={id} tf={}m regime={} uncertainty={:.4} prediction_error={:.4}",
                        report.window.interval_minutes,
                        latest.regime,
                        latest.uncertainty,
                        latest.prediction_error
                    );
                }
                if let Some(cls) = report.combined_long_short.as_ref() {
                    let trade_returns: Vec<f64> = cls
                        .result
                        .trades
                        .iter()
                        .map(|t| t.return_pct / 100.0)
                        .collect();
                    let (lw_cvar_score, cvar_loss) =
                        tr_engine::compute_log_wealth_cvar_score(&trade_returns, 0.95, 1.0);
                    eprintln!(
                        "[combined-ls] run_id={id} tf={}m win_rate={:.2}% trades={} log_wealth_cvar_score={:.6} cvar_loss={:.6}",
                        report.window.interval_minutes,
                        cls.result.win_rate,
                        trade_returns.len(),
                        lw_cvar_score,
                        cvar_loss
                    );
                }
                let playbook = tr_engine::jepa_playbook::build_jepa_regime_playbook_with_candidates(
                    &candles,
                    report.window.interval_minutes,
                    &report,
                    &library_candidates,
                );
                if let Some(ref rsb) = playbook.regime_switched_backtest {
                    eprintln!(
                        "[jepa-playbook] evaluated={} library_candidates | regime_switched trades={} win_rate={:.1}% return={:.2}%",
                        library_candidates.len(),
                        rsb.trade_count,
                        rsb.win_rate,
                        rsb.total_return_pct
                    );
                }
                let runtime_playbook_path =
                    tr_data::runtime_dir().join("jepa_regime_playbook.json");
                if let Err(e) = tr_engine::save_jepa_regime_playbook(&playbook, &runtime_playbook_path) {
                    eprintln!("warning: failed to save runtime playbook: {e}");
                }
                let config_playbook_path = Path::new("config/jepa_regime_playbook.json");
                if let Err(e) = tr_engine::save_jepa_regime_playbook(&playbook, config_playbook_path) {
                    eprintln!("warning: failed to save config playbook: {e}");
                }

                save_persisted_state(&report, &jepa_analysis, &timeframe_comparison);
                append_history_entry(&report);
                let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.candles = candles;
                s.timeframe_comparison = timeframe_comparison;
                s.report = Some(report);
                s.jepa_analysis = jepa_analysis;
                s.jepa_playbook = Some(playbook);
                s.strategy_bag_count = bag_count;
                s.state = RunState::Complete { run_id: id };
                s.next_run_at = Some(Instant::now() + Duration::from_secs(5 * 60));
            }
            Err(e) => {
                eprintln!("[backtester] cycle failed: {e}");
                let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ref report) = s.report {
                    s.state = RunState::Complete {
                        run_id: report.run_id.clone(),
                    };
                } else {
                    s.state = RunState::Failed {
                        error: e.to_string(),
                    };
                }
                s.next_run_at = Some(Instant::now() + Duration::from_secs(5 * 60));
            }
        }
    });
}
fn scheduler(state: Arc<Mutex<AppState>>, db: PathBuf) {
    thread::spawn(move || {
        loop {
            thread::sleep(Duration::from_secs(1));
            let due = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                matches!(s.state, RunState::Complete { .. } | RunState::Failed { .. })
                    && s.next_run_at.is_some_and(|at| Instant::now() >= at)
            };
            if due {
                start(state.clone(), db.clone());
            }
        }
    });
}
fn hourly_scheduler(state: Arc<Mutex<AppState>>, db: PathBuf) {
    thread::spawn(move || {
        loop {
            let now_epoch_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let secs_until_next_hour = 3600 - (now_epoch_secs % 3600);
            thread::sleep(Duration::from_secs(secs_until_next_hour));
            let recently_completed = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.next_run_at.is_some_and(|at| {
                    at.saturating_duration_since(Instant::now()) > Duration::from_secs(10 * 60)
                })
            };
            if !recently_completed {
                start(state.clone(), db.clone());
            }
        }
    });
}
fn origin_allowed(req: &str) -> bool {
    for line in req.lines().skip(1) {
        if line.is_empty() {
            break;
        }
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("origin") {
                let origin = val.trim();
                return origin.starts_with("http://127.0.0.1:")
                    || origin == "http://127.0.0.1"
                    || origin.starts_with("http://localhost:")
                    || origin == "http://localhost";
            }
        }
    }
    true
}
fn handle(mut stream: TcpStream, state: Arc<Mutex<AppState>>, db: PathBuf) -> Result<()> {
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf)?;
    let req = String::from_utf8_lossy(&buf[..n]);
    let first = req.lines().next().unwrap_or("").to_owned();
    let parts: Vec<_> = first.split_whitespace().collect();
    match (parts.first().copied(), parts.get(1).copied()) {
        (Some("GET"), Some("/")) => html(
            stream,
            "200 OK",
            include_str!("standalone_backtester_dashboard.html"),
        ),
        (Some("GET"), Some("/health")) => reply(stream, "200 OK", &serde_json::json!({"ok":true})),
        (Some("POST"), Some("/start")) => {
            if !origin_allowed(&req) {
                return reply(
                    stream,
                    "403 Forbidden",
                    &serde_json::json!({"error":"forbidden origin"}),
                );
            }
            start(state, db);
            reply(
                stream,
                "202 Accepted",
                &serde_json::json!({"accepted":true}),
            )
        }
        (Some("GET"), Some("/status")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            reply(stream, "200 OK", &s.state)
        }
        (Some("GET"), Some("/results")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            match &s.report {
                Some(r) => reply(stream, "200 OK", r),
                None => reply(
                    stream,
                    "404 Not Found",
                    &serde_json::json!({"error":"results not available"}),
                ),
            }
        }
        (Some("GET"), Some("/latest")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            match &s.report {
                Some(r) => reply(
                    stream,
                    "200 OK",
                    &serde_json::json!({
                        "report": r,
                        "interval_minutes": r.window.interval_minutes,
                        "interval": r.window.interval_minutes,
                        "jepa_analysis": s.jepa_analysis,
                        "timeframe_comparison": s.timeframe_comparison,
                    }),
                ),
                None => reply(
                    stream,
                    "404 Not Found",
                    &serde_json::json!({"error":"results not available"}),
                ),
            }
        }
        (Some("GET"), Some("/signal")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            let interval_minutes = s
                .report
                .as_ref()
                .map(|r| r.window.interval_minutes)
                .unwrap_or(tr_data::PRODUCTION_STRATEGY_INTERVAL_MINUTES);
            let combined_opt = s
                .report
                .as_ref()
                .and_then(|r| r.combined_long_short.as_ref());

            // Hard rule: always serve combined long+short strategies; never fall back to single-direction.
            if let (Some(comb), Some(last_bar)) = (combined_opt, s.candles.last().cloned())
                && s.candles.len() >= 2
            {
                let comb_params = tr_engine::alternative_grid::CombinedLongShortParams {
                    long: comb.long_params.clone(),
                    short: comb.short_params.clone(),
                    long_allocation: comb.long_allocation,
                    short_allocation: comb.short_allocation,
                };
                let score_start = tr_engine::staged_research::STAGED_RESEARCH_WARMUP_START
                    .min(s.candles.len().saturating_sub(1));
                match tr_engine::alternative_grid::run_combined_long_short_event_stream_range_incremental(
                    "BTCUSDT",
                    interval_minutes,
                    &s.candles,
                    comb_params,
                    100.0,
                    tr_data::BACKTEST_SLIPPAGE_BPS,
                    0.00055,
                    score_start,
                    s.candles.len(),
                ) {
                    Ok(r) => {
                        let ev = r.events.iter().rev().find(|e| e.timestamp == last_bar.ts);
                        let is_entry = ev.is_some_and(|e| {
                            matches!(
                                e.kind,
                                tr_engine::alternative_grid::AlternativeGridEventKind::Entry
                            )
                        });
                        let is_exit = ev.is_some_and(|e| {
                            matches!(
                                e.kind,
                                tr_engine::alternative_grid::AlternativeGridEventKind::PartialExit
                                    | tr_engine::alternative_grid::AlternativeGridEventKind::FullExit
                            )
                        });
                        let active_dir = r.open_position.as_ref().map(|p| p.direction);
                        let closes: Vec<f64> = s.candles.iter().map(|b| b.close).collect();
                        let long_ema_fast =
                            compute_ema(&closes, comb.long_params.safety_ema_fast);
                        let long_ema_slow =
                            compute_ema(&closes, comb.long_params.safety_ema_slow);
                        let latest_downtrend = long_ema_fast
                            .last()
                            .zip(long_ema_slow.last())
                            .is_some_and(|(&ef, &es)| {
                                tr_engine::is_downtrend(last_bar.close, ef, es)
                            });
                        let short_ema_fast =
                            compute_ema(&closes, comb.short_params.safety_ema_fast);
                        let short_ema_slow =
                            compute_ema(&closes, comb.short_params.safety_ema_slow);
                        let latest_uptrend = short_ema_fast
                            .last()
                            .zip(short_ema_slow.last())
                            .is_some_and(|(&ef, &es)| {
                                tr_engine::is_uptrend(last_bar.close, ef, es)
                            });
                        let open_pos_ctx = r
                            .open_position
                            .as_ref()
                            .map(|p| (p.direction, p.entry_price));
                        let (direct_long, _, direct_long_close) =
                            tr_engine::alternative_grid::evaluate_direct_math_signal(
                                &s.candles,
                                &comb.long_params,
                                open_pos_ctx.filter(|(d, _)| *d == tr_engine::TradeDirection::Long),
                            );
                        let (_, direct_short, direct_short_close) =
                            tr_engine::alternative_grid::evaluate_direct_math_signal(
                                &s.candles,
                                &comb.short_params,
                                open_pos_ctx.filter(|(d, _)| *d == tr_engine::TradeDirection::Short),
                            );
                        // Hard rule: double-gate long_signal to false during a downtrend.
                        let long_signal = ((is_entry
                            && active_dir == Some(tr_engine::TradeDirection::Long))
                            || direct_long)
                            && !latest_downtrend;
                        // Hard rule: double-gate short_signal to false during an uptrend.
                        let short_signal = ((is_entry
                            && active_dir == Some(tr_engine::TradeDirection::Short))
                            || direct_short)
                            && !latest_uptrend;
                        let is_exit = is_exit || direct_long_close || direct_short_close;
                        let buy_signal = long_signal || short_signal;
                        let direction_str = match active_dir {
                            Some(tr_engine::TradeDirection::Long) => "long",
                            Some(tr_engine::TradeDirection::Short) => "short",
                            Some(tr_engine::TradeDirection::Combined) => "combined",
                            None => {
                                if long_signal && short_signal {
                                    "combined"
                                } else if long_signal {
                                    "long"
                                } else if short_signal {
                                    "short"
                                } else {
                                    "flat"
                                }
                            }
                        };
                        reply(
                            stream,
                            "200 OK",
                            &serde_json::json!({
                                "bar_time": last_bar.ts,
                                "interval_minutes": interval_minutes,
                                "interval": interval_minutes,
                                "open": last_bar.open,
                                "high": last_bar.high,
                                "low": last_bar.low,
                                "close": last_bar.close,
                                "direction": direction_str,
                                "buy_signal": buy_signal,
                                "long_signal": long_signal,
                                "short_signal": short_signal,
                                "combined_active": true,
                                "close_signal": is_exit,
                                "entry_strategy": "BACKTESTER_COMBINED_LS",
                                "exit_mode": "BACKTESTER_COMBINED_LS"
                            }),
                        )
                    }
                    Err(e) => reply(
                        stream,
                        "500 Internal Server Error",
                        &serde_json::json!({"error": e}),
                    ),
                }
            } else {
                // Hard rule: never fall back to a single-direction strategy when combined_long_short is unavailable.
                reply(
                    stream,
                    "200 OK",
                    &serde_json::json!({
                        "interval_minutes": interval_minutes,
                        "interval": interval_minutes,
                        "buy_signal": false,
                        "long_signal": false,
                        "short_signal": false,
                        "close_signal": false,
                        "combined_active": false,
                        "entry_strategy": "WAITING_FOR_COMBINED_LS"
                    }),
                )
            }
        }
        (Some("GET"), Some("/history")) => {
            let entries = load_history_entries(50);
            reply(stream, "200 OK", &entries)
        }
        (Some("GET"), Some(path)) if path == "/library" || path.starts_with("/library?") => {
            let mut regime: Option<String> = None;
            let mut limit: usize = 100;
            if let Some((_, query)) = path.split_once('?') {
                for pair in query.split('&') {
                    if let Some((k, v)) = pair.split_once('=') {
                        match k {
                            "regime" if !v.is_empty() => {
                                regime = Some(v.replace("%20", " ").replace('+', " "));
                            }
                            "limit" => {
                                if let Ok(parsed) = v.parse::<usize>() {
                                    limit = parsed.clamp(1, tr_engine::MAX_STRATEGY_LIBRARY_ENTRIES);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            match tr_engine::list_strategies(&db, regime.as_deref(), limit) {
                Ok(entries) => reply(
                    stream,
                    "200 OK",
                    &serde_json::json!({
                        "count": entries.len(),
                        "total_count": tr_engine::strategy_library::strategy_library_count(&db),
                        "strategies": entries,
                    }),
                ),
                Err(err) => reply(
                    stream,
                    "500 Internal Server Error",
                    &serde_json::json!({ "error": err.to_string() }),
                ),
            }
        }
        (Some("GET"), Some("/playbook")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            reply(stream, "200 OK", &s.jepa_playbook)
        }
        (Some("GET"), Some("/analysis")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            let bag_path = strategy_bag_path(&db);
            let bag = tr_engine::load_strategy_bag(&bag_path);
            reply(
                stream,
                "200 OK",
                &serde_json::json!({
                    "jepa_analysis": s.jepa_analysis,
                    "strategy_bag_count": bag.entries.len().max(s.strategy_bag_count),
                    "strategy_bag": bag.entries,
                }),
            )
        }
        (Some("GET"), Some("/chart")) => {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            match (&s.report, s.candles.is_empty()) {
                (Some(report), false) => {
                    let (fast_period, slow_period) = winning_ema_periods(report);
                    let winning_candidate_id = report.combined_long_short.as_ref().map(|cls| {
                        format!(
                            "combined:{}+{}",
                            cls.best_long_candidate_id, cls.best_short_candidate_id
                        )
                    });
                    let closes: Vec<f64> = s.candles.iter().map(|b| b.close).collect();
                    let ema_fast = compute_ema(&closes, fast_period);
                    let ema_slow = compute_ema(&closes, slow_period);
                    let start_idx = 0;
                    let candles = (start_idx..s.candles.len())
                        .map(|i| {
                            let b = &s.candles[i];
                            ChartCandle {
                                ts: b.ts,
                                o: b.open,
                                h: b.high,
                                l: b.low,
                                c: b.close,
                                v: b.volume,
                                ema_fast: ema_fast[i],
                                ema_slow: ema_slow[i],
                            }
                        })
                        .collect();
                    reply(
                        stream,
                        "200 OK",
                        &ChartPayload {
                            fast_period,
                            slow_period,
                            total_candles: s.candles.len(),
                            winning_candidate_id,
                            candles,
                        },
                    )
                }
                _ => reply(
                    stream,
                    "404 Not Found",
                    &serde_json::json!({"error":"chart not available"}),
                ),
            }
        }
        _ => reply(
            stream,
            "404 Not Found",
            &serde_json::json!({"error":"not found"}),
        ),
    }
}
fn main() -> Result<()> {
    let db = tr_data::runtime_dir().join("bars.sqlite3");
    let addr = env::var("BACKTESTER_ADDR").unwrap_or_else(|_| "127.0.0.1:8788".into());
    let listener = TcpListener::bind(&addr).with_context(|| format!("bind {addr}"))?;
    let bag_count = tr_engine::load_strategy_bag(&strategy_bag_path(&db))
        .entries
        .len();
    let restored = load_persisted_state();
    let initial_tf = restored
        .as_ref()
        .map(|p| timeframe_from_interval_minutes(p.report.window.interval_minutes))
        .unwrap_or(tr_core::Timeframe::M30);
    let initial_candles = load_snapshot_for_tf(&db, initial_tf).unwrap_or_default();
    let (initial_state, initial_report, initial_jepa, initial_comparison) = match restored {
        Some(p) => (
            RunState::Complete {
                run_id: p.report.run_id.clone(),
            },
            Some(p.report),
            p.jepa_analysis,
            p.timeframe_comparison,
        ),
        None => (RunState::Idle, None, None, Vec::new()),
    };
    let initial_playbook = tr_engine::jepa_playbook::load_jepa_regime_playbook(
        &tr_data::runtime_dir().join("jepa_regime_playbook.json"),
    )
    .or_else(|| {
        tr_engine::jepa_playbook::load_jepa_regime_playbook(std::path::Path::new(
            "config/jepa_regime_playbook.json",
        ))
    });
    let state = Arc::new(Mutex::new(AppState {
        state: initial_state,
        report: initial_report,
        candles: initial_candles,
        jepa_analysis: initial_jepa,
        jepa_playbook: initial_playbook,
        timeframe_comparison: initial_comparison,
        strategy_bag_count: bag_count,
        next_run_at: None,
    }));
    scheduler(state.clone(), db.clone());
    hourly_scheduler(state.clone(), db.clone());
    start(state.clone(), db.clone());
    let active_requests = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming().flatten() {
        if active_requests.fetch_add(1, Ordering::AcqRel) >= 32 {
            active_requests.fetch_sub(1, Ordering::AcqRel);
            let _ = reply(
                stream,
                "503 Service Unavailable",
                &serde_json::json!({"error":"too many concurrent requests"}),
            );
            continue;
        }
        let state = state.clone();
        let db = db.clone();
        let active_requests = active_requests.clone();
        thread::spawn(move || {
            struct Guard(Arc<AtomicUsize>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _guard = Guard(active_requests);
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            let _ = handle(stream, state, db);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tr_engine::alternative_grid::AlternativeGridParams;
    use tr_engine::model::BacktestResult;
    use tr_engine::staged_research::{CombinedLongShortReport, StagedResearchWindow};

    fn make_mock_report(
        interval_minutes: usize,
        win_rate: f64,
        total_return_pct: f64,
        max_drawdown: f64,
    ) -> StagedResearchReport {
        let trades: Vec<tr_engine::model::Trade> = (0..4)
            .map(|i| tr_engine::model::Trade {
                entry_time: (1_700_000_000 + i * 3600).to_string(),
                exit_time: (1_700_000_900 + i * 3600).to_string(),
                entry_price: 50_000.0,
                exit_price: 50_500.0,
                qty: 0.01,
                gross_pnl: (total_return_pct / 4.0).max(0.5),
                costs: 0.1,
                net_pnl: (total_return_pct / 4.0).max(0.4),
                return_pct: (total_return_pct / 4.0).max(0.4),
                reason: "TAKE_PROFIT".into(),
                strategy_snapshot: None,
            })
            .collect();
        let result = BacktestResult {
            symbol: "BTCUSDT".into(),
            interval: interval_minutes,
            params: tr_engine::model::StrategyParams::default(),
            trades,
            total_return_pct,
            win_rate,
            profit_factor: 1.5,
            max_drawdown,
            total_trades: 10,
            sharpe: 1.0,
            ending_equity: 100.0 + total_return_pct,
            funding_pnl: 0.0,
            opportunity_count: 10,
        };
        StagedResearchReport {
            kind: "staged_backtest_research".into(),
            run_id: format!("run-{interval_minutes}m"),
            seed: 1,
            generator_version: "test".into(),
            strategy_spec_hash: "hash".into(),
            bounds: RandomizedResearchBounds::default(),
            config: StagedResearchConfig::default(),
            window: StagedResearchWindow {
                symbol: "BTCUSDT".into(),
                interval_minutes,
                candle_count: 100,
                start_ts: 0,
                end_ts: 100,
                candle_data_hash: "data".into(),
                completed_candles_only: true,
                next_candle_execution: true,
                shared_order_engine: true,
                fees_included: true,
            },
            stages: Vec::new(),
            parameter_refinements: Vec::new(),
            combined_long_short: Some(CombinedLongShortReport {
                best_long_candidate_id: "L1".into(),
                best_short_candidate_id: "S1".into(),
                long_params: AlternativeGridParams::default(),
                short_params: AlternativeGridParams::default(),
                long_allocation: 0.95,
                short_allocation: 0.95,
                result,
            }),
        }
    }

    #[test]
    fn initial_state_is_idle_and_empty() {
        let s = AppState {
            state: RunState::Idle,
            report: None,
            candles: Vec::new(),
            jepa_analysis: None,
            jepa_playbook: None,
            timeframe_comparison: Vec::new(),
            strategy_bag_count: 0,
            next_run_at: None,
        };
        assert!(matches!(s.state, RunState::Idle));
        assert!(s.report.is_none());
    }

    #[test]
    fn select_best_timeframe_winner_balances_return_dd_win_rate_and_sample_size() {
        // 30m has much higher risk-adjusted return (8.0) with strong WR (68%) vs 15m (ras=2.0, WR=71%)
        let r5 = make_mock_report(5, 62.5, 4.0, 2.0);
        let r15 = make_mock_report(15, 71.0, 3.0, 1.5);
        let r30 = make_mock_report(30, 68.0, 8.0, 1.0);
        let (_, winner, comparison) = select_best_timeframe_winner(vec![
            (5, Vec::new(), r5),
            (15, Vec::new(), r15),
            (30, Vec::new(), r30),
        ])
        .unwrap();
        assert_eq!(winner.window.interval_minutes, 30);
        assert_eq!(comparison.len(), 3);
        assert!(comparison.iter().any(|c| c.interval_minutes == 30 && c.selected));
        assert!(comparison.iter().any(|c| c.interval_minutes == 5 && !c.selected));
        assert!(comparison.iter().any(|c| c.interval_minutes == 15 && !c.selected));

        // Equal risk-adjusted return breaks by higher win_rate
        let t5 = make_mock_report(5, 70.0, 6.0, 3.0); // ras = 2.0, wr = 70%
        let t15 = make_mock_report(15, 85.0, 6.0, 3.0); // ras = 2.0, wr = 85%
        let (_, wr_winner, _) = select_best_timeframe_winner(vec![
            (5, Vec::new(), t5),
            (15, Vec::new(), t15),
        ])
        .unwrap();
        assert_eq!(wr_winner.window.interval_minutes, 15);
    }

    #[test]
    fn select_best_timeframe_winner_prefers_multi_regime_coverage_over_low_dd_fluke() {
        // Build synthetic candles that naturally produce multiple JEPA regimes.
        let mut candles = Vec::new();
        let mut price = 50_000.0_f64;
        for i in 0..320usize {
            let delta = if i < 100 {
                120.0
            } else if i < 180 {
                -130.0
            } else if i < 250 {
                if i % 2 == 0 { 40.0 } else { -40.0 }
            } else if i % 2 == 0 {
                350.0
            } else {
                -320.0
            };
            let open = price;
            let close = (price + delta).max(1000.0);
            let high = open.max(close) + delta.abs() * 0.3 + 25.0;
            let low = (open.min(close) - delta.abs() * 0.3 - 25.0).max(500.0);
            candles.push(tr_core::Bar {
                ts: 1_700_000_000 + (i as i64) * 1800,
                open,
                high,
                low,
                close,
                volume: 100.0 + (i % 10) as f64 * 15.0,
            });
            price = close;
        }
        let tags = tr_engine::jepa_analyzer::tag_candles_jepa(&candles);
        let mut by_regime: std::collections::HashMap<tr_engine::jepa_analyzer::JepaRegime, Vec<i64>> =
            std::collections::HashMap::new();
        for tag in tags.iter().skip(20) {
            by_regime.entry(tag.regime).or_default().push(tag.ts);
        }
        assert!(by_regime.len() >= 2, "synthetic candles should span multiple JEPA regimes");

        let make_trade = |ts: i64, pnl: f64| tr_engine::Trade {
            entry_time: ts.to_string(),
            exit_time: (ts + 1800).to_string(),
            entry_price: 50_000.0,
            exit_price: 50_500.0,
            qty: 0.01,
            gross_pnl: pnl,
            costs: 0.0,
            net_pnl: pnl,
            return_pct: 1.0,
            reason: "tp".to_string(),
            strategy_snapshot: None,
        };

        // Broad multi-regime 15m strategy (20 trades across all observed regimes, 4.2% DD)
        let mut multi_trades = Vec::new();
        let all_regimes: Vec<_> = by_regime.values().collect();
        for idx in 0..20 {
            let ts_list = all_regimes[idx % all_regimes.len()];
            let ts = ts_list[idx % ts_list.len()];
            multi_trades.push(make_trade(ts, 1.0));
        }
        let mut r15 = make_mock_report(15, 70.0, 10.0, 4.2);
        r15.config.warmup_start = 20;
        if let Some(cls) = r15.combined_long_short.as_mut() {
            cls.result.total_trades = multi_trades.len();
            cls.result.trades = multi_trades;
        }

        // Single-regime 30m low-DD fluke (3 trades in one regime, 0.2% DD)
        let single_ts = all_regimes[0];
        let fluke_trades = vec![
            make_trade(single_ts[0], 3.0),
            make_trade(single_ts[1 % single_ts.len()], 3.0),
            make_trade(single_ts[2 % single_ts.len()], 3.0),
        ];
        let mut r30 = make_mock_report(30, 100.0, 10.0, 0.2);
        r30.config.warmup_start = 20;
        if let Some(cls) = r30.combined_long_short.as_mut() {
            cls.result.total_trades = fluke_trades.len();
            cls.result.trades = fluke_trades;
        }

        let (_, winner, _) = select_best_timeframe_winner(vec![
            (15, candles.clone(), r15),
            (30, candles, r30),
        ])
        .unwrap();
        assert_eq!(
            winner.window.interval_minutes, 15,
            "multi-regime 20-trade strategy within 4.99% DD must beat 3-trade single-regime 0.2% DD fluke"
        );
    }

    #[test]
    fn compute_strategy_library_metrics_is_consistent_and_handles_edge_cases() {
        let trades: Vec<tr_engine::Trade> = (0..20)
            .map(|i| tr_engine::Trade {
                entry_time: (100 + i * 10).to_string(),
                exit_time: (105 + i * 10).to_string(),
                entry_price: 50_000.0,
                exit_price: 50_500.0,
                qty: 0.01,
                gross_pnl: if i % 3 == 0 { -1.0 } else { 2.0 },
                costs: 0.0,
                net_pnl: if i % 3 == 0 { -1.0 } else { 2.0 },
                return_pct: if i % 3 == 0 { -0.5 } else { 1.0 },
                reason: "tp".to_string(),
                strategy_snapshot: None,
            })
            .collect();
        let mut res = tr_engine::BacktestResult {
            symbol: "BTCUSDT".to_string(),
            interval: 15,
            params: tr_engine::StrategyParams::default(),
            trades,
            total_return_pct: 12.0,
            win_rate: 70.0,
            profit_factor: 2.0,
            max_drawdown: 2.0,
            total_trades: 20,
            sharpe: 1.5,
            ending_equity: 112.0,
            funding_pnl: 0.0,
            opportunity_count: 20,
        };
        let (pnl, pf, wr, dd, tc, score) = compute_strategy_library_metrics(&res);
        assert!(pnl > 0.0);
        assert!(pf > 1.0);
        assert_eq!(wr, 70.0);
        assert_eq!(dd, 2.0);
        assert_eq!(tc, 20);
        let expected = (12.0 / 5.0) * (20.0 / 30.0) * 0.70;
        assert!((score - expected).abs() < 1e-9);

        // Ineligible (> 4.99% DD) must score 0.0
        res.max_drawdown = 8.0;
        let (_, _, _, _, _, inelig_score) = compute_strategy_library_metrics(&res);
        assert_eq!(inelig_score, 0.0);
    }

    #[test]
    fn has_both_long_and_short_legs_enforces_combined_requirement() {
        let make_leg_trade = |dir: tr_engine::TradeDirection| tr_engine::Trade {
            entry_time: "100".to_string(),
            exit_time: "200".to_string(),
            entry_price: 50_000.0,
            exit_price: 50_500.0,
            qty: 0.01,
            gross_pnl: 5.0,
            costs: 0.0,
            net_pnl: 5.0,
            return_pct: 1.0,
            reason: "tp".to_string(),
            strategy_snapshot: Some(tr_engine::model::TradeStrategySnapshot {
                symbol: "BTCUSDT".to_string(),
                interval: 15,
                params: tr_engine::StrategyParams {
                    direction: dir,
                    ..tr_engine::StrategyParams::default()
                },
                target_cap_pct: 5.0,
                stop_cap_pct: 2.0,
                signal_time: Some(100),
            }),
        };
        let mut res = tr_engine::BacktestResult {
            symbol: "BTCUSDT".to_string(),
            interval: 15,
            params: tr_engine::StrategyParams::default(),
            trades: vec![make_leg_trade(tr_engine::TradeDirection::Long)],
            total_return_pct: 5.0,
            win_rate: 100.0,
            profit_factor: 99.0,
            max_drawdown: 1.0,
            total_trades: 1,
            sharpe: 1.0,
            ending_equity: 105.0,
            funding_pnl: 0.0,
            opportunity_count: 1,
        };
        assert!(!has_both_long_and_short_legs(&res));
        res.trades.push(make_leg_trade(tr_engine::TradeDirection::Short));
        assert!(has_both_long_and_short_legs(&res));
    }

    #[test]
    fn retest_and_compete_archived_strategies_replaces_weaker_winner_and_refreshes_sqlite() {
        let dir = std::env::temp_dir().join(format!(
            "bybit_backtester_retest_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let db_path = dir.join("test_library.sqlite");
        let _ = std::fs::remove_file(&db_path);

        // Build 120 30m bars with alternating up/down swings so both LONG and SHORT legs fire.
        let mut candles = Vec::new();
        let mut price = 50_000.0_f64;
        for i in 0..120 {
            let phase = (i as f64 / 8.0).sin();
            let delta = phase * 350.0;
            let open = price;
            let close = (open + delta).max(10_000.0);
            let high = open.max(close) + 120.0;
            let low = open.min(close) - 120.0;
            candles.push(tr_core::Bar {
                ts: 1_700_000_000 + (i as i64) * 1800,
                open,
                high,
                low,
                close,
                volume: 200.0,
            });
            price = close;
        }

        let mut long_p = tr_engine::AlternativeGridParams::default();
        long_p.direction = tr_engine::TradeDirection::Long;
        let mut short_p = tr_engine::AlternativeGridParams::default();
        short_p.direction = tr_engine::TradeDirection::Short;

        let entry = tr_engine::StrategyLibraryEntry {
            id: "archived-test-30m".to_string(),
            symbol: "BTCUSDT".to_string(),
            interval_minutes: 30,
            direction: "combined".to_string(),
            regime: "All".to_string(),
            entry_summary: "test".to_string(),
            exit_summary: "test".to_string(),
            net_pnl: -999.0,
            profit_factor: 0.0,
            win_rate: 0.0,
            max_drawdown_pct: 99.0,
            trade_count: 0,
            score: 0.0,
            params_json: serde_json::to_string(&serde_json::json!({
                "long_params": long_p,
                "short_params": short_p,
                "long_allocation": 0.95,
                "short_allocation": 0.95,
            }))
            .unwrap(),
            source: "unit_test".to_string(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            updated_at: "2026-01-01T00:00:00Z".to_string(),
        };
        tr_engine::upsert_strategy(&db_path, &entry).unwrap();

        let mut report = make_mock_report(30, 10.0, -5.0, 20.0);
        report.config.warmup_start = 20;
        report.combined_long_short = None;

        let _cands = retest_and_compete_archived_strategies(&db_path, 30, &candles, &mut report);

        // SQLite entry must have been refreshed (updated_at changed from 2026-01-01).
        let refreshed = tr_engine::strategy_library::list_strategies(&db_path, None, 10).unwrap();
        assert_eq!(refreshed.len(), 1);
        assert_ne!(refreshed[0].updated_at, "2026-01-01T00:00:00Z");

        // Cleanup
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_best_archived_seed_selects_highest_scoring_for_interval() {
        let dir = std::env::temp_dir().join(format!(
            "backtester_seed_test_{}_{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("bars.sqlite3");
        tr_engine::init_strategy_library(&db_path).unwrap();

        let mut low_p = tr_engine::AlternativeGridParams::default();
        low_p.levels = 2;
        low_p.direction = tr_engine::TradeDirection::Long;
        let mut high_p = tr_engine::AlternativeGridParams::default();
        high_p.levels = 4;
        high_p.direction = tr_engine::TradeDirection::Long;
        let mut other_tf_p = tr_engine::AlternativeGridParams::default();
        other_tf_p.levels = 6;
        other_tf_p.direction = tr_engine::TradeDirection::Long;

        let make_entry = |id: &str, interval: u32, score: f64, lp: &tr_engine::AlternativeGridParams| {
            tr_engine::StrategyLibraryEntry {
                id: id.to_string(),
                symbol: "BTCUSDT".to_string(),
                interval_minutes: interval,
                direction: "combined".to_string(),
                regime: "All".to_string(),
                entry_summary: "test".to_string(),
                exit_summary: "test".to_string(),
                net_pnl: 100.0,
                profit_factor: 1.5,
                win_rate: 60.0,
                max_drawdown_pct: 2.5,
                trade_count: 15,
                score,
                params_json: serde_json::to_string(&serde_json::json!({
                    "long_params": lp,
                    "short_params": lp,
                    "long_allocation": 0.95,
                    "short_allocation": 0.95,
                }))
                .unwrap(),
                source: "unit_test".to_string(),
                created_at: "2026-01-01T00:00:00Z".to_string(),
                updated_at: "2026-01-01T00:00:00Z".to_string(),
            }
        };

        tr_engine::upsert_strategy(&db_path, &make_entry("m30-low", 30, 1.2, &low_p)).unwrap();
        tr_engine::upsert_strategy(&db_path, &make_entry("m30-high", 30, 4.5, &high_p)).unwrap();
        tr_engine::upsert_strategy(&db_path, &make_entry("m15-top", 15, 9.9, &other_tf_p)).unwrap();

        let seed_30 = load_best_archived_seed_for_interval(&db_path, 30).unwrap();
        assert_eq!(seed_30.levels, 4);
        assert_eq!(seed_30.direction, tr_engine::TradeDirection::Combined);

        let seed_15 = load_best_archived_seed_for_interval(&db_path, 15).unwrap();
        assert_eq!(seed_15.levels, 6);

        assert!(load_best_archived_seed_for_interval(&db_path, 5).is_none());

        // Regression test: even when >200 higher-scoring 30m entries exist, 5m seed is still found.
        let mut batch = Vec::new();
        for i in 0..250 {
            batch.push(make_entry(&format!("m30-bulk-{i}"), 30, 50.0 + i as f64, &high_p));
        }
        let mut m5_p = tr_engine::AlternativeGridParams::default();
        m5_p.levels = 5;
        m5_p.direction = tr_engine::TradeDirection::Long;
        batch.push(make_entry("m5-valid", 5, 1.5, &m5_p));
        tr_engine::upsert_strategies_batch(&db_path, &batch).unwrap();

        let seed_5 = load_best_archived_seed_for_interval(&db_path, 5).unwrap();
        assert_eq!(seed_5.levels, 5);
        assert_eq!(seed_5.direction, tr_engine::TradeDirection::Combined);

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
