//! JEPA Regime Playbook & Markov Transition Engine.
//!
//! Computes strictly causal regime dynamics (empirical 4x4 Markov transition
//! matrix, episode durations, stay/switch probabilities) from `tag_candles_jepa`
//! and pairs each regime with its best-performing combined LONG+SHORT specialist
//! strategy from a `StagedResearchReport`.

use crate::alternative_grid::AlternativeGridParams;
use crate::jepa_analyzer::{JepaBarTag, JepaRegime, tag_candles_jepa};
use crate::model::Trade;
use crate::staged_research::StagedResearchReport;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use tr_core::Bar;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegimeDynamics {
    #[serde(default)]
    pub bar_count: usize,
    #[serde(default)]
    pub bar_share_pct: f64,
    #[serde(default)]
    pub episode_count: usize,
    #[serde(default)]
    pub avg_duration_bars: f64,
    #[serde(default)]
    pub median_duration_bars: f64,
    #[serde(default)]
    pub max_duration_bars: usize,
    #[serde(default)]
    pub transition_probs: HashMap<String, f64>,
    #[serde(default)]
    pub stay_probability: f64,
    #[serde(default)]
    pub switch_probability: f64,
    #[serde(default)]
    pub most_likely_next_regime: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeStrategySpecialist {
    pub candidate_id: String,
    pub trade_count: usize,
    pub win_rate: f64,
    pub net_pnl: f64,
    pub profit_factor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_params: Option<AlternativeGridParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimePlaybookEntry {
    pub regime: String,
    #[serde(default)]
    pub dynamics: RegimeDynamics,
    #[serde(default)]
    pub specialist: Option<RegimeStrategySpecialist>,
    #[serde(default)]
    pub recommended_action: String,
    #[serde(default)]
    pub best_params: Option<AlternativeGridParams>,
}

impl RegimePlaybookEntry {
    pub fn is_stand_down(&self) -> bool {
        self.recommended_action
            .trim()
            .eq_ignore_ascii_case("STAND_DOWN")
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegimeSwitchedBacktestSummary {
    pub trade_count: usize,
    pub long_trades: usize,
    pub short_trades: usize,
    pub win_rate: f64,
    pub net_pnl: f64,
    pub total_return_pct: f64,
    pub max_drawdown_pct: f64,
    pub profit_factor: f64,
    pub regimes_traded: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissedOpportunityWindow {
    pub start_ts: i64,
    pub end_ts: i64,
    pub bar_count: usize,
    pub price_swing_pct: f64,
    pub dominant_regime: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComplementarySpecialist {
    pub candidate_id: String,
    pub trade_count: usize,
    pub win_rate: f64,
    pub incremental_net_pnl: f64,
    pub profit_factor: f64,
    pub covered_windows: usize,
    pub target_regimes: Vec<String>,
    pub long_params: AlternativeGridParams,
    pub short_params: AlternativeGridParams,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JepaRegimePlaybook {
    #[serde(default)]
    pub generated_at_ts: i64,
    #[serde(default)]
    pub interval_minutes: usize,
    #[serde(default)]
    pub current_regime: String,
    #[serde(default)]
    pub current_regime_run_bars: usize,
    #[serde(default)]
    pub expected_remaining_bars: f64,
    #[serde(default, alias = "entries")]
    pub regimes: Vec<RegimePlaybookEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regime_switched_backtest: Option<RegimeSwitchedBacktestSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missed_opportunity_windows: Vec<MissedOpportunityWindow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complementary_specialist: Option<ComplementarySpecialist>,
}

impl JepaRegimePlaybook {
    /// Looks up the playbook entry for `regime_label` using case-insensitive,
    /// separator-normalized matching (e.g. `"Trending Up"` matches `"trending_up"`,
    /// `"Mean-Reverting"` matches `"mean_reverting"`, `"High-Vol Chop"` matches
    /// `"high_vol_chop"`).
    pub fn entry_for_regime<'a>(&'a self, regime_label: &str) -> Option<&'a RegimePlaybookEntry> {
        let target = normalize_regime_label(regime_label);
        if target.is_empty() {
            return None;
        }
        self.regimes
            .iter()
            .find(|entry| normalize_regime_label(&entry.regime) == target)
    }

    /// Returns `true` if the playbook explicitly recommends `STAND_DOWN` for `regime_label`.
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

/// Loads and parses `jepa_regime_playbook.json` from `path`.
/// Returns `None` if the file does not exist or cannot be parsed.
pub fn load_jepa_regime_playbook(path: &Path) -> Option<JepaRegimePlaybook> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<JepaRegimePlaybook>(&raw).ok()
}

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
        .map(|ts| {
            if ts > 1_000_000_000_000 {
                ts / 1000
            } else {
                ts
            }
        })
        .or_else(|| {
            chrono::DateTime::parse_from_rfc3339(raw)
                .ok()
                .map(|dt| dt.timestamp())
        })
        .unwrap_or(0)
}

fn median_usize(values: &[usize]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid] as f64
    } else {
        (sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0
    }
}

/// Computes causal regime dynamics and empirical 4x4 Markov transition matrix
/// from a sequence of `JepaBarTag`s.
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
        episodes.entry(current).or_default().push(run_len);
    }

    let mut out = HashMap::new();
    for from in JepaRegime::all() {
        let bar_count = *bar_counts.get(&from).unwrap_or(&0);
        let bar_share_pct = if total_bars > 0 {
            (bar_count as f64 / total_bars as f64) * 100.0
        } else {
            0.0
        };

        let ep = episodes.get(&from).map(|v| v.as_slice()).unwrap_or(&[]);
        let episode_count = ep.len();
        let avg_duration_bars = if episode_count > 0 {
            ep.iter().sum::<usize>() as f64 / episode_count as f64
        } else {
            0.0
        };
        let median_duration_bars = median_usize(ep);
        let max_duration_bars = ep.iter().copied().max().unwrap_or(0);

        let outgoing_total: usize = JepaRegime::all()
            .iter()
            .map(|&to| *transitions.get(&(from, to)).unwrap_or(&0))
            .sum();

        let mut transition_probs = HashMap::with_capacity(4);
        if outgoing_total > 0 {
            for to in JepaRegime::all() {
                let c = *transitions.get(&(from, to)).unwrap_or(&0);
                transition_probs.insert(to.label().to_string(), c as f64 / outgoing_total as f64);
            }
        } else {
            // Unobserved or terminal-only state: absorbing self-transition so rows sum to 1.0.
            for to in JepaRegime::all() {
                let p = if to == from { 1.0 } else { 0.0 };
                transition_probs.insert(to.label().to_string(), p);
            }
        }

        let stay_probability = *transition_probs.get(from.label()).unwrap_or(&0.0);
        let switch_probability = (1.0 - stay_probability).clamp(0.0, 1.0);

        let mut most_likely_next = from;
        let mut best_prob = -1.0_f64;
        for to in JepaRegime::all() {
            let p = *transition_probs.get(to.label()).unwrap_or(&0.0);
            if p > best_prob {
                best_prob = p;
                most_likely_next = to;
            }
        }

        out.insert(
            from,
            RegimeDynamics {
                bar_count,
                bar_share_pct,
                episode_count,
                avg_duration_bars,
                median_duration_bars,
                max_duration_bars,
                transition_probs,
                stay_probability,
                switch_probability,
                most_likely_next_regime: most_likely_next.label().to_string(),
            },
        );
    }

    out
}

fn score_trades_by_regime(
    trades: &[Trade],
    tags: &[JepaBarTag],
    ts_to_idx: &HashMap<i64, usize>,
) -> HashMap<JepaRegime, (usize, usize, f64, f64, f64)> {
    // (trade_count, win_count, net_pnl, gross_profit, gross_loss)
    let mut acc: HashMap<JepaRegime, (usize, usize, f64, f64, f64)> = HashMap::new();
    if tags.is_empty() {
        return acc;
    }

    let bar_step = tags
        .windows(2)
        .filter_map(|w| {
            let d = (w[1].ts - w[0].ts).abs();
            (d > 0).then_some(d)
        })
        .min()
        .unwrap_or(1800);
    let max_gap = bar_step.saturating_mul(2);

    for trade in trades {
        let entry_ts = parse_trade_ts(&trade.entry_time);
        if entry_ts <= 0 {
            continue;
        }
        let tag_opt = ts_to_idx
            .get(&entry_ts)
            .and_then(|&idx| tags.get(idx))
            .or_else(|| {
                tags.iter()
                    .min_by_key(|t| (t.ts - entry_ts).abs())
                    .filter(|t| (t.ts - entry_ts).abs() <= max_gap)
            });
        if let Some(tag) = tag_opt {
            let entry = acc.entry(tag.regime).or_insert((0, 0, 0.0, 0.0, 0.0));
            entry.0 += 1;
            if trade.net_pnl > 0.0 {
                entry.1 += 1;
                entry.3 += trade.net_pnl;
            } else if trade.net_pnl < 0.0 {
                entry.4 += trade.net_pnl.abs();
            }
            entry.2 += trade.net_pnl;
        }
    }
    acc
}

fn compute_profit_factor(gross_profit: f64, gross_loss: f64) -> f64 {
    if gross_loss > 0.0 {
        gross_profit / gross_loss
    } else if gross_profit > 0.0 {
        99.99
    } else {
        0.0
    }
}

fn build_playbook_from_tags(
    tags: &[JepaBarTag],
    candles: Option<&[Bar]>,
    interval_minutes: usize,
    report: &StagedResearchReport,
    extra_candidates: &[(String, AlternativeGridParams, AlternativeGridParams, Vec<Trade>)],
) -> JepaRegimePlaybook {
    let dynamics_map = compute_regime_dynamics(tags);

    let mut ts_to_idx: HashMap<i64, usize> = HashMap::with_capacity(tags.len());
    for (idx, tag) in tags.iter().enumerate() {
        ts_to_idx.insert(tag.ts, idx);
    }

    // Only pool combined LONG+SHORT candidates — never promote single-direction
    // candidates (short_params: None) into jepa_regime_playbook.json.
    let mut candidates: Vec<(
        String,
        AlternativeGridParams,
        Option<AlternativeGridParams>,
        &[Trade],
    )> = Vec::new();
    if let Some(cls) = report.combined_long_short.as_ref() {
        candidates.push((
            format!(
                "combined:{}+{}",
                cls.best_long_candidate_id, cls.best_short_candidate_id
            ),
            cls.long_params.clone(),
            Some(cls.short_params.clone()),
            &cls.result.trades,
        ));
    }
    for (cand_id, long_p, short_p, trades) in extra_candidates {
        if !trades.is_empty() {
            candidates.push((
                cand_id.clone(),
                long_p.clone(),
                Some(short_p.clone()),
                trades.as_slice(),
            ));
        }
    }

    let mut best_by_regime: HashMap<
        JepaRegime,
        (RegimeStrategySpecialist, AlternativeGridParams),
    > = HashMap::new();

    for (cand_id, params, short_params, trades) in &candidates {
        let regime_scores = score_trades_by_regime(trades, tags, &ts_to_idx);
        for (regime, (trade_count, win_count, net_pnl, gross_profit, gross_loss)) in regime_scores {
            if trade_count == 0 {
                continue;
            }
            let win_rate = (win_count as f64 / trade_count as f64) * 100.0;
            let profit_factor = compute_profit_factor(gross_profit, gross_loss);
            let spec = RegimeStrategySpecialist {
                candidate_id: cand_id.clone(),
                trade_count,
                win_rate,
                net_pnl,
                profit_factor,
                short_params: short_params.clone(),
            };

            let effective_pnl = |s: &RegimeStrategySpecialist| -> f64 {
                if s.net_pnl > 0.0 {
                    let n = s.trade_count as f64;
                    s.net_pnl * (n / (n + 4.0))
                } else {
                    s.net_pnl
                }
            };
            let replace = match best_by_regime.get(&regime) {
                None => true,
                Some((cur, _)) => {
                    let spec_tradable =
                        spec.net_pnl > 0.0 && spec.win_rate >= 50.0 && spec.trade_count >= 2;
                    let cur_tradable =
                        cur.net_pnl > 0.0 && cur.win_rate >= 50.0 && cur.trade_count >= 2;
                    if spec_tradable != cur_tradable {
                        spec_tradable
                    } else {
                        effective_pnl(&spec)
                            .total_cmp(&effective_pnl(cur))
                            .then_with(|| spec.net_pnl.total_cmp(&cur.net_pnl))
                            .then_with(|| spec.win_rate.total_cmp(&cur.win_rate))
                            .then_with(|| spec.profit_factor.total_cmp(&cur.profit_factor))
                            .is_gt()
                    }
                }
            };

            if replace {
                best_by_regime.insert(regime, (spec, params.clone()));
            }
        }
    }

    let (current_regime_enum, current_regime_run_bars) = if let Some(last) = tags.last() {
        let target = last.regime;
        let run = tags
            .iter()
            .rev()
            .take_while(|t| t.regime == target)
            .count();
        (target, run)
    } else {
        (JepaRegime::MeanReverting, 0)
    };

    let expected_remaining_bars = dynamics_map
        .get(&current_regime_enum)
        .map(|d| (d.avg_duration_bars - current_regime_run_bars as f64).max(0.0))
        .unwrap_or(0.0);

    let mut regimes = Vec::with_capacity(4);
    for regime in JepaRegime::all() {
        let dynamics = dynamics_map
            .get(&regime)
            .cloned()
            .unwrap_or_else(|| RegimeDynamics {
                bar_count: 0,
                bar_share_pct: 0.0,
                episode_count: 0,
                avg_duration_bars: 0.0,
                median_duration_bars: 0.0,
                max_duration_bars: 0,
                transition_probs: HashMap::new(),
                stay_probability: 1.0,
                switch_probability: 0.0,
                most_likely_next_regime: regime.label().to_string(),
            });

        let (specialist, best_params, recommended_action) =
            if let Some((spec, params)) = best_by_regime.remove(&regime) {
                let action = if spec.net_pnl > 0.0 && spec.win_rate >= 50.0 && spec.trade_count >= 2
                {
                    "TRADE".to_string()
                } else {
                    "STAND_DOWN".to_string()
                };
                (Some(spec), Some(params), action)
            } else {
                (None, None, "STAND_DOWN".to_string())
            };

        regimes.push(RegimePlaybookEntry {
            regime: regime.label().to_string(),
            dynamics,
            specialist,
            recommended_action,
            best_params,
        });
    }

    // Compute causal, non-overlapping Regime-Switched Backtest Replay across all TRADE regimes
    let mut routed_trades: Vec<(i64, i64, f64, bool, String)> = Vec::new();
    let max_gap = tags
        .windows(2)
        .map(|w| (w[1].ts - w[0].ts).abs())
        .filter(|&d| d > 0)
        .min()
        .unwrap_or(900)
        .saturating_mul(2);
    for entry in &regimes {
        if entry.is_stand_down() {
            continue;
        }
        let Some(spec) = entry.specialist.as_ref() else {
            continue;
        };
        if let Some((_, _, _, trades)) = candidates.iter().find(|(id, _, _, _)| id == &spec.candidate_id) {
            for tr in *trades {
                let et = parse_trade_ts(&tr.entry_time);
                if et <= 0 {
                    continue;
                }
                let xt_raw = parse_trade_ts(&tr.exit_time);
                let xt = if xt_raw > 0 { xt_raw } else { et };
                let tag_opt = ts_to_idx.get(&et).map(|&idx| &tags[idx]).or_else(|| {
                    tags.iter()
                        .min_by_key(|t| (t.ts - et).abs())
                        .filter(|t| (t.ts - et).abs() <= max_gap)
                });
                if let Some(tag) = tag_opt
                    && normalize_regime_label(tag.regime.label())
                        == normalize_regime_label(&entry.regime)
                {
                    let is_short = tr
                        .strategy_snapshot
                        .as_ref()
                        .is_some_and(|s| s.params.direction == crate::model::TradeDirection::Short);
                    routed_trades.push((et, xt, tr.net_pnl, is_short, entry.regime.clone()));
                }
            }
        }
    }
    routed_trades.sort_by_key(|(et, xt, _, _, _)| (*et, *xt));

    let starting_capital = if report.config.capital.is_finite() && report.config.capital > 0.0 {
        report.config.capital
    } else {
        100.0
    };
    let cooldown_secs = (interval_minutes.max(1) as i64)
        .saturating_mul(60)
        .saturating_mul(crate::alternative_grid::POST_EXIT_COOLDOWN_BARS as i64);
    let mut equity = starting_capital;
    let mut peak = starting_capital;
    let mut max_dd_pct = 0.0f64;
    let mut last_exit_ts: Option<i64> = None;
    let mut trade_count = 0usize;
    let mut long_trades = 0usize;
    let mut short_trades = 0usize;
    let mut wins = 0usize;
    let mut gross_profit = 0.0f64;
    let mut gross_loss = 0.0f64;
    let mut regimes_set: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    let mut last_entry_ts: Option<i64> = None;
    let mut primary_intervals: Vec<(i64, i64)> = Vec::new();
    let mut accepted_routed: Vec<(i64, i64, f64, bool, String)> = Vec::new();
    for (et, xt, pnl, is_short, reg_label) in routed_trades {
        if !pnl.is_finite() {
            continue;
        }
        let same_campaign = last_entry_ts == Some(et);
        if !same_campaign && last_exit_ts.is_some_and(|lx| et < lx.saturating_add(cooldown_secs)) {
            continue;
        }
        let exit_ts = xt.max(et);
        last_entry_ts = Some(et);
        if same_campaign {
            last_exit_ts = Some(last_exit_ts.unwrap_or(exit_ts).max(exit_ts));
            if let Some(last_iv) = primary_intervals.last_mut() {
                last_iv.1 = last_iv.1.max(exit_ts);
            }
        } else {
            last_exit_ts = Some(exit_ts);
            primary_intervals.push((et, exit_ts));
        }
        accepted_routed.push((et, xt, pnl, is_short, reg_label));
    }

    // Detect untraded "missed opportunity" swing windows where primary playbook was flat.
    let mut missed_opportunity_windows: Vec<MissedOpportunityWindow> = Vec::new();
    if let Some(bars) = candles {
        if bars.len() == tags.len() && !bars.is_empty() {
            let is_covered = |ts: i64| -> bool {
                primary_intervals.iter().any(|&(s, e)| ts >= s && ts <= e)
            };
            let mut idx = crate::staged_research::STAGED_RESEARCH_WARMUP_START.min(bars.len());
            while idx < bars.len() {
                if is_covered(bars[idx].ts) {
                    idx += 1;
                    continue;
                }
                let start = idx;
                let mut min_low = bars[idx].low;
                let mut max_high = bars[idx].high;
                let mut reg_counts: HashMap<JepaRegime, usize> = HashMap::new();
                while idx < bars.len() && !is_covered(bars[idx].ts) {
                    if bars[idx].low < min_low {
                        min_low = bars[idx].low;
                    }
                    if bars[idx].high > max_high {
                        max_high = bars[idx].high;
                    }
                    *reg_counts.entry(tags[idx].regime).or_insert(0) += 1;
                    idx += 1;
                }
                let bar_count = idx - start;
                let swing_pct = if min_low > 0.0 {
                    ((max_high - min_low) / min_low) * 100.0
                } else {
                    0.0
                };
                if bar_count >= 24 && swing_pct >= 1.0 {
                    let dominant = JepaRegime::all()
                        .into_iter()
                        .filter_map(|r| reg_counts.get(&r).copied().map(|c| (r, c)))
                        .max_by_key(|&(_, c)| c)
                        .map(|(r, _)| r.label().to_string())
                        .unwrap_or_else(|| "Mean-Reverting".to_string());
                    missed_opportunity_windows.push(MissedOpportunityWindow {
                        start_ts: bars[start].ts,
                        end_ts: bars[idx - 1].ts,
                        bar_count,
                        price_swing_pct: swing_pct,
                        dominant_regime: dominant,
                    });
                }
            }
        }
    }

    // Score Combined Long+Short candidates strictly on non-overlapping trades inside
    // missed opportunity windows to find a complementary specialist.
    let mut complementary_specialist: Option<ComplementarySpecialist> = None;
    let mut comp_trades_to_merge: Vec<(i64, i64, f64, bool, String)> = Vec::new();
    if !missed_opportunity_windows.is_empty() {
        let mut best_comp: Option<(ComplementarySpecialist, Vec<(i64, i64, f64, bool, String)>)> =
            None;
        for (cand_id, long_p, short_opt, trades) in &candidates {
            let Some(short_p) = short_opt.as_ref() else {
                continue;
            };
            let mut inc_trades: Vec<(i64, i64, f64, bool, String)> = Vec::new();
            let mut covered_win_indices: std::collections::BTreeSet<usize> =
                std::collections::BTreeSet::new();
            let mut target_regimes_set: std::collections::BTreeSet<String> =
                std::collections::BTreeSet::new();
            let mut inc_wins = 0usize;
            let mut inc_net = 0.0f64;
            let mut inc_gp = 0.0f64;
            let mut inc_gl = 0.0f64;

            for t in *trades {
                let et = parse_trade_ts(&t.entry_time);
                if et <= 0 {
                    continue;
                }
                let xt = parse_trade_ts(&t.exit_time).max(et);
                if !t.net_pnl.is_finite() {
                    continue;
                }
                // Must not overlap any primary trade or violate the post-exit cooldown.
                if primary_intervals.iter().any(|&(ps, pe)| {
                    et < pe.saturating_add(cooldown_secs) && ps < xt.saturating_add(cooldown_secs)
                }) {
                    continue;
                }
                // Must fall inside a detected missed-opportunity window.
                let Some((w_idx, win)) = missed_opportunity_windows
                    .iter()
                    .enumerate()
                    .find(|(_, w)| et >= w.start_ts && et <= w.end_ts)
                else {
                    continue;
                };
                covered_win_indices.insert(w_idx);
                target_regimes_set.insert(win.dominant_regime.clone());
                let is_short = t
                    .strategy_snapshot
                    .as_ref()
                    .map(|s| matches!(s.params.direction, crate::model::TradeDirection::Short))
                    .unwrap_or(false);
                if t.net_pnl > 0.0 {
                    inc_wins += 1;
                    inc_gp += t.net_pnl;
                } else {
                    inc_gl += t.net_pnl.abs();
                }
                inc_net += t.net_pnl;
                inc_trades.push((et, xt, t.net_pnl, is_short, win.dominant_regime.clone()));
            }

            if inc_trades.len() >= 2 && inc_net > 0.0 {
                let wr = (inc_wins as f64 / inc_trades.len() as f64) * 100.0;
                if wr >= 50.0 {
                    let pf = compute_profit_factor(inc_gp, inc_gl);
                    let spec = ComplementarySpecialist {
                        candidate_id: cand_id.clone(),
                        trade_count: inc_trades.len(),
                        win_rate: wr,
                        incremental_net_pnl: inc_net,
                        profit_factor: pf,
                        covered_windows: covered_win_indices.len(),
                        target_regimes: target_regimes_set.into_iter().collect(),
                        long_params: long_p.clone(),
                        short_params: short_p.clone(),
                    };
                    let better = match best_comp.as_ref() {
                        None => true,
                        Some((cur, _)) => spec
                            .incremental_net_pnl
                            .total_cmp(&cur.incremental_net_pnl)
                            .then_with(|| spec.trade_count.cmp(&cur.trade_count))
                            .is_gt(),
                    };
                    if better {
                        best_comp = Some((spec, inc_trades));
                    }
                }
            }
        }
        if let Some((spec, trades)) = best_comp {
            complementary_specialist = Some(spec);
            comp_trades_to_merge = trades;
        }
    }

    // Merge primary + complementary non-overlapping trades chronologically for causal replay.
    accepted_routed.extend(comp_trades_to_merge);
    accepted_routed.sort_by_key(|t| (t.0, t.1));
    let mut replay_last_entry: Option<i64> = None;
    let mut replay_last_exit: Option<i64> = None;
    for (et, xt, pnl, is_short, reg_label) in accepted_routed {
        if !pnl.is_finite() {
            continue;
        }
        let same_campaign = replay_last_entry == Some(et);
        if !same_campaign
            && replay_last_exit.is_some_and(|lx| et < lx.saturating_add(cooldown_secs))
        {
            continue;
        }
        let exit_ts = xt.max(et);
        replay_last_entry = Some(et);
        replay_last_exit = Some(if same_campaign {
            replay_last_exit.unwrap_or(exit_ts).max(exit_ts)
        } else {
            exit_ts
        });
        trade_count += 1;
        if is_short {
            short_trades += 1;
        } else {
            long_trades += 1;
        }
        if pnl > 0.0 {
            wins += 1;
            gross_profit += pnl;
        } else {
            gross_loss += pnl.abs();
        }
        equity += pnl;
        if equity > peak {
            peak = equity;
        }
        if peak > 0.0 {
            let dd = ((peak - equity) / peak) * 100.0;
            if dd > max_dd_pct {
                max_dd_pct = dd;
            }
        }
        regimes_set.insert(reg_label);
    }

    let regime_switched_backtest = if trade_count > 0 {
        let net_pnl = equity - starting_capital;
        let profit_factor = compute_profit_factor(gross_profit, gross_loss);
        Some(RegimeSwitchedBacktestSummary {
            trade_count,
            long_trades,
            short_trades,
            win_rate: (wins as f64 / trade_count as f64) * 100.0,
            net_pnl,
            total_return_pct: (net_pnl / starting_capital) * 100.0,
            max_drawdown_pct: max_dd_pct,
            profit_factor,
            regimes_traded: regimes_set.into_iter().collect(),
        })
    } else {
        None
    };

    let generated_at_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    JepaRegimePlaybook {
        generated_at_ts,
        interval_minutes,
        current_regime: current_regime_enum.label().to_string(),
        current_regime_run_bars,
        expected_remaining_bars,
        regimes,
        regime_switched_backtest,
        missed_opportunity_windows,
        complementary_specialist,
    }
}

/// Builds the complete JEPA Regime Playbook from candles and a `StagedResearchReport`.
pub fn build_jepa_regime_playbook(
    candles: &[Bar],
    interval_minutes: usize,
    report: &StagedResearchReport,
) -> JepaRegimePlaybook {
    let tags = tag_candles_jepa(candles);
    build_playbook_from_tags(&tags, Some(candles), interval_minutes, report, &[])
}

/// Builds the complete JEPA Regime Playbook evaluating both the current run's
/// combined Long+Short winner and any complementary combined Long+Short library
/// candidates replayed on the same candle window.
pub fn build_jepa_regime_playbook_with_candidates(
    candles: &[Bar],
    interval_minutes: usize,
    report: &StagedResearchReport,
    extra_candidates: &[(String, AlternativeGridParams, AlternativeGridParams, Vec<Trade>)],
) -> JepaRegimePlaybook {
    let tags = tag_candles_jepa(candles);
    build_playbook_from_tags(&tags, Some(candles), interval_minutes, report, extra_candidates)
}

/// Persists a `JepaRegimePlaybook` as pretty-printed JSON to `path`.
pub fn save_jepa_regime_playbook(
    playbook: &JepaRegimePlaybook,
    path: &Path,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let json = serde_json::to_string_pretty(playbook)
        .map_err(|e| format!("serialize playbook failed: {e}"))?;
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    if let Err(e) = fs::write(&tmp, &json).and_then(|_| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write playbook failed: {e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::BacktestResult;
    use crate::randomized_research::RandomizedResearchBounds;
    use crate::staged_research::{
        CombinedLongShortReport, StagedResearchConfig, StagedResearchWindow,
    };

    fn make_tag(ts: i64, regime: JepaRegime) -> JepaBarTag {
        JepaBarTag {
            ts,
            regime,
            prediction_error: 0.5,
            ema_slope: 0.0,
            atr_pct: 0.005,
            weak_candle: false,
            climax_exhaustion: false,
            candle_conviction_score: 0.5,
            adaptive_conviction_floor: 0.3,
            body_ratio: 0.5,
            range_atr: 1.0,
            rel_volume: 1.0,
        }
    }

    fn make_trade(ts: i64, net_pnl: f64) -> Trade {
        Trade {
            entry_time: ts.to_string(),
            exit_time: (ts + 1800).to_string(),
            entry_price: 100.0,
            exit_price: 100.0 + net_pnl,
            qty: 1.0,
            gross_pnl: net_pnl,
            costs: 0.0,
            net_pnl,
            return_pct: net_pnl,
            reason: "TEST".into(),
            strategy_snapshot: None,
        }
    }

    fn make_report_with_trades(trades: Vec<Trade>) -> StagedResearchReport {
        let total_trades = trades.len();
        let result = BacktestResult {
            symbol: "BTCUSDT".into(),
            interval: 30,
            params: crate::model::StrategyParams::default(),
            trades,
            total_return_pct: 0.0,
            win_rate: 0.0,
            max_drawdown: 0.0,
            profit_factor: 0.0,
            total_trades,
            sharpe: 0.0,
            ending_equity: 100.0,
            funding_pnl: 0.0,
            opportunity_count: total_trades,
        };
        StagedResearchReport {
            kind: "staged_research".into(),
            run_id: "test-run".into(),
            seed: 1,
            generator_version: "test".into(),
            strategy_spec_hash: "hash".into(),
            bounds: RandomizedResearchBounds::default(),
            config: StagedResearchConfig::default(),
            window: StagedResearchWindow {
                symbol: "BTCUSDT".into(),
                interval_minutes: 30,
                candle_count: 10,
                start_ts: 1000,
                end_ts: 2000,
                candle_data_hash: String::new(),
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
    fn markov_transition_matrix_rows_sum_to_one() {
        let tags = vec![
            make_tag(100, JepaRegime::TrendingUp),
            make_tag(200, JepaRegime::TrendingUp),
            make_tag(300, JepaRegime::MeanReverting),
            make_tag(400, JepaRegime::TrendingDown),
            make_tag(500, JepaRegime::HighVolChop),
            make_tag(600, JepaRegime::TrendingUp),
        ];
        let dynamics = compute_regime_dynamics(&tags);
        for regime in JepaRegime::all() {
            let d = dynamics.get(&regime).expect("regime dynamics present");
            let row_sum: f64 = d.transition_probs.values().sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-9,
                "row sum for {:?} was {}, expected 1.0",
                regime,
                row_sum
            );
            assert!((d.stay_probability + d.switch_probability - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn episode_durations_are_exact() {
        // TrendingUp episodes: [3, 1] -> count=2, avg=2.0, median=2.0, max=3
        // MeanReverting episodes: [2, 4] -> count=2, avg=3.0, median=3.0, max=4
        let tags = vec![
            make_tag(100, JepaRegime::TrendingUp),
            make_tag(200, JepaRegime::TrendingUp),
            make_tag(300, JepaRegime::TrendingUp),
            make_tag(400, JepaRegime::MeanReverting),
            make_tag(500, JepaRegime::MeanReverting),
            make_tag(600, JepaRegime::TrendingUp),
            make_tag(700, JepaRegime::MeanReverting),
            make_tag(800, JepaRegime::MeanReverting),
            make_tag(900, JepaRegime::MeanReverting),
            make_tag(1000, JepaRegime::MeanReverting),
        ];
        let dynamics = compute_regime_dynamics(&tags);

        let up = &dynamics[&JepaRegime::TrendingUp];
        assert_eq!(up.bar_count, 4);
        assert_eq!(up.episode_count, 2);
        assert!((up.avg_duration_bars - 2.0).abs() < 1e-9);
        assert!((up.median_duration_bars - 2.0).abs() < 1e-9);
        assert_eq!(up.max_duration_bars, 3);

        let mr = &dynamics[&JepaRegime::MeanReverting];
        assert_eq!(mr.bar_count, 6);
        assert_eq!(mr.episode_count, 2);
        assert!((mr.avg_duration_bars - 3.0).abs() < 1e-9);
        assert!((mr.median_duration_bars - 3.0).abs() < 1e-9);
        assert_eq!(mr.max_duration_bars, 4);
    }

    #[test]
    fn stand_down_selected_when_regime_has_negative_expectancy() {
        let tags = vec![
            make_tag(1000, JepaRegime::TrendingUp),
            make_tag(2000, JepaRegime::TrendingUp),
            make_tag(3000, JepaRegime::HighVolChop),
            make_tag(4000, JepaRegime::HighVolChop),
        ];
        let trades = vec![
            // TrendingUp: 2 wins -> net_pnl > 0, WR = 100%, trades = 2 -> TRADE
            make_trade(1000, 10.0),
            make_trade(2000, 15.0),
            // HighVolChop: 2 losses -> net_pnl < 0 -> STAND_DOWN
            make_trade(3000, -12.0),
            make_trade(4000, -8.0),
        ];
        let report = make_report_with_trades(trades);
        let playbook = build_playbook_from_tags(&tags, None, 30, &report, &[]);

        let up_entry = playbook
            .regimes
            .iter()
            .find(|r| r.regime == JepaRegime::TrendingUp.label())
            .expect("TrendingUp entry");
        assert_eq!(up_entry.recommended_action, "TRADE");

        let chop_entry = playbook
            .regimes
            .iter()
            .find(|r| r.regime == JepaRegime::HighVolChop.label())
            .expect("HighVolChop entry");
        assert_eq!(chop_entry.recommended_action, "STAND_DOWN");
        assert!(chop_entry.specialist.as_ref().unwrap().net_pnl < 0.0);
    }

    #[test]
    fn regime_switched_backtest_enforces_three_candle_post_exit_cooldown() {
        let interval_min = 15usize;
        let bar_sec = (interval_min as i64) * 60; // 900s
        let t0 = 1_700_000_400i64;
        // Build tags every bar from t0 to t0 + 10 * bar_sec
        let tags: Vec<_> = (0..=10)
            .map(|k| make_tag(t0 + k * bar_sec, JepaRegime::TrendingUp))
            .collect();
        // Trade 1: enters at bar 0, exits at bar 1 (make_trade sets exit = entry + 1800 = bar 2)
        // Let's construct trades with explicit exit_time:
        // Trade 1: bar 0 -> bar 1 (accepted)
        // Trade 2: bar 3 -> bar 4 (only 2 bars after bar 1 exit -> MUST BE REJECTED by 3-bar cooldown)
        // Trade 3: bar 4 -> bar 5 (3 bars after bar 1 exit -> MUST BE ACCEPTED)
        let mut tr1 = make_trade(t0, 10.0);
        tr1.exit_time = (t0 + bar_sec).to_string();
        let mut tr2 = make_trade(t0 + 3 * bar_sec, 12.0);
        tr2.exit_time = (t0 + 4 * bar_sec).to_string();
        let mut tr3 = make_trade(t0 + 4 * bar_sec, 15.0);
        tr3.exit_time = (t0 + 5 * bar_sec).to_string();

        let report = make_report_with_trades(vec![tr1, tr2, tr3]);
        let playbook = build_playbook_from_tags(&tags, None, interval_min, &report, &[]);
        let rsb = playbook
            .regime_switched_backtest
            .expect("regime_switched_backtest should be present");
        // Only tr1 (10.0) and tr3 (15.0) should be accepted; tr2 (12.0) violates the 3-candle cooldown.
        assert_eq!(rsb.trade_count, 2);
        assert!((rsb.net_pnl - 25.0).abs() < 1e-6);
    }

    #[test]
    fn missed_opportunity_dominant_regime_tie_break_is_deterministic() {
        let interval_min = 15usize;
        let bar_sec = (interval_min as i64) * 60;
        let t0 = 1_700_000_400i64;
        // Warmup bars + 30 idle bars: 15 TrendingUp + 15 TrendingDown (exact tie), swing >= 1%.
        let warmup = crate::staged_research::STAGED_RESEARCH_WARMUP_START;
        let total = warmup + 30;
        let mut tags = Vec::with_capacity(total);
        let mut candles = Vec::with_capacity(total);
        for k in 0..total {
            let ts = t0 + (k as i64) * bar_sec;
            let reg = if k < warmup + 15 {
                JepaRegime::TrendingUp
            } else {
                JepaRegime::TrendingDown
            };
            tags.push(make_tag(ts, reg));
            let px = 100.0 + ((k.saturating_sub(warmup)) as f64) * 0.5;
            candles.push(tr_core::Bar {
                ts,
                open: px,
                high: px + 0.5,
                low: px - 0.5,
                close: px,
                volume: 100.0,
            });
        }
        let report = make_report_with_trades(vec![]);
        let first = build_playbook_from_tags(&tags, Some(&candles), interval_min, &report, &[]);
        assert_eq!(first.missed_opportunity_windows.len(), 1);
        let expected_dom = first.missed_opportunity_windows[0].dominant_regime.clone();
        for _ in 0..20 {
            let next = build_playbook_from_tags(&tags, Some(&candles), interval_min, &report, &[]);
            assert_eq!(
                next.missed_opportunity_windows[0].dominant_regime,
                expected_dom
            );
        }
    }

    #[test]
    fn build_playbook_prefers_sample_size_over_tiny_fluke_in_same_regime() {
        let interval_min = 15usize;
        let bar_sec = (interval_min as i64) * 60;
        let t0 = 1_700_000_000i64;
        let tags: Vec<_> = (0..20)
            .map(|k| make_tag(t0 + (k as i64) * bar_sec, JepaRegime::TrendingUp))
            .collect();

        // Candidate A: 2-trade fluke with $100 net PnL -> effective = 100 * (2/6) = 33.33
        let fluke_trades = vec![
            make_trade(t0, 50.0),
            make_trade(t0 + 2 * bar_sec, 50.0),
        ];
        // Candidate B: 10-trade specialist with $90 net PnL -> effective = 90 * (10/14) = 64.29
        let solid_trades: Vec<Trade> = (0..10)
            .map(|k| make_trade(t0 + (k as i64) * bar_sec, 9.0))
            .collect();

        let report = make_report_with_trades(fluke_trades);
        let extra = vec![(
            "solid_10_trades".to_string(),
            AlternativeGridParams::default(),
            AlternativeGridParams::default(),
            solid_trades,
        )];

        let playbook = build_playbook_from_tags(&tags, None, interval_min, &report, &extra);
        let entry = playbook
            .regimes
            .iter()
            .find(|r| r.regime == JepaRegime::TrendingUp.label())
            .expect("TrendingUp entry must be present");
        let winner = entry
            .specialist
            .as_ref()
            .expect("TrendingUp specialist must be present");
        assert_eq!(
            winner.candidate_id, "solid_10_trades",
            "10-trade specialist must beat 2-trade fluke via Bayesian sample-size shrinkage"
        );
    }
}
