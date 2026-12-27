use anyhow::Result;
use tr_core::Timeframe;
use tr_engine::alternative_grid::{run_combined_long_short_replay_range, CombinedLongShortParams};
use tr_engine::jepa_playbook::load_jepa_regime_playbook;

fn main() -> Result<()> {
    let pb_path = std::path::Path::new("config/jepa_regime_playbook.json");
    let pb = load_jepa_regime_playbook(pb_path)
        .ok_or_else(|| anyhow::anyhow!("failed to load config/jepa_regime_playbook.json"))?;

    let comp = pb
        .complementary_specialist
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("no complementary_specialist in playbook"))?;
    let primary_entry = pb
        .entry_for_regime("Trending Up")
        .or_else(|| pb.entry_for_regime("Mean-Reverting"))
        .ok_or_else(|| anyhow::anyhow!("no primary specialist in playbook"))?;
    let prim_long = primary_entry
        .best_params
        .clone()
        .ok_or_else(|| anyhow::anyhow!("no primary long params"))?;
    let prim_short = primary_entry
        .specialist
        .as_ref()
        .and_then(|s| s.short_params.clone())
        .ok_or_else(|| anyhow::anyhow!("no primary short params"))?;

    // Fetch 15 days of 5m candles from Bybit: first 10 days = blind out-of-sample,
    // last 5 days = in-sample window.
    let total_bars = 15 * 24 * 12; // 4320 bars (15 days of 5m)
    let rt = tokio::runtime::Runtime::new()?;
    let raw = rt.block_on(
        tr_data::bybit::BybitClient::new().fetch_recent_candles_for_tf(Timeframe::M5, total_bars),
    )?;
    let now = chrono::Utc::now().timestamp();
    let candles = tr_data::markets::Markets::production_candles_for_tf(Timeframe::M5, &raw, now)?;
    let oos_end = candles.len().saturating_sub(5 * 24 * 12);
    let oos_start = 256.min(oos_end);

    println!(
        "Fetched {} 5m bars | Blind OOS window: bars [{}..{}) ({:.1} days)",
        candles.len(),
        oos_start,
        oos_end,
        (oos_end.saturating_sub(oos_start)) as f64 / 288.0
    );

    let prim_params = CombinedLongShortParams {
        long: prim_long.clone(),
        short: prim_short.clone(),
        long_allocation: prim_long.allocation.unwrap_or(0.95),
        short_allocation: prim_short.allocation.unwrap_or(0.95),
    };
    let comp_params = CombinedLongShortParams {
        long: comp.long_params.clone(),
        short: comp.short_params.clone(),
        long_allocation: comp.long_params.allocation.unwrap_or(0.95),
        short_allocation: comp.short_params.allocation.unwrap_or(0.95),
    };

    let prim_res = run_combined_long_short_replay_range(
        "BTCUSDT",
        5,
        &candles,
        prim_params,
        100.0,
        2.0,
        0.00055,
        oos_start,
        oos_end,
        None,
    )
    .map_err(|e| anyhow::anyhow!(e))?;

    let comp_res = run_combined_long_short_replay_range(
        "BTCUSDT",
        5,
        &candles,
        comp_params,
        100.0,
        2.0,
        0.00055,
        oos_start,
        oos_end,
        None,
    )
    .map_err(|e| anyhow::anyhow!(e))?;

    println!(
        "PRIMARY ONLY (Blind OOS):       return={:.2}% | trades={} | win_rate={:.1}% | max_dd={:.2}%",
        prim_res.total_return_pct,
        prim_res.trades.len(),
        prim_res.win_rate,
        prim_res.max_drawdown
    );
    println!(
        "COMPLEMENTARY ONLY (Blind OOS): return={:.2}% | trades={} | win_rate={:.1}% | max_dd={:.2}%",
        comp_res.total_return_pct,
        comp_res.trades.len(),
        comp_res.win_rate,
        comp_res.max_drawdown
    );

    // Non-overlapping combo merge: keep all primary trades, add complementary trades
    // that do not overlap any primary trade.
    let parse_ts = |s: &str| -> i64 { s.parse::<i64>().unwrap_or(0) };
    let prim_intervals: Vec<(i64, i64)> = prim_res
        .trades
        .iter()
        .map(|t| {
            let e = parse_ts(&t.entry_time);
            let x = parse_ts(&t.exit_time).max(e);
            (e, x)
        })
        .collect();

    let mut merged: Vec<(i64, i64, f64)> = prim_res
        .trades
        .iter()
        .map(|t| {
            let e = parse_ts(&t.entry_time);
            let x = parse_ts(&t.exit_time).max(e);
            (e, x, t.net_pnl)
        })
        .collect();

    let mut added_comp = 0usize;
    for t in &comp_res.trades {
        let e = parse_ts(&t.entry_time);
        let x = parse_ts(&t.exit_time).max(e);
        if !prim_intervals.iter().any(|&(ps, pe)| e <= pe && x >= ps) {
            merged.push((e, x, t.net_pnl));
            added_comp += 1;
        }
    }
    merged.sort_by_key(|t| (t.0, t.1));

    let mut eq = 100.0f64;
    let mut peak = 100.0f64;
    let mut max_dd = 0.0f64;
    let mut wins = 0usize;
    let mut count = 0usize;
    let mut last_x = i64::MIN;
    for (e, x, pnl) in merged {
        if e < last_x || !pnl.is_finite() {
            continue;
        }
        last_x = x;
        count += 1;
        if pnl > 0.0 {
            wins += 1;
        }
        eq += pnl;
        if eq > peak {
            peak = eq;
        }
        let dd = ((peak - eq) / peak) * 100.0;
        if dd > max_dd {
            max_dd = dd;
        }
    }
    let wr = if count > 0 {
        (wins as f64 / count as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "COMBO NON-OVERLAP (Blind OOS):  return={:.2}% | trades={} (+{} comp) | win_rate={:.1}% | max_dd={:.2}%",
        eq - 100.0,
        count,
        added_comp,
        wr,
        max_dd
    );
    Ok(())
}
