//! Lightweight JEPA-style latent-embedding market regime & anomaly detector.
//!
//! Surfaces `regime`, `anomaly_alert`, and `prediction_error` for regime
//! telemetry and `STAND_DOWN` gating, aligned with `jepa_analyzer::tag_candles_jepa`.

use serde::{Deserialize, Serialize};
use tr_core::bar::Bar;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JepaRegimeSnapshot {
    pub regime: String,
    pub anomaly_alert: bool,
    pub prediction_error: f64,
    #[serde(default)]
    pub weak_candle: bool,
    #[serde(default)]
    pub climax_exhaustion: bool,
    #[serde(default)]
    pub candle_conviction_score: f64,
    #[serde(default)]
    pub adaptive_conviction_floor: f64,
    #[serde(default)]
    pub candle_body_ratio: f64,
    #[serde(default)]
    pub candle_range_atr: f64,
    #[serde(default)]
    pub candle_rel_volume: f64,
}

impl Default for JepaRegimeSnapshot {
    fn default() -> Self {
        Self {
            regime: "Unknown".to_string(),
            anomaly_alert: false,
            prediction_error: 0.0,
            weak_candle: false,
            climax_exhaustion: false,
            candle_conviction_score: 0.0,
            adaptive_conviction_floor: 0.0,
            candle_body_ratio: 0.0,
            candle_range_atr: 0.0,
            candle_rel_volume: 0.0,
        }
    }
}

/// Evaluates market regime and latent prediction-error anomaly from closed bars.
/// Returns `None` if fewer than 16 bars are available.
///
/// Unified with `jepa_analyzer::tag_candles_jepa` so `regime`, `prediction_error`,
/// `anomaly_alert`, and candle conviction telemetry match `jepa_playbook` identically.
pub fn evaluate_jepa_regime(bars: &[Bar]) -> Option<JepaRegimeSnapshot> {
    const MIN_BARS: usize = 16;

    if bars.len() < MIN_BARS {
        return None;
    }

    let tags = crate::jepa_analyzer::tag_candles_jepa(bars);
    let last_tag = tags.last()?;

    let anomaly_alert = last_tag.prediction_error > 1.25;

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
    })
}
