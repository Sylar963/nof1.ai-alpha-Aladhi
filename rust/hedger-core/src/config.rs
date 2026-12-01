//! Explicit, serializable measurement configuration, independent of process environment.
use crate::CoreError;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
/// Bounds and thresholds used by the receipt-causal measurement engine.
pub struct Config {
    /// IANA timezone used to resolve local opening-range boundaries.
    pub session_timezone: String,
    /// Local opening time in `HH:MM` form.
    pub range_start: String,
    /// Opening-range duration in minutes; valid values are 1 through 240.
    pub range_minutes: u32,
    /// Maximum age of a price, measured from its original receipt, in seconds.
    pub max_age_s: f64,
    /// Maximum number of prior speed observations retained per horizon.
    pub history_seconds: usize,
    /// Minimum prior observations required before reporting a percentile.
    pub min_baseline_samples: usize,
    /// Maximum accepted gap between trades for opening-range coverage, in seconds.
    pub or_max_gap_s: f64,
    /// Encounter distance band around a level, in basis points.
    pub band_bps: f64,
    /// Minimum encounter dwell time required for a classification, in seconds.
    pub min_dwell_s: f64,
    /// Minimum share of dwell time spent beyond the level band for acceptance.
    pub min_outside_fraction: f64,
    /// Minimum observations required to classify an encounter.
    pub min_encounter_samples: usize,
    /// Maximum encounter measurement duration in seconds.
    pub encounter_timeout_s: f64,
    /// Maximum completed encounter rows retained per source.
    pub recent_encounters: usize,
    /// Number of recent trade identities retained for duplicate suppression.
    pub dedup_capacity: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            session_timezone: "America/Tijuana".into(),
            range_start: "20:00".into(),
            range_minutes: 15,
            max_age_s: 3.0,
            history_seconds: 3600,
            min_baseline_samples: 30,
            or_max_gap_s: 30.0,
            band_bps: 1.0,
            min_dwell_s: 5.0,
            min_outside_fraction: 0.7,
            min_encounter_samples: 3,
            encounter_timeout_s: 120.0,
            recent_encounters: 128,
            dedup_capacity: 8192,
        }
    }
}

impl Config {
    /// Checks timezone, opening-time syntax, numeric bounds, and bounded-history settings.
    ///
    /// Returns [`CoreError::InvalidConfig`](crate::CoreError::InvalidConfig) when a setting is invalid.
    pub fn validate(&self) -> Result<(), CoreError> {
        let invalid = |message: &str| CoreError::InvalidConfig(message.into());
        self.session_timezone
            .parse::<chrono_tz::Tz>()
            .map_err(|_| invalid("unknown timezone"))?;
        if self.range_start.len() != 5
            || chrono::NaiveTime::parse_from_str(&self.range_start, "%H:%M").is_err()
        {
            return Err(invalid("range_start must use HH:MM"));
        }
        if !(1..=240).contains(&self.range_minutes) {
            return Err(invalid("range_minutes must be 1..240"));
        }
        for value in [
            self.max_age_s,
            self.or_max_gap_s,
            self.band_bps,
            self.min_dwell_s,
            self.min_outside_fraction,
            self.encounter_timeout_s,
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(invalid("settings must be finite and positive"));
            }
        }
        if [
            self.history_seconds,
            self.min_baseline_samples,
            self.min_encounter_samples,
            self.recent_encounters,
            self.dedup_capacity,
        ]
        .contains(&0)
            || self.min_baseline_samples > self.history_seconds
            || self.min_outside_fraction > 1.0
        {
            return Err(invalid("invalid bounded history or occupancy"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn defaults_are_valid() {
        assert!(Config::default().validate().is_ok());
    }
    #[test]
    fn rejects_nonfinite_duration() {
        let config = Config {
            max_age_s: f64::INFINITY,
            ..Config::default()
        };
        assert!(config.validate().is_err());
    }
}
