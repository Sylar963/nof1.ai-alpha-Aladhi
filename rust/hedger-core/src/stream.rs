//! Fixed-grid price measurements and prior-only speed percentiles.

use std::{
    collections::{BTreeMap, VecDeque},
    ops::RangeInclusive,
};

use serde::Serialize;

use crate::{Config, HORIZONS, NS};

const GRID_CAPACITY: usize = HORIZONS[HORIZONS.len() - 1] + 1;

/// Measurements for one lookback horizon at the last grid tick.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HorizonView {
    /// Signed logarithmic displacement per second, in basis points.
    pub speed_bps_s: Option<f64>,
    /// Difference between consecutive one-second speed measurements.
    pub acceleration_bps_s2: Option<f64>,
    /// Prior-only percentile of absolute speed, using midpoint ranks for ties.
    pub abs_percentile: Option<f64>,
    /// Earlier observations used for the percentile estimate.
    pub baseline_samples: usize,
    /// Classification or unavailable-data reason, absent when evidence meets the criteria.
    pub reason: Option<String>,
}

impl HorizonView {
    fn unavailable(reason: &str, baseline_samples: usize) -> Self {
        Self {
            speed_bps_s: None,
            acceleration_bps_s2: None,
            abs_percentile: None,
            baseline_samples,
            reason: Some(reason.into()),
        }
    }
}

/// Latest observed price and its measurements at a supplied cursor time.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StreamView {
    /// Validated positive market price used for measurement.
    pub price: Option<f64>,
    /// Native channel, or captured observation kind when absent.
    pub channel: Option<String>,
    /// Availability timestamp of the last accepted price in monotonic nanoseconds.
    pub received_ns: Option<u64>,
    /// Original receipt timestamp of that price in monotonic nanoseconds.
    pub original_receipt_ns: Option<u64>,
    /// Age since original receipt in seconds.
    pub age_s: Option<f64>,
    /// Classification or unavailable-data reason, absent when evidence meets the criteria.
    pub reason: Option<String>,
    /// Number of accepted observations.
    pub samples: u64,
    /// Last sampled whole-second tick in monotonic nanoseconds.
    pub grid_ns: Option<u64>,
    /// Measurements keyed by lookback duration in seconds.
    pub horizons: BTreeMap<String, HorizonView>,
}

#[derive(Clone)]
struct Baseline {
    values: VecDeque<f64>,
    sorted: Vec<f64>,
    capacity: usize,
    minimum: usize,
}

impl Baseline {
    fn new(config: &Config) -> Self {
        Self {
            values: VecDeque::new(),
            sorted: Vec::new(),
            capacity: config.history_seconds,
            minimum: config.min_baseline_samples,
        }
    }

    fn measure(&mut self, value: f64) -> (usize, Option<f64>) {
        let n = self.values.len();
        let mut right = self.sorted.partition_point(|&sample| sample <= value);
        let rank = (n > 0 && n >= self.minimum).then(|| {
            let left = self.sorted.partition_point(|&sample| sample < value);
            50.0 * (left + right) as f64 / n as f64
        });
        if n == self.capacity {
            let Some(oldest) = self.values.pop_front() else {
                return (n, rank);
            };
            let oldest_index = self.sorted.partition_point(|&sample| sample < oldest);
            self.sorted.remove(oldest_index);
            right -= usize::from(oldest_index < right);
        }
        self.values.push_back(value);
        self.sorted.insert(right, value);
        (n, rank)
    }

    fn clear(&mut self) {
        self.values.clear();
        self.sorted.clear();
    }
}

/// Receipt-causal measurements for one quote or trade price stream.
#[derive(Clone)]
pub struct Stream {
    /// Validated positive market price used for measurement.
    pub price: Option<f64>,
    /// Availability timestamp in monotonic nanoseconds.
    pub ns: Option<u64>,
    /// Original receipt timestamp of the current price in monotonic nanoseconds.
    pub original_ns: Option<u64>,
    /// Native channel, or captured observation kind when absent.
    pub channel: Option<String>,
    /// Continuity failure preventing the retained price from establishing speed evidence.
    pub evidence_reason: Option<String>,
    /// Number of accepted observations.
    pub samples: u64,
    /// Measurements keyed by lookback duration in seconds.
    pub horizons: BTreeMap<String, HorizonView>,
    max_age_s: f64,
    max_age_ns: u64,
    grid: VecDeque<f64>,
    grid_second: Option<u64>,
    baselines: [(String, Baseline); HORIZONS.len()],
}

impl Stream {
    /// Creates an empty stream using the engine's validated configuration.
    pub fn new(config: &Config) -> Self {
        Self {
            price: None,
            ns: None,
            original_ns: None,
            channel: None,
            evidence_reason: None,
            samples: 0,
            horizons: HORIZONS
                .into_iter()
                .map(|horizon| {
                    (
                        horizon.to_string(),
                        HorizonView::unavailable("insufficient_coverage", 0),
                    )
                })
                .collect(),
            max_age_s: config.max_age_s,
            max_age_ns: (config.max_age_s * NS as f64) as u64,
            grid: VecDeque::with_capacity(GRID_CAPACITY),
            grid_second: None,
            baselines: HORIZONS.map(|horizon| (horizon.to_string(), Baseline::new(config))),
        }
    }

    fn reset_history(&mut self) {
        self.grid.clear();
        self.grid_second = None;
        for (_, baseline) in &mut self.baselines {
            baseline.clear();
        }
        for horizon in self.horizons.values_mut() {
            *horizon = HorizonView::unavailable("insufficient_coverage", 0);
        }
    }

    fn pending_samples(&self, target_second: u64) -> Option<RangeInclusive<u64>> {
        if self.evidence_reason.is_some() {
            return None;
        }
        let received_ns = self.ns?;
        let expiry = self.original_ns?.saturating_add(self.max_age_ns);
        let last = target_second.min(expiry / NS);
        let first = self
            .grid_second
            .map_or_else(|| received_ns.div_ceil(NS), |second| second + 1);
        if first > last {
            return None;
        }

        // A held price replaces the entire grid and leaves only zero speeds in each
        // baseline. Keeping one additional speed yields the same prior-only rank.
        let (_, baseline) = &self.baselines[0];
        let preceding_ticks = (GRID_CAPACITY as u64 - 1).saturating_add(baseline.capacity as u64);
        Some(first.max(last.saturating_sub(preceding_ticks))..=last)
    }

    fn sample(&mut self, seconds: RangeInclusive<u64>) {
        let Some(price) = self.price else {
            return;
        };
        for second in seconds {
            if self.grid.len() == GRID_CAPACITY {
                self.grid.pop_front();
            }
            self.grid.push_back(price);
            self.grid_second = Some(second);
            for (horizon, (key, baseline)) in HORIZONS.into_iter().zip(&mut self.baselines) {
                let Some(index) = self.grid.len().checked_sub(horizon + 1) else {
                    continue;
                };
                let Some(view) = self.horizons.get_mut(key) else {
                    continue;
                };
                let speed = 10_000.0 * (price / self.grid[index]).ln() / horizon as f64;
                let (baseline_samples, abs_percentile) = baseline.measure(speed.abs());
                let acceleration_bps_s2 = view.speed_bps_s.map(|previous| speed - previous);
                *view = HorizonView {
                    speed_bps_s: Some(speed),
                    acceleration_bps_s2,
                    abs_percentile,
                    baseline_samples,
                    reason: abs_percentile.is_none().then(|| "baseline_warmup".into()),
                };
            }
        }
    }

    /// Commits whole-second samples through the target second while the price is fresh.
    pub fn advance(&mut self, target_second: u64) {
        if let Some(seconds) = self.pending_samples(target_second) {
            self.sample(seconds);
        }
    }

    /// Records a validated price with its availability and original receipt timestamps.
    pub fn put(&mut self, ns: u64, original_ns: u64, price: f64, channel: &str) {
        if self.evidence_reason.is_some()
            || self
                .original_ns
                .is_some_and(|original| ns.saturating_sub(original) > self.max_age_ns)
        {
            self.reset_history();
        }
        self.evidence_reason = None;
        self.price = Some(price);
        self.ns = Some(ns);
        self.original_ns = Some(original_ns);
        if self.channel.as_deref() != Some(channel) {
            self.channel = Some(channel.to_owned());
        }
        self.samples += 1;
    }

    /// Clears the current price and continuous history while retaining the lifetime sample count.
    pub fn clear(&mut self) {
        self.price = None;
        self.ns = None;
        self.original_ns = None;
        self.channel = None;
        self.evidence_reason = None;
        self.reset_history();
    }

    /// Discards the continuous history and marks the retained price as unavailable evidence.
    pub fn invalidate(&mut self, reason: &str) {
        self.evidence_reason = Some(reason.to_owned());
        self.reset_history();
    }

    /// Projects grid ticks strictly before `now` using a copy of the committed history.
    pub fn view(&self, now: Option<u64>) -> StreamView {
        let pending = now
            .and_then(|now| now.checked_sub(1))
            .and_then(|prior_ns| self.pending_samples(prior_ns / NS));
        let (grid_second, mut horizons) = if let Some(seconds) = pending {
            let mut projection = self.clone();
            projection.sample(seconds);
            (projection.grid_second, projection.horizons)
        } else {
            (self.grid_second, self.horizons.clone())
        };
        let age_s = now
            .zip(self.original_ns)
            .map(|(now, original)| (i128::from(now) - i128::from(original)) as f64 / NS as f64);
        let reason = self.evidence_reason.as_deref().or(match age_s {
            None => Some("missing"),
            Some(age) if age > self.max_age_s => Some("stale"),
            _ => None,
        });
        if let Some(reason) = reason {
            for horizon in horizons.values_mut() {
                *horizon = HorizonView::unavailable(reason, horizon.baseline_samples);
            }
        }
        StreamView {
            price: self.price,
            channel: self.channel.clone(),
            received_ns: self.ns,
            original_receipt_ns: self.original_ns,
            age_s,
            reason: reason.map(str::to_owned),
            samples: self.samples,
            grid_ns: grid_second.map(|second| second * NS),
            horizons,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_uses_controlled_grid_prices_and_previous_grid_speed() {
        let mut stream = Stream::new(&Config::default());
        stream.put(NS + NS / 2, NS + NS / 2, 100.0, "bbo");
        stream.advance(1);
        assert_eq!(stream.view(Some(2 * NS)).grid_ns, None);
        stream.advance(2);
        stream.put(2 * NS + 1, 2 * NS + 1, 101.0, "bbo");
        stream.advance(3);

        let speed = 10_000.0 * 1.01_f64.ln();
        assert_eq!(stream.horizons["1"].speed_bps_s, Some(speed));
        assert_eq!(stream.horizons["1"].acceleration_bps_s2, None);
        assert_eq!(
            stream.horizons["5"].reason.as_deref(),
            Some("insufficient_coverage")
        );

        stream.advance(4);
        assert_eq!(stream.horizons["1"].acceleration_bps_s2, Some(-speed));
    }

    #[test]
    fn baseline_measures_prior_samples_and_uses_midpoint_for_ties() {
        let config = Config {
            history_seconds: 3,
            min_baseline_samples: 3,
            ..Config::default()
        };
        let mut baseline = Baseline::new(&config);
        assert_eq!(baseline.measure(1.0), (0, None));
        assert_eq!(baseline.measure(2.0), (1, None));
        assert_eq!(baseline.measure(2.0), (2, None));
        assert_eq!(baseline.measure(2.0), (3, Some(200.0 / 3.0)));
        assert_eq!(baseline.measure(2.0), (3, Some(50.0)));
        assert_eq!(baseline.measure(0.0), (3, Some(0.0)));
        assert_eq!(baseline.measure(3.0), (3, Some(100.0)));
        assert_eq!(baseline.measure(2.0), (3, Some(50.0)));
    }

    #[test]
    fn long_runs_keep_the_grid_and_each_baseline_bounded() {
        let config = Config {
            max_age_s: 500.0,
            history_seconds: 3,
            min_baseline_samples: 3,
            ..Config::default()
        };
        let mut stream = Stream::new(&config);
        stream.put(0, 0, 100.0, "bbo");
        stream.advance(120);
        stream.put(120 * NS + 1, 120 * NS + 1, 101.0, "bbo");
        let mut incremental = stream.clone();
        for second in 121..=300 {
            incremental.advance(second);
        }
        stream.advance(300);

        assert_eq!(stream.grid.len(), 121);
        assert!(
            stream
                .baselines
                .iter()
                .all(|(_, baseline)| baseline.values.len() == 3)
        );
        for horizon in stream.horizons.values() {
            assert_eq!(horizon.baseline_samples, 3);
            assert_eq!(horizon.abs_percentile, Some(50.0));
            assert_eq!(horizon.reason, None);
        }
        assert_eq!(
            stream.view(Some(300 * NS + 1)),
            incremental.view(Some(300 * NS + 1))
        );

        stream.put(300 * NS + 1, 300 * NS + 1, 102.0, "bbo");
        incremental.put(300 * NS + 1, 300 * NS + 1, 102.0, "bbo");
        assert_eq!(
            stream.view(Some(301 * NS + 1)),
            incremental.view(Some(301 * NS + 1))
        );
    }

    #[test]
    fn age_and_grid_expiry_follow_original_receipt() {
        let mut stream = Stream::new(&Config::default());
        stream.put(2 * NS, NS, 100.0, "bbo");

        let fresh = stream.view(Some(4 * NS));
        assert_eq!(fresh.age_s, Some(3.0));
        assert_eq!(fresh.reason, None);
        assert_eq!(fresh.grid_ns, Some(3 * NS));

        let stale = stream.view(Some(4 * NS + 1));
        assert_eq!(stale.grid_ns, Some(4 * NS));
        assert_eq!(stale.price, Some(100.0));
        assert_eq!(stale.reason.as_deref(), Some("stale"));
        assert_eq!(stale.horizons["1"].reason.as_deref(), Some("stale"));
        assert_eq!(stale.horizons["1"].baseline_samples, 1);
        assert_eq!(stale.horizons["1"].speed_bps_s, None);

        stream.advance(10);
        assert_eq!(stream.view(Some(10 * NS)).grid_ns, Some(4 * NS));
        stream.put(4 * NS + 1, 4 * NS + 1, 101.0, "bbo");
        assert_eq!(stream.view(Some(4 * NS + 1)).grid_ns, None);
        assert_eq!(stream.samples, 2);
    }

    #[test]
    fn projecting_a_snapshot_does_not_train_committed_history() {
        let config = Config {
            max_age_s: 4.0,
            min_baseline_samples: 2,
            ..Config::default()
        };
        let mut stream = Stream::new(&config);
        stream.put(0, 0, 100.0, "bbo");
        stream.advance(1);

        let before = stream.view(Some(NS + 1));
        let projected = stream.view(Some(4 * NS - 1));
        assert_eq!(projected.grid_ns, Some(3 * NS));
        assert_eq!(projected.horizons["1"].abs_percentile, Some(50.0));
        assert_eq!(stream.view(Some(4 * NS - 1)), projected);
        assert_eq!(stream.view(Some(NS + 1)), before);

        stream.put(NS + 2, NS + 2, 101.0, "bbo");
        stream.advance(2);
        assert_eq!(stream.horizons["1"].baseline_samples, 1);
        assert_eq!(
            stream.horizons["1"].reason.as_deref(),
            Some("baseline_warmup")
        );
    }

    #[test]
    fn evidence_breaks_reset_history_and_preserve_sample_count() {
        let mut stream = Stream::new(&Config::default());
        stream.put(0, 0, 100.0, "trade");
        stream.advance(1);
        stream.invalidate("late_trade");

        let invalid = stream.view(Some(2 * NS));
        assert_eq!(invalid.price, Some(100.0));
        assert_eq!(invalid.reason.as_deref(), Some("late_trade"));
        assert_eq!(invalid.grid_ns, None);

        stream.put(2 * NS, 2 * NS, 101.0, "trade");
        let recovered = stream.view(Some(2 * NS));
        assert_eq!(recovered.reason, None);
        assert_eq!(
            recovered.horizons["1"].reason.as_deref(),
            Some("insufficient_coverage")
        );

        stream.clear();
        let cleared = stream.view(Some(2 * NS));
        assert_eq!(cleared.price, None);
        assert_eq!(cleared.samples, 2);
        assert_eq!(cleared.reason.as_deref(), Some("missing"));
    }

    #[test]
    fn snapshot_at_zero_excludes_the_zero_grid_tick() {
        let mut stream = Stream::new(&Config::default());
        stream.put(0, 0, 100.0, "bbo");
        assert_eq!(stream.view(Some(0)).grid_ns, None);
        assert_eq!(stream.view(Some(1)).grid_ns, Some(0));
    }
}
