//! Receipt-causal Stop-Loss Start-Gain targets, separate from order authorization.
//!
//! The reference replicates a call with long perpetual exposure above a strike.
//! Protecting an already-owned call uses the inverse inventory: short below the
//! lower threshold and flat above the upper threshold. A caller must choose.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

/// Interpretation of the binary target. Neither mode can place orders itself.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Research call replication: long above the upper boundary, flat below.
    CallReplication,
    /// Protect manual long calls: flat above the upper boundary, short below.
    LongCallProtection,
}

/// Explicit, instrument-scoped SLSG settings with no trading defaults.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Reference interpretation selected by the operator.
    pub mode: Mode,
    /// Strike or reviewed anchor, in native exact price atoms.
    pub anchor_price: i64,
    /// Positive half-width in the same price atoms; not an assumed fill price.
    pub half_width: i64,
    /// Positive full target inventory in 1e-9 underlying units.
    pub quantity_base: i64,
    /// Maximum acceptable price age, measured in the caller's receipt clock.
    pub max_age_ns: u64,
    /// Rolling interval for counting regime flips, in nanoseconds.
    pub crossing_window_ns: u64,
    /// Flip count beyond which discretionary SLSG targets require review.
    pub max_crossings: usize,
}

/// A malformed setting, observation, or cursor.
#[derive(Debug, thiserror::Error, Eq, PartialEq)]
pub enum Error {
    /// Settings do not define a bounded positive hysteresis band.
    #[error("invalid SLSG settings")]
    InvalidConfig,
    /// Prices and evidence identifiers must be positive.
    #[error("invalid SLSG price observation")]
    InvalidObservation,
    /// Evidence must be monotonic within a source connection generation.
    #[error("SLSG evidence is out of order")]
    OutOfOrder,
}

/// A valid source price; price atoms are source-specific and never cross-scaled.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Price {
    /// Monotonic connection generation.
    pub session: u64,
    /// Strictly increasing normalized price sequence within that generation.
    pub sequence: u64,
    /// Caller-supplied monotonic local receipt time.
    pub received_ns: u64,
    /// Native exact price atoms.
    pub price: i64,
}

/// Hysteresis state. Inside the band a previously established state persists.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Regime {
    /// No valid boundary observation after startup or discontinuity.
    Unknown,
    /// Price reached or exceeded the upper boundary.
    Above,
    /// Price reached or fell below the lower boundary.
    Below,
}

/// Availability of the target at the requested observation cursor.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Fresh evidence established a boundary state.
    Ready,
    /// A fresh post-break observation has not established a boundary state.
    AwaitingBoundary,
    /// Evidence is stale, missing, or the query precedes its receipt time.
    Unavailable,
    /// Frequent flips exceeded the explicitly configured discretionary budget.
    CrossingBudgetExceeded,
}

/// A target observation, not an execution intent or a claimed guaranteed hedge.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    /// Whether the target is usable by a separate risk authority.
    pub status: Status,
    /// Current hysteresis state.
    pub regime: Regime,
    /// Signed total bot perpetual target, only when ready.
    pub target_base: Option<i64>,
    /// Number of flips retained in the configured rolling interval.
    pub crossings_in_window: usize,
    /// Latest evidence, to prevent callers treating queries as new signals.
    pub sequence: Option<u64>,
    /// Source receipt time; freshness is never renewed by querying.
    pub received_ns: Option<u64>,
}

/// Single-instrument, bounded SLSG observation state.
pub struct Slsg {
    config: Config,
    lower: i64,
    upper: i64,
    regime: Regime,
    latest: Option<Price>,
    broken_session: Option<u64>,
    crossings: VecDeque<u64>,
}

impl Slsg {
    /// Validate explicit settings. The crossing buffer is bounded to 4096 entries.
    pub fn new(config: Config) -> Result<Self, Error> {
        let lower = config.anchor_price.checked_sub(config.half_width);
        let upper = config.anchor_price.checked_add(config.half_width);
        if config.half_width <= 0
            || lower.is_none_or(|value| value <= 0)
            || upper.is_none()
            || config.quantity_base <= 0
            || config.max_age_ns == 0
            || config.crossing_window_ns == 0
            || !(1..=4095).contains(&config.max_crossings)
        {
            return Err(Error::InvalidConfig);
        }
        Ok(Self {
            lower: lower.ok_or(Error::InvalidConfig)?,
            upper: upper.ok_or(Error::InvalidConfig)?,
            regime: Regime::Unknown,
            latest: None,
            broken_session: None,
            crossings: VecDeque::with_capacity(config.max_crossings + 1),
            config,
        })
    }

    /// Apply one causal observation. A new connection never inherits its regime.
    pub fn observe(&mut self, price: Price) -> Result<(), Error> {
        if price.price <= 0 || price.session == 0 || price.sequence == 0 {
            return Err(Error::InvalidObservation);
        }
        if self
            .broken_session
            .is_some_and(|session| price.session <= session)
        {
            return Err(Error::OutOfOrder);
        }
        if let Some(last) = self.latest {
            if price.session < last.session
                || price.received_ns < last.received_ns
                || (price.session == last.session && price.sequence <= last.sequence)
            {
                return Err(Error::OutOfOrder);
            }
            if price.session != last.session
                || price.received_ns - last.received_ns > self.config.max_age_ns
            {
                self.regime = Regime::Unknown;
            }
        }
        self.expire_crossings(price.received_ns);
        let next = if price.price >= self.upper {
            Regime::Above
        } else if price.price <= self.lower {
            Regime::Below
        } else {
            self.regime
        };
        if next != self.regime && self.regime != Regime::Unknown {
            if self.crossings.len() == self.config.max_crossings + 1 {
                self.crossings.pop_front();
            }
            self.crossings.push_back(price.received_ns);
        }
        self.regime = next;
        self.latest = Some(price);
        self.broken_session = None;
        Ok(())
    }

    /// Invalidate after a sequence gap or disconnect until a newer session arrives.
    /// The recent crossing budget persists across reconnects.
    pub fn break_source(&mut self) {
        if let Some(price) = self.latest {
            self.broken_session = Some(price.session);
        }
        self.regime = Regime::Unknown;
    }

    /// Observe the target without renewing receipt time or changing regime.
    pub fn snapshot(&self, now_ns: u64) -> Snapshot {
        let crossings = self
            .crossings
            .iter()
            .filter(|&&time| now_ns.saturating_sub(time) <= self.config.crossing_window_ns)
            .count();
        let fresh = self.latest.is_some_and(|price| {
            now_ns >= price.received_ns
                && now_ns - price.received_ns <= self.config.max_age_ns
                && self.broken_session.is_none()
        });
        let status = if !fresh {
            Status::Unavailable
        } else if self.regime == Regime::Unknown {
            Status::AwaitingBoundary
        } else if crossings > self.config.max_crossings {
            Status::CrossingBudgetExceeded
        } else {
            Status::Ready
        };
        let target_base = (status == Status::Ready).then(|| match self.config.mode {
            Mode::CallReplication if self.regime == Regime::Above => self.config.quantity_base,
            Mode::LongCallProtection if self.regime == Regime::Below => -self.config.quantity_base,
            _ => 0,
        });
        Snapshot {
            status,
            regime: self.regime,
            target_base,
            crossings_in_window: crossings,
            sequence: self.latest.map(|price| price.sequence),
            received_ns: self.latest.map(|price| price.received_ns),
        }
    }

    fn expire_crossings(&mut self, now_ns: u64) {
        while self
            .crossings
            .front()
            .is_some_and(|&time| now_ns.saturating_sub(time) > self.config.crossing_window_ns)
        {
            self.crossings.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(mode: Mode) -> Config {
        Config {
            mode,
            anchor_price: 100_000,
            half_width: 100,
            quantity_base: 10_000_000,
            max_age_ns: 10,
            crossing_window_ns: 100,
            max_crossings: 2,
        }
    }

    fn price(sequence: u64, value: i64) -> Price {
        Price {
            session: 1,
            sequence,
            received_ns: sequence,
            price: value,
        }
    }

    #[test]
    fn replication_is_long_above_and_flat_below() {
        let mut strategy = Slsg::new(config(Mode::CallReplication)).unwrap();
        strategy.observe(price(1, 100_100)).unwrap();
        assert_eq!(strategy.snapshot(1).target_base, Some(10_000_000));
        strategy.observe(price(2, 99_900)).unwrap();
        assert_eq!(strategy.snapshot(2).target_base, Some(0));
    }

    #[test]
    fn manual_call_protection_is_short_below_and_flat_above() {
        let mut strategy = Slsg::new(config(Mode::LongCallProtection)).unwrap();
        strategy.observe(price(1, 99_900)).unwrap();
        assert_eq!(strategy.snapshot(1).target_base, Some(-10_000_000));
        strategy.observe(price(2, 100_100)).unwrap();
        assert_eq!(strategy.snapshot(2).target_base, Some(0));
    }

    #[test]
    fn no_startup_target_inside_band_and_hysteresis_prevents_churn() {
        let mut strategy = Slsg::new(config(Mode::CallReplication)).unwrap();
        strategy.observe(price(1, 100_000)).unwrap();
        assert_eq!(strategy.snapshot(1).status, Status::AwaitingBoundary);
        strategy.observe(price(2, 100_101)).unwrap();
        strategy.observe(price(3, 99_999)).unwrap();
        assert_eq!(strategy.snapshot(3).target_base, Some(10_000_000));
        assert_eq!(strategy.snapshot(3).crossings_in_window, 0);
    }

    #[test]
    fn repeated_crossings_block_discretionary_targets() {
        let mut strategy = Slsg::new(config(Mode::LongCallProtection)).unwrap();
        for (index, value) in [100_100, 99_900, 100_100, 99_900].into_iter().enumerate() {
            strategy.observe(price(index as u64 + 1, value)).unwrap();
        }
        assert_eq!(strategy.snapshot(4).status, Status::CrossingBudgetExceeded);
        assert_eq!(strategy.snapshot(4).target_base, None);
    }

    #[test]
    fn stale_and_reconnected_inside_band_do_not_reuse_target() {
        let mut strategy = Slsg::new(config(Mode::CallReplication)).unwrap();
        strategy.observe(price(1, 100_100)).unwrap();
        assert_eq!(strategy.snapshot(12).status, Status::Unavailable);
        strategy.break_source();
        assert!(strategy.observe(price(2, 100_100)).is_err());
        strategy
            .observe(Price {
                session: 2,
                sequence: 1,
                received_ns: 13,
                price: 100_000,
            })
            .unwrap();
        assert_eq!(strategy.snapshot(13).status, Status::AwaitingBoundary);
    }

    #[test]
    fn rejects_out_of_order_data_without_mutating_state() {
        let mut strategy = Slsg::new(config(Mode::CallReplication)).unwrap();
        strategy.observe(price(2, 100_100)).unwrap();
        assert_eq!(strategy.observe(price(1, 99_900)), Err(Error::OutOfOrder));
        assert_eq!(strategy.snapshot(2).target_base, Some(10_000_000));
    }

    #[test]
    fn silence_requires_new_boundary_even_without_explicit_break() {
        let mut strategy = Slsg::new(config(Mode::CallReplication)).unwrap();
        strategy.observe(price(1, 100_100)).unwrap();
        strategy.observe(price(20, 100_000)).unwrap();
        assert_eq!(strategy.snapshot(20).status, Status::AwaitingBoundary);
    }

    #[test]
    fn rejects_zero_width_and_overflowing_bands() {
        let mut settings = config(Mode::CallReplication);
        settings.half_width = 0;
        assert!(matches!(Slsg::new(settings), Err(Error::InvalidConfig)));
        let mut settings = config(Mode::CallReplication);
        settings.anchor_price = i64::MAX;
        assert!(matches!(Slsg::new(settings), Err(Error::InvalidConfig)));
    }
}
