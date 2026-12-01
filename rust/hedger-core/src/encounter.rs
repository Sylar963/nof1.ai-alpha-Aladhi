//! Transaction evidence for arrivals at opening-range levels.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::stream::HorizonView;
use crate::{Config, NS};

/// Recorded entry and current or completed evidence for one level arrival.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct EncounterRow {
    /// Stable encounter identity combining source, session, arrival and level.
    pub id: String,
    /// Originating market-data source.
    pub source: String,
    /// Connection identity, absent until supplied by the source.
    pub session_id: Option<String>,
    /// Local date owning the observed opening range.
    pub session_date: Option<String>,
    /// Native instrument identifier, absent until observed.
    pub market: Option<String>,
    /// Implementation fingerprint of the resolved measurement configuration.
    pub config_version: String,
    /// Opening-range or target label associated with this arrival.
    pub level: String,
    /// Reference price of the encountered level.
    pub level_price: f64,
    /// Arrival direction: +1 rising or -1 falling through the level.
    pub direction: i8,
    /// Arrival availability timestamp in monotonic nanoseconds.
    pub start_ns: u64,
    /// Availability timestamp of the last in-window transaction, in monotonic nanoseconds.
    pub last_ns: u64,
    /// UTC receipt timestamp of the arrival, when recorded.
    pub start_wall_ns: Option<u64>,
    /// Exchange timestamp of the arrival, in epoch nanoseconds.
    pub start_event_ns: u64,
    /// Original receipt timestamp of the arrival, in monotonic nanoseconds.
    pub start_receipt_ns: u64,
    /// Capture sequence that established the arrival.
    pub start_sequence: Option<u64>,
    /// Speed evidence available when the arrival was observed.
    pub arrival_horizons: BTreeMap<String, HorizonView>,
    /// Transaction price establishing the arrival.
    pub arrival_price: f64,
    /// Whether the arrival print crossed beyond the level band.
    pub skipped_touch: bool,
    /// Transaction-to-transaction arrival speed in basis points per second.
    pub arrival_speed_bps_s: Option<f64>,
    /// Number of accepted observations.
    pub samples: usize,
    /// Underlying transaction quantity accumulated in the encounter window.
    pub volume: f64,
    /// Signed quantity of transactions whose aggressor side is known.
    pub signed_volume: Option<f64>,
    /// Quantity of transactions with a known aggressor side.
    pub known_side_volume: f64,
    /// Seconds beyond the level band, weighted using the preceding transaction.
    pub outside_s: f64,
    /// Number of returns through the opposite side of the level band.
    pub reclaims: usize,
    /// Whether this encounter accepts no further evidence.
    pub complete: bool,
    /// Elapsed observed time since arrival, in seconds.
    pub dwell_s: f64,
    /// Fraction of observed dwell spent beyond the band; absent at zero dwell.
    pub outside_fraction: Option<f64>,
    /// Current signed displacement from the level in basis points.
    pub signed_distance_bps: f64,
    /// Absolute net displacement divided by traveled distance, when nonzero.
    pub efficiency: Option<f64>,
    /// UTC receipt timestamp of the last accepted evidence, if recorded.
    pub last_wall_ns: Option<u64>,
    /// Exchange timestamp of the last in-window transaction in epoch nanoseconds.
    pub last_event_ns: u64,
    /// Last transaction price included in the encounter.
    pub last_price: f64,
    /// Provisional measurement classification, never an instruction to trade.
    pub state: String,
    /// Classification or unavailable-data reason, absent when evidence meets the criteria.
    pub reason: Option<String>,
    /// Original receipt timestamp of the last in-window transaction in monotonic nanoseconds.
    pub last_receipt_ns: u64,
    /// Capture sequence of the last in-window transaction.
    pub last_sequence: Option<u64>,
}

/// Execution evidence available at a known replay cursor.
#[derive(Clone, Copy, Debug)]
pub struct EncounterObservation {
    /// Availability timestamp in monotonic nanoseconds.
    pub ns: u64,
    /// Original UTC receipt timestamp in epoch nanoseconds, if recorded.
    pub wall: Option<u64>,
    /// Exchange transaction timestamp in epoch nanoseconds.
    pub event: u64,
    /// Validated positive market price used for measurement.
    pub price: f64,
    /// Validated positive underlying transaction quantity.
    pub size: f64,
    /// Aggressor direction: +1 buy, -1 sell, or 0 unknown.
    pub side: i8,
}

/// Active measurement of whether price persists beyond an opening-range level.
#[derive(Debug)]
pub struct Encounter {
    /// Entry-time and updated evidence exposed to snapshot consumers.
    pub row: EncounterRow,
    direction: i8,
    first_price: f64,
    last_price: f64,
    path: f64,
    band: f64,
    ever_outside: bool,
    was_outside: bool,
}

impl Encounter {
    /// Start tracking a newly crossed level from its first observed price.
    pub fn new(row: EncounterRow, direction: i8, price: f64, band: f64) -> Self {
        Self {
            row,
            direction,
            first_price: price,
            last_price: price,
            path: 0.0,
            band,
            ever_outside: false,
            was_outside: false,
        }
    }

    /// Add observed evidence through the inclusive deadline.
    pub fn update(&mut self, observation: EncounterObservation, config: &Config) {
        let EncounterObservation {
            ns,
            wall,
            event,
            price,
            size,
            side,
        } = observation;
        let row = &mut self.row;
        let elapsed = i128::from(ns) - i128::from(row.start_ns);
        let timeout_ns = (config.encounter_timeout_s * NS as f64).round_ties_even() as u64;
        if elapsed > i128::from(timeout_ns) {
            row.complete = true;
            row.reason
                .get_or_insert_with(|| "measurement_window_end".into());
            return;
        }

        let dt = (i128::from(ns) - i128::from(row.last_ns)) as f64 / NS as f64;
        if self.was_outside {
            row.outside_s += dt;
        }
        row.dwell_s = elapsed as f64 / NS as f64;
        row.outside_fraction = (row.dwell_s != 0.0).then(|| row.outside_s / row.dwell_s);
        let distance = price - row.level_price;
        row.signed_distance_bps = 10_000.0 * distance / row.level_price;
        let progress = f64::from(self.direction) * distance;
        let outside = progress > self.band;
        let reclaimed = self.ever_outside && progress < -self.band;
        self.ever_outside |= outside;
        self.was_outside = outside;
        if reclaimed {
            row.reclaims += 1;
        }

        self.path += (price - self.last_price).abs();
        self.last_price = price;
        row.efficiency = (self.path != 0.0).then(|| (price - self.first_price).abs() / self.path);
        row.samples += 1;
        row.volume += size;
        if side != 0 {
            row.known_side_volume += size;
            row.signed_volume = Some(row.signed_volume.unwrap_or(0.0) + f64::from(side) * size);
        }
        row.last_ns = ns;
        row.last_wall_ns = wall;
        row.last_event_ns = event;
        row.last_price = price;

        let enough =
            row.dwell_s >= config.min_dwell_s && row.samples >= config.min_encounter_samples;
        let (state, reason) = if progress < -self.band && (enough || reclaimed) {
            row.complete = true;
            if enough {
                ("rejection", None)
            } else {
                ("insufficient_evidence", Some("short_reclaim"))
            }
        } else if enough
            && outside
            && row
                .outside_fraction
                .is_some_and(|fraction| fraction >= config.min_outside_fraction)
        {
            ("persistent_acceptance", None)
        } else if enough {
            ("insufficient_evidence", Some("limited_persistence"))
        } else {
            ("arrival", Some("limited_persistence"))
        };
        state.clone_into(&mut row.state);
        row.reason = reason.map(str::to_owned);
        if row.dwell_s >= config.encounter_timeout_s {
            row.complete = true;
            row.reason
                .get_or_insert_with(|| "measurement_window_end".into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARRIVAL: u64 = (1 << 53) + 1;

    fn encounter() -> Encounter {
        let row = EncounterRow {
            start_ns: ARRIVAL,
            last_ns: ARRIVAL,
            level_price: 100.0,
            direction: 1,
            ..EncounterRow::default()
        };
        Encounter::new(row, 1, 102.0, 0.5)
    }

    fn print(offset: u64, price: f64, side: i8) -> EncounterObservation {
        EncounterObservation {
            ns: ARRIVAL + offset,
            wall: Some(ARRIVAL + offset + NS),
            event: ARRIVAL + offset + 2 * NS,
            price,
            size: 1.5,
            side,
        }
    }

    #[test]
    fn exact_deadline_includes_evidence_and_one_nanosecond_after_excludes_it() {
        let config = Config {
            encounter_timeout_s: 2.0,
            min_dwell_s: 1.0,
            min_encounter_samples: 2,
            ..Config::default()
        };
        let mut at_deadline = encounter();
        at_deadline.update(print(0, 102.0, 1), &config);
        at_deadline.update(print(2 * NS, 102.5, 0), &config);
        assert!(at_deadline.row.complete);
        assert_eq!(at_deadline.row.state, "persistent_acceptance");
        assert_eq!(
            at_deadline.row.reason.as_deref(),
            Some("measurement_window_end")
        );
        assert_eq!(at_deadline.row.last_ns, ARRIVAL + 2 * NS);
        assert_eq!(at_deadline.row.volume, 3.0);
        assert_eq!(at_deadline.row.known_side_volume, 1.5);
        assert_eq!(at_deadline.row.signed_volume, Some(1.5));

        let mut after_deadline = encounter();
        after_deadline.update(print(0, 102.0, 1), &config);
        after_deadline.update(print(2 * NS + 1, 102.5, -1), &config);
        assert!(after_deadline.row.complete);
        assert_eq!(
            after_deadline.row.reason.as_deref(),
            Some("limited_persistence")
        );
        assert_eq!(after_deadline.row.state, "arrival");
        assert_eq!(after_deadline.row.last_ns, ARRIVAL);
        assert_eq!(after_deadline.row.last_price, 102.0);
        assert_eq!(after_deadline.row.dwell_s, 0.0);
        assert_eq!(after_deadline.row.volume, 1.5);
    }

    #[test]
    fn occupancy_and_reclaim_distinguish_acceptance_and_rejection() {
        let config = Config {
            min_dwell_s: 2.0,
            min_encounter_samples: 3,
            ..Config::default()
        };
        let mut encounter = encounter();
        encounter.update(print(0, 102.0, 1), &config);
        encounter.update(print(NS, 103.0, 0), &config);
        encounter.update(print(2 * NS, 104.0, 1), &config);
        assert_eq!(encounter.row.state, "persistent_acceptance");
        assert_eq!(encounter.row.outside_fraction, Some(1.0));
        assert_eq!(encounter.row.efficiency, Some(1.0));

        encounter.update(print(3 * NS, 99.0, -1), &config);
        assert!(encounter.row.complete);
        assert_eq!(encounter.row.state, "rejection");
        assert_eq!(encounter.row.reason, None);
        assert_eq!(encounter.row.reclaims, 1);
        assert_eq!(encounter.row.outside_s, 3.0);
        assert_eq!(encounter.row.signed_distance_bps, -100.0);
        assert_eq!(encounter.row.samples, 4);
        assert_eq!(encounter.row.signed_volume, Some(1.5));
    }

    #[test]
    fn short_reclaim_finishes_as_insufficient_evidence() {
        let config = Config::default();
        let mut encounter = encounter();
        encounter.update(print(0, 102.0, 0), &config);
        encounter.update(print(NS, 99.0, -1), &config);
        assert!(encounter.row.complete);
        assert_eq!(encounter.row.state, "insufficient_evidence");
        assert_eq!(encounter.row.reason.as_deref(), Some("short_reclaim"));
        assert_eq!(encounter.row.reclaims, 1);
    }
}
