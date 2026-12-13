//! Opening range calculation from exchange event time and receipt-gap evidence.

use std::collections::BTreeMap;

use chrono::{DateTime, NaiveDateTime, NaiveTime, Offset, TimeZone};
use chrono_tz::{GapInfo, Tz};
use serde::Serialize;

use crate::{Config, CoreError, NS};

/// Range levels in encounter creation order.
pub const LEVEL_ORDER: [&str; 11] = [
    "ORH", "ORL", "ORM", "U1", "D1", "U2", "D2", "U3", "D3", "U4", "D4",
];

/// Opening range at the requested wall time.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RangeView {
    /// Local date owning the observed opening range.
    pub session_date: Option<String>,
    /// Inclusive opening boundary in signed epoch nanoseconds.
    pub start_ns: Option<i128>,
    /// Exclusive opening cutoff in signed epoch nanoseconds.
    pub end_ns: Option<i128>,
    /// Coverage state: missing, forming, incomplete or complete.
    pub status: &'static str,
    /// Classification or unavailable-data reason, absent when evidence meets the criteria.
    pub reason: Option<String>,
    /// Observed opening levels and derived targets; empty until coverage is sufficient.
    pub levels: BTreeMap<String, f64>,
    /// Accepted transactions inside the opening range.
    pub trade_count: u64,
}

/// Observed coverage of one local trading session's opening range.
#[derive(Debug)]
pub struct RangeState {
    config: Config,
    max_gap_ns: f64,
    /// Local calendar date owning the current session.
    pub date: Option<String>,
    /// Inclusive opening boundary in signed epoch nanoseconds.
    pub start: Option<i128>,
    /// Exclusive opening cutoff in signed epoch nanoseconds.
    pub end: Option<i128>,
    /// Next local session opening in signed epoch nanoseconds.
    pub next_start: Option<i128>,
    /// Highest observed in-window transaction price.
    pub high: Option<f64>,
    /// Lowest observed in-window transaction price.
    pub low: Option<f64>,
    /// Number of accepted in-window transactions.
    pub count: u64,
    /// First retained coverage failure; valid prints do not clear it.
    pub failure: Option<String>,
    /// Whether a cutoff witness has ended the observation window.
    pub closed: bool,
    /// Observed opening levels and derived targets; empty until coverage is sufficient.
    pub levels: BTreeMap<String, f64>,
}

impl RangeState {
    /// Start without evidence for any trading session.
    pub fn new(config: &Config) -> Self {
        Self {
            config: config.clone(),
            max_gap_ns: config.or_max_gap_s * NS as f64,
            date: None,
            start: None,
            end: None,
            next_start: None,
            high: None,
            low: None,
            count: 0,
            failure: None,
            closed: false,
            levels: BTreeMap::new(),
        }
    }

    /// Return the local session date and two consecutive local openings in epoch nanoseconds.
    ///
    /// A derived opening may fall outside the supported input timestamp interval.
    pub fn window(event: u64, config: &Config) -> Result<(String, i128, i128), CoreError> {
        let invalid_event = || CoreError::InvalidEvent("session time is out of range".into());
        let event_seconds = i64::try_from(event).map_err(|_| invalid_event())? / NS as i64;
        let zone: Tz = config
            .session_timezone
            .parse()
            .map_err(|_| CoreError::InvalidConfig("unknown timezone".into()))?;
        if config.range_start.len() != 5 {
            return Err(CoreError::InvalidConfig(
                "range_start must use HH:MM".into(),
            ));
        }
        let open_time = NaiveTime::parse_from_str(&config.range_start, "%H:%M")
            .map_err(|_| CoreError::InvalidConfig("range_start must use HH:MM".into()))?;
        let local = DateTime::from_timestamp(event_seconds, 0)
            .ok_or_else(invalid_event)?
            .with_timezone(&zone);
        let event = i128::from(event);
        let mut date = local.date_naive();
        let mut start = opening_ns(date.and_time(open_time), zone)?;
        // Local clock order can differ from epoch order in a DST gap or fold.
        while event < start {
            date = date.pred_opt().ok_or_else(invalid_event)?;
            start = opening_ns(date.and_time(open_time), zone)?;
        }
        loop {
            let next_date = date.succ_opt().ok_or_else(invalid_event)?;
            let next_start = opening_ns(next_date.and_time(open_time), zone)?;
            if event < next_start {
                return Ok((date.to_string(), start, next_start));
            }
            date = next_date;
            start = next_start;
        }
    }

    /// Install a session window for valid or invalid evidence, resetting prior session state.
    pub fn ensure_window(&mut self, event: u64) -> Result<(), CoreError> {
        if self.start.is_some() && self.next_start.is_some_and(|next| i128::from(event) < next) {
            return Ok(());
        }
        if !(1..=240).contains(&self.config.range_minutes) {
            return Err(CoreError::InvalidConfig(
                "range_minutes must be 1..240".into(),
            ));
        }
        let (date, start, next_start) = Self::window(event, &self.config)?;
        let end = self.cutoff(start);
        self.date = Some(date);
        self.start = Some(start);
        self.end = Some(end);
        self.next_start = Some(next_start);
        self.high = None;
        self.low = None;
        self.count = 0;
        self.failure = None;
        self.closed = false;
        self.levels.clear();
        Ok(())
    }

    fn cutoff(&self, start: i128) -> i128 {
        start + i128::from(self.config.range_minutes) * 60 * i128::from(NS)
    }

    pub(crate) fn interrupt_at(&mut self, wall: u64, reason: &str) -> Result<(), CoreError> {
        let signed_wall = i128::from(wall);
        if self.next_start.is_none_or(|next| signed_wall >= next) {
            let (_, start, _) = Self::window(wall, &self.config)?;
            if !(start..self.cutoff(start)).contains(&signed_wall) {
                return Ok(());
            }
            self.ensure_window(wall)?;
        }
        if let Some((start, end)) = self.start.zip(self.end)
            && (start..end).contains(&signed_wall)
        {
            self.fail(reason);
        }
        Ok(())
    }

    /// Disqualify the range while retaining its first failure reason.
    pub fn fail(&mut self, reason: &str) {
        self.failure.get_or_insert_with(|| reason.to_owned());
        self.levels.clear();
    }

    /// Record a trade, using the first trade at or after the cutoff as a coverage witness.
    pub fn put(
        &mut self,
        event: u64,
        price: f64,
        mut previous_event: Option<u64>,
        mut receipt_gap: u64,
    ) -> Result<(), CoreError> {
        let signed_event = i128::from(event);
        let new_session =
            self.start.is_none() || self.next_start.is_some_and(|next| signed_event >= next);
        self.ensure_window(event)?;
        let (Some(start), Some(end)) = (self.start, self.end) else {
            return Err(CoreError::InvalidEvent(
                "session window is unavailable".into(),
            ));
        };
        if new_session {
            if signed_event == start {
                previous_event = None;
                receipt_gap = 0;
            } else {
                // Python computes this epoch threshold as a float before comparing the prior timestamp.
                let earliest_previous = (start as f64 - self.max_gap_ns).ceil() as i128;
                if previous_event.is_none_or(|previous| i128::from(previous) < earliest_previous) {
                    self.fail("missing_open");
                }
            }
        }
        if self.closed || signed_event < start {
            return Ok(());
        }
        let max_gap_ns = self.max_gap_ns.floor() as u64;
        if previous_event.is_some_and(|previous| {
            event.saturating_sub(previous) > max_gap_ns || receipt_gap > max_gap_ns
        }) {
            self.fail("trade_gap");
        }
        if signed_event < end {
            self.count += 1;
            self.high = Some(self.high.map_or(price, |high| high.max(price)));
            self.low = Some(self.low.map_or(price, |low| low.min(price)));
            return Ok(());
        }

        self.closed = true;
        if self.count < 2 {
            self.fail("missing_trades");
        }
        if self.failure.is_some() {
            return Ok(());
        }
        let (Some(high), Some(low)) = (self.high, self.low) else {
            return Err(CoreError::InvalidEvent(
                "range prices are unavailable".into(),
            ));
        };
        self.levels = levels_from_high_low(high, low);
        Ok(())
    }

    /// Project whether range evidence is complete at a supplied wall time.
    pub fn view(&self, wall: Option<u64>) -> RangeView {
        let wall = wall.map(i128::from);
        let expired = wall
            .zip(self.next_start)
            .is_some_and(|(wall, next)| wall >= next);
        if expired || self.start.is_none() {
            return RangeView {
                session_date: None,
                start_ns: None,
                end_ns: None,
                status: "missing",
                reason: Some("no_session_trades".into()),
                levels: BTreeMap::new(),
                trade_count: 0,
            };
        }

        let cutoff_passed = wall.zip(self.end).is_some_and(|(wall, end)| wall >= end);
        let (status, reason) = if let Some(reason) = &self.failure {
            ("incomplete", Some(reason.clone()))
        } else if self.closed {
            ("complete", None)
        } else if cutoff_passed {
            ("incomplete", Some("missing_cutoff_coverage".into()))
        } else {
            ("forming", Some("awaiting_cutoff_trade".into()))
        };
        RangeView {
            session_date: self.date.clone(),
            start_ns: self.start,
            end_ns: self.end,
            status,
            reason,
            levels: self.levels.clone(),
            trade_count: self.count,
        }
    }
}

/// Compute opening-range levels from the observed high and low.
///
/// The first targets are offset by 0.33% from the midpoint; each later pair
/// adds another 200% of the opening-range width.
pub fn levels_from_high_low(high: f64, low: f64) -> BTreeMap<String, f64> {
    let midpoint = (high + low) / 2.0;
    let step = 2.0 * (high - low);
    let mut levels = BTreeMap::from([
        ("ORH".into(), high),
        ("ORL".into(), low),
        ("ORM".into(), midpoint),
    ]);
    let (targets, _) = LEVEL_ORDER[3..].as_chunks::<2>();
    for (index, &[up, down]) in targets.iter().enumerate() {
        let distance = index as f64 * step;
        levels.insert(up.into(), midpoint * 1.0033 + distance);
        levels.insert(down.into(), midpoint * 0.9967 - distance);
    }
    levels
}

fn opening_ns(local: NaiveDateTime, zone: Tz) -> Result<i128, CoreError> {
    let invalid = || CoreError::InvalidEvent("local opening time is out of range".into());
    // Python ZoneInfo uses fold=0, which means the first occurrence in a fold
    // and the pre-transition offset in a gap.
    let seconds = if let Some(resolved) = zone.from_local_datetime(&local).earliest() {
        resolved.timestamp()
    } else {
        let (_, offset) = GapInfo::new(&local, &zone)
            .and_then(|gap| gap.begin)
            .ok_or_else(invalid)?;
        local.and_utc().timestamp() - i64::from(offset.fix().local_minus_utc())
    };
    Ok(i128::from(seconds) * i128::from(NS))
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINTER: u64 = 1_768_536_000 * NS;
    const SUMMER: u64 = 1_784_170_800 * NS;

    #[test]
    fn tijuana_window_uses_local_date_and_next_local_open() {
        let config = Config::default();
        for (event, date, day_hours) in [
            (WINTER, "2026-01-15", 24),
            (SUMMER, "2026-07-15", 24),
            (1_772_942_400 * NS, "2026-03-07", 23),
            (1_793_502_000 * NS, "2026-10-31", 25),
        ] {
            let (session_date, start, next_start) = RangeState::window(event, &config).unwrap();
            assert_eq!(session_date, date);
            assert_eq!(start, i128::from(event));
            assert_eq!(next_start - start, day_hours * 3600 * i128::from(NS));
        }
    }

    #[test]
    fn configured_utc_open_uses_previous_date_before_the_boundary() {
        let config = Config {
            session_timezone: "UTC".into(),
            range_start: "04:00".into(),
            ..Config::default()
        };
        let (date, start, next_start) = RangeState::window(WINTER - 1, &config).unwrap();
        assert_eq!(date, "2026-01-15");
        assert_eq!(start, i128::from(WINTER - 24 * 3600 * NS));
        assert_eq!(next_start, i128::from(WINTER));
    }

    #[test]
    fn configured_open_in_tijuana_spring_gap_uses_pre_transition_offset() {
        let config = Config {
            range_start: "02:30".into(),
            ..Config::default()
        };
        let (date, start, next_start) = RangeState::window(1_772_965_800 * NS, &config).unwrap();
        assert_eq!(date, "2026-03-08");
        assert_eq!(start, 1_772_965_800 * i128::from(NS));
        assert_eq!(next_start, 1_773_048_600 * i128::from(NS));
    }

    #[test]
    fn spring_gap_trade_before_resolved_open_does_not_enter_the_new_range() {
        let config = Config {
            range_start: "02:30".into(),
            ..Config::default()
        };
        let open = 1_772_965_800 * NS;
        let mut range = RangeState::new(&config);
        range.put(open - 1800 * NS, 200.0, None, 0).unwrap();
        range
            .put(open, 100.0, Some(open - 1800 * NS), 1800 * NS)
            .unwrap();

        let view = range.view(Some(open));
        assert_eq!(view.status, "forming");
        assert_eq!(view.trade_count, 1);
        assert_eq!(range.high, Some(100.0));
    }

    #[test]
    fn configured_open_in_tijuana_autumn_fold_uses_first_occurrence() {
        let config = Config {
            range_start: "01:30".into(),
            ..Config::default()
        };
        let (date, start, _) = RangeState::window(1_793_521_800 * NS, &config).unwrap();
        assert_eq!(date, "2026-11-01");
        assert_eq!(start, 1_793_521_800 * i128::from(NS));
    }

    #[test]
    fn autumn_fold_trade_before_repeated_open_belongs_to_current_session() {
        let config = Config {
            range_start: "01:30".into(),
            ..Config::default()
        };
        let first_open = 1_793_521_800 * NS;
        let second_hour_trade = first_open + 40 * 60 * NS;

        let (date, start, next_start) = RangeState::window(second_hour_trade, &config).unwrap();

        assert_eq!(date, "2026-11-01");
        assert_eq!(start, i128::from(first_open));
        assert!(i128::from(second_hour_trade) < next_start);
    }

    #[test]
    fn first_near_epoch_trade_keeps_the_previous_local_opening() {
        let mut range = RangeState::new(&Config::default());
        range.put(NS, 100.0, None, 0).unwrap();

        let view = range.view(Some(NS));
        assert_eq!(view.session_date.as_deref(), Some("1969-12-30"));
        assert_eq!(view.start_ns, Some(-72_000_000_000_000));
        assert_eq!(view.end_ns, Some(-71_100_000_000_000));
        assert_eq!(view.status, "incomplete");
        assert_eq!(view.reason.as_deref(), Some("missing_open"));
        assert_eq!(view.trade_count, 0);
        assert_eq!(range.next_start, Some(14_400_000_000_000));
    }

    #[test]
    fn trade_at_timestamp_zero_counts_when_the_opening_is_at_zero() {
        let config = Config {
            session_timezone: "UTC".into(),
            range_start: "00:00".into(),
            ..Config::default()
        };
        let mut range = RangeState::new(&config);
        range.put(0, 100.0, None, 0).unwrap();

        let view = range.view(Some(0));
        assert_eq!(view.session_date.as_deref(), Some("1970-01-01"));
        assert_eq!(view.start_ns, Some(0));
        assert_eq!(view.status, "forming");
        assert_eq!(view.reason.as_deref(), Some("awaiting_cutoff_trade"));
        assert_eq!(view.trade_count, 1);
    }

    #[test]
    fn next_open_can_exceed_the_supported_input_timestamp_interval() {
        let config = Config {
            session_timezone: "UTC".into(),
            range_start: "00:00".into(),
            ..Config::default()
        };
        let (date, start, next_start) = RangeState::window(i64::MAX as u64, &config).unwrap();
        assert_eq!(date, "2262-04-11");
        assert_eq!(start, 9_223_286_400_000_000_000);
        assert_eq!(next_start, 9_223_372_800_000_000_000);
    }

    #[test]
    fn cutoff_trade_completes_range_without_contributing_to_levels() {
        let config = Config {
            range_minutes: 1,
            or_max_gap_s: 60.0,
            ..Config::default()
        };
        let mut range = RangeState::new(&config);
        let end = WINTER + 60 * NS;
        range.put(WINTER, 99.0, None, 0).unwrap();
        range
            .put(end - 1, 101.0, Some(WINTER), 60 * NS - 1)
            .unwrap();

        let uncovered = range.view(Some(end));
        assert_eq!(uncovered.reason.as_deref(), Some("missing_cutoff_coverage"));
        assert!(uncovered.levels.is_empty());

        range.put(end, 200.0, Some(end - 1), 1).unwrap();
        let completed = range.view(Some(end));
        assert_eq!(completed.status, "complete");
        assert_eq!(completed.trade_count, 2);
        assert_eq!(completed.levels["ORH"], 101.0);
        assert_eq!(completed.levels["ORL"], 99.0);
        assert_eq!(completed.levels["ORM"], 100.0);
        for (suffix, distance) in [(1, 0.0), (2, 4.0), (3, 8.0), (4, 12.0)] {
            assert!((completed.levels[&format!("U{suffix}")] - (100.33 + distance)).abs() < 1e-12);
            assert!((completed.levels[&format!("D{suffix}")] - (99.67 - distance)).abs() < 1e-12);
        }
    }

    #[test]
    fn invalid_opening_evidence_retains_first_failure_through_cutoff() {
        let config = Config {
            range_minutes: 1,
            ..Config::default()
        };
        let mut range = RangeState::new(&config);
        range.ensure_window(WINTER).unwrap();
        range.fail("invalid_range_trade");
        range.put(WINTER + NS, 99.0, None, 0).unwrap();
        range
            .put(WINTER + 60 * NS, 101.0, Some(WINTER + NS), 59 * NS)
            .unwrap();

        let view = range.view(Some(WINTER + 60 * NS));
        assert_eq!(view.reason.as_deref(), Some("invalid_range_trade"));
        assert!(view.levels.is_empty());
    }

    #[test]
    fn exact_first_open_does_not_inherit_pre_session_silence() {
        let mut range = RangeState::new(&Config::default());
        range.put(WINTER - 300 * NS, 100.0, None, 0).unwrap();
        range
            .put(WINTER, 101.0, Some(WINTER - 300 * NS), 300 * NS)
            .unwrap();
        let view = range.view(Some(WINTER));
        assert_eq!(view.status, "forming");
        assert_eq!(view.trade_count, 1);
    }

    #[test]
    fn a_gap_before_cutoff_disqualifies_observed_levels() {
        let config = Config {
            range_minutes: 1,
            ..Config::default()
        };
        let mut range = RangeState::new(&config);
        range.put(WINTER, 100.0, None, 0).unwrap();
        range
            .put(WINTER + 30 * NS, 101.0, Some(WINTER), 30 * NS)
            .unwrap();
        range
            .put(WINTER + 60 * NS, 102.0, Some(WINTER + 30 * NS), 30 * NS + 1)
            .unwrap();
        assert_eq!(range.view(None).reason.as_deref(), Some("trade_gap"));
    }

    #[test]
    fn invalid_times_are_rejected() {
        assert!(RangeState::window(u64::MAX, &Config::default()).is_err());
        let config = Config {
            range_start: "51:00".into(),
            ..Config::default()
        };
        assert!(RangeState::window(WINTER, &config).is_err());
    }
}
