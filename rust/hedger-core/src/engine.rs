//! Single-owner, receipt-causal application of typed measurement events.
use crate::encounter::{Encounter, EncounterObservation, EncounterRow};
use crate::range::{RangeState, RangeView};
use crate::stream::{Stream, StreamView};
use crate::{Config, CoreError, Event, NS, Payload, Source, VERSION};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet, VecDeque};

#[derive(Clone, Debug, Serialize)]
/// One source projected at an explicit live or replay cursor.
pub struct SourceView {
    /// Connection identity, absent until supplied by the source.
    pub session_id: Option<String>,
    /// Native instrument identifier, absent until observed.
    pub market: Option<String>,
    /// Lifetime source diagnostics; absent keys denote zero occurrences.
    pub counters: BTreeMap<String, u64>,
    /// Quote-based measurements, separate from transaction evidence.
    pub quote: StreamView,
    /// Transaction measurements used to establish opening-range evidence.
    pub trade: StreamView,
    /// Bounded completed rows followed by currently active arrivals.
    pub encounters: Vec<EncounterRow>,
    /// Opening-range coverage and levels at the supplied cursor time.
    pub opening_range: RangeView,
}
#[derive(Clone, Debug, Serialize)]
/// Raw relative price comparison with compatibility and freshness evidence.
pub struct BasisView {
    /// Originating market-data source.
    pub source: String,
    /// Reference source used for the basis comparison.
    pub reference: String,
    /// Classification or unavailable-data reason, absent when evidence meets the criteria.
    pub reason: Option<String>,
    /// Native source and reference quote currencies, without implied conversion.
    pub quote_currencies: [Option<String>; 2],
    /// Whether an FX conversion has been applied; currently false.
    pub fx_adjusted: bool,
    /// Relative price difference in basis points, absent when inputs are unavailable.
    pub bps: Option<f64>,
    /// Source and reference quote ages in seconds since their original receipts.
    pub age_s: [Option<f64>; 2],
}
#[derive(Clone, Debug, Serialize)]
/// Serializable observed-prefix projection; taking it never trains the core.
pub struct Snapshot {
    /// Measurement behavior contract identifier.
    pub version: String,
    /// Implementation fingerprint of the resolved measurement configuration.
    pub config_version: String,
    /// Fully resolved configuration used for this state.
    pub config: Config,
    /// Snapshot cursor in monotonic availability nanoseconds.
    pub as_of_ns: Option<u64>,
    /// Last applied capture sequence, without future records.
    pub capture_sequence: Option<u64>,
    /// Name of the clock establishing observation availability.
    pub receipt_clock: String,
    /// Name of the exchange clock used for session membership.
    pub range_clock: String,
    /// IANA timezone resolving the local opening window.
    pub range_timezone: String,
    /// Independent state for supported public streams, including unavailable sources.
    pub sources: BTreeMap<Source, SourceView>,
    /// Raw source/reference quote comparisons with freshness and compatibility evidence.
    pub basis: BTreeMap<String, BasisView>,
}

struct ReceivedTrade<'a> {
    ns: u64,
    original: u64,
    wall: Option<u64>,
    sequence: Option<u64>,
    channel: &'a str,
    event: u64,
    price: f64,
    size: f64,
    side: i8,
    identity: &'a str,
}
struct SourceState {
    name: Source,
    config: Config,
    quote: Stream,
    trade: Stream,
    range: RangeState,
    market: Option<String>,
    session: Option<String>,
    event: Option<u64>,
    ordinal: Option<u64>,
    counters: BTreeMap<String, u64>,
    seen: HashSet<String>,
    seen_order: VecDeque<String>,
    active: Vec<Encounter>,
    recent: VecDeque<EncounterRow>,
    serial: u64,
}
impl SourceState {
    fn new(name: Source, config: &Config) -> Self {
        Self {
            name,
            config: config.clone(),
            quote: Stream::new(config),
            trade: Stream::new(config),
            range: RangeState::new(config),
            market: None,
            session: None,
            event: None,
            ordinal: None,
            counters: BTreeMap::new(),
            seen: HashSet::new(),
            seen_order: VecDeque::new(),
            active: Vec::new(),
            recent: VecDeque::new(),
            serial: 0,
        }
    }
    fn count(&mut self, name: &str) {
        *self.counters.entry(name.into()).or_default() += 1;
    }
    fn mark_break(&mut self) {
        self.count("trade_breaks");
    }
    fn save_recent(&mut self, row: EncounterRow) {
        if self.recent.len() == self.config.recent_encounters {
            self.recent.pop_front();
        }
        self.recent.push_back(row);
    }
    fn close(&mut self, reason: &str) {
        for mut encounter in std::mem::take(&mut self.active) {
            encounter.row.state = "insufficient_evidence".into();
            encounter.row.reason = Some(reason.into());
            encounter.row.complete = true;
            self.save_recent(encounter.row);
        }
    }
    fn reset(&mut self, reason: &str) {
        self.mark_break();
        self.quote.clear();
        self.trade.clear();
        self.ordinal = None;
        if !self.range.closed && self.range.start.is_some() {
            self.range.fail(reason);
        }
        self.close(reason);
    }
    fn break_trade(&mut self, mut event: Option<u64>, wall: Option<u64>) -> Result<(), CoreError> {
        self.mark_break();
        if let Some(wall) = wall
            && event.is_none_or(|event| {
                event.abs_diff(wall) as f64 > self.config.or_max_gap_s * NS as f64
            })
        {
            event = Some(wall);
        }
        if let Some(event) = event {
            self.range.ensure_window(event)?;
            if let (Some(start), Some(end)) = (self.range.start, self.range.end)
                && start <= i128::from(event)
                && i128::from(event) < end
            {
                self.range.fail("invalid_range_trade");
            }
        } else if !self.range.closed {
            self.range.fail("invalid_range_trade");
        }
        self.trade.clear();
        self.close("invalid_trade");
        Ok(())
    }
    fn put_trade(&mut self, t: ReceivedTrade<'_>, config_version: &str) -> Result<(), CoreError> {
        if self.seen.contains(t.identity) {
            self.count("duplicate_trades");
            return Ok(());
        }
        if self.seen_order.len() == self.config.dedup_capacity
            && let Some(old) = self.seen_order.pop_front()
        {
            self.seen.remove(&old);
        }
        self.seen.insert(t.identity.into());
        self.seen_order.push_back(t.identity.into());
        if self.event.is_some_and(|previous| t.event < previous) {
            self.mark_break();
            self.trade.invalidate("late_trade");
            self.count("late_trades");
            let in_range = self
                .range
                .start
                .zip(self.range.end)
                .is_some_and(|(start, end)| {
                    start <= i128::from(t.event) && i128::from(t.event) < end
                });
            let reason = if self.range.start.is_some() && (!self.range.closed || in_range) {
                self.range.fail("late_range_trade");
                "late_range_trade"
            } else {
                "late_trade"
            };
            self.close(reason);
            return Ok(());
        }
        if let Some(wall) = t.wall
            && t.event.abs_diff(wall) as f64 > self.config.or_max_gap_s * NS as f64
        {
            self.mark_break();
            self.trade.invalidate("trade_clock_mismatch");
            self.count("clock_mismatch_trades");
            self.range.ensure_window(wall)?;
            let receipt_inside = self
                .range
                .start
                .zip(self.range.end)
                .is_some_and(|(s, e)| s <= i128::from(wall) && i128::from(wall) < e);
            let event_inside = self
                .range
                .start
                .zip(self.range.end)
                .is_some_and(|(s, e)| s <= i128::from(t.event) && i128::from(t.event) < e);
            if receipt_inside || !self.range.closed || event_inside {
                self.range.fail("trade_clock_mismatch");
            }
            self.close("trade_clock_mismatch");
            return Ok(());
        }
        let previous_ns = if self.trade.evidence_reason.is_some() {
            None
        } else {
            self.trade.ns
        };
        let previous_price = self.trade.price;
        let delta = previous_ns.map_or(0, |ns| t.ns.saturating_sub(ns));
        let previous_receipt = previous_ns.and(self.trade.original_ns);
        let max_age = self.config.max_age_s * NS as f64;
        let stale = t.ns.saturating_sub(t.original) as f64 > max_age
            || previous_receipt
                .is_some_and(|receipt| t.ns.saturating_sub(receipt) as f64 > max_age);
        let previous_date = self.range.date.clone();
        let gap =
            previous_receipt.map_or(0, |receipt| delta.max(t.original.saturating_sub(receipt)));
        self.range
            .put(t.event, t.price, previous_ns.and(self.event), gap)?;
        self.event = Some(t.event);
        self.trade.put(t.ns, t.original, t.price, t.channel);
        if previous_date != self.range.date || stale {
            let reason = if previous_date != self.range.date {
                "session_boundary"
            } else {
                "stale"
            };
            self.mark_break();
            self.close(reason);
            return Ok(());
        }
        let Some(previous_price) = previous_price.filter(|_| previous_ns.is_some()) else {
            return Ok(());
        };
        // Match the reference's insertion order, including serial encounter identities.
        for name in [
            "ORH", "ORL", "ORM", "U1", "D1", "U2", "D2", "U3", "D3", "U4", "D4",
        ] {
            let Some(&level) = self.range.levels.get(name).filter(|&&level| level > 0.0) else {
                continue;
            };
            let band = level * self.config.band_bps / 10000.0;
            let up = previous_price < level - band && t.price >= level - band;
            let down = previous_price > level + band && t.price <= level + band;
            if !up && !down {
                continue;
            }
            let direction = if up { 1 } else { -1 };
            if let Some(index) = self.active.iter().position(|encounter| {
                encounter.row.level == name && encounter.row.direction == direction
            }) {
                let mut prior = self.active.remove(index);
                prior.row.complete = true;
                prior.row.reason = Some("next_arrival".into());
                self.save_recent(prior.row);
            }
            self.serial += 1;
            let row = EncounterRow {
                id: format!(
                    "{}/{}/{}/{}/{}/{}",
                    self.name.name(),
                    self.range.date.as_deref().unwrap_or("None"),
                    self.session.as_deref().unwrap_or("None"),
                    t.ns,
                    name,
                    self.serial
                ),
                source: self.name.name().into(),
                session_id: self.session.clone(),
                session_date: self.range.date.clone(),
                market: self.market.clone(),
                config_version: config_version.into(),
                level: name.into(),
                level_price: level,
                direction,
                start_ns: t.ns,
                last_ns: t.ns,
                start_wall_ns: t.wall,
                start_event_ns: t.event,
                start_receipt_ns: t.original,
                start_sequence: t.sequence,
                arrival_horizons: self.trade.horizons.clone(),
                arrival_price: t.price,
                skipped_touch: (t.price - level).abs() > band,
                arrival_speed_bps_s: (delta != 0)
                    .then(|| 10000.0 * (t.price / previous_price).ln() * NS as f64 / delta as f64),
                ..EncounterRow::default()
            };
            self.active
                .push(Encounter::new(row, direction, t.price, band));
        }
        let config = &self.config;
        let recent = &mut self.recent;
        self.active.retain_mut(|encounter| {
            encounter.update(
                EncounterObservation {
                    ns: t.ns,
                    wall: t.wall,
                    event: t.event,
                    price: t.price,
                    size: t.size,
                    side: t.side,
                },
                config,
            );
            if encounter.row.last_ns == t.ns {
                encounter.row.last_receipt_ns = t.original;
                encounter.row.last_sequence = t.sequence;
            }
            if encounter.row.complete {
                if recent.len() == config.recent_encounters {
                    recent.pop_front();
                }
                recent.push_back(encounter.row.clone());
                false
            } else {
                true
            }
        });
        Ok(())
    }
    fn view(&self, now: Option<u64>, wall: Option<u64>) -> SourceView {
        let trade = self.trade.view(now);
        let mut encounters: Vec<_> = self.recent.iter().cloned().collect();
        encounters.extend(self.active.iter().map(|encounter| {
            let mut row = encounter.row.clone();
            if trade.reason.as_deref() == Some("stale") {
                row.state = "insufficient_evidence".into();
                row.reason = Some("stale".into());
            }
            row
        }));
        SourceView {
            session_id: self.session.clone(),
            market: self.market.clone(),
            counters: self.counters.clone(),
            quote: self.quote.view(now),
            trade,
            encounters,
            opening_range: self.range.view(wall),
        }
    }
}

/// Owns one replay/live measurement state without performing external I/O.
pub struct Engine {
    config: Config,
    config_version: String,
    sources: BTreeMap<Source, SourceState>,
    ns: Option<u64>,
    wall: Option<u64>,
    grid: Option<u64>,
    sequence: Option<u64>,
}
impl Engine {
    /// Construct validated empty state and its configuration fingerprint.
    pub fn new(config: Config) -> Result<Self, CoreError> {
        config.validate()?;
        let canonical = serde_json::to_vec(&config)
            .map_err(|error| CoreError::InvalidConfig(error.to_string()))?;
        let digest = Sha256::digest(canonical);
        Ok(Self {
            sources: Source::ALL
                .into_iter()
                .map(|source| (source, SourceState::new(source, &config)))
                .collect(),
            config,
            config_version: format!("{VERSION}/rust-{:x}", digest),
            ns: None,
            wall: None,
            grid: None,
            sequence: None,
        })
    }
    /// Apply an available event without external I/O or clock reads.
    pub fn observe(&mut self, event: Event) -> Result<(), CoreError> {
        let max = i64::MAX as u64;
        if event.receipt_ns > max
            || event.available_ns > max
            || event.wall_ns.is_some_and(|wall| wall > max)
        {
            return Err(CoreError::InvalidEvent(
                "timestamp outside supported range".into(),
            ));
        }
        if let Payload::Quote { price } | Payload::Trade { price, .. } = &event.payload
            && (!price.is_finite() || !(1e-100..=1e100).contains(price))
        {
            return Err(CoreError::InvalidEvent("invalid typed price".into()));
        }
        if let Payload::Trade {
            event_ns,
            size,
            side,
            ..
        } = &event.payload
            && (*event_ns > max
                || !size.is_finite()
                || !(1e-100..=1e100).contains(size)
                || !(-1..=1).contains(side))
        {
            return Err(CoreError::InvalidEvent("invalid typed trade".into()));
        }
        let ns = self
            .ns
            .unwrap_or(0)
            .max(event.available_ns)
            .max(event.receipt_ns);
        self.ns = Some(ns);
        self.sequence = event.sequence;
        if let Some(wall) = event.wall_ns {
            self.wall = Some(
                wall.checked_add(ns - event.receipt_ns)
                    .ok_or_else(|| CoreError::InvalidEvent("wall clock overflow".into()))?,
            );
        }
        let grid = ns.checked_sub(1).map(|value| value / NS);
        if self.grid != grid {
            if let Some(grid) = grid {
                for source in self.sources.values_mut() {
                    source.quote.advance(grid);
                    source.trade.advance(grid);
                }
            }
            self.grid = grid;
        }
        let Some(source) = event.source.and_then(|name| self.sources.get_mut(&name)) else {
            return Ok(());
        };
        source.count("records");
        if ns > event.receipt_ns {
            source.count("delayed_submissions");
        }
        if let Some(session) = &event.session
            && source.session.as_ref() != Some(session)
        {
            if source.session.is_some() {
                source.reset("capture_session_changed");
                source.count("session_changes");
            }
            source.session = Some(session.clone());
        }
        if matches!(event.payload, Payload::Break) {
            source.count("interruptions");
            source.reset("capture_interruption");
            if let Some(wall) = event.wall_ns {
                source.range.interrupt_at(wall, "capture_interruption")?;
            }
            return Ok(());
        }
        if let Some(ordinal) = event.ordinal {
            if source
                .ordinal
                .is_some_and(|previous| ordinal > previous.saturating_add(1))
            {
                source.count("ordinal_gaps");
                source.reset("frame_gap");
            }
            source.ordinal = Some(ordinal);
        }
        if matches!(event.payload, Payload::Recovered) {
            source.count("recovered_excluded");
            return Ok(());
        }
        if matches!(event.payload, Payload::InvalidRecord) {
            source.count("invalid_records");
            return Ok(());
        }
        if let Some(market) = &event.market {
            if source
                .market
                .as_ref()
                .is_some_and(|previous| previous != market)
            {
                source.count("unexpected_market");
                return Ok(());
            }
            source.market = Some(market.clone());
        }
        match &event.payload {
            Payload::InvalidTrade { event_ns } => {
                source.count("invalid_records");
                source.break_trade(*event_ns, event.wall_ns)?;
            }
            Payload::Quote { price } => {
                if source
                    .quote
                    .original_ns
                    .is_some_and(|previous| event.receipt_ns < previous)
                {
                    source.count("late_quotes");
                } else {
                    source
                        .quote
                        .put(ns, event.receipt_ns, *price, &event.channel);
                }
            }
            Payload::Trade {
                event_ns,
                price,
                size,
                side,
                identity,
            } => {
                source.put_trade(
                    ReceivedTrade {
                        ns,
                        original: event.receipt_ns,
                        wall: event.wall_ns,
                        sequence: event.sequence,
                        channel: &event.channel,
                        event: *event_ns,
                        price: *price,
                        size: *size,
                        side: *side,
                        identity,
                    },
                    &self.config_version,
                )?;
            }
            Payload::InvalidQuote => {
                source.count("invalid_records");
                source.quote.clear();
            }
            Payload::NonPriceTrade => source.count("non_price_forming"),
            Payload::UnavailableQuote => {
                if source.quote.channel.as_deref() != Some(&event.channel) {
                    source.count("unavailable_bbo");
                } else {
                    source.count("invalid_records");
                    source.quote.clear();
                }
            }
            _ => {}
        }
        Ok(())
    }
    /// Project the observed prefix at an optional later clock without training history.
    pub fn snapshot(&self, now: Option<u64>) -> Result<Snapshot, CoreError> {
        if now.is_some_and(|now| now > i64::MAX as u64 || self.ns.is_some_and(|ns| now < ns)) {
            return Err(CoreError::SnapshotBeforeCursor);
        }
        let now = now.or(self.ns);
        let wall = self
            .wall
            .zip(now.zip(self.ns))
            .and_then(|(wall, (now, ns))| wall.checked_add(now - ns));
        let sources: BTreeMap<_, _> = self
            .sources
            .iter()
            .map(|(name, source)| (*name, source.view(now, wall)))
            .collect();
        let mut basis = BTreeMap::new();
        for (label, name) in [
            ("perp_minus_spot", Source::BinancePerpBook),
            ("paradex_minus_spot", Source::Paradex),
        ] {
            let Some(left_source) = sources.get(&name) else {
                continue;
            };
            let Some(right_source) = sources.get(&Source::BinanceSpot) else {
                continue;
            };
            let left = &left_source.quote;
            let right = &right_source.quote;
            let mut reason = left.reason.clone().or(right.reason.clone());
            let (base, currency) = market_pair(left_source.market.as_deref());
            let (reference_base, reference_currency) = market_pair(right_source.market.as_deref());
            let stable = |currency: Option<&str>| {
                currency.is_some_and(|c| ["USD", "USDT", "USDC"].contains(&c))
            };
            let compatible = currency == reference_currency
                || (stable(currency.as_deref()) && stable(reference_currency.as_deref()));
            if base.is_none() || base != reference_base || !compatible {
                reason = reason.or(Some("incompatible_markets".into()));
            }
            let bps = if reason.is_none() {
                left.price
                    .zip(right.price)
                    .map(|(l, r)| 10000.0 * (l / r - 1.0))
            } else {
                None
            };
            basis.insert(
                label.into(),
                BasisView {
                    source: name.name().into(),
                    reference: "binance_spot".into(),
                    reason,
                    quote_currencies: [currency, reference_currency],
                    fx_adjusted: false,
                    bps,
                    age_s: [left.age_s, right.age_s],
                },
            );
        }
        Ok(Snapshot {
            version: VERSION.into(),
            config_version: self.config_version.clone(),
            config: self.config.clone(),
            as_of_ns: now,
            capture_sequence: self.sequence,
            receipt_clock: "monotonic_availability".into(),
            range_clock: "exchange_transaction_or_event".into(),
            range_timezone: self.config.session_timezone.clone(),
            sources,
            basis,
        })
    }
}
fn market_pair(market: Option<&str>) -> (Option<String>, Option<String>) {
    let Some(market) = market else {
        return (None, None);
    };
    let symbol = market
        .to_uppercase()
        .trim_end_matches("-PERP")
        .replace('-', "");
    for currency in ["USDT", "USDC", "USD", "BTC", "ETH"] {
        if let Some(base) = symbol
            .strip_suffix(currency)
            .filter(|base| !base.is_empty())
        {
            return (Some(base.into()), Some(currency.into()));
        }
    }
    (None, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn quote(ns: u64, price: f64) -> Event {
        Event {
            source: Some(Source::BinanceSpot),
            receipt_ns: ns,
            available_ns: ns,
            wall_ns: Some(1_795_651_200 * NS + ns),
            sequence: Some(ns),
            source_sequence: None,
            source_event_time_ns: None,
            source_transaction_time_ns: None,
            original_capture_sequence: None,
            parent_capture_sequence: None,
            session: Some("a".into()),
            market: Some("BTCUSDT".into()),
            channel: "bbo".into(),
            ordinal: None,
            payload: Payload::Quote { price },
        }
    }
    #[test]
    fn rejects_snapshot_before_observed_prefix() {
        let mut engine = Engine::new(Config::default()).unwrap();
        engine.observe(quote(2 * NS, 100.0)).unwrap();
        assert!(matches!(
            engine.snapshot(Some(NS)),
            Err(CoreError::SnapshotBeforeCursor)
        ));
    }
    #[test]
    fn polling_does_not_train_or_change_state() {
        let mut engine = Engine::new(Config::default()).unwrap();
        for second in 0..10 {
            engine
                .observe(quote(second * NS, 100.0 + second as f64))
                .unwrap();
        }
        let before = serde_json::to_value(engine.snapshot(None).unwrap()).unwrap();
        engine.snapshot(Some(12 * NS)).unwrap();
        assert_eq!(
            before,
            serde_json::to_value(engine.snapshot(None).unwrap()).unwrap()
        );
    }
    #[test]
    fn overflowed_wall_clock_is_an_error() {
        let mut engine = Engine::new(Config::default()).unwrap();
        let mut event = quote(1, 100.0);
        event.wall_ns = Some(u64::MAX);
        assert!(engine.observe(event).is_err());
    }
    #[test]
    fn configuration_fingerprint_is_stable_and_changes_with_risk_inputs() {
        let first = Engine::new(Config::default())
            .unwrap()
            .snapshot(None)
            .unwrap();
        let same = Engine::new(Config::default())
            .unwrap()
            .snapshot(None)
            .unwrap();
        let different = Engine::new(Config {
            band_bps: 2.0,
            ..Config::default()
        })
        .unwrap()
        .snapshot(None)
        .unwrap();
        assert_eq!(first.config_version, same.config_version);
        assert_ne!(first.config_version, different.config_version);
    }

    #[test]
    fn first_opening_trade_cannot_erase_a_gap_after_the_session_opened() {
        const OPEN: u64 = 1_767_225_600 * NS;
        for (gap_wall, expected) in [(OPEN - 1, None), (OPEN + 1, Some("capture_interruption"))] {
            let mut engine = Engine::new(Config {
                session_timezone: "UTC".into(),
                range_start: "00:00".into(),
                range_minutes: 1,
                ..Config::default()
            })
            .unwrap();
            engine
                .observe(Event {
                    wall_ns: Some(gap_wall),
                    payload: Payload::Break,
                    ..quote(1, 100.0)
                })
                .unwrap();
            for (elapsed, receipt) in [(0, 2), (30 * NS, 30 * NS), (60 * NS, 60 * NS)] {
                engine
                    .observe(Event {
                        wall_ns: Some(OPEN + receipt),
                        session: Some("b".into()),
                        payload: Payload::Trade {
                            event_ns: OPEN + elapsed,
                            price: 100.0,
                            size: 1.0,
                            side: 1,
                            identity: elapsed.to_string(),
                        },
                        ..quote(receipt, 100.0)
                    })
                    .unwrap();
            }
            let snapshot = engine.snapshot(None).unwrap();
            let range = &snapshot.sources[&Source::BinanceSpot].opening_range;
            assert_eq!(range.reason.as_deref(), expected);
        }
    }
}
