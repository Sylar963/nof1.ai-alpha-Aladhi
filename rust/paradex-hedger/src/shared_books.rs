//! Assemble exact venue book observations at the shared availability cursor.

use crate::paradex_shadow::ParadexShadow;
use hedger_core::book::{BookLevel, BookTop, FreshBook, StampedBookTop};
use hedger_core::paradex_book::ParadexBookLevel;
use hedger_core::{Event, NS, Payload, Source};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

pub(crate) const MAX_AGE_NS: u64 = 3 * NS;
pub(crate) const PARADEX_UNIT: &str = "0.00000001";
const PARADEX_SNAPSHOT_DEPTH: NonZeroUsize = NonZeroUsize::new(15).unwrap();

pub(crate) struct SharedBooks {
    books: BTreeMap<Source, SourceBook>,
    paradex: ParadexShadow,
}

#[derive(Default)]
struct SourceBook {
    top: FreshBook,
    session: Option<String>,
    ordinal: Option<u64>,
    market: Option<String>,
    binance_snapshot_installed: bool,
}

impl SourceBook {
    fn reset(&mut self, source: Source, paradex: &mut ParadexShadow) {
        self.top.reset();
        self.binance_snapshot_installed = false;
        if source == Source::Paradex {
            paradex.reset();
        }
    }

    fn bind_market(&mut self, market: &str, native: Option<&Value>) -> bool {
        if self.market.as_deref().is_some_and(|known| known != market)
            || native.is_some_and(|native| native.as_str() != Some(market))
        {
            return false;
        }
        self.market.get_or_insert_with(|| market.to_owned());
        true
    }
}

impl Default for SharedBooks {
    fn default() -> Self {
        Self {
            books: BTreeMap::new(),
            paradex: ParadexShadow::new(PARADEX_SNAPSHOT_DEPTH),
        }
    }
}

impl SharedBooks {
    pub(crate) fn with_units(units: &Value) -> Self {
        let mut books = Self::default();
        for source in Source::ALL.into_iter().chain([Source::ThalexTestnet]) {
            if let Some(market) = units[source.name()]["market"].as_str() {
                books.books.entry(source).or_default().market = Some(market.to_owned());
            }
        }
        books
    }

    pub(crate) fn observe(&mut self, source: Source, row: &Map<String, Value>, event: &Event) {
        let state = self.books.entry(source).or_default();
        if let Some(session) = &event.session
            && state.session.as_ref() != Some(session)
        {
            state.reset(source, &mut self.paradex);
            state.session = Some(session.clone());
            state.ordinal = None;
        }

        let kind = row.get("kind").and_then(Value::as_str);
        let native_status = row.get("depth_sequence_status").and_then(Value::as_str);
        let connection_break = matches!(event.payload, Payload::Break)
            || matches!(
                kind,
                Some("connection_start" | "connection_end" | "quarantine")
            );
        let depth_break = kind == Some("gap")
            || native_status == Some("gap")
            || (kind == Some("depth_alignment")
                && row.get("state").and_then(Value::as_str) == Some("gap"));
        if connection_break {
            state.ordinal = None;
        }
        let ordinal_gap = event.ordinal.is_some_and(|ordinal| {
            state
                .ordinal
                .replace(ordinal)
                .is_some_and(|previous| ordinal > previous.saturating_add(1))
        });
        if connection_break || depth_break || ordinal_gap {
            state.reset(source, &mut self.paradex);
        }
        if connection_break || depth_break {
            return;
        }

        let native_market_field = match (source, kind) {
            (Source::Paradex, Some("depth")) => Some("market"),
            (Source::BinanceSpot | Source::BinancePerpBook, Some("depth")) => Some("s"),
            (Source::BinanceSpot | Source::BinancePerpBook, Some("depth_snapshot")) => {
                Some("symbol")
            }
            (Source::ThalexTestnet, Some("bbo")) => None,
            _ => return,
        };
        let payload = row.get("payload").and_then(Value::as_object);
        let market = event
            .market
            .as_deref()
            .or_else(|| row.get("market").and_then(Value::as_str))
            .filter(|market| !market.is_empty());
        if matches!(event.payload, Payload::InvalidRecord | Payload::Recovered)
            || row.get("recovered").and_then(Value::as_bool) == Some(true)
            || payload
                .and_then(|payload| payload.get("recovered"))
                .and_then(Value::as_bool)
                == Some(true)
            || event.receipt_ns > event.available_ns
        {
            state.reset(source, &mut self.paradex);
            return;
        }
        let (Some(payload), Some(market)) = (payload, market) else {
            state.reset(source, &mut self.paradex);
            return;
        };
        let native_market = native_market_field.and_then(|field| payload.get(field));
        if !state.bind_market(market, native_market) {
            state.reset(source, &mut self.paradex);
            return;
        }

        let projection = match source {
            Source::Paradex => {
                if event.source_sequence.is_some_and(|sequence| {
                    payload.get("seq_no").and_then(Value::as_u64) != Some(sequence)
                }) {
                    state.reset(source, &mut self.paradex);
                    return;
                }
                self.paradex
                    .observe(row.get("payload").unwrap_or(&Value::Null));
                let (sequence, best) = self.paradex.view();
                sequence.zip(best.and_then(|(bid, ask)| {
                    Some(BookTop {
                        bid: paradex_level(bid)?,
                        ask: paradex_level(ask)?,
                    })
                }))
            }
            Source::BinanceSpot | Source::BinancePerpBook => {
                let snapshot = kind == Some("depth_snapshot");
                let Some(book) = row.get("binance_book").filter(|book| book.is_object()) else {
                    state.reset(source, &mut self.paradex);
                    return;
                };
                if !valid_binance_depth(payload, event, source, snapshot) {
                    state.reset(source, &mut self.paradex);
                    return;
                }
                if snapshot && native_status != Some("retry") {
                    state.binance_snapshot_installed = true;
                }
                if native_status == Some("awaiting_bridge") {
                    state.top.reset();
                    return;
                }
                if !state.binance_snapshot_installed
                    || matches!(
                        native_status,
                        Some("awaiting_snapshot" | "pre_snapshot" | "stale" | "retry")
                    )
                {
                    return;
                }
                binance_top(book)
            }
            Source::ThalexTestnet => {
                if market != crate::thalex_public::MARKET
                    || row.get("channel").and_then(Value::as_str)
                        != Some(crate::thalex_public::CHANNEL)
                {
                    state.reset(source, &mut self.paradex);
                    return;
                }
                event.ordinal.zip(
                    row.get("raw")
                        .and_then(Value::as_str)
                        .and_then(crate::thalex_public::top),
                )
            }
            Source::BinancePerpMarket => return,
        };
        state
            .top
            .observe(projection.map(|(sequence, top)| StampedBookTop {
                sequence,
                receipt_ns: event.receipt_ns,
                available_ns: event.available_ns,
                top,
            }));
    }

    pub(crate) fn snapshot(&self, now: u64, units: &Value) -> BTreeMap<&'static str, Value> {
        Source::ALL
            .into_iter()
            .chain([Source::ThalexTestnet])
            .filter_map(|source| {
                let units = units.get(source.name()).filter(|units| units.is_object())?;
                let observation = self.at(source, now);
                let last = self
                    .books
                    .get(&source)
                    .and_then(|book| book.top.last())
                    .filter(|last| last.available_ns <= now);
                let status = match (observation, last) {
                    (Some(_), _) => "fresh",
                    (None, Some(_)) => "stale",
                    (None, None) => "unavailable",
                };
                Some((
                    source.name(),
                    json!({
                        "status": status,
                        "units": units,
                        "last_receipt_age_ns": last.map(|last| now - last.receipt_ns),
                        "observation": observation,
                    }),
                ))
            })
            .collect()
    }

    pub(crate) fn at(&self, source: Source, now: u64) -> Option<StampedBookTop> {
        self.books.get(&source)?.top.at(now, MAX_AGE_NS)
    }
}

fn valid_binance_depth(
    payload: &Map<String, Value>,
    event: &Event,
    source: Source,
    snapshot: bool,
) -> bool {
    let sequence = if snapshot { "lastUpdateId" } else { "u" };
    let Some(sequence) = payload.get(sequence).and_then(Value::as_u64) else {
        return false;
    };
    let fields = if snapshot {
        ["bids", "asks"]
    } else {
        ["b", "a"]
    };
    if event
        .source_sequence
        .is_some_and(|native| native != sequence)
        || !fields
            .into_iter()
            .all(|field| payload.get(field).is_some_and(Value::is_array))
    {
        return false;
    }
    snapshot
        || (payload.get("e").and_then(Value::as_str) == Some("depthUpdate")
            && payload.get("s").is_some_and(Value::is_string)
            && payload
                .get("U")
                .and_then(Value::as_u64)
                .is_some_and(|first| first <= sequence)
            && if source == Source::BinanceSpot {
                !payload.contains_key("pu")
            } else {
                payload
                    .get("pu")
                    .and_then(Value::as_u64)
                    .is_some_and(|previous| previous < sequence)
            })
}

fn binance_top(book: &Value) -> Option<(u64, BookTop)> {
    let best = &book["best"];
    Some((
        book["sequence"].as_u64()?,
        BookTop {
            bid: BookLevel {
                price_ticks: best["bid_ticks"].as_u64()?,
                quantity_lots: best["bid_lots"].as_u64()?,
            },
            ask: BookLevel {
                price_ticks: best["ask_ticks"].as_u64()?,
                quantity_lots: best["ask_lots"].as_u64()?,
            },
        },
    ))
}

fn paradex_level(level: ParadexBookLevel) -> Option<BookLevel> {
    Some(BookLevel {
        price_ticks: u64::try_from(level.price_mantissa).ok()?,
        quantity_lots: u64::try_from(level.size_mantissa).ok()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::normalize;
    use Source::{BinancePerpBook, BinanceSpot, Paradex};

    fn observe(
        books: &mut SharedBooks,
        source: Source,
        (receipt_ns, available_ns): (u64, u64),
        mut row: Value,
    ) {
        row["source"] = json!(source.name());
        row["received_monotonic_ns"] = json!(receipt_ns);
        row["available_monotonic_ns"] = json!(available_ns);
        let row = row.as_object().unwrap();
        let event = normalize(row, available_ns).unwrap();
        books.observe(event.source.unwrap(), row, &event);
    }

    fn binance_snapshot(sequence: u64, bid_ticks: u64) -> Value {
        json!({
            "kind": "depth_snapshot", "measurement_scope": "depth",
            "market": "BTCUSDT",
            "payload": {"lastUpdateId": sequence - 1, "bids": [], "asks": []},
            "binance_book": {"sequence": sequence, "best": {
                "bid_ticks": bid_ticks, "bid_lots": 13,
                "ask_ticks": bid_ticks + 1, "ask_lots": 21,
            }},
        })
    }

    fn binance_delta(sequence: u64, bid_ticks: u64) -> Value {
        let mut row = binance_snapshot(sequence, bid_ticks);
        row["kind"] = json!("depth");
        row["payload"] = json!({
            "e": "depthUpdate", "s": "BTCUSDT", "U": sequence, "u": sequence, "b": [], "a": [],
        });
        row
    }

    #[test]
    fn delayed_availability_and_duplicate_sequence_keep_original_receipt_age() {
        let mut books = SharedBooks::default();
        let units = json!({"binance_spot": {
            "market": "BTCUSDT", "tick_size": "0.01", "step_size": "0.00001",
            "depth_feed": "sequenced_deltas",
        }});
        let source = BinanceSpot.name();
        let sequence = (1_u64 << 53) + 1;
        observe(
            &mut books,
            BinanceSpot,
            (10, 20),
            binance_snapshot(sequence, 6_041_501),
        );

        assert_eq!(
            books.snapshot(19, &units)[source],
            json!({"status": "unavailable", "units": units[source],
                "last_receipt_age_ns": null, "observation": null})
        );
        assert_eq!(
            books.snapshot(20, &units)[source],
            json!({
                "status": "fresh", "units": units[source], "last_receipt_age_ns": 10,
                "observation": {"sequence": sequence, "receipt_ns": 10, "available_ns": 20,
                    "top": {"bid": {"price_ticks": 6_041_501, "quantity_lots": 13},
                        "ask": {"price_ticks": 6_041_502, "quantity_lots": 21}}},
            })
        );

        let mut duplicate = binance_delta(sequence, 6_041_501);
        duplicate["depth_sequence_status"] = json!("stale");
        observe(&mut books, BinanceSpot, (30, 31), duplicate);
        assert!(books.at(BinanceSpot, 10 + MAX_AGE_NS).is_some());
        assert_eq!(
            books.snapshot(11 + MAX_AGE_NS, &units)[source],
            json!({
                "status": "stale", "units": units[source],
                "last_receipt_age_ns": MAX_AGE_NS + 1, "observation": null,
            })
        );
    }

    #[test]
    fn binance_gap_and_reconnect_each_require_a_new_snapshot() {
        let mut books = SharedBooks::default();
        observe(&mut books, BinanceSpot, (1, 2), binance_snapshot(100, 500));
        observe(
            &mut books,
            BinancePerpBook,
            (2, 3),
            binance_snapshot(100, 600),
        );
        let perp = books.at(BinancePerpBook, 3).unwrap();

        observe(
            &mut books,
            BinanceSpot,
            (3, 4),
            json!({
                "kind": "gap", "measurement_scope": "depth", "reason": "depth_sequence_gap",
            }),
        );
        assert!(books.at(BinanceSpot, 4).is_none());
        assert_eq!(books.at(BinancePerpBook, 4), Some(perp));

        observe(&mut books, BinanceSpot, (4, 5), binance_snapshot(105, 501));
        assert_eq!(books.at(BinanceSpot, 5).unwrap().sequence, 105);

        observe(
            &mut books,
            BinanceSpot,
            (5, 6),
            json!({"kind": "connection_start"}),
        );
        assert!(books.at(BinanceSpot, 6).is_none());
        observe(
            &mut books,
            BinanceSpot,
            (6, 7),
            json!({
                "kind": "depth", "measurement_scope": "depth",
                "depth_sequence_status": "awaiting_snapshot",
                "binance_book": {"sequence": null, "best": null},
            }),
        );
        assert!(books.at(BinanceSpot, 7).is_none());

        observe(&mut books, BinanceSpot, (7, 8), binance_snapshot(40, 503));
        assert!(books.at(BinanceSpot, 7).is_none());
        let spot = books.at(BinanceSpot, 8).unwrap();
        assert_eq!(spot.sequence, 40);
        assert_eq!(spot.top.bid.price_ticks, 503);

        observe(
            &mut books,
            BinanceSpot,
            (8, 9),
            json!({
                "kind": "gap", "reason": "connection_closed",
            }),
        );
        assert!(books.at(BinanceSpot, 9).is_none());
        assert_eq!(books.at(BinancePerpBook, 9), Some(perp));
    }

    #[test]
    fn changed_session_accepts_lower_snapshot_sequence_without_a_start_row() {
        let mut books = SharedBooks::default();
        let mut first = binance_snapshot(100, 500);
        first["session_id"] = json!("one");
        observe(&mut books, BinanceSpot, (1, 2), first);

        let mut replacement = binance_snapshot(2, 600);
        replacement["session_id"] = json!("two");
        observe(&mut books, BinanceSpot, (3, 4), replacement);

        assert_eq!(books.at(BinanceSpot, 4).unwrap().top.bid.price_ticks, 600);
    }

    #[test]
    fn recovered_depth_cannot_supply_live_book_evidence() {
        let mut books = SharedBooks::default();
        let mut recovered = binance_snapshot(100, 500);
        recovered["recovered"] = json!(true);
        observe(&mut books, BinanceSpot, (1, 2), recovered);
        assert!(books.at(BinanceSpot, 2).is_none());

        observe(
            &mut books,
            Paradex,
            (2, 3),
            json!({"kind": "depth", "market": "BTC-USD-PERP", "payload": {
                "pkg_type": "SNAPSHOT", "seq_no": 30, "recovered": true,
                "bids": [["100", "1"]], "asks": [["101", "1"]],
            }}),
        );
        assert!(books.at(Paradex, 3).is_none());
    }

    fn paradex_snapshot(market: &str, ordinal: u64) -> Value {
        json!({
            "kind": "depth", "market": market, "frame_ordinal": ordinal,
            "payload": {"market": market, "pkg_type": "SNAPSHOT", "seq_no": ordinal,
                "bids": [["100", "1"]], "asks": [["101", "1"]]},
        })
    }

    #[test]
    fn missing_frame_ordinal_invalidates_the_book_on_the_next_frame() {
        let mut books = SharedBooks::default();
        observe(
            &mut books,
            Paradex,
            (1, 1),
            paradex_snapshot("BTC-USD-PERP", 1),
        );
        observe(
            &mut books,
            Paradex,
            (2, 2),
            json!({"kind": "control", "frame_ordinal": 3}),
        );
        assert!(books.at(Paradex, 2).is_none());
    }

    #[test]
    fn sequence_gap_row_cannot_install_its_own_book() {
        let mut books = SharedBooks::default();
        observe(
            &mut books,
            Paradex,
            (1, 1),
            paradex_snapshot("BTC-USD-PERP", 1),
        );
        let mut gap = paradex_snapshot("BTC-USD-PERP", 2);
        gap["depth_sequence_status"] = json!("gap");
        observe(&mut books, Paradex, (2, 2), gap);
        assert!(books.at(Paradex, 2).is_none());
    }

    #[test]
    fn book_cannot_change_market_within_a_session() {
        let mut books = SharedBooks::default();
        observe(
            &mut books,
            Paradex,
            (1, 1),
            paradex_snapshot("BTC-USD-PERP", 1),
        );
        observe(
            &mut books,
            Paradex,
            (2, 2),
            paradex_snapshot("ETH-USD-PERP", 2),
        );
        assert!(books.at(Paradex, 2).is_none());
    }

    #[test]
    fn depth_projection_requires_native_payload() {
        let mut books = SharedBooks::default();
        for scope in [json!(null), json!("depth")] {
            observe(&mut books, BinanceSpot, (1, 1), binance_snapshot(10, 500));
            assert!(books.at(BinanceSpot, 1).is_some());
            let mut malformed = binance_delta(11, 600);
            malformed["measurement_scope"] = scope;
            malformed.as_object_mut().unwrap().remove("payload");
            observe(&mut books, BinanceSpot, (2, 2), malformed);
            assert!(books.at(BinanceSpot, 2).is_none());
        }
    }

    #[test]
    fn binance_delta_after_capture_gap_cannot_restore_depth_without_a_snapshot() {
        let mut books = SharedBooks::default();
        observe(&mut books, BinanceSpot, (1, 1), binance_snapshot(10, 500));
        observe(
            &mut books,
            BinanceSpot,
            (2, 2),
            json!({
                "kind": "depth_alignment", "measurement_scope": "depth", "state": "gap",
            }),
        );
        observe(&mut books, BinanceSpot, (3, 3), binance_delta(11, 501));
        assert!(books.at(BinanceSpot, 3).is_none());
        observe(&mut books, BinanceSpot, (4, 4), binance_snapshot(12, 502));
        assert_eq!(books.at(BinanceSpot, 4).unwrap().sequence, 12);
    }

    #[test]
    fn capture_market_rejects_foreign_first_snapshot_and_conflicting_native_market() {
        let mut books = SharedBooks::with_units(&json!({"paradex": {"market": "BTC-USD-PERP"}}));
        observe(
            &mut books,
            Paradex,
            (1, 1),
            paradex_snapshot("ETH-USD-PERP", 1),
        );
        assert!(books.at(Paradex, 1).is_none());

        let mut mislabeled = paradex_snapshot("BTC-USD-PERP", 2);
        mislabeled["payload"]["market"] = json!("ETH-USD-PERP");
        observe(&mut books, Paradex, (2, 2), mislabeled);
        assert!(books.at(Paradex, 2).is_none());

        observe(
            &mut books,
            Paradex,
            (3, 3),
            paradex_snapshot("BTC-USD-PERP", 3),
        );
        assert_eq!(books.at(Paradex, 3).unwrap().sequence, 3);
    }

    #[test]
    fn paradex_sequence_gap_clears_projection_until_replacement() {
        let mut books = SharedBooks::default();
        observe(&mut books, BinanceSpot, (0, 1), binance_snapshot(20, 500));
        let binance = books.at(BinanceSpot, 1).unwrap();
        observe(
            &mut books,
            Paradex,
            (1, 2),
            json!({"kind": "depth", "market": "BTC-USD-PERP", "payload": {
                "pkg_type": "SNAPSHOT", "seq_no": 10,
                "bids": [["60414.60000000", "0.00057000"]],
                "asks": [["60530.00000000", "0.00048000"]],
            }}),
        );
        assert_eq!(books.at(Paradex, 2).unwrap().sequence, 10);

        for seq in [12, 13] {
            observe(
                &mut books,
                Paradex,
                (seq, seq + 1),
                json!({"kind": "depth", "market": "BTC-USD-PERP", "payload": {
                    "pkg_type": "DELTA", "seq_no": seq, "bids": [], "asks": [],
                }}),
            );
            assert!(books.at(Paradex, seq + 1).is_none());
            assert_eq!(books.at(BinanceSpot, seq + 1), Some(binance));
        }

        observe(
            &mut books,
            Paradex,
            (14, 15),
            json!({"kind": "depth", "market": "BTC-USD-PERP", "payload": {
                "pkg_type": "SNAPSHOT", "seq_no": 14,
                "bids": [["60415.00000001", "0.00010001"]],
                "asks": [["60415.00000002", "0.00020002"]],
            }}),
        );
        assert_eq!(
            books.at(Paradex, 15),
            Some(StampedBookTop {
                sequence: 14,
                receipt_ns: 14,
                available_ns: 15,
                top: BookTop {
                    bid: BookLevel {
                        price_ticks: 6_041_500_000_001,
                        quantity_lots: 10_001
                    },
                    ask: BookLevel {
                        price_ticks: 6_041_500_000_002,
                        quantity_lots: 20_002
                    },
                },
            })
        );
    }
}
