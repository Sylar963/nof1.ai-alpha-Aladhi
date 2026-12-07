//! Assemble exact venue book observations at the shared availability cursor.

use crate::paradex_shadow::ParadexShadow;
use hedger_core::book::{BookLevel, BookTop, FreshBook, StampedBookTop};
use hedger_core::paradex_book::ParadexBookLevel;
use hedger_core::{Event, NS, Source};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

pub(crate) const MAX_AGE_NS: u64 = 3 * NS;
pub(crate) const PARADEX_UNIT: &str = "0.00000001";
const PARADEX_SNAPSHOT_DEPTH: NonZeroUsize = NonZeroUsize::new(15).unwrap();

pub(crate) struct SharedBooks {
    books: BTreeMap<Source, FreshBook>,
    paradex: ParadexShadow,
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
    pub(crate) fn observe(&mut self, source: Source, row: &Map<String, Value>, event: &Event) {
        let kind = row.get("kind").and_then(Value::as_str);
        if matches!(
            kind,
            Some("connection_start" | "connection_end" | "gap" | "quarantine")
        ) {
            if source == Source::Paradex {
                self.paradex.reset();
            }
            if let Some(book) = self.books.get_mut(&source) {
                book.reset();
            }
            return;
        }

        let projection = match (source, kind) {
            (Source::Paradex, Some("depth")) => {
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
            (Source::BinanceSpot | Source::BinancePerpBook, Some("depth" | "depth_snapshot")) => {
                let Some(book) = row.get("binance_book") else {
                    return;
                };
                binance_top(book)
            }
            (Source::ThalexTestnet, Some("bbo")) => event.ordinal.zip(
                row.get("raw")
                    .and_then(Value::as_str)
                    .and_then(crate::thalex_public::top),
            ),
            _ => return,
        };
        self.books
            .entry(source)
            .or_default()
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
                    .and_then(FreshBook::last)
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
        self.books.get(&source)?.at(now, MAX_AGE_NS)
    }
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
            "binance_book": {"sequence": sequence, "best": {
                "bid_ticks": bid_ticks, "bid_lots": 13,
                "ask_ticks": bid_ticks + 1, "ask_lots": 21,
            }},
        })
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

        let mut duplicate = binance_snapshot(sequence, 6_041_501);
        duplicate["kind"] = json!("depth");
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
    fn paradex_sequence_gap_clears_projection_until_replacement() {
        let mut books = SharedBooks::default();
        observe(&mut books, BinanceSpot, (0, 1), binance_snapshot(20, 500));
        let binance = books.at(BinanceSpot, 1).unwrap();
        observe(
            &mut books,
            Paradex,
            (1, 2),
            json!({"kind": "depth", "payload": {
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
                json!({"kind": "depth", "payload": {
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
            json!({"kind": "depth", "payload": {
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
