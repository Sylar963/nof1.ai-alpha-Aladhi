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
