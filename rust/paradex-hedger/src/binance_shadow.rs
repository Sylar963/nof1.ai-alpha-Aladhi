//! Normalize one Binance public depth stream and its REST snapshots into exact units.

use std::io;
use std::num::NonZeroUsize;

use hedger_core::Source;
use hedger_core::binance_bridge::{BinanceDepthBridge, SnapshotStatus};
use hedger_core::book::{BinanceBook, BinanceMarket, BookLevel, DepthDelta, DepthStatus};
use serde_json::Value;

use crate::binance_rest::DEPTH_LIMIT;

const LEVEL_CAPACITY: NonZeroUsize = NonZeroUsize::new(16_384).expect("positive book capacity");
const BUFFER_CAPACITY: NonZeroUsize = NonZeroUsize::new(256).expect("positive buffer capacity");
// Bound buffered level data independently of the retained book depth.
const MAX_DIFF_LEVELS_PER_SIDE: usize = 4096;
const SNAPSHOT_DEPTH: NonZeroUsize = NonZeroUsize::new(DEPTH_LIMIT).expect("positive REST depth");

pub(crate) struct BinanceShadow {
    source: Source,
    market: String,
    tick: DecimalStep,
    lot: DecimalStep,
    bridge: BinanceDepthBridge,
}

impl BinanceShadow {
    pub(crate) fn new(source: Source, market: &str, exchange_info: &Value) -> io::Result<Self> {
        let market_kind = match source {
            Source::BinanceSpot => BinanceMarket::Spot,
            Source::BinancePerpBook => BinanceMarket::UsdM,
            _ => return Err(invalid("expected a Binance depth source")),
        };
        let market = market.to_ascii_uppercase();
        let symbols = array_field(exchange_info, "symbols")?;
        let symbol = matching_record(symbols, "symbol", &market)?;
        let filters = array_field(symbol, "filters")?;
        let tick = DecimalStep::from_filter(filters, "PRICE_FILTER", "tickSize")?;
        let lot = DecimalStep::from_filter(filters, "LOT_SIZE", "stepSize")?;

        Ok(Self {
            source,
            market,
            tick,
            lot,
            bridge: BinanceDepthBridge::new(market_kind, LEVEL_CAPACITY, BUFFER_CAPACITY),
        })
    }

    /// Clear the book and pending diffs while retaining instrument metadata.
    pub(crate) fn reset(&mut self) {
        self.bridge.reset();
    }

    pub(crate) fn book(&self) -> &BinanceBook {
        self.bridge.book()
    }

    pub(crate) fn tick_size(&self) -> &str {
        &self.tick.original
    }

    pub(crate) fn step_size(&self) -> &str {
        &self.lot.original
    }

    /// Consume a depth row from the public WebSocket decoder.
    pub(crate) fn observe_delta(&mut self, row: &Value) -> io::Result<DepthStatus> {
        self.apply_delta(row).inspect_err(|_| self.reset())
    }

    fn apply_delta(&mut self, row: &Value) -> io::Result<DepthStatus> {
        let payload = &row["payload"];
        if row["kind"] != "depth"
            || row["source"] != self.source.name()
            || row["market"] != self.market
            || payload["e"] != "depthUpdate"
            || payload["s"] != self.market
        {
            return Err(invalid(
                "Binance depth row disagrees with the shadow source or symbol",
            ));
        }
        let first_update_id = unsigned_field(payload, "U")?;
        let last_update_id = unsigned_field(payload, "u")?;
        let previous_update_id = if self.source == Source::BinanceSpot {
            if payload.get("pu").is_some() {
                return Err(invalid(
                    "Binance Spot depth diff contains a futures sequence link",
                ));
            }
            None
        } else {
            Some(unsigned_field(payload, "pu")?)
        };
        let bids = self.levels(payload, "b", MAX_DIFF_LEVELS_PER_SIDE)?;
        let asks = self.levels(payload, "a", MAX_DIFF_LEVELS_PER_SIDE)?;
        self.bridge
            .observe_delta(DepthDelta {
                first_update_id,
                last_update_id,
                previous_update_id,
                bids: &bids,
                asks: &asks,
            })
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
    }

    /// Install a native REST depth snapshot and replay the buffered stream diffs.
    #[cfg(test)]
    pub(crate) fn install_snapshot(&mut self, snapshot: &Value) -> io::Result<SnapshotStatus> {
        self.install_snapshot_with_replay(snapshot, |_| {})
    }

    /// Report the sequence result of each diff replayed against a REST snapshot.
    pub(crate) fn install_snapshot_with_replay(
        &mut self,
        snapshot: &Value,
        replay: impl FnMut(Option<DepthStatus>),
    ) -> io::Result<SnapshotStatus> {
        self.apply_snapshot(snapshot, replay)
            .inspect_err(|_| self.reset())
    }

    fn apply_snapshot(
        &mut self,
        snapshot: &Value,
        replay: impl FnMut(Option<DepthStatus>),
    ) -> io::Result<SnapshotStatus> {
        if snapshot
            .get("symbol")
            .is_some_and(|symbol| *symbol != self.market)
        {
            return Err(invalid(
                "Binance snapshot symbol disagrees with the shadow symbol",
            ));
        }
        let snapshot_id = unsigned_field(snapshot, "lastUpdateId")?;
        let bids = self.levels(snapshot, "bids", DEPTH_LIMIT)?;
        let asks = self.levels(snapshot, "asks", DEPTH_LIMIT)?;
        self.bridge
            .install_snapshot_with_depth_limit_and_replay(
                snapshot_id,
                &bids,
                &asks,
                SNAPSHOT_DEPTH,
                replay,
            )
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
    }

    fn levels(&self, payload: &Value, field: &str, limit: usize) -> io::Result<Vec<BookLevel>> {
        let levels = array_field(payload, field)?;
        if levels.len() > limit {
            return Err(invalid(format!("Binance {field} exceeds {limit} levels")));
        }
        levels
            .iter()
            .map(|value| {
                let Some([price, quantity]) = value.as_array().map(Vec::as_slice) else {
                    return Err(invalid(format!(
                        "Binance {field} level must be a price/quantity pair"
                    )));
                };
                let price_ticks = self
                    .tick
                    .count(price)
                    .filter(|price| *price > 0)
                    .ok_or_else(|| {
                        invalid(format!("Binance {field} price is outside the tick grid"))
                    })?;
                let quantity_lots = self.lot.count(quantity).ok_or_else(|| {
                    invalid(format!("Binance {field} quantity is outside the lot grid"))
                })?;
                Ok(BookLevel {
                    price_ticks,
                    quantity_lots,
                })
            })
            .collect()
    }
}

struct DecimalStep {
    original: String,
    places: u32,
    mantissa: u64,
}

impl DecimalStep {
    fn from_filter(filters: &[Value], name: &str, field: &str) -> io::Result<Self> {
        let filter = matching_record(filters, "filterType", name)?;
        let original = filter[field]
            .as_str()
            .ok_or_else(|| invalid(format!("Binance {name}.{field} must be a decimal string")))?;
        let (whole, fraction) = decimal_parts(original)
            .ok_or_else(|| invalid(format!("invalid Binance {name}.{field}")))?;
        let places = u32::try_from(fraction.len()).map_err(|_| {
            invalid(format!(
                "Binance {name}.{field} exceeds supported precision"
            ))
        })?;
        let mantissa = scaled_integer(whole, fraction, places)
            .and_then(|integer| u64::try_from(integer).ok())
            .filter(|integer| *integer > 0)
            .ok_or_else(|| {
                invalid(format!(
                    "Binance {name}.{field} must fit a positive decimal step"
                ))
            })?;
        Ok(Self {
            original: original.to_owned(),
            places,
            mantissa,
        })
    }

    fn count(&self, value: &Value) -> Option<u64> {
        let (whole, fraction) = decimal_parts(value.as_str()?)?;
        let units = scaled_integer(whole, fraction, self.places)?;
        let mantissa = u128::from(self.mantissa);
        if !units.is_multiple_of(mantissa) {
            return None;
        }
        u64::try_from(units / mantissa).ok()
    }
}

fn decimal_parts(value: &str) -> Option<(&str, &str)> {
    let (whole, fraction) = match value.split_once('.') {
        Some((_, "")) => return None,
        Some(parts) => parts,
        None => (value, ""),
    };
    if whole.is_empty()
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((whole, fraction.trim_end_matches('0')))
}

fn scaled_integer(whole: &str, fraction: &str, places: u32) -> Option<u128> {
    let padding = places.checked_sub(u32::try_from(fraction.len()).ok()?)?;
    let whole = whole
        .parse::<u128>()
        .ok()?
        .checked_mul(10_u128.checked_pow(places)?)?;
    let fraction = if fraction.is_empty() {
        0
    } else {
        fraction
            .parse::<u128>()
            .ok()?
            .checked_mul(10_u128.checked_pow(padding)?)?
    };
    whole.checked_add(fraction)
}

fn matching_record<'a>(records: &'a [Value], field: &str, name: &str) -> io::Result<&'a Value> {
    let mut matching = records.iter().filter(|record| record[field] == name);
    let record = matching
        .next()
        .ok_or_else(|| invalid(format!("Binance exchangeInfo is missing {field} {name}")))?;
    if matching.next().is_some() {
        return Err(invalid(format!(
            "Binance exchangeInfo contains duplicate {field} {name}"
        )));
    }
    Ok(record)
}

fn array_field<'a>(payload: &'a Value, field: &str) -> io::Result<&'a [Value]> {
    payload[field]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid(format!("Binance {field} must be an array")))
}

fn unsigned_field(payload: &Value, field: &str) -> io::Result<u64> {
    payload[field]
        .as_u64()
        .ok_or_else(|| invalid(format!("Binance {field} must be a non-negative integer")))
}

fn invalid(message: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binance_public::decode_binance_frame;
    use serde_json::json;

    fn exchange_info(tick: &str, step: &str) -> Value {
        json!({
            "symbols": [
                {"symbol": "OTHERUSDT", "filters": []},
                {"symbol": "BTCUSDT", "pricePrecision": 8, "quantityPrecision": 8, "filters": [
                    {"filterType": "PRICE_FILTER", "tickSize": tick},
                    {"filterType": "MARKET_LOT_SIZE", "stepSize": "9.0"},
                    {"filterType": "LOT_SIZE", "stepSize": step}
                ]}
            ]
        })
    }

    fn spot_diff(first: u64, last: u64, bids: Value, asks: Value) -> Value {
        let frame = json!({
            "stream": "btcusdt@depth@100ms",
            "data": {"e": "depthUpdate", "E": 1_700_000_000_000_u64, "s": "BTCUSDT",
                     "U": first, "u": last, "b": bids, "a": asks}
        });
        decode_binance_frame(&frame.to_string(), Source::BinanceSpot).unwrap()
    }

    fn futures_diff(first: u64, last: u64, previous: u64) -> Value {
        let frame = json!({
            "stream": "btcusdt@depth@100ms",
            "data": {"e": "depthUpdate", "E": 1_700_000_000_000_u64, "T": 1_700_000_000_000_u64,
                     "s": "BTCUSDT", "U": first, "u": last, "pu": previous, "b": [], "a": []}
        });
        decode_binance_frame(&frame.to_string(), Source::BinancePerpBook).unwrap()
    }

    fn snapshot(last_update_id: u64) -> Value {
        json!({"lastUpdateId": last_update_id, "bids": [["100.00", "1.12500000"]], "asks": [["101", "2.50"]]})
    }

    #[test]
    fn spot_projects_exact_units_across_snapshot_and_buffered_diffs() {
        let mut shadow = BinanceShadow::new(
            Source::BinanceSpot,
            "btcusdt",
            &exchange_info("0.25000000", "0.12500000"),
        )
        .unwrap();
        assert_eq!(shadow.tick_size(), "0.25000000");
        assert_eq!(shadow.step_size(), "0.12500000");
        let diff = spot_diff(
            10,
            11,
            json!([["100.00000000", "0"], ["100.25", "1125899906842624.125"]]),
            json!([]),
        );
        assert_eq!(
            shadow.observe_delta(&diff).unwrap(),
            DepthStatus::AwaitingSnapshot
        );
        assert_eq!(shadow.book().best_bid_ask(), None);
        assert_eq!(
            shadow.install_snapshot(&snapshot(10)).unwrap(),
            SnapshotStatus::Bridged { last_update_id: 11 }
        );
        assert_eq!(
            shadow.book().best_bid_ask(),
            Some((
                BookLevel {
                    price_ticks: 401,
                    quantity_lots: 9_007_199_254_740_993
                },
                BookLevel {
                    price_ticks: 404,
                    quantity_lots: 20
                },
            ))
        );
    }

    #[test]
    fn off_grid_delta_invalidates_live_depth() {
        let mut shadow = BinanceShadow::new(
            Source::BinanceSpot,
            "BTCUSDT",
            &exchange_info("0.25", "0.125"),
        )
        .unwrap();
        shadow.install_snapshot(&snapshot(10)).unwrap();
        shadow
            .observe_delta(&spot_diff(11, 11, json!([]), json!([])))
            .unwrap();
        let diff = spot_diff(12, 12, json!([["100.25", "0.13"]]), json!([]));
        assert!(shadow.observe_delta(&diff).is_err());
        assert_eq!(shadow.book().sequence(), None);
    }

    #[test]
    fn invalid_rest_snapshot_discards_pending_diffs() {
        let mut shadow = BinanceShadow::new(
            Source::BinanceSpot,
            "BTCUSDT",
            &exchange_info("0.25", "0.125"),
        )
        .unwrap();
        shadow
            .observe_delta(&spot_diff(10, 11, json!([]), json!([])))
            .unwrap();
        let mut invalid_snapshot = snapshot(10);
        invalid_snapshot["bids"][0][0] = json!(100.0);
        assert!(shadow.install_snapshot(&invalid_snapshot).is_err());
        assert_eq!(
            shadow.install_snapshot(&snapshot(10)).unwrap(),
            SnapshotStatus::AwaitingBridge
        );
    }

    #[test]
    fn full_rest_side_does_not_publish_a_best_price_outside_snapshot_coverage() {
        let mut shadow =
            BinanceShadow::new(Source::BinanceSpot, "BTCUSDT", &exchange_info("1", "1")).unwrap();
        let prices = 101..101 + DEPTH_LIMIT;
        let asks: Vec<_> = prices
            .clone()
            .map(|price| [price.to_string(), "1".to_owned()])
            .collect();
        shadow
            .install_snapshot(&json!({"lastUpdateId": 10, "bids": [["100", "1"]], "asks": asks}))
            .unwrap();
        let mut asks: Vec<_> = prices
            .map(|price| [price.to_string(), "0".to_owned()])
            .collect();
        asks.push([(201 + DEPTH_LIMIT).to_string(), "2".to_owned()]);
        assert_eq!(
            shadow
                .observe_delta(&spot_diff(11, 11, json!([]), json!(asks)))
                .unwrap(),
            DepthStatus::Bridged
        );
        assert_eq!(shadow.book().best_bid_ask(), None);
        assert!(shadow.book().coverage_exhausted());
    }

    #[test]
    fn one_sided_and_crossed_uncapped_books_do_not_exhaust_coverage() {
        let mut shadow =
            BinanceShadow::new(Source::BinanceSpot, "BTCUSDT", &exchange_info("1", "1")).unwrap();
        shadow
            .install_snapshot(&json!({"lastUpdateId": 10, "bids": [["100", "1"]], "asks": []}))
            .unwrap();
        for (sequence, asks) in [(11, json!([])), (12, json!([["100", "1"]]))] {
            shadow
                .observe_delta(&spot_diff(sequence, sequence, json!([]), asks))
                .unwrap();
            assert_eq!(shadow.book().best_bid_ask(), None);
            assert!(!shadow.book().coverage_exhausted());
        }
    }

    #[test]
    fn futures_bridges_snapshot_sequence_and_requires_each_pu() {
        let mut shadow = BinanceShadow::new(
            Source::BinancePerpBook,
            "BTCUSDT",
            &exchange_info("0.25", "0.125"),
        )
        .unwrap();
        shadow.observe_delta(&futures_diff(9, 10, 8)).unwrap();
        let mut snapshot = snapshot(10);
        snapshot["E"] = json!(1_700_000_000_000_u64);
        snapshot["T"] = json!(1_700_000_000_000_u64);
        assert_eq!(
            shadow.install_snapshot(&snapshot).unwrap(),
            SnapshotStatus::Bridged { last_update_id: 10 }
        );
        assert_eq!(
            shadow.observe_delta(&futures_diff(12, 13, 10)).unwrap(),
            DepthStatus::Continuous
        );
        assert!(shadow.observe_delta(&futures_diff(14, 15, 11)).is_err());
        assert_eq!(shadow.book().sequence(), None);
    }

    #[test]
    fn validates_symbol_and_source_specific_diff_shape() {
        let metadata = exchange_info("0.25", "0.125");
        let mut spot = BinanceShadow::new(Source::BinanceSpot, "BTCUSDT", &metadata).unwrap();
        let mut usd_m = BinanceShadow::new(Source::BinancePerpBook, "BTCUSDT", &metadata).unwrap();
        let mut diff = spot_diff(10, 11, json!([]), json!([]));
        assert!(usd_m.observe_delta(&diff).is_err());
        diff["payload"]["s"] = json!("ETHUSDT");
        assert!(spot.observe_delta(&diff).is_err());
        diff["payload"]["s"] = json!("BTCUSDT");
        diff["payload"]["pu"] = json!(9);
        assert!(spot.observe_delta(&diff).is_err());
        diff["source"] = json!(Source::BinancePerpBook.name());
        diff["payload"].as_object_mut().unwrap().remove("pu");
        assert!(usd_m.observe_delta(&diff).is_err());
    }

    #[test]
    fn rejects_missing_and_invalid_metadata_filters() {
        let source = Source::BinanceSpot;
        assert!(BinanceShadow::new(source, "BTCUSDT", &exchange_info("0", "1")).is_err());
        assert!(BinanceShadow::new(source, "BTCUSDT", &exchange_info("1", "-1")).is_err());
        assert!(BinanceShadow::new(source, "ETHUSDT", &exchange_info("1", "1")).is_err());
        let mut metadata = exchange_info("1", "1");
        let filters = metadata["symbols"][1]["filters"].as_array_mut().unwrap();
        filters.pop();
        assert!(BinanceShadow::new(source, "BTCUSDT", &metadata).is_err());
    }

    #[test]
    fn exact_count_rejects_overflow_and_non_decimal_notation() {
        let filters = [json!({"filterType": "PRICE_FILTER", "tickSize": "0.01"})];
        let tick = DecimalStep::from_filter(&filters, "PRICE_FILTER", "tickSize").unwrap();
        assert_eq!(
            tick.count(&json!("184467440737095516.1500000")),
            Some(u64::MAX)
        );
        for text in [
            "184467440737095516.16",
            "1.001",
            "1e1",
            "+1",
            "-1",
            "1.",
            " NaN",
        ] {
            assert_eq!(tick.count(&json!(text)), None, "{text}");
        }
    }

    #[test]
    fn oversized_diff_is_rejected_before_buffering() {
        let mut shadow = BinanceShadow::new(
            Source::BinanceSpot,
            "BTCUSDT",
            &exchange_info("0.25", "0.125"),
        )
        .unwrap();
        let bids = Value::Array(vec![json!(["100", "1"]); MAX_DIFF_LEVELS_PER_SIDE + 1]);
        let diff = spot_diff(10, 11, bids, json!([]));
        assert!(shadow.observe_delta(&diff).is_err());
        assert_eq!(
            shadow.install_snapshot(&snapshot(10)).unwrap(),
            SnapshotStatus::AwaitingBridge
        );
    }
}
