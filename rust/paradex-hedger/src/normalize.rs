//! Translate captured public observations into the measurement engine's input types.

use hedger_core::{Event, Payload, Source};
use serde_json::{Map, Value};
use std::borrow::Cow;

const MARKET_MIN: f64 = 1e-100;
const MARKET_MAX: f64 = 1e100;
const MAX_TIME_NS: u64 = i64::MAX as u64;

pub(crate) fn normalize(record: &Map<String, Value>, sequence: u64) -> Result<Event, String> {
    let wall_ns = match record.get("received_at_ns") {
        None | Some(Value::Null) => None,
        Some(value) => Some(time_ns(value).ok_or("invalid UTC receipt clock")?),
    };
    let receipt_ns = match record.get("received_monotonic_ns") {
        None | Some(Value::Null) => wall_ns.ok_or("missing receipt clock")?,
        Some(value) => time_ns(value).ok_or("invalid monotonic receipt clock")?,
    };
    let available_ns = match record.get("available_monotonic_ns") {
        None => receipt_ns,
        Some(value) => time_ns(value).ok_or("invalid monotonic availability clock")?,
    };
    let source_sequence = optional_sequence(record, "source_sequence")?;
    let source_event_time_ns = record.get("source_event_time_ns").and_then(time_ns);
    let source_transaction_time = record
        .get("source_transaction_time_ns")
        .filter(|value| !value.is_null());
    let source_transaction_time_ns = source_transaction_time.and_then(time_ns);
    // A malformed transaction timestamp breaks trade continuity without a publish-time fallback.
    let trade_time_ns = if source_transaction_time.is_some() {
        source_transaction_time_ns
    } else {
        source_event_time_ns
    };
    let original_capture_sequence = optional_sequence(record, "original_capture_sequence")?;
    let parent_capture_sequence = optional_sequence(record, "parent_capture_sequence")?;
    let source = string(record, "source").and_then(Source::parse);
    let kind = string(record, "kind").unwrap_or("");
    let (market, payload) = match source {
        Some(source) if source != Source::ThalexTestnet => market_payload(
            source,
            kind,
            record,
            source_transaction_time_ns,
            trade_time_ns,
        ),
        _ => (None, Payload::Ignore),
    };

    Ok(Event {
        source,
        receipt_ns,
        available_ns,
        wall_ns,
        sequence: Some(sequence),
        source_sequence,
        source_event_time_ns,
        source_transaction_time_ns,
        original_capture_sequence,
        parent_capture_sequence,
        session: string(record, "session_id").map(str::to_owned),
        market: market.map(str::to_owned),
        channel: string(record, "channel")
            .filter(|channel| !channel.is_empty())
            .unwrap_or(kind)
            .to_owned(),
        ordinal: record.get("frame_ordinal").and_then(Value::as_u64),
        payload,
    })
}

fn market_payload<'a>(
    source: Source,
    kind: &str,
    record: &'a Map<String, Value>,
    source_transaction_time_ns: Option<u64>,
    trade_time_ns: Option<u64>,
) -> (Option<&'a str>, Payload) {
    // Binance depth continuity is independent of BBO and trade evidence.
    if matches!(source, Source::BinanceSpot | Source::BinancePerpBook)
        && matches!(kind, "depth" | "depth_snapshot" | "depth_alignment" | "gap")
        && string(record, "measurement_scope") == Some("depth")
    {
        return (None, Payload::Ignore);
    }
    if matches!(kind, "gap" | "quarantine" | "connection_end")
        || string(record, "depth_sequence_status") == Some("gap")
        || (kind == "depth_alignment" && string(record, "state") == Some("gap"))
    {
        return (None, Payload::Break);
    }
    if !matches!(kind, "bbo" | "depth" | "trade") {
        return (None, Payload::Ignore);
    }
    let Some(data) = record.get("payload").and_then(Value::as_object) else {
        let payload = if kind == "trade" {
            Payload::InvalidTrade {
                event_ns: source_transaction_time_ns,
            }
        } else {
            Payload::InvalidRecord
        };
        return (None, payload);
    };
    if data.get("recovered").is_some_and(truthy) || record.get("recovered").is_some_and(truthy) {
        return (None, Payload::Recovered);
    }
    let market = string(record, "market")
        .filter(|market| !market.is_empty())
        .or_else(|| string(data, "market"));
    let payload = match (kind, source) {
        ("trade", Source::BinancePerpBook) => Payload::Ignore,
        ("trade", Source::Paradex) => paradex_trade(trade_time_ns, data),
        ("trade", _) => binance_trade(trade_time_ns, data),
        (_, Source::BinancePerpMarket) => Payload::Ignore,
        _ => midpoint(source, kind, data),
    };
    (market, payload)
}

fn string<'a>(object: &'a Map<String, Value>, field: &str) -> Option<&'a str> {
    object.get(field).and_then(Value::as_str)
}

fn optional_sequence(record: &Map<String, Value>, field: &str) -> Result<Option<u64>, String> {
    match record.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => unsigned_integer(value)
            .map(Some)
            .ok_or_else(|| format!("invalid {field}")),
    }
}

fn unsigned_integer(value: &Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| (integer_text(value) == Some("-0")).then_some(0))
}

fn time_ns(value: &Value) -> Option<u64> {
    unsigned_integer(value).filter(|&value| value <= MAX_TIME_NS)
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64() != Some(0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn integer_text(value: &Value) -> Option<&str> {
    let text = value.as_number()?.as_str();
    (!text.contains(['.', 'e', 'E'])).then_some(text)
}

fn scaled_time(value: &Value, scale: u64) -> Option<u64> {
    time_ns(value)?
        .checked_mul(scale)
        .filter(|&time| time <= MAX_TIME_NS)
}

fn number(value: &Value) -> Option<f64> {
    if let Some(text) = value.as_str() {
        let text = text.trim();
        if text.contains('_') {
            let bytes = text.as_bytes();
            let valid = bytes.iter().enumerate().all(|(index, &byte)| {
                byte != b'_'
                    || (index > 0
                        && bytes[index - 1].is_ascii_digit()
                        && bytes.get(index + 1).is_some_and(u8::is_ascii_digit))
            });
            return valid
                .then(|| text.replace('_', ""))
                .and_then(|text| text.parse().ok());
        }
        return text.parse().ok();
    }
    value.as_f64()
}

fn price(value: &Value) -> Option<f64> {
    number(value).filter(|price| (MARKET_MIN..=MARKET_MAX).contains(price))
}

fn binance_trade(event_ns: Option<u64>, data: &Map<String, Value>) -> Payload {
    let Some(trade) = (|| {
        let id = integer_text(data.get("a")?)?;
        let identity = match id {
            "-0" => "0",
            id if id.bytes().all(|byte| byte.is_ascii_digit()) => id,
            _ => return None,
        };
        let side = match data.get("m").and_then(Value::as_bool) {
            Some(true) => -1,
            Some(false) => 1,
            None => 0,
        };
        Some(Payload::Trade {
            event_ns: event_ns?,
            price: price(data.get("p")?)?,
            size: price(data.get("q")?)?,
            side,
            identity: identity.to_owned(),
        })
    })() else {
        return Payload::InvalidTrade { event_ns };
    };
    trade
}

fn paradex_trade(envelope_trade_time_ns: Option<u64>, data: &Map<String, Value>) -> Payload {
    let native_us = data.get("created_at_us").filter(|value| !value.is_null());
    let native_ms = data
        .get("created_at")
        .filter(|value| integer_text(value).is_some());
    let event_ns = match native_us {
        Some(value) => scaled_time(value, 1000),
        None => native_ms.and_then(|value| scaled_time(value, 1_000_000)),
    }
    .filter(|&time| time > 0);
    let invalid = || {
        let positive_us = native_us
            .filter(|value| integer_text(value).is_some_and(|text| !text.starts_with(['-', '0'])));
        let event_ns = match (positive_us, native_ms) {
            (Some(value), _) => scaled_time(value, 1000),
            (None, Some(value)) => scaled_time(value, 1_000_000),
            (None, None) => envelope_trade_time_ns,
        };
        Payload::InvalidTrade { event_ns }
    };

    let trade_type = match data.get("trade_type") {
        Some(Value::String(value)) if matches!(value.as_str(), "FILL" | "RPI") => value,
        Some(Value::Array(_) | Value::Object(_)) => return invalid(),
        _ => return Payload::NonPriceTrade,
    };
    let Some(trade) = (|| {
        let event_ns = event_ns?;
        let (price, price_key) = decimal_key(data.get("price")?)?;
        let (size, size_key) = decimal_key(data.get("size")?)?;
        let identifier = match data.get("trade_id_low64") {
            None | Some(Value::Null) => full_trade_id(string(data, "id")?)?,
            Some(Value::String(value)) => value.clone(),
            Some(Value::Number(value)) => value.to_string(),
            _ => return None,
        };
        let side = match data.get("side") {
            Some(Value::String(value)) if value == "BUY" => 1,
            Some(Value::String(value)) if value == "SELL" => -1,
            Some(Value::Array(_) | Value::Object(_)) => return None,
            _ => 0,
        };
        Some(Payload::Trade {
            event_ns,
            price,
            size,
            side,
            identity: format!(
                "{identifier}|{trade_type}|{}|{price_key}|{size_key}",
                event_ns / 1000
            ),
        })
    })() else {
        return invalid();
    };
    trade
}

fn full_trade_id(text: &str) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    let low64 = text.bytes().try_fold(0u64, |value, byte| {
        byte.is_ascii_digit()
            .then(|| value.wrapping_mul(10).wrapping_add(u64::from(byte - b'0')))
    })?;
    Some((low64 as i64).to_string())
}

fn decimal_key(value: &Value) -> Option<(f64, String)> {
    let text = match value {
        Value::String(text) if text.contains('_') => Cow::Owned(text.replace('_', "")),
        Value::String(text) => Cow::Borrowed(text.as_str()),
        // The reference receives JSON fractional numbers as binary64.
        Value::Number(value) if value.as_str().contains(['.', 'e', 'E']) => {
            Cow::Owned(value.as_f64()?.to_string())
        }
        Value::Number(value) => Cow::Borrowed(value.as_str()),
        _ => return None,
    };
    let text = text.trim();
    let value: f64 = text.parse().ok()?;
    if !(MARKET_MIN..=MARKET_MAX).contains(&value) {
        return None;
    }
    let text = text.strip_prefix('+').unwrap_or(text);
    let (mantissa, exponent) = match text.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().ok()?),
        None => (text, 0),
    };
    let fraction_len = mantissa
        .split_once('.')
        .map_or(0, |(_, fraction)| fraction.len());
    let mut digits = mantissa
        .bytes()
        .filter(|&byte| byte != b'.')
        .skip_while(|&byte| byte == b'0');
    let mut coefficient = 0u128;
    for byte in digits.by_ref().take(28) {
        coefficient = coefficient * 10 + u128::from(byte - b'0');
    }
    let mut exponent = exponent.checked_sub(i32::try_from(fraction_len).ok()?)?;
    // Decimal.normalize uses the default 28-digit context and round-half-even.
    if let Some(first) = digits.next() {
        let mut remainder_nonzero = false;
        exponent = exponent.checked_add(1)?;
        for byte in digits {
            remainder_nonzero |= byte != b'0';
            exponent = exponent.checked_add(1)?;
        }
        if first > b'5' || (first == b'5' && (remainder_nonzero || coefficient % 2 == 1)) {
            coefficient += 1;
        }
    }
    while coefficient.is_multiple_of(10) {
        coefficient /= 10;
        exponent = exponent.checked_add(1)?;
    }
    Some((value, decimal_text(coefficient, exponent)?))
}

fn decimal_text(coefficient: u128, exponent: i32) -> Option<String> {
    let digits = coefficient.to_string();
    let point = i32::try_from(digits.len()).ok()?.checked_add(exponent)?;
    if exponent == 0 {
        return Some(digits);
    }
    if exponent < 0 && point >= -5 {
        if point <= 0 {
            return Some(format!(
                "0.{}{}",
                "0".repeat(usize::try_from(-point).ok()?),
                digits
            ));
        }
        let (whole, fraction) = digits.split_at(usize::try_from(point).ok()?);
        return Some(format!("{whole}.{fraction}"));
    }
    let (first, remainder) = digits.split_at(1);
    let mantissa = if remainder.is_empty() {
        first.to_owned()
    } else {
        format!("{first}.{remainder}")
    };
    Some(format!("{mantissa}E{:+}", point.checked_sub(1)?))
}

fn midpoint(source: Source, kind: &str, data: &Map<String, Value>) -> Payload {
    let sides = if kind == "depth" {
        if source != Source::Paradex || string(data, "pkg_type") != Some("SNAPSHOT") {
            return Payload::Ignore;
        }
        (
            api_side(data, "best_bid_api_price", "bids", f64::max),
            api_side(data, "best_ask_api_price", "asks", f64::min),
        )
    } else if source == Source::Paradex {
        let bid = data.get("bid_price").filter(|value| !value.is_null());
        let ask = data.get("ask_price").filter(|value| !value.is_null());
        let (Some(bid), Some(ask)) = (bid, ask) else {
            return Payload::UnavailableQuote;
        };
        (price(bid), price(ask))
    } else {
        (data.get("b").and_then(price), data.get("a").and_then(price))
    };
    match sides {
        (Some(bid), Some(ask)) if bid <= ask => Payload::Quote {
            price: (bid + ask) / 2.0,
        },
        _ => Payload::InvalidQuote,
    }
}

fn api_side(
    data: &Map<String, Value>,
    field: &str,
    depth: &str,
    best: fn(f64, f64) -> f64,
) -> Option<f64> {
    if let Some(value) = data.get(field).filter(|value| !value.is_null()) {
        return price(value);
    }
    let mut result = None;
    for level in data.get(depth)?.as_array()? {
        let [px, size] = level.as_array()?.as_slice() else {
            return None;
        };
        let px = price(px)?;
        let size = number(size).filter(|size| (0.0..=MARKET_MAX).contains(size))?;
        if size > 0.0 {
            result = Some(result.map_or(px, |current| best(current, px)));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn depth_only_reseeding_preserves_independent_quote_and_trade_streams() {
        let mut row = observation("binance_spot", "gap", json!({}));
        row["measurement_scope"] = json!("depth");
        assert!(matches!(decode(&row).payload, Payload::Ignore));
        row.as_object_mut().unwrap().remove("measurement_scope");
        assert!(matches!(decode(&row).payload, Payload::Break));
    }

    fn observation(source: &str, kind: &str, payload: Value) -> Value {
        json!({
            "source": source, "kind": kind, "payload": payload,
            "received_monotonic_ns": 123, "available_monotonic_ns": 135,
            "received_at_ns": 1000000000, "source_transaction_time_ns": 999999000
        })
    }

    fn decode(value: &Value) -> Event {
        normalize(value.as_object().unwrap(), 1).unwrap()
    }

    #[test]
    fn unknown_sources_still_advance_availability() {
        let event = decode(&observation("unsupported", "trade", json!({})));
        assert_eq!(
            (event.source, event.receipt_ns, event.available_ns),
            (None, 123, 135)
        );
        assert!(matches!(event.payload, Payload::Ignore));
    }

    #[test]
    fn preserves_trade_provenance_independently_of_native_trade_time() {
        let mut row = observation(
            "paradex",
            "trade",
            json!({
                "created_at_us": 999_998, "trade_type": "FILL",
                "price": "102.00", "size": "1", "trade_id_low64": "7"
            }),
        );
        row["source_sequence"] = json!((1_u64 << 53) + 1);
        row["source_event_time_ns"] = json!(999_999_500);
        row["original_capture_sequence"] = json!(u64::MAX);
        row["parent_capture_sequence"] = json!(42);

        let event = decode(&row);
        assert_eq!(event.sequence, Some(1));
        assert_eq!(event.source_sequence, Some((1_u64 << 53) + 1));
        assert_eq!(event.source_event_time_ns, Some(999_999_500));
        assert_eq!(event.source_transaction_time_ns, Some(999_999_000));
        assert_eq!(event.original_capture_sequence, Some(u64::MAX));
        assert_eq!(event.parent_capture_sequence, Some(42));
        assert!(matches!(
            event.payload,
            Payload::Trade {
                event_ns: 999_998_000,
                ..
            }
        ));
    }

    #[test]
    fn absent_and_null_provenance_stays_absent() {
        let event = decode(&json!({
            "received_monotonic_ns": 100,
            "source_sequence": null,
            "source_event_time_ns": null,
            "parent_capture_sequence": null,
        }));
        assert_eq!(event.source_sequence, None);
        assert_eq!(event.source_event_time_ns, None);
        assert_eq!(event.source_transaction_time_ns, None);
        assert_eq!(event.original_capture_sequence, None);
        assert_eq!(event.parent_capture_sequence, None);
    }

    #[test]
    fn rejects_provided_sequence_provenance_outside_integer_domains() {
        for (field, value) in [
            ("source_sequence", json!(-1)),
            ("original_capture_sequence", json!(17.0)),
            ("parent_capture_sequence", json!("99")),
        ] {
            let mut row = json!({"received_monotonic_ns": 100});
            row[field] = value;
            assert_eq!(
                normalize(row.as_object().unwrap(), 1).unwrap_err(),
                format!("invalid {field}")
            );
        }
    }

    #[test]
    fn malformed_publish_time_preserves_valid_native_paradex_trade() {
        let mut row = observation(
            "paradex",
            "trade",
            json!({
                "created_at_us": 999_998, "trade_type": "FILL",
                "price": "102.00", "size": "1", "trade_id_low64": "7"
            }),
        );
        row["source_event_time_ns"] = json!(MAX_TIME_NS + 1);
        let event = decode(&row);
        assert_eq!(event.source_event_time_ns, None);
        assert!(matches!(
            event.payload,
            Payload::Trade {
                event_ns: 999_998_000,
                ..
            }
        ));
    }

    #[test]
    fn malformed_transaction_time_breaks_binance_trade_with_valid_publish_time() {
        let mut row = observation(
            "binance_spot",
            "trade",
            json!({"p": "100", "q": "1", "a": 17}),
        );
        row["source_event_time_ns"] = json!(999_998_000);
        row["source_transaction_time_ns"] = json!(true);
        let event = decode(&row);
        assert_eq!(event.source_transaction_time_ns, None);
        assert_eq!(event.source_event_time_ns, Some(999_998_000));
        assert!(matches!(
            event.payload,
            Payload::InvalidTrade { event_ns: None }
        ));

        row["source_transaction_time_ns"] = Value::Null;
        let event = decode(&row);
        assert!(matches!(
            event.payload,
            Payload::Trade {
                event_ns: 999_998_000,
                ..
            }
        ));
    }

    #[test]
    fn recovered_records_do_not_assign_market() {
        let event = decode(&observation(
            "paradex",
            "trade",
            json!({
                "recovered": true, "market": "BTC-USD-PERP"
            }),
        ));
        assert!(matches!(event.payload, Payload::Recovered));
        assert_eq!(event.market, None);
    }

    #[test]
    fn quote_and_trade_capabilities_follow_source() {
        let trade = decode(&observation("binance_perp_book", "trade", json!({})));
        let quote = decode(&observation(
            "binance_perp_market",
            "bbo",
            json!({"b":"1","a":"2"}),
        ));
        assert!(matches!(trade.payload, Payload::Ignore));
        assert!(matches!(quote.payload, Payload::Ignore));
    }

    #[test]
    fn invalid_trade_has_its_native_time_and_boolean_quote_is_invalid() {
        let event = decode(&observation(
            "paradex",
            "trade",
            json!({
                "created_at_us": 2, "trade_type": "FILL", "price": true, "size": "2", "id": "1"
            }),
        ));
        assert!(matches!(
            event.payload,
            Payload::InvalidTrade {
                event_ns: Some(2000)
            }
        ));
        let quote = decode(&observation(
            "binance_spot",
            "bbo",
            json!({"b": true, "a":"2"}),
        ));
        assert!(matches!(quote.payload, Payload::InvalidQuote));
    }

    #[test]
    fn missing_paradex_bbo_and_crossed_depth_have_distinct_payloads() {
        let bbo = decode(&observation("paradex", "bbo", json!({"bid_price": "110"})));
        let depth = decode(&observation(
            "paradex",
            "depth",
            json!({
                "pkg_type": "SNAPSHOT", "bids": [["110","2"]], "asks": [["101","3"]]
            }),
        ));
        assert!(matches!(bbo.payload, Payload::UnavailableQuote));
        assert!(matches!(depth.payload, Payload::InvalidQuote));
    }

    #[test]
    fn paradex_decimal_and_signed_low64_identity_match_reference() {
        let event = decode(&observation(
            "paradex",
            "trade",
            json!({
                "created_at": 5, "trade_type": "RPI", "price": "0010500.0", "size": "1e-07",
                "side": "SELL", "id": "36893488147419103231"
            }),
        ));
        let Payload::Trade {
            event_ns,
            price,
            size,
            side,
            identity,
        } = event.payload
        else {
            panic!("expected trade");
        };
        assert_eq!(
            (event_ns, price, size, side),
            (5_000_000, 10500.0, 1e-7, -1)
        );
        assert_eq!(identity, "-1|RPI|5000|1.05E+4|1E-7");
    }

    #[test]
    fn decimal_identity_rounds_at_the_reference_precision() {
        let (_, key) = decimal_key(&json!("1.2345678901234567890123456785")).unwrap();
        assert_eq!(key, "1.234567890123456789012345678");
        let (_, key) = decimal_key(&json!("1.23456789012345678901234567850001")).unwrap();
        assert_eq!(key, "1.234567890123456789012345679");
    }
}
