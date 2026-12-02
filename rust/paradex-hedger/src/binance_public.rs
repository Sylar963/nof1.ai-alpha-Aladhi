//! Decode Binance Spot and USDⓈ-M public combined WebSocket frames for capture.

use hedger_core::Source;
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value, json};
use std::fmt;

const MAX_FRAME_BYTES: usize = 2 * 1024 * 1024;
const NS_PER_MS: u64 = 1_000_000;

type Object = Map<String, Value>;

/// A text frame that violates the selected Binance public protocol.
#[derive(Debug)]
pub(crate) struct ProtocolError(String);

impl fmt::Display for ProtocolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for ProtocolError {}

impl From<&str> for ProtocolError {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stream {
    BookTicker,
    Depth,
    AggTrade,
    MarkPrice,
    Liquidation,
}

impl Stream {
    fn parse(source: Source, suffix: &str) -> Result<Self, ProtocolError> {
        use Source::{BinancePerpBook, BinancePerpMarket, BinanceSpot};
        match (source, suffix) {
            (BinanceSpot | BinancePerpBook, "bookTicker") => Ok(Self::BookTicker),
            (BinanceSpot | BinancePerpBook, "depth@100ms") => Ok(Self::Depth),
            (BinanceSpot | BinancePerpMarket, "aggTrade") => Ok(Self::AggTrade),
            (BinancePerpMarket, "markPrice@1s") => Ok(Self::MarkPrice),
            (BinancePerpMarket, "forceOrder") => Ok(Self::Liquidation),
            _ => Err("unexpected Binance stream for source".into()),
        }
    }

    fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::BookTicker => ("bbo", "bookTicker"),
            Self::Depth => ("depth", "depthUpdate"),
            Self::AggTrade => ("trade", "aggTrade"),
            Self::MarkPrice => ("funding", "markPriceUpdate"),
            Self::Liquidation => ("liquidation", "forceOrder"),
        }
    }
}

#[derive(Default)]
struct Provenance {
    event_ns: Option<u64>,
    transaction_ns: Option<u64>,
    sequence: Option<u64>,
}

/// Decode a millisecond-resolution combined stream frame or a control message.
///
/// The result carries the native JSON payload and capture fields. The caller
/// supplies receipt clocks and connection metadata before capture or normalization.
///
/// # Errors
///
/// Rejects oversized or malformed frames, invalid protocol data and unsupported
/// source/channel pairs.
pub(crate) fn decode_binance_frame(raw: &str, source: Source) -> Result<Value, ProtocolError> {
    if !matches!(
        source,
        Source::BinanceSpot | Source::BinancePerpBook | Source::BinancePerpMarket
    ) {
        return Err("expected a Binance public source".into());
    }
    if raw.len() > MAX_FRAME_BYTES {
        return Err("Binance frame exceeds 2 MiB".into());
    }

    let Value::Object(mut frame) = parse_checked_json(raw)? else {
        return Err("Binance JSON frame must be an object".into());
    };
    let spot = source == Source::BinanceSpot;
    if !frame.contains_key("stream") && !frame.contains_key("data") {
        if spot && frame.get("e").and_then(Value::as_str) == Some("serverShutdown") {
            return shutdown(source, frame);
        }
        validate_control(&frame)?;
        return Ok(record(
            source,
            "control",
            None,
            None,
            frame,
            Provenance::default(),
        ));
    }
    if ["result", "code", "msg"]
        .iter()
        .any(|key| frame.contains_key(*key))
    {
        return Err("Binance combined envelope contains control fields".into());
    }
    let Some(Value::String(channel)) = frame.remove("stream") else {
        return Err("Binance stream must be a string".into());
    };
    let Some(Value::Object(payload)) = frame.remove("data") else {
        return Err("Binance data must be an object".into());
    };
    if spot && channel == "!serverShutdown" {
        return shutdown(source, payload);
    }
    let (symbol, suffix) = channel
        .split_once('@')
        .filter(|(symbol, _)| !symbol.is_empty())
        .ok_or("Binance stream must contain a symbol and suffix")?;
    let stream = Stream::parse(source, suffix)?;
    let (kind, expected_event) = stream.names();
    let spot_bbo = spot && stream == Stream::BookTicker;
    if (!spot_bbo || payload.contains_key("e"))
        && payload.get("e").and_then(Value::as_str) != Some(expected_event)
    {
        return Err("Binance event type disagrees with stream".into());
    }

    let body = match stream {
        Stream::Liquidation => payload
            .get("o")
            .and_then(Value::as_object)
            .ok_or("Binance liquidation order must be an object")?,
        _ => &payload,
    };
    let market = required_string(body, "s")?;
    if market.to_lowercase() != symbol {
        return Err("Binance stream symbol disagrees with payload symbol".into());
    }
    if !spot {
        if payload.contains_key("st") && unsigned(&payload, "st")? != 1 {
            return Err("expected Binance USDⓈ-M symbol type".into());
        }
        if payload.contains_key("ps") {
            required_string(&payload, "ps")?;
        }
    }

    let sequence = validate_payload(stream, &payload, body, spot)?;
    let event_ns = source_time(&payload, "E", !spot_bbo)?;
    let transaction_ns = match stream {
        // Funding T is the next funding time. Spot depth has no transaction clock.
        Stream::MarkPrice => None,
        Stream::Depth if spot => None,
        _ => source_time(body, "T", !spot_bbo)?,
    };
    let market = market.to_owned();
    Ok(record(
        source,
        kind,
        Some(channel),
        Some(market),
        payload,
        Provenance {
            event_ns,
            transaction_ns,
            sequence,
        },
    ))
}

/// Parse one bounded JSON frame, rejecting duplicate object keys at every depth.
pub(crate) fn parse_checked_json(raw: &str) -> Result<Value, ProtocolError> {
    serde_json::from_str::<CheckedJson>(raw)
        .map(|checked| checked.0)
        .map_err(|error| ProtocolError(format!("invalid JSON frame: {error}")))
}

fn record(
    source: Source,
    kind: &str,
    channel: Option<String>,
    market: Option<String>,
    payload: Object,
    provenance: Provenance,
) -> Value {
    let time_basis =
        (provenance.event_ns.is_some() || provenance.transaction_ns.is_some()).then_some("unix_ms");
    let mut row = json!({
        "source": source.name(),
        "kind": kind,
        "channel": channel,
        "market": market,
        "encoding": "json",
        "source_event_time_ns": provenance.event_ns,
        "source_transaction_time_ns": provenance.transaction_ns,
        "source_sequence": provenance.sequence,
        "source_time_basis": time_basis,
    });
    row["payload"] = Value::Object(payload);
    row
}

fn shutdown(source: Source, payload: Object) -> Result<Value, ProtocolError> {
    if payload.get("e").and_then(Value::as_str) != Some("serverShutdown") {
        return Err("unexpected Binance shutdown event type".into());
    }
    let event_ns = source_time(&payload, "E", true)?;
    unsigned(&payload, "T")?;
    Ok(record(
        source,
        "control",
        Some("!serverShutdown".to_owned()),
        None,
        payload,
        Provenance {
            event_ns,
            ..Provenance::default()
        },
    ))
}

fn validate_control(frame: &Object) -> Result<(), ProtocolError> {
    if frame.contains_key("e") {
        return Err("expected a Binance combined-stream envelope".into());
    }
    match frame.get("result") {
        Some(result) if !frame.contains_key("code") && !frame.contains_key("msg") => {
            if !matches!(result, Value::Null | Value::Bool(_))
                && !result
                    .as_array()
                    .is_some_and(|items| items.iter().all(Value::is_string))
            {
                return Err("invalid Binance control result".into());
            }
            if !frame.contains_key("id") {
                return Err("Binance control reply is missing id".into());
            }
        }
        None if frame.get("code").is_some_and(is_integer) => {
            required_string(frame, "msg")?;
        }
        _ => return Err("invalid Binance control reply".into()),
    }
    if let Some(id) = frame.get("id").filter(|id| !id.is_null())
        && !is_integer(id)
        && !id.as_str().is_some_and(|text| !text.is_empty())
    {
        return Err("Binance control id must be an integer or non-empty string".into());
    }
    Ok(())
}

fn is_integer(value: &Value) -> bool {
    value
        .as_number()
        .is_some_and(|number| !number.as_str().contains(['.', 'e', 'E']))
}

fn validate_payload(
    stream: Stream,
    payload: &Object,
    body: &Object,
    spot: bool,
) -> Result<Option<u64>, ProtocolError> {
    let sequence = match stream {
        Stream::BookTicker => {
            decimals(payload, &["b", "B", "a", "A"])?;
            Some(unsigned(payload, "u")?)
        }
        Stream::Depth => {
            let first = unsigned(payload, "U")?;
            let last = unsigned(payload, "u")?;
            if first > last {
                return Err("Binance depth update U exceeds u".into());
            }
            if !spot {
                unsigned(payload, "pu")?;
            }
            levels(payload, "b")?;
            levels(payload, "a")?;
            Some(last)
        }
        Stream::AggTrade => {
            decimals(payload, &["p", "q"])?;
            if payload.contains_key("nq") {
                decimals(payload, &["nq"])?;
            }
            if unsigned(payload, "f")? > unsigned(payload, "l")? {
                return Err("Binance aggregate trade f exceeds l".into());
            }
            if !payload.get("m").is_some_and(Value::is_boolean)
                || payload.get("M").is_some_and(|flag| !flag.is_boolean())
            {
                return Err("invalid Binance aggregate trade maker flag".into());
            }
            Some(unsigned(payload, "a")?)
        }
        Stream::MarkPrice => {
            decimals(payload, &["p", "i", "r"])?;
            for field in ["P", "ap"] {
                if payload.get(field).is_some_and(|value| !value.is_null()) {
                    decimals(payload, &[field])?;
                }
            }
            unsigned(payload, "T")?;
            None
        }
        Stream::Liquidation => {
            decimals(body, &["q", "p", "ap", "l", "z"])?;
            if !matches!(required_string(body, "S")?, "BUY" | "SELL") {
                return Err("invalid Binance liquidation side".into());
            }
            for field in ["o", "f", "X"] {
                required_string(body, field)?;
            }
            None
        }
    };
    Ok(sequence)
}

fn required_string<'a>(payload: &'a Object, field: &str) -> Result<&'a str, ProtocolError> {
    payload
        .get(field)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| ProtocolError(format!("Binance {field} must be a non-empty string")))
}

fn unsigned(payload: &Object, field: &str) -> Result<u64, ProtocolError> {
    payload
        .get(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| ProtocolError(format!("Binance {field} must be a non-negative integer")))
}

fn source_time(
    payload: &Object,
    field: &str,
    required: bool,
) -> Result<Option<u64>, ProtocolError> {
    if !required && payload.get(field).is_none_or(Value::is_null) {
        return Ok(None);
    }
    unsigned(payload, field)?
        .checked_mul(NS_PER_MS)
        .filter(|&time| time <= i64::MAX as u64)
        .map(Some)
        .ok_or_else(|| {
            ProtocolError(format!(
                "Binance {field} is outside the capture clock range"
            ))
        })
}

fn decimals(payload: &Object, fields: &[&str]) -> Result<(), ProtocolError> {
    for field in fields {
        if !payload.get(*field).is_some_and(is_decimal) {
            return Err(ProtocolError(format!(
                "Binance {field} must be a decimal string"
            )));
        }
    }
    Ok(())
}

fn levels(payload: &Object, field: &str) -> Result<(), ProtocolError> {
    let valid_pair = |level: &Value| {
        level
            .as_array()
            .is_some_and(|pair| pair.len() == 2 && pair.iter().all(is_decimal))
    };
    if !payload
        .get(field)
        .and_then(Value::as_array)
        .is_some_and(|levels| levels.iter().all(valid_pair))
    {
        return Err(ProtocolError(format!(
            "Binance {field} must contain price and quantity string pairs"
        )));
    }
    Ok(())
}

fn is_decimal(value: &Value) -> bool {
    let Some(text) = value.as_str() else {
        return false;
    };
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
    let text = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, "0"));
    digits(whole)
        && digits(fraction)
        && digits(exponent.strip_prefix(['+', '-']).unwrap_or(exponent))
}

struct CheckedJson(Value);

impl<'de> Deserialize<'de> for CheckedJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(JsonVisitor).map(Self)
    }
}

struct JsonVisitor;

impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("JSON without repeated object keys")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Value, M::Error> {
        let mut object = Map::new();
        while let Some(key) = map.next_key::<JsonKey>()? {
            match key {
                JsonKey::ObjectKey(key) => {
                    if object.contains_key(&key) {
                        return Err(de::Error::custom("repeated JSON object key"));
                    }
                    object.insert(key, map.next_value::<CheckedJson>()?.0);
                }
                JsonKey::Number => {
                    let text = map.next_value::<String>()?;
                    let number: serde_json::Number = text.parse().map_err(de::Error::custom)?;
                    if text.contains(['.', 'e', 'E']) && number.as_f64().is_none() {
                        return Err(de::Error::custom("non-finite JSON number"));
                    }
                    return Ok(Value::Number(number));
                }
            }
        }
        Ok(Value::Object(object))
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Value, S::Error> {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element::<CheckedJson>()? {
            values.push(value.0);
        }
        Ok(Value::Array(values))
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Value, E> {
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| de::Error::custom("non-finite JSON number"))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
}

const NUMBER_KEY: &str = "$serde_json::private::Number";

enum JsonKey {
    ObjectKey(String),
    Number,
}

impl<'de> Deserialize<'de> for JsonKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;

        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = JsonKey;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object key")
            }

            fn visit_newtype_struct<D: Deserializer<'de>>(
                self,
                key: D,
            ) -> Result<JsonKey, D::Error> {
                let key = String::deserialize(key)?;
                if key == NUMBER_KEY {
                    return Err(de::Error::custom("reserved JSON object key"));
                }
                Ok(JsonKey::ObjectKey(key))
            }

            fn visit_str<E: de::Error>(self, key: &str) -> Result<JsonKey, E> {
                // serde_json's arbitrary_precision decoder supplies synthetic
                // number keys directly. Real JSON keys use the newtype visitor.
                if key == NUMBER_KEY {
                    Ok(JsonKey::Number)
                } else {
                    Err(de::Error::custom("unrecognized JSON number key"))
                }
            }
        }

        deserializer.deserialize_newtype_struct("JsonKey", KeyVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::normalize;
    use hedger_core::Payload;

    const MS: u64 = 1_700_123_456_789;
    const NATIVE_NS: u64 = MS * NS_PER_MS;

    fn combined(suffix: &str, payload: &Value) -> String {
        json!({"stream": format!("btcusdt@{suffix}"), "data": payload}).to_string()
    }

    fn bbo() -> Value {
        json!({
            "u": (1_u64 << 53) + 1, "s": "BTCUSDT",
            "b": "100.000000000", "B": "2", "a": "102.00", "A": "3",
        })
    }

    fn depth() -> Value {
        json!({
            "e": "depthUpdate", "E": MS, "s": "BTCUSDT",
            "U": 157, "u": 160, "b": [["100.000000000", "0"]], "a": [],
        })
    }

    fn trade() -> Value {
        json!({
            "e": "aggTrade", "E": MS, "T": MS - 3, "s": "BTCUSDT",
            "a": (1_u64 << 53) + 3, "p": "102.00", "q": "0.00001000",
            "f": 100, "l": 105, "m": true,
        })
    }

    fn funding() -> Value {
        json!({
            "e": "markPriceUpdate", "E": MS, "T": MS + 3600000, "s": "BTCUSDT",
            "p": "102.00", "i": "101.00", "P": null, "r": "-0.00001234",
        })
    }

    fn liquidation() -> Value {
        json!({
            "e": "forceOrder", "E": MS,
            "o": {
                "s": "BTCUSDT", "S": "SELL", "o": "LIMIT", "f": "IOC", "X": "FILLED",
                "q": "1.01", "p": "102.00", "ap": "102.01", "l": "1.01", "z": "1.01", "T": MS - 6,
            },
        })
    }

    #[test]
    fn spot_book_ticker_keeps_exact_update_id_without_fabricating_clocks() {
        let payload = bbo();
        let mut row =
            decode_binance_frame(&combined("bookTicker", &payload), Source::BinanceSpot).unwrap();
        assert_eq!(
            row,
            json!({
                "source": "binance_spot", "kind": "bbo", "channel": "btcusdt@bookTicker",
                "market": "BTCUSDT", "encoding": "json", "source_sequence": (1_u64 << 53) + 1,
                "source_event_time_ns": null, "source_transaction_time_ns": null,
                "source_time_basis": null, "payload": payload,
            })
        );

        row["received_monotonic_ns"] = json!(12);
        let event = normalize(row.as_object().unwrap(), 1).unwrap();
        assert!(matches!(event.payload, Payload::Quote { price: 101.0 }));
    }

    #[test]
    fn routes_spot_and_perpetual_streams_with_independent_provenance() {
        use Source::{BinancePerpBook, BinancePerpMarket, BinanceSpot};

        let mut perp_bbo = bbo();
        perp_bbo["e"] = json!("bookTicker");
        perp_bbo["E"] = json!(MS);
        perp_bbo["T"] = json!(MS - 1);
        let mut perp_depth = depth();
        perp_depth["T"] = json!(MS - 2);
        perp_depth["pu"] = json!(153);
        perp_depth["st"] = json!(1);
        perp_depth["ps"] = json!("BTCUSDT");
        let mut perp_trade = trade();
        perp_trade["nq"] = json!("0.00000100");

        for (source, stream, payload, kind, sequence, transaction_ms) in [
            (
                BinanceSpot,
                "aggTrade",
                trade(),
                "trade",
                Some((1_u64 << 53) + 3),
                Some(MS - 3),
            ),
            (
                BinanceSpot,
                "depth@100ms",
                depth(),
                "depth",
                Some(160),
                None,
            ),
            (
                BinancePerpBook,
                "bookTicker",
                perp_bbo,
                "bbo",
                Some((1_u64 << 53) + 1),
                Some(MS - 1),
            ),
            (
                BinancePerpBook,
                "depth@100ms",
                perp_depth,
                "depth",
                Some(160),
                Some(MS - 2),
            ),
            (
                BinancePerpMarket,
                "aggTrade",
                perp_trade,
                "trade",
                Some((1_u64 << 53) + 3),
                Some(MS - 3),
            ),
            (
                BinancePerpMarket,
                "markPrice@1s",
                funding(),
                "funding",
                None,
                None,
            ),
            (
                BinancePerpMarket,
                "forceOrder",
                liquidation(),
                "liquidation",
                None,
                Some(MS - 6),
            ),
        ] {
            let row = decode_binance_frame(&combined(stream, &payload), source).unwrap();
            assert_eq!(
                row,
                json!({
                    "source": source.name(), "kind": kind, "channel": format!("btcusdt@{stream}"),
                    "market": "BTCUSDT", "encoding": "json", "source_sequence": sequence,
                    "source_event_time_ns": NATIVE_NS, "source_time_basis": "unix_ms",
                    "source_transaction_time_ns": transaction_ms.map(|time| time * NS_PER_MS),
                    "payload": payload,
                })
            );
        }
    }

    #[test]
    fn aggregate_trade_normalizes_with_transaction_time_and_taker_direction() {
        let raw = combined("aggTrade", &trade());
        let mut row = decode_binance_frame(&raw, Source::BinancePerpMarket).unwrap();
        row["received_monotonic_ns"] = json!(20);
        let event = normalize(row.as_object().unwrap(), 1).unwrap();
        let Payload::Trade {
            event_ns,
            price,
            size,
            side,
            identity,
        } = event.payload
        else {
            panic!("expected normalized trade");
        };
        assert_eq!(
            (event_ns, price, size, side, identity),
            (
                NATIVE_NS - 3 * NS_PER_MS,
                102.0,
                0.00001,
                -1,
                ((1_u64 << 53) + 3).to_string()
            )
        );
    }

    #[test]
    fn accepts_control_replies_and_both_spot_shutdown_shapes() {
        let shutdown = json!({"e": "serverShutdown", "E": MS, "T": MS + 500});
        for raw in [
            shutdown.to_string(),
            json!({"stream": "!serverShutdown", "data": shutdown}).to_string(),
        ] {
            let row = decode_binance_frame(&raw, Source::BinanceSpot).unwrap();
            assert_eq!(row["kind"], "control");
            assert_eq!(row["channel"], "!serverShutdown");
            assert_eq!(row["payload"], shutdown);
            assert_eq!(row["source_event_time_ns"], NATIVE_NS);
            assert!(row["source_transaction_time_ns"].is_null());
        }

        for payload in [
            json!({"result": null, "id": 1}),
            json!({"result": ["btcusdt@aggTrade"], "id": "listing"}),
            json!({"code": -2, "msg": "Invalid request", "id": null}),
        ] {
            let row =
                decode_binance_frame(&payload.to_string(), Source::BinancePerpMarket).unwrap();
            assert_eq!(row["kind"], "control");
            assert!(row["channel"].is_null());
            assert_eq!(row["payload"], payload);
        }
    }

    #[test]
    fn rejects_wrong_sources_malformed_values_duplicate_keys_and_clock_overflow() {
        use Source::{BinancePerpBook, BinancePerpMarket, BinanceSpot, Paradex};
        let mut long_clock = trade();
        long_clock["T"] = json!((i64::MAX as u64 / NS_PER_MS) + 1);
        let mut bad_depth = depth();
        bad_depth["b"] = json!([["100", "Infinity"]]);
        let mut reversed_trade = trade();
        reversed_trade["f"] = json!(106);
        let mut bad_side = liquidation();
        bad_side["o"]["S"] = json!("OPEN");
        for (source, raw) in [
            (Paradex, combined("bookTicker", &bbo())),
            (BinancePerpMarket, combined("bookTicker", &bbo())),
            (BinancePerpBook, combined("aggTrade", &trade())),
            (BinancePerpBook, combined("depth@100ms", &depth())),
            (
                BinanceSpot,
                combined("bookTicker", &bbo()).replace("btcusdt@", "ethusdt@"),
            ),
            (BinanceSpot, bbo().to_string()),
            (BinanceSpot, combined("depth@100ms", &bad_depth)),
            (BinanceSpot, combined("aggTrade", &reversed_trade)),
            (BinancePerpMarket, combined("aggTrade", &long_clock)),
            (BinancePerpMarket, combined("forceOrder", &bad_side)),
            (BinanceSpot, r#"{"result": null}"#.into()),
            (BinanceSpot, r#"{"result": 1e999, "id": 1}"#.into()),
            (
                BinanceSpot,
                r#"{"result": null, "id": 1, "\u0069d": 2}"#.into(),
            ),
            (
                BinanceSpot,
                r#"{"result":null,"id":1,"nested":[{"x":1,"x":3}]}"#.into(),
            ),
            (BinanceSpot, r#"{"stream": null}"#.into()),
            (BinanceSpot, "[".into()),
        ] {
            assert!(decode_binance_frame(&raw, source).is_err(), "{raw}");
        }
    }

    #[test]
    fn checked_json_preserves_number_types_and_rejects_forged_numbers() {
        let record = parse_checked_json(
            r#"{
            "large": 18446744073709551617, "fraction": 1.25, "nested": [false, null, "text"]
        }"#,
        )
        .unwrap();
        assert_eq!(record["large"].to_string(), "18446744073709551617");
        assert_eq!(record["fraction"], 1.25);
        assert_eq!(record["nested"], json!([false, null, "text"]));
        assert!(
            parse_checked_json(r#"{"counter": {"\u0024serde_json::private::Number": "17"}}"#)
                .is_err()
        );
    }

    #[test]
    fn rejects_oversized_frames() {
        let raw = " ".repeat(MAX_FRAME_BYTES + 1);
        let error = decode_binance_frame(&raw, Source::BinanceSpot).unwrap_err();
        assert_eq!(error.to_string(), "Binance frame exceeds 2 MiB");
    }
}
