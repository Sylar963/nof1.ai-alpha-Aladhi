//! Decode Paradex WebSocket SBE 1:1 market frames and JSON-RPC control replies.
//! The SBE layout is pinned by src/backend/market_data/schemas/paradex_1_0.xml.

use serde_json::{Map, Value, json};
use std::error::Error;
use std::fmt;
use std::str;

pub(crate) const MAX_PARADEX_FRAME_BYTES: usize = 2 * 1024 * 1024;
const SCALE: u64 = 100_000_000;
const NS_PER_US: u64 = 1000;
const NULL_MANTISSA: i64 = i64::MIN;

const BBO_FIELDS: [&str; 4] = ["bid_price", "bid_size", "ask_price", "ask_size"];
const BOOK_FIELDS: [&str; 9] = [
    "best_bid_price",
    "best_bid_size",
    "best_ask_price",
    "best_ask_size",
    "relative_spread",
    "best_bid_api_price",
    "best_bid_api_size",
    "best_ask_api_price",
    "best_ask_api_size",
];

#[derive(Debug)]
pub(crate) struct ProtocolError(&'static str);

impl fmt::Display for ProtocolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl Error for ProtocolError {}

/// Decode a binary frame to the capture-record shape, before adding local receipt metadata.
pub(crate) fn decode_paradex_frame(raw: &[u8]) -> Result<Value, ProtocolError> {
    check_size(raw.len())?;
    let mut frame = Reader(raw);
    let block_length = usize::from(frame.u16()?);
    let template = frame.u16()?;
    if (frame.u16()?, frame.u16()?) != (1, 1) {
        return Err(ProtocolError("expected Paradex SBE schema 1:1"));
    }
    let (kind, prefix, minimum_block_length) = match template {
        1 => ("trade", "trades", 50),
        2 => ("bbo", "bbo", 48),
        3 => ("depth", "order_book", 89),
        4 => ("index", "markets_summary", 240),
        40 => ("control", "heartbeat", 16),
        _ => return Err(ProtocolError("unsupported Paradex SBE template")),
    };
    if block_length < minimum_block_length {
        return Err(ProtocolError("invalid Paradex SBE root block length"));
    }

    let mut root = Reader(frame.take(block_length)?);
    let (timestamp, event_ns) = timestamp_ns(root.i64()?)?;
    let sequence =
        u64::try_from(root.i64()?).map_err(|_| ProtocolError("negative Paradex SBE sequence"))?;
    let mut payload = Map::from_iter([
        ("ts_us".to_owned(), json!(timestamp)),
        ("seq_no".to_owned(), json!(sequence)),
    ]);

    let transaction_ns = match template {
        1 => Some(decode_trade(&mut root, &mut payload)?),
        2 => {
            decode_decimals(&mut root, &mut payload, &BBO_FIELDS)?;
            None
        }
        3 => {
            decode_book(&mut root, &mut frame, &mut payload)?;
            None
        }
        4 => {
            // Schema 1:1 MarketSummaryEvent. The last trade is a snapshot,
            // never a new print. Only the actual trades channel emits trades.
            decode_decimals(&mut root, &mut payload, &["mark_price", "underlying_price"])?;
            None
        }
        _ => None,
    };
    let (channel, market) = if template == 40 {
        (prefix.to_owned(), None)
    } else {
        let length = usize::from(frame.u8()?);
        let market = str::from_utf8(frame.take(length)?)
            .map_err(|_| ProtocolError("invalid UTF-8 in Paradex SBE market"))?;
        if market.is_empty() {
            return Err(ProtocolError("empty Paradex SBE market"));
        }
        payload.insert("market".to_owned(), json!(market));
        (format!("{prefix}.{market}"), Some(market))
    };
    if !frame.0.is_empty() {
        return Err(ProtocolError("trailing bytes in Paradex SBE frame"));
    }
    let mut row = json!({
        "source": "paradex",
        "kind": kind,
        "channel": channel,
        "market": market,
        "encoding": "sbe",
        "source_event_time_ns": event_ns,
        "source_transaction_time_ns": transaction_ns,
        "source_sequence": sequence,
        "source_time_basis": "unix_us",
    });
    row["payload"] = Value::Object(payload);
    Ok(row)
}

/// Decode a text control reply from the same public WebSocket.
pub(crate) fn decode_paradex_control(raw: &str) -> Result<Value, ProtocolError> {
    check_size(raw.len())?;
    let frame = crate::binance_public::parse_checked_json(raw)
        .map_err(|_| ProtocolError("invalid Paradex JSON text"))?;
    let object = frame
        .as_object()
        .ok_or(ProtocolError("expected a Paradex JSON-RPC object"))?;
    let id = object
        .get("id")
        .ok_or(ProtocolError("missing JSON-RPC id"))?;
    if object.get("jsonrpc").and_then(Value::as_str) != Some("2.0")
        || object.contains_key("method")
        || !(id.is_null() || json_integer(id) || nonempty_string(id).is_some())
    {
        return Err(ProtocolError("invalid Paradex JSON-RPC control reply"));
    }
    let channel = match (object.get("result"), object.get("error")) {
        (Some(result), None) => result
            .get("channel")
            .map(|value| nonempty_string(value).ok_or(ProtocolError("invalid result.channel")))
            .transpose()?,
        (None, Some(error))
            if error.get("code").is_some_and(json_integer)
                && error.get("message").and_then(nonempty_string).is_some() =>
        {
            None
        }
        _ => return Err(ProtocolError("invalid Paradex JSON-RPC result or error")),
    };
    let mut row = json!({
        "source": "paradex",
        "kind": "control",
        "channel": channel,
        "market": null,
        "encoding": "json",
        "source_event_time_ns": null,
        "source_transaction_time_ns": null,
        "source_sequence": null,
        "source_time_basis": null,
    });
    row["payload"] = frame;
    Ok(row)
}

fn check_size(length: usize) -> Result<(), ProtocolError> {
    if length > MAX_PARADEX_FRAME_BYTES {
        return Err(ProtocolError("Paradex frame exceeds maximum size"));
    }
    Ok(())
}

fn json_integer(value: &Value) -> bool {
    value
        .as_number()
        .is_some_and(|number| !number.as_str().contains(['.', 'e', 'E']))
}

fn nonempty_string(value: &Value) -> Option<&str> {
    value.as_str().filter(|value| !value.is_empty())
}

fn timestamp_ns(value: i64) -> Result<(u64, u64), ProtocolError> {
    let value = u64::try_from(value).map_err(|_| ProtocolError("negative SBE timestamp"))?;
    let ns = value
        .checked_mul(NS_PER_US)
        .filter(|&ns| ns <= i64::MAX as u64)
        .ok_or(ProtocolError("SBE timestamp exceeds nanosecond range"))?;
    Ok((value, ns))
}

fn decimal(mantissa: i64) -> String {
    let magnitude = mantissa.unsigned_abs();
    let sign = if mantissa < 0 { "-" } else { "" };
    format!("{sign}{}.{:08}", magnitude / SCALE, magnitude % SCALE)
}

fn decode_decimals(
    root: &mut Reader<'_>,
    payload: &mut Map<String, Value>,
    fields: &[&str],
) -> Result<(), ProtocolError> {
    for &field in fields {
        let mantissa = root.i64()?;
        let value = if mantissa == NULL_MANTISSA {
            Value::Null
        } else {
            Value::String(decimal(mantissa))
        };
        payload.insert(field.to_owned(), value);
    }
    Ok(())
}

fn decode_trade(
    root: &mut Reader<'_>,
    payload: &mut Map<String, Value>,
) -> Result<u64, ProtocolError> {
    let trade_id = root.i64()?;
    let side_code = root.u8()?;
    let price = root.i64()?;
    let size = root.i64()?;
    let (created_at, transaction_ns) = timestamp_ns(root.i64()?)?;
    let trade_type_code = root.u8()?;
    if price <= 0 || size <= 0 {
        return Err(ProtocolError("SBE trade price and size must be positive"));
    }
    let side = match side_code {
        1 => "BUY",
        2 => "SELL",
        _ => "UNKNOWN",
    };
    let trade_type = match trade_type_code {
        1 => "FILL",
        2 => "LIQUIDATION",
        3 => "UNWIND_TRANSFER",
        4 => "SETTLE_MARKET",
        5 => "RPI",
        6 => "BLOCK_TRADE",
        _ => "UNKNOWN",
    };
    payload.extend([
        ("trade_id_low64".to_owned(), json!(trade_id.to_string())),
        ("side".to_owned(), json!(side)),
        ("side_code".to_owned(), json!(side_code)),
        ("price".to_owned(), json!(decimal(price))),
        ("size".to_owned(), json!(decimal(size))),
        ("created_at_us".to_owned(), json!(created_at)),
        ("trade_type".to_owned(), json!(trade_type)),
        ("trade_type_code".to_owned(), json!(trade_type_code)),
    ]);
    Ok(transaction_ns)
}

fn decode_book(
    root: &mut Reader<'_>,
    frame: &mut Reader<'_>,
    payload: &mut Map<String, Value>,
) -> Result<(), ProtocolError> {
    let package = match root.u8()? {
        0 => "SNAPSHOT",
        1 => "DELTA",
        _ => return Err(ProtocolError("invalid Paradex SBE book package type")),
    };
    payload.insert("pkg_type".to_owned(), json!(package));
    decode_decimals(root, payload, &BOOK_FIELDS)?;
    for side in ["bids", "asks"] {
        let block_length = usize::from(frame.u16()?);
        let count = usize::from(frame.u16()?);
        if block_length < 16 {
            return Err(ProtocolError("invalid Paradex SBE level block length"));
        }
        let bytes = frame.take(block_length * count)?;
        let levels = bytes
            .chunks_exact(block_length)
            .map(|level| {
                let mut level = Reader(level);
                let price = level.i64()?;
                let size = level.i64()?;
                if price == NULL_MANTISSA || size == NULL_MANTISSA {
                    return Err(ProtocolError("null mantissa in required SBE level"));
                }
                Ok(Value::Array(vec![
                    Value::String(decimal(price)),
                    Value::String(decimal(size)),
                ]))
            })
            .collect::<Result<Vec<_>, _>>()?;
        payload.insert(side.to_owned(), Value::Array(levels));
    }
    Ok(())
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], ProtocolError> {
        let (bytes, rest) = self
            .0
            .split_at_checked(length)
            .ok_or(ProtocolError("truncated Paradex SBE frame"))?;
        self.0 = rest;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], ProtocolError> {
        self.take(N)?
            .try_into()
            .map_err(|_| ProtocolError("truncated Paradex SBE field"))
    }

    fn u8(&mut self) -> Result<u8, ProtocolError> {
        Ok(u8::from_le_bytes(self.array()?))
    }

    fn u16(&mut self) -> Result<u16, ProtocolError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn i64(&mut self) -> Result<i64, ProtocolError> {
        Ok(i64::from_le_bytes(self.array()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKET: &[u8] = b"BTC-USD-PERP";
    const TS: i64 = 1_700_123_456_789_012;
    const SEQ: i64 = (1 << 53) + 1;

    fn frame(template: u16, root: &[u8], groups: &[u8], market: Option<&[u8]>) -> Vec<u8> {
        let mut frame = [u16::try_from(root.len()).unwrap(), template, 1, 1]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        frame.extend(root);
        frame.extend(groups);
        if let Some(market) = market {
            frame.push(u8::try_from(market.len()).unwrap());
            frame.extend(market);
        }
        frame
    }

    fn words(words: &[i64]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn market_summary_reads_index_separately_from_mark_and_last() {
        let mut root = words(&[TS, 0, 10200000000, 10100000000, 10300000000]);
        root.resize(240, 0);
        let row = decode_paradex_frame(&frame(4, &root, &[], Some(MARKET))).unwrap();
        assert_eq!(row["channel"], "markets_summary.BTC-USD-PERP");
        assert_eq!(row["payload"]["underlying_price"], "101.00000000");
        assert_eq!(row["kind"], "index");
        root.pop();
        assert!(decode_paradex_frame(&frame(4, &root, &[], Some(MARKET))).is_err());
    }

    fn bbo_frame() -> Vec<u8> {
        let mut root = words(&[TS, SEQ, i64::MAX, 10_000_001, NULL_MANTISSA, NULL_MANTISSA]);
        root.extend([21, 34]);
        frame(2, &root, &[], Some(MARKET))
    }

    #[test]
    fn bbo_preserves_exact_mantissa_whole_sequence_and_null_side() {
        let row = decode_paradex_frame(&bbo_frame()).unwrap();
        assert_eq!(
            row,
            json!({
                "source": "paradex", "kind": "bbo", "channel": "bbo.BTC-USD-PERP",
                "market": "BTC-USD-PERP", "encoding": "sbe", "source_sequence": SEQ,
                "source_event_time_ns": TS * 1000, "source_transaction_time_ns": null,
                "source_time_basis": "unix_us",
                "payload": {
                    "market": "BTC-USD-PERP", "seq_no": SEQ, "ts_us": TS,
                    "bid_price": "92233720368.54775807", "bid_size": "0.10000001",
                    "ask_price": null, "ask_size": null,
                },
            })
        );
    }

    #[test]
    fn price_forming_trade_keeps_publish_time_transaction_time_and_signed_low_id() {
        let mut root = words(&[TS, SEQ, -4455]);
        root.push(1);
        root.extend(words(&[6_012_340_000_000, 1_250_000, TS - 100]));
        root.push(5);
        let mut row = decode_paradex_frame(&frame(1, &root, &[], Some(MARKET))).unwrap();
        assert_eq!(row["payload"]["trade_id_low64"], "-4455");
        assert_eq!(row["payload"]["trade_type"], "RPI");
        assert_eq!(row["source_event_time_ns"], TS * 1000);
        row["received_monotonic_ns"] = json!(15);
        let event = crate::normalize::normalize(row.as_object().unwrap(), 1).unwrap();
        assert_eq!(
            event.source_transaction_time_ns,
            Some((TS as u64 - 100) * 1000)
        );
        assert!(matches!(
            event.payload,
            hedger_core::Payload::Trade { size, side: 1, .. } if size == 0.0125
        ));
    }

    #[test]
    fn depth_uses_wire_group_strides_and_keeps_zero_quantity_removals() {
        let mut root = words(&[TS, SEQ]);
        root.push(1);
        root.extend(words(&[
            NULL_MANTISSA,
            NULL_MANTISSA,
            NULL_MANTISSA,
            NULL_MANTISSA,
            -1,
            99_000_000_001,
            1,
            100_000_000_000,
            2,
        ]));
        let mut groups = vec![18, 0, 1, 0];
        groups.extend(words(&[99_000_000_001, 0]));
        groups.extend([88, 89, 16, 0, 1, 0]);
        groups.extend(words(&[100_000_000_000, 2]));
        let row = decode_paradex_frame(&frame(3, &root, &groups, Some(MARKET))).unwrap();
        assert_eq!(row["payload"]["pkg_type"], "DELTA");
        assert_eq!(row["payload"]["relative_spread"], "-0.00000001");
        assert_eq!(
            row["payload"]["bids"],
            json!([["990.00000001", "0.00000000"]])
        );
        assert_eq!(
            row["payload"]["asks"],
            json!([["1000.00000000", "0.00000002"]])
        );

        root[16] = 0;
        let mut row = decode_paradex_frame(&frame(3, &root, &groups, Some(MARKET))).unwrap();
        row["received_monotonic_ns"] = json!(15);
        let event = crate::normalize::normalize(row.as_object().unwrap(), 1).unwrap();
        assert!(matches!(event.payload, hedger_core::Payload::Quote { price } if price > 995.0));
    }

    #[test]
    fn heartbeat_is_control_with_exchange_provenance() {
        let row = decode_paradex_frame(&frame(40, &words(&[TS, 432]), &[], None)).unwrap();
        assert_eq!(row["kind"], "control");
        assert_eq!(row["channel"], "heartbeat");
        assert!(row["market"].is_null());
        assert_eq!(row["source_event_time_ns"], TS * 1000);
        assert_eq!(row["source_sequence"], 432);
    }

    #[test]
    fn rejects_truncation_versions_missing_market_and_trailing_bytes() {
        let raw = bbo_frame();
        for end in 0..raw.len() {
            assert!(decode_paradex_frame(&raw[..end]).is_err(), "end={end}");
        }
        let mut wrong_version = raw.clone();
        wrong_version[6] = 2;
        let mut wrong_block = raw.clone();
        wrong_block[0] = 47;
        let mut unknown_template = raw.clone();
        unknown_template[2] = 41;
        let mut invalid_market = raw.clone();
        *invalid_market.last_mut().unwrap() = 255;
        let mut trailing = raw;
        trailing.push(0);
        for invalid in [
            wrong_version,
            wrong_block,
            unknown_template,
            invalid_market,
            trailing,
        ] {
            assert!(decode_paradex_frame(&invalid).is_err());
        }
        let mut root = words(&[TS, SEQ]);
        root.push(0);
        root.extend(words(&[NULL_MANTISSA; 9]));
        assert!(decode_paradex_frame(&frame(3, &root, &[16, 0, 1, 0], Some(MARKET))).is_err());
    }

    #[test]
    fn rejects_timestamp_overflow_and_frames_over_the_wire_limit() {
        let overflow = frame(40, &words(&[i64::MAX, 1]), &[], None);
        assert!(decode_paradex_frame(&overflow).is_err());
        assert!(decode_paradex_frame(&vec![0; MAX_PARADEX_FRAME_BYTES + 1]).is_err());
        assert!(decode_paradex_control(&" ".repeat(MAX_PARADEX_FRAME_BYTES + 1)).is_err());
    }

    #[test]
    fn control_keeps_subscription_ack_and_error_separate_from_market_frames() {
        let ack = r#"{"jsonrpc":"2.0","id":1,"result":{"channel":"bbo.BTC-USD-PERP"}}"#;
        let row = decode_paradex_control(ack).unwrap();
        assert_eq!(row["channel"], "bbo.BTC-USD-PERP");
        assert_eq!(row["payload"]["id"], 1);
        assert!(decode_paradex_frame(ack.as_bytes()).is_err());

        let error =
            r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32602,"message":"Bad parameters"}}"#;
        let row = decode_paradex_control(error).unwrap();
        assert_eq!(row["payload"]["error"]["code"], -32602);
        assert!(row["channel"].is_null());
    }

    #[test]
    fn rejects_invalid_control_envelopes_and_json_market_notifications() {
        for invalid in [
            r#"[]"#,
            r#"{"jsonrpc":"2.0","method":"subscription","params":{}}"#,
            r#"{"jsonrpc":"2.0","result":{"channel":"abc"}}"#,
            r#"{"jsonrpc":"2.0","id":1,"result":{"channel":null}}"#,
            r#"{"jsonrpc":"2.0","id":1,"error":{"code":1.0,"message":"oops"}}"#,
            r#"{"jsonrpc":"2.0","id":1.0,"result":{}}"#,
            r#"{"jsonrpc":"2.0","id":1,"result":{},"error":null}"#,
            r#"{"jsonrpc":"2.0","id":1,"result":{"channel":"one","channel":"two"}}"#,
        ] {
            assert!(decode_paradex_control(invalid).is_err(), "input={invalid}");
        }
    }
}
