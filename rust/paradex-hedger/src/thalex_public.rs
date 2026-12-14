//! Public perpetual ticker and USD index notifications from Thalex testnet.

use crate::binance_public::parse_checked_json;
use crate::decimal::{decimal_parts, scaled_integer};
use crate::public_transport::GapReason;
use hedger_core::book::{BookLevel, BookTop};
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};

pub(crate) const MARKET: &str = "BTC-PERPETUAL";
pub(crate) const CHANNEL: &str = "ticker.BTC-PERPETUAL.raw";
pub(crate) const URL: &str = "wss://testnet.thalex.com/ws/api/v2";

pub(crate) fn decode_index(
    raw: &str,
    channel: &str,
    market: &str,
    missing: &mut usize,
) -> Result<Value, GapReason> {
    let frame = parse_checked_json(raw).map_err(|_| GapReason::Protocol)?;
    if frame.get("error").is_some() || frame.get("code").is_some() {
        return Err(GapReason::SubscriptionRejected);
    }
    if frame.get("id").is_some() {
        if *missing != 1 || frame["id"] != 1 || frame["result"] != json!([channel]) {
            return Err(GapReason::SubscriptionRejected);
        }
        *missing = 0;
        return Ok(json!({"kind":"control","channel":channel,"payload":frame}));
    }
    // Thalex may deliver the initial index notification before the ack.
    let data = &frame["notification"];
    if frame["channel_name"] != channel || data["index_name"] != market {
        return Err(GapReason::UnexpectedStream);
    }
    Ok(json!({"kind":"index","market":market,"channel":channel,"payload":data}))
}

pub(crate) fn decode(raw: &str, missing: &mut usize) -> Result<Value, GapReason> {
    let frame = parse_checked_json(raw).map_err(|_| GapReason::Protocol)?;
    if frame.get("error").is_some() || frame.get("code").is_some() {
        return Err(GapReason::SubscriptionRejected);
    }
    if frame.get("id").is_some() {
        let exactly_requested = frame["result"]
            .as_array()
            .is_some_and(|channels| channels.len() == 1 && channels[0].as_str() == Some(CHANNEL));
        if *missing != 1 || frame["id"].as_u64() != Some(1) || !exactly_requested {
            return Err(GapReason::SubscriptionRejected);
        }
        *missing = 0;
        return Ok(json!({"kind":"control","channel":CHANNEL,"payload":frame}));
    }
    if *missing != 0 || frame["channel_name"].as_str() != Some(CHANNEL) {
        return Err(GapReason::UnexpectedStream);
    }
    let Value::Object(mut fields) = frame else {
        return Err(GapReason::Protocol);
    };
    let ticker = fields
        .remove("notification")
        .filter(Value::is_object)
        .ok_or(GapReason::Protocol)?;
    // The ticker's mark timestamp applies to the mark, not the accompanying BBO.
    Ok(json!({"kind":"bbo","market":MARKET,"channel":CHANNEL,"payload":ticker}))
}

#[derive(Deserialize)]
struct TickerFrame<'a> {
    channel_name: &'a str,
    #[serde(borrow)]
    notification: Ticker<'a>,
}

#[derive(Deserialize)]
#[serde(bound(deserialize = "'de: 'a"))]
struct Ticker<'a> {
    best_bid_price: &'a RawValue,
    best_bid_amount: &'a RawValue,
    best_ask_price: &'a RawValue,
    best_ask_amount: &'a RawValue,
}

pub(crate) fn top(raw: &str) -> Option<BookTop> {
    let frame = serde_json::from_str::<TickerFrame<'_>>(raw).ok()?;
    if frame.channel_name != CHANNEL {
        return None;
    }
    let ticker = frame.notification;
    Some(BookTop {
        bid: level(ticker.best_bid_price, ticker.best_bid_amount)?,
        ask: level(ticker.best_ask_price, ticker.best_ask_amount)?,
    })
}

fn level(price: &RawValue, size: &RawValue) -> Option<BookLevel> {
    Some(BookLevel {
        price_ticks: exact_units(price.get(), 0)?,
        quantity_lots: exact_units(size.get(), 4)?,
    })
}

fn exact_units(value: &str, places: i32) -> Option<u64> {
    let (decimal, exponent) = match value.split_once(['e', 'E']) {
        Some((decimal, exponent)) => (decimal, exponent.parse::<i32>().ok()?),
        None => (value, 0),
    };
    let (whole, fraction) = decimal_parts(decimal)?;
    let places = places.checked_add(exponent)?;
    if places < 0 {
        let divisor = 10_u128.checked_pow(places.unsigned_abs())?;
        let integer = scaled_integer(whole, fraction, 0)?;
        if !integer.is_multiple_of(divisor) {
            return None;
        }
        return u64::try_from(integer / divisor).ok();
    }
    u64::try_from(scaled_integer(
        whole,
        fraction,
        u32::try_from(places).ok()?,
    )?)
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acknowledgement_must_confirm_the_testnet_ticker() {
        let mut missing = 1;
        assert!(decode(r#"{"id":1,"result":[]}"#, &mut missing).is_err());
        let ack = json!({"id":1,"result":[CHANNEL]}).to_string();
        assert_eq!(decode(&ack, &mut missing).unwrap()["kind"], "control");
        assert_eq!(missing, 0);
    }

    #[test]
    fn ticker_retains_its_mark_time_without_assigning_it_to_the_quote() {
        let frame = json!({"channel_name":CHANNEL,"notification":{
            "best_bid_price":59304,"best_bid_amount":0.0135,"best_ask_price":59326,
            "best_ask_amount":0.011,"mark_timestamp":1796226030.337308}});
        let row = decode(&frame.to_string(), &mut 0).unwrap();
        assert!(row.get("source_event_time_ns").is_none());
        assert_eq!(
            row["payload"]["mark_timestamp"],
            frame["notification"]["mark_timestamp"]
        );
        assert_eq!(top(&frame.to_string()).unwrap().bid.quantity_lots, 135);
        assert_eq!(exact_units("0.013500000000000000000001", 4), None);
        assert_eq!(exact_units("135e-4", 4), Some(135));
        assert_eq!(exact_units("593040e-1", 0), Some(59304));
    }

    #[test]
    fn public_top_rejects_a_foreign_raw_channel() {
        let frame = json!({"channel_name":"ticker.ETH-PERPETUAL.raw","notification":{
            "best_bid_price":2000,"best_bid_amount":0.01,"best_ask_price":2001,
            "best_ask_amount":0.01}});
        assert!(top(&frame.to_string()).is_none());
    }
}
