//! Public Thalex WebSocket v2 requests and response decoding.

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Number, Value, json};
use std::collections::HashSet;

use crate::binance_public::parse_checked_json;

pub(crate) const MAX_THALEX_FRAME_BYTES: usize = 2 * 1024 * 1024;
const MAX_BOOK_LEVELS: usize = 5;

#[derive(Debug, thiserror::Error)]
pub(crate) enum ProtocolError {
    #[error("Thalex WebSocket message exceeds {MAX_THALEX_FRAME_BYTES} bytes")]
    FrameTooLarge,
    #[error("invalid Thalex WebSocket JSON: {0}")]
    Json(crate::binance_public::ProtocolError),
    #[error("invalid Thalex WebSocket envelope: {0}")]
    Envelope(&'static str),
    #[error("invalid Thalex instrument name")]
    InstrumentName,
    #[error("invalid Thalex {kind} result: {source}")]
    ResultShape {
        kind: &'static str,
        source: serde_json::Error,
    },
    #[error("invalid Thalex market data: {0}")]
    MarketData(&'static str),
}

#[derive(Debug, PartialEq)]
pub(crate) enum Response {
    Result { id: u64, result: Value },
    Error { id: Option<u64>, code: i64, message: String },
    Notification { channel: String, payload: Value },
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum InstrumentType {
    Perpetual,
    Future,
    Option,
    Combination,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OptionType {
    Call,
    Put,
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Instrument {
    pub(crate) instrument_name: String,
    pub(crate) product: String,
    pub(crate) underlying: String,
    #[serde(rename = "type")]
    pub(crate) instrument_type: InstrumentType,
    pub(crate) tick_size: Number,
    pub(crate) volume_tick_size: Number,
    pub(crate) min_order_amount: Number,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) option_type: Option<OptionType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) expiry_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) expiration_timestamp: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) strike_price: Option<Number>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) base_currency: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Ticker {
    pub(crate) mark_price: Number,
    pub(crate) mark_timestamp: Number,
    pub(crate) index: Number,
    pub(crate) delta: Number,
    pub(crate) best_bid_price: Option<Number>,
    pub(crate) best_bid_amount: Option<Number>,
    pub(crate) best_ask_price: Option<Number>,
    pub(crate) best_ask_amount: Option<Number>,
    pub(crate) last_price: Option<Number>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) iv: Option<Number>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) forward: Option<Number>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) funding_rate: Option<Number>,
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Book {
    pub(crate) bids: Vec<BookLevel>,
    pub(crate) asks: Vec<BookLevel>,
    pub(crate) last: Option<Number>,
    pub(crate) time: Number,
}

/// Price, total amount, and outright amount, in wire order.
#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct BookLevel(pub(crate) Number, pub(crate) Number, pub(crate) Number);

pub(crate) fn instruments_request(id: u64) -> Value {
    json!({"id": id, "method": "public/instruments", "params": {}})
}

pub(crate) fn ticker_request(id: u64, instrument: &str) -> Result<Value, ProtocolError> {
    instrument_request(id, "public/ticker", instrument)
}

pub(crate) fn book_request(id: u64, instrument: &str) -> Result<Value, ProtocolError> {
    instrument_request(id, "public/book", instrument)
}

fn instrument_request(id: u64, method: &str, instrument: &str) -> Result<Value, ProtocolError> {
    validate_instrument_name(instrument)?;
    Ok(json!({"id": id, "method": method, "params": {"instrument_name": instrument}}))
}

fn validate_instrument_name(instrument: &str) -> Result<(), ProtocolError> {
    if instrument.is_empty()
        || instrument.len() > 128
        || !instrument.bytes().all(|byte| byte.is_ascii_graphic())
    {
        return Err(ProtocolError::InstrumentName);
    }
    Ok(())
}

/// Decode one response to a request carrying a numeric RPC ID, or a notification.
pub(crate) fn parse_frame(raw: &str) -> Result<Response, ProtocolError> {
    if raw.len() > MAX_THALEX_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge);
    }
    let Value::Object(mut frame) = parse_checked_json(raw).map_err(ProtocolError::Json)? else {
        return Err(ProtocolError::Envelope("expected an object"));
    };
    if frame.remove("jsonrpc").is_some_and(|version| version != "2.0") {
        return Err(ProtocolError::Envelope("unsupported JSON-RPC version"));
    }

    let id = frame.remove("id");
    let method = frame.remove("method");
    let result = frame.remove("result");
    let error = frame.remove("error");
    match (id, method, result, error) {
        (Some(id), None, Some(result), None) if !frame.contains_key("channel_name") => Ok(Response::Result {
            id: response_id(&id)?,
            result,
        }),
        (id, None, None, Some(error)) if !frame.contains_key("channel_name") => parse_error(id.as_ref(), &error),
        (None, Some(method), None, None) if method == "subscription" => {
            let Some(Value::Object(params)) = frame.remove("params") else {
                return Err(ProtocolError::Envelope("invalid subscription parameters"));
            };
            parse_notification(params, "channel")
        }
        (None, None, None, None) => parse_notification(frame, "channel_name"),
        _ => Err(ProtocolError::Envelope("expected a result, error, or notification")),
    }
}

fn response_id(id: &Value) -> Result<u64, ProtocolError> {
    id.as_u64().ok_or(ProtocolError::Envelope("invalid response ID"))
}

fn parse_error(id: Option<&Value>, error: &Value) -> Result<Response, ProtocolError> {
    let id = id.filter(|id| !id.is_null()).map(response_id).transpose()?;
    let code = error.get("code").and_then(Value::as_i64)
        .ok_or(ProtocolError::Envelope("invalid error code"))?;
    let message = error.get("message").and_then(Value::as_str)
        .ok_or(ProtocolError::Envelope("invalid error message"))?;
    Ok(Response::Error { id, code, message: message.to_owned() })
}

fn parse_notification(mut frame: Map<String, Value>, channel_key: &str) -> Result<Response, ProtocolError> {
    let Some(Value::String(channel)) = frame.remove(channel_key) else {
        return Err(ProtocolError::Envelope("missing notification channel"));
    };
    if channel.is_empty() || channel.len() > 256 || !channel.bytes().all(|byte| byte.is_ascii_graphic()) {
        return Err(ProtocolError::Envelope("invalid notification channel"));
    }
    let payload = frame.remove("notification")
        .ok_or(ProtocolError::Envelope("missing notification payload"))?;
    Ok(Response::Notification { channel, payload })
}

pub(crate) fn parse_instruments(result: Value) -> Result<Vec<Instrument>, ProtocolError> {
    let instruments: Vec<Instrument> = decode_result(result, "instruments")?;
    let mut names = HashSet::with_capacity(instruments.len());
    for instrument in &instruments {
        validate_instrument_name(&instrument.instrument_name)?;
        if !names.insert(instrument.instrument_name.as_str()) {
            return Err(ProtocolError::MarketData("duplicate instrument name"));
        }
        if instrument.product.is_empty()
            || instrument.underlying.is_empty()
            || !is_positive(&instrument.tick_size)
            || !is_positive(&instrument.volume_tick_size)
            || !is_positive(&instrument.min_order_amount)
        {
            return Err(ProtocolError::MarketData("invalid instrument trading parameters"));
        }
        if instrument.instrument_type == InstrumentType::Option
            && (instrument.option_type.is_none()
                || instrument.expiration_timestamp.is_none_or(|timestamp| timestamp == 0)
                || !instrument.strike_price.as_ref().is_some_and(is_positive))
        {
            return Err(ProtocolError::MarketData("incomplete option metadata"));
        }
    }
    Ok(instruments)
}

pub(crate) fn parse_ticker(result: Value) -> Result<Ticker, ProtocolError> {
    let ticker: Ticker = decode_result(result, "ticker")?;
    if !is_positive(&ticker.mark_timestamp)
        || ticker.best_bid_price.is_some() != ticker.best_bid_amount.is_some()
        || ticker.best_ask_price.is_some() != ticker.best_ask_amount.is_some()
        || ticker.best_bid_amount.as_ref().is_some_and(|amount| !is_positive(amount))
        || ticker.best_ask_amount.as_ref().is_some_and(|amount| !is_positive(amount))
    {
        return Err(ProtocolError::MarketData("invalid ticker timestamp or quote"));
    }
    Ok(ticker)
}

pub(crate) fn parse_book(result: Value) -> Result<Book, ProtocolError> {
    let book: Book = decode_result(result, "book")?;
    if !is_positive(&book.time) || book.bids.len() > MAX_BOOK_LEVELS || book.asks.len() > MAX_BOOK_LEVELS {
        return Err(ProtocolError::MarketData("invalid book time or depth"));
    }
    // Combination prices can be negative and fully implied levels have no outright amount.
    if book.bids.iter().chain(&book.asks).any(|BookLevel(_, amount, outright)| {
        !is_positive(amount) || outright.as_str().starts_with('-')
    }) {
        return Err(ProtocolError::MarketData("invalid book level amounts"));
    }
    Ok(book)
}

fn decode_result<T: DeserializeOwned>(result: Value, kind: &'static str) -> Result<T, ProtocolError> {
    serde_json::from_value(result).map_err(|source| ProtocolError::ResultShape { kind, source })
}

fn is_positive(number: &Number) -> bool {
    let significand = number.as_str().split(['e', 'E']).next().unwrap_or_default();
    !significand.starts_with('-') && significand.bytes().any(|byte| matches!(byte, b'1'..=b'9'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_use_thalex_websocket_wire_shape() {
        assert_eq!(instruments_request(1), json!({"id": 1, "method": "public/instruments", "params": {}}));
        assert_eq!(ticker_request(2, "BTC-PERPETUAL").unwrap(), json!({"id": 2, "method": "public/ticker", "params": {"instrument_name": "BTC-PERPETUAL"}}));
        assert_eq!(book_request(3, "BTC-PERPETUAL").unwrap()["method"], "public/book");
        assert!(book_request(3, "BTC\nPERPETUAL").is_err());
    }

    #[test]
    fn frames_distinguish_results_errors_and_notifications() {
        assert_eq!(parse_frame(r#"{"id":1,"result":null}"#).unwrap(), Response::Result {id: 1, result: Value::Null});
        assert_eq!(parse_frame(r#"{"id":null,"error":{"code":-32600,"message":"invalid"}}"#).unwrap(), Response::Error {id: None, code: -32600, message: "invalid".to_owned()});
        let notification = Response::Notification { channel: "system".to_owned(), payload: json!({"event":"reconnect"}) };
        assert_eq!(parse_frame(r#"{"channel_name":"system","notification":{"event":"reconnect"}}"#).unwrap(), notification);
        assert_eq!(parse_frame(r#"{"method":"subscription","params":{"channel":"system","notification":{"event":"reconnect"}}}"#).unwrap(), notification);
    }

    #[test]
    fn parser_rejects_ambiguous_and_oversize_frames() {
        for frame in [
            r#"{"id":1,"id":2,"result":null}"#,
            r#"{"id":1,"result":{"amount":1,"amount":2}}"#,
            r#"{"id":1,"result":null,"error":null}"#,
            r#"{"id":1,"jsonrpc":"1.0","result":null}"#,
            r#"{"id":"1","result":null}"#,
        ] {
            assert!(parse_frame(frame).is_err(), "accepted {frame}");
        }
        assert!(matches!(parse_frame(&" ".repeat(MAX_THALEX_FRAME_BYTES + 1)), Err(ProtocolError::FrameTooLarge)));
    }

    #[test]
    fn instrument_metadata_keeps_exact_amount_steps() {
        let Response::Result { result, .. } = parse_frame(r#"{"id":1,"result":[{"instrument_name":"BTC-PERPETUAL","product":"FBTCUSD","underlying":"BTCUSD","type":"perpetual","tick_size":1,"volume_tick_size":0.0001234567890123456789,"min_order_amount":0.001}]}"#).unwrap() else {
            panic!("expected instruments result");
        };
        let instruments = parse_instruments(result).unwrap();
        assert_eq!(instruments[0].instrument_type, InstrumentType::Perpetual);
        assert_eq!(instruments[0].volume_tick_size.as_str(), "0.0001234567890123456789");
    }

    #[test]
    fn ticker_and_book_allow_empty_sides_and_keep_market_data_exact() {
        let Response::Result { result, .. } = parse_frame(r#"{"id":2,"result":{"mark_price":60000.1234567890123456789,"mark_timestamp":1683901717.209106,"index":60001,"delta":1,"best_ask_amount":null}}"#).unwrap() else {
            panic!("expected ticker result");
        };
        let ticker = parse_ticker(result).unwrap();
        assert_eq!(ticker.mark_price.as_str(), "60000.1234567890123456789");
        assert!(ticker.best_ask_price.is_none());
        let book = parse_book(json!({"bids": [[26490,0.001,0.0]], "asks": [], "time": 1683901717.209106})).unwrap();
        assert_eq!(book.bids[0].1.as_str(), "0.001");
        assert!(book.asks.is_empty());
        assert!(parse_book(json!({"bids": [[26490,0.001]], "asks": [], "time": 1683901717})).is_err());
    }
}
