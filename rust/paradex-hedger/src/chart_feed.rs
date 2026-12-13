//! Public Binance BTCUSDT minute candles for the dashboard chart.

use crate::public_transport::{PublicFeed, TransportEvent, subscribe};
use hedger_core::Source;
use reqwest::{Client, StatusCode, redirect, retry};
use serde_json::Value;
use std::error::Error;
use std::fmt::Write;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::watch;
use tokio::time::sleep;

const SPOT_URL: &str = "https://data-api.binance.vision/api/v3/klines";
const PERP_URL: &str = "https://fapi.binance.com/fapi/v1/klines";
const SYMBOL: &str = "BTCUSDT";
pub(crate) const HISTORY_MINUTES: usize = 3_000;
const PAGE_LIMIT: usize = 1_000;
const REFRESH_LIMIT: usize = 5;
const RESPONSE_LIMIT: usize = 512 * 1024;
const REFRESH_INTERVAL: Duration = Duration::from_secs(5);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Minute {
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

#[derive(Default, Clone)]
pub(crate) struct Feed {
    pub spot_stream: Stream,
    pub perp_stream: Stream,
    pub spot: Vec<Minute>,
    pub perp: Vec<Minute>,
    pub spot_updated: Option<Instant>,
    pub perp_updated: Option<Instant>,
}

#[derive(Clone, Default)]
pub(crate) struct Stream {
    key: (u64, u64),
    receipt_ms: u64,
    trade_price: f64,
    received: Option<Instant>,
}

impl Stream {
    pub(crate) fn fresh(&self) -> bool {
        self.received
            .is_some_and(|at| at.elapsed() < REFRESH_INTERVAL)
    }

    fn apply(&mut self, bars: &mut Vec<Minute>, trade: &Value, wall_ms: u64, at: Instant) {
        let (Some(ms), Some(id), Some(price)) = (
            trade["T"].as_u64(),
            trade["a"].as_u64(),
            trade["p"].as_str().and_then(|p| p.parse::<f64>().ok()),
        ) else {
            return;
        };
        if (ms, id) <= self.key || ms.abs_diff(wall_ms) > 5000 || !price.is_finite() || price <= 0.0
        {
            return;
        }
        let time = (ms / 60000) as i64 * 60;
        let Some(last) = bars.last_mut() else { return };
        if last.time == time {
            last.high = last.high.max(price);
            last.low = last.low.min(price);
            last.close = price;
        } else if last.time + 60 == time && self.fresh() {
            bars.push(Minute {
                time,
                open: price,
                high: price,
                low: price,
                close: price,
            });
            if bars.len() > HISTORY_MINUTES {
                bars.remove(0);
            }
        } else {
            return;
        }
        self.key = (ms, id);
        self.receipt_ms = wall_ms;
        self.trade_price = price;
        self.received = Some(at);
    }
}

/// Captured at account ingestion. Never consult the current feed during replay.
pub(crate) struct PerpSample {
    pub trade_ms: u64,
    pub received_ms: u64,
    pub minutes: Vec<Minute>,
}

impl Feed {
    pub(crate) fn perp_sample(&self) -> Option<PerpSample> {
        let stream = &self.perp_stream;
        let last = self.perp.last()?;
        if !stream.fresh()
            || last.close != stream.trade_price
            || last.time != (stream.key.0 / 60_000) as i64 * 60
        {
            return None;
        }
        Some(PerpSample {
            trade_ms: stream.key.0,
            received_ms: stream.receipt_ms,
            minutes: self.perp.clone(),
        })
    }
}

async fn stream_market(source: Source, state: Arc<Mutex<Feed>>, stop: watch::Receiver<bool>) {
    let Ok(feed) = PublicFeed::trades(source, SYMBOL) else {
        return;
    };
    let epoch = Instant::now();
    let (mut events, reader) = subscribe(feed, epoch, stop, None);
    while let Some(event) = events.recv().await {
        let mut guard = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let feed = &mut *guard;
        let (stream, bars) = if source == Source::BinanceSpot {
            (&mut feed.spot_stream, &mut feed.spot)
        } else {
            (&mut feed.perp_stream, &mut feed.perp)
        };
        match event {
            TransportEvent::Frame { row, receipt, .. } if row["kind"] == "trade" => {
                stream.apply(
                    bars,
                    &row["payload"],
                    receipt.wall_ns / 1_000_000,
                    epoch + Duration::from_nanos(receipt.monotonic_ns),
                );
            }
            TransportEvent::Gap { .. } => stream.received = None,
            _ => {}
        }
    }
    let _ = reader.await;
}

pub(crate) async fn run(state: Arc<Mutex<Feed>>, stop: watch::Receiver<bool>) {
    let client = match Client::builder()
        .https_only(true)
        .no_proxy()
        .redirect(redirect::Policy::none())
        .retry(retry::never())
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(REQUEST_TIMEOUT)
        .build()
    {
        Ok(client) => client,
        Err(error) => {
            eprintln!("chart feed HTTP client initialization failed: {error}");
            return;
        }
    };

    tokio::join!(
        stream_market(Source::BinanceSpot, state.clone(), stop.clone()),
        stream_market(Source::BinancePerpMarket, state.clone(), stop.clone()),
        run_market(
            client.clone(),
            SPOT_URL,
            true,
            Arc::clone(&state),
            stop.clone()
        ),
        run_market(client, PERP_URL, false, state, stop),
    );
}

async fn run_market(
    client: Client,
    endpoint: &'static str,
    is_spot: bool,
    state: Arc<Mutex<Feed>>,
    mut stop: watch::Receiver<bool>,
) {
    let mut retry_delay = Duration::from_secs(1);
    let mut last_success = None;

    loop {
        if *stop.borrow() {
            return;
        }

        let needs_seed = last_success.is_none_or(|last: Instant| {
            last.elapsed() >= Duration::from_secs((REFRESH_LIMIT as u64) * 60)
        });
        let started = Instant::now();
        let refresh = async {
            if needs_seed {
                fetch_history(&client, endpoint).await
            } else {
                fetch_with_retries(&client, endpoint, REFRESH_LIMIT, None).await
            }
        };
        let result = tokio::select! {
            _ = stop.changed() => return,
            result = refresh => result,
        };

        match result {
            Ok(candles) => {
                update_market(&state, is_spot, candles, started, needs_seed);
                last_success = Some(Instant::now());
                retry_delay = Duration::from_secs(1);
                if wait_or_stop(&mut stop, REFRESH_INTERVAL).await {
                    return;
                }
            }
            Err(error) => {
                eprintln!(
                    "{} chart feed refresh failed: {error}",
                    if is_spot { "spot" } else { "perpetual" }
                );
                if wait_or_stop(&mut stop, retry_delay).await {
                    return;
                }
                retry_delay = (retry_delay * 2).min(Duration::from_secs(30));
            }
        }
    }
}

async fn wait_or_stop(stop: &mut watch::Receiver<bool>, duration: Duration) -> bool {
    tokio::select! {
        _ = sleep(duration) => *stop.borrow(),
        changed = stop.changed() => changed.is_err() || *stop.borrow(),
    }
}

async fn fetch_history(client: &Client, endpoint: &str) -> Result<Vec<Minute>, String> {
    let mut all = Vec::with_capacity(HISTORY_MINUTES);
    let mut end_time = None;

    while all.len() < HISTORY_MINUTES {
        let page = fetch_with_retries(client, endpoint, PAGE_LIMIT, end_time).await?;
        if page.is_empty() {
            break;
        }
        let oldest_time_ms = page.first().map(|candle| candle.time.saturating_mul(1_000));
        all.extend(page);
        if all.len() >= HISTORY_MINUTES {
            break;
        }
        let Some(oldest_time_ms) = oldest_time_ms else {
            break;
        };
        let Some(previous_ms) = oldest_time_ms.checked_sub(1) else {
            break;
        };
        end_time = Some(previous_ms);
    }

    sort_and_trim(&mut all);
    if all.is_empty() {
        Err("Binance returned no minute candles".to_owned())
    } else {
        Ok(all)
    }
}

async fn fetch_with_retries(
    client: &Client,
    endpoint: &str,
    limit: usize,
    end_time: Option<i64>,
) -> Result<Vec<Minute>, String> {
    let mut delay = Duration::from_millis(500);
    let mut retries = 2;
    loop {
        match fetch_candles(client, endpoint, limit, end_time).await {
            Ok(candles) => return Ok(candles),
            Err(FetchError::Response(message)) => return Err(message),
            Err(FetchError::Transport(error)) if retries == 0 || error.is_builder() => {
                return Err(describe_error(&error));
            }
            Err(FetchError::Transport(_)) => {
                sleep(delay).await;
                delay *= 2;
                retries -= 1;
            }
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum FetchError {
    #[error(transparent)]
    Transport(#[from] reqwest::Error),
    #[error("{0}")]
    Response(String),
}

fn describe_error(error: &dyn Error) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let _ = write!(message, ": {cause}");
        source = cause.source();
    }
    message
}

async fn fetch_candles(
    client: &Client,
    endpoint: &str,
    limit: usize,
    end_time: Option<i64>,
) -> Result<Vec<Minute>, FetchError> {
    // Both endpoint and query values are constants or internally generated integers.
    let mut url = format!("{endpoint}?symbol={SYMBOL}&interval=1m&limit={limit}");
    if let Some(end_time) = end_time {
        url.push_str(&format!("&endTime={end_time}"));
    }
    let mut response = client.get(url).send().await?;
    if response.status() != StatusCode::OK {
        return Err(FetchError::Response(format!(
            "HTTP status {}",
            response.status()
        )));
    }
    if response
        .content_length()
        .is_some_and(|length| length > RESPONSE_LIMIT as u64)
    {
        return Err(FetchError::Response(
            "Binance kline response exceeded size limit".to_owned(),
        ));
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > RESPONSE_LIMIT - body.len() {
            return Err(FetchError::Response(
                "Binance kline response exceeded size limit".to_owned(),
            ));
        }
        body.extend_from_slice(&chunk);
    }
    let payload: Value =
        serde_json::from_slice(&body).map_err(|error| FetchError::Response(error.to_string()))?;
    let rows = payload
        .as_array()
        .ok_or_else(|| FetchError::Response("Binance kline payload is not an array".to_owned()))?;
    rows.iter()
        .map(parse_candle)
        .collect::<Result<_, _>>()
        .map_err(FetchError::Response)
}

fn parse_candle(row: &Value) -> Result<Minute, String> {
    let fields = row
        .as_array()
        .ok_or_else(|| "Binance kline row is not an array".to_owned())?;
    let timestamp_ms = fields
        .first()
        .and_then(Value::as_i64)
        .ok_or_else(|| "Binance kline has invalid open time".to_owned())?;
    let price = |index: usize| -> Result<f64, String> {
        fields
            .get(index)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Binance kline has invalid price field {index}"))?
            .parse::<f64>()
            .map_err(|_| format!("Binance kline has invalid price field {index}"))
    };
    let candle = Minute {
        time: timestamp_ms / 1_000,
        open: price(1)?,
        high: price(2)?,
        low: price(3)?,
        close: price(4)?,
    };
    if timestamp_ms < 0
        || timestamp_ms % 60_000 != 0
        || [candle.open, candle.high, candle.low, candle.close]
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        || candle.low > candle.high
        || candle.open < candle.low
        || candle.open > candle.high
        || candle.close < candle.low
        || candle.close > candle.high
    {
        return Err("Binance kline contains invalid OHLC values".to_owned());
    }
    Ok(candle)
}

fn update_market(
    state: &Mutex<Feed>,
    is_spot: bool,
    candles: Vec<Minute>,
    started: Instant,
    seed: bool,
) {
    let mut guard = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let feed = &mut *guard;
    let (market, stream) = if is_spot {
        (&mut feed.spot, &feed.spot_stream)
    } else {
        (&mut feed.perp, &feed.perp_stream)
    };
    // An HTTP snapshot may have been taken before a trade received in flight.
    let newer = stream
        .received
        .filter(|at| *at >= started)
        .and_then(|_| market.last().copied());
    if seed {
        market.clear();
    }
    for candle in candles {
        match market.binary_search_by_key(&candle.time, |existing| existing.time) {
            Ok(index) => market[index] = candle,
            Err(index) => market.insert(index, candle),
        }
    }
    if let Some(tick) = newer {
        match market.last_mut() {
            Some(last) if last.time == tick.time => {
                last.high = last.high.max(tick.high);
                last.low = last.low.min(tick.low);
                last.close = tick.close;
            }
            Some(last) if last.time + 60 == tick.time => market.push(tick),
            _ => {}
        }
    }
    sort_and_trim(market);
    if is_spot {
        feed.spot_updated = Some(Instant::now());
    } else {
        feed.perp_updated = Some(Instant::now());
    }
}

fn sort_and_trim(candles: &mut Vec<Minute>) {
    candles.sort_unstable_by_key(|candle| candle.time);
    candles.dedup_by_key(|candle| candle.time);
    if candles.len() > HISTORY_MINUTES {
        candles.drain(..candles.len() - HISTORY_MINUTES);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn mock_refresh(drop_first: bool, response: &[u8]) -> Result<Vec<Minute>, String> {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/klines", listener.local_addr().unwrap());
        let client = Client::builder()
            .no_proxy()
            .retry(retry::never())
            .build()
            .unwrap();
        let server = async move {
            let expected = b"GET /klines?symbol=BTCUSDT&interval=1m&limit=5 ";
            let mut buf = [0; 1024];
            if drop_first {
                let (mut socket, _) = listener.accept().await.unwrap();
                socket.read_exact(&mut buf[..1]).await.unwrap();
            }
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut n = 0;
            while !buf[..n].ends_with(b"\r\n\r\n") {
                buf[n] = socket.read_u8().await.unwrap();
                n += 1;
            }
            assert_eq!(&buf[..expected.len()], expected);
            socket.write_all(response).await.unwrap();
        };
        let refresh = fetch_with_retries(&client, &url, REFRESH_LIMIT, None);
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, refresh).1
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn refresh_recovers_after_dropped_connection() {
        let bars = mock_refresh(
            true,
            b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n[[60000,\"10\",\"12\",\"9\",\"11\"]]",
        )
        .await
        .unwrap();
        assert_eq!(bars[0].close, 11.);
    }

    #[tokio::test]
    async fn throttling_skips_transport_retries() {
        let error = mock_refresh(
            false,
            b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n",
        )
        .await
        .unwrap_err();
        assert!(error.starts_with("HTTP status 429"));
    }

    #[test]
    fn diagnostics_include_underlying_cause() {
        #[derive(Debug, thiserror::Error)]
        #[error("send failed")]
        struct SendError(#[source] std::io::Error);
        let error = SendError(std::io::Error::other("connection reset"));
        assert_eq!(describe_error(&error), "send failed: connection reset");
    }

    #[test]
    fn parses_binance_minute_kline_into_epoch_seconds_ohlc() {
        let candle = parse_candle(&json!([
            1_700_000_040_000_i64,
            "10.5",
            "12",
            "9",
            "11",
            "0"
        ]))
        .unwrap();
        assert_eq!(
            candle,
            Minute {
                time: 1_700_000_040,
                open: 10.5,
                high: 12.0,
                low: 9.0,
                close: 11.0
            }
        );
    }

    #[test]
    fn rolling_history_sorts_deduplicates_and_bounds_rows() {
        let mut candles = vec![
            Minute {
                time: 120,
                open: 1.0,
                high: 1.0,
                low: 1.0,
                close: 1.0,
            },
            Minute {
                time: 60,
                open: 1.0,
                high: 1.0,
                low: 1.0,
                close: 1.0,
            },
            Minute {
                time: 60,
                open: 2.0,
                high: 2.0,
                low: 2.0,
                close: 2.0,
            },
        ];
        sort_and_trim(&mut candles);
        assert_eq!(candles.len(), 2);
        assert_eq!(candles[0].time, 60);
        assert_eq!(candles[1].time, 120);
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn trades_preserve_extremes_and_ignore_old_prints_and_late_http() {
        let state = Mutex::new(Feed::default());
        let at = Instant::now();
        let seed = Minute {
            time: 60,
            open: 10.,
            high: 10.,
            low: 10.,
            close: 10.,
        };
        update_market(&state, true, vec![seed], at, true);
        {
            let mut guard = state.lock().unwrap();
            let feed = &mut *guard;
            for (t, id, p) in [
                (61000, 1, "12"),
                (61000, 2, "9"),
                (61000, 1, "13"),
                (62000, 3, "NaN"),
                (63000, 4, "0"),
                (70000, 5, "13"),
            ] {
                feed.spot_stream
                    .apply(&mut feed.spot, &json!({"T":t,"a":id,"p":p}), 61000, at);
            }
        }
        update_market(&state, true, vec![seed], at, false);
        let mut guard = state.lock().unwrap();
        let feed = &mut *guard;
        assert_eq!(
            feed.spot[0],
            Minute {
                high: 12.,
                low: 9.,
                close: 9.,
                ..seed
            }
        );
        feed.spot_stream.apply(
            &mut feed.spot,
            &json!({"T":120000,"a":6,"p":"11"}),
            120000,
            at,
        );
        assert_eq!(feed.spot[1].time, 120);
        assert_eq!(feed.spot[1].open, 11.);
        assert!(feed.perp.is_empty());
    }
}
