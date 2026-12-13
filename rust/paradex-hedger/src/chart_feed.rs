//! Public Binance BTCUSDT minute candles for the dashboard chart.

use reqwest::{Client, StatusCode, redirect, retry};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::watch;
use tokio::time::sleep;

const SPOT_URL: &str = "https://data-api.binance.vision/api/v3/klines";
const PERP_URL: &str = "https://fapi.binance.com/fapi/v1/klines";
const SYMBOL: &str = "BTCUSDT";
const HISTORY_MINUTES: usize = 2_400;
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
    pub spot: Vec<Minute>,
    pub perp: Vec<Minute>,
    pub spot_updated: Option<Instant>,
    pub perp_updated: Option<Instant>,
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
        let result = if needs_seed {
            fetch_history(&client, endpoint).await
        } else {
            fetch_candles(&client, endpoint, REFRESH_LIMIT, None).await
        };

        match result {
            Ok(candles) => {
                if needs_seed {
                    replace_market(&state, is_spot, candles);
                } else {
                    update_market(&state, is_spot, candles);
                }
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
    for attempt in 0..3 {
        match fetch_candles(client, endpoint, limit, end_time).await {
            Ok(candles) => return Ok(candles),
            Err(error) if attempt == 2 => return Err(error),
            Err(_) => {
                sleep(delay).await;
                delay = (delay * 2).min(Duration::from_secs(2));
            }
        }
    }
    Err("Binance request retries exhausted".to_owned())
}

async fn fetch_candles(
    client: &Client,
    endpoint: &str,
    limit: usize,
    end_time: Option<i64>,
) -> Result<Vec<Minute>, String> {
    // Both endpoint and query values are constants or internally generated integers.
    let mut url = format!("{endpoint}?symbol={SYMBOL}&interval=1m&limit={limit}");
    if let Some(end_time) = end_time {
        url.push_str(&format!("&endTime={end_time}"));
    }
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if response.status() != StatusCode::OK {
        return Err(format!("HTTP status {}", response.status()));
    }
    if response
        .content_length()
        .is_some_and(|length| length > RESPONSE_LIMIT as u64)
    {
        return Err("Binance kline response exceeded size limit".to_owned());
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| error.to_string())? {
        if chunk.len() > RESPONSE_LIMIT - body.len() {
            return Err("Binance kline response exceeded size limit".to_owned());
        }
        body.extend_from_slice(&chunk);
    }
    let payload: Value = serde_json::from_slice(&body).map_err(|error| error.to_string())?;
    let rows = payload
        .as_array()
        .ok_or_else(|| "Binance kline payload is not an array".to_owned())?;
    rows.iter().map(parse_candle).collect()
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

fn replace_market(state: &Mutex<Feed>, is_spot: bool, candles: Vec<Minute>) {
    let mut feed = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let market = if is_spot {
        &mut feed.spot
    } else {
        &mut feed.perp
    };
    *market = candles;
    sort_and_trim(market);
    if is_spot {
        feed.spot_updated = Some(Instant::now());
    } else {
        feed.perp_updated = Some(Instant::now());
    }
}

fn update_market(state: &Mutex<Feed>, is_spot: bool, candles: Vec<Minute>) {
    let mut feed = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let market = if is_spot {
        &mut feed.spot
    } else {
        &mut feed.perp
    };
    for candle in candles {
        match market.binary_search_by_key(&candle.time, |existing| existing.time) {
            Ok(index) => market[index] = candle,
            Err(index) => market.insert(index, candle),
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
