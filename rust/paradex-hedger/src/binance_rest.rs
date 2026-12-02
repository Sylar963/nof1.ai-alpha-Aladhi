//! Read Binance public depth snapshots and exchange metadata over HTTPS.

use crate::binance_public::{ProtocolError, parse_checked_json};
use hedger_core::Source;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use reqwest::{Client, StatusCode, redirect, retry};
use serde_json::Value;
use std::{str::Utf8Error, time::Duration};
use thiserror::Error;

const SPOT_ROUTE: &str = "https://data-api.binance.vision/api/v3";
const PERP_ROUTE: &str = "https://fapi.binance.com/fapi/v1";
pub(crate) const DEPTH_LIMIT: usize = 1000;
const DEPTH_BODY_LIMIT: usize = 1024 * 1024;
const EXCHANGE_INFO_BODY_LIMIT: usize = 4 * 1024 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const RATE_LIMIT_FALLBACK: Duration = Duration::from_secs(60);
const IP_BAN_FALLBACK: Duration = Duration::from_secs(3 * 24 * 60 * 60);
const NS_PER_MS: u64 = 1_000_000;

#[derive(Debug, Error)]
pub(crate) enum RestError {
    #[error("expected Binance Spot or USDⓈ-M book source")]
    Source,
    #[error("invalid market symbol for Binance public REST feed")]
    Symbol,
    #[error("Binance HTTPS request failed: {0}")]
    Request(#[from] reqwest::Error),
    #[error("Binance HTTPS response status {status}")]
    Status {
        status: StatusCode,
        retry_after: Option<Duration>,
    },
    #[error("Binance response exceeds {0} bytes")]
    BodyLimit(usize),
    #[error("Binance response is not UTF-8: {0}")]
    Encoding(#[from] Utf8Error),
    #[error("Binance response contains invalid JSON: {0}")]
    Json(#[from] ProtocolError),
    #[error("Binance depth snapshot contains invalid {0} timestamp")]
    Timestamp(&'static str),
}

impl RestError {
    /// Minimum wait before requesting more REST data after throttling.
    pub(crate) fn retry_delay(&self) -> Option<Duration> {
        let Self::Status {
            status,
            retry_after,
        } = *self
        else {
            return None;
        };
        server_retry_delay(status, retry_after)
    }

    /// A fixed endpoint or symbol the capture cannot use.
    pub(crate) fn is_permanent(&self) -> bool {
        matches!(
            self,
            Self::Source
                | Self::Symbol
                | Self::Status {
                    status: StatusCode::BAD_REQUEST
                        | StatusCode::FORBIDDEN
                        | StatusCode::NOT_FOUND
                        | StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS,
                    ..
                }
        )
    }
}

pub(crate) fn server_retry_delay(
    status: StatusCode,
    retry_after: Option<Duration>,
) -> Option<Duration> {
    let fallback = match status {
        StatusCode::TOO_MANY_REQUESTS => RATE_LIMIT_FALLBACK,
        StatusCode::IM_A_TEAPOT => IP_BAN_FALLBACK,
        status if status.is_server_error() => return retry_after,
        _ => return None,
    };
    Some(retry_after.unwrap_or(fallback).max(Duration::from_secs(1)))
}

pub(crate) fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    headers
        .get_all(RETRY_AFTER)
        .iter()
        .filter_map(|header| {
            let seconds = header.to_str().ok()?.trim();
            if seconds.is_empty() || !seconds.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            // A delta too large to represent must not result in an earlier retry.
            Some(Duration::from_secs(seconds.parse().unwrap_or(u64::MAX)))
        })
        .max()
}

/// Public market-data requests pinned to one Binance book source and symbol.
#[derive(Clone)]
pub(crate) struct BinanceRest {
    client: Client,
    exchange_info_url: String,
    depth_url: String,
}

impl BinanceRest {
    pub(crate) fn new(source: Source, market: &str) -> Result<Self, RestError> {
        let route = match source {
            Source::BinanceSpot => SPOT_ROUTE,
            Source::BinancePerpBook => PERP_ROUTE,
            _ => return Err(RestError::Source),
        };
        if market.is_empty()
            || market.len() > 64
            || !market
                .bytes()
                .all(|character| character.is_ascii_alphanumeric())
        {
            return Err(RestError::Symbol);
        }
        let market = market.to_ascii_uppercase();
        let exchange_info_url = if source == Source::BinanceSpot {
            format!("{route}/exchangeInfo?symbol={market}")
        } else {
            // USDⓈ-M exchangeInfo has no symbol parameter.
            format!("{route}/exchangeInfo")
        };
        let depth_url = format!("{route}/depth?symbol={market}&limit={DEPTH_LIMIT}");
        let client = Client::builder()
            .https_only(true)
            .no_proxy()
            .redirect(redirect::Policy::none())
            .retry(retry::never())
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .build()?;
        Ok(Self {
            client,
            exchange_info_url,
            depth_url,
        })
    }

    pub(crate) async fn exchange_info(&self) -> Result<Value, RestError> {
        let body = self
            .get_body(&self.exchange_info_url, EXCHANGE_INFO_BODY_LIMIT)
            .await?;
        parse_body(&body)
    }

    /// Return the exact response body so the caller can clock receipt before decoding.
    pub(crate) async fn depth_snapshot(&self) -> Result<Vec<u8>, RestError> {
        self.get_body(&self.depth_url, DEPTH_BODY_LIMIT).await
    }

    async fn get_body(&self, url: &str, body_limit: usize) -> Result<Vec<u8>, RestError> {
        let mut response = self.client.get(url).send().await?;
        if response.status() != StatusCode::OK {
            return Err(RestError::Status {
                status: response.status(),
                retry_after: retry_after(response.headers()),
            });
        }
        if response
            .content_length()
            .is_some_and(|length| length > body_limit as u64)
        {
            return Err(RestError::BodyLimit(body_limit));
        }
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            if chunk.len() > body_limit - body.len() {
                return Err(RestError::BodyLimit(body_limit));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }
}

pub(crate) fn parse_body(body: &[u8]) -> Result<Value, RestError> {
    Ok(parse_checked_json(std::str::from_utf8(body)?)?)
}

pub(crate) fn snapshot_times(payload: &Value) -> Result<(Option<u64>, Option<u64>), RestError> {
    let timestamp = |field: &'static str| match payload.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|millis| millis.checked_mul(NS_PER_MS))
            .map(Some)
            .ok_or(RestError::Timestamp(field)),
    };
    Ok((timestamp("E")?, timestamp("T")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spot_uses_market_data_only_host_and_filters_metadata_by_symbol() {
        let rest = BinanceRest::new(Source::BinanceSpot, "btcUsdt").unwrap();
        assert_eq!(
            rest.exchange_info_url,
            "https://data-api.binance.vision/api/v3/exchangeInfo?symbol=BTCUSDT"
        );
        assert_eq!(
            rest.depth_url,
            "https://data-api.binance.vision/api/v3/depth?symbol=BTCUSDT&limit=1000"
        );
    }

    #[test]
    fn perp_uses_usd_m_host_and_unfiltered_metadata() {
        let rest = BinanceRest::new(Source::BinancePerpBook, "BTCUSDT").unwrap();
        assert_eq!(
            rest.exchange_info_url,
            "https://fapi.binance.com/fapi/v1/exchangeInfo"
        );
        assert_eq!(
            rest.depth_url,
            "https://fapi.binance.com/fapi/v1/depth?symbol=BTCUSDT&limit=1000"
        );
    }

    #[test]
    fn rejects_non_book_sources() {
        for source in [Source::Paradex, Source::BinancePerpMarket] {
            assert!(matches!(
                BinanceRest::new(source, "BTCUSDT"),
                Err(RestError::Source)
            ));
        }
    }

    #[test]
    fn rejects_malformed_market_symbols() {
        for market in [
            "",
            "BTC/USDT",
            "BTC&limit=5",
            "BTC%55SDT",
            "BTC\nUSDT",
            "btcüsdt",
            &"X".repeat(65),
        ] {
            assert!(matches!(
                BinanceRest::new(Source::BinanceSpot, market),
                Err(RestError::Symbol)
            ));
        }
    }

    #[test]
    fn retries_throttling_after_longest_reported_delta() {
        let mut headers = HeaderMap::new();
        headers.append(RETRY_AFTER, "15".parse().unwrap());
        headers.append(RETRY_AFTER, "340000".parse().unwrap());
        let error = RestError::Status {
            status: StatusCode::TOO_MANY_REQUESTS,
            retry_after: retry_after(&headers),
        };
        assert_eq!(error.retry_delay(), Some(Duration::from_secs(340000)));
    }

    #[test]
    fn throttling_falls_back_when_retry_after_is_missing_or_malformed() {
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, "malformed".parse().unwrap());
        for (status, delay) in [
            (StatusCode::TOO_MANY_REQUESTS, RATE_LIMIT_FALLBACK),
            (StatusCode::IM_A_TEAPOT, IP_BAN_FALLBACK),
        ] {
            for headers in [&HeaderMap::new(), &headers] {
                let error = RestError::Status {
                    status,
                    retry_after: retry_after(headers),
                };
                assert_eq!(error.retry_delay(), Some(delay));
            }
        }
    }

    #[test]
    fn throttling_does_not_retry_immediately_or_overflow_into_a_short_delay() {
        for (header, seconds) in [("0", 1), ("99999999999999999999999", u64::MAX)] {
            let mut headers = HeaderMap::new();
            headers.insert(RETRY_AFTER, header.parse().unwrap());
            let error = RestError::Status {
                status: StatusCode::IM_A_TEAPOT,
                retry_after: retry_after(&headers),
            };
            assert_eq!(error.retry_delay(), Some(Duration::from_secs(seconds)));
        }
    }

    #[test]
    fn classifies_fixed_request_rejection_as_permanent() {
        for (status, permanent) in [
            (StatusCode::BAD_REQUEST, true),
            (StatusCode::FORBIDDEN, true),
            (StatusCode::NOT_FOUND, true),
            (StatusCode::UNAVAILABLE_FOR_LEGAL_REASONS, true),
            (StatusCode::SERVICE_UNAVAILABLE, false),
            (StatusCode::TOO_MANY_REQUESTS, false),
            (StatusCode::IM_A_TEAPOT, false),
        ] {
            let error = RestError::Status {
                status,
                retry_after: None,
            };
            assert_eq!(error.is_permanent(), permanent);
        }
    }
}
