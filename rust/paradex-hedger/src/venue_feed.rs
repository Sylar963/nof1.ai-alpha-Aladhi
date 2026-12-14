//! Read-only comparisons. No account, execution or strategy state enters this feed.
use crate::public_transport::{PublicFeed, Receipt, TransportEvent, subscribe};
use hedger_core::Source;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::watch;

const FRESH_MS: u64 = 3_000;
const FRESH: Duration = Duration::from_millis(FRESH_MS);
const WINDOW: Duration = Duration::from_secs(10);
const MAX_SAMPLES: usize = 64;

pub(crate) fn tickers(list: &str) -> Result<Vec<String>, &'static str> {
    let mut symbols = vec!["BTC".to_owned()];
    for item in list.split(',') {
        let ticker = item.trim().to_ascii_uppercase();
        if ticker.is_empty()
            || ticker.len() > 16
            || !ticker.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return Err("Use comma-separated base tickers such as BTC,ETH,SOL,NVDA");
        }
        if !symbols.contains(&ticker) {
            symbols.push(ticker);
        }
        if symbols.len() > 12 {
            return Err("At most 12 venue tickers including BTC");
        }
    }
    Ok(symbols)
}

#[derive(Default, Clone)]
pub(crate) struct Watchlist(Vec<Market>);

#[derive(Clone)]
struct Market {
    ticker: String,
    source: Source,
    data: Arc<Mutex<Series>>,
}

#[derive(Default)]
struct Series {
    samples: VecDeque<Sample>,
    trade: Option<Print>,
    minutes: VecDeque<(u64, f64)>,
}

struct Print {
    at: Instant,
    price: f64,
    size: f64,
    event_ns: u64,
    side: &'static str,
}

struct Sample {
    at: Instant,
    event_ms: u64,
    price: f64,
}

fn positive(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse().ok())
        .filter(|p| p.is_finite() && *p > 0.)
}

impl Series {
    fn reset(&mut self) {
        self.samples.clear();
        self.trade = None;
    }

    fn apply(&mut self, source: Source, row: &Value, receipt: Receipt, at: Instant, chart: bool) {
        let p = &row["payload"];
        let wall = receipt.wall_ns / 1_000_000;
        if row["kind"] == "trade" {
            let Some(event_ns) = row["source_transaction_time_ns"].as_u64() else {
                return;
            };
            if (event_ns / 1_000_000).abs_diff(wall) > FRESH_MS
                || self.trade.as_ref().is_some_and(|t| event_ns < t.event_ns)
            {
                return;
            }
            let (price, size, side) = match source {
                Source::Paradex if matches!(p["trade_type"].as_str(), Some("FILL" | "RPI")) => (
                    &p["price"],
                    &p["size"],
                    match p["side"].as_str() {
                        Some("BUY") => "Buy",
                        Some("SELL") => "Sell",
                        _ => "Print",
                    },
                ),
                Source::BinancePerpMarket => (
                    &p["p"],
                    &p["q"],
                    if p["m"] == true { "Sell" } else { "Buy" },
                ),
                _ => return,
            };
            if let (Some(price), Some(size)) = (positive(price), positive(size)) {
                self.trade = Some(Print {
                    at,
                    price,
                    size,
                    event_ns,
                    side,
                });
            }
            return;
        }
        let (price, event) = match (source, row["kind"].as_str()) {
            (Source::Paradex, Some("index")) => (
                &p["underlying_price"],
                p["ts_us"].as_u64().map(|n| n / 1000),
            ),
            (Source::BinancePerpMarket, Some("funding")) => (&p["i"], p["E"].as_u64()),
            (Source::ThalexTestnet, Some("index")) => (
                &p["price"],
                positive(&p["timestamp"]).map(|v| (v * 1000.) as u64),
            ),
            _ => return,
        };
        let (Some(price), Some(event_ms)) = (positive(price), event) else {
            return;
        };
        if event_ms.abs_diff(wall) > FRESH_MS {
            return;
        }
        if let Some(last) = self.samples.back() {
            if event_ms <= last.event_ms {
                return;
            }
            if at.duration_since(last.at) > FRESH || event_ms - last.event_ms > FRESH_MS {
                self.samples.clear();
            }
        }
        self.samples.push_back(Sample {
            at,
            event_ms,
            price,
        });
        if self.samples.len() > MAX_SAMPLES {
            self.samples.pop_front();
        }
        if chart {
            let minute = wall / 60000 * 60;
            match self.minutes.back_mut() {
                Some((t, last)) if *t == minute => *last = price,
                Some((t, _)) if *t > minute => return,
                _ => self.minutes.push_back((minute, price)),
            }
            if self.minutes.len() > crate::chart_feed::HISTORY_MINUTES {
                self.minutes.pop_front();
            }
        }
    }

    fn view(&self, now: Instant) -> Value {
        let age = |at: Instant| now.saturating_duration_since(at);
        let mut data = json!({});
        if let Some(t) = &self.trade
            && age(t.at) <= WINDOW
        {
            data["trade"] =
                json!({"price":t.price,"size":t.size,"side":t.side,"age_ms":age(t.at).as_millis()});
        }
        let Some(last) = self.samples.back() else {
            return data;
        };
        data["age_ms"] = json!(age(last.at).as_millis());
        if age(last.at) > FRESH {
            return data;
        }
        data["index"] = json!(last.price);
        // All venues use the last observation available at the same local cutoff.
        let Some(base) = self.samples.iter().rev().find(|s| age(s.at) >= WINDOW) else {
            return data;
        };
        if age(base.at) > WINDOW + FRESH {
            return data;
        }
        let change = |price: f64| (price - base.price) / base.price * 10000.;
        data["move_bp"] = json!(change(last.price));
        for s in self.samples.iter().filter(|s| s.at > base.at) {
            let delta = change(s.price);
            let key = if delta >= 1. {
                "up_ms"
            } else if delta <= -1. {
                "down_ms"
            } else {
                continue;
            };
            if data.get(key).is_none() {
                data[key] = json!(WINDOW.saturating_sub(age(s.at)).as_millis());
            }
        }
        data
    }
}

impl Market {
    async fn run(self, epoch: Instant, stop: watch::Receiver<bool>) {
        let Ok(feed) = PublicFeed::comparison(self.source, &self.ticker) else {
            return;
        };
        let (mut events, reader) = subscribe(feed, epoch, stop, None);
        let chart = self.ticker == "BTC" && self.source == Source::Paradex;
        while let Some(event) = events.recv().await {
            let mut data = self
                .data
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match event {
                TransportEvent::Frame { row, receipt, .. } => data.apply(
                    self.source,
                    &row,
                    receipt,
                    epoch + Duration::from_nanos(receipt.monotonic_ns),
                    chart,
                ),
                TransportEvent::Gap { .. } | TransportEvent::SessionStarted { .. } => data.reset(),
            }
        }
        let _ = reader.await;
    }
}

impl Watchlist {
    pub(crate) fn start(
        tickers: &[String],
        stop: watch::Receiver<bool>,
        workers: &mut Vec<tokio::task::JoinHandle<()>>,
    ) -> Self {
        let epoch = Instant::now();
        let mut markets = Vec::new();
        for ticker in tickers {
            for source in [
                Source::BinancePerpMarket,
                Source::Paradex,
                Source::ThalexTestnet,
            ] {
                if source == Source::ThalexTestnet && !matches!(ticker.as_str(), "BTC" | "ETH") {
                    continue;
                }
                let market = Market {
                    source,
                    ticker: ticker.clone(),
                    data: Default::default(),
                };
                workers.push(tokio::spawn(market.clone().run(epoch, stop.clone())));
                markets.push(market);
            }
        }
        Self(markets)
    }

    pub(crate) fn attach(&self, data: &mut Value) {
        let now = Instant::now();
        let step = data["timeframe"].as_u64().unwrap_or(1).max(1) * 60;
        let mut venues = json!({});
        for market in &self.0 {
            let key = match market.source {
                Source::BinancePerpMarket => "binance",
                Source::Paradex => "paradex",
                Source::ThalexTestnet => "thalex",
                _ => continue,
            };
            let series = market
                .data
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            venues[&market.ticker][key] = series.view(now);
            if !series.minutes.is_empty()
                && let Some(bars) = data["bars"].as_array_mut()
            {
                // Walk backwards so tail refreshes only visit the last two bars.
                let mut minutes = series.minutes.iter().rev().peekable();
                for bar in bars.iter_mut().rev() {
                    let Some(start) = bar["time"].as_u64() else {
                        continue;
                    };
                    while minutes.next_if(|(t, _)| *t >= start + step).is_some() {}
                    let Some(&&(minute, price)) = minutes.peek() else {
                        break;
                    };
                    if minute >= start {
                        bar["paradex"] = json!(price);
                    }
                }
            }
        }
        data["venues"] = venues;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt(ms: u64) -> Receipt {
        Receipt {
            wall_ns: ms * 1_000_000,
            monotonic_ns: ms * 1_000_000,
        }
    }

    #[test]
    fn watchlist_is_bounded_and_preserves_btc() {
        assert_eq!(tickers("eth, NVDA,ETH").unwrap(), ["BTC", "ETH", "NVDA"]);
        for invalid in [
            "BTC-USD-PERP",
            "SOL?",
            "BTC,,ETH",
            "A,B,C,D,E,F,G,H,I,J,K,L",
        ] {
            assert!(tickers(invalid).is_err());
        }
        assert!(PublicFeed::comparison(Source::ThalexTestnet, "SOL").is_err());
    }

    #[test]
    fn first_crossing_uses_local_time_and_expires_after_gaps() {
        let mut series = Series::default();
        let start = Instant::now();
        for i in 0..=10 {
            let price = match i {
                2 | 4 => 10002,
                6 => 9998,
                _ => 10000,
            };
            let row = json!({"kind":"index","payload":{"ts_us":(i+1)*1000000,"underlying_price":price.to_string()}});
            series.apply(
                Source::Paradex,
                &row,
                receipt((i + 1) * 1000),
                start + Duration::from_secs(i),
                true,
            );
        }
        let now = start + WINDOW;
        let view = series.view(now);
        assert_eq!(view["up_ms"], 2000);
        assert_eq!(view["down_ms"], 6000);
        assert_eq!(view["move_bp"], 0.);
        assert!(series.view(now + Duration::from_secs(4))["index"].is_null());
        series.reset();
        assert!(series.view(now)["up_ms"].is_null());
        assert_eq!(series.minutes.len(), 1);
    }

    #[test]
    fn trade_is_independent_from_index_and_cannot_revive_it() {
        let now = Instant::now();
        let mut series = Series::default();
        let row = json!({"kind":"trade","source_transaction_time_ns":1000000000,"payload":{"trade_type":"FILL","side":"SELL","price":"201.1","size":"2"}});
        series.apply(Source::Paradex, &row, receipt(1000), now, true);
        let transfer = json!({"kind":"trade","source_transaction_time_ns":1100000000,"payload":{"trade_type":"UNWIND_TRANSFER","side":"BUY","price":"201.2","size":"1"}});
        series.apply(Source::Paradex, &transfer, receipt(1100), now, true);
        let view = series.view(now);
        assert_eq!(view["trade"]["side"], "Sell");
        assert!(view["index"].is_null());
        assert!(series.minutes.is_empty());
        assert!(series.view(now + Duration::from_secs(11))["trade"].is_null());
    }

    #[test]
    fn binance_index_ignores_mark_and_rejects_out_of_order_updates() {
        let at = Instant::now();
        let mut series = Series::default();
        for (ms, index) in [(2000, "100"), (1000, "101"), (3000, "0"), (4000, "NaN")] {
            let row = json!({"kind":"funding","payload":{"i":index,"p":"123","E":ms}});
            series.apply(Source::BinancePerpMarket, &row, receipt(ms), at, false);
        }
        assert_eq!(series.view(at)["index"], 100.);
        assert_eq!(series.samples.len(), 1);
    }

    #[test]
    fn overlay_uses_last_sample_in_bucket_without_forward_filling() {
        let market = Market {
            ticker: "BTC".into(),
            source: Source::Paradex,
            data: Default::default(),
        };
        market
            .data
            .lock()
            .unwrap()
            .minutes
            .extend([(0, 100.), (60, 101.), (360, 102.)]);
        let mut data = json!({"timeframe":3,"bars":[{"time":0},{"time":180},{"time":360}]});
        Watchlist(vec![market]).attach(&mut data);
        assert_eq!(
            data["bars"],
            json!([{"time":0,"paradex":101.},{"time":180},{"time":360,"paradex":102.}])
        );
    }
}
