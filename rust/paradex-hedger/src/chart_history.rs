//! Display-only sampling of durable account snapshots. Never feeds the trading policy.
use crate::{
    chart_feed::{Feed, Minute},
    shadow_runtime::ShadowRecord,
};
use hedger_core::{
    hedge_policy::{BASE_ATOMS_PER_UNIT, BOT_CAP, DEFENSIVE_BAND, QUOTE_ATOMS_PER_UNIT},
    portfolio::AccountKey,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

#[derive(Default, Clone)]
pub(crate) struct History(Arc<Mutex<Series>>);

#[derive(Default)]
struct Series {
    account: Option<AccountKey>,
    points: VecDeque<Point>,
    pending: Option<&'static str>,
}

#[derive(Clone, Copy, Serialize)]
struct Gap {
    from: i64,
    to: i64,
    reason: &'static str,
}

#[derive(Clone, Copy, Serialize)]
struct Point {
    time: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    gap: Option<Gap>,
    equity: Option<f64>,
    delta: Option<f64>,
    index: Option<f64>,
    mark: Option<f64>,
    entry: Option<f64>,
    margin: Option<f64>,
    hedge: Option<f64>,
}

fn usd(micros: Option<i64>) -> Option<f64> {
    micros.map(|v| v as f64 / QUOTE_ATOMS_PER_UNIT as f64)
}

impl History {
    pub(crate) fn interruption(&self, reason: &str) {
        if let Ok(mut series) = self.0.lock() {
            series.pending.get_or_insert(match reason {
                "observer_restart" => "restart",
                "connection_interrupted" => "connection",
                _ => "interruption",
            });
        }
    }

    pub(crate) fn record(&self, account: &AccountKey, record: &ShadowRecord, hedge: Option<i64>) {
        let equity = usd(record.margin_equity_quote);
        let point = Point {
            gap: None,
            time: (record.account_wall_ns / 1_000_000_000) as i64,
            equity,
            delta: record.net_delta,
            index: usd(record.evidence.fee_basis_price_quote),
            mark: usd(record.mark_price_quote),
            entry: usd(record.average_entry_price_quote),
            margin: usd(record.required_margin_quote)
                .zip(equity)
                .filter(|(_, e)| *e > 0.0)
                .map(|(r, e)| r / e * 100.0),
            hedge: usd(hedge),
        };
        if let Ok(mut series) = self.0.lock() {
            series.push(account, point);
        }
    }

    fn samples(&self, account: Option<&AccountKey>, since: i64) -> Vec<Point> {
        let Ok(series) = self.0.lock() else {
            return vec![];
        };
        if account.is_none() || series.account.as_ref() != account {
            return vec![];
        }
        let from = series.points.partition_point(|p| p.time < since);
        series.points.range(from..).copied().collect()
    }

    pub(crate) fn chart(
        &self,
        feed: &Feed,
        account: Option<&AccountKey>,
        tf: i64,
        since: i64,
        now: i64,
        demo: bool,
    ) -> Value {
        let mut data = crate::chart_stats::calculate(&feed.spot, &feed.perp, tf, now);
        let from = since.saturating_sub(15);
        let samples = if demo {
            demo_history(&feed.perp, from)
        } else {
            self.samples(account, from)
        };
        data["history"] = json!(samples);
        data["timeframe"] = json!(tf);
        data["now"] = json!(now);
        data["demo"] = json!(demo);
        data["short_threshold"] = json!(BOT_CAP as f64 / BASE_ATOMS_PER_UNIT as f64);
        data["delta_band"] = json!(DEFENSIVE_BAND as f64 / BASE_ATOMS_PER_UNIT as f64);
        for (market, bars, received, streaming) in [
            (
                "spot",
                &feed.spot,
                feed.spot_updated,
                feed.spot_stream.fresh(),
            ),
            (
                "perp",
                &feed.perp,
                feed.perp_updated,
                feed.perp_stream.fresh(),
            ),
        ] {
            let recent = bars
                .last()
                .is_some_and(|b| (0..120).contains(&(now - b.time)));
            let rest = received.is_some_and(|at| at.elapsed().as_secs() < 20);
            data[format!("{market}_stream")] = json!(streaming && recent);
            data[format!("{market}_live")] = json!(demo || (recent && (streaming || rest)));
        }
        data
    }
}

impl Series {
    fn push(&mut self, account: &AccountKey, point: Point) {
        if self.account.get_or_insert_with(|| account.clone()) != account {
            return;
        }
        let mut point = point;
        if let Some(from) = self.points.back().map(|p| p.time) {
            if point.time < from {
                return;
            }
            if let Some(reason) = self
                .pending
                .take()
                .or_else(|| (point.time - from > 75).then_some("missing"))
            {
                point.gap = Some(Gap {
                    from,
                    to: point.time,
                    reason,
                });
            }
        } else {
            self.pending = None;
        }
        if let Some(last) = self.points.back_mut()
            && point.time / 10 == last.time / 10
        {
            // Updating a bucket must not erase the original resumption time.
            point.gap = point.gap.or(last.gap);
            *last = point;
            return;
        }
        // Retain at most two days of ten-second observations, including explicit gaps.
        while self
            .points
            .front()
            .is_some_and(|first| point.time - first.time >= 172_800)
        {
            self.points.pop_front();
        }
        self.points.push_back(point);
    }
}

// Demo is isolated from both network adapters and the real account journal.
pub(crate) fn demo_feed(now: i64) -> Feed {
    let mut feed = Feed::default();
    let mut seed = 405u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(seed) / f64::from(u32::MAX) - 0.5
    };
    let mut price: f64 = 75000.;
    for n in (0..2400).rev() {
        let t = n as f64;
        let time = now / 60 * 60 - n * 60;
        let open = price;
        price += random() * 57.0 + (t / 37.).sin() * 3.5 + (75000. - price) * 0.008;
        let high = open.max(price) + random().abs() * 32.;
        let low = open.min(price) - random().abs() * 32.;
        let gap = 16. + (t / 66.).sin() * 24. + random() * 6.;
        feed.perp.push(Minute {
            time,
            open,
            close: price,
            high,
            low,
        });
        feed.spot.push(Minute {
            time,
            open: open - gap,
            close: price - gap,
            high: high - gap,
            low: low - gap,
        });
    }
    feed
}

fn demo_history(bars: &[Minute], from: i64) -> Vec<Point> {
    bars.iter()
        .rev()
        .enumerate()
        .filter(|(_, b)| b.time >= from)
        .map(|(i, b)| {
            let t = i as f64;
            Point {
                gap: None,
                time: b.time,
                equity: Some(125430. + (b.close - bars.last().unwrap().close) * 0.4 - t * 0.13),
                delta: Some(
                    0.25 + (t / 80.).sin() * 0.08 + (b.close - bars.last().unwrap().close) * 0.0002,
                ),
                mark: Some(b.close + 7.),
                index: Some(b.close - 8.),
                entry: None,
                margin: Some(18. + (t / 126.).sin()),
                hedge: None,
            }
        })
        .rev()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn account(id: &str) -> AccountKey {
        AccountKey {
            venue: "thalex-testnet".into(),
            account: id.into(),
        }
    }
    #[test]
    fn samples_require_same_account_and_last_observation_in_bucket_wins() {
        let history = History::default();
        let a = account("one");
        let other = account("two");
        let point = |time| Point {
            time,
            gap: None,
            equity: Some(time as f64),
            delta: None,
            index: None,
            mark: None,
            entry: None,
            margin: None,
            hedge: None,
        };
        {
            let mut s = history.0.lock().unwrap();
            for t in [11, 19, 17, 22] {
                s.push(&a, point(t));
            }
            s.push(&other, point(35));
        }
        assert!(history.samples(None, 0).is_empty());
        assert!(history.samples(Some(&other), 0).is_empty());
        let points = history.samples(Some(&a), 0);
        assert_eq!((points.len(), points[0].time, points[1].time), (2, 19, 22));
        assert_eq!(history.samples(Some(&a), 20).len(), 1);
        history.interruption("connection_interrupted");
        for t in [31, 38] {
            history.0.lock().unwrap().push(&a, point(t));
        }
        let resumed = history.samples(Some(&a), 30)[0];
        let gap = resumed.gap.unwrap();
        assert_eq!(
            (gap.reason, gap.from, gap.to, resumed.time),
            ("connection", 22, 31, 38)
        );
        history.0.lock().unwrap().push(&a, point(200_000));
        assert_eq!(history.samples(Some(&a), 0).len(), 1);
    }
}
