//! Display-only sampling of durable account snapshots. Never feeds the trading policy.
use crate::{
    chart_feed::{Feed, Minute},
    shadow_runtime::{ExitLevels, ShadowRecord, ShadowState},
};
use hedger_core::{
    hedge_policy::{BASE_ATOMS_PER_UNIT, BOT_CAP, DEFENSIVE_BAND, QUOTE_ATOMS_PER_UNIT},
    portfolio::AccountKey,
    shadow_exit::{ShadowAssessment, ShadowReason, ShadowStatus},
    technical_exit::{ExitKind, RehedgeAlert},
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
    windows: crate::news_window::Windows,
    decisions: VecDeque<Decision>,
    has_active_decision: bool,
    pending: Option<&'static str>,
}

#[derive(Clone, Serialize)]
struct AskDepth {
    levels: usize,
    outright_btc: f64,
    displayed_btc: Option<f64>,
}

#[derive(Clone, Serialize)]
struct Decision {
    #[serde(skip)]
    episode: u64,
    revision: u64,
    time_ms: u64,
    status: ShadowStatus,
    kind: Option<ExitKind>,
    rehedge: Option<RehedgeAlert>,
    post_delta: Option<f64>,
    speed_z: Option<f64>,
    level: Option<String>,
    level_price: Option<f64>,
    signal_price: Option<f64>,
    mark_price: Option<f64>,
    reasons: Vec<ShadowReason>,
    marked_usd: Option<f64>,
    net_usd: Option<f64>,
    target_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth: Option<AskDepth>,
    clip_btc: f64,
    clip_price: Option<f64>,
    clip_pnl: Option<f64>,
}

impl Decision {
    fn observed(a: &ShadowAssessment, record: &ShadowRecord) -> Option<Self> {
        let market = record.technical.as_ref();
        let base = |n| n as f64 / BASE_ATOMS_PER_UNIT as f64;
        let depth = record
            .evidence
            .book
            .as_ref()
            .ok()
            .filter(|_| a.reasons.contains(&ShadowReason::InsufficientClipDepth))
            .and_then(|book| {
                Some(AskDepth {
                    levels: book.asks.len(),
                    outright_btc: base(book.outright_ask_nanos()?),
                    displayed_btc: book.displayed_ask_nanos.map(base),
                })
            });
        Some(Self {
            episode: a.episode_id?,
            revision: a.revision,
            time_ms: a.as_of_wall_ns.div_ceil(1_000_000),
            status: a.status,
            rehedge: a.rehedge,
            kind: a.proposal.map(|p| p.kind),
            post_delta: a.clip.and_then(|c| c.post_cover_net_delta),
            speed_z: market.map(|m| m.speed_z),
            level: market.map(|m| m.level.clone()),
            level_price: market.map(|m| m.level_price),
            signal_price: market.map(|m| m.price),
            mark_price: usd(record.mark_price_quote),
            reasons: a.reasons.clone(),
            marked_usd: usd(a.net_pnl_quote),
            net_usd: usd(a.net_liquidation_quote),
            target_usd: usd(a.recovery_target_quote),
            depth,
            clip_btc: base(a.clip_base),
            clip_price: usd(a.clip.map(|c| c.average_price_quote)),
            clip_pnl: usd(a.clip.and_then(|c| c.pnl_after_taker_fee_quote)),
        })
    }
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
    #[serde(skip_serializing_if = "Option::is_none")]
    mark_time_ms: Option<u64>,
    entry: Option<f64>,
    margin: Option<f64>,
    hedge: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exit_levels: Option<ExitLevels>,
}

fn usd(micros: Option<i64>) -> Option<f64> {
    micros.map(|v| v as f64 / QUOTE_ATOMS_PER_UNIT as f64)
}

impl History {
    pub(crate) fn interruption(&self, reason: &str) {
        if let Ok(mut series) = self.0.lock() {
            series.windows.interrupt();
            series.pending.get_or_insert(match reason {
                "observer_restart" => "restart",
                "connection_interrupted" => "connection",
                _ => "interruption",
            });
        }
    }

    pub(crate) fn record(
        &self,
        account: &AccountKey,
        record: &ShadowRecord,
        hedge: Option<i64>,
        shadow: &ShadowState,
    ) {
        let equity = usd(record.margin_equity_quote);
        let point = Point {
            gap: None,
            time: (record.account_wall_ns / 1_000_000_000) as i64,
            equity,
            delta: record.net_delta,
            index: usd(record.evidence.fee_basis_price_quote),
            mark: usd(record.mark_price_quote),
            mark_time_ms: record.mark_time_ms,
            entry: usd(record.average_entry_price_quote),
            margin: usd(record.required_margin_quote)
                .zip(equity)
                .filter(|(_, e)| *e > 0.0)
                .map(|(r, e)| r / e * 100.0),
            hedge: usd(hedge),
            exit_levels: shadow.exit_levels(),
        };
        if let Ok(mut series) = self.0.lock() {
            if series.account.as_ref().is_some_and(|key| key != account)
                || series.points.back().is_some_and(|p| p.time > point.time)
            {
                return;
            }
            // A crossing can disappear before the next ten-second sample.
            let decision = shadow
                .assessment()
                .and_then(|a| Decision::observed(a, record));
            series.windows.record(record);
            series.record_decision(decision, point.time);
            series.push(account, point);
        }
    }

    pub(crate) fn headline_windows(
        &self,
        account: Option<&AccountKey>,
        items: &Value,
        now: u64,
    ) -> Value {
        let Some(items) = items.as_array().filter(|items| !items.is_empty()) else {
            return Value::Null;
        };
        let Ok(series) = self.0.lock() else {
            return Value::Null;
        };
        if account.is_none() || series.account.as_ref() != account {
            return Value::Null;
        }
        series.windows.join(items, now)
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

    fn decisions(&self, account: Option<&AccountKey>, since: i64) -> Vec<Decision> {
        let Ok(series) = self.0.lock() else {
            return vec![];
        };
        if account.is_none() || series.account.as_ref() != account {
            return vec![];
        }
        let ms = (since.max(0) as u64).saturating_mul(1000);
        series
            .decisions
            .iter()
            .filter(|d| d.time_ms >= ms)
            .cloned()
            .collect()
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
        if !demo {
            data["decisions"] = json!(self.decisions(account, from));
        }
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
    fn record_decision(&mut self, decision: Option<Decision>, time: i64) {
        let cutoff = (time.saturating_sub(172_800).max(0) as u64).saturating_mul(1000);
        while self.decisions.front().is_some_and(|d| d.time_ms < cutoff) {
            self.decisions.pop_front();
        }
        let Some(next) = decision else {
            self.has_active_decision = false;
            return;
        };
        if self.has_active_decision
            && self.pending.is_none()
            && self.points.back().is_none_or(|p| time - p.time <= 75)
            && self.decisions.back().is_some_and(|prev| {
                prev.episode == next.episode
                    && prev.rehedge == next.rehedge
                    && prev.kind == next.kind
                    && prev.clip_btc == next.clip_btc
                    && prev.status == next.status
                    && prev.reasons == next.reasons
            })
        {
            return;
        }
        self.has_active_decision = true;
        if self.decisions.len() == 4096 {
            self.decisions.pop_front();
        }
        self.decisions.push_back(next);
    }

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
    for n in (0..crate::chart_feed::HISTORY_MINUTES as i64).rev() {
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
                mark_time_ms: None,
                index: Some(b.close - 8.),
                entry: None,
                margin: Some(18. + (t / 126.).sin()),
                hedge: None,
                exit_levels: None,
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
    fn decisions_keep_crossings_in_one_bucket_and_scope_to_account() {
        let history = History::default();
        let key = account("one");
        let decision = |revision, status, reasons| Decision {
            episode: 1,
            revision,
            time_ms: 100_000 + revision,
            status,
            kind: None,
            rehedge: None,
            post_delta: None,
            speed_z: None,
            level: None,
            level_price: None,
            signal_price: None,
            mark_price: None,
            reasons,
            marked_usd: None,
            net_usd: None,
            target_usd: None,
            depth: None,
            clip_btc: 0.01,
            clip_price: None,
            clip_pnl: None,
        };
        {
            let mut s = history.0.lock().unwrap();
            s.account = Some(key.clone());
            for (rev, status) in [
                (1, ShadowStatus::BelowTarget),
                (2, ShadowStatus::BelowTarget),
                (3, ShadowStatus::Proposed),
                (4, ShadowStatus::AlreadyProposed),
            ] {
                s.record_decision(Some(decision(rev, status, vec![])), 100);
            }
            for (rev, reason) in [(5, ShadowReason::StaleBook), (6, ShadowReason::InvalidBook)] {
                s.record_decision(
                    Some(decision(rev, ShadowStatus::Blocked, vec![reason])),
                    100,
                );
            }
        }
        let rows = history.decisions(Some(&key), 100);
        assert_eq!(
            rows.iter().map(|d| d.revision).collect::<Vec<_>>(),
            [1, 3, 4, 5, 6]
        );
        assert_eq!(json!(rows[1])["status"], "proposed");
        assert!(history.decisions(None, 0).is_empty());
        assert!(history.decisions(Some(&account("two")), 0).is_empty());
        assert!(history.decisions(Some(&key), 101).is_empty());
        history.0.lock().unwrap().record_decision(None, 173_000);
        assert!(history.decisions(Some(&key), 0).is_empty());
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
            mark_time_ms: None,
            entry: None,
            margin: None,
            hedge: None,
            exit_levels: None,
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
