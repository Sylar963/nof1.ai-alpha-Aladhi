//! Observed BTC moves around local news receipt. Never infer causality or execution P&L.
use crate::shadow_runtime::ShadowRecord;
use hedger_core::hedge_policy::BASE_ATOMS_PER_UNIT;
use serde_json::{Value, json};
use std::collections::VecDeque;

const MAX_AGE_MS: u64 = 5_000;
const RETENTION_MS: u64 = 172_800_000;

#[derive(Default)]
pub(crate) struct Windows {
    samples: VecDeque<Sample>,
    segment: u64,
}

struct Sample {
    at: u64,
    trade: u64,
    session: i64,
    price: f64,
    z: f64,
    move_bps: f64,
    level: String,
    level_price: f64,
    perp: Option<f64>,
    delta: Option<f64>,
    delta_until: u64,
    segment: u64,
}

impl Sample {
    fn from_record(record: &ShadowRecord) -> Option<Self> {
        let t = record.technical.as_ref()?;
        let ns = record.evidence.as_of_wall_ns?;
        let at = ns.div_ceil(1_000_000);
        if at.checked_sub(t.trade_ms)? > MAX_AGE_MS
            || at.checked_sub(t.received_ms)? > MAX_AGE_MS
            || ns.checked_sub(record.account_wall_ns)? > MAX_AGE_MS * 1_000_000
            || !(t.price > 0. && t.level_price > 0.)
            || ![t.price, t.level_price, t.speed_z, t.move_bps]
                .into_iter()
                .all(f64::is_finite)
        {
            return None;
        }
        Some(Self {
            at,
            trade: t.trade_ms,
            session: t.session,
            price: t.price,
            z: t.speed_z,
            move_bps: t.move_bps,
            level: t.level.clone(),
            level_price: t.level_price,
            perp: record
                .evidence
                .funding
                .position_base_nanos
                .map(|p| p as f64 / BASE_ATOMS_PER_UNIT as f64),
            delta: record.net_delta,
            delta_until: ns.saturating_add(record.net_delta_valid_for_ns.unwrap_or(0)) / 1_000_000,
            segment: 0,
        })
    }

    fn delta_at(&self, cutoff: u64) -> Option<f64> {
        self.delta.filter(|_| cutoff < self.delta_until)
    }

    fn snapshot(&self, cutoff: u64) -> Value {
        json!({"as_of_ms":self.at,"trade_ms":self.trade,"btc_usdt":self.price,
            "move_6m_bp":self.move_bps,"speed_z":self.z,
            "or_level":self.level,"level_usdt":self.level_price,
            "distance_bp":(self.price/self.level_price-1.)*10000.,
            "perp_btc":self.perp,"net_delta_btc":self.delta_at(cutoff)})
    }
}

impl Windows {
    pub(crate) fn interrupt(&mut self) {
        self.segment += 1;
    }

    pub(crate) fn record(&mut self, record: &ShadowRecord) {
        let Some(mut next) = Sample::from_record(record) else {
            self.interrupt();
            return;
        };
        if let Some(last) = self.samples.back() {
            if next.at < last.at {
                return;
            }
            if next.at - last.at > 15_000 {
                self.interrupt();
            }
        }
        next.segment = self.segment;
        while self.samples.len() >= 65536
            || self
                .samples
                .front()
                .is_some_and(|p| next.at - p.at > RETENTION_MS)
        {
            self.samples.pop_front();
        }
        self.samples.push_back(next);
    }

    fn at(&self, cutoff: u64) -> Option<&Sample> {
        let i = self.samples.partition_point(|s| s.at <= cutoff);
        let p = self.samples.get(i.checked_sub(1)?)?;
        (cutoff.checked_sub(p.trade)? <= MAX_AGE_MS).then_some(p)
    }

    fn window(&self, observed: u64, now: u64) -> Option<Value> {
        if observed > now || now - observed > RETENTION_MS {
            return None;
        }
        let before = self.at(observed)?;
        let follow = |cutoff: u64| -> Option<Value> {
            if cutoff > now {
                return None;
            }
            let after = self.at(cutoff)?;
            if after.trade <= observed
                || before.segment != after.segment
                || before.session != after.session
            {
                return None;
            }
            let bp = (after.price / before.price - 1.) * 10000.;
            let seconds = (after.trade - before.trade) as f64 / 1000.;
            let mut row = after.snapshot(cutoff);
            row["change_bp"] = json!(bp);
            row["velocity_bp_s"] = json!(bp / seconds);
            row["against_initial_perp"] = json!(before.perp.map(|p| p * bp < 0.));
            row["against_initial_delta"] = json!(before.delta_at(observed).map(|d| d * bp < 0.));
            Some(row)
        };
        let elapsed = now - observed;
        Some(json!({"arrival":before.snapshot(observed),
            "developing":if elapsed<60_000 && self.segment==before.segment {follow(now)}else{None},
            "after_15s":follow(observed.checked_add(15_000)?),
            "after_60s":follow(observed.checked_add(60_000)?)}))
    }

    pub(crate) fn join(&self, items: &[Value], now: u64) -> Value {
        items
            .iter()
            .filter_map(|item| {
                if item["backfill"] != false {
                    return None;
                }
                let observed = item["observed_ms"].as_u64()?;
                if observed.checked_sub(item["published_ms"].as_u64()?)? > 300_000
                    || observed.checked_sub(item["received_ms"].as_u64()?)? > 300_000
                {
                    return None;
                }
                Some((
                    item["cursor"].as_str()?.to_owned(),
                    self.window(observed, now)?,
                ))
            })
            .collect()
    }
}
