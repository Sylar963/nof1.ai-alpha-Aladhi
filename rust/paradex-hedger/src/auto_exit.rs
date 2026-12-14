//! Recorder-only authority for a single profitable testnet reduction.
//! The browser can arm a session but never supplies order terms.
use crate::control_commands::ManualOrder;
use crate::thalex_profit::atoms;
use hedger_core::portfolio::AccountKey;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(crate) type Source = Arc<dyn Fn() -> Option<(AccountKey, Value)> + Send + Sync>;
const WINDOW: Duration = Duration::from_secs(3);

fn now_ns() -> Option<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos()
        .try_into()
        .ok()
}

#[derive(Clone, PartialEq)]
struct Signal {
    account: AccountKey,
    id: String,
    kind: String,
    time: u64,
    position: i64,
    amount: i64,
    max_ask: i64,
    profit: i64,
}

impl Signal {
    // This is the recorder's internal projection, never an HTTP request body.
    fn read(account: AccountKey, view: &Value) -> Result<Self, &'static str> {
        let hedge = &view["hedge"];
        let shadow = &hedge["shadow_exit"];
        let proposal = &shadow["proposal"];
        let clip = &shadow["clip"];
        if account.venue != "thalex-testnet"
            || hedge["journal_status"] != "durable"
            || hedge["reconciled"] != true
            || hedge["valuation_fresh"] != true
            || hedge["history_continuous"] != true
            || shadow["stale"] != false
            || shadow["status"] != "proposed"
            || proposal["reduce_only"] != true
            || proposal["side"] != "buy"
            || shadow["fee_bound_verified"] != true
            || shadow["history_reconciled"] != true
        {
            return Err("Waiting for fresh reconciled testnet evidence.");
        }
        let kind = match proposal["kind"].as_str() {
            Some("gamma_scalp") => "gamma_scalp",
            Some("recovery") => "recovery",
            _ => return Err("Defense and review remain advisory."),
        };
        for (id, reason) in [
            ("fill_sync", "Fill reconciliation is pending."),
            (
                "operator_limits",
                "Check operator limits before automatic exits.",
            ),
            ("post_margin", "Projected margin unavailable or over limit."),
            ("close_cost", "Close costs or funding unverified."),
        ] {
            if !view["readiness"]
                .as_array()
                .is_some_and(|rows| rows.iter().any(|r| r["id"] == id && r["status"] == "pass"))
            {
                return Err(reason);
            }
        }
        let invalid = "Missing or inconsistent exit evidence.";
        let position = atoms(&hedge["inventory"], 9).ok_or(invalid)?;
        let amount = atoms(&proposal["quantity"], 9).ok_or(invalid)?;
        let profit = atoms(&clip["incremental_pnl"], 6).ok_or(invalid)?;
        // Require even the worst newly swept ask to be no higher than the
        // profitable simulated average or the margin scenario price.
        let max_ask = atoms(&clip["average_price"], 6)
            .ok_or(invalid)?
            .min(atoms(&shadow["margin"]["limit_price"], 6).ok_or(invalid)?);
        if !ManualOrder::AutoCover(amount).allowed_at(position)
            || (kind == "recovery" && amount != ManualOrder::Cover.amount())
            || amount
                != ManualOrder::Cover
                    .amount()
                    .min(position.checked_neg().ok_or(invalid)?)
            || atoms(&clip["quantity"], 9) != Some(amount)
            || atoms(&clip["remaining_inventory"], 9) != Some(position + amount)
            || profit <= 0
            || max_ask <= 0
            || clip["impact_bps"].as_u64().is_none_or(|v| v > 22)
        {
            return Err(invalid);
        }
        Ok(Self {
            account,
            id: proposal["id"].as_str().ok_or(invalid)?.to_owned(),
            kind: kind.into(),
            time: shadow["as_of_wall_ns"].as_u64().ok_or(invalid)?,
            position,
            amount,
            max_ask,
            profit,
        })
    }
}

pub(crate) struct Guard {
    signal: Signal,
    enabled: Arc<AtomicBool>,
    expires: Instant,
    source: Option<Source>,
}
impl Guard {
    pub(crate) fn remaining(&self) -> Duration {
        self.expires.saturating_duration_since(Instant::now())
    }
    pub(crate) fn valid(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
            && self.source.as_ref().is_none_or(|source| {
                source().is_some_and(|(account, view)| {
                    Signal::read(account, &view).as_ref() == Ok(&self.signal)
                })
            })
            && now_ns()
                .and_then(|now| now.checked_sub(self.signal.time))
                .is_some_and(|age| Duration::from_nanos(age) < WINDOW)
            && !self.remaining().is_zero()
            && self.enabled.load(Ordering::Acquire)
    }
    pub(crate) fn check(
        &self,
        account: &AccountKey,
        position: i64,
        amount: i64,
        worst_ask: i64,
    ) -> bool {
        *account == self.signal.account
            && position == self.signal.position
            && amount == self.signal.amount
            && worst_ask > 0
            && worst_ask <= self.signal.max_ask
            && self.valid()
    }
    pub(crate) fn metadata(&self) -> Value {
        json!({"signal": self.signal.id,"kind":self.signal.kind,"observed_wall_ns":self.signal.time,
            "max_preflight_ask_micros":self.signal.max_ask,"estimated_profit_micros":self.signal.profit})
    }
    pub(crate) fn order(&self) -> ManualOrder {
        ManualOrder::AutoCover(self.signal.amount)
    }
    pub(crate) fn request_id(&self) -> String {
        let material = format!(
            "{}:{}:{}",
            self.signal.account.account, self.signal.id, self.signal.time
        );
        let hash = ring::digest::digest(&ring::digest::SHA256, material.as_bytes());
        format!(
            "{:032x}",
            u128::from_be_bytes(hash.as_ref()[..16].try_into().unwrap())
        )
    }
    #[cfg(test)]
    pub(crate) fn fixture(position: i64, amount: i64, max_ask: i64) -> Self {
        Self {
            signal: Signal {
                account: AccountKey {
                    venue: "thalex-testnet".into(),
                    account: "A123".into(),
                },
                id: "1:2".into(),
                kind: "gamma_scalp".into(),
                time: now_ns().unwrap(),
                position,
                amount,
                max_ask,
                profit: 100_000,
            },
            enabled: Arc::new(AtomicBool::new(true)),
            expires: Instant::now() + WINDOW,
            source: None,
        }
    }
    #[cfg(test)]
    pub(crate) fn cancel(&self) {
        self.enabled.store(false, Ordering::Release);
    }
}

#[derive(Default)]
pub(crate) struct Session {
    armed: Option<Arc<AtomicBool>>,
    watermark: u64,
    attempts: u64,
    filled: i64,
    estimated_profit: f64,
    last: String,
}
impl Session {
    pub(crate) fn view(&self, available: bool) -> Value {
        json!({"armed":self.armed.is_some(),"available":available,"attempts":self.attempts,
            "filled_btc":self.filled as f64/1e9,"estimated_pnl_usd":self.estimated_profit,"last":self.last})
    }
    pub(crate) fn arm(&mut self) -> bool {
        let Some(now) = now_ns() else {
            return false;
        };
        if self.armed.is_none() {
            self.watermark = self.watermark.max(now);
            self.armed = Some(Arc::new(AtomicBool::new(true)));
            self.last = "Armed for new profitable Scalp and Recovery exits.".into();
        }
        true
    }
    pub(crate) fn stop(&mut self) {
        if let Some(token) = self.armed.take() {
            token.store(false, Ordering::Release);
            self.last = "Disarmed. Submitted orders still reconcile.".into();
        }
    }
    pub(crate) fn consider(
        &mut self,
        source: Source,
        observation: (AccountKey, Value),
    ) -> Option<Guard> {
        let enabled = self.armed.clone()?;
        let (account, view) = observation;
        let time = view["hedge"]["shadow_exit"]["as_of_wall_ns"].as_u64()?;
        let age = Duration::from_nanos(now_ns()?.checked_sub(time)?);
        if time <= self.watermark || age >= WINDOW {
            return None;
        }
        self.watermark = time;
        let signal = match Signal::read(account, &view) {
            Ok(s) => s,
            Err(reason) => {
                self.last = reason.into();
                return None;
            }
        };
        self.attempts += 1;
        self.last = format!("{} preflight in progress.", signal.kind);
        Some(Guard {
            signal,
            enabled,
            expires: Instant::now() + (WINDOW - age),
            source: Some(source),
        })
    }
    pub(crate) fn finish(
        &mut self,
        guard: &Guard,
        reply: &crate::control_execution::ExecutionReply,
    ) {
        if reply.status == "reconciled" {
            self.filled += reply.filled;
            self.estimated_profit +=
                guard.signal.profit as f64 / 1e6 * reply.filled as f64 / guard.signal.amount as f64;
        }
        if matches!(reply.status.as_str(), "unknown" | "failed" | "rejected") {
            self.stop();
        }
        self.last = format!("{} · {}", guard.signal.kind, reply.message);
    }
}

#[cfg(test)]
pub(crate) fn fixture_view() -> (AccountKey, Value) {
    let account = AccountKey {
        venue: "thalex-testnet".into(),
        account: "A123".into(),
    };
    let readiness = ["operator_limits", "close_cost", "post_margin", "fill_sync"]
        .map(|id| json!({"id":id,"status":"pass"}));
    (
        account,
        json!({"readiness":readiness,"hedge":{"inventory":-0.0068,"history_continuous":true,
        "journal_status":"durable","reconciled":true,"valuation_fresh":true,
        "shadow_exit":{"history_reconciled":true,"as_of_wall_ns":now_ns().unwrap(),"fee_bound_verified":true,
        "status":"proposed","stale":false,"margin":{"limit_price":50100},
        "proposal":{"kind":"gamma_scalp","quantity":0.0068,"id":"12:42","side":"buy","reduce_only":true},
        "clip":{"quantity":0.0068,"average_price":50000,"remaining_inventory":0.0,"impact_bps":1,"incremental_pnl":1.2}}}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_profitable_sized_scalp_or_recovery_with_all_readiness_checks() {
        let (key, view) = fixture_view();
        let read = |v: &Value| Signal::read(key.clone(), v);
        assert_eq!(read(&view).unwrap().amount, 6_800_000);
        for (path, value) in [
            ("/hedge/shadow_exit/proposal/kind", json!("defensive")),
            ("/hedge/shadow_exit/proposal/kind", json!("recovery")),
            ("/hedge/shadow_exit/proposal/side", json!("sell")),
            ("/hedge/shadow_exit/proposal/reduce_only", json!(false)),
            ("/hedge/shadow_exit/proposal/quantity", json!(0.011)),
            ("/hedge/shadow_exit/clip/incremental_pnl", json!(0)),
            ("/hedge/shadow_exit/clip/impact_bps", json!(23)),
            ("/hedge/shadow_exit/stale", json!(true)),
            ("/hedge/shadow_exit/history_reconciled", json!(false)),
            ("/hedge/valuation_fresh", json!(false)),
            ("/hedge/inventory", json!(0)),
        ] {
            let mut v = view.clone();
            *v.pointer_mut(path).unwrap() = value;
            assert!(read(&v).is_err(), "{path}");
        }
        for i in 0..4 {
            let mut v = view.clone();
            v["readiness"][i]["status"] = json!("waiting");
            assert!(read(&v).is_err());
        }
        let mut recovery = view;
        recovery["hedge"]["inventory"] = json!(-0.01);
        let s = &mut recovery["hedge"]["shadow_exit"];
        s["proposal"]["kind"] = json!("recovery");
        s["proposal"]["quantity"] = json!(0.01);
        s["clip"]["quantity"] = json!(0.01);
        assert_eq!(read(&recovery).unwrap().amount, 10_000_000);
    }

    #[test]
    fn preflight_fails_closed_if_the_recorder_loses_its_synchronized_snapshot() {
        let mut session = Session::default();
        assert!(session.arm());
        let current = fixture_view();
        let live = Arc::new(AtomicBool::new(true));
        let feed = live.clone();
        let source: Source =
            Arc::new(move || feed.load(Ordering::Acquire).then(|| current.clone()));
        let guard = session.consider(source.clone(), source().unwrap()).unwrap();
        assert!(guard.valid());
        live.store(false, Ordering::Release);
        assert!(!guard.valid());
    }

    #[test]
    fn disarm_rearm_never_revives_a_permit_or_consumes_an_old_signal() {
        let mut session = Session::default();
        let old = fixture_view();
        assert!(session.arm());
        let current = fixture_view();
        let source: Source = Arc::new({
            let current = current.clone();
            move || Some(current.clone())
        });
        assert!(session.consider(source.clone(), old).is_none());
        let guard = session.consider(source.clone(), current.clone()).unwrap();
        assert!(guard.valid());
        assert!(session.consider(source.clone(), current.clone()).is_none());
        session.stop();
        assert!(session.arm());
        assert!(!guard.valid());
        assert!(session.consider(source, current).is_none());
    }
}
