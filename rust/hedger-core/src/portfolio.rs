//! Read-only account reconciliation and exposure in a caller-supplied receipt clock.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Maximum number of observed venue-account scopes retained by a portfolio.
pub const MAX_PORTFOLIO_ACCOUNTS: usize = 64;
/// Maximum positions per account and instruments per incremental observation.
pub const MAX_ACCOUNT_POSITIONS: usize = 4096;

/// Position and account state are scoped by venue and account together.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct AccountKey {
    /// Stable adapter venue identifier, including the network where applicable.
    pub venue: String,
    /// Stable account or subaccount identifier within the venue.
    pub account: String,
}

/// Evidence carried by a normalized account observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    /// Monotonically increasing local connection generation within the account.
    pub session: u64,
    /// Contiguous sequence in the normalized account stream, when available.
    pub sequence: Option<u64>,
    /// Local monotonic receipt time in nanoseconds.
    pub received_ns: u64,
    /// Exchange publication time in epoch nanoseconds, when available.
    pub source_ns: Option<u64>,
}

/// Values reported or reconciled in a single account currency.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AccountMetrics {
    /// Currency shared by these valuations.
    pub currency: String,
    /// Account equity as defined by the venue.
    pub equity: Option<f64>,
    /// Equity adjusted for external cash flows when established by the source.
    pub adjusted_equity: Option<f64>,
    /// Equity available as collateral after venue-specific margin valuation.
    pub margin_equity: Option<f64>,
    /// Collateral value as defined by the venue.
    pub collateral: Option<f64>,
    /// Margin available for additional exposure.
    pub available_margin: Option<f64>,
    /// Initial margin requirement for current account exposure.
    pub required_margin: Option<f64>,
    /// Maintenance margin requirement for current account exposure.
    pub maintenance_margin: Option<f64>,
    /// Realized profit or loss over the source's reporting interval.
    pub realized_pnl: Option<f64>,
    /// Unrealized profit or loss on open positions.
    pub unrealized_pnl: Option<f64>,
    /// Fees over the source's reporting interval using its signed cash-flow convention.
    pub fees: Option<f64>,
    /// Funding over the source's reporting interval using its signed cash-flow convention.
    pub funding: Option<f64>,
}

impl AccountMetrics {
    fn is_valid(&self) -> bool {
        !self.currency.trim().is_empty()
            && [
                self.equity,
                self.adjusted_equity,
                self.margin_equity,
                self.collateral,
                self.available_margin,
                self.required_margin,
                self.maintenance_margin,
                self.realized_pnl,
                self.unrealized_pnl,
                self.fees,
                self.funding,
            ]
            .into_iter()
            .flatten()
            .all(f64::is_finite)
    }
}

/// Price sensitivities normalized by the adapter, with each unavailable field absent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Greeks {
    /// Underlying units of delta.
    pub delta: Option<f64>,
    /// Change in underlying delta per one unit of price movement.
    pub gamma: Option<f64>,
    /// Value change in the account currency per implied volatility point.
    pub vega: Option<f64>,
    /// Value change in the account currency per elapsed day.
    pub theta: Option<f64>,
}

impl Greeks {
    fn is_valid(self) -> bool {
        [self.delta, self.gamma, self.vega, self.theta]
            .into_iter()
            .flatten()
            .all(f64::is_finite)
    }
}

/// Instrument class in the account or an explicitly unsupported class.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionKind {
    /// Option contract.
    Option,
    /// Perpetual future.
    Perpetual,
    /// Instrument with unsupported portfolio exposure.
    Other,
}

/// Contract right for a recognized option.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptionRight {
    /// Call option.
    Call,
    /// Put option.
    Put,
}

/// Ownership attributed by the source or reconciled order and fill evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionOrigin {
    /// Position attributed to the operator.
    Manual,
    /// Position attributed to the hedge bot.
    Bot,
    /// Ownership unavailable, mixed, or unreconciled.
    Unknown,
}

/// Net venue position for a single account instrument.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Position {
    /// Stable native instrument identifier.
    pub instrument: String,
    /// Underlying asset identifier, when known.
    pub underlying: Option<String>,
    /// Instrument class.
    pub kind: PositionKind,
    /// Verified option right, when available.
    pub option_right: Option<OptionRight>,
    /// Attribution for this net position.
    pub origin: PositionOrigin,
    /// Signed native position quantity. Long is positive and short is negative.
    pub quantity: f64,
    /// Sensitivities of one long unit of quantity, inclusive of contract scaling.
    pub per_unit: Greeks,
}

impl Position {
    fn is_valid(&self) -> bool {
        !self.instrument.trim().is_empty()
            && self
                .underlying
                .as_ref()
                .is_none_or(|value| !value.trim().is_empty())
            && (self.kind == PositionKind::Option || self.option_right.is_none())
            && self.quantity.is_finite()
            && self.per_unit.is_valid()
    }
}

/// A replacement or removal of one position in an incremental observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum PositionChange {
    /// Replace the net position. A zero quantity closes it.
    Upsert(Position),
    /// Remove a closed position.
    Remove {
        /// Native instrument identifier.
        instrument: String,
    },
}

/// Snapshot, contiguous change, or lifecycle discontinuity from an adapter.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AccountPayload {
    /// Authoritative full snapshot for a single account.
    Snapshot {
        /// Account-wide valuation and risk metrics.
        metrics: AccountMetrics,
        /// Complete set of account positions.
        positions: Vec<Position>,
    },
    /// Incremental observation represented by absolute replacements.
    Update {
        /// Full replacement metrics when the venue supplied them in this update.
        metrics: Option<AccountMetrics>,
        /// Position replacements and removals in the update.
        positions: Vec<PositionChange>,
    },
    /// A disconnect, overflow, or equivalent loss of continuity.
    Break,
}

impl<'de> Deserialize<'de> for AccountPayload {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Serde's internally tagged buffering presents arbitrary-precision JSON
        // decimals as maps. Decode through Value so measurement f64 fields and
        // the adapter's exact-decimal wire support can coexist.
        let value = serde_json::Value::deserialize(deserializer)?;
        match value.get("kind").and_then(serde_json::Value::as_str) {
            Some("snapshot") => {
                #[derive(Deserialize)]
                struct Fields {
                    metrics: AccountMetrics,
                    positions: Vec<Position>,
                }
                let fields: Fields =
                    serde_json::from_value(value).map_err(serde::de::Error::custom)?;
                Ok(Self::Snapshot {
                    metrics: fields.metrics,
                    positions: fields.positions,
                })
            }
            Some("update") => {
                #[derive(Deserialize)]
                struct Fields {
                    metrics: Option<AccountMetrics>,
                    positions: Vec<PositionChange>,
                }
                let fields: Fields =
                    serde_json::from_value(value).map_err(serde::de::Error::custom)?;
                Ok(Self::Update {
                    metrics: fields.metrics,
                    positions: fields.positions,
                })
            }
            Some("break") => Ok(Self::Break),
            _ => Err(serde::de::Error::custom("unknown account payload kind")),
        }
    }
}

/// Serializable observation used by live intake and replay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AccountObservation {
    /// Account whose state this event represents.
    pub account: AccountKey,
    /// Receipt, source and continuity evidence for this observation.
    pub provenance: Provenance,
    /// Complete or incremental account information.
    pub payload: AccountPayload,
}

/// Availability of account state at a given receipt-clock timestamp.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountStatus {
    /// A continuous snapshot and any following updates within the age limit.
    Ready,
    /// An authoritative snapshot is needed for this account and session.
    AwaitingSnapshot,
    /// The latest applied event falls outside the caller's allowed receipt window.
    Stale,
}

/// Result of applying a well-formed account event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ApplyOutcome {
    /// A snapshot or update advanced usable account state.
    Applied,
    /// Older receipt, retired session, or duplicate incremental sequence.
    Ignored,
    /// Lost continuity or an update arrived before the required snapshot.
    Invalidated,
}

/// Malformed normalized account data.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum PortfolioError {
    /// A venue or account identifier is empty.
    #[error("a portfolio observation requires both venue and account identifiers")]
    InvalidAccount,
    /// A value is nonfinite or its currency is missing.
    #[error("account metrics require a currency and finite values")]
    InvalidMetrics,
    /// A position identifier, quantity or sensitivity is invalid.
    #[error("invalid position: {0}")]
    InvalidPosition(String),
    /// An observation changes the same instrument more than once.
    #[error("duplicate position in account observation: {0}")]
    DuplicatePosition(String),
    /// A new account would exceed the retained account limit.
    #[error("portfolio account capacity exceeded")]
    AccountCapacity,
    /// The observation or resulting account would exceed the position limit.
    #[error("portfolio position capacity exceeded")]
    PositionCapacity,
}

#[derive(Debug, Default)]
struct AccountState {
    watermark: Option<Provenance>,
    sequence_floor: Option<u64>,
    applied: Option<Provenance>,
    ready: bool,
    metrics: AccountMetrics,
    metrics_provenance: Option<Provenance>,
    positions: BTreeMap<String, Position>,
    position_provenance: BTreeMap<String, Provenance>,
}

impl AccountState {
    fn apply(
        &mut self,
        provenance: Provenance,
        payload: AccountPayload,
    ) -> Result<ApplyOutcome, PortfolioError> {
        if self.watermark.is_some_and(|seen| {
            provenance.session < seen.session || provenance.received_ns < seen.received_ns
        }) {
            return Ok(ApplyOutcome::Ignored);
        }
        let prior_sequence = self
            .watermark
            .filter(|seen| provenance.session == seen.session)
            .and(self.sequence_floor);
        let is_break = matches!(payload, AccountPayload::Break);
        let is_update = matches!(payload, AccountPayload::Update { .. });
        if !is_break
            && provenance
                .sequence
                .zip(prior_sequence)
                .is_some_and(|(incoming, previous)| {
                    incoming < previous || (is_update && incoming == previous)
                })
        {
            return Ok(ApplyOutcome::Ignored);
        }

        self.watermark = Some(provenance);
        self.sequence_floor = provenance.sequence.max(prior_sequence);
        let result = match payload {
            AccountPayload::Snapshot { metrics, positions }
                if prior_sequence.is_none() || provenance.sequence.is_some() =>
            {
                self.replace_snapshot(provenance, metrics, positions)
            }
            AccountPayload::Update { metrics, positions }
                if self.ready
                    && provenance.sequence.is_some()
                    && prior_sequence.and_then(|sequence| sequence.checked_add(1))
                        == provenance.sequence =>
            {
                self.apply_update(provenance, metrics, positions)
            }
            _ => {
                self.ready = false;
                return Ok(ApplyOutcome::Invalidated);
            }
        };
        self.ready = result.is_ok();
        result?;
        self.applied = Some(provenance);
        Ok(ApplyOutcome::Applied)
    }

    fn replace_snapshot(
        &mut self,
        provenance: Provenance,
        metrics: AccountMetrics,
        positions: Vec<Position>,
    ) -> Result<(), PortfolioError> {
        if positions.len() > MAX_ACCOUNT_POSITIONS {
            return Err(PortfolioError::PositionCapacity);
        }
        if !metrics.is_valid() {
            return Err(PortfolioError::InvalidMetrics);
        }
        let mut names = BTreeSet::new();
        for position in &positions {
            if !position.is_valid() {
                return Err(PortfolioError::InvalidPosition(position.instrument.clone()));
            }
            if !names.insert(position.instrument.as_str()) {
                return Err(PortfolioError::DuplicatePosition(
                    position.instrument.clone(),
                ));
            }
        }
        self.metrics = metrics;
        self.metrics_provenance = Some(provenance);
        self.positions.clear();
        self.position_provenance.clear();
        for position in positions {
            if position.quantity != 0.0 {
                self.position_provenance
                    .insert(position.instrument.clone(), provenance);
                self.positions.insert(position.instrument.clone(), position);
            }
        }
        Ok(())
    }

    fn apply_update(
        &mut self,
        provenance: Provenance,
        metrics: Option<AccountMetrics>,
        positions: Vec<PositionChange>,
    ) -> Result<(), PortfolioError> {
        if positions.len() > MAX_ACCOUNT_POSITIONS {
            return Err(PortfolioError::PositionCapacity);
        }
        if metrics.as_ref().is_some_and(|value| !value.is_valid()) {
            return Err(PortfolioError::InvalidMetrics);
        }
        let mut names = BTreeSet::new();
        let mut removals = Vec::new();
        let mut additions = 0;
        for change in &positions {
            let (instrument, is_open) = match change {
                PositionChange::Upsert(position) if position.is_valid() => {
                    (&position.instrument, position.quantity != 0.0)
                }
                PositionChange::Remove { instrument } if !instrument.trim().is_empty() => {
                    (instrument, false)
                }
                PositionChange::Upsert(position) => {
                    return Err(PortfolioError::InvalidPosition(position.instrument.clone()));
                }
                PositionChange::Remove { instrument } => {
                    return Err(PortfolioError::InvalidPosition(instrument.clone()));
                }
            };
            if !names.insert(instrument) {
                return Err(PortfolioError::DuplicatePosition(instrument.clone()));
            }
            match (is_open, self.positions.contains_key(instrument)) {
                (true, false) => additions += 1,
                (false, true) => removals.push(instrument),
                _ => {}
            }
        }
        if self.positions.len() - removals.len() + additions > MAX_ACCOUNT_POSITIONS {
            return Err(PortfolioError::PositionCapacity);
        }
        if let Some(metrics) = metrics {
            self.metrics = metrics;
            self.metrics_provenance = Some(provenance);
        }
        for instrument in removals {
            self.positions.remove(instrument);
            self.position_provenance.remove(instrument);
        }
        for change in positions {
            if let PositionChange::Upsert(position) = change
                && position.quantity != 0.0
            {
                self.position_provenance
                    .insert(position.instrument.clone(), provenance);
                self.positions.insert(position.instrument.clone(), position);
            }
        }
        Ok(())
    }
}

/// Reconciled account state independent of the transport, venue and execution policy.
#[derive(Debug, Default)]
pub struct Portfolio {
    accounts: BTreeMap<AccountKey, AccountState>,
}

impl Portfolio {
    /// Apply an observation to its account. A malformed current observation requires resync.
    pub fn apply(
        &mut self,
        observation: AccountObservation,
    ) -> Result<ApplyOutcome, PortfolioError> {
        if observation.account.venue.trim().is_empty()
            || observation.account.account.trim().is_empty()
        {
            return Err(PortfolioError::InvalidAccount);
        }
        if self.accounts.len() == MAX_PORTFOLIO_ACCOUNTS
            && !self.accounts.contains_key(&observation.account)
        {
            return Err(PortfolioError::AccountCapacity);
        }
        self.accounts
            .entry(observation.account)
            .or_default()
            .apply(observation.provenance, observation.payload)
    }

    /// View an observed account at a timestamp in the observations' receipt clock.
    pub fn account(
        &self,
        key: &AccountKey,
        now_ns: u64,
        max_age_ns: u64,
    ) -> Option<AccountView<'_>> {
        let state = self.accounts.get(key)?;
        let status = if !state.ready {
            AccountStatus::AwaitingSnapshot
        } else if is_fresh(state.applied, now_ns, max_age_ns) {
            AccountStatus::Ready
        } else {
            AccountStatus::Stale
        };
        Some(AccountView {
            status,
            provenance: state.applied,
            watermark: state.watermark,
            metrics: &state.metrics,
            metrics_provenance: state.metrics_provenance,
            positions: &state.positions,
            position_provenance: &state.position_provenance,
            now_ns,
            max_age_ns,
        })
    }
}

fn is_fresh(provenance: Option<Provenance>, now_ns: u64, max_age_ns: u64) -> bool {
    provenance
        .and_then(|value| now_ns.checked_sub(value.received_ns))
        .is_some_and(|age| age <= max_age_ns)
}

/// State and provenance for one account. Unusable values remain visible for diagnosis.
#[derive(Clone, Debug, Serialize)]
pub struct AccountView<'a> {
    /// Continuity and freshness of the reconciled account.
    pub status: AccountStatus,
    /// Most recent applied snapshot or incremental observation.
    pub provenance: Option<Provenance>,
    /// Most recent observed continuity watermark, including loss of continuity.
    pub watermark: Option<Provenance>,
    /// Last reported metrics.
    pub metrics: &'a AccountMetrics,
    /// Observation that supplied the current metrics.
    pub metrics_provenance: Option<Provenance>,
    /// Last known nonzero positions keyed by native instrument.
    pub positions: &'a BTreeMap<String, Position>,
    /// Independent latest provenance of each position and its sensitivities.
    pub position_provenance: &'a BTreeMap<String, Provenance>,
    now_ns: u64,
    max_age_ns: u64,
}

impl AccountView<'_> {
    /// Return account metrics only while both the account and the metrics are fresh.
    pub fn fresh_metrics(&self) -> Option<&AccountMetrics> {
        (self.status == AccountStatus::Ready
            && is_fresh(self.metrics_provenance, self.now_ns, self.max_age_ns))
        .then_some(self.metrics)
    }

    /// Calculate net delta in signed underlying units from fresh position observations.
    pub fn net_delta(&self, underlying: &str) -> Option<f64> {
        self.aggregate(underlying, |greeks| greeks.delta)
    }

    /// Check for a fresh and positively attributed manual long call.
    pub fn has_manual_long_call(&self, underlying: &str) -> bool {
        self.status == AccountStatus::Ready
            && self.positions.iter().any(|(instrument, position)| {
                position.underlying.as_deref() == Some(underlying)
                    && position.kind == PositionKind::Option
                    && position.option_right == Some(OptionRight::Call)
                    && position.origin == PositionOrigin::Manual
                    && position.quantity > 0.0
                    && self.is_position_fresh(instrument)
            })
    }

    /// Calculate aggregate sensitivity for each available Greek in the selected underlying.
    ///
    /// A verified empty exposure returns zero. A missing input propagates to the
    /// corresponding aggregate. An active position with an unknown underlying
    /// makes every aggregate unavailable.
    pub fn greeks(&self, underlying: &str) -> Greeks {
        Greeks {
            delta: self.net_delta(underlying),
            gamma: self.aggregate(underlying, |greeks| greeks.gamma),
            vega: self.aggregate(underlying, |greeks| greeks.vega),
            theta: self.aggregate(underlying, |greeks| greeks.theta),
        }
    }

    fn aggregate(&self, underlying: &str, get: impl Fn(Greeks) -> Option<f64>) -> Option<f64> {
        if self.status != AccountStatus::Ready || underlying.trim().is_empty() {
            return None;
        }
        self.positions
            .iter()
            .try_fold(0.0, |total, (instrument, position)| {
                if position.underlying.as_deref()? != underlying {
                    return Some(total);
                }
                if position.kind == PositionKind::Other || !self.is_position_fresh(instrument) {
                    return None;
                }
                let next = total + position.quantity * get(position.per_unit)?;
                next.is_finite().then_some(next)
            })
    }

    fn is_position_fresh(&self, instrument: &str) -> bool {
        is_fresh(
            self.position_provenance.get(instrument).copied(),
            self.now_ns,
            self.max_age_ns,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_account_snapshots_round_trip_with_exact_wire_json_enabled() {
        let payload = AccountPayload::Snapshot {
            metrics: AccountMetrics {
                currency: "USD".into(),
                equity: Some(1000.25),
                ..AccountMetrics::default()
            },
            positions: vec![Position {
                instrument: "BTC-C".into(),
                underlying: Some("BTC".into()),
                kind: PositionKind::Option,
                option_right: Some(OptionRight::Call),
                origin: PositionOrigin::Manual,
                quantity: 0.1,
                per_unit: Greeks {
                    delta: Some(0.53),
                    gamma: Some(0.0001),
                    ..Greeks::default()
                },
            }],
        };
        let encoded = serde_json::to_string(&payload).unwrap();
        let decoded: AccountPayload = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, payload);
        if let AccountPayload::Snapshot { metrics, positions } = payload {
            let update = AccountPayload::Update {
                metrics: Some(metrics),
                positions: positions.into_iter().map(PositionChange::Upsert).collect(),
            };
            let encoded = serde_json::to_string(&update).unwrap();
            let decoded: AccountPayload = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, update);
        }
    }

    fn key(venue: &str, account: &str) -> AccountKey {
        AccountKey {
            venue: venue.into(),
            account: account.into(),
        }
    }

    fn metrics() -> AccountMetrics {
        AccountMetrics {
            currency: "USD".into(),
            equity: Some(1000.0),
            available_margin: Some(800.0),
            required_margin: Some(100.0),
            maintenance_margin: Some(50.0),
            fees: Some(-2.0),
            funding: Some(1.0),
            ..AccountMetrics::default()
        }
    }

    fn position(
        instrument: &str,
        kind: PositionKind,
        origin: PositionOrigin,
        quantity: f64,
        delta: Option<f64>,
    ) -> Position {
        Position {
            instrument: instrument.into(),
            underlying: Some("BTC".into()),
            kind,
            option_right: None,
            origin,
            quantity,
            per_unit: Greeks {
                delta,
                ..Greeks::default()
            },
        }
    }

    fn option(instrument: &str, quantity: f64, delta: Option<f64>) -> Position {
        position(
            instrument,
            PositionKind::Option,
            PositionOrigin::Manual,
            quantity,
            delta,
        )
    }

    fn observation(
        account: &AccountKey,
        session: u64,
        sequence: Option<u64>,
        received_ns: u64,
        payload: AccountPayload,
    ) -> AccountObservation {
        AccountObservation {
            account: account.clone(),
            provenance: Provenance {
                session,
                sequence,
                received_ns,
                source_ns: None,
            },
            payload,
        }
    }

    fn snapshot(positions: Vec<Position>) -> AccountPayload {
        AccountPayload::Snapshot {
            metrics: metrics(),
            positions,
        }
    }

    #[test]
    fn exposure_applies_signed_quantity_to_per_unit_delta() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        let positions = vec![
            option("BTC-CALL", 0.5, Some(0.5)),
            position(
                "BTC-USD-PERP",
                PositionKind::Perpetual,
                PositionOrigin::Bot,
                -0.125,
                Some(1.0),
            ),
        ];
        portfolio
            .apply(observation(&account, 1, Some(7), 0, snapshot(positions)))
            .unwrap();

        let view = portfolio.account(&account, 10, 10).unwrap();
        assert_eq!(view.net_delta("BTC"), Some(0.125));
        assert_eq!(view.greeks("BTC").vega, None);
        assert_eq!(view.fresh_metrics(), Some(&metrics()));
    }

    #[test]
    fn manual_long_call_requires_fresh_verified_right_and_ownership() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        let positions = vec![
            Position {
                option_right: Some(OptionRight::Call),
                origin: PositionOrigin::Unknown,
                ..option("unknown-call", 1.0, Some(0.5))
            },
            Position {
                option_right: Some(OptionRight::Put),
                ..option("long-put", 1.0, Some(-0.5))
            },
            Position {
                option_right: Some(OptionRight::Call),
                ..option("short-call", -1.0, Some(0.5))
            },
        ];
        portfolio
            .apply(observation(&account, 1, Some(7), 10, snapshot(positions)))
            .unwrap();
        assert!(
            !portfolio
                .account(&account, 10, 5)
                .unwrap()
                .has_manual_long_call("BTC")
        );

        let update = AccountPayload::Update {
            metrics: None,
            positions: vec![PositionChange::Upsert(Position {
                option_right: Some(OptionRight::Call),
                ..option("manual-call", 1.0, Some(0.5))
            })],
        };
        portfolio
            .apply(observation(&account, 1, Some(8), 11, update))
            .unwrap();
        assert!(
            portfolio
                .account(&account, 16, 5)
                .unwrap()
                .has_manual_long_call("BTC")
        );
        assert!(
            !portfolio
                .account(&account, 17, 5)
                .unwrap()
                .has_manual_long_call("BTC")
        );
    }

    #[test]
    fn scopes_snapshot_replacement_to_the_same_venue_and_account() {
        let paradex = key("paradex", "desk");
        let thalex = key("thalex-testnet", "desk");
        let other_account = key("paradex", "other");
        let mut portfolio = Portfolio::default();
        for account in [&paradex, &thalex, &other_account] {
            let positions = vec![option("BTC-CALL", 1.0, Some(0.5))];
            portfolio
                .apply(observation(account, 1, None, 10, snapshot(positions)))
                .unwrap();
        }
        portfolio
            .apply(observation(&paradex, 1, None, 20, snapshot(Vec::new())))
            .unwrap();

        let replaced = portfolio.account(&paradex, 20, 10).unwrap();
        assert!(replaced.positions.is_empty());
        assert_eq!(replaced.net_delta("BTC"), Some(0.0));
        for account in [&thalex, &other_account] {
            assert_eq!(
                portfolio.account(account, 20, 10).unwrap().net_delta("BTC"),
                Some(0.5)
            );
        }
    }

    #[test]
    fn gaps_require_a_snapshot_at_or_after_the_observed_sequence() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        portfolio
            .apply(observation(&account, 1, Some(7), 10, snapshot(Vec::new())))
            .unwrap();
        let update = AccountPayload::Update {
            metrics: None,
            positions: vec![PositionChange::Upsert(option("BTC-CALL", 1.0, Some(0.5)))],
        };
        assert_eq!(
            portfolio
                .apply(observation(&account, 1, Some(9), 20, update))
                .unwrap(),
            ApplyOutcome::Invalidated
        );
        assert_eq!(
            portfolio
                .apply(observation(&account, 1, Some(8), 21, snapshot(Vec::new())))
                .unwrap(),
            ApplyOutcome::Ignored
        );
        let awaiting = portfolio.account(&account, 21, 100).unwrap();
        assert_eq!(awaiting.status, AccountStatus::AwaitingSnapshot);
        assert_eq!(awaiting.net_delta("BTC"), None);
        portfolio
            .apply(observation(&account, 1, Some(9), 22, snapshot(Vec::new())))
            .unwrap();
        assert_eq!(
            portfolio.account(&account, 22, 100).unwrap().status,
            AccountStatus::Ready
        );
    }

    #[test]
    fn disconnect_and_retired_sessions_cannot_reactivate_an_account() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        portfolio
            .apply(observation(&account, 1, None, 10, snapshot(Vec::new())))
            .unwrap();
        portfolio
            .apply(observation(&account, 2, None, 20, AccountPayload::Break))
            .unwrap();
        assert_eq!(
            portfolio
                .apply(observation(&account, 1, None, 30, snapshot(Vec::new())))
                .unwrap(),
            ApplyOutcome::Ignored
        );
        assert_eq!(
            portfolio.account(&account, 30, 100).unwrap().status,
            AccountStatus::AwaitingSnapshot
        );
        portfolio
            .apply(observation(&account, 2, None, 40, snapshot(Vec::new())))
            .unwrap();
        assert_eq!(
            portfolio.account(&account, 40, 100).unwrap().status,
            AccountStatus::Ready
        );
    }

    #[test]
    fn metric_only_update_does_not_refresh_position_greeks() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        portfolio
            .apply(observation(
                &account,
                1,
                Some(7),
                10,
                snapshot(vec![option("BTC-CALL", 1.0, Some(0.5))]),
            ))
            .unwrap();
        let update = AccountPayload::Update {
            metrics: Some(metrics()),
            positions: Vec::new(),
        };
        portfolio
            .apply(observation(&account, 1, Some(8), 20, update))
            .unwrap();

        let view = portfolio.account(&account, 21, 10).unwrap();
        assert_eq!(view.status, AccountStatus::Ready);
        assert!(view.fresh_metrics().is_some());
        assert_eq!(view.net_delta("BTC"), None);
    }

    #[test]
    fn duplicate_sequence_does_not_refresh_metrics_or_modify_positions() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        portfolio
            .apply(observation(&account, 1, Some(7), 10, snapshot(Vec::new())))
            .unwrap();
        let update = AccountPayload::Update {
            metrics: Some(metrics()),
            positions: vec![PositionChange::Upsert(option("BTC-CALL", 1.0, Some(0.5)))],
        };
        assert_eq!(
            portfolio
                .apply(observation(&account, 1, Some(7), 20, update))
                .unwrap(),
            ApplyOutcome::Ignored
        );
        let view = portfolio.account(&account, 21, 10).unwrap();
        assert_eq!(view.status, AccountStatus::Stale);
        assert!(view.positions.is_empty());
    }

    #[test]
    fn missing_delta_replaces_old_delta_and_closing_removes_the_position() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        portfolio
            .apply(observation(
                &account,
                1,
                Some(7),
                10,
                snapshot(vec![option("BTC-CALL", 1.0, Some(0.5))]),
            ))
            .unwrap();
        let update = AccountPayload::Update {
            metrics: None,
            positions: vec![PositionChange::Upsert(option("BTC-CALL", 1.0, None))],
        };
        portfolio
            .apply(observation(&account, 1, Some(8), 20, update))
            .unwrap();
        assert_eq!(
            portfolio
                .account(&account, 20, 100)
                .unwrap()
                .net_delta("BTC"),
            None
        );

        let close = AccountPayload::Update {
            metrics: None,
            positions: vec![PositionChange::Remove {
                instrument: "BTC-CALL".into(),
            }],
        };
        portfolio
            .apply(observation(&account, 1, Some(9), 30, close))
            .unwrap();
        assert_eq!(
            portfolio
                .account(&account, 30, 100)
                .unwrap()
                .net_delta("BTC"),
            Some(0.0)
        );
    }

    #[test]
    fn invalid_update_is_atomic_and_requires_reconciliation() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        portfolio
            .apply(observation(&account, 1, Some(7), 10, snapshot(Vec::new())))
            .unwrap();
        let update = AccountPayload::Update {
            metrics: Some(metrics()),
            positions: vec![
                PositionChange::Upsert(option("BTC-CALL", 1.0, Some(0.5))),
                PositionChange::Upsert(option("BTC-PUT", 1.0, Some(f64::NAN))),
            ],
        };
        assert_eq!(
            portfolio.apply(observation(&account, 1, Some(8), 20, update)),
            Err(PortfolioError::InvalidPosition("BTC-PUT".into()))
        );
        let view = portfolio.account(&account, 20, 100).unwrap();
        assert_eq!(view.status, AccountStatus::AwaitingSnapshot);
        assert!(view.positions.is_empty());
        assert_eq!(view.metrics_provenance.unwrap().received_ns, 10);
    }

    #[test]
    fn account_capacity_does_not_evict_existing_state() {
        let mut portfolio = Portfolio::default();
        for index in 0..MAX_PORTFOLIO_ACCOUNTS {
            let account = key("paradex", &format!("desk-{index}"));
            portfolio
                .apply(observation(&account, 1, None, 10, snapshot(Vec::new())))
                .unwrap();
        }
        let excess = key("paradex", "excess");
        assert_eq!(
            portfolio.apply(observation(&excess, 1, None, 10, snapshot(Vec::new()))),
            Err(PortfolioError::AccountCapacity)
        );
        assert!(portfolio.account(&excess, 10, 10).is_none());
        assert_eq!(
            portfolio.apply(observation(
                &key("paradex", "desk-0"),
                1,
                None,
                10,
                snapshot(Vec::new())
            )),
            Ok(ApplyOutcome::Applied)
        );
    }

    #[test]
    fn updates_use_final_position_count_and_invalidate_when_it_exceeds_capacity() {
        let account = key("paradex", "desk");
        let mut portfolio = Portfolio::default();
        let positions = (0..MAX_ACCOUNT_POSITIONS)
            .map(|index| option(&format!("option-{index}"), 1.0, Some(0.5)))
            .collect();
        portfolio
            .apply(observation(&account, 1, Some(7), 10, snapshot(positions)))
            .unwrap();

        let replace_one = AccountPayload::Update {
            metrics: None,
            positions: vec![
                PositionChange::Upsert(option("replacement", 1.0, Some(0.5))),
                PositionChange::Remove {
                    instrument: "option-0".into(),
                },
            ],
        };
        assert_eq!(
            portfolio.apply(observation(&account, 1, Some(8), 20, replace_one)),
            Ok(ApplyOutcome::Applied)
        );
        let add_one = AccountPayload::Update {
            metrics: None,
            positions: vec![PositionChange::Upsert(option("excess", 1.0, Some(0.5)))],
        };
        assert_eq!(
            portfolio.apply(observation(&account, 1, Some(9), 30, add_one)),
            Err(PortfolioError::PositionCapacity)
        );
        let view = portfolio.account(&account, 30, 100).unwrap();
        assert_eq!(view.status, AccountStatus::AwaitingSnapshot);
        assert_eq!(view.positions.len(), MAX_ACCOUNT_POSITIONS);
        assert!(view.positions.contains_key("replacement"));
        assert!(!view.positions.contains_key("excess"));
    }
}
