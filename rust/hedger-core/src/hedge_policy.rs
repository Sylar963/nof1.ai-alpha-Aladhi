//! Receipt-causal policy for a manually acquired long-call portfolio and one perpetual route.

use serde::{Deserialize, Serialize};

/// Exact quantity units per unit of the hedge underlying.
pub const BASE_ATOMS_PER_UNIT: i64 = 1_000_000_000;
/// Exact amount units per unit of the common quote currency.
pub const QUOTE_ATOMS_PER_UNIT: i64 = 1_000_000;
/// Requested market order quantity, 0.01 underlying units.
pub const CLIP_BASE: i64 = BASE_ATOMS_PER_UNIT / 100;
/// Shared BTC short threshold for blocking new bot additions, in base atoms.
pub const BOT_CAP: i64 = 10 * CLIP_BASE;
const COMBINED_CAP: i64 = 30 * CLIP_BASE;
/// Half-width of the defensive BTC delta band, in base atoms.
pub const DEFENSIVE_BAND: i64 = BASE_ATOMS_PER_UNIT / 1000;
/// Maximum time from local receipt of triggering evidence to order submission.
pub const INTENT_DEADLINE_NS: u64 = 350_000_000;

/// Explicitly approved execution route and common risk units.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HedgeRoute {
    /// Execution venue and environment identifier.
    pub venue: String,
    /// Approved native perpetual instrument identifier.
    pub market: String,
    /// Underlying shared by the options and perpetual hedge.
    pub underlying: String,
    /// Currency shared by the adjusted equity, margin, and notional inputs.
    pub quote_currency: String,
}

/// Operator-selected risk settings. Every field is required.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HedgeConfig {
    /// Approved perpetual route.
    pub route: HedgeRoute,
    /// Opt in to the shared BTC hedge policy. Legacy configurations remain bot-only.
    #[serde(default)]
    pub collaborative_btc: bool,
    /// Inclusive lower delta target in base atoms.
    pub target_min_delta_base: i64,
    /// Inclusive upper delta target in base atoms.
    pub target_max_delta_base: i64,
    /// Delta below this bound enters emergency recovery.
    pub emergency_min_delta_base: i64,
    /// Delta above this bound enters emergency recovery.
    pub emergency_max_delta_base: i64,
    /// Adjusted equity gain over first observation required to arm protection.
    pub equity_arm_gain_quote: i64,
    /// Adjusted equity giveback from the armed peak that triggers protection.
    pub equity_giveback_quote: i64,
    /// Minimum projected free margin, after fees and all open-order reservations.
    pub min_available_margin_quote: i64,
    /// Maximum conservatively estimated notional per order in quote atoms.
    pub max_clip_notional_quote: i64,
    /// Maximum aggregate perpetual short exposure in base atoms.
    pub max_gross_short_base: i64,
    /// Maximum total open orders including the proposed intent.
    pub max_open_orders: u32,
    /// Maximum age of the oldest required portfolio observation.
    pub max_portfolio_age_ns: u64,
    /// Maximum age of the execution prices used for sizing and margin checks.
    pub max_execution_age_ns: u64,
    /// Maximum age of the classified level and speed evidence.
    pub max_technical_age_ns: u64,
    /// Minimum absolute speed percentile, on the 0 to 100 scale.
    pub min_speed_percentile: f64,
}

impl HedgeConfig {
    /// Validate all required settings before constructing the policy.
    pub fn validate(&self) -> Result<(), crate::CoreError> {
        use crate::CoreError::InvalidConfig;

        if [
            &self.route.venue,
            &self.route.market,
            &self.route.underlying,
            &self.route.quote_currency,
        ]
        .iter()
        .any(|item| item.trim().is_empty())
        {
            return Err(InvalidConfig("hedge route requires all identifiers".into()));
        }
        if self.collaborative_btc
            && (self.route.underlying != "BTC"
                || self.emergency_min_delta_base >= -DEFENSIVE_BAND
                || self.emergency_max_delta_base <= DEFENSIVE_BAND)
        {
            return Err(InvalidConfig(
                "shared BTC emergency bounds must surround the defensive band".into(),
            ));
        }
        if self.emergency_min_delta_base >= self.target_min_delta_base
            || self.target_min_delta_base > self.target_max_delta_base
            || self.target_max_delta_base >= self.emergency_max_delta_base
        {
            return Err(InvalidConfig(
                "hedge delta targets must be ordered and strictly inside emergency bounds".into(),
            ));
        }
        if self.equity_arm_gain_quote <= 0
            || self.equity_giveback_quote <= 0
            || self.min_available_margin_quote < 0
            || self.max_clip_notional_quote <= 0
            || self.max_gross_short_base < CLIP_BASE
            || self.max_open_orders == 0
            || self.max_portfolio_age_ns == 0
            || self.max_execution_age_ns == 0
            || self.max_technical_age_ns == 0
            || !(0.0..=100.0).contains(&self.min_speed_percentile)
        {
            return Err(InvalidConfig(
                "invalid hedge limits or freshness bounds".into(),
            ));
        }
        Ok(())
    }
}

/// Confirmed ownership for the same account, route and revision as the portfolio.
/// Omit this evidence when ownership of any open lot is uncertain.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedInventory {
    /// Remaining short quantity opened by the trader.
    pub manual_short_base: i64,
}

/// Reconciled portfolio state, normalized for one route with complete delta and order exposure.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioRisk {
    /// Oldest required observation's local monotonic receipt timestamp.
    pub received_ns: u64,
    /// Increasing revision across reconnects, changed whenever any field changes.
    pub version: u64,
    /// Signed combined options and perpetual delta, in base atoms.
    pub net_delta_base: i64,
    /// A verified, manually acquired long call remains open on this underlying.
    pub has_manual_long_call: bool,
    /// Equity in quote atoms, with external cash flows removed and fees counted once.
    pub adjusted_equity_quote: Option<i64>,
    /// Free margin on the execution account after reserving for existing open orders.
    pub available_margin_quote: i64,
    /// Signed account perpetual inventory on the execution route, in base atoms.
    pub venue_perp_base: i64,
    /// Gross short perpetual inventory across the configured account scope, in base atoms.
    pub gross_short_base: i64,
    /// Positive magnitude of the bot-owned short inventory on the execution route.
    pub bot_short_base: i64,
    /// Required for shared BTC decisions.
    pub shared_inventory: Option<SharedInventory>,
    /// Open or unresolved orders already included in the reconciled portfolio.
    pub outstanding_orders: u32,
    /// Maximum additional short exposure if observed sell orders fill, in base atoms.
    pub outstanding_sell_base: i64,
    /// Maximum additional long exposure if observed buy orders fill, in base atoms.
    pub outstanding_buy_base: i64,
}

/// Current venue metadata and conservative costs for a full clip.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionRisk {
    /// Local monotonic receipt time of the oldest required pricing input.
    pub received_ns: u64,
    /// Native lot increment converted exactly to base atoms.
    pub lot_step_base: i64,
    /// Minimum executable market quantity in base atoms.
    pub min_order_base: i64,
    /// Maximum executable market quantity in base atoms.
    pub max_order_base: i64,
    /// Upper notional bound for a full clip on either side, in quote atoms.
    pub clip_notional_quote: i64,
    /// Incremental margin and fee upper bound for a sell, in quote atoms.
    pub sell_margin_quote: i64,
    /// Fee and any margin upper bound for a reduce-only buy, in quote atoms.
    pub buy_margin_quote: i64,
}

/// Classification of observed price behavior at an opening-range level or target.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LevelSignal {
    /// Price reversed upwards at the level.
    BullishReversal,
    /// A lower move persisted beyond the level.
    BearishAcceptance,
    /// Price turned down after testing the level.
    BearishRejection,
    /// No directional level setup is present.
    Neutral,
}

/// Available range and speed evidence with a stable opportunity identifier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TechnicalSignal {
    /// Local receipt time of the newest causal level or speed observation.
    pub received_ns: u64,
    /// Monotonically increasing identifier for distinct level encounters on this route.
    pub level_sequence: u64,
    /// Level classification from the opening-range measurement owner.
    pub level: LevelSignal,
    /// Signed speed at the configured measurement horizon, in bps per second.
    pub speed_bps_s: f64,
    /// Absolute speed rank against prior observations, on the 0 to 100 scale.
    pub speed_percentile: f64,
}

/// All data available for one policy evaluation or final submission check.
pub struct PolicyInput<'a> {
    /// Route shared by the portfolio and execution inputs.
    pub route: &'a HedgeRoute,
    /// Local monotonic evaluation time.
    pub now_ns: u64,
    /// Local receipt of the event that caused this evaluation.
    pub trigger_received_ns: u64,
    /// Complete account state from a reconciled snapshot.
    pub portfolio: Option<&'a PortfolioRisk>,
    /// Executable size rules and conservative costs for this route.
    pub execution: Option<&'a ExecutionRisk>,
    /// Opening-range and speed context when both observations are available.
    pub technical: Option<&'a TechnicalSignal>,
}

/// Direction of a market order on the approved perpetual route.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HedgeSide {
    /// Add short perpetual exposure.
    Sell,
    /// Buy back existing bot short exposure.
    Buy,
}

/// Policy rule that selected an intent.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HedgeReason {
    /// Recover toward the target band after breaching an emergency delta bound.
    DeltaEmergency,
    /// Reduce delta after the adjusted equity gives back an armed amount.
    EquityProtection,
    /// Add a discretionary short while delta is inside the target band.
    RangeScalp,
    /// Return excessive positive delta to the band with bearish confluence.
    Rehedge,
    /// Cover short inventory on a bullish reversal with rising speed.
    HedgeRelease,
}

/// Durable client identity. The run namespace must be unique within the journal.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntentId {
    /// Operator or journal allocated run namespace.
    pub run_id: u64,
    /// Strictly increasing ordinal within the run namespace.
    pub sequence: u64,
}

/// Reservation for one perpetual market order, valid through `expires_ns`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HedgeIntent {
    /// Durable order identity used for reconciliation.
    pub id: IntentId,
    /// Scope of the perpetual market order.
    pub route: HedgeRoute,
    /// Order direction.
    pub side: HedgeSide,
    /// Quantity in exact base atoms.
    pub quantity_base: i64,
    /// Require the venue to prevent a buy from opening a long position.
    pub reduce_only: bool,
    /// Risk or discretionary rule that selected the order.
    pub reason: HedgeReason,
    /// Local monotonic time when the policy reserved the order.
    pub created_ns: u64,
    /// Inclusive local monotonic deadline, which submission authorization can shorten.
    pub expires_ns: u64,
    /// Reconciled portfolio revision used to reserve the order.
    pub portfolio_version: u64,
}

/// An observed condition prevented a new order.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoAction {
    /// Existing reservation requires disposition even if its submission deadline has passed.
    IntentPending,
    /// Gross short inventory would exceed its limit.
    PerpInventoryLimit,
    /// Combined exposure blocks additions or the clip would exceed the bot allocation.
    Overwatch,
    /// Proposed order would exceed the open-order limit.
    OrderCountLimit,
    /// Available margin would fall below the configured floor.
    MarginLimit,
    /// The venue's lot increment or size bounds do not permit the fixed clip.
    VenueSizeMismatch,
    /// The clip would exceed the maximum notional limit.
    OrderNotionalLimit,
    /// Existing bot-owned short and venue short exposure cannot support the buy.
    InsufficientBotShort,
    /// The exact clip could move delta beyond the opposite target bound.
    ClipCrossesTarget,
    /// Short additions require an observed manually acquired long call.
    NoManualLongCall,
    /// The execution account has a long position on the hedge route.
    ExistingLongPerpetual,
    /// Price behavior and speed did not agree on a directional hedge adjustment.
    NoConfluence,
    /// This level encounter already authorized a discretionary order.
    SignalConsumed,
    /// The time budget from the evidence receipt elapsed before the reservation.
    TriggerExpired,
    /// The durable order identity space for this run is exhausted.
    IntentIdExhausted,
}

/// Required data is unavailable or failed its time, scope, or consistency checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataUnavailable {
    /// Input scope does not match the configured route.
    Route,
    /// Local evaluation time regressed or its trigger is from the future.
    Clock,
    /// Reconciled delta, exposure or margin state is absent, stale, or inconsistent.
    Portfolio,
    /// Execution metadata or costs are absent, stale, or invalid.
    Execution,
    /// Adjusted equity is absent, so equity protection cannot be evaluated.
    AdjustedEquity,
    /// Fresh valid level and speed evidence is unavailable for a discretionary decision.
    Technical,
}

/// Result of evaluating current evidence.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "decision", content = "detail")]
pub enum Decision {
    /// The policy reserved one perpetual market order.
    Intent(HedgeIntent),
    /// Complete evidence led to no new reservation.
    NoAction(NoAction),
    /// Required evidence has insufficient provenance, freshness, or completeness.
    DataUnavailable(DataUnavailable),
}

/// Reason a proposed order failed its final policy check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rejection {
    /// Complete evidence blocks the order.
    NoAction(NoAction),
    /// Required evidence was missing or invalid.
    DataUnavailable(DataUnavailable),
}

impl From<Rejection> for Decision {
    fn from(rejection: Rejection) -> Self {
        match rejection {
            Rejection::NoAction(reason) => Self::NoAction(reason),
            Rejection::DataUnavailable(reason) => Self::DataUnavailable(reason),
        }
    }
}

/// A reservation or submission lifecycle transition failed.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum IntentError {
    /// No active reservation matches the supplied identity.
    #[error("intent is not active")]
    UnknownIntent,
    /// The intent has already crossed the submission authorization barrier.
    #[error("intent requires reconciliation")]
    AwaitingReconciliation,
    /// The intent expired before this submission check.
    #[error("intent submission deadline elapsed")]
    Expired,
    /// Current risk or technical evidence no longer supports the reserved order.
    #[error("updated policy evidence invalidated the reservation: {0:?}")]
    Rejected(Rejection),
    /// The latest rule or level encounter differs from the one that reserved this order.
    #[error("the reserved order no longer matches the policy decision")]
    Changed,
    /// A terminal order observation is required after authorization.
    #[error("intent has not been authorized for submission")]
    Unsubmitted,
    /// The supplied revision cannot establish that the order is reflected in account state.
    #[error("settlement needs a reconciled portfolio revision newer than the submission check")]
    StaleReconciliation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct Candidate {
    side: HedgeSide,
    reason: HedgeReason,
    level_sequence: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Reservation {
    intent: HedgeIntent,
    candidate: Candidate,
    checked_version: Option<u64>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct EquityHighWater {
    baseline: i64,
    peak: i64,
    protecting: bool,
}

/// Stateful deterministic hedger. One owner evaluates events in local receipt order.
pub struct HedgePolicy {
    config: HedgeConfig,
    run_id: u64,
    sequence: u64,
    pending: Option<Reservation>,
    last_now_ns: Option<u64>,
    last_portfolio: Option<PortfolioRisk>,
    min_portfolio_version: u64,
    last_authorized_level: Option<u64>,
    equity: Option<EquityHighWater>,
    emergency: bool,
}

impl HedgePolicy {
    /// Start a new policy with an unused journal namespace and reconciled account scope.
    pub fn new(config: HedgeConfig, run_id: u64) -> Result<Self, crate::CoreError> {
        config.validate()?;
        Ok(Self {
            config,
            run_id,
            sequence: 0,
            pending: None,
            last_now_ns: None,
            last_portfolio: None,
            min_portfolio_version: 0,
            last_authorized_level: None,
            equity: None,
            emergency: false,
        })
    }

    /// Update observed risk state and reserve at most one exact-size market order.
    pub fn evaluate(&mut self, input: &PolicyInput<'_>) -> Decision {
        let portfolio = match self.observe(input) {
            Ok(portfolio) => portfolio,
            Err(reason) => return Decision::DataUnavailable(reason),
        };
        if self.pending.is_some() {
            return Decision::NoAction(NoAction::IntentPending);
        }
        let (candidate, expires_ns) = match self.assess(input, portfolio) {
            Ok(assessment) => assessment,
            Err(rejection) => return rejection.into(),
        };
        let Some(sequence) = self.sequence.checked_add(1) else {
            return Decision::NoAction(NoAction::IntentIdExhausted);
        };
        self.sequence = sequence;
        let intent = HedgeIntent {
            id: IntentId {
                run_id: self.run_id,
                sequence,
            },
            route: self.config.route.clone(),
            side: candidate.side,
            quantity_base: CLIP_BASE,
            reduce_only: candidate.side == HedgeSide::Buy,
            reason: candidate.reason,
            created_ns: input.now_ns,
            expires_ns,
            portfolio_version: portfolio.version,
        };
        self.pending = Some(Reservation {
            intent: intent.clone(),
            candidate,
            checked_version: None,
        });
        Decision::Intent(intent)
    }

    /// Current reservation, including authorized orders with unknown terminal outcomes.
    pub fn pending_intent(&self) -> Option<&HedgeIntent> {
        self.pending.as_ref().map(|pending| &pending.intent)
    }

    /// Revalidate a durably journaled reservation immediately before attempting submission.
    ///
    /// Success moves the reservation into reconciliation and returns the inclusive deadline
    /// for the actual order write. This includes the expiry of evidence used in this check.
    pub fn authorize_submission(
        &mut self,
        id: IntentId,
        input: &PolicyInput<'_>,
    ) -> Result<u64, IntentError> {
        let pending = self.reservation(id)?;
        if pending.checked_version.is_some() {
            return Err(IntentError::AwaitingReconciliation);
        }
        let original_deadline = pending.intent.expires_ns;
        if input.now_ns > original_deadline {
            return Err(IntentError::Expired);
        }
        let reserved_candidate = pending.candidate;
        let portfolio = self
            .observe(input)
            .map_err(|reason| IntentError::Rejected(Rejection::DataUnavailable(reason)))?;
        let (candidate, evidence_deadline) = self
            .assess(input, portfolio)
            .map_err(IntentError::Rejected)?;
        if candidate != reserved_candidate {
            return Err(IntentError::Changed);
        }
        let pending = self.pending.as_mut().ok_or(IntentError::UnknownIntent)?;
        pending.checked_version = Some(portfolio.version);
        if let Some(level_sequence) = candidate.level_sequence {
            self.last_authorized_level = Some(level_sequence);
        }
        Ok(original_deadline.min(evidence_deadline))
    }

    /// Discard a reservation that has never passed authorization for an order attempt.
    pub fn release_unsubmitted(&mut self, id: IntentId) -> Result<(), IntentError> {
        if self.reservation(id)?.checked_version.is_some() {
            return Err(IntentError::AwaitingReconciliation);
        }
        self.pending = None;
        Ok(())
    }

    /// Release an authorized intent after a terminal outcome and account reconciliation.
    ///
    /// The caller must establish that this portfolio revision includes all order effects,
    /// or definitive evidence that no order reached the venue. Unknown outcomes stay reserved.
    pub fn settle(
        &mut self,
        id: IntentId,
        reconciled_portfolio_version: u64,
    ) -> Result<(), IntentError> {
        let checked_version = self
            .reservation(id)?
            .checked_version
            .ok_or(IntentError::Unsubmitted)?;
        if reconciled_portfolio_version <= checked_version
            || self
                .last_portfolio
                .as_ref()
                .is_some_and(|portfolio| reconciled_portfolio_version < portfolio.version)
        {
            return Err(IntentError::StaleReconciliation);
        }
        self.min_portfolio_version = reconciled_portfolio_version;
        self.pending = None;
        Ok(())
    }

    fn reservation(&self, id: IntentId) -> Result<&Reservation, IntentError> {
        self.pending
            .as_ref()
            .filter(|pending| pending.intent.id == id)
            .ok_or(IntentError::UnknownIntent)
    }

    fn observe<'a>(
        &mut self,
        input: &PolicyInput<'a>,
    ) -> Result<&'a PortfolioRisk, DataUnavailable> {
        if input.route != &self.config.route {
            return Err(DataUnavailable::Route);
        }
        if input.trigger_received_ns > input.now_ns
            || self.last_now_ns.is_some_and(|last| input.now_ns < last)
        {
            return Err(DataUnavailable::Clock);
        }
        self.last_now_ns = Some(input.now_ns);
        let portfolio = input.portfolio.ok_or(DataUnavailable::Portfolio)?;
        if !fresh(
            input.now_ns,
            portfolio.received_ns,
            self.config.max_portfolio_age_ns,
        ) || portfolio.version < self.min_portfolio_version
            || self.last_portfolio.as_ref().is_some_and(|last| {
                portfolio.version < last.version
                    || (portfolio.version == last.version && portfolio != last)
            })
            || !portfolio.is_consistent()
            || (self.config.collaborative_btc && !portfolio.valid_shared_inventory())
        {
            return Err(DataUnavailable::Portfolio);
        }
        if self.last_portfolio.as_ref() != Some(portfolio) {
            self.last_portfolio = Some(portfolio.clone());
        }
        if let Some(equity) = portfolio.adjusted_equity_quote {
            self.observe_equity(equity);
        }
        let delta = portfolio.net_delta_base;
        if !(self.config.emergency_min_delta_base..=self.config.emergency_max_delta_base)
            .contains(&delta)
        {
            self.emergency = true;
        } else if self.target_band().contains(&delta) {
            self.emergency = false;
        }
        Ok(portfolio)
    }

    fn target_band(&self) -> std::ops::RangeInclusive<i64> {
        if self.config.collaborative_btc && self.emergency {
            -DEFENSIVE_BAND..=DEFENSIVE_BAND
        } else {
            self.config.target_min_delta_base..=self.config.target_max_delta_base
        }
    }

    fn observe_equity(&mut self, value: i64) {
        let equity = self.equity.get_or_insert(EquityHighWater {
            baseline: value,
            peak: value,
            protecting: false,
        });
        if value >= equity.peak {
            equity.peak = value;
            equity.protecting = false;
        }
        let armed = i128::from(equity.peak) - i128::from(equity.baseline)
            >= i128::from(self.config.equity_arm_gain_quote);
        let drawdown = i128::from(equity.peak) - i128::from(value);
        equity.protecting |= armed && drawdown >= i128::from(self.config.equity_giveback_quote);
    }

    fn assess(
        &self,
        input: &PolicyInput<'_>,
        portfolio: &PortfolioRisk,
    ) -> Result<(Candidate, u64), Rejection> {
        let execution = input
            .execution
            .filter(|execution| {
                fresh(
                    input.now_ns,
                    execution.received_ns,
                    self.config.max_execution_age_ns,
                ) && execution.is_consistent()
            })
            .ok_or(Rejection::DataUnavailable(DataUnavailable::Execution))?;
        let mut expires_ns = input
            .trigger_received_ns
            .saturating_add(INTENT_DEADLINE_NS)
            .min(
                portfolio
                    .received_ns
                    .saturating_add(self.config.max_portfolio_age_ns),
            )
            .min(
                execution
                    .received_ns
                    .saturating_add(self.config.max_execution_age_ns),
            );
        let candidate = if self.emergency {
            Candidate {
                side: if portfolio.net_delta_base > *self.target_band().end() {
                    HedgeSide::Sell
                } else {
                    HedgeSide::Buy
                },
                reason: HedgeReason::DeltaEmergency,
                level_sequence: None,
            }
        } else if portfolio.adjusted_equity_quote.is_none() {
            return Err(Rejection::DataUnavailable(DataUnavailable::AdjustedEquity));
        } else if self.equity.is_some_and(|equity| equity.protecting) {
            Candidate {
                side: HedgeSide::Sell,
                reason: HedgeReason::EquityProtection,
                level_sequence: None,
            }
        } else {
            let technical = input
                .technical
                .filter(|technical| {
                    fresh(
                        input.now_ns,
                        technical.received_ns,
                        self.config.max_technical_age_ns,
                    ) && technical.speed_bps_s.is_finite()
                        && (0.0..=100.0).contains(&technical.speed_percentile)
                })
                .ok_or(Rejection::DataUnavailable(DataUnavailable::Technical))?;
            let technical_deadline = technical
                .received_ns
                .saturating_add(self.config.max_technical_age_ns.min(INTENT_DEADLINE_NS));
            expires_ns = expires_ns.min(technical_deadline);
            self.discretionary_candidate(portfolio, technical)
                .map_err(Rejection::NoAction)?
        };
        if input.now_ns > expires_ns {
            return Err(Rejection::NoAction(NoAction::TriggerExpired));
        }
        self.check_limits(portfolio, execution, candidate.side)
            .map_err(Rejection::NoAction)?;
        Ok((candidate, expires_ns))
    }

    fn discretionary_candidate(
        &self,
        portfolio: &PortfolioRisk,
        technical: &TechnicalSignal,
    ) -> Result<Candidate, NoAction> {
        if technical.speed_percentile < self.config.min_speed_percentile {
            return Err(NoAction::NoConfluence);
        }
        let (side, reason) = match technical.level {
            LevelSignal::BullishReversal if technical.speed_bps_s > 0.0 => {
                (HedgeSide::Buy, HedgeReason::HedgeRelease)
            }
            LevelSignal::BearishAcceptance | LevelSignal::BearishRejection
                if technical.speed_bps_s < 0.0 =>
            {
                let reason = if portfolio.net_delta_base > self.config.target_max_delta_base {
                    HedgeReason::Rehedge
                } else {
                    HedgeReason::RangeScalp
                };
                (HedgeSide::Sell, reason)
            }
            _ => return Err(NoAction::NoConfluence),
        };
        if self
            .last_authorized_level
            .is_some_and(|last| technical.level_sequence <= last)
        {
            return Err(NoAction::SignalConsumed);
        }
        Ok(Candidate {
            side,
            reason,
            level_sequence: Some(technical.level_sequence),
        })
    }

    fn check_limits(
        &self,
        portfolio: &PortfolioRisk,
        execution: &ExecutionRisk,
        side: HedgeSide,
    ) -> Result<(), NoAction> {
        if portfolio.outstanding_orders >= self.config.max_open_orders {
            return Err(NoAction::OrderCountLimit);
        }
        if !(execution.min_order_base..=execution.max_order_base).contains(&CLIP_BASE)
            || CLIP_BASE % execution.lot_step_base != 0
        {
            return Err(NoAction::VenueSizeMismatch);
        }
        if execution.clip_notional_quote > self.config.max_clip_notional_quote {
            return Err(NoAction::OrderNotionalLimit);
        }

        let clip = i128::from(CLIP_BASE);
        let delta = i128::from(portfolio.net_delta_base);
        let shared = self.config.collaborative_btc;
        let band = self.target_band();
        let margin_cost = match side {
            HedgeSide::Sell => {
                if !portfolio.has_manual_long_call {
                    return Err(NoAction::NoManualLongCall);
                }
                if portfolio.venue_perp_base > 0 {
                    return Err(NoAction::ExistingLongPerpetual);
                }
                let sell = clip + i128::from(portfolio.outstanding_sell_base);
                // Only confirmed covers free capacity. Pending sells count before the new clip.
                let committed_short = i128::from(portfolio.gross_short_base)
                    + i128::from(portfolio.outstanding_sell_base);
                if shared
                    && (committed_short >= i128::from(BOT_CAP)
                        || i128::from(portfolio.bot_short_base) + sell > i128::from(BOT_CAP))
                {
                    return Err(NoAction::Overwatch);
                }
                if delta - sell < i128::from(*band.start()) {
                    return Err(NoAction::ClipCrossesTarget);
                }
                let cap = if shared {
                    self.config.max_gross_short_base.min(COMBINED_CAP)
                } else {
                    self.config.max_gross_short_base
                };
                if committed_short + clip > i128::from(cap) {
                    return Err(NoAction::PerpInventoryLimit);
                }
                execution.sell_margin_quote
            }
            HedgeSide::Buy => {
                let buy = clip + i128::from(portfolio.outstanding_buy_base);
                if delta + buy > i128::from(*band.end()) {
                    return Err(NoAction::ClipCrossesTarget);
                }
                if (!(shared && self.emergency) && i128::from(portfolio.bot_short_base) < buy)
                    || -i128::from(portfolio.venue_perp_base) < buy
                {
                    return Err(NoAction::InsufficientBotShort);
                }
                execution.buy_margin_quote
            }
        };
        if i128::from(portfolio.available_margin_quote) - i128::from(margin_cost)
            < i128::from(self.config.min_available_margin_quote)
        {
            return Err(NoAction::MarginLimit);
        }
        Ok(())
    }
}

impl PortfolioRisk {
    fn valid_shared_inventory(&self) -> bool {
        let Some(inventory) = self.shared_inventory else {
            return false;
        };
        inventory.manual_short_base >= 0
            && i128::from(inventory.manual_short_base) + i128::from(self.bot_short_base)
                == -i128::from(self.venue_perp_base)
    }

    fn is_consistent(&self) -> bool {
        self.bot_short_base >= 0
            && self.gross_short_base >= self.bot_short_base
            && i128::from(self.gross_short_base) >= -i128::from(self.venue_perp_base)
            && self.outstanding_sell_base >= 0
            && self.outstanding_buy_base >= 0
            && (self.outstanding_orders > 0
                || (self.outstanding_sell_base == 0 && self.outstanding_buy_base == 0))
    }
}

impl ExecutionRisk {
    fn is_consistent(&self) -> bool {
        self.lot_step_base > 0
            && self.min_order_base > 0
            && self.max_order_base >= self.min_order_base
            && self.clip_notional_quote > 0
            && self.sell_margin_quote >= 0
            && self.buy_margin_quote >= 0
    }
}

fn fresh(now_ns: u64, received_ns: u64, max_age_ns: u64) -> bool {
    now_ns
        .checked_sub(received_ns)
        .is_some_and(|age| age <= max_age_ns)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = (1 << 53) + 1;

    fn config() -> HedgeConfig {
        HedgeConfig {
            route: HedgeRoute {
                venue: "simulated_paradex".into(),
                market: "BTC-USD-PERP".into(),
                underlying: "BTC".into(),
                quote_currency: "USD".into(),
            },
            collaborative_btc: false,
            target_min_delta_base: 0,
            target_max_delta_base: 2 * CLIP_BASE,
            emergency_min_delta_base: -2 * CLIP_BASE,
            emergency_max_delta_base: 5 * CLIP_BASE,
            equity_arm_gain_quote: 500,
            equity_giveback_quote: 200,
            min_available_margin_quote: 100,
            max_clip_notional_quote: 1_000,
            max_gross_short_base: 10 * CLIP_BASE,
            max_open_orders: 2,
            max_portfolio_age_ns: 1_000_000_000,
            max_execution_age_ns: 1_000_000_000,
            max_technical_age_ns: 1_000_000_000,
            min_speed_percentile: 80.0,
        }
    }

    fn portfolio() -> PortfolioRisk {
        PortfolioRisk {
            received_ns: NOW,
            version: 1,
            net_delta_base: 2 * CLIP_BASE,
            has_manual_long_call: true,
            adjusted_equity_quote: Some(1_000),
            available_margin_quote: 400,
            venue_perp_base: -2 * CLIP_BASE,
            gross_short_base: 2 * CLIP_BASE,
            bot_short_base: 2 * CLIP_BASE,
            shared_inventory: None,
            outstanding_orders: 0,
            outstanding_sell_base: 0,
            outstanding_buy_base: 0,
        }
    }

    fn execution() -> ExecutionRisk {
        ExecutionRisk {
            received_ns: NOW,
            lot_step_base: CLIP_BASE / 10,
            min_order_base: CLIP_BASE / 10,
            max_order_base: 100 * CLIP_BASE,
            clip_notional_quote: 500,
            sell_margin_quote: 150,
            buy_margin_quote: 50,
        }
    }

    fn technical(level: LevelSignal, speed_bps_s: f64) -> TechnicalSignal {
        TechnicalSignal {
            received_ns: NOW,
            level_sequence: 1,
            level,
            speed_bps_s,
            speed_percentile: 90.0,
        }
    }

    fn intent(decision: Decision) -> HedgeIntent {
        let Decision::Intent(intent) = decision else {
            panic!("expected intent, got {decision:?}")
        };
        intent
    }

    #[test]
    fn bearish_level_requires_matching_speed_and_rehedges_with_an_exact_clip() {
        let config = config();
        let mut policy = HedgePolicy::new(config.clone(), 31).unwrap();
        let portfolio = PortfolioRisk {
            net_delta_base: 3 * CLIP_BASE,
            ..portfolio()
        };
        let wrong_speed = technical(LevelSignal::BearishAcceptance, 2.0);
        let mut input = PolicyInput {
            route: &config.route,
            now_ns: NOW,
            trigger_received_ns: NOW,
            portfolio: Some(&portfolio),
            execution: Some(&execution()),
            technical: Some(&wrong_speed),
        };
        assert_eq!(
            policy.evaluate(&input),
            Decision::NoAction(NoAction::NoConfluence)
        );

        let right_speed = technical(LevelSignal::BearishAcceptance, -2.0);
        input.technical = Some(&right_speed);
        let reserved = intent(policy.evaluate(&input));
        assert_eq!(reserved.reason, HedgeReason::Rehedge);
        assert_eq!(reserved.side, HedgeSide::Sell);
        assert_eq!(reserved.quantity_base, CLIP_BASE);
        assert_eq!(reserved.id.run_id, 31);
    }

    #[test]
    fn bullish_release_is_reduce_only_and_reserves_room_for_outstanding_buys() {
        let config = config();
        let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
        let portfolio = PortfolioRisk {
            net_delta_base: CLIP_BASE,
            outstanding_orders: 1,
            outstanding_buy_base: 1,
            ..portfolio()
        };
        let mut input = PolicyInput {
            route: &config.route,
            now_ns: NOW,
            trigger_received_ns: NOW,
            portfolio: Some(&portfolio),
            execution: Some(&execution()),
            technical: Some(&technical(LevelSignal::BullishReversal, 1.0)),
        };
        assert_eq!(
            policy.evaluate(&input),
            Decision::NoAction(NoAction::ClipCrossesTarget)
        );

        let no_pending_buys = PortfolioRisk {
            version: 2,
            outstanding_orders: 0,
            outstanding_buy_base: 0,
            ..portfolio
        };
        input.portfolio = Some(&no_pending_buys);
        let reserved = intent(policy.evaluate(&input));
        assert_eq!(reserved.reason, HedgeReason::HedgeRelease);
        assert_eq!(reserved.side, HedgeSide::Buy);
        assert!(reserved.reduce_only);
    }

    #[test]
    fn equity_protection_arms_after_gain_and_latches_after_giveback() {
        let config = config();
        let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
        let first = portfolio();
        let high = PortfolioRisk {
            version: 2,
            adjusted_equity_quote: Some(1_500),
            ..first.clone()
        };
        let drawdown = PortfolioRisk {
            version: 3,
            adjusted_equity_quote: Some(1_300),
            ..first.clone()
        };
        let partial_recovery = PortfolioRisk {
            version: 4,
            adjusted_equity_quote: Some(1_450),
            ..first.clone()
        };
        let new_peak = PortfolioRisk {
            version: 5,
            adjusted_equity_quote: Some(1_600),
            ..first.clone()
        };
        let mut input = PolicyInput {
            route: &config.route,
            now_ns: NOW,
            trigger_received_ns: NOW,
            portfolio: Some(&first),
            execution: Some(&execution()),
            technical: None,
        };
        assert_eq!(
            policy.evaluate(&input),
            Decision::DataUnavailable(DataUnavailable::Technical)
        );
        input.portfolio = Some(&high);
        assert_eq!(
            policy.evaluate(&input),
            Decision::DataUnavailable(DataUnavailable::Technical)
        );

        for protected in [&drawdown, &partial_recovery] {
            input.portfolio = Some(protected);
            let reserved = intent(policy.evaluate(&input));
            assert_eq!(reserved.reason, HedgeReason::EquityProtection);
            assert_eq!(reserved.side, HedgeSide::Sell);
            policy.release_unsubmitted(reserved.id).unwrap();
        }
        input.portfolio = Some(&new_peak);
        assert_eq!(
            policy.evaluate(&input),
            Decision::DataUnavailable(DataUnavailable::Technical)
        );
    }

    #[test]
    fn delta_emergency_uses_no_technical_or_equity_data_but_checks_margin() {
        let config = config();
        let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
        let emergency = PortfolioRisk {
            net_delta_base: 6 * CLIP_BASE,
            adjusted_equity_quote: None,
            available_margin_quote: 249,
            ..portfolio()
        };
        let within_emergency_bounds = PortfolioRisk {
            version: 2,
            net_delta_base: 4 * CLIP_BASE,
            available_margin_quote: 250,
            ..emergency.clone()
        };
        let mut input = PolicyInput {
            route: &config.route,
            now_ns: NOW,
            trigger_received_ns: NOW,
            portfolio: Some(&emergency),
            execution: Some(&execution()),
            technical: None,
        };
        assert_eq!(
            policy.evaluate(&input),
            Decision::NoAction(NoAction::MarginLimit)
        );
        input.portfolio = Some(&within_emergency_bounds);
        assert_eq!(
            intent(policy.evaluate(&input)).reason,
            HedgeReason::DeltaEmergency
        );
    }

    #[test]
    fn reserves_one_intent_and_requires_new_reconciled_portfolio_before_releasing() {
        let config = config();
        let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
        let portfolio = portfolio();
        let mut input = PolicyInput {
            route: &config.route,
            now_ns: NOW,
            trigger_received_ns: NOW,
            portfolio: Some(&portfolio),
            execution: Some(&execution()),
            technical: Some(&technical(LevelSignal::BearishRejection, -1.0)),
        };
        let reserved = intent(policy.evaluate(&input));
        assert_eq!(reserved.reason, HedgeReason::RangeScalp);
        assert_eq!(
            policy.evaluate(&input),
            Decision::NoAction(NoAction::IntentPending)
        );
        assert_eq!(policy.settle(reserved.id, 2), Err(IntentError::Unsubmitted));

        input.now_ns = reserved.expires_ns;
        policy.authorize_submission(reserved.id, &input).unwrap();
        assert_eq!(
            policy.release_unsubmitted(reserved.id),
            Err(IntentError::AwaitingReconciliation)
        );
        input.now_ns += 1;
        assert_eq!(
            policy.evaluate(&input),
            Decision::NoAction(NoAction::IntentPending)
        );
        assert_eq!(
            policy.settle(reserved.id, 1),
            Err(IntentError::StaleReconciliation)
        );
        policy.settle(reserved.id, 2).unwrap();
        assert_eq!(
            policy.evaluate(&input),
            Decision::DataUnavailable(DataUnavailable::Portfolio)
        );
        let reconciled = PortfolioRisk {
            version: 2,
            ..portfolio
        };
        input.portfolio = Some(&reconciled);
        input.now_ns = NOW + INTENT_DEADLINE_NS + 1;
        assert_eq!(
            policy.evaluate(&input),
            Decision::NoAction(NoAction::SignalConsumed)
        );
    }

    #[test]
    fn final_check_rejects_updated_inventory_caps_and_expired_reservations() {
        let config = config();
        let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
        let portfolio = portfolio();
        let mut input = PolicyInput {
            route: &config.route,
            now_ns: NOW + 300_000_000,
            trigger_received_ns: NOW + 100_000_000,
            portfolio: Some(&portfolio),
            execution: Some(&execution()),
            technical: Some(&technical(LevelSignal::BearishRejection, -1.0)),
        };
        let reserved = intent(policy.evaluate(&input));
        assert_eq!(reserved.expires_ns, NOW + INTENT_DEADLINE_NS);
        let limited = PortfolioRisk {
            version: 2,
            gross_short_base: config.max_gross_short_base,
            ..portfolio
        };
        input.portfolio = Some(&limited);
        assert_eq!(
            policy.authorize_submission(reserved.id, &input),
            Err(IntentError::Rejected(Rejection::NoAction(
                NoAction::PerpInventoryLimit
            )))
        );
        input.now_ns = reserved.expires_ns + 1;
        assert_eq!(
            policy.authorize_submission(reserved.id, &input),
            Err(IntentError::Expired)
        );
        policy.release_unsubmitted(reserved.id).unwrap();
    }

    #[test]
    fn each_required_evidence_expiry_can_cap_the_reservation_deadline() {
        let portfolio = portfolio();
        let execution = execution();
        let technical = technical(LevelSignal::BearishRejection, -1.0);
        for (max_portfolio_age_ns, max_execution_age_ns, max_technical_age_ns) in
            [(40, 100, 100), (100, 40, 100), (100, 100, 40)]
        {
            let config = HedgeConfig {
                max_portfolio_age_ns,
                max_execution_age_ns,
                max_technical_age_ns,
                ..config()
            };
            let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
            let reserved = intent(policy.evaluate(&PolicyInput {
                route: &config.route,
                now_ns: NOW + 30,
                trigger_received_ns: NOW + 30,
                portfolio: Some(&portfolio),
                execution: Some(&execution),
                technical: Some(&technical),
            }));
            assert_eq!(reserved.expires_ns, NOW + 40);
        }
    }

    #[test]
    fn submission_deadline_respects_both_the_reservation_and_revalidated_evidence() {
        let config = HedgeConfig {
            max_execution_age_ns: 50,
            ..config()
        };
        let portfolio = portfolio();
        let execution = execution();
        let technical = technical(LevelSignal::BearishRejection, -1.0);
        for (received_ns, expected_deadline) in [(NOW - 10, NOW + 40), (NOW + 10, NOW + 50)] {
            let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
            let initial = PolicyInput {
                route: &config.route,
                now_ns: NOW,
                trigger_received_ns: NOW,
                portfolio: Some(&portfolio),
                execution: Some(&execution),
                technical: Some(&technical),
            };
            let reserved = intent(policy.evaluate(&initial));
            let latest = ExecutionRisk {
                received_ns,
                ..execution.clone()
            };
            let revalidated = PolicyInput {
                now_ns: NOW + 10,
                trigger_received_ns: NOW + 10,
                execution: Some(&latest),
                ..initial
            };
            assert_eq!(
                policy.authorize_submission(reserved.id, &revalidated),
                Ok(expected_deadline)
            );
        }
    }

    #[test]
    fn stale_or_future_portfolio_fails_closed() {
        let config = config();
        let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
        let future = PortfolioRisk {
            received_ns: NOW + 1,
            ..portfolio()
        };
        let stale = PortfolioRisk {
            received_ns: NOW - config.max_portfolio_age_ns - 1,
            ..portfolio()
        };
        for portfolio in [&future, &stale] {
            assert_eq!(
                policy.evaluate(&PolicyInput {
                    route: &config.route,
                    now_ns: NOW,
                    trigger_received_ns: NOW,
                    portfolio: Some(portfolio),
                    execution: Some(&execution()),
                    technical: Some(&technical(LevelSignal::BearishRejection, -1.0)),
                }),
                Decision::DataUnavailable(DataUnavailable::Portfolio)
            );
        }
    }

    #[test]
    fn emergency_still_requires_manual_long_call_and_compatible_venue_lot() {
        let config = config();
        let mut policy = HedgePolicy::new(config.clone(), 0).unwrap();
        let no_calls = PortfolioRisk {
            net_delta_base: 7 * CLIP_BASE,
            has_manual_long_call: false,
            ..portfolio()
        };
        let mut input = PolicyInput {
            route: &config.route,
            now_ns: NOW,
            trigger_received_ns: NOW,
            portfolio: Some(&no_calls),
            execution: Some(&execution()),
            technical: None,
        };
        assert_eq!(
            policy.evaluate(&input),
            Decision::NoAction(NoAction::NoManualLongCall)
        );

        let incompatible = ExecutionRisk {
            lot_step_base: CLIP_BASE + 1,
            ..execution()
        };
        let calls = PortfolioRisk {
            version: 2,
            has_manual_long_call: true,
            ..no_calls
        };
        input.portfolio = Some(&calls);
        input.execution = Some(&incompatible);
        assert_eq!(
            policy.evaluate(&input),
            Decision::NoAction(NoAction::VenueSizeMismatch)
        );
    }

    #[test]
    fn all_policy_configuration_is_explicit() {
        let mut value = serde_json::to_value(config()).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("equity_giveback_quote");
        assert!(serde_json::from_value::<HedgeConfig>(value).is_err());
    }

    fn shared_config() -> HedgeConfig {
        HedgeConfig {
            collaborative_btc: true,
            max_gross_short_base: 40 * CLIP_BASE,
            ..config()
        }
    }

    fn shared_position(bot: i64, manual: i64, delta: i64) -> PortfolioRisk {
        PortfolioRisk {
            net_delta_base: delta,
            bot_short_base: bot * CLIP_BASE,
            gross_short_base: (bot + manual) * CLIP_BASE,
            venue_perp_base: -(bot + manual) * CLIP_BASE,
            shared_inventory: Some(SharedInventory {
                manual_short_base: manual * CLIP_BASE,
            }),
            ..portfolio()
        }
    }

    fn decide(config: HedgeConfig, position: &PortfolioRisk) -> Decision {
        HedgePolicy::new(config.clone(), 1)
            .unwrap()
            .evaluate(&PolicyInput {
                route: &config.route,
                now_ns: NOW,
                trigger_received_ns: NOW,
                portfolio: Some(position),
                execution: Some(&execution()),
                technical: Some(&technical(LevelSignal::BullishReversal, 1.0)),
            })
    }

    #[test]
    fn shared_emergency_can_cover_manual_shorts_only_with_confirmed_ownership() {
        let mut position = shared_position(0, 20, -4 * CLIP_BASE);
        let cover = intent(decide(shared_config(), &position));
        assert_eq!(cover.reason, HedgeReason::DeltaEmergency);
        assert!(cover.reduce_only);
        assert_eq!(cover.quantity_base, CLIP_BASE);
        assert_eq!(
            decide(config(), &position),
            Decision::NoAction(NoAction::InsufficientBotShort)
        );
        position.net_delta_base = 0;
        assert_eq!(
            decide(shared_config(), &position),
            Decision::NoAction(NoAction::InsufficientBotShort)
        );
        position.net_delta_base = -4 * CLIP_BASE;
        position.venue_perp_base += 1;
        assert_eq!(
            decide(shared_config(), &position),
            Decision::DataUnavailable(DataUnavailable::Portfolio)
        );
        position.shared_inventory = None;
        assert_eq!(
            decide(shared_config(), &position),
            Decision::DataUnavailable(DataUnavailable::Portfolio)
        );
    }

    #[test]
    fn shared_overwatch_ends_below_combined_threshold_without_going_flat() {
        let config = shared_config();
        let mut policy = HedgePolicy::new(config.clone(), 1).unwrap();
        for (version, bot, manual) in [(1, 10, 20), (2, 0, 10), (3, 4, 6), (4, 4, 5)] {
            let mut position = shared_position(bot, manual, 7 * CLIP_BASE);
            position.version = version;
            let result = policy.evaluate(&PolicyInput {
                route: &config.route,
                now_ns: NOW,
                trigger_received_ns: NOW,
                portfolio: Some(&position),
                execution: Some(&execution()),
                technical: None,
            });
            if version < 4 {
                assert_eq!(result, Decision::NoAction(NoAction::Overwatch));
            } else {
                let order = intent(result);
                assert_eq!(
                    (order.side, order.quantity_base),
                    (HedgeSide::Sell, CLIP_BASE)
                );
            }
        }
    }

    #[test]
    fn shared_overwatch_reserves_pending_sells_and_rechecks_before_submission() {
        let config = shared_config();
        let mut policy = HedgePolicy::new(config.clone(), 1).unwrap();
        let mut position = shared_position(4, 5, 7 * CLIP_BASE);
        let input = PolicyInput {
            route: &config.route,
            now_ns: NOW,
            trigger_received_ns: NOW,
            portfolio: Some(&position),
            execution: Some(&execution()),
            technical: None,
        };
        let order = intent(policy.evaluate(&input));
        let changed = PortfolioRisk {
            version: 2,
            outstanding_orders: 1,
            outstanding_sell_base: CLIP_BASE,
            ..position.clone()
        };
        assert_eq!(
            policy.authorize_submission(
                order.id,
                &PolicyInput {
                    portfolio: Some(&changed),
                    ..input
                }
            ),
            Err(IntentError::Rejected(Rejection::NoAction(
                NoAction::Overwatch
            )))
        );
        position = shared_position(9, 0, 7 * CLIP_BASE);
        position.outstanding_orders = 1;
        position.outstanding_sell_base = 1;
        assert_eq!(
            decide(shared_config(), &position),
            Decision::NoAction(NoAction::Overwatch)
        );
    }

    #[test]
    fn shared_defense_cannot_cross_opposite_edge_even_inside_normal_band() {
        let config = shared_config();
        let mut policy = HedgePolicy::new(config.clone(), 1).unwrap();
        for (version, delta, expected) in [
            (1, -4 * CLIP_BASE, None),
            (2, -CLIP_BASE / 2, Some(NoAction::ClipCrossesTarget)),
            (3, -CLIP_BASE + DEFENSIVE_BAND, None),
        ] {
            let mut position = shared_position(0, 20, delta);
            position.version = version;
            let result = policy.evaluate(&PolicyInput {
                route: &config.route,
                now_ns: NOW,
                trigger_received_ns: NOW,
                portfolio: Some(&position),
                execution: Some(&execution()),
                technical: None,
            });
            if let Some(reason) = expected {
                assert_eq!(result, Decision::NoAction(reason));
            } else {
                policy.release_unsubmitted(intent(result).id).unwrap();
            }
        }
    }
}
