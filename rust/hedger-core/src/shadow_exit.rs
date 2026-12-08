//! Cost-aware observations of a first buyback clip in a perpetual short episode.
//!
//! The advisor values only the observed FIFO episode and explicitly supplied
//! costs. Its proposal records a sampled recovery crossing for diagnostics.

use serde::{Deserialize, Serialize};

use crate::hedge_episode::{EpisodeStatus, ObservedEpisode};
use crate::hedge_policy::BASE_ATOMS_PER_UNIT;
use crate::hedge_profit::ProfitScope;

/// Maximum age of an account or book observation used by the advisor.
pub const MAX_EVIDENCE_AGE_NS: u64 = 15 * crate::NS;
/// Maximum retained ask depth accepted for one assessment.
pub const MAX_ASK_LEVELS: usize = 4_096;
const FEE_PARTS: i128 = 1_000_000_000;
const BASIS_POINTS: i128 = 10_000;

/// Normalized outright ask depth in the same fixed-point units as the observed episode.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AskLevel {
    /// Quote atoms per whole base unit.
    pub price_quote: i64,
    /// Available base atoms at this level.
    pub quantity_base: i64,
}

/// One read-only observation of close costs and account context.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowEvidence {
    /// Venue, account, market, and quote currency of each input.
    pub scope: ProfitScope,
    /// Local wall timestamp at assessment, in nanoseconds.
    pub as_of_wall_ns: u64,
    /// Wall timestamp of the source book, in nanoseconds.
    pub book_source_wall_ns: Option<u64>,
    /// Source-book age at assessment, in nanoseconds.
    pub book_age_ns: Option<u64>,
    /// Whether adapter-side validity and freshness checks passed.
    pub book_fresh: bool,
    /// Best bid in quote atoms per whole base unit, used to validate the book.
    pub best_bid_price_quote: Option<i64>,
    /// Positive outright asks in strictly increasing price order.
    pub asks: Vec<AskLevel>,
    /// Fresh perpetual mark used by the matching episode snapshot.
    pub mark_price_quote: Option<i64>,
    /// Assumed scoped taker fee as a fraction in parts per billion.
    pub taker_fee_ppb: Option<i64>,
    /// Current fee basis, e.g. the index, in quote atoms per whole base unit.
    pub fee_basis_price_quote: Option<i64>,
    /// Minimum fee per fill in quote atoms.
    pub minimum_fee_quote: Option<i64>,
    /// Fee rounding increment in quote atoms.
    pub fee_quantum_quote: Option<i64>,
    /// Whether the caller can use these fee assumptions in a scoped shadow estimate.
    pub fee_verified: bool,
    /// Native order size increment in base atoms.
    pub lot_step_base: Option<i64>,
    /// Native minimum order quantity in base atoms.
    pub min_order_base: Option<i64>,
    /// Cumulative signed funding for this episode in quote atoms. Positive is a credit.
    pub funding_quote: Option<i64>,
    /// Whether funding is attributable to this episode through the observation.
    pub funding_verified: bool,
    /// Current whole-portfolio net delta in whole base units.
    pub current_net_delta: Option<f64>,
    /// Current required margin in quote atoms.
    pub current_required_margin_quote: Option<i64>,
    /// Current available margin in quote atoms.
    pub current_available_margin_quote: Option<i64>,
    /// Current margin equity in quote atoms.
    pub current_margin_equity_quote: Option<i64>,
    /// Required margin after the hypothetical clip, in quote atoms, if supplied.
    pub projected_required_margin_quote: Option<i64>,
    /// Available margin after the hypothetical clip, in quote atoms, if supplied.
    pub projected_available_margin_quote: Option<i64>,
    /// Margin equity after the hypothetical clip, in quote atoms, if supplied.
    pub projected_margin_equity_quote: Option<i64>,
}

/// Current state of the economic assessment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShadowStatus {
    /// Waiting for an active observed short.
    AwaitingEpisode,
    /// Current evidence prevents testing a crossing.
    Blocked,
    /// No verified negative marked observation has supplied a recovery target.
    AwaitingLoss,
    /// The validated liquidation estimate is below the observed recovery target.
    BelowTarget,
    /// A new below-to-above crossing is needed.
    AwaitingFreshCrossing,
    /// A new shadow proposal was recorded against this observation.
    Proposed,
    /// A proposal has already been recorded for the active episode.
    AlreadyProposed,
}

/// Economic or data conditions that block proposal evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShadowReason {
    /// No current observed short is available.
    NoActiveShort,
    /// The episode has a detected break in observed history.
    HistoryDiscontinuity,
    /// Observed fills and scoped position await reconciliation.
    PositionUnreconciled,
    /// A matching, current mark is unavailable.
    MarkUnavailable,
    /// Input belongs to another scope.
    ScopeMismatch,
    /// The observation's revision or clock did not advance consistently.
    StaleRevision,
    /// Account or observation time is missing, expired, or in the future.
    StaleAccount,
    /// The fee amount on one or more observed fills is unavailable.
    MissingActualFees,
    /// Cumulative episode funding is unavailable or cannot be attributed.
    UnverifiedFunding,
    /// The scoped taker fee or its calculation inputs are unavailable.
    UnverifiedTakerFee,
    /// Required book evidence, including both best prices, is unavailable.
    BookUnavailable,
    /// The book observation expired or was rejected as stale by its source.
    StaleBook,
    /// Book levels, prices, or timestamps are inconsistent.
    InvalidBook,
    /// The observed market depth cannot cover the entire short.
    InsufficientWholeDepth,
    /// The observed market depth cannot cover the exact clip.
    InsufficientClipDepth,
    /// The observed clip exceeds the configured slippage cap.
    ClipSlippageExceeded,
    /// The hypothetical FIFO buyback earns no profit after its estimated taker fee.
    UnprofitableClip,
    /// Native lot metadata is absent or invalid.
    MissingLotMetadata,
    /// The exact clip does not meet minimum or increment requirements.
    InvalidClipLot,
    /// The full short does not match the native lot increment.
    InvalidWholeLot,
    /// The short is smaller than the exact configured clip.
    InsufficientShort,
    /// Scoped outstanding orders could change the observed position.
    OutstandingOrders,
    /// The book source must follow the most recent observed fill.
    AwaitingPostFillBook,
    /// Amounts cannot be represented in the available fixed-point units.
    ArithmeticOverflow,
}

/// Execution checks that are outside this observed-only assessment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionBlocker {
    /// The observed history lacks fill-completeness certification.
    FillHistoryUncertified,
    /// Operator execution limits are unavailable to this assessment.
    OperatorLimitsUnverified,
    /// Post-trade margin has no verification for execution.
    PostTradeMarginUnverified,
}

/// Simulated cost and FIFO effect of sweeping the visible asks for a buy.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct CloseEstimate {
    /// Base atoms bought in the hypothetical sweep.
    pub quantity_base: i64,
    /// Total sweep notional, rounded up in quote atoms.
    pub notional_quote: i64,
    /// Conservative estimate of the hypothetical taker fee in quote atoms.
    pub taker_fee_quote: Option<i64>,
    /// Hypothetical cash outflow including the estimated fee in quote atoms.
    pub total_cost_quote: Option<i64>,
    /// Volume-weighted average execution price, rounded up in quote atoms.
    pub average_price_quote: i64,
    /// Worst consumed ask in quote atoms per whole base unit.
    pub worst_price_quote: i64,
    /// Volume-weighted price impact over the best ask, rounded up to basis points.
    pub average_impact_bps: i64,
    /// Price impact of the worst consumed ask, rounded up to basis points.
    pub worst_impact_bps: i64,
    /// Whether the worst consumed price is within the configured slippage cap.
    pub within_slippage_cap: bool,
    /// FIFO entry proceeds less sweep notional; unavailable without reconciled history.
    pub gross_pnl_quote: Option<i64>,
    /// FIFO gross PnL less the hypothetical taker fee, in quote atoms.
    pub pnl_after_taker_fee_quote: Option<i64>,
    /// Short magnitude remaining after the hypothetical buy, in base atoms.
    pub remaining_short_base: i64,
    /// Portfolio net delta after covering this quantity, if current delta is supplied.
    pub post_cover_net_delta: Option<f64>,
}

/// The episode and evidence at which a sampled shadow crossing was observed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ObservedShadowProposal {
    /// Identifier of the observed short episode.
    pub episode_id: u64,
    /// Assessment revision that recorded the crossing.
    pub revision: u64,
    /// Wall-clock assessment time in nanoseconds.
    pub observed_wall_ns: u64,
    /// Exact base-atom quantity used for the hypothetical cover.
    pub quantity_base: i64,
    /// Positive magnitude of the observed worst marked net PnL.
    pub recovery_target_quote: i64,
    /// Estimated whole-episode liquidation PnL at the crossing, in quote atoms.
    pub net_liquidation_quote: i64,
}

/// An observed-only assessment and optional sampled proposal for display.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ShadowAssessment {
    /// Input revision examined by this assessment.
    pub revision: u64,
    /// Identifier of the current observed episode, if any.
    pub episode_id: Option<u64>,
    /// Assessment wall-clock time in nanoseconds.
    pub as_of_wall_ns: u64,
    /// Current economic assessment state.
    pub status: ShadowStatus,
    /// Current economic or evidence blockers.
    pub reasons: Vec<ShadowReason>,
    /// Execution checks that remain unresolved.
    pub execution_blockers: [ExecutionBlocker; 3],
    /// Always true for this assessment type.
    pub shadow_only: bool,
    /// Always false for this assessment type.
    pub orders_enabled: bool,
    /// Configured exact hypothetical clip in base atoms.
    pub clip_base: i64,
    /// Configured maximum slippage of the worst swept ask, in basis points.
    pub max_slippage_bps: u32,
    /// Marked episode PnL after actual observed fees and attributed funding.
    pub net_pnl_quote: Option<i64>,
    /// Episode PnL after sweeping the whole short and paying its hypothetical fee.
    pub net_liquidation_quote: Option<i64>,
    /// Worst sampled marked PnL after actual fees and attributed funding.
    pub worst_net_pnl_quote: Option<i64>,
    /// Positive magnitude of the worst sampled marked net loss.
    pub recovery_target_quote: Option<i64>,
    /// Loss magnitude observed from marked PnL without funding.
    pub provisional_recovery_quote: Option<i64>,
    /// Known cumulative actual fill fees in quote atoms.
    pub actual_fees_quote: Option<i64>,
    /// Verified signed cumulative episode funding in quote atoms.
    pub funding_quote: Option<i64>,
    /// Assumed hypothetical taker fee rate in parts per billion.
    pub taker_fee_ppb: Option<i64>,
    /// Accepted fee basis in quote atoms per whole base unit.
    pub fee_basis_price_quote: Option<i64>,
    /// Accepted minimum fee per fill in quote atoms.
    pub minimum_fee_quote: Option<i64>,
    /// Accepted fee rounding increment in quote atoms.
    pub fee_quantum_quote: Option<i64>,
    /// Wall timestamp of the book source, in nanoseconds.
    pub book_source_wall_ns: Option<u64>,
    /// Book age at this assessment, in nanoseconds.
    pub book_age_ns: Option<u64>,
    /// Best bid in quote atoms per whole base unit.
    pub best_bid_price_quote: Option<i64>,
    /// Best ask in quote atoms per whole base unit.
    pub best_ask_price_quote: Option<i64>,
    /// Ask minus bid relative to best bid, rounded up in basis points.
    pub spread_bps: Option<i64>,
    /// Native order lot step in base atoms, when supplied.
    pub lot_step_base: Option<i64>,
    /// Native minimum order size in base atoms, when supplied.
    pub min_order_base: Option<i64>,
    /// Current portfolio net delta in whole base units, when supplied.
    pub current_net_delta: Option<f64>,
    /// Current required margin in quote atoms, when supplied.
    pub current_required_margin_quote: Option<i64>,
    /// Current available margin in quote atoms, when supplied.
    pub current_available_margin_quote: Option<i64>,
    /// Current margin equity in quote atoms, when supplied.
    pub current_margin_equity_quote: Option<i64>,
    /// Hypothetical clip's projected required margin in quote atoms, when supplied.
    pub projected_required_margin_quote: Option<i64>,
    /// Hypothetical clip's projected available margin in quote atoms, when supplied.
    pub projected_available_margin_quote: Option<i64>,
    /// Hypothetical clip's projected margin equity in quote atoms, when supplied.
    pub projected_margin_equity_quote: Option<i64>,
    /// Sweep estimate for the full current observed short.
    pub whole_close: Option<CloseEstimate>,
    /// Sweep estimate for the exact hypothetical clip.
    pub clip: Option<CloseEstimate>,
    /// A new proposal recorded by this revision, if any.
    pub proposal: Option<ObservedShadowProposal>,
}

impl ShadowAssessment {
    fn new(as_of_wall_ns: u64, revision: u64, clip_base: i64, max_slippage_bps: u32) -> Self {
        Self {
            revision,
            episode_id: None,
            as_of_wall_ns,
            status: ShadowStatus::Blocked,
            reasons: Vec::new(),
            execution_blockers: [
                ExecutionBlocker::FillHistoryUncertified,
                ExecutionBlocker::OperatorLimitsUnverified,
                ExecutionBlocker::PostTradeMarginUnverified,
            ],
            shadow_only: true,
            orders_enabled: false,
            clip_base,
            max_slippage_bps,
            net_pnl_quote: None,
            net_liquidation_quote: None,
            worst_net_pnl_quote: None,
            recovery_target_quote: None,
            provisional_recovery_quote: None,
            actual_fees_quote: None,
            funding_quote: None,
            taker_fee_ppb: None,
            fee_basis_price_quote: None,
            minimum_fee_quote: None,
            fee_quantum_quote: None,
            book_source_wall_ns: None,
            book_age_ns: None,
            best_bid_price_quote: None,
            best_ask_price_quote: None,
            spread_bps: None,
            lot_step_base: None,
            min_order_base: None,
            current_net_delta: None,
            current_required_margin_quote: None,
            current_available_margin_quote: None,
            current_margin_equity_quote: None,
            projected_required_margin_quote: None,
            projected_available_margin_quote: None,
            projected_margin_equity_quote: None,
            whole_close: None,
            clip: None,
            proposal: None,
        }
    }

    // A current position and book suffice for execution costs, even if FIFO history broke.
    // Keep profit and proposals unavailable until their separate history checks pass.
    fn quote_diagnostics(&mut self, episode: &ObservedEpisode, evidence: &ShadowEvidence) {
        let Some(snapshot) = episode.latest_snapshot().filter(|snapshot| {
            evidence
                .as_of_wall_ns
                .checked_sub(snapshot.source_wall_ns)
                .is_some_and(|age| age <= MAX_EVIDENCE_AGE_NS)
        }) else {
            self.reasons.push(ShadowReason::StaleAccount);
            return;
        };
        let Some(short) = snapshot
            .position_base
            .checked_neg()
            .filter(|&short| short > 0)
        else {
            return;
        };
        let fee = FeeModel::new(evidence);
        if fee.is_none() {
            self.reasons.push(ShadowReason::UnverifiedTakerFee);
        }
        let clip = eligible_clip(self.clip_base, short, evidence);
        if let Err(reason) = clip {
            self.reasons.push(reason);
        }
        match Book::new(evidence, 0) {
            Ok(book) if book.source_wall_ns > episode.latest_fill_ns() => {
                book.evaluate(episode, short, clip.ok(), fee.as_ref(), self)
            }
            Ok(_) => self.reasons.push(ShadowReason::AwaitingPostFillBook),
            Err(reason) => self.reasons.push(reason),
        }
    }

    fn record_context(&mut self, evidence: &ShadowEvidence) {
        self.book_source_wall_ns = evidence.book_source_wall_ns;
        self.book_age_ns = evidence.book_age_ns;
        self.lot_step_base = evidence.lot_step_base;
        self.min_order_base = evidence.min_order_base;
        self.current_net_delta = evidence.current_net_delta.filter(|delta| delta.is_finite());
        self.current_required_margin_quote = evidence.current_required_margin_quote;
        self.current_available_margin_quote = evidence.current_available_margin_quote;
        self.current_margin_equity_quote = evidence.current_margin_equity_quote;
        self.projected_required_margin_quote = evidence.projected_required_margin_quote;
        self.projected_available_margin_quote = evidence.projected_available_margin_quote;
        self.projected_margin_equity_quote = evidence.projected_margin_equity_quote;
    }
}

struct EpisodeCrossing {
    id: u64,
    fill_count: usize,
    worst_net_quote: Option<i64>,
    below_target_book_ns: Option<u64>,
    proposed: bool,
    last_book_ns: u64,
}

/// Stateful, observed-only assessment of hypothetical buyback economics.
///
/// Feed observations from one scoped episode tracker in increasing revision
/// order. The caller records any observer restart or source interruption as a
/// gap in the observed episode stream.
pub struct ShadowAdvisor {
    clip_base: i64,
    max_slippage_bps: u32,
    last_revision: u64,
    last_as_of_ns: u64,
    scope: Option<ProfitScope>,
    episode: Option<EpisodeCrossing>,
}

impl ShadowAdvisor {
    /// Create a new advisor with an exact base-atom clip and slippage limit.
    #[must_use]
    pub fn new(clip_base: i64, max_slippage_bps: u32) -> Self {
        Self {
            clip_base,
            max_slippage_bps,
            last_revision: 0,
            last_as_of_ns: 0,
            scope: None,
            episode: None,
        }
    }

    /// Advance one observed assessment and record a new crossing at most once per episode.
    ///
    /// Call this when new observations arrive. Readers can display the result
    /// without advancing the advisor.
    #[must_use]
    pub fn observe(
        &mut self,
        episode: &ObservedEpisode,
        evidence: &ShadowEvidence,
        revision: u64,
    ) -> ShadowAssessment {
        let mut assessment = ShadowAssessment::new(
            evidence.as_of_wall_ns,
            revision,
            self.clip_base,
            self.max_slippage_bps,
        );
        if &evidence.scope != episode.scope()
            || self
                .scope
                .as_ref()
                .is_some_and(|scope| scope != episode.scope())
        {
            assessment.reasons.push(ShadowReason::ScopeMismatch);
            return assessment;
        }
        if revision <= self.last_revision || evidence.as_of_wall_ns < self.last_as_of_ns {
            assessment.reasons.push(ShadowReason::StaleRevision);
            return assessment;
        }
        self.last_revision = revision;
        self.last_as_of_ns = evidence.as_of_wall_ns;
        self.scope.get_or_insert_with(|| evidence.scope.clone());
        assessment.record_context(evidence);

        let view = episode.view();
        let Some(active) = view.active else {
            self.episode = None;
            if view.status == EpisodeStatus::Incomplete {
                assessment.reasons.push(ShadowReason::HistoryDiscontinuity);
                assessment.quote_diagnostics(episode, evidence);
            } else if view
                .observed_position_base
                .is_some_and(|position| position < 0)
            {
                assessment.reasons.push(ShadowReason::PositionUnreconciled);
                assessment.quote_diagnostics(episode, evidence);
            } else {
                assessment.status = ShadowStatus::AwaitingEpisode;
                assessment.reasons.push(ShadowReason::NoActiveShort);
            }
            return assessment;
        };
        assessment.episode_id = Some(active.id);
        assessment.provisional_recovery_quote = active.provisional_recovery_quote;

        if self
            .episode
            .as_ref()
            .is_none_or(|state| state.id != active.id)
        {
            self.episode = Some(EpisodeCrossing {
                id: active.id,
                fill_count: active.fill_count,
                worst_net_quote: None,
                below_target_book_ns: None,
                proposed: false,
                last_book_ns: 0,
            });
        }
        let Some(state) = self.episode.as_mut() else {
            return assessment;
        };
        state.record_worst(&mut assessment);
        if !active.history_continuous || view.status == EpisodeStatus::Incomplete {
            state.below_target_book_ns = None;
            assessment.reasons.push(ShadowReason::HistoryDiscontinuity);
            assessment.quote_diagnostics(episode, evidence);
            return assessment;
        }
        if !view.reconciled || view.status == EpisodeStatus::PendingReconciliation {
            state.below_target_book_ns = None;
            assessment.reasons.push(ShadowReason::PositionUnreconciled);
            assessment.quote_diagnostics(episode, evidence);
            return assessment;
        }
        if active.short_base <= 0 {
            state.below_target_book_ns = None;
            assessment.status = ShadowStatus::AwaitingEpisode;
            assessment.reasons.push(ShadowReason::NoActiveShort);
            return assessment;
        }

        if state.fill_count != active.fill_count {
            state.fill_count = active.fill_count;
            state.below_target_book_ns = None;
        }
        let Some(snapshot) = episode.latest_snapshot().filter(|snapshot| {
            evidence
                .as_of_wall_ns
                .checked_sub(snapshot.source_wall_ns)
                .is_some_and(|age| age <= MAX_EVIDENCE_AGE_NS)
        }) else {
            state.below_target_book_ns = None;
            assessment.reasons.push(ShadowReason::StaleAccount);
            return assessment;
        };

        let mark = evidence.mark_price_quote.filter(|&mark| {
            mark > 0
                && view.valuation_fresh
                && snapshot.mark_fresh
                && snapshot.mark_price_quote == Some(mark)
        });
        assessment.actual_fees_quote = active.fees_quote;
        assessment.funding_quote = evidence.funding_quote.filter(|_| evidence.funding_verified);
        let fee_model = FeeModel::new(evidence);
        if let Some(fee) = &fee_model {
            assessment.taker_fee_ppb = Some(fee.rate_ppb);
            assessment.fee_basis_price_quote = Some(fee.basis_price_quote);
            assessment.minimum_fee_quote = Some(fee.minimum_quote);
            assessment.fee_quantum_quote = Some(fee.quantum_quote);
        }
        if mark.is_none() {
            assessment.reasons.push(ShadowReason::MarkUnavailable);
        }
        if assessment.actual_fees_quote.is_none() {
            assessment.reasons.push(ShadowReason::MissingActualFees);
        }
        if assessment.funding_quote.is_none() {
            assessment.reasons.push(ShadowReason::UnverifiedFunding);
        }
        if fee_model.is_none() {
            assessment.reasons.push(ShadowReason::UnverifiedTakerFee);
        }
        if snapshot.outstanding_orders != 0 {
            assessment.reasons.push(ShadowReason::OutstandingOrders);
        }

        if let (Some(mark), Some(funding), Some(_)) =
            (mark, assessment.funding_quote, assessment.actual_fees_quote)
        {
            if let Some(marked) = episode.shadow_marked_net_quote(mark, funding)
                && marked != i64::MIN
            {
                assessment.net_pnl_quote = Some(marked);
                state.worst_net_quote = Some(state.worst_net_quote.unwrap_or(0).min(marked));
                state.record_worst(&mut assessment);
            } else {
                assessment.reasons.push(ShadowReason::ArithmeticOverflow);
            }
        }

        let clip = eligible_clip(self.clip_base, active.short_base, evidence);
        if let Err(reason) = clip {
            assessment.reasons.push(reason);
        }
        match Book::new(evidence, state.last_book_ns) {
            Ok(book) if book.source_wall_ns > episode.latest_fill_ns() => {
                state.last_book_ns = book.source_wall_ns;
                book.evaluate(
                    episode,
                    active.short_base,
                    clip.ok(),
                    fee_model.as_ref(),
                    &mut assessment,
                );
            }
            Ok(_) => assessment.reasons.push(ShadowReason::AwaitingPostFillBook),
            Err(reason) => assessment.reasons.push(reason),
        }
        state.assess_crossing(&mut assessment);
        assessment
    }
}

impl EpisodeCrossing {
    fn record_worst(&self, assessment: &mut ShadowAssessment) {
        assessment.worst_net_pnl_quote = self.worst_net_quote;
        assessment.recovery_target_quote = self
            .worst_net_quote
            .filter(|&worst| worst < 0)
            .map(|worst| -worst);
    }

    fn assess_crossing(&mut self, assessment: &mut ShadowAssessment) {
        if !assessment.reasons.is_empty() {
            self.below_target_book_ns = None;
            return;
        }
        if self.proposed {
            assessment.status = ShadowStatus::AlreadyProposed;
            return;
        }
        let Some(target) = assessment.recovery_target_quote else {
            self.below_target_book_ns = None;
            assessment.status = ShadowStatus::AwaitingLoss;
            return;
        };
        let (Some(net), Some(clip)) = (assessment.net_liquidation_quote, assessment.clip) else {
            self.below_target_book_ns = None;
            return;
        };
        if net < target {
            self.below_target_book_ns = Some(self.last_book_ns);
            assessment.status = ShadowStatus::BelowTarget;
        } else if self
            .below_target_book_ns
            .is_none_or(|below| self.last_book_ns <= below)
        {
            assessment.status = ShadowStatus::AwaitingFreshCrossing;
        } else if clip.pnl_after_taker_fee_quote.is_some_and(|pnl| pnl <= 0) {
            self.below_target_book_ns = None;
            assessment.reasons.push(ShadowReason::UnprofitableClip);
        } else {
            self.below_target_book_ns = None;
            self.proposed = true;
            assessment.status = ShadowStatus::Proposed;
            assessment.proposal = Some(ObservedShadowProposal {
                episode_id: self.id,
                revision: assessment.revision,
                observed_wall_ns: assessment.as_of_wall_ns,
                quantity_base: clip.quantity_base,
                recovery_target_quote: target,
                net_liquidation_quote: net,
            });
        }
    }
}

fn eligible_clip(clip: i64, short: i64, evidence: &ShadowEvidence) -> Result<i64, ShadowReason> {
    let (Some(step), Some(minimum)) = (
        evidence.lot_step_base.filter(|&value| value > 0),
        evidence.min_order_base.filter(|&value| value > 0),
    ) else {
        return Err(ShadowReason::MissingLotMetadata);
    };
    if minimum % step != 0 {
        return Err(ShadowReason::MissingLotMetadata);
    }
    if clip < minimum || clip % step != 0 {
        return Err(ShadowReason::InvalidClipLot);
    }
    if clip > short {
        return Err(ShadowReason::InsufficientShort);
    }
    Ok(clip)
}

struct FeeModel {
    rate_ppb: i64,
    basis_price_quote: i64,
    minimum_quote: i64,
    quantum_quote: i64,
    lot_step_base: i64,
}

impl FeeModel {
    fn new(evidence: &ShadowEvidence) -> Option<Self> {
        if !evidence.fee_verified {
            return None;
        }
        Some(Self {
            rate_ppb: evidence
                .taker_fee_ppb
                .filter(|&rate| (0..=FEE_PARTS).contains(&i128::from(rate)))?,
            basis_price_quote: evidence.fee_basis_price_quote.filter(|&price| price > 0)?,
            minimum_quote: evidence.minimum_fee_quote.filter(|&minimum| minimum >= 0)?,
            quantum_quote: evidence.fee_quantum_quote.filter(|&quantum| quantum > 0)?,
            lot_step_base: evidence.lot_step_base.filter(|&step| step > 0)?,
        })
    }

    fn estimate(&self, sweep: &Sweep) -> Option<i64> {
        // Charging every native lot separately bounds per-fill minimums and
        // rounding. Value each lot at the higher of the fee basis and worst ask.
        let basis = i128::from(self.basis_price_quote.max(sweep.worst_price));
        let quantum = i128::from(self.quantum_quote);
        let fee_per_lot =
            (basis * i128::from(self.lot_step_base)).checked_mul(i128::from(self.rate_ppb))?;
        let rate_quanta = ceil_ratio(
            fee_per_lot,
            i128::from(BASE_ATOMS_PER_UNIT) * FEE_PARTS * quantum,
        )?;
        let minimum_quanta = ceil_ratio(i128::from(self.minimum_quote), quantum)?;
        rate_quanta
            .max(minimum_quanta)
            .checked_mul(self.quantum_quote)?
            .checked_mul(sweep.quantity / self.lot_step_base)
    }
}

struct Book<'a> {
    asks: &'a [AskLevel],
    bid_quote: i64,
    best_ask_quote: i64,
    source_wall_ns: u64,
}

impl<'a> Book<'a> {
    fn new(evidence: &'a ShadowEvidence, last_book_ns: u64) -> Result<Self, ShadowReason> {
        let (Some(source), Some(age), Some(bid), Some(best_ask)) = (
            evidence.book_source_wall_ns,
            evidence.book_age_ns,
            evidence.best_bid_price_quote,
            evidence.asks.first(),
        ) else {
            return Err(ShadowReason::BookUnavailable);
        };
        if !evidence.book_fresh || age > MAX_EVIDENCE_AGE_NS {
            return Err(ShadowReason::StaleBook);
        }
        if source == 0
            || source < last_book_ns
            || evidence.as_of_wall_ns.checked_sub(source) != Some(age)
            || bid <= 0
            || bid >= best_ask.price_quote
            || evidence.asks.len() > MAX_ASK_LEVELS
            || evidence.asks.iter().any(|ask| ask.quantity_base <= 0)
            || evidence
                .asks
                .windows(2)
                .any(|pair| pair[0].price_quote >= pair[1].price_quote)
        {
            return Err(ShadowReason::InvalidBook);
        }
        Ok(Self {
            asks: &evidence.asks,
            bid_quote: bid,
            best_ask_quote: best_ask.price_quote,
            source_wall_ns: source,
        })
    }

    fn evaluate(
        &self,
        episode: &ObservedEpisode,
        short: i64,
        clip: Option<i64>,
        fee_model: Option<&FeeModel>,
        assessment: &mut ShadowAssessment,
    ) {
        assessment.best_bid_price_quote = Some(self.bid_quote);
        assessment.best_ask_price_quote = Some(self.best_ask_quote);
        assessment.spread_bps =
            impact_bps(i128::from(self.best_ask_quote), i128::from(self.bid_quote));
        let estimate = |quantity, insufficient_depth| {
            self.sweep(
                episode,
                quantity,
                fee_model,
                assessment.max_slippage_bps,
                assessment.current_net_delta,
                insufficient_depth,
            )
        };
        if assessment
            .lot_step_base
            .is_some_and(|step| step > 0 && short % step != 0)
        {
            assessment.reasons.push(ShadowReason::InvalidWholeLot);
        } else {
            match estimate(short, ShadowReason::InsufficientWholeDepth) {
                Ok(whole) => assessment.whole_close = Some(whole),
                Err(reason) => assessment.reasons.push(reason),
            }
        }
        if let Some(quantity) = clip {
            match estimate(quantity, ShadowReason::InsufficientClipDepth) {
                Ok(clip) => {
                    if !clip.within_slippage_cap {
                        assessment.reasons.push(ShadowReason::ClipSlippageExceeded);
                    }
                    assessment.clip = Some(clip);
                }
                Err(reason) => assessment.reasons.push(reason),
            }
        }
        if let (Some(whole), Some(funding), Some(_)) = (
            assessment.whole_close,
            assessment.funding_quote,
            assessment.actual_fees_quote,
        ) && let (Some(fee), Some(gross)) = (whole.taker_fee_quote, whole.gross_pnl_quote)
        {
            assessment.net_liquidation_quote =
                episode.shadow_liquidation_net_quote(gross, fee, funding);
            if assessment.net_liquidation_quote.is_none() {
                assessment.reasons.push(ShadowReason::ArithmeticOverflow);
            }
        }
    }

    fn sweep(
        &self,
        episode: &ObservedEpisode,
        quantity: i64,
        fee_model: Option<&FeeModel>,
        max_slippage_bps: u32,
        current_net_delta: Option<f64>,
        insufficient_depth: ShadowReason,
    ) -> Result<CloseEstimate, ShadowReason> {
        let mut remaining = quantity;
        let mut numerator = 0_i128;
        for ask in self.asks {
            let consumed = remaining.min(ask.quantity_base);
            numerator += i128::from(consumed) * i128::from(ask.price_quote);
            remaining -= consumed;
            if remaining == 0 {
                return self
                    .close_estimate(
                        episode,
                        Sweep {
                            quantity,
                            numerator,
                            worst_price: ask.price_quote,
                        },
                        fee_model,
                        max_slippage_bps,
                        current_net_delta,
                    )
                    .ok_or(ShadowReason::ArithmeticOverflow);
            }
        }
        Err(insufficient_depth)
    }

    fn close_estimate(
        &self,
        episode: &ObservedEpisode,
        sweep: Sweep,
        fee_model: Option<&FeeModel>,
        max_slippage_bps: u32,
        current_net_delta: Option<f64>,
    ) -> Option<CloseEstimate> {
        let short = episode.latest_snapshot()?.position_base.checked_neg()?;
        let quantity = i128::from(sweep.quantity);
        let base_atoms = i128::from(BASE_ATOMS_PER_UNIT);
        let notional_quote = ceil_ratio(sweep.numerator, base_atoms)?;
        let preview = episode.preview_cover(sweep.quantity, notional_quote);
        let view = episode.view();
        if preview.is_none()
            && view.reconciled
            && view.active.is_some_and(|active| active.history_continuous)
        {
            return None;
        }
        let fee_quote = match fee_model {
            Some(model) => Some(model.estimate(&sweep)?),
            None => None,
        };
        let (total_cost_quote, pnl_after_taker_fee_quote) = match fee_quote {
            Some(fee) => (
                Some(notional_quote.checked_add(fee)?),
                preview.and_then(|preview| preview.gross_pnl_quote.checked_sub(fee)),
            ),
            None => (None, None),
        };
        let worst_impact_bps = impact_bps(
            i128::from(sweep.worst_price),
            i128::from(self.best_ask_quote),
        )?;
        Some(CloseEstimate {
            quantity_base: sweep.quantity,
            notional_quote,
            taker_fee_quote: fee_quote,
            total_cost_quote,
            average_price_quote: ceil_ratio(sweep.numerator, quantity)?,
            worst_price_quote: sweep.worst_price,
            average_impact_bps: impact_bps(
                sweep.numerator,
                quantity * i128::from(self.best_ask_quote),
            )?,
            worst_impact_bps,
            within_slippage_cap: worst_impact_bps <= i64::from(max_slippage_bps),
            gross_pnl_quote: preview.map(|preview| preview.gross_pnl_quote),
            pnl_after_taker_fee_quote,
            remaining_short_base: short.checked_sub(sweep.quantity)?,
            post_cover_net_delta: current_net_delta
                .map(|delta| delta + sweep.quantity as f64 / BASE_ATOMS_PER_UNIT as f64)
                .filter(|delta| delta.is_finite()),
        })
    }
}

struct Sweep {
    quantity: i64,
    numerator: i128,
    worst_price: i64,
}

fn impact_bps(price: i128, reference: i128) -> Option<i64> {
    ceil_ratio((price - reference).checked_mul(BASIS_POINTS)?, reference)
}

fn ceil_ratio(amount: i128, divisor: i128) -> Option<i64> {
    let rounded = amount / divisor + i128::from(amount % divisor != 0);
    i64::try_from(rounded).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hedge_episode::{EpisodeEvent, EpisodeFill, EpisodeSnapshot};
    use crate::hedge_ledger::FillAttribution;
    use crate::hedge_policy::{CLIP_BASE as CLIP, HedgeSide, QUOTE_ATOMS_PER_UNIT as Q};
    use crate::portfolio::AccountKey;

    const LOT: i64 = CLIP / 100;
    const MARK: i64 = 50_010;
    const BELOW_ASK: i64 = 50_011;
    const ABOVE_ASK: i64 = 49_850;

    fn scope() -> ProfitScope {
        ProfitScope {
            account: AccountKey {
                venue: "thalex".into(),
                account: "test".into(),
            },
            market: "BTC-PERPETUAL".into(),
            quote_currency: "USD".into(),
        }
    }

    fn fill(
        episode: &mut ObservedEpisode,
        time: u64,
        side: HedgeSide,
        size: i64,
        price: i64,
        fee: i64,
    ) {
        episode
            .apply(&EpisodeEvent::Fill(EpisodeFill {
                scope: scope(),
                id: format!("manual-{time}"),
                side,
                quantity_base: size,
                price_quote: price * Q,
                fee_quote: Some(fee),
                source_ns: time,
                origin: FillAttribution::Manual,
            }))
            .unwrap();
    }

    fn snapshot(episode: &mut ObservedEpisode, time: u64, short: i64, mark: i64) {
        episode
            .apply(&EpisodeEvent::Snapshot(EpisodeSnapshot {
                scope: scope(),
                position_base: -short,
                outstanding_orders: 0,
                mark_price_quote: Some(mark * Q),
                mark_fresh: true,
                source_wall_ns: time,
            }))
            .unwrap();
    }

    fn observed_short() -> ObservedEpisode {
        let mut episode = ObservedEpisode::new(scope());
        snapshot(&mut episode, 10, 0, MARK);
        fill(&mut episode, 20, HedgeSide::Sell, 2 * CLIP, 50_000, 500_000);
        snapshot(&mut episode, 30, 2 * CLIP, MARK);
        episode
    }

    fn evidence(book_time: u64, ask: i64) -> ShadowEvidence {
        ShadowEvidence {
            scope: scope(),
            as_of_wall_ns: book_time + 1,
            book_source_wall_ns: Some(book_time),
            book_age_ns: Some(1),
            book_fresh: true,
            best_bid_price_quote: Some((ask - 1) * Q),
            asks: vec![AskLevel {
                price_quote: ask * Q,
                quantity_base: 5 * CLIP,
            }],
            mark_price_quote: Some(MARK * Q),
            taker_fee_ppb: Some(500_000),
            fee_basis_price_quote: Some(50_000 * Q),
            minimum_fee_quote: Some(100),
            fee_quantum_quote: Some(100),
            fee_verified: true,
            lot_step_base: Some(LOT),
            min_order_base: Some(LOT),
            funding_quote: Some(0),
            funding_verified: true,
            current_net_delta: Some(-0.04),
            current_required_margin_quote: Some(100 * Q),
            current_available_margin_quote: Some(500 * Q),
            current_margin_equity_quote: Some(600 * Q),
            projected_required_margin_quote: None,
            projected_available_margin_quote: None,
            projected_margin_equity_quote: None,
        }
    }

    #[test]
    fn fragmented_fee_uses_the_higher_index_or_worst_ask_and_rounds_each_lot() {
        let episode = observed_short();
        let mut evidence = evidence(31, ABOVE_ASK);
        evidence.fee_basis_price_quote = Some(50_200 * Q);
        let estimate = ShadowAdvisor::new(CLIP, 22).observe(&episode, &evidence, 1);
        assert_eq!(estimate.whole_close.unwrap().taker_fee_quote, Some(520_000));

        evidence.fee_basis_price_quote = Some(50_000 * Q);
        evidence.asks[0].quantity_base = LOT;
        evidence.asks.push(AskLevel {
            price_quote: 50_001 * Q,
            quantity_base: 2 * CLIP,
        });
        let estimate = ShadowAdvisor::new(CLIP, 22).observe(&episode, &evidence, 1);
        assert_eq!(estimate.clip.unwrap().taker_fee_quote, Some(260_000));
    }

    #[test]
    fn fragmented_fee_charges_minimum_per_lot_rounded_up_to_fee_quantum() {
        let episode = observed_short();
        let mut evidence = evidence(31, 500);
        evidence.fee_basis_price_quote = Some(500 * Q);
        evidence.minimum_fee_quote = Some(101);
        let estimate = ShadowAdvisor::new(CLIP, 22).observe(&episode, &evidence, 1);
        assert_eq!(estimate.clip.unwrap().taker_fee_quote, Some(20_000));
    }

    #[test]
    fn missing_fee_inputs_block_net_liquidation_even_when_caller_sets_the_flag() {
        let episode = observed_short();
        let cases: [fn(&mut ShadowEvidence); 5] = [
            |evidence| evidence.taker_fee_ppb = None,
            |evidence| evidence.fee_basis_price_quote = None,
            |evidence| evidence.minimum_fee_quote = None,
            |evidence| evidence.fee_quantum_quote = None,
            |evidence| evidence.fee_verified = false,
        ];
        for omit in cases {
            let mut evidence = evidence(31, ABOVE_ASK);
            omit(&mut evidence);
            let estimate = ShadowAdvisor::new(CLIP, 22).observe(&episode, &evidence, 1);
            assert_eq!(estimate.reasons, [ShadowReason::UnverifiedTakerFee]);
            assert_eq!(estimate.clip.unwrap().taker_fee_quote, None);
            assert_eq!(estimate.net_liquidation_quote, None);
        }
    }

    #[test]
    fn gross_positive_real_trade_prices_fall_below_target_after_fees() {
        let mut episode = ObservedEpisode::new(scope());
        snapshot(&mut episode, 10, 0, 47_242);
        fill(
            &mut episode,
            20,
            HedgeSide::Sell,
            16_400_000,
            47_232,
            387_000,
        );
        fill(
            &mut episode,
            21,
            HedgeSide::Sell,
            33_600_000,
            47_231,
            792_800,
        );
        snapshot(&mut episode, 30, 5 * CLIP, 47_242);
        let mut evidence = evidence(31, 47_190);
        evidence.mark_price_quote = Some(47_242 * Q);
        evidence.fee_basis_price_quote = Some(47_260 * Q);
        evidence.asks = vec![
            AskLevel {
                price_quote: 47_190 * Q,
                quantity_base: 2_900_000,
            },
            AskLevel {
                price_quote: 47_212 * Q,
                quantity_base: 13_500_000,
            },
            AskLevel {
                price_quote: 47_213 * Q,
                quantity_base: 33_600_000,
            },
        ];

        let estimate = ShadowAdvisor::new(CLIP, 22).observe(&episode, &evidence, 1);
        let whole = estimate.whole_close.unwrap();
        let clip = estimate.clip.unwrap();
        assert_eq!(whole.gross_pnl_quote, Some(996_600));
        assert_eq!(whole.taker_fee_quote, Some(1_200_000));
        assert_eq!(estimate.actual_fees_quote, Some(1_179_800));
        assert_eq!(estimate.net_liquidation_quote, Some(-1_383_200));
        assert_eq!(estimate.recovery_target_quote, Some(1_713_400));
        assert_eq!(clip.notional_quote, 472_056_200);
        assert_eq!(clip.gross_pnl_quote, Some(263_800));
        assert_eq!(clip.worst_impact_bps, 5);
        assert_eq!(clip.remaining_short_base, 4 * CLIP);
        assert_eq!(clip.post_cover_net_delta, Some(-0.03));
        assert_eq!(estimate.status, ShadowStatus::BelowTarget);
    }

    #[test]
    fn fresh_clip_still_requires_full_depth_and_respects_the_worst_ask_slippage_cap() {
        let episode = observed_short();
        let mut evidence = evidence(31, 49_000);
        evidence.asks[0].quantity_base = CLIP - LOT;
        evidence.asks.push(AskLevel {
            price_quote: 49_108 * Q,
            quantity_base: LOT,
        });
        let estimate = ShadowAdvisor::new(CLIP, 22).observe(&episode, &evidence, 1);
        assert_eq!(
            estimate.reasons,
            [
                ShadowReason::InsufficientWholeDepth,
                ShadowReason::ClipSlippageExceeded
            ]
        );
        assert_eq!(estimate.clip.unwrap().worst_impact_bps, 23);
        assert_eq!(estimate.net_liquidation_quote, None);
    }

    #[test]
    fn recovered_episode_cannot_propose_a_fifo_clip_without_positive_pnl_after_fee() {
        const MIXED_MARK: i64 = 51_500;
        let mut episode = ObservedEpisode::new(scope());
        snapshot(&mut episode, 10, 0, MIXED_MARK);
        fill(&mut episode, 20, HedgeSide::Sell, CLIP, 49_000, 250_000);
        fill(&mut episode, 21, HedgeSide::Sell, 2 * CLIP, 52_000, 520_000);
        snapshot(&mut episode, 30, 3 * CLIP, MIXED_MARK);

        for (ask, clip_pnl) in [(49_850, -8_750_000), (48_975, 0)] {
            let mut advisor = ShadowAdvisor::new(CLIP, 22);
            let mut below = evidence(31, 51_501);
            below.mark_price_quote = Some(MIXED_MARK * Q);
            assert_eq!(
                advisor.observe(&episode, &below, 1).status,
                ShadowStatus::BelowTarget
            );

            let mut above = evidence(32, ask);
            above.mark_price_quote = below.mark_price_quote;
            let assessment = advisor.observe(&episode, &above, 2);
            assert!(
                assessment.net_liquidation_quote.unwrap()
                    > assessment.recovery_target_quote.unwrap()
            );
            assert_eq!(
                assessment.clip.unwrap().pnl_after_taker_fee_quote,
                Some(clip_pnl)
            );
            assert_eq!(assessment.status, ShadowStatus::Blocked);
            assert_eq!(assessment.reasons, [ShadowReason::UnprofitableClip]);
            assert_eq!(assessment.proposal, None);
        }
    }

    #[test]
    fn stale_account_and_book_expiration_or_invalid_books_block_evaluation() {
        let mut episode = observed_short();
        let stale_account = evidence(31 + MAX_EVIDENCE_AGE_NS, BELOW_ASK);
        let assessment = ShadowAdvisor::new(CLIP, 22).observe(&episode, &stale_account, 1);
        assert_eq!(assessment.reasons, [ShadowReason::StaleAccount]);

        snapshot(&mut episode, 31 + MAX_EVIDENCE_AGE_NS, 2 * CLIP, MARK);
        let mut stale_book = evidence(31, BELOW_ASK);
        stale_book.as_of_wall_ns += MAX_EVIDENCE_AGE_NS;
        stale_book.book_age_ns = Some(MAX_EVIDENCE_AGE_NS + 1);
        let assessment = ShadowAdvisor::new(CLIP, 22).observe(&episode, &stale_book, 1);
        assert_eq!(assessment.reasons, [ShadowReason::StaleBook]);

        let mut invalid_book = evidence(31 + MAX_EVIDENCE_AGE_NS, BELOW_ASK);
        invalid_book.best_bid_price_quote = Some(BELOW_ASK * Q);
        let assessment = ShadowAdvisor::new(CLIP, 22).observe(&episode, &invalid_book, 1);
        assert_eq!(assessment.reasons, [ShadowReason::InvalidBook]);

        invalid_book.best_bid_price_quote = Some((BELOW_ASK - 1) * Q);
        invalid_book.book_age_ns = Some(2);
        let assessment = ShadowAdvisor::new(CLIP, 22).observe(&episode, &invalid_book, 1);
        assert_eq!(assessment.reasons, [ShadowReason::InvalidBook]);
    }

    #[test]
    fn unverified_funding_preserves_worst_sample_and_requires_a_fresh_crossing() {
        let episode = observed_short();
        let mut advisor = ShadowAdvisor::new(CLIP, 22);
        assert_eq!(
            advisor
                .observe(&episode, &evidence(31, BELOW_ASK), 1)
                .status,
            ShadowStatus::BelowTarget
        );

        let mut evidence_unverified = evidence(32, ABOVE_ASK);
        evidence_unverified.funding_verified = false;
        let blocked = advisor.observe(&episode, &evidence_unverified, 2);
        assert_eq!(blocked.reasons, [ShadowReason::UnverifiedFunding]);
        assert_eq!(blocked.recovery_target_quote, Some(700_000));
        assert_eq!(blocked.net_liquidation_quote, None);
        assert_eq!(
            advisor
                .observe(&episode, &evidence(33, ABOVE_ASK), 3)
                .status,
            ShadowStatus::AwaitingFreshCrossing
        );
    }

    #[test]
    fn manual_partial_cover_preserves_worst_sample_and_resets_crossing() {
        let mut episode = observed_short();
        let mut advisor = ShadowAdvisor::new(CLIP, 22);
        let below = advisor.observe(&episode, &evidence(31, BELOW_ASK), 1);
        assert_eq!(below.status, ShadowStatus::BelowTarget);

        fill(&mut episode, 40, HedgeSide::Buy, CLIP, 49_800, 250_000);
        snapshot(&mut episode, 45, CLIP, MARK);
        let mut old_book = evidence(31, BELOW_ASK);
        old_book.as_of_wall_ns = 46;
        old_book.book_age_ns = Some(15);
        let blocked = advisor.observe(&episode, &old_book, 2);
        assert_eq!(blocked.reasons, [ShadowReason::AwaitingPostFillBook]);
        assert_eq!(blocked.net_liquidation_quote, None);

        let recovered = advisor.observe(&episode, &evidence(46, ABOVE_ASK), 3);
        assert_eq!(recovered.recovery_target_quote, below.recovery_target_quote);
        assert_eq!(recovered.net_pnl_quote, Some(1_150_000));
        assert_eq!(recovered.net_liquidation_quote, Some(2_500_000));
        assert_eq!(recovered.status, ShadowStatus::AwaitingFreshCrossing);

        assert_eq!(
            advisor.observe(&episode, &evidence(47, 50_100), 4).status,
            ShadowStatus::BelowTarget
        );
        let crossed = advisor.observe(&episode, &evidence(48, ABOVE_ASK), 5);
        assert_eq!(crossed.proposal.unwrap().quantity_base, CLIP);
        assert_eq!(crossed.execution_blockers.len(), 3);
        assert!(crossed.shadow_only);
        assert!(!crossed.orders_enabled);
    }

    #[test]
    fn duplicate_book_cannot_trigger_a_crossing_and_duplicate_poll_cannot_repeat_it() {
        let episode = observed_short();
        let mut advisor = ShadowAdvisor::new(CLIP, 22);
        let mut observed = evidence(31, BELOW_ASK);
        assert_eq!(
            advisor.observe(&episode, &observed, 1).status,
            ShadowStatus::BelowTarget
        );

        observed.funding_quote = Some(3 * Q);
        let same_book = advisor.observe(&episode, &observed, 2);
        assert_eq!(same_book.status, ShadowStatus::AwaitingFreshCrossing);
        assert!(
            same_book.net_liquidation_quote.unwrap() > same_book.recovery_target_quote.unwrap()
        );

        let mut fresh = evidence(32, ABOVE_ASK);
        fresh.funding_quote = observed.funding_quote;
        let crossed = advisor.observe(&episode, &fresh, 3);
        assert_eq!(crossed.status, ShadowStatus::Proposed);
        assert_eq!(crossed.proposal.unwrap().revision, 3);
        assert_eq!(
            advisor.observe(&episode, &fresh, 3).reasons,
            [ShadowReason::StaleRevision]
        );
        let repeated = advisor.observe(&episode, &fresh, 4);
        assert_eq!(repeated.status, ShadowStatus::AlreadyProposed);
        assert_eq!(repeated.proposal, None);
    }

    #[test]
    fn foreign_context_cannot_mutate_or_disclose_the_bound_advisor_state() {
        let episode = observed_short();
        let mut advisor = ShadowAdvisor::new(CLIP, 22);
        assert_eq!(
            advisor
                .observe(&episode, &evidence(31, BELOW_ASK), 1)
                .status,
            ShadowStatus::BelowTarget
        );

        let mut foreign = evidence(33, ABOVE_ASK);
        foreign.scope.account.account = "other-private-account".into();
        for tracker in [&episode, &ObservedEpisode::new(foreign.scope.clone())] {
            let blocked = advisor.observe(tracker, &foreign, 2);
            assert_eq!(blocked.reasons, [ShadowReason::ScopeMismatch]);
            assert_eq!(blocked.current_margin_equity_quote, None);
            assert_eq!(blocked.episode_id, None);
        }

        assert_eq!(
            advisor
                .observe(&episode, &evidence(32, ABOVE_ASK), 2)
                .status,
            ShadowStatus::Proposed
        );
    }

    #[test]
    fn whole_close_must_fit_lot_increment_before_fee_can_be_estimated() {
        let mut episode = ObservedEpisode::new(scope());
        snapshot(&mut episode, 10, 0, MARK);
        fill(&mut episode, 20, HedgeSide::Sell, CLIP + 1, 50_000, 250_000);
        snapshot(&mut episode, 30, CLIP + 1, MARK);

        let assessment =
            ShadowAdvisor::new(CLIP, 22).observe(&episode, &evidence(31, ABOVE_ASK), 1);
        assert_eq!(assessment.reasons, [ShadowReason::InvalidWholeLot]);
        assert_eq!(assessment.whole_close, None);
        assert_eq!(assessment.clip.unwrap().taker_fee_quote, Some(250_000));
    }
    #[test]
    fn history_gap_keeps_current_position_quotes_without_inventing_fifo_profit() {
        let mut episode = observed_short();
        episode
            .apply(&EpisodeEvent::Gap {
                reason: "observer_restart".into(),
            })
            .unwrap();
        // Inventory changed during the gap; quote the current snapshot, not old FIFO lots.
        snapshot(&mut episode, 40, 3 * CLIP, MARK);
        let assessment =
            ShadowAdvisor::new(CLIP, 22).observe(&episode, &evidence(41, ABOVE_ASK), 1);
        let whole = assessment.whole_close.unwrap();
        let clip = assessment.clip.unwrap();
        assert_eq!(whole.quantity_base, 3 * CLIP);
        assert_eq!(whole.average_price_quote, ABOVE_ASK * Q);
        assert_eq!(whole.worst_impact_bps, 0);
        assert!(whole.taker_fee_quote.is_some());
        assert_eq!(clip.remaining_short_base, 2 * CLIP);
        assert_eq!(clip.post_cover_net_delta, Some(-0.03));
        assert!(whole.gross_pnl_quote.is_none());
        assert!(clip.pnl_after_taker_fee_quote.is_none());
        assert!(assessment.net_pnl_quote.is_none());
        assert!(assessment.net_liquidation_quote.is_none());
        assert!(assessment.proposal.is_none());
        assert!(
            assessment
                .reasons
                .contains(&ShadowReason::HistoryDiscontinuity)
        );
    }

    #[test]
    fn startup_short_has_quotes_without_a_known_episode_or_fee_assumption() {
        let mut episode = ObservedEpisode::new(scope());
        snapshot(&mut episode, 30, 3 * CLIP, MARK);
        let mut input = evidence(31, ABOVE_ASK);
        input.taker_fee_ppb = None;
        let assessment = ShadowAdvisor::new(CLIP, 22).observe(&episode, &input, 1);
        let quote = assessment.whole_close.unwrap();
        assert_eq!(quote.quantity_base, 3 * CLIP);
        assert!(quote.taker_fee_quote.is_none());
        assert!(quote.gross_pnl_quote.is_none());
        assert!(assessment.proposal.is_none());
    }

    #[test]
    fn gap_diagnostics_still_reject_stale_accounts_and_invalid_books() {
        let mut episode = observed_short();
        episode
            .apply(&EpisodeEvent::Gap {
                reason: "restart".into(),
            })
            .unwrap();
        let mut input = evidence(31, ABOVE_ASK);
        input.best_bid_price_quote = Some(ABOVE_ASK * Q);
        let assessment = ShadowAdvisor::new(CLIP, 22).observe(&episode, &input, 1);
        assert!(assessment.whole_close.is_none());
        assert!(assessment.reasons.contains(&ShadowReason::InvalidBook));
        input.as_of_wall_ns += MAX_EVIDENCE_AGE_NS;
        let assessment = ShadowAdvisor::new(CLIP, 22).observe(&episode, &input, 1);
        assert!(assessment.whole_close.is_none());
        assert!(assessment.reasons.contains(&ShadowReason::StaleAccount));
    }
}
