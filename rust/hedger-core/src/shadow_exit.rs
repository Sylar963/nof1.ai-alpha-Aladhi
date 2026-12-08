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
    /// Account taker fee as a fraction in parts per billion.
    pub taker_fee_ppb: Option<i64>,
    /// Whether the taker fee is verified for the scoped account and instrument.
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
    /// A nonnegative account taker fee is unavailable.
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
    /// Native lot metadata is absent or invalid.
    MissingLotMetadata,
    /// The exact clip does not meet minimum or increment requirements.
    InvalidClipLot,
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
    /// Ceiling of the verified account taker fee in quote atoms.
    pub taker_fee_quote: Option<i64>,
    /// Hypothetical cash outflow including the verified fee in quote atoms.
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
    /// FIFO entry proceeds less the hypothetical sweep notional, in quote atoms.
    pub gross_pnl_quote: i64,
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
    /// Verified hypothetical taker fee rate in parts per billion.
    pub taker_fee_ppb: Option<i64>,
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
    fn new(evidence: &ShadowEvidence, revision: u64, clip_base: i64, max_slippage_bps: u32) -> Self {
        Self {
            revision,
            episode_id: None,
            as_of_wall_ns: evidence.as_of_wall_ns,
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
            book_source_wall_ns: evidence.book_source_wall_ns,
            book_age_ns: evidence.book_age_ns,
            best_bid_price_quote: None,
            best_ask_price_quote: None,
            spread_bps: None,
            lot_step_base: evidence.lot_step_base,
            min_order_base: evidence.min_order_base,
            current_net_delta: evidence.current_net_delta.filter(|delta| delta.is_finite()),
            current_required_margin_quote: evidence.current_required_margin_quote,
            current_available_margin_quote: evidence.current_available_margin_quote,
            current_margin_equity_quote: evidence.current_margin_equity_quote,
            projected_required_margin_quote: evidence.projected_required_margin_quote,
            projected_available_margin_quote: evidence.projected_available_margin_quote,
            projected_margin_equity_quote: evidence.projected_margin_equity_quote,
            whole_close: None,
            clip: None,
            proposal: None,
        }
    }
}

struct EpisodeCrossing {
    id: u64,
    fill_count: usize,
    worst_net_quote: Option<i64>,
    below_target: bool,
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
        let mut assessment =
            ShadowAssessment::new(evidence, revision, self.clip_base, self.max_slippage_bps);
        if &evidence.scope != episode.scope() {
            assessment = ShadowAssessment::new(
                &ShadowEvidence {
                    as_of_wall_ns: evidence.as_of_wall_ns,
                    ..empty_evidence(evidence.scope.clone())
                },
                revision,
                self.clip_base,
                self.max_slippage_bps,
            );
            assessment.reasons.push(ShadowReason::ScopeMismatch);
            return assessment;
        }
        if revision <= self.last_revision || evidence.as_of_wall_ns < self.last_as_of_ns {
            assessment.reasons.push(ShadowReason::StaleRevision);
            return assessment;
        }
        self.last_revision = revision;
        self.last_as_of_ns = evidence.as_of_wall_ns;

        let view = episode.view();
        let Some(active) = view.active else {
            self.episode = None;
            if view.status == EpisodeStatus::Incomplete {
                assessment.reasons.push(ShadowReason::HistoryDiscontinuity);
            } else {
                assessment.status = ShadowStatus::AwaitingEpisode;
                assessment.reasons.push(ShadowReason::NoActiveShort);
            }
            return assessment;
        };
        assessment.episode_id = Some(active.id);
        assessment.provisional_recovery_quote = active.provisional_recovery_quote;

        if self.episode.as_ref().is_none_or(|state| state.id != active.id) {
            self.episode = Some(EpisodeCrossing {
                id: active.id,
                fill_count: active.fill_count,
                worst_net_quote: None,
                below_target: false,
                proposed: false,
                last_book_ns: 0,
            });
        }
        let Some(state) = self.episode.as_mut() else {
            return assessment;
        };
        if !active.history_continuous || view.status == EpisodeStatus::Incomplete {
            state.below_target = false;
            assessment.reasons.push(ShadowReason::HistoryDiscontinuity);
            return assessment;
        }
        if !view.reconciled || view.status == EpisodeStatus::PendingReconciliation {
            state.below_target = false;
            assessment.reasons.push(ShadowReason::PositionUnreconciled);
            return assessment;
        }
        if active.short_base <= 0 {
            state.below_target = false;
            assessment.status = ShadowStatus::AwaitingEpisode;
            assessment.reasons.push(ShadowReason::NoActiveShort);
            return assessment;
        }

        let fills_changed = state.fill_count != active.fill_count;
        state.fill_count = active.fill_count;
        if fills_changed {
            state.below_target = false;
        }
        let Some(snapshot) = episode.latest_snapshot().filter(|snapshot| {
            evidence
                .as_of_wall_ns
                .checked_sub(snapshot.source_wall_ns)
                .is_some_and(|age| age <= MAX_EVIDENCE_AGE_NS)
        }) else {
            state.below_target = false;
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
        assessment.taker_fee_ppb = evidence
            .taker_fee_ppb
            .filter(|&rate| evidence.fee_verified && (0..=FEE_PARTS).contains(&i128::from(rate)));
        if mark.is_none() {
            assessment.reasons.push(ShadowReason::MarkUnavailable);
        }
        if assessment.actual_fees_quote.is_none() {
            assessment.reasons.push(ShadowReason::MissingActualFees);
        }
        if assessment.funding_quote.is_none() {
            assessment.reasons.push(ShadowReason::UnverifiedFunding);
        }
        if assessment.taker_fee_ppb.is_none() {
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
                let worst = state.worst_net_quote.unwrap_or(0).min(marked);
                state.worst_net_quote = Some(worst);
                assessment.worst_net_pnl_quote = Some(worst);
                assessment.recovery_target_quote = (worst < 0).then_some(-worst);
            } else {
                assessment.reasons.push(ShadowReason::ArithmeticOverflow);
            }
        }

        let clip = eligible_clip(self.clip_base, active.short_base, evidence);
        if let Err(reason) = clip {
            assessment.reasons.push(reason);
        }
        match Book::new(evidence, state.last_book_ns) {
            Ok(book) => {
                state.last_book_ns = book.source_wall_ns;
                if book.source_wall_ns <= episode.latest_fill_ns() {
                    assessment.reasons.push(ShadowReason::AwaitingPostFillBook);
                }
                book.evaluate(episode, active.short_base, clip.ok(), &mut assessment);
            }
            Err(reason) => assessment.reasons.push(reason),
        }
        state.assess_crossing(fills_changed, &mut assessment);
        assessment
    }
}

impl EpisodeCrossing {
    fn assess_crossing(&mut self, fills_changed: bool, assessment: &mut ShadowAssessment) {
        if !assessment.reasons.is_empty() {
            self.below_target = false;
            return;
        }
        if self.proposed {
            assessment.status = ShadowStatus::AlreadyProposed;
            return;
        }
        let Some(target) = assessment.recovery_target_quote else {
            self.below_target = false;
            assessment.status = ShadowStatus::AwaitingLoss;
            return;
        };
        let (Some(net), Some(clip)) = (assessment.net_liquidation_quote, assessment.clip) else {
            self.below_target = false;
            return;
        };
        if net < target {
            self.below_target = true;
            assessment.status = ShadowStatus::BelowTarget;
        } else if !std::mem::take(&mut self.below_target) || fills_changed {
            assessment.status = ShadowStatus::AwaitingFreshCrossing;
        } else {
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
    if clip < minimum || clip % step != 0 {
        return Err(ShadowReason::InvalidClipLot);
    }
    if clip > short {
        return Err(ShadowReason::InsufficientShort);
    }
    Ok(clip)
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
            || evidence.asks.windows(2).any(|pair| pair[0].price_quote >= pair[1].price_quote)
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
                assessment.taker_fee_ppb,
                assessment.max_slippage_bps,
                assessment.current_net_delta,
                insufficient_depth,
            )
        };
        match estimate(short, ShadowReason::InsufficientWholeDepth) {
            Ok(whole) => assessment.whole_close = Some(whole),
            Err(reason) => assessment.reasons.push(reason),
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
        ) && let Some(fee) = whole.taker_fee_quote
        {
            assessment.net_liquidation_quote =
                episode.shadow_liquidation_net_quote(whole.gross_pnl_quote, fee, funding);
            if assessment.net_liquidation_quote.is_none() {
                assessment.reasons.push(ShadowReason::ArithmeticOverflow);
            }
        }
    }

    fn sweep(
        &self,
        episode: &ObservedEpisode,
        quantity: i64,
        taker_fee_ppb: Option<i64>,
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
                        Sweep { quantity, numerator, worst_price: ask.price_quote },
                        taker_fee_ppb,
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
        taker_fee_ppb: Option<i64>,
        max_slippage_bps: u32,
        current_net_delta: Option<f64>,
    ) -> Option<CloseEstimate> {
        let quantity = i128::from(sweep.quantity);
        let base_atoms = i128::from(BASE_ATOMS_PER_UNIT);
        let notional_quote = ceil_ratio(sweep.numerator, base_atoms)?;
        let preview = episode.preview_cover(sweep.quantity, notional_quote)?;
        let fee_quote = match taker_fee_ppb {
            Some(rate) => Some(ceil_ratio(
                sweep.numerator.checked_mul(i128::from(rate))?,
                base_atoms * FEE_PARTS,
            )?),
            None => None,
        };
        let (total_cost_quote, pnl_after_taker_fee_quote) = match fee_quote {
            Some(fee) => (
                Some(notional_quote.checked_add(fee)?),
                Some(preview.gross_pnl_quote.checked_sub(fee)?),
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
            gross_pnl_quote: preview.gross_pnl_quote,
            pnl_after_taker_fee_quote,
            remaining_short_base: preview.remaining_short_base,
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

fn empty_evidence(scope: ProfitScope) -> ShadowEvidence {
    ShadowEvidence {
        scope,
        as_of_wall_ns: 0,
        book_source_wall_ns: None,
        book_age_ns: None,
        book_fresh: false,
        best_bid_price_quote: None,
        asks: Vec::new(),
        mark_price_quote: None,
        taker_fee_ppb: None,
        fee_verified: false,
        lot_step_base: None,
        min_order_base: None,
        funding_quote: None,
        funding_verified: false,
        current_net_delta: None,
        current_required_margin_quote: None,
        current_available_margin_quote: None,
        current_margin_equity_quote: None,
        projected_required_margin_quote: None,
        projected_available_margin_quote: None,
        projected_margin_equity_quote: None,
    }
}
