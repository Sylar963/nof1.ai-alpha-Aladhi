//! Shadow assessment of the first profit-taking clip in a perpetual short episode.
//!
//! The caller supplies an ordered account ledger from a verified flat position and
//! fresh marks on the same receipt clock. Account-wide PnL and current open-position
//! PnL alone cannot establish the episode's history.

use serde::{Deserialize, Serialize};

use crate::hedge_policy::{HedgeSide, INTENT_DEADLINE_NS};
use crate::portfolio::{AccountKey, Provenance};

/// Account and contract whose aggregate short inventory is assessed.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfitScope {
    /// Reconciled venue and account, including network where applicable.
    pub account: AccountKey,
    /// Native perpetual instrument identifier.
    pub market: String,
    /// Quote currency common to all episode amounts.
    pub quote_currency: String,
}

/// Explicit quantity rules and freshness limits for one account and perpetual.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfitConfig {
    /// Approved account and perpetual.
    pub scope: ProfitScope,
    /// Exact buyback quantity in base atoms.
    pub clip_base: i64,
    /// Native market lot increment in base atoms.
    pub lot_step_base: i64,
    /// Minimum executable market quantity in base atoms.
    pub min_order_base: i64,
    /// Maximum executable market quantity in base atoms.
    pub max_order_base: i64,
    /// Maximum age of either the position reconciliation or the PnL mark.
    pub max_age_ns: u64,
}

/// Cumulative episode ledger in quote atoms, including all manual and bot fills.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfitPnl {
    /// Realized trade PnL from the first short fill, before fees and funding.
    pub realized_quote: i64,
    /// Marked PnL on the remaining short, before fees and funding.
    pub unrealized_quote: i64,
    /// Cumulative nonnegative fees from the first short fill.
    pub fees_quote: i64,
    /// Cumulative signed funding from the first short fill. Positive is a credit.
    pub funding_quote: i64,
    /// Upper bound on additional fees and slippage to close the whole remaining short.
    pub close_cost_quote: i64,
}

/// One normalized position and episode valuation in local receipt order.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfitObservation {
    /// Scope of every amount and position in the observation.
    pub scope: ProfitScope,
    /// Account reconciliation receipt, with a contiguous sequence required.
    pub provenance: Provenance,
    /// Strictly increasing input revision across sessions for this scope.
    pub version: u64,
    /// Nonzero receipt of the oldest required price input for a short valuation.
    pub mark_received_ns: u64,
    /// Signed perpetual position in base atoms. Shorts are negative.
    pub position_base: i64,
    /// Complete episode amounts, including the final ledger when an episode closes.
    pub pnl: Option<ProfitPnl>,
    /// For a short, the caller can account for episode changes and marks since flat.
    /// At zero inventory with no outstanding orders, this confirms the flat baseline.
    pub complete_history: bool,
    /// A manual trade or other manual action requiring fresh profit evidence.
    pub manual_action: bool,
    /// All known open and unresolved orders that could affect the approved scope.
    pub outstanding_orders: u32,
}

/// Observed history for one short episode, from its first short until confirmed flat.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ProfitEpisode {
    /// Revision of the first short observation retained by the tracker.
    pub id: u64,
    /// Largest observed aggregate short inventory in base atoms.
    pub max_short_base: i64,
    /// Minimum of zero and all observed marked episode PnL values.
    pub worst_pnl_quote: i64,
    /// Latest marked episode PnL after actual fees and funding, in quote atoms.
    pub marked_pnl_quote: i64,
    /// Latest marked episode PnL less estimated remaining close costs, in quote atoms.
    pub liquidatable_pnl_quote: i64,
    /// The history is continuous and complete from a verified flat position.
    pub history_complete: bool,
    /// A shadow candidate already consumed the first profit-taking opportunity.
    pub candidate_emitted: bool,
}

impl ProfitEpisode {
    /// Positive monetary target for an episode with a complete loss history.
    pub fn target_quote(&self) -> Option<i64> {
        if self.history_complete && self.worst_pnl_quote < 0 {
            self.worst_pnl_quote.checked_neg()
        } else {
            None
        }
    }
}

/// A shadow assessment of a reduce-only buy on the approved short.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ProfitProposal {
    /// Venue account and instrument of the candidate.
    pub scope: ProfitScope,
    /// Episode identifier within the scope.
    pub episode_id: u64,
    /// Account observation that established the crossing.
    pub provenance: Provenance,
    /// Input revision that established the crossing.
    pub source_version: u64,
    /// Receipt timestamp of the oldest price input used to value the crossing.
    pub mark_received_ns: u64,
    /// Exact candidate buyback quantity in base atoms.
    pub quantity_base: i64,
    /// Buy side, corresponding to a decrease in short inventory.
    pub side: HedgeSide,
    /// Always true for this candidate.
    pub reduce_only: bool,
    /// Inclusive expiry after the triggering receipt, shortened when a mark expires sooner.
    pub expires_ns: u64,
    /// Positive magnitude of the episode's worst negative marked PnL.
    pub target_quote: i64,
    /// Episode PnL after estimated remaining close costs at the crossing.
    pub liquidatable_pnl_quote: i64,
}

/// Result of observing one account revision.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ProfitUpdate {
    /// Active short episode or an unresolved episode awaiting confirmed flat.
    pub active: Option<ProfitEpisode>,
    /// Completed episode at a confirmed flat observation, when one exists.
    pub archived: Option<ProfitEpisode>,
    /// New candidate produced by this observation, when one qualifies.
    pub proposal: Option<ProfitProposal>,
}

/// Invalid input to the shadow assessment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ProfitError {
    /// Scope, clip size rules, or age limit are invalid.
    #[error("invalid profit tracker configuration")]
    InvalidConfig,
    /// The observation describes a different account, contract, or currency.
    #[error("profit observation scope mismatch")]
    ScopeMismatch,
    /// The account observation or required mark is too old or from a future clock.
    #[error("invalid or stale profit observation timestamp")]
    InvalidTime,
    /// The observation duplicates or precedes the current account revision.
    #[error("duplicate or out-of-order profit observation")]
    OutOfOrder,
    /// A sequence is unavailable, interrupted, or belongs to a new session.
    #[error("profit observation stream lost continuity")]
    Discontinuity,
    /// Required amounts are missing or incompatible with the position.
    #[error("missing or invalid short episode ledger")]
    InvalidPnl,
    /// The signed position, PnL, or deadline cannot fit in its output unit.
    #[error("short episode arithmetic overflow")]
    Overflow,
}

struct Cursor {
    provenance: Provenance,
    sequence: u64,
    version: u64,
}

/// Tracks one account's short episode and reports at most one candidate per episode.
///
/// Construct a new tracker over a full replay from verified flat. The caller must
/// preserve observation ordering, flag manual actions and unresolved orders, and
/// supply complete ledger information throughout each episode. Risk checks and
/// order execution are outside this assessment.
pub struct ProfitTracker {
    config: ProfitConfig,
    cursor: Option<Cursor>,
    active: Option<ProfitEpisode>,
    history_complete: bool,
    last_manual_ns: Option<u64>,
    last_mark_ns: Option<u64>,
    last_now_ns: Option<u64>,
}

impl ProfitTracker {
    /// Create an empty tracker using the configured route and exact lot size.
    ///
    /// Returns [`ProfitError::InvalidConfig`] for an incomplete scope, unsupported
    /// clip, or zero age limit.
    pub fn new(config: ProfitConfig) -> Result<Self, ProfitError> {
        if [
            &config.scope.account.venue,
            &config.scope.account.account,
            &config.scope.market,
            &config.scope.quote_currency,
        ]
        .into_iter()
        .any(|value| value.trim().is_empty())
            || config.lot_step_base <= 0
            || config.min_order_base <= 0
            || !(config.min_order_base..=config.max_order_base).contains(&config.clip_base)
            || config.clip_base % config.lot_step_base != 0
            || config.max_age_ns == 0
        {
            return Err(ProfitError::InvalidConfig);
        }
        Ok(Self {
            config,
            cursor: None,
            active: None,
            history_complete: false,
            last_manual_ns: None,
            last_mark_ns: None,
            last_now_ns: None,
        })
    }

    /// Update the episode from one scoped observation and evaluate a monetary crossing.
    ///
    /// A new ledger revision can cross the target while using a still-fresh mark
    /// received after any preceding manual action.
    ///
    /// After lost continuity the tracker needs a fresh, complete flat observation
    /// before it can emit any further candidate. A short seen at startup can be
    /// recorded, with its history marked incomplete.
    ///
    /// # Errors
    ///
    /// Rejects invalid scope, times, order, sequence, ledger amounts and overflow.
    pub fn observe(
        &mut self,
        observation: &ProfitObservation,
        now_ns: u64,
    ) -> Result<ProfitUpdate, ProfitError> {
        if observation.scope != self.config.scope {
            return Err(ProfitError::ScopeMismatch);
        }
        let provenance = observation.provenance;
        if self.cursor.as_ref().is_some_and(|previous| {
            observation.version <= previous.version
                || provenance.session < previous.provenance.session
                || provenance.received_ns < previous.provenance.received_ns
                || (provenance.session == previous.provenance.session
                    && provenance
                        .sequence
                        .is_some_and(|seq| seq <= previous.sequence))
        }) {
            return Err(ProfitError::OutOfOrder);
        }
        if self.last_now_ns.is_some_and(|previous| now_ns < previous) {
            self.break_history();
            return Err(ProfitError::InvalidTime);
        }
        self.last_now_ns = Some(now_ns);

        let result = self.apply(observation, now_ns);
        if result.is_err() {
            self.break_history();
        }
        result
    }

    fn apply(
        &mut self,
        observation: &ProfitObservation,
        now_ns: u64,
    ) -> Result<ProfitUpdate, ProfitError> {
        let provenance = observation.provenance;
        let received_ns = provenance.received_ns;
        let mark_ns = observation.mark_received_ns;
        if !now_ns
            .checked_sub(received_ns)
            .is_some_and(|age| age <= self.config.max_age_ns)
            || (observation.position_base < 0
                && observation.pnl.is_some()
                && (mark_ns == 0
                    || mark_ns > received_ns
                    || now_ns - mark_ns > self.config.max_age_ns))
        {
            return Err(ProfitError::InvalidTime);
        }

        let sequence = provenance.sequence.ok_or(ProfitError::Discontinuity)?;
        let flat = observation.position_base == 0
            && observation.outstanding_orders == 0
            && observation.complete_history;
        let discontinuity = self.cursor.as_ref().is_some_and(|previous| {
            provenance.session != previous.provenance.session
                || previous.sequence.checked_add(1) != Some(sequence)
        });
        self.cursor = Some(Cursor {
            provenance,
            sequence,
            version: observation.version,
        });
        if observation.manual_action {
            self.last_manual_ns = Some(received_ns);
        }
        if discontinuity {
            self.break_history();
            self.last_mark_ns = None;
            if !flat {
                return Err(ProfitError::Discontinuity);
            }
        }
        if !observation.complete_history {
            self.break_history();
        }

        if observation.position_base >= 0 {
            return self.observe_non_short(observation, flat);
        }

        let pnl = observation.pnl.ok_or(ProfitError::InvalidPnl)?;
        if self.last_mark_ns.is_some_and(|previous| previous > mark_ns) {
            return Err(ProfitError::InvalidTime);
        }
        let (marked, liquidatable) = pnl.totals()?;
        if marked == i64::MIN {
            return Err(ProfitError::Overflow);
        }
        self.last_mark_ns = Some(mark_ns);

        let short_base = observation
            .position_base
            .checked_neg()
            .ok_or(ProfitError::Overflow)?;
        let mut episode = self.active.unwrap_or(ProfitEpisode {
            id: observation.version,
            max_short_base: 0,
            worst_pnl_quote: 0,
            marked_pnl_quote: 0,
            liquidatable_pnl_quote: 0,
            history_complete: self.history_complete,
            candidate_emitted: false,
        });
        let previous_liquidatable = episode.liquidatable_pnl_quote;
        episode.worst_pnl_quote = episode.worst_pnl_quote.min(marked);
        episode.max_short_base = episode.max_short_base.max(short_base);
        episode.marked_pnl_quote = marked;
        episode.liquidatable_pnl_quote = liquidatable;

        let proposal = if let Some(target) = episode.target_quote()
            && !episode.candidate_emitted
            && previous_liquidatable < target
            && liquidatable >= target
            && !observation.manual_action
            && self
                .last_manual_ns
                .is_none_or(|manual_ns| mark_ns > manual_ns)
            && observation.outstanding_orders == 0
            && short_base >= self.config.clip_base
        {
            let trigger_deadline = received_ns
                .checked_add(self.config.max_age_ns.min(INTENT_DEADLINE_NS))
                .ok_or(ProfitError::Overflow)?;
            let mark_deadline = mark_ns.saturating_add(self.config.max_age_ns);
            let expires_ns = trigger_deadline.min(mark_deadline);
            if now_ns <= expires_ns {
                episode.candidate_emitted = true;
                Some(ProfitProposal {
                    scope: self.config.scope.clone(),
                    episode_id: episode.id,
                    provenance,
                    source_version: observation.version,
                    mark_received_ns: mark_ns,
                    quantity_base: self.config.clip_base,
                    side: HedgeSide::Buy,
                    reduce_only: true,
                    expires_ns,
                    target_quote: target,
                    liquidatable_pnl_quote: liquidatable,
                })
            } else {
                None
            }
        } else {
            None
        };
        self.active = Some(episode);
        Ok(ProfitUpdate {
            active: self.active,
            archived: None,
            proposal,
        })
    }

    fn observe_non_short(
        &mut self,
        observation: &ProfitObservation,
        flat: bool,
    ) -> Result<ProfitUpdate, ProfitError> {
        if !flat {
            self.break_history();
            return Ok(ProfitUpdate {
                active: self.active,
                ..ProfitUpdate::default()
            });
        }

        let final_totals = if let Some(pnl) = observation.pnl {
            if pnl.unrealized_quote != 0 || pnl.close_cost_quote != 0 {
                return Err(ProfitError::InvalidPnl);
            }
            Some(pnl.totals()?)
        } else {
            None
        };
        let mut archived = self.active;
        if let Some(episode) = &mut archived {
            if let (true, Some((marked, liquidatable))) = (episode.history_complete, final_totals) {
                episode.marked_pnl_quote = marked;
                episode.liquidatable_pnl_quote = liquidatable;
                episode.worst_pnl_quote = episode.worst_pnl_quote.min(marked);
            } else {
                episode.history_complete = false;
            }
        }
        self.active = None;
        self.history_complete = true;
        self.last_mark_ns = None;
        Ok(ProfitUpdate {
            archived,
            ..ProfitUpdate::default()
        })
    }

    fn break_history(&mut self) {
        self.history_complete = false;
        if let Some(episode) = &mut self.active {
            episode.history_complete = false;
        }
    }
}

impl ProfitPnl {
    fn totals(self) -> Result<(i64, i64), ProfitError> {
        if self.fees_quote < 0 || self.close_cost_quote < 0 {
            return Err(ProfitError::InvalidPnl);
        }
        let marked = i128::from(self.realized_quote) + i128::from(self.unrealized_quote)
            - i128::from(self.fees_quote)
            + i128::from(self.funding_quote);
        let liquidatable = marked - i128::from(self.close_cost_quote);
        Ok((
            i64::try_from(marked).map_err(|_| ProfitError::Overflow)?,
            i64::try_from(liquidatable).map_err(|_| ProfitError::Overflow)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hedge_policy::{CLIP_BASE, QUOTE_ATOMS_PER_UNIT as Q};

    fn config() -> ProfitConfig {
        ProfitConfig {
            scope: ProfitScope {
                account: AccountKey {
                    venue: "testnet".into(),
                    account: "account-1".into(),
                },
                market: "BTC-PERP".into(),
                quote_currency: "USD".into(),
            },
            clip_base: CLIP_BASE,
            lot_step_base: 1_000_000,
            min_order_base: 1_000_000,
            max_order_base: 100_000_000,
            max_age_ns: 500_000_000,
        }
    }

    fn frame(version: u64, position_base: i64, unrealized_quote: i64) -> ProfitObservation {
        let received_ns = version * 1_000_000;
        ProfitObservation {
            scope: config().scope,
            provenance: Provenance {
                session: 1,
                sequence: Some(version),
                received_ns,
                source_ns: None,
            },
            version,
            position_base,
            mark_received_ns: received_ns,
            pnl: (position_base < 0).then_some(ProfitPnl {
                realized_quote: 0,
                unrealized_quote,
                fees_quote: 0,
                funding_quote: 0,
                close_cost_quote: 0,
            }),
            complete_history: true,
            manual_action: false,
            outstanding_orders: 0,
        }
    }

    fn observe(tracker: &mut ProfitTracker, observation: &ProfitObservation) -> ProfitUpdate {
        tracker
            .observe(observation, observation.provenance.received_ns)
            .unwrap()
    }

    fn after_drawdown() -> ProfitTracker {
        let mut tracker = ProfitTracker::new(config()).unwrap();
        observe(&mut tracker, &frame(1, 0, 0));
        observe(&mut tracker, &frame(2, -CLIP_BASE * 2, -45 * Q));
        tracker
    }

    fn funding_crossing(max_age_ns: u64) -> (ProfitTracker, ProfitObservation) {
        let mut tracker = ProfitTracker::new(ProfitConfig {
            max_age_ns,
            ..config()
        })
        .unwrap();
        observe(&mut tracker, &frame(1, 0, 0));
        let opening = ProfitObservation {
            manual_action: true,
            ..frame(2, -CLIP_BASE, -45 * Q)
        };
        observe(&mut tracker, &opening);
        observe(&mut tracker, &frame(3, -CLIP_BASE, 44 * Q));

        let mut crossing = frame(4, -CLIP_BASE, 44 * Q);
        crossing.mark_received_ns = 3_000_000;
        crossing.provenance.received_ns = 1_003_000_000;
        crossing.pnl.as_mut().unwrap().funding_quote = Q;
        (tracker, crossing)
    }

    #[test]
    fn waits_through_break_even_and_reports_one_exact_reduce_only_buy() {
        let mut tracker = after_drawdown();
        let position = -CLIP_BASE * 2;
        assert!(
            observe(&mut tracker, &frame(3, position, 0))
                .proposal
                .is_none()
        );
        let profitable = frame(4, position, 45 * Q);
        let proposal = observe(&mut tracker, &profitable).proposal.unwrap();
        assert_eq!(proposal.target_quote, 45 * Q);
        assert_eq!(proposal.quantity_base, 10_000_000);
        assert_eq!(proposal.side, HedgeSide::Buy);
        assert!(proposal.reduce_only);
        assert_eq!(proposal.expires_ns, 354_000_000);
        assert_eq!(
            tracker.observe(&profitable, 4_000_000),
            Err(ProfitError::OutOfOrder)
        );
        assert!(
            observe(&mut tracker, &frame(5, position, 45 * Q))
                .proposal
                .is_none()
        );
        observe(&mut tracker, &frame(6, position, 0));
        assert!(
            observe(&mut tracker, &frame(7, position, 50 * Q))
                .proposal
                .is_none()
        );
    }

    #[test]
    fn partial_closes_and_additions_preserve_drawdown_and_count_realized_pnl() {
        let mut tracker = after_drawdown();
        let addition = frame(3, -CLIP_BASE * 4, -32 * Q);
        observe(&mut tracker, &addition);
        let partial = frame(4, -CLIP_BASE * 2, 15 * Q);
        let mut pnl = ProfitPnl {
            realized_quote: 30 * Q,
            unrealized_quote: 15 * Q,
            fees_quote: Q,
            funding_quote: 0,
            close_cost_quote: Q,
        };
        let update = observe(
            &mut tracker,
            &ProfitObservation {
                pnl: Some(pnl),
                ..partial
            },
        );
        let episode = update.active.unwrap();
        assert_eq!(episode.max_short_base, 40_000_000);
        assert_eq!(episode.worst_pnl_quote, -45 * Q);
        assert_eq!(episode.marked_pnl_quote, 44 * Q);
        assert_eq!(episode.liquidatable_pnl_quote, 43 * Q);
        assert!(update.proposal.is_none());

        pnl.funding_quote = 2 * Q;
        let crossing = ProfitObservation {
            pnl: Some(pnl),
            ..frame(5, -CLIP_BASE * 2, 0)
        };
        let proposal = observe(&mut tracker, &crossing).proposal.unwrap();
        assert_eq!(proposal.liquidatable_pnl_quote, 45 * Q);
    }

    #[test]
    fn actual_opening_costs_can_create_drawdown_and_estimates_cannot() {
        let mut tracker = ProfitTracker::new(config()).unwrap();
        observe(&mut tracker, &frame(1, 0, 0));
        let opening = ProfitObservation {
            pnl: Some(ProfitPnl {
                realized_quote: 0,
                unrealized_quote: 0,
                fees_quote: 0,
                funding_quote: 0,
                close_cost_quote: 3 * Q,
            }),
            ..frame(2, -CLIP_BASE, 0)
        };
        let episode = observe(&mut tracker, &opening).active.unwrap();
        assert_eq!(episode.liquidatable_pnl_quote, -3 * Q);
        assert_eq!(episode.worst_pnl_quote, 0);
        assert!(
            observe(&mut tracker, &frame(3, -CLIP_BASE, 45 * Q))
                .proposal
                .is_none()
        );
        let mut costs = opening.pnl.unwrap();
        costs.fees_quote = Q;
        let charged = ProfitObservation {
            pnl: Some(costs),
            ..frame(4, -CLIP_BASE, 0)
        };
        assert_eq!(
            observe(&mut tracker, &charged)
                .active
                .unwrap()
                .worst_pnl_quote,
            -Q
        );
    }

    #[test]
    fn manual_action_requires_a_later_monetary_crossing() {
        let mut tracker = after_drawdown();
        let mut manual = frame(3, -CLIP_BASE, 45 * Q);
        manual.manual_action = true;
        assert!(observe(&mut tracker, &manual).proposal.is_none());
        assert!(
            observe(&mut tracker, &frame(4, -CLIP_BASE, 45 * Q))
                .proposal
                .is_none()
        );
        observe(&mut tracker, &frame(5, -CLIP_BASE, 30 * Q));
        assert!(
            observe(&mut tracker, &frame(6, -CLIP_BASE, 45 * Q))
                .proposal
                .is_some()
        );
    }

    #[test]
    fn funding_crosses_with_a_still_fresh_post_manual_mark() {
        let (mut tracker, crossing) = funding_crossing(3_000_000_000);
        let proposal = observe(&mut tracker, &crossing).proposal.unwrap();
        assert_eq!(proposal.liquidatable_pnl_quote, 45 * Q);
        assert_eq!(proposal.mark_received_ns, 3_000_000);
        assert_eq!(proposal.expires_ns, 1_353_000_000);
        assert_eq!(
            tracker.observe(&crossing, 1_003_000_000),
            Err(ProfitError::OutOfOrder)
        );
    }

    #[test]
    fn new_ledger_cannot_cross_using_a_mark_from_before_manual_action() {
        let mut tracker = after_drawdown();
        let manual = ProfitObservation {
            manual_action: true,
            ..frame(3, -CLIP_BASE, 44 * Q)
        };
        observe(&mut tracker, &manual);
        let mut crossing = frame(4, -CLIP_BASE, 44 * Q);
        crossing.mark_received_ns = manual.mark_received_ns;
        crossing.pnl.as_mut().unwrap().funding_quote = Q;
        assert!(observe(&mut tracker, &crossing).proposal.is_none());
    }

    #[test]
    fn trigger_budget_and_mark_freshness_both_bound_funding_crossing() {
        let (mut tracker, crossing) = funding_crossing(3_000_000_000);
        let expired = tracker.observe(&crossing, 1_353_000_001).unwrap();
        assert!(expired.proposal.is_none());

        let (mut tracker, crossing) = funding_crossing(1_100_000_000);
        let proposal = observe(&mut tracker, &crossing).proposal.unwrap();
        assert_eq!(proposal.expires_ns, 1_103_000_000);

        let (mut tracker, crossing) = funding_crossing(1_100_000_000);
        assert_eq!(
            tracker.observe(&crossing, 1_103_000_001),
            Err(ProfitError::InvalidTime)
        );
    }

    #[test]
    fn maximum_configured_mark_age_preserves_the_trigger_deadline() {
        let (mut tracker, crossing) = funding_crossing(u64::MAX);
        let proposal = observe(&mut tracker, &crossing).proposal.unwrap();
        assert_eq!(proposal.expires_ns, 1_353_000_000);
    }

    #[test]
    fn unresolved_orders_and_insufficient_short_require_new_crossings() {
        let mut tracker = after_drawdown();
        let mut blocked = frame(3, -CLIP_BASE * 2, 45 * Q);
        blocked.outstanding_orders = 1;
        assert!(observe(&mut tracker, &blocked).proposal.is_none());
        assert!(
            observe(&mut tracker, &frame(4, -CLIP_BASE * 2, 46 * Q))
                .proposal
                .is_none()
        );
        observe(&mut tracker, &frame(5, -CLIP_BASE * 2, 30 * Q));
        assert!(
            observe(&mut tracker, &frame(6, -CLIP_BASE + 1, 45 * Q))
                .proposal
                .is_none()
        );
        assert!(
            observe(&mut tracker, &frame(7, -CLIP_BASE, 46 * Q))
                .proposal
                .is_none()
        );
        observe(&mut tracker, &frame(8, -CLIP_BASE, 30 * Q));
        assert!(
            observe(&mut tracker, &frame(9, -CLIP_BASE, 45 * Q))
                .proposal
                .is_some()
        );
    }

    #[test]
    fn confirmed_flat_archives_and_resets_history() {
        let mut tracker = after_drawdown();
        observe(&mut tracker, &frame(3, -CLIP_BASE, 45 * Q));
        let mut closed = frame(4, 0, 0);
        closed.mark_received_ns = 0;
        closed.pnl = Some(ProfitPnl {
            realized_quote: 60 * Q,
            unrealized_quote: 0,
            fees_quote: Q,
            funding_quote: -2 * Q,
            close_cost_quote: 0,
        });
        let update = observe(&mut tracker, &closed);
        let archived = update.archived.unwrap();
        assert_eq!(archived.marked_pnl_quote, 57 * Q);
        assert!(archived.history_complete);
        assert!(archived.candidate_emitted);
        assert!(update.active.is_none());
        observe(&mut tracker, &frame(5, -CLIP_BASE, -5 * Q));
        let proposal = observe(&mut tracker, &frame(6, -CLIP_BASE, 5 * Q))
            .proposal
            .unwrap();
        assert_eq!(proposal.episode_id, 5);
        assert_eq!(proposal.target_quote, 5 * Q);
    }

    #[test]
    fn unconfirmed_flat_retains_episode_and_ignores_unattributed_terminal_pnl() {
        let mut tracker = after_drawdown();
        let incomplete_flat = ProfitObservation {
            complete_history: false,
            ..frame(3, 0, 0)
        };
        let update = observe(&mut tracker, &incomplete_flat);
        assert!(update.archived.is_none());
        assert!(!update.active.unwrap().history_complete);

        let update = observe(&mut tracker, &frame(4, -CLIP_BASE, 45 * Q));
        let active = update.active.unwrap();
        assert_eq!(active.id, 2);
        assert_eq!(active.target_quote(), None);
        assert!(update.proposal.is_none());

        let mut flat = frame(5, 0, 0);
        flat.pnl = Some(ProfitPnl {
            realized_quote: 100 * Q,
            unrealized_quote: 0,
            fees_quote: 0,
            funding_quote: 0,
            close_cost_quote: 0,
        });
        let archived = observe(&mut tracker, &flat).archived.unwrap();
        assert_eq!(archived.id, 2);
        assert_eq!(archived.marked_pnl_quote, 45 * Q);
        assert!(!archived.history_complete);

        let next = observe(&mut tracker, &frame(6, -CLIP_BASE, -20 * Q))
            .active
            .unwrap();
        assert_eq!(next.id, 6);
        assert_eq!(next.target_quote(), Some(20 * Q));
    }

    #[test]
    fn startup_short_gap_and_incomplete_history_block_until_flat() {
        let mut tracker = ProfitTracker::new(config()).unwrap();
        assert!(
            !observe(&mut tracker, &frame(1, -CLIP_BASE, -45 * Q))
                .active
                .unwrap()
                .history_complete
        );
        assert!(
            observe(&mut tracker, &frame(2, -CLIP_BASE, 45 * Q))
                .proposal
                .is_none()
        );
        observe(&mut tracker, &frame(3, 0, 0));
        observe(&mut tracker, &frame(4, -CLIP_BASE, -45 * Q));
        assert_eq!(
            tracker.observe(&frame(6, -CLIP_BASE, 45 * Q), 6_000_000),
            Err(ProfitError::Discontinuity)
        );
        assert!(
            observe(&mut tracker, &frame(7, -CLIP_BASE, 50 * Q))
                .proposal
                .is_none()
        );
        observe(&mut tracker, &frame(8, 0, 0));
        let mut incomplete = frame(9, -CLIP_BASE, -45 * Q);
        incomplete.complete_history = false;
        observe(&mut tracker, &incomplete);
        assert!(
            observe(&mut tracker, &frame(10, -CLIP_BASE, 50 * Q))
                .proposal
                .is_none()
        );
    }

    #[test]
    fn stale_future_and_regressed_times_fail_closed() {
        let profitable = frame(3, -CLIP_BASE, 45 * Q);
        for now_ns in [2_000_000, 503_000_001] {
            let mut tracker = after_drawdown();
            assert_eq!(
                tracker.observe(&profitable, now_ns),
                Err(ProfitError::InvalidTime)
            );
        }

        let mut tracker = after_drawdown();
        let mut old_mark = profitable.clone();
        old_mark.mark_received_ns = 1_000_000;
        assert_eq!(
            tracker.observe(&old_mark, 3_000_000),
            Err(ProfitError::InvalidTime)
        );

        let mut tracker = after_drawdown();
        let expired = tracker.observe(&profitable, 353_000_001).unwrap();
        assert!(expired.proposal.is_none());

        let mut tracker = ProfitTracker::new(config()).unwrap();
        tracker.observe(&frame(1, 0, 0), 3_000_000).unwrap();
        assert_eq!(
            tracker.observe(&frame(2, -CLIP_BASE, -45 * Q), 2_500_000),
            Err(ProfitError::InvalidTime)
        );
    }

    #[test]
    fn invalid_flat_ledger_cannot_establish_complete_history() {
        let mut tracker = ProfitTracker::new(config()).unwrap();
        let mut flat = frame(1, 0, 0);
        flat.pnl = frame(1, -CLIP_BASE, -Q).pnl;
        assert_eq!(
            tracker.observe(&flat, 1_000_000),
            Err(ProfitError::InvalidPnl)
        );
        observe(&mut tracker, &frame(2, -CLIP_BASE, -45 * Q));
        let update = observe(&mut tracker, &frame(3, -CLIP_BASE, 45 * Q));
        assert!(!update.active.unwrap().history_complete);
        assert!(update.proposal.is_none());
    }

    #[test]
    fn missing_mark_timestamp_cannot_seed_a_drawdown() {
        let mut tracker = ProfitTracker::new(config()).unwrap();
        observe(&mut tracker, &frame(1, 0, 0));
        let opening = ProfitObservation {
            mark_received_ns: 0,
            ..frame(2, -CLIP_BASE, -45 * Q)
        };
        assert_eq!(
            tracker.observe(&opening, 2_000_000),
            Err(ProfitError::InvalidTime)
        );
        observe(&mut tracker, &frame(2, -CLIP_BASE, -45 * Q));
        let update = observe(&mut tracker, &frame(3, -CLIP_BASE, 45 * Q));
        assert!(!update.active.unwrap().history_complete);
        assert!(update.proposal.is_none());
    }

    #[test]
    fn route_lot_and_overflow_errors_are_explicit() {
        let mut invalid_config = config();
        invalid_config.lot_step_base += 1;
        assert!(matches!(
            ProfitTracker::new(invalid_config),
            Err(ProfitError::InvalidConfig)
        ));

        let mut tracker = after_drawdown();
        let mut wrong_account = frame(3, -CLIP_BASE, 45 * Q);
        wrong_account.scope.account.account = "account-2".into();
        assert_eq!(
            tracker.observe(&wrong_account, 3_000_000),
            Err(ProfitError::ScopeMismatch)
        );

        let overflowing = frame(3, -CLIP_BASE, i64::MIN);
        assert_eq!(
            tracker.observe(&overflowing, 3_000_000),
            Err(ProfitError::Overflow)
        );
    }
}
