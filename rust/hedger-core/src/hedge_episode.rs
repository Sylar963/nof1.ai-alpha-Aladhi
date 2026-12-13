//! Dashboard accounting from observed short fills and account snapshots.
//!
//! Observing a flat account supplies a starting point for FIFO accounting. The
//! tracker records detected breaks in continuity and values only inventory
//! explained by observed fills. Its outputs are diagnostic and carry no fill
//! completeness, funding, close cost, or execution guarantee.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::hedge_ledger::FillAttribution;
use crate::hedge_policy::{BASE_ATOMS_PER_UNIT, HedgeSide};
use crate::hedge_profit::ProfitScope;

const MAX_SEEN_FILLS: usize = 16_384;
const MAX_EPISODE_FILLS: usize = 4_096;
const MAX_FILL_ID_BYTES: usize = 512;
const MAX_ACCOUNT_LAG_NS: u64 = 15_000_000_000;
const MAX_LAGGING_SNAPSHOTS: u8 = 3;

/// A position and outstanding-order observation in a single perpetual scope.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeSnapshot {
    /// Venue, account, perpetual and quote currency of the observation.
    pub scope: ProfitScope,
    /// Signed position in base atoms. Negative quantities are short.
    pub position_base: i64,
    /// Count of outstanding orders in the perpetual scope.
    pub outstanding_orders: u32,
    /// Perpetual mark in quote atoms per whole base unit, when available.
    pub mark_price_quote: Option<i64>,
    /// Whether the caller determined the mark was fresh at this observation.
    pub mark_fresh: bool,
    /// Receipt timestamp in wall-clock nanoseconds, an upper bound on when the account state was observed.
    pub source_wall_ns: u64,
}

/// One execution observed in the fill stream or fill history.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeFill {
    /// Venue, account, perpetual and quote currency of the execution.
    pub scope: ProfitScope,
    /// Venue execution ID shared by the history and stream sources.
    pub id: String,
    /// Executed side in the account's net position.
    pub side: HedgeSide,
    /// Positive executed quantity in base atoms.
    pub quantity_base: i64,
    /// Positive execution price in quote atoms per whole base unit.
    pub price_quote: i64,
    /// Charged fee in quote atoms. A negative fee is a rebate.
    pub fee_quote: Option<i64>,
    /// Venue execution timestamp in wall-clock nanoseconds.
    pub source_ns: u64,
    /// Known origin of the execution, independent of its economic identity.
    pub origin: FillAttribution,
}

/// A journalable observation. Applying the same ordered events reproduces the view.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum EpisodeEvent {
    /// Position, orders and optional mark observed together by the caller.
    Snapshot(EpisodeSnapshot),
    /// Fill from history or the live stream.
    Fill(EpisodeFill),
    /// The caller detected a gap in the observation stream.
    Gap {
        /// Source context for the journal. The dashboard view omits this value.
        reason: String,
    },
}

/// Dashboard state of the observed episode tracker.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeStatus {
    /// Waiting for a flat position with no outstanding orders.
    AwaitingFlat,
    /// A flat starting point is available for the next short.
    Flat,
    /// Newly observed fills or outstanding orders need account confirmation.
    PendingReconciliation,
    /// The position matches observed fills and a usable mark is needed.
    MarkUnavailable,
    /// The current short matches observed fills and has a usable mark.
    Observing,
    /// A detected break requires a new observed flat position.
    Incomplete,
}

/// A stable diagnostic reason with no source or account identifiers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, thiserror::Error)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeError {
    /// No flat starting point has been observed.
    #[error("awaiting an observed flat position with no outstanding orders")]
    AwaitingObservedFlat,
    /// New fills await a position observation.
    #[error("awaiting a position observation after the latest fill")]
    PendingPosition,
    /// The snapshot lacks a mark.
    #[error("perpetual mark is unavailable")]
    MissingMark,
    /// The supplied mark is stale.
    #[error("perpetual mark is stale")]
    StaleMark,
    /// At least one execution has an unknown fee.
    #[error("one or more observed fills have an unknown fee")]
    MissingFees,
    /// The caller detected an observation gap.
    #[error("episode observation stream lost continuity")]
    Discontinuity,
    /// New evidence precedes a previously accepted observation.
    #[error("episode source timestamps are out of order")]
    OutOfOrder,
    /// The snapshot contains unsupported values.
    #[error("invalid episode position snapshot")]
    InvalidSnapshot,
    /// The execution contains unsupported values.
    #[error("invalid observed fill")]
    InvalidFill,
    /// An existing execution ID arrived with different economic details.
    #[error("conflicting observed fill identifier")]
    ConflictingFill,
    /// The retention limit for this episode or its fill IDs was reached.
    #[error("observed fill retention capacity reached")]
    Capacity,
    /// A snapshot or fill identifies long inventory in the short tracker.
    #[error("long inventory crosses the short episode boundary")]
    UnsupportedLong,
    /// Inventory returned to zero and reopened before flat confirmation.
    #[error("short reopened before flat position was observed")]
    UnobservedFlatBoundary,
    /// Observed fills do not explain the scoped account position.
    #[error("position differs from inventory explained by observed fills")]
    PositionMismatch,
    /// A flat snapshot still has outstanding orders.
    #[error("flat position has outstanding orders")]
    UnresolvedOrders,
    /// A quantity or amount exceeds its representable range.
    #[error("observed episode amount exceeds capacity")]
    Overflow,
    /// A snapshot or fill belongs to another account, contract, or currency.
    #[error("observed episode scope mismatch")]
    ScopeMismatch,
}

/// Displayable accounting for one observed episode, in base and quote atoms.
///
/// PnL calculations retain sub-atom precision internally and truncate toward
/// zero when reported in whole quote atoms.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct EpisodeSummary {
    /// Venue timestamp of this episode's first observed sell.
    pub id: u64,
    /// Short quantity at the last position observation explained by fills.
    pub short_base: i64,
    /// Largest fill-derived short quantity through that observation.
    pub max_short_base: i64,
    /// Distinct observed executions included through that observation.
    pub fill_count: usize,
    /// Realized FIFO PnL at the last matching account snapshot, before fees and funding.
    pub realized_gross_quote: Option<i64>,
    /// Marked PnL on open FIFO lots before fees and funding.
    pub unrealized_gross_quote: Option<i64>,
    /// Signed total of fees at the last matching snapshot, when all included fees are known.
    pub fees_quote: Option<i64>,
    /// Realized plus unrealized gross PnL with observed fees deducted.
    pub marked_pnl_quote: Option<i64>,
    /// Minimum of zero and the available marked values observed in this episode.
    pub worst_observed_pnl_quote: Option<i64>,
    /// Magnitude of the worst observed loss, for display only.
    pub provisional_recovery_quote: Option<i64>,
    /// No break has been detected in observed fill history since its flat baseline.
    pub history_continuous: bool,
}

impl EpisodeSummary {
    fn clear_mark(&mut self) {
        self.unrealized_gross_quote = None;
        self.marked_pnl_quote = None;
    }
}

/// Dashboard state, deliberately limited to observational accounting fields.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct EpisodeView {
    /// Whether a baseline and usable current values are available.
    pub status: EpisodeStatus,
    /// Current diagnostic reason, when applicable.
    pub reason: Option<EpisodeError>,
    /// Signed position in the most recent accepted account snapshot, in base atoms.
    pub observed_position_base: Option<i64>,
    /// Wall-clock boundary of the most recent accepted account snapshot.
    pub observed_source_wall_ns: Option<u64>,
    /// The latest snapshot's position matches the observed fill inventory.
    pub reconciled: bool,
    /// The matching snapshot can value active episode inventory with a fresh mark.
    pub valuation_fresh: bool,
    /// Current episode or unresolved episode awaiting flat.
    pub active: Option<EpisodeSummary>,
    /// The most recently closed short episode.
    pub archived: Option<EpisodeSummary>,
}

/// FIFO accounting for a hypothetical reduction of the observed short.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CoverPreview {
    /// Entry proceeds rounded down to quote atoms less the supplied buy cost.
    pub gross_pnl_quote: i64,
    /// Remaining short magnitude in base atoms after the hypothetical cover.
    pub remaining_short_base: i64,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct FillDetails {
    side: HedgeSide,
    quantity_base: i64,
    price_quote: i64,
    source_ns: u64,
}

impl From<&EpisodeFill> for FillDetails {
    fn from(fill: &EpisodeFill) -> Self {
        Self {
            side: fill.side,
            quantity_base: fill.quantity_base,
            price_quote: fill.price_quote,
            source_ns: fill.source_ns,
        }
    }
}

/// Remaining FIFO shorts grouped by the opening execution, in positive base atoms.
/// Observed ownership does not certify upstream history or authorize an order.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ShortOwnership {
    /// Opened by confirmed trader orders.
    pub manual_base: i64,
    /// Opened by confirmed bot orders.
    pub bot_base: i64,
    /// Opening orders without proven attribution.
    pub unknown_base: i64,
}

struct SeenFill {
    origin: FillAttribution,
    ordinal: usize,
    details: FillDetails,
    fee_quote: Option<i64>,
    episode_id: u64,
}

struct ShortLot {
    origin: FillAttribution,
    ordinal: usize,
    quantity_base: i64,
    price_quote: i64,
}

struct Episode {
    lots: VecDeque<ShortLot>,
    short_base: i64,
    max_short_base: i64,
    fill_count: usize,
    realized_numerator: i128,
    known_fees_quote: i128,
    missing_fees: usize,
    worst_numerator: Option<i128>,
    summary: EpisodeSummary,
}

impl Episode {
    fn new(id: u64) -> Self {
        Self {
            lots: VecDeque::new(),
            short_base: 0,
            max_short_base: 0,
            fill_count: 0,
            realized_numerator: 0,
            known_fees_quote: 0,
            missing_fees: 0,
            worst_numerator: None,
            summary: EpisodeSummary {
                id,
                short_base: 0,
                max_short_base: 0,
                fill_count: 0,
                realized_gross_quote: None,
                unrealized_gross_quote: None,
                fees_quote: None,
                marked_pnl_quote: None,
                worst_observed_pnl_quote: None,
                provisional_recovery_quote: None,
                history_continuous: true,
            },
        }
    }

    fn book(&mut self, fill: &EpisodeFill) -> Result<(), EpisodeError> {
        if self.fill_count == MAX_EPISODE_FILLS {
            return Err(EpisodeError::Capacity);
        }

        match fill.side {
            HedgeSide::Sell => {
                if self.short_base == 0 && self.fill_count != 0 {
                    return Err(EpisodeError::UnobservedFlatBoundary);
                }
                self.short_base = self
                    .short_base
                    .checked_add(fill.quantity_base)
                    .ok_or(EpisodeError::Overflow)?;
                self.max_short_base = self.max_short_base.max(self.short_base);
                self.lots.push_back(ShortLot {
                    origin: fill.origin,
                    ordinal: self.fill_count,
                    quantity_base: fill.quantity_base,
                    price_quote: fill.price_quote,
                });
            }
            HedgeSide::Buy => self.close(fill.quantity_base, fill.price_quote)?,
        }

        if let Some(fee) = fill.fee_quote {
            self.known_fees_quote += i128::from(fee);
        } else {
            self.missing_fees += 1;
        }
        self.fill_count += 1;
        self.summary.clear_mark();
        Ok(())
    }

    fn fees_quote(&self) -> Option<i128> {
        (self.missing_fees == 0).then_some(self.known_fees_quote)
    }

    fn close(&mut self, quantity_base: i64, price_quote: i64) -> Result<(), EpisodeError> {
        if quantity_base > self.short_base {
            return Err(EpisodeError::UnsupportedLong);
        }

        let mut remaining = quantity_base;
        while remaining != 0 {
            let lot = self
                .lots
                .front_mut()
                .ok_or(EpisodeError::PositionMismatch)?;
            let matched = remaining.min(lot.quantity_base);
            self.realized_numerator = self
                .realized_numerator
                .checked_add(price_difference(lot.price_quote, price_quote, matched))
                .ok_or(EpisodeError::Overflow)?;
            remaining -= matched;
            lot.quantity_base -= matched;
            if lot.quantity_base == 0 {
                self.lots.pop_front();
            }
        }
        self.short_base -= quantity_base;
        Ok(())
    }

    fn observe(&mut self, mark: Result<i64, EpisodeError>) -> Result<(), EpisodeError> {
        let realized = as_quote_atoms(self.realized_numerator)?;
        let fees = self.fees_quote().map(quote_i64).transpose()?;
        let unrealized = if self.short_base == 0 {
            Some(0)
        } else {
            mark.ok().map(|price| {
                // Total open quantity fits in i64, bounding this sum in i128.
                self.lots
                    .iter()
                    .map(|lot| price_difference(lot.price_quote, price, lot.quantity_base))
                    .sum::<i128>()
            })
        };

        let marked = if let Some((unrealized, fees)) = unrealized.zip(fees) {
            Some(
                self.realized_numerator
                    .checked_add(unrealized)
                    .and_then(|gross| {
                        gross.checked_sub(i128::from(fees) * i128::from(BASE_ATOMS_PER_UNIT))
                    })
                    .ok_or(EpisodeError::Overflow)?,
            )
        } else {
            None
        };

        let worst_numerator = match marked {
            Some(value) => Some(self.worst_numerator.unwrap_or(0).min(value)),
            None => self.worst_numerator,
        };
        let worst = worst_numerator.map(as_quote_atoms).transpose()?;
        let recovery = worst
            .filter(|amount| *amount < 0)
            .map(|amount| amount.checked_neg().ok_or(EpisodeError::Overflow))
            .transpose()?;
        let unrealized = unrealized.map(as_quote_atoms).transpose()?;
        let marked = marked.map(as_quote_atoms).transpose()?;

        self.summary.short_base = self.short_base;
        self.summary.max_short_base = self.max_short_base;
        self.summary.fill_count = self.fill_count;
        self.summary.realized_gross_quote = Some(realized);
        self.summary.fees_quote = fees;
        self.summary.unrealized_gross_quote = unrealized;
        self.summary.marked_pnl_quote = marked;
        self.summary.worst_observed_pnl_quote = worst;
        self.summary.provisional_recovery_quote = recovery;
        self.worst_numerator = worst_numerator;
        Ok(())
    }
}

fn price_difference(entry: i64, exit: i64, quantity: i64) -> i128 {
    (i128::from(entry) - i128::from(exit)) * i128::from(quantity)
}

fn as_quote_atoms(numerator: i128) -> Result<i64, EpisodeError> {
    quote_i64(numerator / i128::from(BASE_ATOMS_PER_UNIT))
}

fn quote_i64(amount: i128) -> Result<i64, EpisodeError> {
    i64::try_from(amount).map_err(|_| EpisodeError::Overflow)
}

fn valid_fill(fill: &EpisodeFill) -> bool {
    !fill.id.is_empty()
        && fill.id.len() <= MAX_FILL_ID_BYTES
        && fill.quantity_base > 0
        && fill.price_quote > 0
        && fill.source_ns != 0
}

struct PendingFills {
    first_source_ns: u64,
    lagging_snapshots: u8,
    positions: Vec<(u64, i64)>,
}

/// Receipt-ordered observed FIFO accounting for a single scoped perpetual.
///
/// The caller supplies snapshots and fills in the order they were processed. While
/// fills await confirmation, a bounded set of account replies may report the
/// previous position or a position explained by a prefix of pending fills.
/// Current valuation is unavailable until reconciliation.
///
/// An execution without an observed flat baseline is ineligible to start an
/// episode and may be submitted again by history after a baseline arrives.
pub struct ObservedEpisode {
    scope: ProfitScope,
    status: EpisodeStatus,
    reason: Option<EpisodeError>,
    reconciled: bool,
    valuation_fresh: bool,
    flat_wall_ns: Option<u64>,
    latest_snapshot: Option<EpisodeSnapshot>,
    reconciled_snapshot_ns: u64,
    latest_fill_ns: u64,
    pending_fills: Option<PendingFills>,
    seen: HashMap<String, SeenFill>,
    episode: Option<Episode>,
    archived: Option<EpisodeSummary>,
}

impl ObservedEpisode {
    /// Wait for the first observed flat position in the supplied scope.
    #[must_use]
    pub fn new(scope: ProfitScope) -> Self {
        Self {
            scope,
            status: EpisodeStatus::AwaitingFlat,
            reason: Some(EpisodeError::AwaitingObservedFlat),
            reconciled: false,
            valuation_fresh: false,
            flat_wall_ns: None,
            latest_snapshot: None,
            reconciled_snapshot_ns: 0,
            latest_fill_ns: 0,
            pending_fills: None,
            seen: HashMap::new(),
            episode: None,
            archived: None,
        }
    }

    /// Apply one observation to the dashboard accounting.
    ///
    /// # Errors
    ///
    /// Rejected inputs in this scope stop current accounting until a new
    /// observed flat baseline. Inputs from another scope leave this tracker unchanged.
    pub fn apply(&mut self, event: &EpisodeEvent) -> Result<(), EpisodeError> {
        let result = match event {
            EpisodeEvent::Snapshot(snapshot) if snapshot.scope == self.scope => {
                self.apply_snapshot(snapshot)
            }
            EpisodeEvent::Fill(fill) if fill.scope == self.scope => self.apply_fill(fill),
            EpisodeEvent::Gap { .. } => {
                self.invalidate(EpisodeError::Discontinuity);
                return Ok(());
            }
            _ => return Err(EpisodeError::ScopeMismatch),
        };

        if let Err(reason) = result {
            self.invalidate(reason);
        }
        result
    }

    /// Return whether a journal may omit this fill as a duplicate or old history.
    ///
    /// Duplicates without new fee or ownership evidence and unseen fills at or before an
    /// established flat boundary may be omitted. Without a baseline, unseen
    /// fills at or before the latest accepted snapshot would also precede any
    /// future flat baseline. Newer fills remain eligible for historical replay.
    #[must_use]
    pub fn can_skip_fill(&self, fill: &EpisodeFill) -> bool {
        if fill.scope != self.scope || !valid_fill(fill) {
            return false;
        }
        match self.seen.get(&fill.id) {
            Some(previous) => {
                previous.details == FillDetails::from(fill)
                    && (fill.origin == FillAttribution::Unknown || previous.origin == fill.origin)
                    && fill
                        .fee_quote
                        .is_none_or(|fee| previous.fee_quote == Some(fee))
            }
            None => self
                .flat_wall_ns
                .or_else(|| {
                    self.latest_snapshot
                        .as_ref()
                        .map(|snapshot| snapshot.source_wall_ns)
                })
                .is_some_and(|boundary| fill.source_ns <= boundary),
        }
    }

    /// Whether this execution identity already has an observed position in FIFO order.
    #[must_use]
    pub fn has_seen_fill(&self, fill: &EpisodeFill) -> bool {
        fill.scope == self.scope && self.seen.contains_key(&fill.id)
    }

    /// Execution time, side and entry price for retained observed executions.
    /// These terms let history reconciliation detect ties even when REST omits a known fill.
    pub fn observed_fill_terms(&self) -> impl Iterator<Item = (u64, HedgeSide, i64)> + '_ {
        self.seen.values().map(|fill| {
            (
                fill.details.source_ns,
                fill.details.side,
                fill.details.price_quote,
            )
        })
    }

    /// Report only matched snapshots. A confirmed flat account has three zero balances.
    #[must_use]
    pub fn short_ownership(&self) -> Option<ShortOwnership> {
        if !self.reconciled
            || !matches!(
                self.status,
                EpisodeStatus::Flat | EpisodeStatus::Observing | EpisodeStatus::MarkUnavailable
            )
        {
            return None;
        }
        let mut totals = ShortOwnership::default();
        if let Some(episode) = &self.episode {
            // All lots are positive and bounded by the checked short balance.
            for lot in &episode.lots {
                match lot.origin {
                    FillAttribution::Manual => totals.manual_base += lot.quantity_base,
                    FillAttribution::Bot => totals.bot_base += lot.quantity_base,
                    FillAttribution::Unknown => totals.unknown_base += lot.quantity_base,
                }
            }
        }
        Some(totals)
    }

    /// Return the oldest unattributed open sell and its remaining FIFO quantity.
    /// Re-observing this exact fill with a confirmed origin cannot open another lot.
    #[must_use]
    pub fn unassigned_short(&self) -> Option<(EpisodeFill, i64)> {
        if !self.reconciled
            || self.status != EpisodeStatus::Observing
            || self.latest_snapshot.as_ref()?.outstanding_orders != 0
        {
            return None;
        }
        let episode = self.episode.as_ref()?;
        let lot = episode
            .lots
            .iter()
            .find(|lot| lot.origin == FillAttribution::Unknown)?;
        let (id, seen) = self.seen.iter().find(|(_, seen)| {
            seen.episode_id == episode.summary.id && seen.ordinal == lot.ordinal
        })?;
        Some((
            EpisodeFill {
                scope: self.scope.clone(),
                id: id.clone(),
                side: seen.details.side,
                quantity_base: seen.details.quantity_base,
                price_quote: seen.details.price_quote,
                source_ns: seen.details.source_ns,
                fee_quote: seen.fee_quote,
                origin: seen.origin,
            },
            lot.quantity_base,
        ))
    }

    /// Read the current diagnostic view and the most recent archived episode.
    #[must_use]
    pub fn view(&self) -> EpisodeView {
        EpisodeView {
            status: self.status,
            reason: self.reason,
            observed_position_base: self
                .latest_snapshot
                .as_ref()
                .map(|snapshot| snapshot.position_base),
            observed_source_wall_ns: self
                .latest_snapshot
                .as_ref()
                .map(|snapshot| snapshot.source_wall_ns),
            reconciled: self.reconciled,
            valuation_fresh: self.valuation_fresh,
            active: self.episode.as_ref().map(|episode| episode.summary.clone()),
            archived: self.archived.clone(),
        }
    }

    /// Preview FIFO PnL for a positive cover quantity and a rounded-up buy cost.
    ///
    /// Returns `None` when the observed inventory is unreconciled, the inputs
    /// cannot describe a cover of that inventory, or arithmetic overflows.
    #[must_use]
    pub fn preview_cover(&self, quantity_base: i64, buy_cost_quote: i64) -> Option<CoverPreview> {
        let episode = self.reconciled_episode()?;
        if !(1..=episode.short_base).contains(&quantity_base) || buy_cost_quote <= 0 {
            return None;
        }

        let mut remaining = quantity_base;
        let mut entry_numerator = 0_i128;
        for lot in &episode.lots {
            let matched = remaining.min(lot.quantity_base);
            entry_numerator += i128::from(lot.price_quote) * i128::from(matched);
            remaining -= matched;
            if remaining == 0 {
                let proceeds = entry_numerator / i128::from(BASE_ATOMS_PER_UNIT);
                return Some(CoverPreview {
                    gross_pnl_quote: i64::try_from(proceeds - i128::from(buy_cost_quote)).ok()?,
                    remaining_short_base: episode.short_base - quantity_base,
                });
            }
        }
        None
    }

    pub(crate) fn scope(&self) -> &ProfitScope {
        &self.scope
    }

    pub(crate) fn latest_snapshot(&self) -> Option<&EpisodeSnapshot> {
        self.latest_snapshot.as_ref()
    }

    pub(crate) fn latest_fill_ns(&self) -> u64 {
        self.latest_fill_ns
    }

    pub(crate) fn shadow_marked_net_quote(
        &self,
        mark_quote: i64,
        funding_quote: i64,
    ) -> Option<i64> {
        let episode = self.reconciled_episode()?;
        let unrealized = episode
            .lots
            .iter()
            .map(|lot| price_difference(lot.price_quote, mark_quote, lot.quantity_base))
            .sum::<i128>();
        let gross = episode.realized_numerator.checked_add(unrealized)?;
        let gross_quote = gross.div_euclid(i128::from(BASE_ATOMS_PER_UNIT));
        i64::try_from(gross_quote - episode.fees_quote()? + i128::from(funding_quote)).ok()
    }

    pub(crate) fn shadow_liquidation_net_quote(
        &self,
        cover_gross_quote: i64,
        cover_fee_quote: i64,
        funding_quote: i64,
    ) -> Option<i64> {
        let episode = self.reconciled_episode()?;
        let realized_quote = episode
            .realized_numerator
            .div_euclid(i128::from(BASE_ATOMS_PER_UNIT));
        let net = realized_quote + i128::from(cover_gross_quote) - episode.fees_quote()?
            + i128::from(funding_quote)
            - i128::from(cover_fee_quote);
        i64::try_from(net).ok()
    }

    fn reconciled_episode(&self) -> Option<&Episode> {
        self.episode
            .as_ref()
            .filter(|episode| self.reconciled && episode.summary.history_continuous)
    }

    fn invalidate(&mut self, reason: EpisodeError) {
        self.flat_wall_ns = None;
        self.pending_fills = None;
        self.status = EpisodeStatus::Incomplete;
        self.reason = Some(reason);
        self.reconciled = false;
        self.valuation_fresh = false;
        if let Some(episode) = &mut self.episode {
            episode.summary.history_continuous = false;
            episode.summary.clear_mark();
        }
    }

    fn apply_fill(&mut self, fill: &EpisodeFill) -> Result<(), EpisodeError> {
        if !valid_fill(fill) {
            return Err(EpisodeError::InvalidFill);
        }

        let details = FillDetails::from(fill);
        if let Some(previous) = self.seen.get_mut(&fill.id) {
            if previous.details != details
                || (fill.origin != FillAttribution::Unknown
                    && previous.origin != FillAttribution::Unknown
                    && previous.origin != fill.origin)
                || previous
                    .fee_quote
                    .zip(fill.fee_quote)
                    .is_some_and(|(before, after)| before != after)
            {
                return Err(EpisodeError::ConflictingFill);
            }
            if previous.origin == FillAttribution::Unknown
                && fill.origin != FillAttribution::Unknown
            {
                previous.origin = fill.origin;
                // The opening lot may already be partially or fully consumed.
                if fill.side == HedgeSide::Sell
                    && let Some(episode) = &mut self.episode
                    && episode.summary.id == previous.episode_id
                    && let Some(lot) = episode
                        .lots
                        .iter_mut()
                        .find(|lot| lot.ordinal == previous.ordinal)
                {
                    lot.origin = fill.origin;
                }
            }
            if let (None, Some(fee)) = (previous.fee_quote, fill.fee_quote) {
                previous.fee_quote = Some(fee);
                if let Some(episode) = &mut self.episode
                    && episode.summary.id == previous.episode_id
                {
                    // The next reconciled snapshot may use the newly known fee.
                    // Past valuations and fill order remain as originally observed.
                    episode.known_fees_quote += i128::from(fee);
                    episode.missing_fees -= 1;
                }
            }
            return Ok(());
        }

        let Some(flat_wall_ns) = self.flat_wall_ns else {
            return Ok(());
        };
        if fill.source_ns <= flat_wall_ns {
            return Ok(());
        }
        if fill.source_ns < self.latest_fill_ns || fill.source_ns <= self.reconciled_snapshot_ns {
            return Err(EpisodeError::OutOfOrder);
        }
        if self.seen.len() == MAX_SEEN_FILLS {
            return Err(EpisodeError::Capacity);
        }
        if fill.side == HedgeSide::Buy && self.episode.is_none() {
            return Err(EpisodeError::UnsupportedLong);
        }

        let episode = self
            .episode
            .get_or_insert_with(|| Episode::new(fill.source_ns));
        let ordinal = episode.fill_count;
        episode.book(fill)?;
        self.seen.insert(
            fill.id.clone(),
            SeenFill {
                ordinal,
                origin: fill.origin,
                details,
                fee_quote: fill.fee_quote,
                episode_id: episode.summary.id,
            },
        );
        self.latest_fill_ns = fill.source_ns;
        self.pending_fills
            .get_or_insert_with(|| PendingFills {
                first_source_ns: fill.source_ns,
                lagging_snapshots: 0,
                positions: Vec::new(),
            })
            .positions
            .push((fill.source_ns, episode.short_base));
        self.status = EpisodeStatus::PendingReconciliation;
        self.reason = Some(EpisodeError::PendingPosition);
        self.reconciled = false;
        self.valuation_fresh = false;
        Ok(())
    }

    fn apply_snapshot(&mut self, snapshot: &EpisodeSnapshot) -> Result<(), EpisodeError> {
        if snapshot.source_wall_ns == 0
            || snapshot.position_base == i64::MIN
            || snapshot.mark_price_quote.is_some_and(|price| price <= 0)
        {
            return Err(EpisodeError::InvalidSnapshot);
        }
        if let Some(previous) = &self.latest_snapshot {
            if snapshot.source_wall_ns == previous.source_wall_ns && snapshot == previous {
                return Ok(());
            }
            if snapshot.source_wall_ns <= previous.source_wall_ns {
                return Err(EpisodeError::OutOfOrder);
            }
        }
        self.latest_snapshot = Some(snapshot.clone());

        if snapshot.position_base > 0 {
            return Err(EpisodeError::UnsupportedLong);
        }
        let confirmed_flat = snapshot.position_base == 0 && snapshot.outstanding_orders == 0;
        if self.flat_wall_ns.is_none() {
            if snapshot.source_wall_ns < self.latest_fill_ns {
                self.reconciled = false;
                return Ok(());
            }
            if confirmed_flat {
                self.establish_flat(snapshot.source_wall_ns);
            } else if self.status == EpisodeStatus::AwaitingFlat {
                self.reason = Some(if snapshot.position_base == 0 {
                    EpisodeError::UnresolvedOrders
                } else {
                    EpisodeError::AwaitingObservedFlat
                });
            } else {
                self.reconciled = self
                    .episode
                    .as_ref()
                    .is_some_and(|episode| episode.short_base == -snapshot.position_base);
            }
            return Ok(());
        }
        let (book_short, confirmed_short) = self.episode.as_ref().map_or((0, 0), |episode| {
            (episode.short_base, episode.summary.short_base)
        });
        let observed_short = -snapshot.position_base;
        let must_wait =
            observed_short != book_short || snapshot.source_wall_ns < self.latest_fill_ns;
        if let Some(pending) = &mut self.pending_fills {
            let expired = snapshot
                .source_wall_ns
                .saturating_sub(pending.first_source_ns)
                > MAX_ACCOUNT_LAG_NS;
            if expired && pending.lagging_snapshots != 0 {
                return Err(EpisodeError::PositionMismatch);
            }
            if must_wait {
                // Independently delivered fills can be ahead of the account reply.
                let matches_prefix = observed_short == confirmed_short
                    || pending.positions.iter().any(|&(source_ns, short)| {
                        source_ns <= snapshot.source_wall_ns && short == observed_short
                    });
                if !matches_prefix || expired || pending.lagging_snapshots == MAX_LAGGING_SNAPSHOTS
                {
                    return Err(EpisodeError::PositionMismatch);
                }
                pending.lagging_snapshots += 1;
                return Ok(());
            }
        } else if must_wait {
            return Err(EpisodeError::PositionMismatch);
        }

        let mark = match (snapshot.mark_price_quote, snapshot.mark_fresh) {
            (Some(price), true) => Ok(price),
            (Some(_), false) => Err(EpisodeError::StaleMark),
            (None, _) => Err(EpisodeError::MissingMark),
        };

        if let Some(episode) = &mut self.episode {
            episode.observe(mark)?;
        }
        self.pending_fills = None;
        self.reconciled_snapshot_ns = snapshot.source_wall_ns;
        self.reconciled = true;
        self.valuation_fresh = self.episode.is_some() && (book_short == 0 || mark.is_ok());

        (self.status, self.reason) = if confirmed_flat {
            if self.episode.is_some() {
                self.establish_flat(snapshot.source_wall_ns);
            }
            (EpisodeStatus::Flat, None)
        } else if book_short == 0 {
            (
                EpisodeStatus::PendingReconciliation,
                Some(EpisodeError::UnresolvedOrders),
            )
        } else if let Err(reason) = mark {
            (EpisodeStatus::MarkUnavailable, Some(reason))
        } else if self
            .episode
            .as_ref()
            .is_some_and(|episode| episode.fees_quote().is_none())
        {
            (EpisodeStatus::Observing, Some(EpisodeError::MissingFees))
        } else {
            (EpisodeStatus::Observing, None)
        };

        Ok(())
    }

    fn establish_flat(&mut self, source_wall_ns: u64) {
        if let Some(mut episode) = self.episode.take() {
            episode.summary.short_base = 0;
            self.archived = Some(episode.summary);
        }
        // When retention is exhausted, confirmed flat gives us a new history
        // boundary. Replays of discarded fills still precede that boundary.
        if self.seen.len() == MAX_SEEN_FILLS {
            self.seen.clear();
        }
        self.flat_wall_ns = Some(source_wall_ns);
        self.reconciled_snapshot_ns = source_wall_ns;
        self.status = EpisodeStatus::Flat;
        self.reason = None;
        self.reconciled = true;
        self.valuation_fresh = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hedge_policy::QUOTE_ATOMS_PER_UNIT as Q;
    use crate::portfolio::AccountKey;

    const CLIP: i64 = BASE_ATOMS_PER_UNIT / 10;

    fn scope() -> ProfitScope {
        ProfitScope {
            account: AccountKey {
                venue: "testnet".into(),
                account: "account-1".into(),
            },
            market: "BTC-PERP".into(),
            quote_currency: "USD".into(),
        }
    }

    fn fill(
        time: u64,
        side: HedgeSide,
        quantity: i64,
        price: i64,
        fee: Option<i64>,
    ) -> EpisodeEvent {
        fill_atoms(
            &format!("fill-{time}"),
            time,
            side,
            quantity,
            price * Q,
            fee.map(|fee| fee * Q),
        )
    }

    fn fill_atoms(
        id: &str,
        time: u64,
        side: HedgeSide,
        quantity: i64,
        price_quote: i64,
        fee_quote: Option<i64>,
    ) -> EpisodeEvent {
        EpisodeEvent::Fill(EpisodeFill {
            scope: scope(),
            id: id.into(),
            side,
            quantity_base: quantity,
            price_quote,
            fee_quote,
            source_ns: time,
            origin: FillAttribution::Manual,
        })
    }

    fn snapshot(time: u64, position: i64, mark: Option<i64>) -> EpisodeEvent {
        EpisodeEvent::Snapshot(EpisodeSnapshot {
            scope: scope(),
            position_base: position,
            outstanding_orders: 0,
            mark_price_quote: mark.map(|price| price * Q),
            mark_fresh: mark.is_some(),
            source_wall_ns: time,
        })
    }

    fn apply_all(tracker: &mut ObservedEpisode, events: &[EpisodeEvent]) {
        for event in events {
            tracker.apply(event).unwrap();
        }
    }

    fn loss_episode() -> ObservedEpisode {
        let mut tracker = ObservedEpisode::new(scope());
        apply_all(
            &mut tracker,
            &[
                snapshot(10, 0, None),
                fill(20, HedgeSide::Sell, CLIP, 1_000, Some(0)),
                snapshot(30, -CLIP, Some(1_400)),
            ],
        );
        tracker
    }

    #[test]
    fn fifo_keeps_the_observed_loss_and_peak_short_through_adds_and_buybacks() {
        let mut tracker = loss_episode();
        let initial = tracker.view().active.unwrap();
        assert_eq!(initial.worst_observed_pnl_quote, Some(-40 * Q));
        assert_eq!(initial.provisional_recovery_quote, Some(40 * Q));
        assert_eq!(initial.max_short_base, CLIP);

        let add = fill(40, HedgeSide::Sell, CLIP, 1_400, Some(0));
        tracker.apply(&add).unwrap();
        let pending = tracker.view();
        assert_eq!(pending.status, EpisodeStatus::PendingReconciliation);
        assert!(!pending.reconciled);
        assert!(!pending.valuation_fresh);
        assert_eq!(pending.active.unwrap().marked_pnl_quote, None);

        apply_all(
            &mut tracker,
            &[
                snapshot(50, -2 * CLIP, Some(1_350)),
                fill(60, HedgeSide::Buy, CLIP, 1_300, Some(0)),
                snapshot(70, -CLIP, Some(1_350)),
            ],
        );
        let partial_view = tracker.view();
        assert_eq!(partial_view.observed_position_base, Some(-CLIP));
        assert!(partial_view.reconciled);
        assert!(partial_view.valuation_fresh);
        let partial = partial_view.active.unwrap();
        assert_eq!(partial.realized_gross_quote, Some(-30 * Q));
        assert_eq!(partial.unrealized_gross_quote, Some(5 * Q));
        assert_eq!(partial.marked_pnl_quote, Some(-25 * Q));
        assert_eq!(partial.max_short_base, 2 * CLIP);
        assert_eq!(partial.provisional_recovery_quote, Some(40 * Q));

        apply_all(
            &mut tracker,
            &[
                fill(80, HedgeSide::Buy, CLIP, 1_400, Some(0)),
                snapshot(90, 0, None),
            ],
        );
        let closed = tracker.view();
        assert_eq!(closed.status, EpisodeStatus::Flat);
        assert!(closed.active.is_none());
        let archived = closed.archived.unwrap();
        assert_eq!(archived.short_base, 0);
        assert_eq!(archived.realized_gross_quote, Some(-30 * Q));
        assert_eq!(archived.marked_pnl_quote, Some(-30 * Q));
        assert_eq!(archived.worst_observed_pnl_quote, Some(-40 * Q));
        assert_eq!(archived.max_short_base, 2 * CLIP);
        assert_eq!(archived.fill_count, 4);
    }

    #[test]
    fn history_and_websocket_share_economic_identity() {
        let mut tracker = loss_episode();
        let mut history = fill(20, HedgeSide::Sell, CLIP, 1_000, Some(0));
        let EpisodeEvent::Fill(execution) = &mut history else {
            unreachable!();
        };
        execution.origin = FillAttribution::Unknown;
        tracker.apply(&history).unwrap();
        assert_eq!(tracker.view().active.unwrap().fill_count, 1);

        let different = fill(20, HedgeSide::Sell, CLIP, 1_001, Some(0));
        assert_eq!(
            tracker.apply(&different),
            Err(EpisodeError::ConflictingFill)
        );
        let interrupted = tracker.view();
        assert_eq!(interrupted.status, EpisodeStatus::Incomplete);
        let episode = interrupted.active.unwrap();
        assert_eq!(episode.worst_observed_pnl_quote, Some(-40 * Q));
        assert!(!episode.history_continuous);
    }

    #[test]
    fn journal_skips_exact_duplicates_and_old_fills_without_skipping_conflicts() {
        let EpisodeEvent::Fill(old) = fill(9, HedgeSide::Sell, CLIP, 1_000, Some(0)) else {
            unreachable!();
        };
        assert!(!ObservedEpisode::new(scope()).can_skip_fill(&old));

        let tracker = loss_episode();
        assert!(tracker.can_skip_fill(&old));
        let EpisodeEvent::Fill(mut known) = fill(20, HedgeSide::Sell, CLIP, 1_000, Some(0)) else {
            unreachable!();
        };
        known.origin = FillAttribution::Unknown;
        assert!(tracker.can_skip_fill(&known));
        known.source_ns = old.source_ns;
        assert!(!tracker.can_skip_fill(&known));
        known.scope.market = "OTHER-PERP".into();
        assert!(!tracker.can_skip_fill(&known));
    }

    #[test]
    fn journal_skips_repeated_cold_history_and_keeps_fills_ahead_of_the_snapshot() {
        let mut tracker = ObservedEpisode::new(scope());
        let EpisodeEvent::Fill(old) = fill(10, HedgeSide::Sell, CLIP, 1_000, Some(0)) else {
            unreachable!();
        };
        let EpisodeEvent::Fill(newer) = fill(40, HedgeSide::Sell, CLIP, 1_000, Some(0)) else {
            unreachable!();
        };
        for time in [10, 20] {
            tracker.apply(&snapshot(time, -CLIP, Some(1_000))).unwrap();
            assert!(tracker.can_skip_fill(&old));
            assert!(!tracker.can_skip_fill(&newer));
        }

        let newer_event = EpisodeEvent::Fill(newer);
        apply_all(
            &mut tracker,
            &[newer_event.clone(), snapshot(30, 0, None), newer_event],
        );
        assert_eq!(tracker.view().active.unwrap().id, 40);
    }

    #[test]
    fn journal_skips_old_history_after_a_gap_and_keeps_known_conflicts() {
        let mut tracker = loss_episode();
        tracker
            .apply(&EpisodeEvent::Gap {
                reason: "observer_restart".into(),
            })
            .unwrap();
        let EpisodeEvent::Fill(old) = fill(25, HedgeSide::Sell, CLIP, 1_000, Some(0)) else {
            unreachable!();
        };
        let EpisodeEvent::Fill(conflict) = fill(20, HedgeSide::Sell, CLIP, 1_001, Some(0)) else {
            unreachable!();
        };
        assert!(tracker.can_skip_fill(&old));
        assert!(!tracker.can_skip_fill(&conflict));
    }

    #[test]
    fn missing_fees_hide_marked_pnl_but_preserve_previously_observed_losses() {
        let mut tracker = loss_episode();
        apply_all(
            &mut tracker,
            &[
                fill(40, HedgeSide::Sell, CLIP, 1_400, None),
                snapshot(50, -2 * CLIP, Some(1_500)),
                fill(60, HedgeSide::Buy, CLIP, 1_400, Some(2)),
                snapshot(70, -CLIP, Some(1_450)),
            ],
        );
        let diagnostics = tracker.view();
        assert_eq!(diagnostics.reason, Some(EpisodeError::MissingFees));
        let episode = diagnostics.active.unwrap();
        assert_eq!(episode.fees_quote, None);
        assert_eq!(episode.marked_pnl_quote, None);
        assert_eq!(episode.unrealized_gross_quote, Some(-5 * Q));
        assert_eq!(episode.provisional_recovery_quote, Some(40 * Q));
    }

    #[test]
    fn history_can_supply_a_missing_fee_without_rebooking_or_revaluing_the_past() {
        let mut tracker = loss_episode();
        let stream = fill(40, HedgeSide::Sell, CLIP, 1_400, None);
        apply_all(
            &mut tracker,
            &[stream.clone(), snapshot(50, -2 * CLIP, Some(2_000))],
        );
        let history = fill(40, HedgeSide::Sell, CLIP, 1_400, Some(2));
        let EpisodeEvent::Fill(row) = &history else {
            unreachable!()
        };
        assert!(!tracker.can_skip_fill(row));
        tracker.apply(&history).unwrap();
        let EpisodeEvent::Fill(row) = &stream else {
            unreachable!()
        };
        assert!(tracker.can_skip_fill(row));
        tracker.apply(&stream).unwrap();
        assert_eq!(tracker.view().active.unwrap().marked_pnl_quote, None);

        tracker
            .apply(&snapshot(60, -2 * CLIP, Some(1_100)))
            .unwrap();
        let episode = tracker.view().active.unwrap();
        assert!(episode.history_continuous);
        assert_eq!(episode.fill_count, 2);
        assert_eq!(episode.fees_quote, Some(2 * Q));
        assert_eq!(episode.marked_pnl_quote, Some(18 * Q));
        assert_eq!(episode.worst_observed_pnl_quote, Some(-40 * Q));
    }

    #[test]
    fn rebate_increases_marked_pnl() {
        let mut tracker = ObservedEpisode::new(scope());
        apply_all(
            &mut tracker,
            &[
                snapshot(10, 0, None),
                fill(20, HedgeSide::Sell, CLIP, 1_000, Some(-2)),
                snapshot(30, -CLIP, Some(1_000)),
            ],
        );
        let episode = tracker.view().active.unwrap();
        assert_eq!(episode.fees_quote, Some(-2 * Q));
        assert_eq!(episode.marked_pnl_quote, Some(2 * Q));
        assert_eq!(episode.worst_observed_pnl_quote, Some(0));
        assert_eq!(episode.provisional_recovery_quote, None);
    }

    #[test]
    fn cold_mid_short_requires_flat_and_does_not_consume_a_racing_fill() {
        let mut tracker = ObservedEpisode::new(scope());
        let live = fill(40, HedgeSide::Sell, CLIP, 1_100, Some(0));
        apply_all(
            &mut tracker,
            &[
                snapshot(10, -CLIP, Some(1_000)),
                fill(20, HedgeSide::Buy, CLIP, 1_000, Some(0)),
                live.clone(),
            ],
        );
        assert_eq!(tracker.view().status, EpisodeStatus::AwaitingFlat);
        assert!(tracker.view().active.is_none());

        apply_all(
            &mut tracker,
            &[
                snapshot(30, 0, None),
                fill(25, HedgeSide::Sell, CLIP, 1_050, Some(0)),
                live,
                snapshot(50, -CLIP, Some(1_200)),
            ],
        );
        let active = tracker.view().active.unwrap();
        assert_eq!(active.id, 40);
        assert_eq!(active.fill_count, 1);
        assert_eq!(active.marked_pnl_quote, Some(-10 * Q));
    }

    #[test]
    fn gap_suspends_marking_preserves_prior_observations_and_archives_at_flat() {
        let mut tracker = loss_episode();
        let gap = EpisodeEvent::Gap {
            reason: "private source detail".into(),
        };
        tracker.apply(&gap).unwrap();
        let interrupted = tracker.view();
        assert_eq!(interrupted.reason, Some(EpisodeError::Discontinuity));
        assert!(!interrupted.reconciled);
        assert!(!interrupted.valuation_fresh);
        let episode = interrupted.active.unwrap();
        assert_eq!(episode.realized_gross_quote, Some(0));
        assert_eq!(episode.fees_quote, Some(0));
        assert_eq!(episode.marked_pnl_quote, None);
        assert_eq!(episode.provisional_recovery_quote, Some(40 * Q));
        assert!(!episode.history_continuous);

        tracker.apply(&snapshot(40, -CLIP, Some(2_000))).unwrap();
        let matching = tracker.view();
        assert!(matching.reconciled);
        assert!(!matching.valuation_fresh);
        let episode = matching.active.unwrap();
        assert_eq!(episode.marked_pnl_quote, None);
        assert_eq!(episode.worst_observed_pnl_quote, Some(-40 * Q));

        tracker.apply(&snapshot(50, 0, None)).unwrap();
        let closed = tracker.view();
        assert_eq!(closed.status, EpisodeStatus::Flat);
        let archived = closed.archived.unwrap();
        assert!(!archived.history_continuous);
        assert_eq!(archived.worst_observed_pnl_quote, Some(-40 * Q));

        apply_all(
            &mut tracker,
            &[
                fill(60, HedgeSide::Sell, CLIP, 1_200, Some(0)),
                snapshot(70, -CLIP, Some(1_210)),
            ],
        );
        let new_episode = tracker.view();
        assert_eq!(new_episode.archived, Some(archived));
        let new_active = new_episode.active.unwrap();
        assert_eq!(new_active.id, 60);
        assert!(new_active.history_continuous);
        assert_eq!(new_active.worst_observed_pnl_quote, Some(-Q));
    }

    #[test]
    fn stale_marks_preserve_observed_losses_and_recover_with_a_fresh_mark() {
        let mut tracker = loss_episode();
        let EpisodeEvent::Snapshot(mut stale) = snapshot(40, -CLIP, Some(1_900)) else {
            unreachable!();
        };
        stale.mark_fresh = false;
        tracker.apply(&EpisodeEvent::Snapshot(stale)).unwrap();
        let stale_view = tracker.view();
        assert_eq!(stale_view.status, EpisodeStatus::MarkUnavailable);
        assert_eq!(stale_view.reason, Some(EpisodeError::StaleMark));
        assert!(stale_view.reconciled);
        assert!(!stale_view.valuation_fresh);
        let episode = stale_view.active.unwrap();
        assert_eq!(episode.unrealized_gross_quote, None);
        assert_eq!(episode.marked_pnl_quote, None);
        assert_eq!(episode.worst_observed_pnl_quote, Some(-40 * Q));

        tracker.apply(&snapshot(50, -CLIP, Some(1_500))).unwrap();
        let fresh = tracker.view();
        assert!(fresh.valuation_fresh);
        assert_eq!(
            fresh.active.unwrap().worst_observed_pnl_quote,
            Some(-50 * Q)
        );
    }

    #[test]
    fn mismatch_preserves_confirmed_accounting_and_requires_a_new_flat_snapshot() {
        let mut tracker = loss_episode();
        assert_eq!(
            tracker.apply(&snapshot(40, -2 * CLIP, Some(2_000))),
            Err(EpisodeError::PositionMismatch),
        );
        let mismatch = tracker.view();
        assert_eq!(mismatch.observed_position_base, Some(-2 * CLIP));
        assert!(!mismatch.reconciled);
        assert!(!mismatch.valuation_fresh);
        let active = mismatch.active.unwrap();
        assert_eq!(active.short_base, CLIP);
        assert_eq!(active.worst_observed_pnl_quote, Some(-40 * Q));
        assert!(!active.history_continuous);

        tracker.apply(&snapshot(50, -CLIP, Some(1_050))).unwrap();
        assert_eq!(tracker.view().status, EpisodeStatus::Incomplete);
        tracker.apply(&snapshot(60, 0, None)).unwrap();
        assert_eq!(tracker.view().status, EpisodeStatus::Flat);
    }

    #[test]
    fn account_snapshot_assembled_before_pending_fill_can_wait_for_newer_evidence() {
        let mut tracker = loss_episode();
        apply_all(
            &mut tracker,
            &[
                fill(40, HedgeSide::Sell, CLIP, 1_300, Some(0)),
                snapshot(35, -CLIP, Some(2_000)),
            ],
        );
        let pending = tracker.view();
        assert_eq!(pending.status, EpisodeStatus::PendingReconciliation);
        assert_eq!(pending.observed_source_wall_ns, Some(35));
        assert!(!pending.reconciled);
        assert!(!pending.valuation_fresh);
        assert_eq!(
            pending.active.unwrap().worst_observed_pnl_quote,
            Some(-40 * Q)
        );

        tracker
            .apply(&snapshot(50, -2 * CLIP, Some(1_300)))
            .unwrap();
        let reconciled = tracker.view();
        assert!(reconciled.reconciled);
        assert!(reconciled.valuation_fresh);
        assert!(reconciled.active.unwrap().history_continuous);

        assert_eq!(
            tracker.apply(&snapshot(49, -2 * CLIP, Some(1_350))),
            Err(EpisodeError::OutOfOrder),
        );
    }

    #[test]
    fn lagging_flat_snapshot_preserves_fifo_accounting_until_the_round_trip_closes() {
        const OPEN_NS: u64 = 1_000_000_000;
        const CLOSE_NS: u64 = OPEN_NS + 119_418_984_800;
        let mut tracker = ObservedEpisode::new(scope());
        apply_all(
            &mut tracker,
            &[
                snapshot(100, 0, None),
                fill_atoms(
                    "sell-1",
                    OPEN_NS,
                    HedgeSide::Sell,
                    16_400_000,
                    47_232 * Q,
                    Some(387_000),
                ),
                fill_atoms(
                    "sell-2",
                    OPEN_NS,
                    HedgeSide::Sell,
                    33_600_000,
                    47_231 * Q,
                    Some(792_800),
                ),
                snapshot(OPEN_NS + 4_305_243, 0, Some(47_215)),
            ],
        );
        let pending_open = tracker.view();
        assert_eq!(pending_open.status, EpisodeStatus::PendingReconciliation);
        assert!(!pending_open.reconciled);
        assert!(!pending_open.valuation_fresh);
        assert!(pending_open.active.unwrap().history_continuous);

        let EpisodeEvent::Snapshot(mut open) =
            snapshot(OPEN_NS + 4_184_553_641, -50_000_000, Some(47_215))
        else {
            unreachable!();
        };
        open.mark_price_quote = Some(47_215_090_000);
        apply_all(
            &mut tracker,
            &[
                EpisodeEvent::Snapshot(open),
                fill_atoms(
                    "buy-1",
                    CLOSE_NS,
                    HedgeSide::Buy,
                    2_900_000,
                    47_190 * Q,
                    Some(68_400),
                ),
                fill_atoms(
                    "buy-2",
                    CLOSE_NS,
                    HedgeSide::Buy,
                    13_500_000,
                    47_212 * Q,
                    Some(318_300),
                ),
                fill_atoms(
                    "buy-3",
                    CLOSE_NS,
                    HedgeSide::Buy,
                    33_600_000,
                    47_213 * Q,
                    Some(792_100),
                ),
                snapshot(CLOSE_NS - 1_315_892_774, -50_000_000, Some(47_500)),
            ],
        );
        let pending_close = tracker.view();
        assert_eq!(pending_close.status, EpisodeStatus::PendingReconciliation);
        let active = pending_close.active.unwrap();
        assert_eq!(active.marked_pnl_quote, None);
        assert_eq!(active.worst_observed_pnl_quote, Some(-367_900));

        tracker
            .apply(&snapshot(CLOSE_NS + 2_997_130_518, 0, None))
            .unwrap();
        let closed = tracker.view();
        assert_eq!(closed.status, EpisodeStatus::Flat);
        let archived = closed.archived.unwrap();
        assert!(archived.history_continuous);
        assert_eq!(archived.fill_count, 5);
        assert_eq!(archived.max_short_base, 50_000_000);
        assert_eq!(archived.realized_gross_quote, Some(996_600));
        assert_eq!(archived.fees_quote, Some(2_358_600));
        assert_eq!(archived.marked_pnl_quote, Some(-1_362_000));
        assert_eq!(archived.worst_observed_pnl_quote, Some(-1_362_000));
    }

    #[test]
    fn another_fill_at_the_same_timestamp_can_follow_a_lagging_snapshot() {
        let mut tracker = loss_episode();
        apply_all(
            &mut tracker,
            &[
                fill(40, HedgeSide::Sell, CLIP, 1_100, Some(0)),
                snapshot(45, -CLIP, Some(2_000)),
                fill_atoms("second-fill", 40, HedgeSide::Sell, CLIP, 1_200 * Q, Some(0)),
                snapshot(50, -3 * CLIP, Some(1_100)),
            ],
        );
        let view = tracker.view();
        assert!(view.valuation_fresh);
        let active = view.active.unwrap();
        assert!(active.history_continuous);
        assert_eq!(active.fill_count, 3);
        assert_eq!(active.worst_observed_pnl_quote, Some(-40 * Q));
    }

    #[test]
    fn lagging_snapshot_does_not_allow_an_out_of_order_fill() {
        let mut tracker = loss_episode();
        apply_all(
            &mut tracker,
            &[
                fill(40, HedgeSide::Sell, CLIP, 1_100, Some(0)),
                snapshot(45, -CLIP, Some(2_000)),
            ],
        );
        assert_eq!(
            tracker.apply(&fill(39, HedgeSide::Sell, CLIP, 1_200, Some(0))),
            Err(EpisodeError::OutOfOrder),
        );
        assert!(!tracker.view().active.unwrap().history_continuous);
    }

    #[test]
    fn fills_awaiting_reconciliation_do_not_explain_an_unexpected_position() {
        let mut tracker = loss_episode();
        tracker
            .apply(&fill(40, HedgeSide::Sell, CLIP, 1_100, Some(0)))
            .unwrap();
        assert_eq!(
            tracker.apply(&snapshot(45, -3 * CLIP, Some(2_000))),
            Err(EpisodeError::PositionMismatch),
        );
        assert!(!tracker.view().active.unwrap().history_continuous);
    }

    #[test]
    fn account_reply_between_two_observed_fills_waits_for_the_full_prefix() {
        let mut tracker = loss_episode();
        apply_all(
            &mut tracker,
            &[
                fill(40, HedgeSide::Sell, CLIP, 1_100, Some(0)),
                fill(50, HedgeSide::Sell, CLIP, 1_200, Some(0)),
                snapshot(45, -2 * CLIP, Some(2_000)),
            ],
        );
        let pending = tracker.view();
        assert_eq!(pending.status, EpisodeStatus::PendingReconciliation);
        assert!(!pending.valuation_fresh);

        tracker
            .apply(&snapshot(55, -3 * CLIP, Some(1_100)))
            .unwrap();
        let view = tracker.view();
        assert!(view.valuation_fresh);
        let active = view.active.unwrap();
        assert!(active.history_continuous);
        assert_eq!(active.fill_count, 3);
        assert_eq!(active.worst_observed_pnl_quote, Some(-40 * Q));
    }

    #[test]
    fn only_distinct_lagging_replies_count_toward_the_reconciliation_limit() {
        let mut tracker = loss_episode();
        tracker
            .apply(&fill(40, HedgeSide::Sell, CLIP, 1_100, Some(0)))
            .unwrap();
        for time in 50..50 + u64::from(MAX_LAGGING_SNAPSHOTS) {
            let lagging = snapshot(time, -CLIP, Some(2_000));
            tracker.apply(&lagging).unwrap();
            tracker.apply(&lagging).unwrap();
        }
        assert_eq!(tracker.view().status, EpisodeStatus::PendingReconciliation);
        assert_eq!(
            tracker.apply(&snapshot(60, -CLIP, Some(2_000))),
            Err(EpisodeError::PositionMismatch),
        );
        tracker
            .apply(&snapshot(70, -2 * CLIP, Some(1_100)))
            .unwrap();
        let view = tracker.view();
        assert_eq!(view.status, EpisodeStatus::Incomplete);
        assert!(!view.valuation_fresh);
        assert!(!view.active.unwrap().history_continuous);
    }

    #[test]
    fn a_new_fill_cannot_extend_an_expired_account_reconciliation_window() {
        let mut tracker = loss_episode();
        apply_all(
            &mut tracker,
            &[
                fill(40, HedgeSide::Sell, CLIP, 1_100, Some(0)),
                snapshot(45, -CLIP, Some(2_000)),
                fill(
                    39 + MAX_ACCOUNT_LAG_NS,
                    HedgeSide::Sell,
                    CLIP,
                    1_200,
                    Some(0),
                ),
            ],
        );
        assert_eq!(
            tracker.apply(&snapshot(41 + MAX_ACCOUNT_LAG_NS, -3 * CLIP, Some(2_000))),
            Err(EpisodeError::PositionMismatch),
        );
        assert!(!tracker.view().active.unwrap().history_continuous);
    }

    #[test]
    fn late_unseen_fill_invalidates_history_but_prebaseline_fills_are_ignored() {
        let mut tracker = loss_episode();
        tracker
            .apply(&fill(9, HedgeSide::Sell, CLIP, 1_000, Some(0)))
            .unwrap();
        assert_eq!(tracker.view().status, EpisodeStatus::Observing);
        assert_eq!(
            tracker.apply(&fill(25, HedgeSide::Sell, CLIP, 1_000, Some(0))),
            Err(EpisodeError::OutOfOrder),
        );
        assert_eq!(tracker.view().status, EpisodeStatus::Incomplete);
    }

    #[test]
    fn unresolved_orders_prevent_archiving_before_a_new_sell() {
        let mut tracker = loss_episode();
        tracker
            .apply(&fill(40, HedgeSide::Buy, CLIP, 1_400, Some(0)))
            .unwrap();
        let EpisodeEvent::Snapshot(mut unresolved) = snapshot(50, 0, None) else {
            unreachable!();
        };
        unresolved.outstanding_orders = 1;
        tracker.apply(&EpisodeEvent::Snapshot(unresolved)).unwrap();
        let view = tracker.view();
        assert_eq!(view.reason, Some(EpisodeError::UnresolvedOrders));
        assert!(view.archived.is_none());

        assert_eq!(
            tracker.apply(&fill(60, HedgeSide::Sell, CLIP, 1_000, Some(0))),
            Err(EpisodeError::UnobservedFlatBoundary),
        );
        assert_eq!(tracker.view().status, EpisodeStatus::Incomplete);
    }

    #[test]
    fn overbuy_does_not_book_long_inventory() {
        let mut tracker = loss_episode();
        assert_eq!(
            tracker.apply(&fill(40, HedgeSide::Buy, CLIP + 1, 1_400, Some(0))),
            Err(EpisodeError::UnsupportedLong),
        );
        let episode = tracker.view().active.unwrap();
        assert_eq!(episode.fill_count, 1);
        assert_eq!(episode.worst_observed_pnl_quote, Some(-40 * Q));
    }

    #[test]
    fn foreign_scope_rejection_leaves_previous_view_intact() {
        let mut tracker = loss_episode();
        let before = tracker.view();
        let EpisodeEvent::Snapshot(mut foreign) = snapshot(40, 0, None) else {
            unreachable!();
        };
        foreign.scope.account.account = "private-other-account".into();
        let error = tracker.apply(&EpisodeEvent::Snapshot(foreign)).unwrap_err();
        assert_eq!(error, EpisodeError::ScopeMismatch);
        assert_eq!(tracker.view(), before);
        assert!(!error.to_string().contains("private-other-account"));
    }

    #[test]
    fn capacity_limit_preserves_last_observation() {
        let mut tracker = loss_episode();
        for time in 40..40 + MAX_EPISODE_FILLS as u64 - 1 {
            tracker
                .apply(&fill(time, HedgeSide::Sell, CLIP, 1_000, Some(0)))
                .unwrap();
        }
        let extra = fill(5_000, HedgeSide::Sell, CLIP, 1_000, Some(0));
        assert_eq!(tracker.apply(&extra), Err(EpisodeError::Capacity));
        let view = tracker.view();
        assert_eq!(view.status, EpisodeStatus::Incomplete);
        assert_eq!(view.active.unwrap().worst_observed_pnl_quote, Some(-40 * Q));
    }

    #[test]
    fn journal_replays_two_episodes_and_restart_gap_deterministically() {
        let events = [
            snapshot(10, 0, None),
            fill(20, HedgeSide::Sell, CLIP, 1_000, Some(1)),
            snapshot(30, -CLIP, Some(1_400)),
            fill(40, HedgeSide::Buy, CLIP, 1_300, Some(2)),
            snapshot(50, 0, None),
            fill(60, HedgeSide::Sell, CLIP, 1_000, Some(0)),
            snapshot(70, -CLIP, Some(1_500)),
            EpisodeEvent::Gap {
                reason: "observer_restart".into(),
            },
            snapshot(80, -CLIP, Some(1_800)),
        ];
        let mut live = ObservedEpisode::new(scope());
        apply_all(&mut live, &events);
        let view = live.view();
        assert_eq!(view.status, EpisodeStatus::Incomplete);
        assert_eq!(
            view.active.as_ref().unwrap().worst_observed_pnl_quote,
            Some(-50 * Q)
        );
        assert_eq!(
            view.archived.as_ref().unwrap().worst_observed_pnl_quote,
            Some(-41 * Q)
        );

        let serialized = serde_json::to_string(&events).unwrap();
        let decoded: Vec<EpisodeEvent> = serde_json::from_str(&serialized).unwrap();
        let mut restarted = ObservedEpisode::new(scope());
        apply_all(&mut restarted, &decoded);
        assert_eq!(restarted.view(), view);
        assert!(serde_json::to_value(view).is_ok());
    }

    #[test]
    fn journal_events_reject_unknown_fields() {
        for event in [
            snapshot(10, 0, None),
            fill(20, HedgeSide::Sell, CLIP, 1_000, Some(0)),
            EpisodeEvent::Gap {
                reason: "restart".into(),
            },
        ] {
            let mut value = serde_json::to_value(event).unwrap();
            value["unknown_field"] = true.into();
            assert!(serde_json::from_value::<EpisodeEvent>(value).is_err());
        }
    }

    #[test]
    fn ownership_follows_opening_lots_across_partial_covers_and_late_evidence() {
        let mut tracker = ObservedEpisode::new(scope());
        assert_eq!(tracker.short_ownership(), None);
        tracker.apply(&snapshot(10, 0, None)).unwrap();
        assert_eq!(tracker.short_ownership(), Some(ShortOwnership::default()));
        let EpisodeEvent::Fill(mut entry) = fill(20, HedgeSide::Sell, 2 * CLIP, 1000, Some(0))
        else {
            unreachable!()
        };
        entry.origin = FillAttribution::Unknown;
        tracker.apply(&EpisodeEvent::Fill(entry.clone())).unwrap();
        assert_eq!(tracker.short_ownership(), None);
        apply_all(
            &mut tracker,
            &[
                fill(21, HedgeSide::Sell, CLIP, 1010, Some(0)),
                fill(22, HedgeSide::Buy, CLIP, 990, Some(0)),
                snapshot(30, -2 * CLIP, Some(1000)),
            ],
        );
        assert_eq!(
            tracker.short_ownership(),
            Some(ShortOwnership {
                manual_base: CLIP,
                bot_base: 0,
                unknown_base: CLIP
            })
        );
        let before = tracker.view();
        entry.origin = FillAttribution::Bot;
        assert!(!tracker.can_skip_fill(&entry));
        tracker.apply(&EpisodeEvent::Fill(entry.clone())).unwrap();
        assert!(tracker.can_skip_fill(&entry));
        assert_eq!(before, tracker.view());
        assert_eq!(
            tracker.short_ownership(),
            Some(ShortOwnership {
                manual_base: CLIP,
                bot_base: CLIP,
                unknown_base: 0
            })
        );
        apply_all(
            &mut tracker,
            &[
                fill(40, HedgeSide::Buy, CLIP + CLIP / 2, 990, Some(0)),
                snapshot(50, -CLIP / 2, Some(990)),
            ],
        );
        assert_eq!(
            tracker.short_ownership(),
            Some(ShortOwnership {
                manual_base: CLIP / 2,
                bot_base: 0,
                unknown_base: 0
            })
        );
        entry.origin = FillAttribution::Manual;
        assert!(!tracker.can_skip_fill(&entry));
        assert_eq!(
            tracker.apply(&EpisodeEvent::Fill(entry)),
            Err(EpisodeError::ConflictingFill)
        );
        assert_eq!(tracker.short_ownership(), None);
    }
}
