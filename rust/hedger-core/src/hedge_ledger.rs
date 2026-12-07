//! Fill-derived accounting for a reconciled perpetual short, with no exchange I/O.
//!
//! A complete account frame establishes the position and unresolved order count.
//! The ordered fill delta explains every inventory change since the previous
//! frame. The ledger starts at verified flat and joins manual and bot fills
//! into one episode until the account is again confirmed flat.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::hedge_policy::{BASE_ATOMS_PER_UNIT, HedgeSide};
use crate::hedge_profit::{ProfitObservation, ProfitPnl, ProfitScope};
use crate::portfolio::Provenance;

const MAX_SEEN_FILLS: usize = 16_384;
const MAX_EPISODE_FILLS: usize = 4_096;
const MAX_FILL_ID_BYTES: usize = 256;

/// Origin established from account and order evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FillAttribution {
    /// The trader initiated the order.
    Manual,
    /// A correlated bot order produced the fill.
    Bot,
    /// The source has yet to establish who initiated the order.
    Unknown,
}

/// One exchange fill, including one partial execution of a larger order.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HedgeFill {
    /// The venue account, perpetual market and quote currency of the fill.
    pub scope: ProfitScope,
    /// Stable venue fill identifier within the scope.
    pub id: String,
    /// Executed side in the shared net position.
    pub side: HedgeSide,
    /// Positive executed quantity in base atoms.
    pub quantity_base: i64,
    /// Positive execution price in quote atoms per whole base unit.
    pub price_quote: i64,
    /// Nonnegative booked fee in quote atoms, when established.
    pub fee_quote: Option<i64>,
    /// Fill receipt on the account clock and optional exchange publication time.
    pub provenance: Provenance,
    /// Origin of the fill within the shared position.
    pub attribution: FillAttribution,
}

/// Current mark and incremental close cost in the episode quote currency.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HedgeValuation {
    /// Positive perpetual mark in quote atoms per whole base unit.
    pub mark_price_quote: i64,
    /// Receipt time of the oldest input used in the valuation.
    pub mark_received_ns: u64,
    /// Conservative estimate in quote atoms to close the remaining short.
    pub close_cost_quote: Option<i64>,
}

/// Normalized account evidence measured at the end of a fill delta.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HedgeLedgerSnapshot {
    /// Approved scope of the reconciled data.
    pub scope: ProfitScope,
    /// Account receipt with the contiguous normalized account sequence.
    pub provenance: Provenance,
    /// Strictly increasing revision across sessions for this scope.
    pub version: u64,
    /// Signed perpetual position in base atoms.
    pub position_base: i64,
    /// Count of open and unresolved orders that can change the scoped position.
    pub outstanding_orders: u32,
    /// The current position and outstanding orders are independently reconciled.
    pub account_complete: bool,
    /// The ordered fill delta is complete since the previous reconciliation.
    /// For a new flat baseline, the source has established a fresh fill watermark.
    pub fills_complete: bool,
    /// A manual action in this revision beyond the origin of included fills.
    pub manual_action: bool,
    /// Complete signed funding in quote atoms attributable to this episode alone.
    /// Positive values are credits. Unknown or account-wide funding is absent.
    pub funding_quote: Option<i64>,
    /// Mark and whole-position close cost, when available.
    pub valuation: Option<HedgeValuation>,
}

/// Why a reconciled episode cannot supply complete profit evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HedgeLedgerWait {
    /// The snapshot or fill describes a different account, market or currency.
    ScopeMismatch,
    /// The account revision or receipt precedes previously accepted evidence.
    OutOfOrder,
    /// The account stream lost sequence or session continuity.
    Discontinuity,
    /// The position or open orders have yet to reconcile.
    IncompleteAccount,
    /// The fill source cannot certify a complete ordered delta.
    IncompleteFills,
    /// A complete flat baseline with no unresolved orders is needed.
    AwaitingVerifiedFlat,
    /// Fill values or receipt ordering failed validation.
    InvalidFill,
    /// A previously observed ID arrived with different fill details.
    ConflictingFill,
    /// The episode or fill identifier retention limit was reached.
    Capacity,
    /// A buy would exceed the reconciled short and create long inventory.
    UnmatchedBuy,
    /// A fill crossed flat and another episode began before reconciliation.
    /// Replaying that boundary requires separate complete observations.
    UnobservedFlatBoundary,
    /// The fill delta does not explain the signed account position.
    PositionMismatch,
    /// A fill lacks a confirmed fee for the episode.
    MissingFees,
    /// Funding for this episode is unavailable.
    MissingFunding,
    /// A mark for the remaining short is unavailable.
    MissingValuation,
    /// The estimate to close the remaining short is unavailable.
    MissingCloseCost,
    /// The supplied valuation contains an invalid amount or receipt time.
    InvalidValuation,
    /// A quantity or amount cannot be represented exactly in its output unit.
    Overflow,
    /// Zero inventory still has open or unresolved orders.
    UnresolvedOrders,
    /// An earlier observation of this episode lacked complete profit evidence.
    IncompleteEpisode,
}

/// Normalized observation and reason when some profit evidence is unavailable.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct HedgeLedgerUpdate {
    /// Pass every new revision to the observer, including incomplete revisions.
    pub observation: ProfitObservation,
    /// Missing evidence or failed validation at this reconciliation.
    pub waiting: Option<HedgeLedgerWait>,
}

struct Cursor {
    provenance: Provenance,
    version: u64,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct FillDetails {
    side: HedgeSide,
    quantity_base: i64,
    price_quote: i64,
    fee_quote: Option<i64>,
    source_ns: Option<u64>,
    attribution: FillAttribution,
}

impl From<&HedgeFill> for FillDetails {
    fn from(fill: &HedgeFill) -> Self {
        Self {
            side: fill.side,
            quantity_base: fill.quantity_base,
            price_quote: fill.price_quote,
            fee_quote: fill.fee_quote,
            source_ns: fill.provenance.source_ns,
            attribution: fill.attribution,
        }
    }
}

struct ShortLot {
    quantity_base: i64,
    entry_price_quote: i64,
}

struct Episode {
    lots: VecDeque<ShortLot>,
    short_base: i64,
    fill_count: usize,
    realized_numerator: i128,
    fees_quote: Option<i64>,
    history_complete: bool,
    last_mark_ns: u64,
}

impl Default for Episode {
    fn default() -> Self {
        Self {
            lots: VecDeque::new(),
            short_base: 0,
            fill_count: 0,
            realized_numerator: 0,
            fees_quote: Some(0),
            history_complete: true,
            last_mark_ns: 0,
        }
    }
}

impl Episode {
    fn book(&mut self, fill: &HedgeFill) -> Result<(), HedgeLedgerWait> {
        if self.fill_count == MAX_EPISODE_FILLS {
            return Err(HedgeLedgerWait::Capacity);
        }
        match fill.side {
            HedgeSide::Sell => {
                self.short_base = self
                    .short_base
                    .checked_add(fill.quantity_base)
                    .ok_or(HedgeLedgerWait::Overflow)?;
                self.lots.push_back(ShortLot {
                    quantity_base: fill.quantity_base,
                    entry_price_quote: fill.price_quote,
                });
            }
            HedgeSide::Buy => self.close(fill.quantity_base, fill.price_quote)?,
        }
        self.fees_quote = match (self.fees_quote, fill.fee_quote) {
            (Some(total), Some(fee)) => {
                Some(total.checked_add(fee).ok_or(HedgeLedgerWait::Overflow)?)
            }
            _ => None,
        };
        self.fill_count += 1;
        Ok(())
    }

    fn close(&mut self, quantity_base: i64, price_quote: i64) -> Result<(), HedgeLedgerWait> {
        if quantity_base > self.short_base {
            return Err(HedgeLedgerWait::UnmatchedBuy);
        }
        let mut remaining = quantity_base;
        while remaining > 0 {
            let lot = self
                .lots
                .front_mut()
                .ok_or(HedgeLedgerWait::PositionMismatch)?;
            let matched = remaining.min(lot.quantity_base);
            self.realized_numerator = self
                .realized_numerator
                .checked_add(price_difference_value(
                    lot.entry_price_quote,
                    price_quote,
                    matched,
                ))
                .ok_or(HedgeLedgerWait::Overflow)?;
            remaining -= matched;
            lot.quantity_base -= matched;
            if lot.quantity_base == 0 {
                self.lots.pop_front();
            }
        }
        self.short_base -= quantity_base;
        Ok(())
    }

    fn pnl(&mut self, snapshot: &HedgeLedgerSnapshot) -> Result<(ProfitPnl, u64), HedgeLedgerWait> {
        let fees_quote = self.fees_quote.ok_or(HedgeLedgerWait::MissingFees)?;
        let funding_quote = snapshot
            .funding_quote
            .ok_or(HedgeLedgerWait::MissingFunding)?;
        let (unrealized_quote, close_cost_quote, mark_ns) = if self.short_base == 0 {
            (0, 0, 0)
        } else {
            let valuation = snapshot
                .valuation
                .ok_or(HedgeLedgerWait::MissingValuation)?;
            let cost = valuation
                .close_cost_quote
                .ok_or(HedgeLedgerWait::MissingCloseCost)?;
            let mark_ns = valuation.mark_received_ns;
            if valuation.mark_price_quote <= 0
                || cost < 0
                || mark_ns == 0
                || mark_ns < self.last_mark_ns
                || mark_ns > snapshot.provenance.received_ns
            {
                return Err(HedgeLedgerWait::InvalidValuation);
            }
            self.last_mark_ns = mark_ns;
            let numerator = self.lots.iter().try_fold(0_i128, |value, lot| {
                value
                    .checked_add(price_difference_value(
                        lot.entry_price_quote,
                        valuation.mark_price_quote,
                        lot.quantity_base,
                    ))
                    .ok_or(HedgeLedgerWait::Overflow)
            })?;
            (to_quote_atoms(numerator)?, cost, mark_ns)
        };
        let realized_quote = to_quote_atoms(self.realized_numerator)?;
        let marked = i128::from(realized_quote) + i128::from(unrealized_quote)
            - i128::from(fees_quote)
            + i128::from(funding_quote);
        if marked <= i128::from(i64::MIN) || marked > i128::from(i64::MAX) {
            return Err(HedgeLedgerWait::Overflow);
        }
        i64::try_from(marked - i128::from(close_cost_quote))
            .map_err(|_| HedgeLedgerWait::Overflow)?;
        Ok((
            ProfitPnl {
                realized_quote,
                unrealized_quote,
                fees_quote,
                funding_quote,
                close_cost_quote,
            },
            mark_ns,
        ))
    }
}

fn price_difference_value(entry_price: i64, exit_price: i64, quantity: i64) -> i128 {
    (i128::from(entry_price) - i128::from(exit_price)) * i128::from(quantity)
}

fn to_quote_atoms(numerator: i128) -> Result<i64, HedgeLedgerWait> {
    // Round each reported subtotal down by less than one quote atom. Retaining
    // the exact realized numerator avoids compounding rounding per fill.
    i64::try_from(numerator.div_euclid(i128::from(BASE_ATOMS_PER_UNIT)))
        .map_err(|_| HedgeLedgerWait::Overflow)
}

/// Bounded FIFO cost basis for a single short perpetual scope.
///
/// The caller supplies all fills in execution order and their local receipts
/// in receipt order. Retained IDs survive confirmed flat and reconnects.
/// After lost continuity or capacity exhaustion, recovery requires a verified
/// flat and a fresh upstream fill watermark. A full ID cache can be reset
/// at that boundary because the source has certified a new watermark.
pub struct HedgeLedger {
    scope: ProfitScope,
    cursor: Option<Cursor>,
    episode: Option<Episode>,
    seen: HashMap<String, FillDetails>,
}

impl HedgeLedger {
    /// Start with no certified inventory or episode history.
    pub fn new(scope: ProfitScope) -> Self {
        Self {
            scope,
            cursor: None,
            episode: None,
            seen: HashMap::new(),
        }
    }

    /// Reconcile an account snapshot against the fills through its revision.
    ///
    /// New fills must be scoped to this account and received between the prior
    /// and current reconciliations. Identical fill ID replays are idempotent.
    /// A complete baseline requires zero position, zero unresolved orders and
    /// an empty fill delta with a certified watermark.
    ///
    /// Unavailable valuations invalidate the episode's observed profit history.
    /// Later known amounts may report its current accounting, with history still
    /// marked incomplete until flat. A confirmed flat always establishes the
    /// next baseline, even if the closed episode's final amounts are unavailable.
    pub fn reconcile(
        &mut self,
        snapshot: &HedgeLedgerSnapshot,
        fills: &[HedgeFill],
    ) -> HedgeLedgerUpdate {
        let mut observation = ProfitObservation {
            scope: snapshot.scope.clone(),
            provenance: snapshot.provenance,
            version: snapshot.version,
            mark_received_ns: 0,
            position_base: snapshot.position_base,
            pnl: None,
            complete_history: false,
            manual_action: snapshot.manual_action,
            outstanding_orders: snapshot.outstanding_orders,
        };
        let waiting = self.apply(snapshot, fills, &mut observation);
        HedgeLedgerUpdate {
            observation,
            waiting,
        }
    }

    fn apply(
        &mut self,
        snapshot: &HedgeLedgerSnapshot,
        fills: &[HedgeFill],
        observation: &mut ProfitObservation,
    ) -> Option<HedgeLedgerWait> {
        if self.scope != snapshot.scope {
            return Some(HedgeLedgerWait::ScopeMismatch);
        }
        let provenance = snapshot.provenance;
        let previous = self.cursor.as_ref().map(|cursor| cursor.provenance);
        if self.cursor.as_ref().is_some_and(|cursor| {
            snapshot.version <= cursor.version
                || provenance.session < cursor.provenance.session
                || provenance.received_ns < cursor.provenance.received_ns
                || (provenance.session == cursor.provenance.session
                    && matches!(
                        (provenance.sequence, cursor.provenance.sequence),
                        (Some(next), Some(last)) if next <= last
                    ))
        }) {
            return Some(HedgeLedgerWait::OutOfOrder);
        }
        self.cursor = Some(Cursor {
            provenance,
            version: snapshot.version,
        });
        let discontinuity = provenance.sequence.is_none()
            || previous.is_some_and(|prev| {
                provenance.session != prev.session
                    || prev.sequence.and_then(|seq| seq.checked_add(1)) != provenance.sequence
            });
        if discontinuity || !snapshot.account_complete || !snapshot.fills_complete {
            self.episode = None;
        }
        if !snapshot.account_complete {
            return Some(HedgeLedgerWait::IncompleteAccount);
        }
        if !snapshot.fills_complete {
            return Some(HedgeLedgerWait::IncompleteFills);
        }
        let verified_flat = snapshot.position_base == 0 && snapshot.outstanding_orders == 0;
        if self.episode.is_none() {
            if verified_flat && provenance.sequence.is_some() && fills.is_empty() {
                if self.seen.len() == MAX_SEEN_FILLS {
                    self.seen.clear();
                }
                self.episode = Some(Episode::default());
                observation.complete_history = true;
                return None;
            }
            return Some(if discontinuity {
                HedgeLedgerWait::Discontinuity
            } else {
                HedgeLedgerWait::AwaitingVerifiedFlat
            });
        }

        let min_receipt = previous.map_or(0, |prev| prev.received_ns);
        let result = self.book_fills(snapshot, fills, observation, min_receipt);
        if let Err(reason) = result {
            self.episode = None;
            return Some(reason);
        }
        self.observe_episode(snapshot, observation, verified_flat)
    }

    fn book_fills(
        &mut self,
        snapshot: &HedgeLedgerSnapshot,
        fills: &[HedgeFill],
        observation: &mut ProfitObservation,
        mut min_receipt: u64,
    ) -> Result<(), HedgeLedgerWait> {
        if fills.len() > MAX_SEEN_FILLS {
            return Err(HedgeLedgerWait::Capacity);
        }
        let episode = self
            .episode
            .as_mut()
            .ok_or(HedgeLedgerWait::AwaitingVerifiedFlat)?;
        for fill in fills {
            if fill.scope != self.scope {
                return Err(HedgeLedgerWait::ScopeMismatch);
            }
            let details = FillDetails::from(fill);
            if let Some(seen) = self.seen.get(&fill.id) {
                if *seen != details {
                    return Err(HedgeLedgerWait::ConflictingFill);
                }
                continue;
            }
            observation.manual_action |= fill.attribution != FillAttribution::Bot;
            if fill.id.trim().is_empty()
                || fill.id.len() > MAX_FILL_ID_BYTES
                || fill.quantity_base <= 0
                || fill.price_quote <= 0
                || fill.fee_quote.is_some_and(|fee| fee < 0)
                || fill.provenance.session != snapshot.provenance.session
                || fill.provenance.received_ns < min_receipt
                || fill.provenance.received_ns > snapshot.provenance.received_ns
                || fill.provenance.received_ns == 0
            {
                return Err(HedgeLedgerWait::InvalidFill);
            }
            if self.seen.len() == MAX_SEEN_FILLS {
                return Err(HedgeLedgerWait::Capacity);
            }
            if episode.fill_count != 0 && episode.short_base == 0 {
                // One output observation cannot certify two distinct episode
                // histories or transfer the previous episode's profit target.
                return Err(HedgeLedgerWait::UnobservedFlatBoundary);
            }
            min_receipt = fill.provenance.received_ns;
            episode.book(fill)?;
            self.seen.insert(fill.id.clone(), details);
        }
        if -episode.short_base != snapshot.position_base {
            return Err(HedgeLedgerWait::PositionMismatch);
        }
        Ok(())
    }

    fn observe_episode(
        &mut self,
        snapshot: &HedgeLedgerSnapshot,
        observation: &mut ProfitObservation,
        verified_flat: bool,
    ) -> Option<HedgeLedgerWait> {
        let episode = self.episode.as_mut()?;
        if verified_flat {
            observation.complete_history = true;
            let final_pnl = (episode.fill_count != 0).then(|| episode.pnl(snapshot));
            self.episode = Some(Episode::default());
            return match final_pnl {
                Some(Ok((pnl, _))) => {
                    observation.pnl = Some(pnl);
                    None
                }
                Some(Err(reason)) => Some(reason),
                None => None,
            };
        }

        if snapshot.position_base == 0 {
            episode.history_complete = false;
            return Some(HedgeLedgerWait::UnresolvedOrders);
        }

        match episode.pnl(snapshot) {
            Ok((pnl, mark_ns)) => {
                observation.pnl = Some(pnl);
                observation.mark_received_ns = mark_ns;
                observation.complete_history = episode.history_complete;
                (!episode.history_complete).then_some(HedgeLedgerWait::IncompleteEpisode)
            }
            Err(reason) => {
                episode.history_complete = false;
                Some(reason)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hedge_policy::{CLIP_BASE as CLIP, QUOTE_ATOMS_PER_UNIT as Q};
    use crate::hedge_profit::{ProfitConfig, ProfitTracker};
    use crate::portfolio::AccountKey;

    #[test]
    fn close_and_reopen_between_account_frames_cannot_merge_episode_histories() {
        let mut ledger = ready_ledger();
        ledger.reconcile(
            &snapshot(2, -CLIP, 101_000),
            &[fill("old", 2, HedgeSide::Sell, CLIP, 100_000)],
        );
        let fills = [
            fill("close-old", 3, HedgeSide::Buy, CLIP, 99_000),
            fill("new-short", 3, HedgeSide::Sell, CLIP, 99_000),
        ];
        let result = ledger.reconcile(&snapshot(3, -CLIP, 98_000), &fills);
        assert_eq!(
            result.waiting,
            Some(HedgeLedgerWait::UnobservedFlatBoundary)
        );
        assert!(!result.observation.complete_history);
        assert!(result.observation.pnl.is_none());
    }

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

    fn snapshot(version: u64, position_base: i64, mark_price: i64) -> HedgeLedgerSnapshot {
        let received_ns = version * 100;
        HedgeLedgerSnapshot {
            scope: scope(),
            provenance: Provenance {
                session: 1,
                sequence: Some(version),
                received_ns,
                source_ns: None,
            },
            version,
            position_base,
            outstanding_orders: 0,
            account_complete: true,
            fills_complete: true,
            manual_action: false,
            funding_quote: Some(0),
            valuation: (position_base < 0).then_some(HedgeValuation {
                mark_price_quote: mark_price * Q,
                mark_received_ns: received_ns,
                close_cost_quote: Some(0),
            }),
        }
    }

    fn fill(id: &str, version: u64, side: HedgeSide, quantity_base: i64, price: i64) -> HedgeFill {
        HedgeFill {
            scope: scope(),
            id: id.into(),
            side,
            quantity_base,
            price_quote: price * Q,
            fee_quote: Some(0),
            provenance: Provenance {
                session: 1,
                sequence: None,
                received_ns: version * 100 - 1,
                source_ns: Some(version * 1000),
            },
            attribution: FillAttribution::Bot,
        }
    }

    fn ready_ledger() -> HedgeLedger {
        let mut ledger = HedgeLedger::new(scope());
        assert!(
            ledger
                .reconcile(&snapshot(1, 0, 0), &[])
                .observation
                .complete_history
        );
        ledger
    }

    #[test]
    fn partial_cover_retains_realized_pnl_and_values_remaining_short() {
        let mut ledger = ready_ledger();
        let mut entry = fill("open", 2, HedgeSide::Sell, 10 * CLIP, 100_000);
        entry.fee_quote = Some(5_000);
        ledger.reconcile(&snapshot(2, -10 * CLIP, 100_000), &[entry]);

        let mut cover = fill("cover", 3, HedgeSide::Buy, CLIP, 99_000);
        cover.fee_quote = Some(3_000);
        let mut frame = snapshot(3, -9 * CLIP, 99_000);
        frame.funding_quote = Some(-Q);
        frame.valuation.as_mut().unwrap().close_cost_quote = Some(2 * Q);

        assert_eq!(
            ledger.reconcile(&frame, &[cover]).observation.pnl,
            Some(ProfitPnl {
                realized_quote: 10 * Q,
                unrealized_quote: 90 * Q,
                fees_quote: 8_000,
                funding_quote: -Q,
                close_cost_quote: 2 * Q,
            })
        );
    }

    #[test]
    fn covering_across_different_entry_prices_matches_fifo() {
        let mut ledger = ready_ledger();
        ledger.reconcile(
            &snapshot(2, -10 * CLIP, 100_000),
            &[fill("first", 2, HedgeSide::Sell, 10 * CLIP, 100_000)],
        );
        ledger.reconcile(
            &snapshot(3, -12 * CLIP, 99_000),
            &[fill("second", 3, HedgeSide::Sell, 2 * CLIP, 101_000)],
        );

        let close = fill("cover", 4, HedgeSide::Buy, 11 * CLIP, 98_000);
        let pnl = ledger
            .reconcile(&snapshot(4, -CLIP, 98_000), &[close])
            .observation
            .pnl
            .unwrap();
        assert_eq!(
            (pnl.realized_quote, pnl.unrealized_quote),
            (230 * Q, 30 * Q)
        );
    }

    #[test]
    fn repeated_partial_fill_does_not_add_inventory_fees_or_manual_action() {
        let mut ledger = ready_ledger();
        let mut entry = fill("first-partial", 2, HedgeSide::Sell, CLIP, 100_000);
        entry.fee_quote = Some(9_000);
        entry.attribution = FillAttribution::Manual;
        let first = ledger.reconcile(&snapshot(2, -CLIP, 99_000), std::slice::from_ref(&entry));
        assert!(first.observation.manual_action);

        entry.provenance.received_ns = 299;
        let replay = ledger.reconcile(&snapshot(3, -CLIP, 99_000), &[entry]);
        assert!(!replay.observation.manual_action);
        assert_eq!(replay.observation.pnl, first.observation.pnl);
    }

    #[test]
    fn known_fill_ids_remain_idempotent_after_a_verified_flat_reconnect() {
        let mut ledger = ready_ledger();
        let mut older = fill("older", 2, HedgeSide::Sell, CLIP, 100_000);
        older.fee_quote = Some(12_000);
        ledger.reconcile(&snapshot(2, -CLIP, 100_000), std::slice::from_ref(&older));

        let mut flat = snapshot(3, 0, 0);
        flat.provenance.session = 2;
        flat.provenance.sequence = Some(1);
        assert!(ledger.reconcile(&flat, &[]).observation.complete_history);

        older.provenance.session = 2;
        older.provenance.received_ns = 399;
        let mut current = fill("current", 4, HedgeSide::Sell, CLIP, 100_000);
        current.provenance.session = 2;
        let mut frame = snapshot(4, -CLIP, 99_000);
        frame.provenance.session = 2;
        frame.provenance.sequence = Some(2);
        let pnl = ledger
            .reconcile(&frame, &[older, current])
            .observation
            .pnl
            .unwrap();
        assert_eq!((pnl.unrealized_quote, pnl.fees_quote), (10 * Q, 0));
    }

    #[test]
    fn conflicting_fill_id_invalidates_the_episode() {
        let mut ledger = ready_ledger();
        let mut entry = fill("entry", 2, HedgeSide::Sell, CLIP, 100_000);
        ledger.reconcile(&snapshot(2, -CLIP, 100_000), std::slice::from_ref(&entry));
        entry.fee_quote = Some(1);
        let conflict = ledger.reconcile(&snapshot(3, -CLIP, 100_000), &[entry]);
        assert_eq!(conflict.waiting, Some(HedgeLedgerWait::ConflictingFill));
        assert!(conflict.observation.pnl.is_none());
        assert_eq!(
            ledger.reconcile(&snapshot(4, -CLIP, 100_000), &[]).waiting,
            Some(HedgeLedgerWait::AwaitingVerifiedFlat)
        );
    }

    #[test]
    fn final_amounts_wait_for_confirmed_flat_and_next_short_starts_fresh() {
        let mut ledger = ready_ledger();
        let entry = fill("open", 2, HedgeSide::Sell, CLIP, 100_000);
        ledger.reconcile(&snapshot(2, -CLIP, 100_000), std::slice::from_ref(&entry));
        let mut cover = fill("cover", 3, HedgeSide::Buy, CLIP, 99_000);
        cover.fee_quote = Some(7_000);
        let mut closing = snapshot(3, 0, 0);
        closing.outstanding_orders = 1;
        let pending = ledger.reconcile(&closing, &[cover]);
        assert_eq!(pending.waiting, Some(HedgeLedgerWait::UnresolvedOrders));
        assert!(!pending.observation.complete_history);

        let mut flat = snapshot(4, 0, 0);
        flat.funding_quote = Some(Q);
        let confirmed = ledger.reconcile(&flat, &[]);
        assert!(confirmed.observation.complete_history);
        assert_eq!(
            confirmed.observation.pnl,
            Some(ProfitPnl {
                realized_quote: 10 * Q,
                unrealized_quote: 0,
                fees_quote: 7_000,
                funding_quote: Q,
                close_cost_quote: 0,
            })
        );

        let next_short = ledger.reconcile(
            &snapshot(5, -CLIP, 99_000),
            &[entry, fill("reopen", 5, HedgeSide::Sell, CLIP, 98_000)],
        );
        let pnl = next_short.observation.pnl.unwrap();
        assert_eq!((pnl.realized_quote, pnl.unrealized_quote), (0, -10 * Q));
    }

    #[test]
    fn unknown_origin_has_manual_barrier_but_bot_fill_does_not() {
        let mut ledger = ready_ledger();
        let mut entry = fill("unknown", 2, HedgeSide::Sell, CLIP, 100_000);
        entry.attribution = FillAttribution::Unknown;
        let first = ledger.reconcile(&snapshot(2, -CLIP, 100_000), &[entry]);
        assert!(first.observation.manual_action);
        assert!(first.observation.complete_history);

        let second = ledger.reconcile(
            &snapshot(3, -2 * CLIP, 100_000),
            &[fill("bot", 3, HedgeSide::Sell, CLIP, 100_000)],
        );
        assert!(!second.observation.manual_action);
    }

    #[test]
    fn profit_crossing_after_a_manual_partial_cover_requires_fresh_evidence() {
        let scope = scope();
        let mut ledger = HedgeLedger::new(scope.clone());
        let mut tracker = ProfitTracker::new(ProfitConfig {
            scope,
            clip_base: CLIP,
            lot_step_base: CLIP,
            min_order_base: CLIP,
            max_order_base: 10 * CLIP,
            max_age_ns: 1_000,
        })
        .unwrap();
        let mut observe = |frame: HedgeLedgerSnapshot, fills: &[HedgeFill]| {
            let update = ledger.reconcile(&frame, fills);
            tracker
                .observe(&update.observation, frame.provenance.received_ns)
                .unwrap()
        };
        observe(snapshot(1, 0, 0), &[]);
        observe(
            snapshot(2, -10 * CLIP, 100_450),
            &[fill("sell", 2, HedgeSide::Sell, 10 * CLIP, 100_000)],
        );
        let mut cover = fill("manual-cover", 3, HedgeSide::Buy, CLIP, 99_500);
        cover.attribution = FillAttribution::Manual;
        let manual = observe(snapshot(3, -9 * CLIP, 99_500), &[cover]);
        assert_eq!(manual.active.unwrap().worst_pnl_quote, -45 * Q);
        assert!(manual.proposal.is_none());
        assert!(
            observe(snapshot(4, -9 * CLIP, 99_490), &[])
                .proposal
                .is_none()
        );
        assert!(
            observe(snapshot(5, -9 * CLIP, 99_600), &[])
                .proposal
                .is_none()
        );
        let crossing = observe(snapshot(6, -9 * CLIP, 99_500), &[])
            .proposal
            .unwrap();
        assert_eq!(
            (crossing.target_quote, crossing.quantity_base),
            (45 * Q, CLIP)
        );
    }

    #[test]
    fn startup_mid_short_cannot_adopt_unverified_history() {
        let mut ledger = HedgeLedger::new(scope());
        let report = ledger.reconcile(
            &snapshot(1, -CLIP, 100_000),
            &[fill("existing", 1, HedgeSide::Sell, CLIP, 100_000)],
        );
        assert_eq!(report.waiting, Some(HedgeLedgerWait::AwaitingVerifiedFlat));
        assert!(report.observation.pnl.is_none());
    }

    #[test]
    fn a_sequence_gap_requires_new_flat_before_another_short() {
        let mut ledger = ready_ledger();
        let report = ledger.reconcile(
            &snapshot(3, -CLIP, 100_000),
            &[fill("after-gap", 3, HedgeSide::Sell, CLIP, 100_000)],
        );
        assert_eq!(report.waiting, Some(HedgeLedgerWait::Discontinuity));
        assert_eq!(
            ledger.reconcile(&snapshot(4, -CLIP, 100_000), &[]).waiting,
            Some(HedgeLedgerWait::AwaitingVerifiedFlat)
        );
        assert!(
            ledger
                .reconcile(&snapshot(5, 0, 0), &[])
                .observation
                .complete_history
        );
        let current = ledger.reconcile(
            &snapshot(6, -CLIP, 100_000),
            &[fill("after-flat", 6, HedgeSide::Sell, CLIP, 100_000)],
        );
        assert!(current.observation.complete_history);
        assert!(current.observation.pnl.is_some());
    }

    #[test]
    fn a_flat_snapshot_without_complete_account_or_fill_evidence_does_not_reset() {
        let mut ledger = HedgeLedger::new(scope());
        let mut frame = snapshot(1, 0, 0);
        frame.account_complete = false;
        assert_eq!(
            ledger.reconcile(&frame, &[]).waiting,
            Some(HedgeLedgerWait::IncompleteAccount)
        );
        let mut frame = snapshot(2, 0, 0);
        frame.fills_complete = false;
        assert_eq!(
            ledger.reconcile(&frame, &[]).waiting,
            Some(HedgeLedgerWait::IncompleteFills)
        );
        assert!(
            !ledger
                .reconcile(
                    &snapshot(3, -CLIP, 100_000),
                    &[fill("sell", 3, HedgeSide::Sell, CLIP, 100_000)],
                )
                .observation
                .complete_history
        );
    }

    #[test]
    fn buy_reversal_is_rejected_even_if_next_fill_returns_to_flat() {
        let mut ledger = ready_ledger();
        ledger.reconcile(
            &snapshot(2, -CLIP, 100_000),
            &[fill("sell", 2, HedgeSide::Sell, CLIP, 100_000)],
        );
        let report = ledger.reconcile(
            &snapshot(3, 0, 0),
            &[
                fill("unmatched-cover", 3, HedgeSide::Buy, 2 * CLIP, 100_000),
                fill("sell-back-to-flat", 3, HedgeSide::Sell, CLIP, 100_000),
            ],
        );
        assert_eq!(report.waiting, Some(HedgeLedgerWait::UnmatchedBuy));
        assert!(!report.observation.complete_history);
    }

    #[test]
    fn snapshot_inventory_mismatch_is_not_repaired_by_later_unverified_fills() {
        let mut ledger = ready_ledger();
        let report = ledger.reconcile(
            &snapshot(2, -2 * CLIP, 100_000),
            &[fill("short", 2, HedgeSide::Sell, CLIP, 100_000)],
        );
        assert_eq!(report.waiting, Some(HedgeLedgerWait::PositionMismatch));
        let missing = fill("late", 3, HedgeSide::Sell, CLIP, 100_000);
        assert_eq!(
            ledger
                .reconcile(&snapshot(3, -2 * CLIP, 100_000), &[missing])
                .waiting,
            Some(HedgeLedgerWait::AwaitingVerifiedFlat)
        );
    }

    #[test]
    fn missing_episode_funding_leaves_pnl_unknown_and_breaks_observed_history() {
        let mut ledger = ready_ledger();
        let mut frame = snapshot(2, -CLIP, 99_000);
        frame.funding_quote = None;
        let missing = ledger.reconcile(&frame, &[fill("entry", 2, HedgeSide::Sell, CLIP, 100_000)]);
        assert_eq!(missing.waiting, Some(HedgeLedgerWait::MissingFunding));
        assert!(missing.observation.pnl.is_none());

        let mut frame = snapshot(3, -CLIP, 99_000);
        frame.funding_quote = Some(-2 * Q);
        let known_now = ledger.reconcile(&frame, &[]);
        assert_eq!(known_now.waiting, Some(HedgeLedgerWait::IncompleteEpisode));
        assert!(!known_now.observation.complete_history);
        assert_eq!(known_now.observation.pnl.unwrap().funding_quote, -2 * Q);
    }

    #[test]
    fn missing_fees_and_incremental_close_cost_never_become_zero() {
        let mut ledger = ready_ledger();
        let mut frame = snapshot(2, -CLIP, 99_000);
        frame.valuation.as_mut().unwrap().close_cost_quote = None;
        let missing_cost =
            ledger.reconcile(&frame, &[fill("entry", 2, HedgeSide::Sell, CLIP, 100_000)]);
        assert_eq!(
            missing_cost.waiting,
            Some(HedgeLedgerWait::MissingCloseCost)
        );
        assert!(missing_cost.observation.pnl.is_none());

        let mut close = fill("exit", 3, HedgeSide::Buy, CLIP, 99_000);
        close.fee_quote = None;
        let missing_fee = ledger.reconcile(&snapshot(3, 0, 0), &[close]);
        assert_eq!(missing_fee.waiting, Some(HedgeLedgerWait::MissingFees));
        assert!(missing_fee.observation.pnl.is_none());
        assert!(missing_fee.observation.complete_history);
    }

    #[test]
    fn episode_fill_cap_fails_closed() {
        let mut ledger = ready_ledger();
        let fills: Vec<_> = (0..MAX_EPISODE_FILLS)
            .map(|id| fill(&id.to_string(), 2, HedgeSide::Sell, 1, 100_000))
            .collect();
        let size = i64::try_from(fills.len()).unwrap();
        assert!(
            ledger
                .reconcile(&snapshot(2, -size, 100_000), &fills)
                .observation
                .complete_history
        );
        let overflow = ledger.reconcile(
            &snapshot(3, -size - 1, 100_000),
            &[fill("over-cap", 3, HedgeSide::Sell, 1, 100_000)],
        );
        assert_eq!(overflow.waiting, Some(HedgeLedgerWait::Capacity));
        assert!(overflow.observation.pnl.is_none());
    }

    #[test]
    fn overflowing_quote_total_never_produces_pnl() {
        let mut ledger = ready_ledger();
        let mut entry = fill("large", 2, HedgeSide::Sell, i64::MAX, 100_000);
        entry.price_quote = i64::MAX;
        let report = ledger.reconcile(&snapshot(2, -i64::MAX, 1), &[entry]);
        assert_eq!(report.waiting, Some(HedgeLedgerWait::Overflow));
        assert!(report.observation.pnl.is_none());
    }

    #[test]
    fn rounding_retains_exact_subtotals_and_floors_fractional_losses() {
        let mut ledger = ready_ledger();
        let mut entry = fill("small", 2, HedgeSide::Sell, 2, 1);
        entry.price_quote = Q - BASE_ATOMS_PER_UNIT / 10_000;
        let exposure = ledger.reconcile(&snapshot(2, -2, 1), &[entry]);
        assert_eq!(exposure.observation.pnl.unwrap().unrealized_quote, -1);

        let mut close = fill("first-clip", 3, HedgeSide::Buy, 1, 1);
        close.price_quote = Q;
        let partial = ledger.reconcile(&snapshot(3, -1, 1), std::slice::from_ref(&close));
        assert_eq!(partial.observation.pnl.unwrap().realized_quote, -1);

        close.id = "last-clip".into();
        close.provenance.received_ns = 399;
        let closed = ledger.reconcile(&snapshot(4, 0, 0), &[close]);
        assert_eq!(closed.observation.pnl.unwrap().realized_quote, -1);
    }
}
