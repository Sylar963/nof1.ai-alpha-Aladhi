//! Bounded Binance depth reconstruction from normalized snapshots and diffs.

use serde::Serialize;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

/// The Binance market whose depth sequence rules apply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinanceMarket {
    /// Spot diff ranges cover the next update ID.
    Spot,
    /// USD-M futures diffs link to the previous diff's final update ID.
    UsdM,
}

/// An absolute quantity at one price, expressed in instrument tick and lot units.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct BookLevel {
    /// Positive price in instrument ticks.
    pub price_ticks: u64,
    /// Quantity in instrument lots. Zero removes the price level.
    pub quantity_lots: u64,
}

/// A two-sided depth projection in the source instrument's exact units.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct BookTop {
    /// Highest executable bid and displayed quantity.
    pub bid: BookLevel,
    /// Lowest executable ask and displayed quantity.
    pub ask: BookLevel,
}

/// A book observation tied to the source sequence and local monotonic clocks.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct StampedBookTop {
    /// Native update sequence within this connection.
    pub sequence: u64,
    /// When the underlying data reached the local process.
    pub receipt_ns: u64,
    /// When the applied book entered the shared state.
    pub available_ns: u64,
    /// Validated two-sided top of book.
    pub top: BookTop,
}

/// Tracks the current projection through stale duplicates and feed resets.
#[derive(Default, Debug)]
pub struct FreshBook {
    last: Option<StampedBookTop>,
}

impl FreshBook {
    /// Invalidate the existing projection and forget the previous sequence.
    pub fn reset(&mut self) {
        self.last = None;
    }

    /// Apply a synchronized book update. Repeated or older sequences cannot refresh its age.
    /// An invalid or missing top clears the previous projection.
    pub fn observe(&mut self, update: Option<StampedBookTop>) {
        let Some(update) = update.filter(|update| {
            let BookTop { bid, ask } = update.top;
            update.receipt_ns <= update.available_ns
                && bid.price_ticks > 0
                && bid.price_ticks < ask.price_ticks
                && bid.quantity_lots > 0
                && ask.quantity_lots > 0
        }) else {
            self.reset();
            return;
        };
        if self.last.is_none_or(|last| update.sequence > last.sequence) {
            self.last = Some(update);
        }
    }

    /// Return the latest valid observation, including one that has since gone stale.
    pub fn last(&self) -> Option<StampedBookTop> {
        self.last
    }

    /// Return only a projection available by the cursor and within the receipt-age limit.
    pub fn at(&self, now_ns: u64, max_age_ns: u64) -> Option<StampedBookTop> {
        self.last
            .filter(|last| last.available_ns <= now_ns && now_ns - last.receipt_ns <= max_age_ns)
    }
}

/// A Binance depth diff normalized to exact instrument units.
#[derive(Debug)]
pub struct DepthDelta<'a> {
    /// Binance U, the inclusive start of the update range.
    pub first_update_id: u64,
    /// Binance u, the inclusive end of the update range.
    pub last_update_id: u64,
    /// Binance pu, required on USD-M.
    pub previous_update_id: Option<u64>,
    /// Bid updates in frame order.
    pub bids: &'a [BookLevel],
    /// Ask updates in frame order.
    pub asks: &'a [BookLevel],
}

/// A diff's relationship to the installed snapshot and accepted updates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DepthStatus {
    /// No snapshot is installed. The caller may buffer this diff for alignment.
    AwaitingSnapshot,
    /// The diff ends before the update ID required to bridge the snapshot.
    PreSnapshot,
    /// The diff bridges the snapshot and establishes the current sequence.
    Bridged,
    /// An already covered spot diff was ignored.
    Stale,
    /// The diff advances the book without a sequence gap.
    Continuous,
}

/// The reason book state had to be discarded.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum BookError {
    /// A diff's start exceeds its end or a USD-M diff lacks an earlier previous ID.
    #[error("invalid Binance depth update range")]
    InvalidRange,
    /// The spot snapshot ID cannot be followed by another update ID.
    #[error("spot depth snapshot update ID is exhausted")]
    ExhaustedSnapshot,
    /// A required update ID is outside a received diff range.
    #[error("depth update {expected} is outside received range {first}..={last}")]
    RangeGap {
        /// The required update ID.
        expected: u64,
        /// The received inclusive start.
        first: u64,
        /// The received inclusive end.
        last: u64,
    },
    /// A USD-M diff lacks a forward link from the last accepted update.
    #[error("expected pu={expected_previous} and a later u, got pu={previous}, u={last}")]
    LinkGap {
        /// The last applied update ID.
        expected_previous: u64,
        /// The received link.
        previous: u64,
        /// The received final update ID.
        last: u64,
    },
    /// An update contains a zero price.
    #[error("book price must be positive")]
    InvalidPrice,
    /// A limited snapshot contains duplicate prices, absent levels or too many entries.
    #[error("invalid Binance depth snapshot levels")]
    InvalidSnapshotLevels,
    /// A book side or update slice exceeds the configured capacity.
    #[error("book capacity of {limit} levels per side exceeded")]
    CapacityExceeded {
        /// The configured per-side limit.
        limit: usize,
    },
}

#[derive(Debug)]
enum Sequence {
    AwaitingSnapshot,
    AwaitingBridge { target: u64 },
    Live { last: u64 },
}

/// Reconstructs one Binance instrument from depth snapshots and diffs.
///
/// The caller owns any pre-snapshot buffer and calls [Self::reset] at connection
/// boundaries or external stream gaps. Depth becomes visible after a diff bridges
/// the snapshot.
#[derive(Debug)]
pub struct BinanceBook {
    market: BinanceMarket,
    capacity: NonZeroUsize,
    sequence: Sequence,
    bids: BTreeMap<u64, u64>,
    asks: BTreeMap<u64, u64>,
    bid_floor: Option<u64>,
    ask_ceiling: Option<u64>,
}

impl BinanceBook {
    /// Creates an empty book with a limit on tracked levels and input updates per side.
    pub fn new(market: BinanceMarket, capacity: NonZeroUsize) -> Self {
        Self {
            market,
            capacity,
            sequence: Sequence::AwaitingSnapshot,
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            bid_floor: None,
            ask_ceiling: None,
        }
    }

    /// Drops all depth and requires a fresh snapshot and bridge.
    pub fn reset(&mut self) {
        self.sequence = Sequence::AwaitingSnapshot;
        self.bids.clear();
        self.asks.clear();
        self.bid_floor = None;
        self.ask_ceiling = None;
    }

    /// Replaces all tracked depth with a full snapshot, awaiting its stream bridge.
    ///
    /// # Errors
    ///
    /// Leaves the book empty if the snapshot ID is exhausted or its levels are
    /// invalid or exceed capacity.
    pub fn install_snapshot(
        &mut self,
        snapshot_id: u64,
        bids: &[BookLevel],
        asks: &[BookLevel],
    ) -> Result<(), BookError> {
        self.install_snapshot_with_depth_limit(snapshot_id, bids, asks, None)
    }

    pub(crate) fn install_snapshot_with_depth_limit(
        &mut self,
        snapshot_id: u64,
        bids: &[BookLevel],
        asks: &[BookLevel],
        depth_limit: Option<NonZeroUsize>,
    ) -> Result<(), BookError> {
        self.reset();
        let target = match self.market {
            BinanceMarket::Spot => snapshot_id
                .checked_add(1)
                .ok_or(BookError::ExhaustedSnapshot)?,
            BinanceMarket::UsdM => snapshot_id,
        };
        self.update_levels(bids, asks)?;
        if let Some(limit) = depth_limit.map(NonZeroUsize::get) {
            if bids.len() > limit
                || asks.len() > limit
                || self.bids.len() != bids.len()
                || self.asks.len() != asks.len()
            {
                self.reset();
                return Err(BookError::InvalidSnapshotLevels);
            }
            if bids.len() == limit {
                self.bid_floor = self.bids.first_key_value().map(|(&price, _)| price);
            }
            if asks.len() == limit {
                self.ask_ceiling = self.asks.last_key_value().map(|(&price, _)| price);
            }
        }
        self.sequence = Sequence::AwaitingBridge { target };
        Ok(())
    }

    /// Classifies a diff and applies its levels when it advances the sequence.
    ///
    /// # Errors
    ///
    /// Clears the book on a malformed range, gap, invalid applied level or capacity failure.
    pub fn observe_delta(&mut self, delta: DepthDelta<'_>) -> Result<DepthStatus, BookError> {
        let status = self.classify(&delta).inspect_err(|_| self.reset())?;
        if matches!(status, DepthStatus::Bridged | DepthStatus::Continuous) {
            self.update_levels(delta.bids, delta.asks)?;
            self.sequence = Sequence::Live {
                last: delta.last_update_id,
            };
        }
        Ok(status)
    }

    /// Returns the final update ID of the most recently applied diff.
    pub fn sequence(&self) -> Option<u64> {
        match self.sequence {
            Sequence::Live { last } => Some(last),
            _ => None,
        }
    }

    /// Reports whether a bridged book has exhausted either capped snapshot side.
    pub fn coverage_exhausted(&self) -> bool {
        self.sequence().is_some()
            && ((self.bid_floor.is_some() && self.bids.is_empty())
                || (self.ask_ceiling.is_some() && self.asks.is_empty()))
    }

    /// Returns the best bid and ask when the book is bridged, two-sided and uncrossed.
    pub fn best_bid_ask(&self) -> Option<(BookLevel, BookLevel)> {
        self.sequence()?;
        let bid = self.bids.last_key_value().map(book_level)?;
        let ask = self.asks.first_key_value().map(book_level)?;
        (bid.price_ticks < ask.price_ticks).then_some((bid, ask))
    }

    /// Iterates available bids from highest to lowest price.
    pub fn bids(&self) -> impl Iterator<Item = BookLevel> + '_ {
        self.best_bid_ask()
            .into_iter()
            .flat_map(|_| self.bids.iter().rev().map(book_level))
    }

    /// Iterates available asks from lowest to highest price.
    pub fn asks(&self) -> impl Iterator<Item = BookLevel> + '_ {
        self.best_bid_ask()
            .into_iter()
            .flat_map(|_| self.asks.iter().map(book_level))
    }

    fn classify(&self, delta: &DepthDelta<'_>) -> Result<DepthStatus, BookError> {
        let first = delta.first_update_id;
        let last = delta.last_update_id;
        let previous = delta.previous_update_id;
        if first > last
            || (self.market == BinanceMarket::UsdM && previous.is_none_or(|id| id >= last))
        {
            return Err(BookError::InvalidRange);
        }

        match self.sequence {
            Sequence::AwaitingSnapshot => Ok(DepthStatus::AwaitingSnapshot),
            Sequence::AwaitingBridge { target } if last < target => Ok(DepthStatus::PreSnapshot),
            Sequence::AwaitingBridge { target } if first > target => Err(BookError::RangeGap {
                expected: target,
                first,
                last,
            }),
            Sequence::AwaitingBridge { .. } => Ok(DepthStatus::Bridged),
            Sequence::Live { last: accepted } if self.market == BinanceMarket::UsdM => {
                let previous = previous.ok_or(BookError::InvalidRange)?;
                if previous == accepted && last > accepted {
                    Ok(DepthStatus::Continuous)
                } else {
                    Err(BookError::LinkGap {
                        expected_previous: accepted,
                        previous,
                        last,
                    })
                }
            }
            Sequence::Live { last: accepted } if last <= accepted => Ok(DepthStatus::Stale),
            // The stale branch above ensures accepted is below u64::MAX here.
            Sequence::Live { last: accepted } if first > accepted + 1 => Err(BookError::RangeGap {
                expected: accepted + 1,
                first,
                last,
            }),
            Sequence::Live { .. } => Ok(DepthStatus::Continuous),
        }
    }

    fn update_levels(&mut self, bids: &[BookLevel], asks: &[BookLevel]) -> Result<(), BookError> {
        let limit = self.capacity.get();
        apply_levels(&mut self.bids, bids, limit, |price| {
            self.bid_floor.is_none_or(|floor| price >= floor)
        })
        .and_then(|()| {
            apply_levels(&mut self.asks, asks, limit, |price| {
                self.ask_ceiling.is_none_or(|ceiling| price <= ceiling)
            })
        })
        .inspect_err(|_| self.reset())
    }
}

fn apply_levels(
    side: &mut BTreeMap<u64, u64>,
    updates: &[BookLevel],
    limit: usize,
    covered: impl Fn(u64) -> bool,
) -> Result<(), BookError> {
    if updates.len() > limit {
        return Err(BookError::CapacityExceeded { limit });
    }

    // A frame may add levels before deleting others. Its input limit also bounds
    // temporary growth to at most one additional frame's worth of levels.
    for level in updates {
        if level.price_ticks == 0 {
            return Err(BookError::InvalidPrice);
        }
        if !covered(level.price_ticks) {
            continue;
        }
        if level.quantity_lots == 0 {
            side.remove(&level.price_ticks);
        } else {
            side.insert(level.price_ticks, level.quantity_lots);
        }
    }
    if side.len() > limit {
        return Err(BookError::CapacityExceeded { limit });
    }
    Ok(())
}

fn book_level((&price_ticks, &quantity_lots): (&u64, &u64)) -> BookLevel {
    BookLevel {
        price_ticks,
        quantity_lots,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book(market: BinanceMarket) -> BinanceBook {
        BinanceBook::new(market, NonZeroUsize::new(2).unwrap())
    }

    fn level(price_ticks: u64, quantity_lots: u64) -> BookLevel {
        BookLevel {
            price_ticks,
            quantity_lots,
        }
    }

    fn delta(first: u64, last: u64, previous: Option<u64>) -> DepthDelta<'static> {
        DepthDelta {
            first_update_id: first,
            last_update_id: last,
            previous_update_id: previous,
            bids: &[],
            asks: &[],
        }
    }

    #[test]
    fn spot_requires_snapshot_and_bridges_its_next_update() {
        let mut book = book(BinanceMarket::Spot);
        assert_eq!(
            book.observe_delta(delta(9, 10, None)),
            Ok(DepthStatus::AwaitingSnapshot)
        );
        book.install_snapshot(10, &[level(99, 1)], &[level(101, 1)])
            .unwrap();
        assert_eq!(
            book.observe_delta(delta(9, 10, None)),
            Ok(DepthStatus::PreSnapshot)
        );
        assert_eq!(book.best_bid_ask(), None);
        assert_eq!(book.bids().next(), None);
        assert_eq!(
            book.observe_delta(delta(10, 12, None)),
            Ok(DepthStatus::Bridged)
        );
        assert_eq!(book.sequence(), Some(12));
        assert_eq!(book.best_bid_ask(), Some((level(99, 1), level(101, 1))));
    }

    #[test]
    fn spot_applies_overlaps_and_ignores_stale_deltas() {
        let mut book = book(BinanceMarket::Spot);
        book.install_snapshot(10, &[level(98, 1), level(99, 2)], &[level(101, 1)])
            .unwrap();
        book.observe_delta(delta(11, 12, None)).unwrap();
        assert_eq!(
            book.observe_delta(DepthDelta {
                bids: &[level(99, 100)],
                ..delta(11, 12, None)
            }),
            Ok(DepthStatus::Stale)
        );
        assert_eq!(book.best_bid_ask(), Some((level(99, 2), level(101, 1))));

        assert_eq!(
            book.observe_delta(DepthDelta {
                bids: &[level(100, 5), level(99, 0)],
                asks: &[level(102, 6), level(101, 7)],
                ..delta(12, 14, None)
            }),
            Ok(DepthStatus::Continuous)
        );
        assert_eq!(
            book.bids().collect::<Vec<_>>(),
            [level(100, 5), level(98, 1)]
        );
        assert_eq!(
            book.asks().collect::<Vec<_>>(),
            [level(101, 7), level(102, 6)]
        );
    }

    #[test]
    fn spot_gap_clears_book_until_reseeded() {
        let mut book = book(BinanceMarket::Spot);
        book.install_snapshot(10, &[level(99, 1)], &[level(101, 1)])
            .unwrap();
        assert_eq!(
            book.observe_delta(delta(12, 13, None)),
            Err(BookError::RangeGap {
                expected: 11,
                first: 12,
                last: 13
            })
        );
        assert_eq!(
            book.observe_delta(delta(11, 11, None)),
            Ok(DepthStatus::AwaitingSnapshot)
        );
        assert_eq!(book.best_bid_ask(), None);

        book.install_snapshot(12, &[level(98, 1)], &[level(102, 1)])
            .unwrap();
        book.observe_delta(delta(13, 13, None)).unwrap();
        assert_eq!(book.best_bid_ask(), Some((level(98, 1), level(102, 1))));
        assert!(matches!(
            book.observe_delta(delta(15, 15, None)),
            Err(BookError::RangeGap { expected: 14, .. })
        ));
        assert_eq!(book.sequence(), None);
    }

    #[test]
    fn futures_bridges_snapshot_id_and_checks_previous_link() {
        let mut book = book(BinanceMarket::UsdM);
        book.install_snapshot(10, &[], &[]).unwrap();
        assert_eq!(
            book.observe_delta(delta(8, 9, Some(7))),
            Ok(DepthStatus::PreSnapshot)
        );
        assert_eq!(
            book.observe_delta(delta(9, 10, Some(8))),
            Ok(DepthStatus::Bridged)
        );
        assert_eq!(
            book.observe_delta(delta(12, 14, Some(10))),
            Ok(DepthStatus::Continuous)
        );
        assert_eq!(
            book.observe_delta(delta(15, 15, Some(13))),
            Err(BookError::LinkGap {
                expected_previous: 14,
                previous: 13,
                last: 15
            })
        );
        assert_eq!(book.sequence(), None);
    }

    #[test]
    fn futures_requires_previous_id_and_a_forward_update() {
        let mut book = book(BinanceMarket::UsdM);
        book.install_snapshot(10, &[], &[]).unwrap();
        assert_eq!(
            book.observe_delta(delta(10, 10, None)),
            Err(BookError::InvalidRange)
        );
        book.install_snapshot(10, &[], &[]).unwrap();
        book.observe_delta(delta(10, 10, Some(9))).unwrap();
        assert!(matches!(
            book.observe_delta(delta(10, 10, Some(10))),
            Err(BookError::InvalidRange)
        ));
    }

    #[test]
    fn futures_rejects_impossible_previous_link_on_first_bridge() {
        let mut book = book(BinanceMarket::UsdM);
        book.install_snapshot(10, &[level(99, 1)], &[level(101, 2)])
            .unwrap();
        assert_eq!(
            book.observe_delta(delta(9, 11, Some(12))),
            Err(BookError::InvalidRange)
        );
        assert_eq!(book.sequence(), None);
    }

    #[test]
    fn exceeding_capacity_requires_another_snapshot() {
        let mut book = book(BinanceMarket::Spot);
        book.install_snapshot(10, &[level(98, 1), level(99, 1)], &[level(101, 1)])
            .unwrap();
        assert_eq!(
            book.observe_delta(DepthDelta {
                bids: &[level(100, 1)],
                ..delta(11, 11, None)
            }),
            Err(BookError::CapacityExceeded { limit: 2 })
        );
        assert_eq!(book.sequence(), None);
        assert_eq!(book.best_bid_ask(), None);
    }

    #[test]
    fn invalid_level_clears_both_sides() {
        let mut book = book(BinanceMarket::Spot);
        book.install_snapshot(10, &[level(99, 1)], &[level(101, 1)])
            .unwrap();
        book.observe_delta(delta(11, 11, None)).unwrap();
        assert_eq!(
            book.observe_delta(DepthDelta {
                bids: &[level(100, 2)],
                asks: &[level(0, 2)],
                ..delta(12, 12, None)
            }),
            Err(BookError::InvalidPrice)
        );
        assert_eq!(book.bids().next(), None);
        assert_eq!(book.asks().next(), None);
    }

    #[test]
    fn crossed_and_empty_books_are_unavailable() {
        let mut book = book(BinanceMarket::Spot);
        book.install_snapshot(10, &[level(101, 1)], &[level(101, 1)])
            .unwrap();
        book.observe_delta(delta(11, 11, None)).unwrap();
        assert_eq!(book.best_bid_ask(), None);
        assert_eq!(book.asks().next(), None);

        book.observe_delta(DepthDelta {
            bids: &[level(101, 0)],
            ..delta(12, 12, None)
        })
        .unwrap();
        assert_eq!(book.best_bid_ask(), None);

        book.observe_delta(DepthDelta {
            bids: &[level(100, 2)],
            ..delta(13, 13, None)
        })
        .unwrap();
        assert_eq!(book.best_bid_ask(), Some((level(100, 2), level(101, 1))));
    }

    #[test]
    fn spot_sequence_limit_never_wraps() {
        let mut book = book(BinanceMarket::Spot);
        assert_eq!(
            book.install_snapshot(u64::MAX, &[], &[]),
            Err(BookError::ExhaustedSnapshot)
        );
        book.install_snapshot(u64::MAX - 1, &[], &[]).unwrap();
        book.observe_delta(delta(u64::MAX, u64::MAX, None)).unwrap();
        assert_eq!(
            book.observe_delta(delta(u64::MAX, u64::MAX, None)),
            Ok(DepthStatus::Stale)
        );
    }
}
