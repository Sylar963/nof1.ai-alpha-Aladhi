//! Bounded reconstruction from decoded Paradex SBE `BookEvent` updates.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

/// A price and absolute size in SBE's fixed-point units of 10⁻⁸.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParadexBookLevel {
    /// The signed SBE price mantissa. Valid prices are positive.
    pub price_mantissa: i64,
    /// The signed SBE size mantissa. Zero removes the price level.
    pub size_mantissa: i64,
}

/// The SBE book package type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParadexBookPackage {
    /// A replacement snapshot.
    Snapshot,
    /// An incremental update containing absolute sizes at changed prices.
    Delta,
}

/// One decoded Paradex SBE `BookEvent` for this book's subscription.
#[derive(Debug)]
pub struct ParadexBookUpdate<'a> {
    /// Whether to replace or update the book.
    pub package: ParadexBookPackage,
    /// The source sequence number.
    pub sequence: u64,
    /// Bid levels in frame order.
    pub bids: &'a [ParadexBookLevel],
    /// Ask levels in frame order.
    pub asks: &'a [ParadexBookLevel],
}

/// The result of observing a well-formed book update.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParadexBookStatus {
    /// A delta arrived before the first snapshot or after invalidation.
    AwaitingSnapshot,
    /// A snapshot or consecutive delta was applied.
    Applied,
}

/// The reason a book was invalidated while processing an update.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum ParadexBookError {
    /// A delta did not immediately follow the previous accepted sequence.
    #[error("Paradex delta sequence {received} does not follow {previous}")]
    NonconsecutiveDelta {
        /// The preceding accepted sequence.
        previous: u64,
        /// The received delta sequence.
        received: u64,
    },
    /// The update included a nonpositive price or a negative size.
    #[error("Paradex book level has a nonpositive price or negative size")]
    InvalidLevel,
    /// An update or resulting book side exceeds the configured level limit.
    #[error("Paradex book capacity of {limit} levels per side exceeded")]
    CapacityExceeded {
        /// The configured per-side limit.
        limit: usize,
    },
}

/// Reconstructs the book for one market and one feed subscription.
///
/// Route only updates from the same subscription into this book. Call
/// [Self::reset] at connection changes or after an external gap or decode
/// failure. A snapshot establishes a new sequence baseline immediately.
#[derive(Debug)]
pub struct ParadexBook {
    capacity: NonZeroUsize,
    sequence: Option<u64>,
    bids: BTreeMap<i64, i64>,
    asks: BTreeMap<i64, i64>,
}

impl ParadexBook {
    /// Creates an empty book with a limit on tracked levels and input updates per side.
    pub fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            sequence: None,
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
        }
    }

    /// Drops all depth and waits for a new snapshot.
    pub fn reset(&mut self) {
        self.sequence = None;
        self.bids.clear();
        self.asks.clear();
    }

    /// Replaces depth on a snapshot or applies a delta with the next sequence.
    ///
    /// # Errors
    /// Clears the book on any nonconsecutive delta, invalid applied level, or
    /// capacity failure. A later snapshot can restore it.
    pub fn observe(
        &mut self,
        update: ParadexBookUpdate<'_>,
    ) -> Result<ParadexBookStatus, ParadexBookError> {
        match update.package {
            ParadexBookPackage::Snapshot => self.reset(),
            ParadexBookPackage::Delta => {
                let Some(previous) = self.sequence else {
                    return Ok(ParadexBookStatus::AwaitingSnapshot);
                };
                if previous.checked_add(1) != Some(update.sequence) {
                    self.reset();
                    return Err(ParadexBookError::NonconsecutiveDelta {
                        previous,
                        received: update.sequence,
                    });
                }
            }
        }

        let limit = self.capacity.get();
        apply_levels(&mut self.bids, update.bids, limit)
            .and_then(|()| apply_levels(&mut self.asks, update.asks, limit))
            .inspect_err(|_| self.reset())?;
        self.sequence = Some(update.sequence);
        Ok(ParadexBookStatus::Applied)
    }

    /// Returns the sequence of the last applied snapshot or delta.
    pub fn sequence(&self) -> Option<u64> {
        self.sequence
    }

    /// Returns the best bid and ask when the book is two-sided and uncrossed.
    pub fn best_bid_ask(&self) -> Option<(ParadexBookLevel, ParadexBookLevel)> {
        let bid = self.bids.last_key_value().map(book_level)?;
        let ask = self.asks.first_key_value().map(book_level)?;
        (bid.price_mantissa < ask.price_mantissa).then_some((bid, ask))
    }

    /// Iterates available bids from highest to lowest price.
    pub fn bids(&self) -> impl Iterator<Item = ParadexBookLevel> + '_ {
        self.best_bid_ask()
            .into_iter()
            .flat_map(|_| self.bids.iter().rev().map(book_level))
    }

    /// Iterates available asks from lowest to highest price.
    pub fn asks(&self) -> impl Iterator<Item = ParadexBookLevel> + '_ {
        self.best_bid_ask()
            .into_iter()
            .flat_map(|_| self.asks.iter().map(book_level))
    }
}

fn apply_levels(
    side: &mut BTreeMap<i64, i64>,
    levels: &[ParadexBookLevel],
    limit: usize,
) -> Result<(), ParadexBookError> {
    if levels.len() > limit {
        return Err(ParadexBookError::CapacityExceeded { limit });
    }

    // Additions can precede deletions in a frame. The input limit also bounds
    // temporary growth, so check the resulting side after the whole update.
    for &level in levels {
        if level.price_mantissa <= 0 || level.size_mantissa < 0 {
            return Err(ParadexBookError::InvalidLevel);
        }
        if level.size_mantissa == 0 {
            side.remove(&level.price_mantissa);
        } else {
            side.insert(level.price_mantissa, level.size_mantissa);
        }
    }
    if side.len() > limit {
        return Err(ParadexBookError::CapacityExceeded { limit });
    }
    Ok(())
}

fn book_level((&price_mantissa, &size_mantissa): (&i64, &i64)) -> ParadexBookLevel {
    ParadexBookLevel {
        price_mantissa,
        size_mantissa,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ParadexBookPackage::{Delta, Snapshot};

    fn book() -> ParadexBook {
        ParadexBook::new(NonZeroUsize::new(2).unwrap())
    }

    fn level(price_mantissa: i64, size_mantissa: i64) -> ParadexBookLevel {
        ParadexBookLevel {
            price_mantissa,
            size_mantissa,
        }
    }

    fn update<'a>(
        package: ParadexBookPackage,
        sequence: u64,
        bids: &'a [ParadexBookLevel],
        asks: &'a [ParadexBookLevel],
    ) -> ParadexBookUpdate<'a> {
        ParadexBookUpdate {
            package,
            sequence,
            bids,
            asks,
        }
    }

    #[test]
    fn snapshot_replaces_depth_and_accepts_a_new_sequence_baseline() {
        let mut book = book();
        assert_eq!(
            book.observe(update(Delta, 9, &[], &[])),
            Ok(ParadexBookStatus::AwaitingSnapshot)
        );
        let bid = level(9_007_199_254_740_992, i64::MAX);
        let ask = level(9_007_199_254_740_993, 1);
        assert_eq!(
            book.observe(update(Snapshot, 10, &[bid], &[ask])),
            Ok(ParadexBookStatus::Applied)
        );
        assert_eq!(book.best_bid_ask(), Some((bid, ask)));

        book.observe(update(Snapshot, 5, &[level(99, 3)], &[level(101, 2)]))
            .unwrap();
        assert_eq!(book.sequence(), Some(5));
        assert_eq!(book.bids().collect::<Vec<_>>(), [level(99, 3)]);
        assert_eq!(book.asks().collect::<Vec<_>>(), [level(101, 2)]);
    }

    #[test]
    fn delta_applies_absolute_sizes_and_deletes_zero_sizes_at_capacity() {
        let mut book = book();
        book.observe(update(
            Snapshot,
            10,
            &[level(98, 2), level(99, 3)],
            &[level(102, 4), level(101, 5)],
        ))
        .unwrap();
        book.observe(update(
            Delta,
            11,
            &[level(100, 6), level(98, 0)],
            &[level(101, 7)],
        ))
        .unwrap();
        book.observe(update(Delta, 12, &[], &[])).unwrap();
        assert_eq!(book.sequence(), Some(12));
        assert_eq!(
            book.bids().collect::<Vec<_>>(),
            [level(100, 6), level(99, 3)]
        );
        assert_eq!(
            book.asks().collect::<Vec<_>>(),
            [level(101, 7), level(102, 4)]
        );
    }

    #[test]
    fn jumps_duplicates_regressions_and_wraparound_invalidate_depth() {
        for (previous, received) in [(10, 12), (10, 10), (10, 9), (u64::MAX, 0)] {
            let mut book = book();
            book.observe(update(
                Snapshot,
                previous,
                &[level(99, 1)],
                &[level(101, 2)],
            ))
            .unwrap();
            assert_eq!(
                book.observe(update(Delta, received, &[], &[])),
                Err(ParadexBookError::NonconsecutiveDelta { previous, received })
            );
            assert_eq!(book.sequence(), None);
            assert_eq!(book.best_bid_ask(), None);
            assert_eq!(
                book.observe(update(Delta, 11, &[], &[])),
                Ok(ParadexBookStatus::AwaitingSnapshot)
            );
        }
    }

    #[test]
    fn reset_at_reconnect_requires_a_new_snapshot() {
        let mut book = book();
        book.observe(update(Snapshot, 10, &[level(99, 1)], &[level(101, 2)]))
            .unwrap();
        book.reset();
        assert_eq!(
            book.observe(update(Delta, 11, &[], &[])),
            Ok(ParadexBookStatus::AwaitingSnapshot)
        );
        book.observe(update(Snapshot, 11, &[level(98, 3)], &[level(102, 4)]))
            .unwrap();
        assert_eq!(book.best_bid_ask(), Some((level(98, 3), level(102, 4))));
    }

    #[test]
    fn invalid_ask_clears_depth_even_after_a_valid_bid_update() {
        let mut book = book();
        book.observe(update(Snapshot, 10, &[level(99, 1)], &[level(101, 2)]))
            .unwrap();
        assert_eq!(
            book.observe(update(Delta, 11, &[level(98, 1)], &[level(101, i64::MIN)])),
            Err(ParadexBookError::InvalidLevel)
        );
        assert_eq!(book.sequence(), None);
        assert_eq!(book.bids().next(), None);
        assert_eq!(book.asks().next(), None);
    }

    #[test]
    fn oversized_input_and_overfull_tracked_side_both_clear_depth() {
        let mut book = book();
        let bids = [level(99, 1), level(98, 2), level(97, 3)];
        assert_eq!(
            book.observe(update(Snapshot, 10, &bids, &[level(101, 1)])),
            Err(ParadexBookError::CapacityExceeded { limit: 2 })
        );
        assert_eq!(book.sequence(), None);

        book.observe(update(Snapshot, 11, &bids[..2], &[level(101, 1)]))
            .unwrap();
        assert_eq!(
            book.observe(update(Delta, 12, &bids[2..], &[])),
            Err(ParadexBookError::CapacityExceeded { limit: 2 })
        );
        assert_eq!(book.sequence(), None);
        assert_eq!(book.best_bid_ask(), None);
    }

    #[test]
    fn crossed_or_one_sided_depth_is_hidden_while_sequence_continues() {
        let mut book = book();
        book.observe(update(Snapshot, 10, &[level(101, 1)], &[level(101, 2)]))
            .unwrap();
        assert_eq!(book.best_bid_ask(), None);
        assert_eq!(book.bids().next(), None);

        book.observe(update(Delta, 11, &[], &[level(101, 0)]))
            .unwrap();
        assert_eq!(book.best_bid_ask(), None);
        assert_eq!(book.sequence(), Some(11));

        book.observe(update(Delta, 12, &[], &[level(102, 3)]))
            .unwrap();
        assert_eq!(book.best_bid_ask(), Some((level(101, 1), level(102, 3))));
    }
}
