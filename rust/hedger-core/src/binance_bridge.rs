//! Buffers normalized Binance depth diffs while a REST snapshot is pending.

use std::num::NonZeroUsize;

use crate::book::{BinanceBook, BinanceMarket, BookError, BookLevel, DepthDelta, DepthStatus};

/// The result of aligning a REST snapshot with the received stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SnapshotStatus {
    /// Fetch a newer snapshot. Buffered diffs remain available for the next attempt.
    Retry {
        /// The last update ID on the rejected snapshot.
        snapshot_id: u64,
        /// The first update ID of the earliest buffered diff.
        first_update_id: u64,
    },
    /// The snapshot is installed and a subsequent diff must establish continuity.
    AwaitingBridge,
    /// Buffered diffs established continuity and advanced the book.
    Bridged {
        /// The final update ID after replaying the buffered diffs.
        last_update_id: u64,
    },
}

/// A failure that clears the book and any pending diffs.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum BridgeError {
    /// Snapshot or diff data broke the book's input or sequence contract.
    #[error(transparent)]
    Book(#[from] BookError),
    /// The buffer had no room for another diff while awaiting a snapshot.
    #[error("pre-snapshot Binance diff buffer is full at {limit} frames")]
    BufferOverflow {
        /// The configured number of frames that can be buffered.
        limit: usize,
    },
}

#[derive(Debug)]
struct BufferedDelta {
    first_update_id: u64,
    last_update_id: u64,
    previous_update_id: Option<u64>,
    bids: Box<[BookLevel]>,
    asks: Box<[BookLevel]>,
}

impl BufferedDelta {
    fn as_delta(&self) -> DepthDelta<'_> {
        DepthDelta {
            first_update_id: self.first_update_id,
            last_update_id: self.last_update_id,
            previous_update_id: self.previous_update_id,
            bids: &self.bids,
            asks: &self.asks,
        }
    }
}

/// Aligns the REST depth snapshot and stream for one Binance instrument.
///
/// Submit diffs in receipt order using exact tick and lot units. The caller
/// owns the connection and snapshot requests. Call [`Self::reset`] at stream
/// boundaries and discard responses from earlier sessions or invalidated requests.
#[derive(Debug)]
pub struct BinanceDepthBridge {
    book: BinanceBook,
    level_capacity: NonZeroUsize,
    buffer_capacity: NonZeroUsize,
    buffer: Vec<BufferedDelta>,
}

impl BinanceDepthBridge {
    /// Creates an empty bridge with limits on buffered frames and levels per side.
    pub fn new(
        market: BinanceMarket,
        level_capacity: NonZeroUsize,
        buffer_capacity: NonZeroUsize,
    ) -> Self {
        Self {
            book: BinanceBook::new(market, level_capacity),
            level_capacity,
            buffer_capacity,
            buffer: Vec::new(),
        }
    }

    /// Clears the book and pending diffs at reconnect or after an external stream gap.
    pub fn reset(&mut self) {
        self.book.reset();
        self.buffer.clear();
    }

    /// Returns a read-only book whose depth becomes visible after alignment.
    pub fn book(&self) -> &BinanceBook {
        &self.book
    }

    /// Buffers a diff before snapshot installation or applies it to the book.
    ///
    /// # Errors
    ///
    /// Clears the state on overflow, a sequencing gap or invalid input detected by the book.
    pub fn observe_delta(&mut self, delta: DepthDelta<'_>) -> Result<DepthStatus, BridgeError> {
        let status = self
            .book
            .observe_delta(DepthDelta { ..delta })
            .inspect_err(|_| self.reset())?;
        if status != DepthStatus::AwaitingSnapshot {
            return Ok(status);
        }

        let limit = self.buffer_capacity.get();
        if self.buffer.len() >= limit {
            self.reset();
            return Err(BridgeError::BufferOverflow { limit });
        }
        let limit = self.level_capacity.get();
        if delta.bids.len() > limit || delta.asks.len() > limit {
            self.reset();
            return Err(BookError::CapacityExceeded { limit }.into());
        }
        self.buffer.push(BufferedDelta {
            first_update_id: delta.first_update_id,
            last_update_id: delta.last_update_id,
            previous_update_id: delta.previous_update_id,
            bids: delta.bids.into(),
            asks: delta.asks.into(),
        });
        Ok(status)
    }

    /// Installs a full snapshot and replays buffered diffs in receipt order.
    ///
    /// If the snapshot predates the earliest buffered diff's start, keep the
    /// buffer and request a newer snapshot. Binance Spot applies the first diff
    /// covering the next update ID. USD-M applies the first diff covering the
    /// snapshot ID itself and then requires the previous update ID to match.
    ///
    /// # Errors
    ///
    /// Clears the state on invalid snapshot data or a book error during replay.
    pub fn install_snapshot(
        &mut self,
        snapshot_id: u64,
        bids: &[BookLevel],
        asks: &[BookLevel],
    ) -> Result<SnapshotStatus, BridgeError> {
        self.install_snapshot_inner(snapshot_id, bids, asks, None, |_| {})
    }

    /// Installs a snapshot fetched with a maximum number of levels per side.
    ///
    /// A side that fills the limit may omit deeper prices. The book tracks
    /// only prices within that side's initial coverage so it cannot report an
    /// updated level beyond an unknown better price.
    ///
    /// # Errors
    ///
    /// Clears the state on invalid snapshot data or a book error during replay.
    pub fn install_snapshot_with_depth_limit(
        &mut self,
        snapshot_id: u64,
        bids: &[BookLevel],
        asks: &[BookLevel],
        depth_limit: NonZeroUsize,
    ) -> Result<SnapshotStatus, BridgeError> {
        self.install_snapshot_with_depth_limit_and_replay(
            snapshot_id,
            bids,
            asks,
            depth_limit,
            |_| {},
        )
    }

    /// Installs a limited snapshot and reports each buffered diff's replay status.
    ///
    /// The callback runs in buffering order. It receives `None` for the first
    /// diff that fails replay. A snapshot retry leaves the buffer untouched and
    /// does not invoke the callback.
    ///
    /// # Errors
    ///
    /// Clears the state on invalid snapshot data or a book error during replay.
    pub fn install_snapshot_with_depth_limit_and_replay(
        &mut self,
        snapshot_id: u64,
        bids: &[BookLevel],
        asks: &[BookLevel],
        depth_limit: NonZeroUsize,
        replay: impl FnMut(Option<DepthStatus>),
    ) -> Result<SnapshotStatus, BridgeError> {
        self.install_snapshot_inner(snapshot_id, bids, asks, Some(depth_limit), replay)
    }

    fn install_snapshot_inner(
        &mut self,
        snapshot_id: u64,
        bids: &[BookLevel],
        asks: &[BookLevel],
        depth_limit: Option<NonZeroUsize>,
        mut replay: impl FnMut(Option<DepthStatus>),
    ) -> Result<SnapshotStatus, BridgeError> {
        if let Some(first) = self.buffer.first()
            && snapshot_id < first.first_update_id
        {
            return Ok(SnapshotStatus::Retry {
                snapshot_id,
                first_update_id: first.first_update_id,
            });
        }

        self.book
            .install_snapshot_with_depth_limit(snapshot_id, bids, asks, depth_limit)
            .inspect_err(|_| self.reset())?;
        for delta in self.buffer.drain(..) {
            let status = self.book.observe_delta(delta.as_delta());
            replay(status.as_ref().ok().copied());
            status?;
        }
        Ok(match self.book.sequence() {
            Some(last_update_id) => SnapshotStatus::Bridged { last_update_id },
            None => SnapshotStatus::AwaitingBridge,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bridge(market: BinanceMarket) -> BinanceDepthBridge {
        BinanceDepthBridge::new(
            market,
            NonZeroUsize::new(3).unwrap(),
            NonZeroUsize::new(3).unwrap(),
        )
    }

    fn level(price_ticks: u64, quantity_lots: u64) -> BookLevel {
        BookLevel {
            price_ticks,
            quantity_lots,
        }
    }

    fn diff(first: u64, last: u64, previous: Option<u64>) -> DepthDelta<'static> {
        DepthDelta {
            first_update_id: first,
            last_update_id: last,
            previous_update_id: previous,
            bids: &[],
            asks: &[],
        }
    }

    #[test]
    fn spot_replays_buffered_levels_in_receipt_order() {
        let mut bridge = bridge(BinanceMarket::Spot);
        for delta in [
            DepthDelta {
                bids: &[level(100, 20)],
                ..diff(8, 10, None)
            },
            DepthDelta {
                bids: &[level(100, 7)],
                ..diff(11, 12, None)
            },
            DepthDelta {
                bids: &[level(100, 0)],
                asks: &[level(102, 9_007_199_254_740_993)],
                ..diff(12, 14, None)
            },
        ] {
            assert_eq!(
                bridge.observe_delta(delta),
                Ok(DepthStatus::AwaitingSnapshot)
            );
        }
        assert_eq!(bridge.book().sequence(), None);
        assert_eq!(
            bridge.install_snapshot(10, &[level(98, 1)], &[level(102, 4)]),
            Ok(SnapshotStatus::Bridged { last_update_id: 14 })
        );
        assert_eq!(
            bridge.book().best_bid_ask(),
            Some((level(98, 1), level(102, 9_007_199_254_740_993)))
        );
    }

    #[test]
    fn spot_retries_older_snapshot_and_keeps_buffer() {
        let mut bridge = bridge(BinanceMarket::Spot);
        bridge.observe_delta(diff(11, 12, None)).unwrap();
        assert_eq!(
            bridge.install_snapshot(10, &[], &[]),
            Ok(SnapshotStatus::Retry {
                snapshot_id: 10,
                first_update_id: 11
            })
        );
        assert_eq!(
            bridge.install_snapshot(11, &[], &[]),
            Ok(SnapshotStatus::Bridged { last_update_id: 12 })
        );
    }

    #[test]
    fn snapshot_ahead_of_all_buffered_diffs_waits_for_bridge() {
        let mut bridge = bridge(BinanceMarket::Spot);
        bridge.observe_delta(diff(8, 10, None)).unwrap();
        assert_eq!(
            bridge.install_snapshot(10, &[level(100, 1)], &[level(101, 1)]),
            Ok(SnapshotStatus::AwaitingBridge)
        );
        assert_eq!(bridge.book().best_bid_ask(), None);
        assert_eq!(
            bridge.observe_delta(diff(11, 12, None)),
            Ok(DepthStatus::Bridged)
        );
    }

    #[test]
    fn limited_snapshot_hides_depth_beyond_coverage_after_buffered_diffs() {
        let mut bridge = bridge(BinanceMarket::Spot);
        bridge
            .observe_delta(DepthDelta {
                bids: &[level(97, 1), level(98, 0), level(99, 0)],
                asks: &[level(101, 0), level(110, 1)],
                ..diff(10, 11, None)
            })
            .unwrap();
        let limit = NonZeroUsize::new(2).unwrap();
        assert_eq!(
            bridge.install_snapshot_with_depth_limit(
                10,
                &[level(98, 1), level(99, 1)],
                &[level(101, 1)],
                limit,
            ),
            Ok(SnapshotStatus::Bridged { last_update_id: 11 })
        );
        assert_eq!(bridge.book().best_bid_ask(), None);

        bridge
            .observe_delta(DepthDelta {
                bids: &[level(98, 2), level(96, 1)],
                ..diff(12, 12, None)
            })
            .unwrap();
        assert_eq!(
            bridge.book().best_bid_ask(),
            Some((level(98, 2), level(110, 1)))
        );
        assert_eq!(bridge.book().bids().collect::<Vec<_>>(), [level(98, 2)]);

        bridge.reset();
        bridge
            .install_snapshot_with_depth_limit(12, &[level(98, 2)], &[level(110, 1)], limit)
            .unwrap();
        bridge
            .observe_delta(DepthDelta {
                bids: &[level(98, 0), level(96, 1)],
                ..diff(13, 13, None)
            })
            .unwrap();
        assert_eq!(
            bridge.book().best_bid_ask(),
            Some((level(96, 1), level(110, 1)))
        );
    }

    #[test]
    fn limited_snapshot_rejects_duplicate_or_empty_levels_and_clears_buffer() {
        let mut bridge = bridge(BinanceMarket::Spot);
        let limit = NonZeroUsize::new(2).unwrap();
        for bids in [[level(98, 1), level(98, 2)], [level(98, 1), level(99, 0)]] {
            bridge.observe_delta(diff(10, 11, None)).unwrap();
            assert_eq!(
                bridge.install_snapshot_with_depth_limit(10, &bids, &[level(101, 1)], limit),
                Err(BridgeError::Book(BookError::InvalidSnapshotLevels))
            );
            assert_eq!(bridge.book().sequence(), None);
            assert_eq!(
                bridge.install_snapshot(10, &[], &[]),
                Ok(SnapshotStatus::AwaitingBridge)
            );
            bridge.reset();
        }
    }

    #[test]
    fn futures_keeps_diff_ending_at_snapshot_and_requires_pu_links() {
        let mut bridge = bridge(BinanceMarket::UsdM);
        bridge.observe_delta(diff(8, 9, Some(7))).unwrap();
        bridge.observe_delta(diff(10, 10, Some(9))).unwrap();
        bridge.observe_delta(diff(12, 15, Some(10))).unwrap();
        assert_eq!(
            bridge.install_snapshot(10, &[], &[]),
            Ok(SnapshotStatus::Bridged { last_update_id: 15 })
        );
        assert_eq!(
            bridge.observe_delta(diff(16, 18, Some(14))),
            Err(BridgeError::Book(BookError::LinkGap {
                expected_previous: 15,
                previous: 14,
                last: 18,
            }))
        );
        assert_eq!(bridge.book().sequence(), None);
    }

    #[test]
    fn replay_gap_clears_the_book_and_remaining_buffer() {
        let mut bridge = bridge(BinanceMarket::Spot);
        for delta in [diff(10, 11, None), diff(13, 14, None), diff(15, 16, None)] {
            bridge.observe_delta(delta).unwrap();
        }
        assert!(matches!(
            bridge.install_snapshot(10, &[level(100, 1)], &[level(101, 1)]),
            Err(BridgeError::Book(BookError::RangeGap { expected: 12, .. }))
        ));
        assert_eq!(bridge.book().best_bid_ask(), None);
        assert_eq!(
            bridge.install_snapshot(15, &[], &[]),
            Ok(SnapshotStatus::AwaitingBridge)
        );
    }

    #[test]
    fn snapshot_retry_keeps_every_diff_until_replay_reports_the_first_gap() {
        let mut bridge = bridge(BinanceMarket::Spot);
        for delta in [diff(10, 11, None), diff(13, 14, None), diff(15, 16, None)] {
            bridge.observe_delta(delta).unwrap();
        }
        let mut replay = Vec::new();
        let depth_limit = NonZeroUsize::new(3).unwrap();
        assert_eq!(
            bridge.install_snapshot_with_depth_limit_and_replay(
                9,
                &[],
                &[],
                depth_limit,
                |status| replay.push(status),
            ),
            Ok(SnapshotStatus::Retry {
                snapshot_id: 9,
                first_update_id: 10,
            })
        );
        assert!(replay.is_empty());
        assert!(matches!(
            bridge.install_snapshot_with_depth_limit_and_replay(
                10,
                &[],
                &[],
                depth_limit,
                |status| replay.push(status),
            ),
            Err(BridgeError::Book(BookError::RangeGap { .. }))
        ));
        assert_eq!(replay, [Some(DepthStatus::Bridged), None]);
    }

    #[test]
    fn overflow_discards_every_buffered_diff() {
        let mut bridge = bridge(BinanceMarket::Spot);
        for delta in [diff(10, 11, None), diff(12, 12, None), diff(13, 13, None)] {
            bridge.observe_delta(delta).unwrap();
        }
        assert_eq!(
            bridge.observe_delta(diff(14, 14, None)),
            Err(BridgeError::BufferOverflow { limit: 3 })
        );
        assert_eq!(
            bridge.install_snapshot(10, &[], &[]),
            Ok(SnapshotStatus::AwaitingBridge)
        );
    }

    #[test]
    fn pre_snapshot_diff_cannot_exceed_per_side_level_limit() {
        let mut bridge = bridge(BinanceMarket::Spot);
        let delta = DepthDelta {
            bids: &[level(100, 1), level(99, 1), level(98, 1), level(97, 1)],
            ..diff(10, 11, None)
        };
        assert_eq!(
            bridge.observe_delta(delta),
            Err(BridgeError::Book(BookError::CapacityExceeded { limit: 3 }))
        );
    }

    #[test]
    fn reset_drops_old_connection_depth_and_pending_diffs() {
        let mut bridge = bridge(BinanceMarket::Spot);
        bridge.observe_delta(diff(20, 21, None)).unwrap();
        bridge.reset();
        assert_eq!(
            bridge.install_snapshot(10, &[], &[]),
            Ok(SnapshotStatus::AwaitingBridge)
        );
        bridge.observe_delta(diff(11, 11, None)).unwrap();
        bridge.reset();
        assert_eq!(bridge.book().sequence(), None);
        assert_eq!(
            bridge.observe_delta(diff(12, 13, None)),
            Ok(DepthStatus::AwaitingSnapshot)
        );
    }
}
