//! Bounded full-depth Thalex book reconstructed from one ordered subscription.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::thalex_account::{ThalexRpcObservation, unix_time_ns};
use crate::thalex_profit::atoms;

pub(crate) const CHANNEL: &str = "book.BTC-PERPETUAL.none.all.1000ms";
const MAX_LEVELS: usize = 4_096;

#[derive(Default)]
pub(crate) struct Depth {
    bids: BTreeMap<i64, Value>,
    asks: BTreeMap<i64, Value>,
    receipt: Option<(u64, u64, Value)>,
}

impl Depth {
    pub(crate) fn apply(&mut self, frame: Value, received_ns: u64, wall_ns: u64) -> Result<(), ()> {
        let result = self.update(frame, received_ns, wall_ns);
        if result.is_err() {
            *self = Self::default();
        }
        result
    }

    fn update(&mut self, frame: Value, received_ns: u64, wall_ns: u64) -> Result<(), ()> {
        if frame["channel_name"] != CHANNEL
            || frame.get("id").is_some()
            || frame.get("error").is_some()
            || frame.get("code").is_some()
        {
            return Err(());
        }
        let snapshot = match frame.get("snapshot") {
            None => false,
            Some(Value::Bool(value)) => *value,
            _ => return Err(()),
        };
        let notification = &frame["notification"];
        let source_ns = unix_time_ns(&notification["time"]).ok_or(())?;
        if source_ns == 0 || source_ns > wall_ns {
            return Err(());
        }
        if snapshot {
            *self = Self::default();
        } else {
            let (previous_ns, _, previous_time) = self.receipt.as_ref().ok_or(())?;
            if received_ns < *previous_ns || source_ns < unix_time_ns(previous_time).ok_or(())? {
                return Err(());
            }
        }
        Self::changes(&mut self.bids, &notification["bid_changes"])?;
        Self::changes(&mut self.asks, &notification["ask_changes"])?;
        self.receipt = Some((received_ns, wall_ns, notification["time"].clone()));
        Ok(())
    }

    fn changes(levels: &mut BTreeMap<i64, Value>, changes: &Value) -> Result<(), ()> {
        let changes = changes
            .as_array()
            .filter(|rows| rows.len() <= MAX_LEVELS)
            .ok_or(())?;
        for row in changes {
            let values = row.as_array().filter(|row| row.len() == 3).ok_or(())?;
            let price = atoms(&values[0], 6).filter(|&price| price > 0).ok_or(())?;
            let total = atoms(&values[1], 9).filter(|&total| total >= 0).ok_or(())?;
            let outright = atoms(&values[2], 9).ok_or(())?;
            if !(0..=total).contains(&outright) {
                return Err(());
            }
            if total == 0 {
                levels.remove(&price);
            } else {
                levels.insert(price, row.clone());
                if levels.len() > MAX_LEVELS {
                    return Err(());
                }
            }
        }
        Ok(())
    }

    pub(crate) fn observation(&self) -> Option<ThalexRpcObservation> {
        let (received_ns, wall_ns, source) = self.receipt.as_ref()?;
        Some(ThalexRpcObservation {
            value: json!({"time":source,
                "bids":self.bids.values().rev().collect::<Vec<_>>(),
                "asks":self.asks.values().collect::<Vec<_>>() }),
            received_ns: *received_ns,
            received_wall_ns: *wall_ns,
            mark: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(snapshot: bool, time: u64, bids: Value, asks: Value) -> Value {
        json!({"channel_name":CHANNEL,"snapshot":snapshot,
            "notification":{"time":time,"bid_changes":bids,"ask_changes":asks}})
    }

    #[test]
    fn full_snapshot_retains_more_than_five_levels_and_delta_removes_zero_amounts() {
        let mut depth = Depth::default();
        let asks: Vec<_> = (101..111).map(|price| json!([price, 0.02, 0.01])).collect();
        depth
            .apply(
                frame(true, 1, json!([[100, 0.1, 0.1]]), json!(asks)),
                1,
                1_000_000_000,
            )
            .unwrap();
        assert_eq!(
            depth.observation().unwrap().value["asks"]
                .as_array()
                .unwrap()
                .len(),
            10
        );
        depth
            .apply(
                frame(false, 2, json!([]), json!([[101, 0, 0], [102, 0.03, 0.02]])),
                2,
                2_000_000_000,
            )
            .unwrap();
        let book = depth.observation().unwrap();
        assert_eq!(book.value["asks"][0], json!([102, 0.03, 0.02]));
        assert_eq!(book.received_wall_ns, 2_000_000_000);
    }

    #[test]
    fn deltas_require_a_snapshot_and_invalid_frames_clear_old_depth() {
        let mut depth = Depth::default();
        assert!(
            depth
                .apply(frame(false, 1, json!([]), json!([])), 1, 1_000_000_000)
                .is_err()
        );
        depth
            .apply(
                frame(true, 1, json!([[100, 1, 1]]), json!([[101, 1, 1]])),
                1,
                1_000_000_000,
            )
            .unwrap();
        assert!(
            depth
                .apply(
                    frame(false, 2, json!([]), json!([[101, 0.01, 0.02]])),
                    2,
                    2_000_000_000
                )
                .is_err()
        );
        assert!(depth.observation().is_none());
    }

    #[test]
    fn foreign_channels_and_time_regression_cannot_extend_book_freshness() {
        let mut depth = Depth::default();
        depth
            .apply(frame(true, 2, json!([]), json!([])), 2, 2_000_000_000)
            .unwrap();
        assert!(
            depth
                .apply(frame(false, 1, json!([]), json!([])), 3, 3_000_000_000)
                .is_err()
        );
        let mut foreign = frame(true, 3, json!([]), json!([]));
        foreign["channel_name"] = json!("book.ETH-PERPETUAL.none.all.1000ms");
        assert!(depth.apply(foreign, 3, 3_000_000_000).is_err());
        assert!(depth.observation().is_none());
    }
    #[test]
    fn oversized_snapshot_discards_depth_instead_of_quoting_a_truncated_book() {
        let mut depth = Depth::default();
        let asks: Vec<_> = (101..101 + MAX_LEVELS + 1)
            .map(|price| json!([price, 1, 1]))
            .collect();
        assert!(
            depth
                .apply(frame(true, 1, json!([]), json!(asks)), 1, 1_000_000_000)
                .is_err()
        );
        assert!(depth.observation().is_none());
    }
}
