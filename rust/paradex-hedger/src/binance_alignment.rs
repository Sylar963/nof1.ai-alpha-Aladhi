//! Capture evidence for the buffered diffs replayed against a Binance snapshot.

use hedger_core::book::DepthStatus;
use serde_json::{Value, json};

pub(crate) fn depth_status_name(status: DepthStatus) -> &'static str {
    match status {
        DepthStatus::AwaitingSnapshot => "awaiting_snapshot",
        DepthStatus::PreSnapshot => "pre_snapshot",
        DepthStatus::Bridged => "bridged",
        DepthStatus::Stale => "stale",
        DepthStatus::Continuous => "continuous",
    }
}

#[derive(Default)]
pub(crate) struct DepthAlignment {
    // The bridge invokes the callback at most once per buffered diff.
    statuses: Vec<Option<DepthStatus>>,
}

impl DepthAlignment {
    pub(crate) fn record(&mut self, status: Option<DepthStatus>) {
        self.statuses.push(status);
    }

    /// Pair replay statuses with their original WebSocket frame ordinals.
    ///
    /// A failed install can report a prefix that ends at the gap, or no
    /// entries if snapshot validation failed before replay.
    pub(crate) fn into_row(
        self,
        market: &str,
        snapshot_id: u64,
        pending_ordinals: &[u64],
        installed: bool,
    ) -> Option<Value> {
        let replayed_ordinals = pending_ordinals.get(..self.statuses.len())?;
        if installed && replayed_ordinals.len() != pending_ordinals.len() {
            return None;
        }
        let evidence: Vec<_> = replayed_ordinals
            .iter()
            .zip(&self.statuses)
            .map(|(frame_ordinal, status)| {
                let status = status.map_or("gap", depth_status_name);
                json!({"frame_ordinal":frame_ordinal, "status":status})
            })
            .collect();
        let state = if installed {
            "snapshot_installed"
        } else {
            "gap"
        };
        let mut row = json!({
            "kind":"depth_alignment", "market":market, "state":state,
            "snapshot_id":snapshot_id, "buffered_update_statuses":evidence,
        });
        if self.statuses.last() == Some(&None) {
            row["gap_frame_ordinal"] = json!(replayed_ordinals.last());
        }
        Some(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_alignment_records_the_original_websocket_ordinals() {
        let mut alignment = DepthAlignment::default();
        for status in [
            DepthStatus::PreSnapshot,
            DepthStatus::Bridged,
            DepthStatus::Stale,
            DepthStatus::Continuous,
        ] {
            alignment.record(Some(status));
        }
        assert_eq!(
            alignment.into_row("BTCUSDT", 10, &[1, 3, 4, 7], true),
            Some(json!({
                "kind":"depth_alignment", "market":"BTCUSDT", "state":"snapshot_installed",
                "snapshot_id":10, "buffered_update_statuses":[
                    {"frame_ordinal":1, "status":"pre_snapshot"},
                    {"frame_ordinal":3, "status":"bridged"},
                    {"frame_ordinal":4, "status":"stale"},
                    {"frame_ordinal":7, "status":"continuous"},
                ],
            }))
        );
    }

    #[test]
    fn failed_alignment_stops_at_the_first_gap() {
        let mut alignment = DepthAlignment::default();
        alignment.record(Some(DepthStatus::Bridged));
        alignment.record(None);
        assert_eq!(
            alignment.into_row("BTCUSDT", 10, &[2, 5, 8], false),
            Some(json!({
                "kind":"depth_alignment", "market":"BTCUSDT", "state":"gap",
                "snapshot_id":10, "gap_frame_ordinal":5, "buffered_update_statuses":[
                    {"frame_ordinal":2, "status":"bridged"},
                    {"frame_ordinal":5, "status":"gap"},
                ],
            }))
        );
    }

    #[test]
    fn installed_alignment_rejects_missing_replay_statuses() {
        let alignment = DepthAlignment::default();
        assert_eq!(alignment.into_row("BTCUSDT", 10, &[1], true), None);
    }
}
