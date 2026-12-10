//! Recover native fill order and the active episode from position-after evidence.
//!
//! This reconciles received venue history with account inventory and session fees.
//! It does not manufacture an exchange sequence or certify an upstream database.

use std::collections::BTreeSet;

use hedger_core::hedge_episode::{EpisodeEvent, EpisodeFill, EpisodeSnapshot};
use hedger_core::hedge_policy::HedgeSide;
use serde_json::Value;

use crate::thalex_account::{PERP_INSTRUMENT, ThalexHistoryStatus, ThalexSnapshot, unix_time_ns};
use crate::thalex_exit_evidence::{quote_attos, quote_micros};
use crate::thalex_profit::atoms;

const DAY: u64 = 86_400_000_000_000;
const SETTLEMENT: u64 = 28_800_000_000_000;

pub(crate) struct Reconciliation {
    pub(crate) events: Vec<EpisodeEvent>,
    pub(crate) funding_quote: Option<i64>,
    pub(crate) through_wall_ns: u64,
    pub(crate) fill_count: usize,
}

struct NativeFill<'a> {
    row: &'a Value,
    fill: EpisodeFill,
    before: i64,
    after: i64,
}

pub(crate) fn reconcile(snapshot: &ThalexSnapshot) -> Result<Reconciliation, &'static str> {
    if snapshot.recent_trades.status != ThalexHistoryStatus::Exhausted {
        return Err("Trade-history pagination is incomplete");
    }
    let now = snapshot.account_received_wall_ns;
    if snapshot.recent_trades.requested_through_wall_ns < now {
        return Err("Trade history does not reach the account observation");
    }
    let position = snapshot
        .perp_position
        .as_ref()
        .map_or(Some(0), |row| atoms(&row["position"], 9))
        .ok_or("Current perpetual inventory is invalid")?;
    let mut ids = BTreeSet::new();
    let mut fills = Vec::new();
    for row in &snapshot.recent_trades.rows {
        let fill = crate::episode_runtime::normalize_fill(&snapshot.observation.account, row)?
            .ok_or("Trade history has an unexpected instrument")?;
        if fill.source_ns > now {
            return Err("Trade history is newer than the account; waiting for the next snapshot");
        }
        if !ids.insert(fill.id.clone()) {
            return Err("Duplicate trade identity in history");
        }
        if matches!(
            row["trade_type"].as_str(),
            Some("amend" | "delete" | "daily_mark")
        ) {
            return Err("Historical trade corrections require a new reconciled history window");
        }
        let after =
            atoms(&row["position_after"], 9).ok_or("Native position-after evidence is missing")?;
        let signed = match fill.side {
            HedgeSide::Buy => fill.quantity_base,
            HedgeSide::Sell => -fill.quantity_base,
        };
        let before = after
            .checked_sub(signed)
            .ok_or("Native fill inventory overflow")?;
        fills.push(NativeFill {
            row,
            fill,
            before,
            after,
        });
    }
    fills.sort_by_key(|row| row.fill.source_ns);
    // Resolve economically different executions at one timestamp by their native
    // inventory transitions, rather than imposing lexical order on opaque IDs.
    let mut ordered: Vec<NativeFill<'_>> = Vec::with_capacity(fills.len());
    let mut cursor = None;
    while !fills.is_empty() {
        let at = fills[0].fill.source_ns;
        let count = fills.partition_point(|row| row.fill.source_ns == at);
        let mut group: Vec<_> = fills.drain(..count).collect();
        let mut current = match cursor {
            Some(position) => position,
            None => {
                let starts: Vec<_> = group
                    .iter()
                    .filter(|row| !group.iter().any(|other| other.after == row.before))
                    .collect();
                if starts.len() == 1 {
                    starts[0].before
                } else if group.iter().filter(|row| row.before == 0).count() == 1 {
                    0
                } else {
                    return Err("Native fills have ambiguous inventory order");
                }
            }
        };
        while !group.is_empty() {
            let matches: Vec<_> = group
                .iter()
                .enumerate()
                .filter(|(_, row)| row.before == current)
                .map(|(index, _)| index)
                .collect();
            if matches.len() != 1 {
                return Err("Native fill inventory chain has a gap or ambiguity");
            }
            let row = group.remove(matches[0]);
            current = row.after;
            ordered.push(row);
        }
        cursor = Some(current);
    }
    if cursor.is_some_and(|inventory| inventory != position) || (cursor.is_none() && position != 0)
    {
        return Err("History inventory does not match the account snapshot");
    }
    let session = session_start(now).ok_or("Account settlement session is invalid")?;
    if snapshot.recent_trades.requested_since_wall_ns > session {
        return Err("Trade history does not cover current-session fees");
    }
    let fees = ordered
        .iter()
        .filter(|row| row.fill.source_ns >= session)
        .try_fold(0_i128, |total, row| {
            total.checked_add(quote_attos(&row.row["fee"])?)
        });
    let account_fees = snapshot
        .perp_position
        .as_ref()
        .map_or(Some(0), |row| quote_attos(&row["session_fees"]));
    if fees
        .zip(account_fees)
        .and_then(|(fees, counter)| fees.checked_sub(counter))
        .is_none_or(|difference| difference.unsigned_abs() > 1_000_000_000_000)
    {
        return Err("Trade fees have not reconciled to the native session counter");
    }
    let scope = hedger_core::hedge_profit::ProfitScope {
        account: snapshot.observation.account.clone(),
        market: PERP_INSTRUMENT.into(),
        quote_currency: "USD".into(),
    };
    let mut outstanding_orders = 0_u32;
    for row in &snapshot.open_orders {
        if crate::testnet_cover::order_targets_perpetual(row, "private/open_orders")
            .map_err(|_| "Open order instrument unavailable")?
        {
            outstanding_orders = outstanding_orders
                .checked_add(1)
                .ok_or("Too many hedge orders")?;
        }
    }
    if position == 0 && outstanding_orders > 0 {
        return Err("A flat history baseline still has outstanding perpetual orders");
    }
    let account_event = |position_base, source_wall_ns, mark_fresh| {
        EpisodeEvent::Snapshot(EpisodeSnapshot {
            scope: scope.clone(),
            position_base,
            outstanding_orders,
            mark_price_quote: snapshot
                .perp_ticker
                .as_ref()
                .and_then(|ticker| quote_micros(&ticker.value["mark_price"], true)),
            mark_fresh,
            source_wall_ns,
        })
    };
    let mark_fresh = snapshot
        .perp_ticker
        .as_ref()
        .and_then(|ticker| ticker.mark.as_ref())
        .is_some_and(|mark| mark.fresh);
    if position == 0 {
        return Ok(Reconciliation {
            events: vec![account_event(0, now, mark_fresh)],
            funding_quote: Some(0),
            through_wall_ns: now,
            fill_count: ordered.len(),
        });
    }
    let start = ordered
        .iter()
        .rposition(|row| row.after == 0)
        .map(|index| index + 1)
        .or_else(|| ordered.first().filter(|row| row.before == 0).map(|_| 0))
        .ok_or("History does not contain the active episode's flat boundary")?;
    let active = &ordered[start..];
    if active.iter().any(|row| row.after > 0) {
        return Err("Active episode contains unsupported long inventory");
    }
    let first_ns = active
        .first()
        .ok_or("Active episode has no fills")?
        .fill
        .source_ns;
    let mut flat = account_event(0, first_ns.saturating_sub(1), false);
    if let EpisodeEvent::Snapshot(snapshot) = &mut flat {
        snapshot.outstanding_orders = 0;
    }
    let mut events = Vec::with_capacity(active.len() + 2);
    events.push(flat);
    events.extend(
        active
            .iter()
            .map(|row| EpisodeEvent::Fill(row.fill.clone())),
    );
    events.push(account_event(position, now, mark_fresh));
    Ok(Reconciliation {
        funding_quote: episode_funding(snapshot, active, first_ns),
        events,
        through_wall_ns: now,
        fill_count: active.len(),
    })
}

fn session_start(time: u64) -> Option<u64> {
    Some(time - time.checked_sub(SETTLEMENT)? % DAY)
}

fn episode_funding(snapshot: &ThalexSnapshot, fills: &[NativeFill<'_>], start: u64) -> Option<i64> {
    let mut total = fills.iter().try_fold(0_i128, |sum, row| {
        let realized = if row.before <= 0 && row.after < row.before {
            // Increasing a short realizes no prior funding; zero fields may be omitted.
            if row.row["perpetual_funding_pnl"].is_null() {
                0
            } else {
                quote_attos(&row.row["perpetual_funding_pnl"])?
            }
        } else {
            quote_attos(&row.row["perpetual_funding_pnl"])?
        };
        sum.checked_add(realized)
    })?;
    let now = snapshot.account_received_wall_ns;
    let mut boundary = session_start(start)?.checked_add(DAY)?;
    while boundary <= now {
        if snapshot.daily_marks.status != ThalexHistoryStatus::Exhausted {
            return None;
        }
        let marks: Vec<_> = snapshot
            .daily_marks
            .rows
            .iter()
            .filter(|row| row["instrument_name"] == PERP_INSTRUMENT)
            .filter(|row| {
                unix_time_ns(&row["time"])
                    .is_some_and(|time| time >= boundary && time < boundary + 60_000_000_000)
            })
            .collect();
        if marks.len() != 1 {
            return None;
        }
        let position_at_settlement = fills
            .iter()
            .rev()
            .find(|row| row.fill.source_ns < boundary)?
            .after;
        if atoms(&marks[0]["position"], 9)? != position_at_settlement {
            return None;
        }
        total = total.checked_add(quote_attos(&marks[0]["realized_funding_pnl"])?)?;
        boundary = boundary.checked_add(DAY)?;
    }
    // Atomic funding accrual for exactly this instrument, after the last settlement.
    total = total.checked_add(quote_attos(
        &snapshot.perp_position.as_ref()?["unrealised_pnl_perpetual"],
    )?)?;
    i64::try_from(total.div_euclid(1_000_000_000_000)).ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use hedger_core::hedge_episode::ObservedEpisode;
    use serde_json::json;

    pub(crate) fn native_snapshot() -> ThalexSnapshot {
        let mut snapshot = crate::dashboard_state::demo_snapshot();
        let now = 100 * DAY + SETTLEMENT + 3_600_000_000_000;
        snapshot.account_received_wall_ns = now;
        snapshot.account_requested_wall_ns = Some(now - 1);
        snapshot.account_received_ns = 1_000_000_000;
        snapshot.completed_received_ns = 2_000_000_000;
        let time = now / 1_000_000_000;
        snapshot.recent_trades.requested_since_wall_ns = now - DAY;
        snapshot.recent_trades.requested_through_wall_ns = now + 1_000_000_000;
        snapshot.recent_trades.rows = vec![
            json!({"trade_id":"cover","instrument_name":PERP_INSTRUMENT,"direction":"buy","amount":"0.01","position_after":"-0.02","price":99990,"fee":"0.001","time":time-50,"perpetual_funding_pnl":"0.02"}),
            json!({"trade_id":"second","instrument_name":PERP_INSTRUMENT,"direction":"sell","amount":"0.02","position_after":"-0.03","price":100001,"fee":"0.001","time":time-100}),
            json!({"trade_id":"first","instrument_name":PERP_INSTRUMENT,"direction":"sell","amount":"0.01","position_after":"-0.01","price":100000,"fee":"0.001","time":time-100}),
        ];
        snapshot.perp_position = Some(
            json!({"instrument_name":PERP_INSTRUMENT,"position":"-0.02","session_fees":"0.003","realised_perpetual_funding":"0.02","unrealised_pnl_perpetual":"0.03"}),
        );
        snapshot.raw_account["portfolio"] = json!([snapshot.perp_position]);
        snapshot.raw_account["margin"] = json!(1200);
        snapshot.raw_account["required_margin"] = json!(100);
        snapshot.raw_account["remaining_margin"] = json!(1100);
        if let hedger_core::portfolio::AccountPayload::Snapshot { positions, .. } =
            &mut snapshot.observation.payload
        {
            positions.retain(|position| position.instrument == PERP_INSTRUMENT);
            positions[0].quantity = -0.02;
        }
        snapshot
    }

    #[test]
    fn native_transitions_resolve_equal_timestamp_fills_and_restore_the_open_episode() {
        let snapshot = native_snapshot();
        let proof = reconcile(&snapshot).unwrap();
        assert_eq!(proof.fill_count, 3);
        assert_eq!(proof.funding_quote, Some(50_000));
        let scope = match &proof.events[0] {
            EpisodeEvent::Snapshot(snapshot) => snapshot.scope.clone(),
            _ => unreachable!(),
        };
        let mut tracker = ObservedEpisode::new(scope);
        for event in &proof.events {
            tracker.apply(event).unwrap();
        }
        assert!(tracker.view().reconciled);
        assert_eq!(tracker.view().active.unwrap().short_base, 20_000_000);
    }

    #[test]
    fn missing_fill_or_a_fee_counter_gap_cannot_pass_reconciliation() {
        let mut snapshot = native_snapshot();
        snapshot.recent_trades.rows.remove(1);
        assert!(reconcile(&snapshot).is_err());
        let mut snapshot = native_snapshot();
        snapshot.perp_position.as_mut().unwrap()["session_fees"] = json!("0.0031");
        assert!(reconcile(&snapshot).is_err());
        snapshot.perp_position.as_mut().unwrap()["session_fees"] = json!("0.003000000000000001");
        assert!(reconcile(&snapshot).is_ok());
    }

    #[test]
    fn unknown_closing_funding_is_not_substituted_as_zero() {
        let mut snapshot = native_snapshot();
        snapshot.recent_trades.rows[0]["perpetual_funding_pnl"] = Value::Null;
        assert_eq!(reconcile(&snapshot).unwrap().funding_quote, None);
    }

    #[test]
    fn settlement_receipts_extend_episode_funding_without_double_counting_trade_closures() {
        let mut snapshot = native_snapshot();
        let boundary = session_start(snapshot.account_received_wall_ns).unwrap() + DAY;
        snapshot.account_received_wall_ns += DAY;
        snapshot.recent_trades.requested_through_wall_ns += DAY;
        snapshot.perp_position.as_mut().unwrap()["session_fees"] = json!(0);
        snapshot.daily_marks.rows = vec![
            json!({"instrument_name":PERP_INSTRUMENT,"time":boundary / 1_000_000_000,"position":"-0.02","realized_funding_pnl":"0.04"}),
        ];
        assert_eq!(reconcile(&snapshot).unwrap().funding_quote, Some(90_000));
        snapshot.daily_marks.rows.clear();
        assert_eq!(reconcile(&snapshot).unwrap().funding_quote, None);
    }

    #[test]
    fn truncation_duplicate_ids_and_account_races_remain_pending() {
        let mut snapshot = native_snapshot();
        snapshot.recent_trades.status = ThalexHistoryStatus::Truncated;
        assert!(reconcile(&snapshot).is_err());
        let mut snapshot = native_snapshot();
        snapshot
            .recent_trades
            .rows
            .push(snapshot.recent_trades.rows[0].clone());
        assert!(reconcile(&snapshot).is_err());
        let mut snapshot = native_snapshot();
        snapshot.perp_position.as_mut().unwrap()["position"] = json!("-0.03");
        assert!(reconcile(&snapshot).is_err());
    }
}
