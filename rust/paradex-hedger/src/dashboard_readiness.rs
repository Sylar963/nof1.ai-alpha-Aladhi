//! Readiness derived from available evidence, separate from execution certification.

use serde_json::{Value, json};

use crate::operator_limits::OperatorLimits;
use crate::thalex_account::{ThalexHistoryStatus, ThalexSnapshot};
use crate::thalex_exit_evidence::{self, ExitEvidenceReason, quote_micros};
use crate::thalex_profit::atoms;

pub(crate) struct SnapshotEvidence {
    history: ThalexHistoryStatus,
    history_rows: usize,
    fee_rows: usize,
    funding_reason: ExitEvidenceReason,
    realized_funding: bool,
    unrealized_funding: bool,
}

impl SnapshotEvidence {
    pub(crate) fn from_snapshot(snapshot: &ThalexSnapshot) -> Self {
        let funding = thalex_exit_evidence::normalize_snapshot(snapshot).funding;
        Self {
            history: snapshot.recent_trades.status,
            history_rows: snapshot.recent_trades.rows.len(),
            fee_rows: snapshot
                .recent_trades
                .rows
                .iter()
                .filter(|row| atoms(&row["fee"], 6).is_some())
                .count(),
            funding_reason: funding.reason,
            realized_funding: funding.realised_perpetual_funding_quote_attos.is_some(),
            unrealized_funding: funding.unrealised_perpetual_funding_quote_attos.is_some(),
        }
    }
}

pub(crate) struct Context<'a> {
    pub(crate) account_live: bool,
    pub(crate) activity_live: bool,
    pub(crate) pending: bool,
    pub(crate) portfolio_pending: bool,
    pub(crate) hedge: &'a Value,
    pub(crate) summary: &'a Value,
    pub(crate) snapshot: Option<&'a SnapshotEvidence>,
    pub(crate) limits: Option<&'a OperatorLimits>,
    pub(crate) limits_error: Option<&'static str>,
}

pub(crate) fn checks(context: Context<'_>) -> [Value; 4] {
    [
        fills(&context),
        operator(&context),
        margin(&context),
        costs(&context),
    ]
}

fn check(id: &str, label: &str, status: &str, detail: impl Into<String>) -> Value {
    json!({"id":id,"label":label,"status":status,"detail":detail.into()})
}

fn fills(context: &Context<'_>) -> Value {
    let row = |status, detail| check("fill_sync", "Fill reconciliation", status, detail);
    let Some(snapshot) = context.snapshot else {
        return row(
            "waiting",
            "Waiting for the first account and trade-history snapshot.",
        );
    };
    if !context.account_live || !context.activity_live {
        return row(
            "waiting",
            "Fresh account data and a live private activity connection are required.",
        );
    }
    if context.hedge["journal_status"] == "error" {
        return row(
            "blocked",
            "The hedge journal failed; fill accounting cannot be verified.",
        );
    }
    if context.pending || context.hedge["journal_status"] != "durable" {
        return row(
            "waiting",
            "Observed fills are waiting for a durable journal acknowledgment.",
        );
    }
    let shadow = &context.hedge["shadow_exit"];
    if !context.portfolio_pending
        && context.hedge["reconciled"] == true
        && shadow["history_reconciled"] == true
    {
        let mut result = row(
            "pass",
            "Native trade history is ordered by position-after transitions, matches current inventory, and reconciles to the venue's session fee counter. The result is durably recorded.",
        );
        result["evidence"] = json!({"history_status":snapshot.history,
            "basis":"native_position_after_and_session_fees",
            "through_wall_ns":shadow["reconciled_through_wall_ns"],
            "fill_count":shadow["reconciled_fill_count"],"observed_reconciled":true});
        return result;
    }
    let history = match snapshot.history {
        ThalexHistoryStatus::Exhausted => "All requested history pages were received",
        ThalexHistoryStatus::Truncated => "Trade history reached its collection limit",
        ThalexHistoryStatus::Unavailable => "Trade history is unavailable",
    };
    let inventory = if context.portfolio_pending {
        "a newer account snapshot is required after activity"
    } else if context.hedge["reconciled"] == true {
        "observed fills match the account position"
    } else if context.hedge["history_status"] == "awaiting_flat" {
        "an observed flat baseline is still required"
    } else {
        "observed fills have not reconciled to the account position"
    };
    let mut result = row(
        "waiting",
        &format!(
            "{history}; {inventory}. Waiting for native position-after transitions and session fees to reconcile to a fresh account snapshot."
        ),
    );
    result["evidence"] = json!({"history_status":snapshot.history,"history_rows":snapshot.history_rows,
        "observed_reconciled":context.hedge["reconciled"] == true && !context.portfolio_pending,
        "basis":"native_position_after_and_session_fees"});
    result
}

fn operator(context: &Context<'_>) -> Value {
    let row = |status, detail| check("operator_limits", "Operator limits", status, detail);
    if let Some(error) = context.limits_error {
        return row("blocked", error.to_owned());
    }
    let Some(limits) = context.limits else {
        return row("needs_config", "Set account capital, maximum loss and per-trade profit target in the dashboard environment file. A margin utilization cap of 0 disables the cap.".into());
    };
    let usd = |value: i64| value as f64 / 1_000_000.0;
    let cap = limits.max_utilization_bps.map_or_else(
        || "margin utilization cap disabled (0)".into(),
        |value| format!("margin utilization cap {:.2}%", value as f64 / 100.0),
    );
    let mut detail = format!(
        "Capital ${:.2}; max loss ${:.2} (equity floor ${:.2}); target ${:.2} per trade; {cap}.",
        usd(limits.capital_quote),
        usd(limits.max_loss_quote),
        usd(limits.capital_quote - limits.max_loss_quote),
        usd(limits.profit_target_quote)
    );
    let mut status = "pass";
    if !context.account_live {
        status = "waiting";
        detail.push_str(" Waiting for fresh equity to check the loss budget.");
    } else {
        let equity = quote_micros(&context.summary["margin_equity"], false);
        match equity {
            Some(equity) if equity <= limits.capital_quote - limits.max_loss_quote => {
                status = "blocked";
                detail.push_str(" Maximum account loss reached; do not add risk.");
            }
            Some(_) => {}
            None => {
                status = "waiting";
                detail.push_str(" Current account equity is unavailable.");
            }
        }
        if let Some(cap) = limits.max_utilization_bps {
            match quote_micros(&context.summary["required_margin"], true).zip(equity) {
                Some((required, equity)) if required >= 0 && equity > 0 => {
                    if i128::from(required) * 10_000 > i128::from(equity) * i128::from(cap) {
                        status = "blocked";
                        detail.push_str(" Current margin utilization exceeds the configured cap.");
                    }
                }
                _ if status != "blocked" => {
                    status = "waiting";
                    detail.push_str(" Current margin utilization is unavailable.");
                }
                _ => {}
            }
        }
        if let Some(sizing) = &limits.sizing {
            detail.push_str(&format!(
                " Start {:.3} BTC; {}x additions; max inventory {:.3} BTC.",
                sizing.initial_base as f64 / 1e9,
                sizing.multiplier,
                sizing.max_inventory_base as f64 / 1e9
            ));
            match atoms(&context.hedge["inventory"], 9).and_then(i64::checked_abs) {
                Some(inventory) if inventory > sizing.max_inventory_base => {
                    status = "blocked";
                    detail.push_str(" Inventory exceeds the configured cap.");
                }
                Some(inventory) if inventory == sizing.max_inventory_base => {
                    status = "blocked";
                    detail.push_str(" Inventory cap reached; no further additions.");
                }
                Some(_) => {}
                None if status != "blocked" => {
                    status = "waiting";
                    detail.push_str(" Current inventory is unavailable.");
                }
                None => {}
            }
        }
    }
    if context.account_live && context.portfolio_pending && status != "blocked" {
        status = "waiting";
        detail.push_str(" Waiting for an account snapshot after the latest portfolio activity.");
    }
    detail.push_str(
        " Monitoring only; automatic stop, entries and scaling triggers are not enabled.",
    );
    let mut result = row(status, detail);
    result["evidence"] = limits.view();
    result
}

fn margin(context: &Context<'_>) -> Value {
    let row = |status, detail| check("post_margin", "Post-trade margin", status, detail);
    if !context.account_live {
        return row("waiting", "Waiting for a fresh account snapshot.");
    }
    if context.hedge["inventory"]
        .as_f64()
        .is_some_and(|quantity| quantity >= 0.0)
    {
        return row(
            "not_applicable",
            "There is no short BTC perpetual position to buy back.",
        );
    }
    if context.portfolio_pending || context.pending {
        return row(
            "waiting",
            "Portfolio activity changed; waiting for a newer account snapshot.",
        );
    }
    let shadow = &context.hedge["shadow_exit"];
    let margin = &shadow["margin"];
    if shadow["stale"] == false && margin["status"] == "pass" {
        let available = quote_micros(&margin["post_available"], false);
        let required = quote_micros(&margin["post_required"], true);
        let equity = quote_micros(&margin["post_equity"], false);
        let candidate_matches = atoms(&margin["quantity"], 9)
            .zip(atoms(&context.hedge["inventory"], 9).and_then(i64::checked_neg))
            .is_some_and(|(candidate, inventory)| candidate > 0 && candidate == inventory);
        if candidate_matches
            && let (Some(available), Some(required), Some(equity)) = (available, required, equity)
        {
            let cap_breached = context
                .limits
                .and_then(|limits| limits.max_utilization_bps)
                .is_some_and(|cap| {
                    i128::from(required) * 10_000 > i128::from(equity) * i128::from(cap)
                });
            let blocked = available < 0 || equity <= 0 || cap_breached;
            let mut result = row(
                if blocked { "blocked" } else { "pass" },
                if blocked {
                    "The venue-based buyback margin bound breaches available margin or the configured utilization cap."
                } else {
                    "A fresh venue order-scenario query supplies a conservative margin bound for buying back the current short. Projected equity includes adverse execution and fee bounds; this is a bound, not an exact filled-margin value."
                },
            );
            result["evidence"] = margin.clone();
            return result;
        }
    }
    let current = ["required_margin", "available_margin", "margin_equity"]
        .iter()
        .all(|name| context.summary[*name].is_number());
    let mut result = row(
        "waiting",
        if current {
            "Current margin is available. Waiting for a fresh venue scenario bound to the current buyback quantity and limit price."
        } else {
            "Waiting for current margin and the venue buyback scenario."
        },
    );
    result["evidence"] =
        json!({"current_margin_available":current,"post_fill_margin_available":false});
    result
}

fn costs(context: &Context<'_>) -> Value {
    let row = |status, detail| check("close_cost", "Close costs and funding", status, detail);
    let Some(snapshot) = context.snapshot else {
        return row(
            "waiting",
            "Waiting for the first cost and funding observations.".into(),
        );
    };
    if !context.account_live
        || !context.activity_live
        || context.pending
        || context.portfolio_pending
    {
        return row(
            "waiting",
            "Fresh account, activity and durably acknowledged hedge evidence are required.".into(),
        );
    }
    if context.hedge["journal_status"] == "error" {
        return row(
            "blocked",
            "The hedge journal failed; episode costs cannot be verified.".into(),
        );
    }
    if context.hedge["state"] == "flat"
        && context.hedge["reconciled"] == true
        && context.hedge["journal_status"] == "durable"
        && atoms(&context.hedge["inventory"], 9) == Some(0)
    {
        return row(
            "not_applicable",
            "No open BTC perpetual hedge to close. Completed-trade costs are shown under Last closed hedge.".into(),
        );
    }
    let shadow = &context.hedge["shadow_exit"];
    let shadow_fresh = shadow["stale"] == false;
    let funding = shadow_fresh && shadow["funding"].is_number();
    let estimate = shadow_fresh && shadow["whole_close"].is_object();
    let fees = context.hedge["reconciled"] == true
        && context.hedge["journal_status"] == "durable"
        && context.hedge["fees"].is_number();
    let raw_funding = snapshot.realized_funding || snapshot.unrealized_funding;
    let funding_detail = if funding {
        "Episode funding is available."
    } else if snapshot.funding_reason == ExitEvidenceReason::PerpetualFundingReceiptsUncorrelated {
        "Funding counters come from separate account reads; their episode total is unverified."
    } else {
        "Episode funding needs a continuous flat baseline and correlated funding observations."
    };
    if fees && funding && estimate && shadow["fee_bound_verified"] == true {
        let mut result = row("pass", "Actual episode fees, funding from native fills and settlement receipts, and a fresh whole-close book sweep are available. Closing fees use the published tier ceiling or a higher observed/configured rate.".into());
        result["evidence"] = json!({"episode_fees_available":true,"episode_funding_available":true,
            "close_estimate_available":true,"close_fee_bound_verified":true,
            "funding":shadow["funding"],"whole_close":shadow["whole_close"]});
        return result;
    }
    let detail = format!(
        "{} of {} history rows have known fees; episode fees {}. Close estimate {}. {funding_detail} Waiting for reconciled episode costs and a fresh executable book sweep.",
        snapshot.fee_rows,
        snapshot.history_rows,
        if fees {
            "are recorded"
        } else {
            "are not reconciled"
        },
        if estimate {
            "is available for simulation"
        } else {
            "is unavailable"
        },
    );
    let status = if snapshot.fee_rows > 0 || fees || estimate || funding || raw_funding {
        "partial"
    } else {
        "unavailable"
    };
    let mut result = row(status, detail);
    result["evidence"] = json!({"history_rows_with_fees":snapshot.fee_rows,"episode_fees_available":fees,
        "close_estimate_available":estimate,"episode_funding_available":funding,
        "realized_funding_counter_available":snapshot.realized_funding,
        "unrealized_funding_counter_available":snapshot.unrealized_funding,
        "funding_reason":snapshot.funding_reason,"account_fee_schedule_verified":false});
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator_limits::SizingLimits;

    fn snapshot() -> SnapshotEvidence {
        SnapshotEvidence {
            history: ThalexHistoryStatus::Exhausted,
            history_rows: 2,
            fee_rows: 2,
            funding_reason: ExitEvidenceReason::PerpetualFundingReceiptsUncorrelated,
            realized_funding: true,
            unrealized_funding: true,
        }
    }

    fn limits() -> OperatorLimits {
        OperatorLimits {
            capital_quote: 1_200_000_000,
            max_loss_quote: 150_000_000,
            profit_target_quote: 250_000_000,
            max_utilization_bps: None,
            sizing: Some(SizingLimits {
                initial_base: 10_000_000,
                max_inventory_base: 200_000_000,
                multiplier: 2,
            }),
        }
    }

    fn context<'a>(
        hedge: &'a Value,
        summary: &'a Value,
        snapshot: &'a SnapshotEvidence,
        limits: Option<&'a OperatorLimits>,
    ) -> Context<'a> {
        Context {
            account_live: true,
            activity_live: true,
            pending: false,
            portfolio_pending: false,
            hedge,
            summary,
            snapshot: Some(snapshot),
            limits,
            limits_error: None,
        }
    }

    #[test]
    fn matching_inventory_and_exhausted_history_do_not_certify_missing_round_trips() {
        let snapshot = snapshot();
        let hedge = json!({"journal_status":"durable","reconciled":true});
        let summary = json!({});
        let result = fills(&context(&hedge, &summary, &snapshot, None));
        assert_eq!(result["status"], "waiting");
        assert_eq!(result["evidence"]["observed_reconciled"], true);
        assert_eq!(
            result["evidence"]["basis"],
            "native_position_after_and_session_fees"
        );
        let mut pending = context(&hedge, &summary, &snapshot, None);
        pending.pending = true;
        assert_eq!(fills(&pending)["status"], "waiting");
    }

    #[test]
    fn absent_and_invalid_budgets_are_distinct_from_a_data_wait() {
        let snapshot = snapshot();
        let value = json!({});
        let mut ctx = context(&value, &value, &snapshot, None);
        assert_eq!(operator(&ctx)["status"], "needs_config");
        ctx.limits_error = Some("Invalid operator budget");
        assert_eq!(operator(&ctx)["status"], "blocked");
    }

    #[test]
    fn all_four_checks_can_pass_and_new_evidence_invalidates_the_old_result() {
        let snapshot = snapshot();
        let limits = limits();
        let hedge = json!({"inventory":-0.02,"reconciled":true,"journal_status":"durable","fees":0.003,
            "shadow_exit":{"stale":false,"history_reconciled":true,"reconciled_through_wall_ns":100,
                "reconciled_fill_count":3,"funding":0.05,"fee_bound_verified":true,
                "whole_close":{"quantity":0.02,"fee":1.02},
                "margin":{"status":"pass","quantity":0.02,"post_required":140,"post_equity":1196.98,"post_available":1056.98}}});
        let summary = json!({"margin_equity":1200,"required_margin":100});
        let mut ctx = context(&hedge, &summary, &snapshot, Some(&limits));
        assert_eq!(fills(&ctx)["status"], "pass");
        assert_eq!(operator(&ctx)["status"], "pass");
        assert_eq!(margin(&ctx)["status"], "pass");
        assert_eq!(costs(&ctx)["status"], "pass");
        ctx.pending = true;
        assert_eq!(fills(&ctx)["status"], "waiting");
        assert_eq!(margin(&ctx)["status"], "waiting");
        assert_eq!(costs(&ctx)["status"], "waiting");
    }

    #[test]
    fn zero_cap_does_not_block_on_margin_and_loss_floor_is_inclusive() {
        let snapshot = snapshot();
        let limits = limits();
        let hedge = json!({"inventory":-0.01});
        for (equity, status) in [
            (1200.0, "pass"),
            (1050.000001, "pass"),
            (1050.0, "blocked"),
            (1049.0, "blocked"),
        ] {
            let summary = json!({"margin_equity":equity,"required_margin":null});
            assert_eq!(
                operator(&context(&hedge, &summary, &snapshot, Some(&limits)))["status"],
                status
            );
        }
    }

    #[test]
    fn nonzero_margin_cap_compares_exact_ratios_at_the_boundary() {
        let snapshot = snapshot();
        let mut limits = limits();
        limits.max_utilization_bps = Some(8025);
        let hedge = json!({"inventory":-0.01});
        for (required, status) in [(963.0, "pass"), (963.000001, "blocked")] {
            let summary = json!({"margin_equity":1200,"required_margin":required});
            assert_eq!(
                operator(&context(&hedge, &summary, &snapshot, Some(&limits)))["status"],
                status
            );
        }
        let missing = json!({"margin_equity":1200});
        assert_eq!(
            operator(&context(&hedge, &missing, &snapshot, Some(&limits)))["status"],
            "waiting"
        );
    }

    #[test]
    fn inventory_cap_blocks_additions_on_both_sides_and_unknown_inventory_waits() {
        let snapshot = snapshot();
        let limits = limits();
        let summary = json!({"margin_equity":1200});
        for (inventory, status) in [
            (0.199, "pass"),
            (-0.199, "pass"),
            (0.2, "blocked"),
            (-0.2, "blocked"),
            (-0.21, "blocked"),
        ] {
            let hedge = json!({"inventory":inventory});
            assert_eq!(
                operator(&context(&hedge, &summary, &snapshot, Some(&limits)))["status"],
                status
            );
        }
        assert_eq!(
            operator(&context(&json!({}), &summary, &snapshot, Some(&limits)))["status"],
            "waiting"
        );
    }

    #[test]
    fn stale_accounts_or_activity_cannot_leave_budget_and_costs_current() {
        let snapshot = snapshot();
        let limits = limits();
        let hedge =
            json!({"inventory":-0.01,"journal_status":"durable","reconciled":true,"fees":0});
        let summary = json!({"margin_equity":1200});
        let mut ctx = context(&hedge, &summary, &snapshot, Some(&limits));
        ctx.account_live = false;
        assert_eq!(operator(&ctx)["status"], "waiting");
        assert_eq!(costs(&ctx)["status"], "waiting");
        ctx.account_live = true;
        ctx.portfolio_pending = true;
        assert_eq!(operator(&ctx)["status"], "waiting");
        assert_eq!(margin(&ctx)["status"], "waiting");
        assert_eq!(costs(&ctx)["status"], "waiting");
    }

    #[test]
    fn current_margin_cannot_substitute_for_the_filled_candidate_projection() {
        let snapshot = snapshot();
        let hedge = json!({"inventory":-0.01});
        let summary = json!({"margin_equity":1200,"required_margin":800,"available_margin":400});
        let result = margin(&context(&hedge, &summary, &snapshot, None));
        assert_eq!(result["status"], "waiting");
        assert_eq!(result["evidence"]["current_margin_available"], true);
        assert_eq!(result["evidence"]["post_fill_margin_available"], false);
        assert_eq!(
            margin(&context(&json!({"inventory":0}), &summary, &snapshot, None))["status"],
            "not_applicable"
        );
    }

    #[test]
    fn observed_zero_fees_and_separate_funding_counters_remain_partial_evidence() {
        let snapshot = snapshot();
        let hedge = json!({"inventory":-0.01,"journal_status":"durable","reconciled":true,"fees":0,
            "shadow_exit":{"stale":false,"funding":null,"whole_close":{"fee":0.1}}});
        let summary = json!({});
        let result = costs(&context(&hedge, &summary, &snapshot, None));
        assert_eq!(result["status"], "partial");
        assert_eq!(result["evidence"]["episode_fees_available"], true);
        assert_eq!(result["evidence"]["close_estimate_available"], true);
        assert_eq!(result["evidence"]["episode_funding_available"], false);
        assert!(
            result["detail"]
                .as_str()
                .unwrap()
                .contains("separate account reads")
        );
        let mut stale = hedge.clone();
        stale["shadow_exit"]["stale"] = json!(true);
        stale["shadow_exit"]["funding"] = json!(0);
        let result = costs(&context(&stale, &summary, &snapshot, None));
        assert_eq!(result["evidence"]["close_estimate_available"], false);
        assert_eq!(result["evidence"]["episode_funding_available"], false);
    }

    #[test]
    fn reconciled_flat_hedge_does_not_require_active_episode_costs() {
        let snapshot = snapshot();
        let summary = json!({});
        let mut hedge = json!({"inventory":-0.01,"state":"observing","reconciled":true,
            "journal_status":"durable","fees":null,
            "shadow_exit":{"stale":false,"funding":null,"whole_close":null}});
        assert_eq!(
            costs(&context(&hedge, &summary, &snapshot, None))["status"],
            "partial"
        );

        hedge["inventory"] = json!(0);
        hedge["state"] = json!("flat");
        hedge["shadow_exit"]["status"] = json!("awaiting_episode");
        let result = costs(&context(&hedge, &summary, &snapshot, None));
        assert_eq!(result["status"], "not_applicable");
        assert!(
            result["detail"]
                .as_str()
                .unwrap()
                .contains("No open BTC perpetual hedge")
        );
        assert!(!result["detail"].as_str().unwrap().contains("Waiting"));
    }

    #[test]
    fn flat_inventory_cannot_bypass_missing_confirmation_or_feed_and_journal_faults() {
        let snapshot = snapshot();
        let summary = json!({});
        let flat = json!({"inventory":0,"state":"flat","reconciled":true,
            "journal_status":"durable","fees":null,
            "shadow_exit":{"stale":false,"status":"awaiting_episode","funding":null,"whole_close":null}});
        for (field, value) in [
            ("inventory", Value::Null),
            ("inventory", json!(0.000000001)),
            ("state", json!("awaiting_sync")),
            ("reconciled", json!(false)),
            ("journal_status", json!("starting")),
        ] {
            let mut unconfirmed = flat.clone();
            unconfirmed[field] = value;
            assert_ne!(
                costs(&context(&unconfirmed, &summary, &snapshot, None))["status"],
                "not_applicable",
                "{field}"
            );
        }
        for guard in ["account", "activity", "pending", "portfolio"] {
            let mut ctx = context(&flat, &summary, &snapshot, None);
            match guard {
                "account" => ctx.account_live = false,
                "activity" => ctx.activity_live = false,
                "pending" => ctx.pending = true,
                _ => ctx.portfolio_pending = true,
            }
            assert_eq!(costs(&ctx)["status"], "waiting", "{guard}");
        }
        let mut failed = flat;
        failed["journal_status"] = json!("error");
        assert_eq!(
            costs(&context(&failed, &summary, &snapshot, None))["status"],
            "blocked"
        );
    }

    #[test]
    fn snapshot_collection_preserves_zero_fees_and_does_not_guess_unknown_fees() {
        let mut snapshot = crate::dashboard_state::demo_snapshot();
        snapshot.recent_trades.rows =
            vec![json!({"fee":0}), json!({"fee":null}), json!({"fee":-0.1})];
        snapshot.recent_trades.status = ThalexHistoryStatus::Truncated;
        let evidence = SnapshotEvidence::from_snapshot(&snapshot);
        assert_eq!(evidence.fee_rows, 2);
        assert_eq!(evidence.history, ThalexHistoryStatus::Truncated);
        assert_eq!(evidence.history_rows, 3);
    }

    #[test]
    fn journal_failure_blocks_accounting_instead_of_reporting_partial_costs() {
        let snapshot = snapshot();
        let hedge = json!({"journal_status":"error","fees":0});
        let summary = json!({});
        let ctx = context(&hedge, &summary, &snapshot, None);
        assert_eq!(fills(&ctx)["status"], "blocked");
        assert_eq!(costs(&ctx)["status"], "blocked");
    }
}
