//! Shared account/fill-to-profit shadow pipeline. No order submission path.

use crate::Result;
use hedger_core::hedge_ledger::{HedgeFill, HedgeLedger, HedgeLedgerSnapshot};
use hedger_core::hedge_policy::{BASE_ATOMS_PER_UNIT, QUOTE_ATOMS_PER_UNIT};
use hedger_core::hedge_profit::{ProfitConfig, ProfitTracker};
use hedger_core::portfolio::{AccountObservation, ApplyOutcome, Portfolio, PositionKind};
use hedger_core::profit_exit_risk::{ExitRiskEvidence, ExitRiskLimits, ExitRiskMargin, assess};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AccountLedgerRow {
    pub(crate) now_ns: u64,
    pub(crate) account: AccountObservation,
    pub(crate) snapshot: HedgeLedgerSnapshot,
    pub(crate) fills: Vec<HedgeFill>,
}

pub(crate) struct AccountProfit {
    config: ProfitConfig,
    limits: Option<ExitRiskLimits>,
    ledger: HedgeLedger,
    tracker: ProfitTracker,
    portfolio: Portfolio,
}

impl AccountProfit {
    pub(crate) fn new(config: ProfitConfig, limits: Option<ExitRiskLimits>) -> Result<Self> {
        if limits
            .as_ref()
            .is_some_and(|limits| limits.scope != config.scope)
        {
            return Err("profit configuration and risk limits must share a scope".into());
        }
        if let Some(limits) = &limits {
            limits.validate()?;
        }
        Ok(Self {
            ledger: HedgeLedger::new(config.scope.clone()),
            tracker: ProfitTracker::new(config.clone())?,
            portfolio: Portfolio::default(),
            config,
            limits,
        })
    }

    pub(crate) fn observe(&mut self, row: &AccountLedgerRow) -> Result<Value> {
        if row.account.account != self.config.scope.account
            || row.snapshot.scope != self.config.scope
            || row.account.provenance != row.snapshot.provenance
        {
            return Err("account and hedge evidence scopes or revisions do not match".into());
        }
        let account_applied = self.portfolio.apply(row.account.clone())? == ApplyOutcome::Applied;
        let incomplete;
        let snapshot = if account_applied {
            &row.snapshot
        } else {
            incomplete = HedgeLedgerSnapshot {
                account_complete: false,
                ..row.snapshot.clone()
            };
            &incomplete
        };
        let ledger = self.ledger.reconcile(snapshot, &row.fills);
        let (observer, observer_error) = match self.tracker.observe(&ledger.observation, row.now_ns)
        {
            Ok(update) => (Some(update), None),
            Err(error) => (None, Some(error.to_string())),
        };
        let max_age = self
            .limits
            .as_ref()
            .map_or(self.config.max_age_ns, |limits| {
                limits.max_age_ns.min(self.config.max_age_ns)
            });
        let account = self
            .portfolio
            .account(&self.config.scope.account, row.now_ns, max_age);
        let evidence = account.as_ref().map(|view| {
            let greeks = view.greeks(underlying(&self.config.scope.market));
            let metrics = view
                .fresh_metrics()
                .filter(|metrics| metrics.currency == self.config.scope.quote_currency);
            let received_ns = view
                .position_provenance
                .values()
                .map(|value| value.received_ns)
                .chain(view.metrics_provenance.map(|value| value.received_ns))
                .chain(view.provenance.map(|value| value.received_ns))
                .min()
                .unwrap_or(0);
            ExitRiskEvidence {
                scope: self.config.scope.clone(),
                received_ns,
                source_version: row.snapshot.version,
                position_base: row.snapshot.position_base,
                net_delta: greeks.delta,
                gamma: greeks.gamma,
                current_margin: ExitRiskMargin {
                    required_margin_quote: metrics
                        .and_then(|metrics| quote_atoms(metrics.required_margin, true)),
                    margin_equity_quote: metrics
                        .and_then(|metrics| quote_atoms(metrics.margin_equity, false)),
                    available_margin_quote: metrics
                        .and_then(|metrics| quote_atoms(metrics.available_margin, false)),
                },
                projected_margin: None,
            }
        });
        let candidate = observer
            .as_ref()
            .and_then(|update| update.proposal.as_ref());
        let target = observer
            .as_ref()
            .and_then(|update| update.active.as_ref())
            .and_then(|episode| episode.target_quote());
        let position_matches = account_applied
            && account.as_ref().is_some_and(|view| {
                let position = view.positions.get(&self.config.scope.market);
                match position {
                    Some(position) if position.kind == PositionKind::Perpetual => {
                        let expected =
                            row.snapshot.position_base as f64 / BASE_ATOMS_PER_UNIT as f64;
                        (position.quantity - expected).abs() < 0.5 / BASE_ATOMS_PER_UNIT as f64
                    }
                    None => row.snapshot.position_base == 0,
                    _ => false,
                }
            });
        let evidence = if position_matches { evidence } else { None };
        let risk = candidate.map(|proposal| {
            assess(
                proposal,
                self.limits.as_ref(),
                evidence.as_ref(),
                row.now_ns,
            )
        });
        Ok(json!({
            "mode": "shadow_only",
            "input": row,
            "ledger": ledger,
            "observer": observer,
            "observer_error": observer_error,
            "target_quote": target,
            "account": account,
            "account_position_matches": position_matches,
            "risk": risk,
            "orders_enabled": false,
        }))
    }
}

fn underlying(market: &str) -> &str {
    market.split('-').next().unwrap_or("")
}

fn quote_atoms(value: Option<f64>, ceiling: bool) -> Option<i64> {
    let value = value? * QUOTE_ATOMS_PER_UNIT as f64;
    if !value.is_finite() || value < i64::MIN as f64 || value >= i64::MAX as f64 {
        return None;
    }
    // Measurements are diagnostic; conservative margin projections must arrive
    // independently in exact native units before an exit can pass the risk gate.
    Some(if ceiling { value.ceil() } else { value.floor() } as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pipeline(with_limits: bool) -> AccountProfit {
        let config =
            serde_json::from_str(include_str!("../../fixtures/profit-assist/v2/config.json"))
                .unwrap();
        let limits = with_limits.then(|| {
            serde_json::from_str(include_str!(
                "../../fixtures/profit-assist/v2/risk-limits.json"
            ))
            .unwrap()
        });
        AccountProfit::new(config, limits).unwrap()
    }

    fn rows() -> Vec<AccountLedgerRow> {
        include_str!("../../fixtures/profit-assist/v2/account-ledger.ndjson")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn reconciled_fills_preserve_episode_profit_and_propose_once() {
        let mut pipeline = pipeline(false);
        let output: Vec<_> = rows()
            .iter()
            .map(|row| pipeline.observe(row).unwrap())
            .collect();
        let proposals: Vec<_> = output
            .iter()
            .enumerate()
            .filter(|(_, row)| !row["observer"]["proposal"].is_null())
            .map(|(index, _)| index + 1)
            .collect();
        assert_eq!(proposals, [4]);
        assert_eq!(output[3]["target_quote"], 45_000_000);
        assert_eq!(output[3]["risk"]["reason"], "missing_limits");
        assert_eq!(
            output[4]["ledger"]["observation"]["pnl"]["realized_quote"],
            4_500_000
        );
        assert_eq!(
            output[4]["ledger"]["observation"]["pnl"]["unrealized_quote"],
            40_500_000
        );
        assert_eq!(
            output[5]["observer"]["active"]["worst_pnl_quote"],
            -45_000_000
        );
        assert_eq!(
            output[6]["observer"]["archived"]["marked_pnl_quote"],
            52_500_000
        );
        assert!(output.iter().all(|row| row["orders_enabled"] == false));
    }

    #[test]
    fn greek_diagnostics_do_not_substitute_for_post_exit_margin_evidence() {
        let mut pipeline = pipeline(true);
        let output: Vec<_> = rows()
            .iter()
            .map(|row| pipeline.observe(row).unwrap())
            .collect();
        let risk = &output[3]["risk"];
        assert_eq!(risk["status"], "unavailable");
        assert_eq!(risk["reason"], "projected_margin");
        assert!((risk["post_exit_net_delta"].as_f64().unwrap() - 0.41).abs() < 1e-12);
        assert!((risk["up_stress_net_delta"].as_f64().unwrap() - 0.46).abs() < 1e-12);
        assert_eq!(risk["current_margin_utilization_bps"], 2000);
    }

    #[test]
    fn incomplete_fill_history_never_becomes_a_profit_opportunity() {
        let mut pipeline = pipeline(true);
        let mut rows = rows();
        rows[1].snapshot.fills_complete = false;
        let output: Vec<_> = rows
            .iter()
            .map(|row| pipeline.observe(row).unwrap())
            .collect();
        assert_eq!(output[1]["ledger"]["waiting"], "incomplete_fills");
        assert!(
            output
                .iter()
                .all(|row| row["observer"]["proposal"].is_null())
        );
    }

    #[test]
    fn explicit_account_break_blocks_a_scope_matched_ledger_crossing() {
        use hedger_core::portfolio::AccountPayload;
        let mut pipeline = pipeline(true);
        let mut rows = rows();
        rows[3].account.payload = AccountPayload::Break;
        let output: Vec<_> = rows
            .iter()
            .map(|row| pipeline.observe(row).unwrap())
            .collect();
        assert_eq!(output[3]["account"]["status"], "awaiting_snapshot");
        assert_eq!(output[3]["ledger"]["waiting"], "incomplete_account");
        assert_eq!(output[3]["account_position_matches"], false);
        assert!(
            output
                .iter()
                .all(|row| row["observer"]["proposal"].is_null())
        );
    }

    #[test]
    fn portfolio_position_disagreement_withholds_risk_evidence() {
        use hedger_core::portfolio::AccountPayload;
        let mut pipeline = pipeline(true);
        let mut rows = rows();
        if let AccountPayload::Snapshot { positions, .. } = &mut rows[3].account.payload {
            positions
                .iter_mut()
                .find(|position| position.kind == PositionKind::Perpetual)
                .unwrap()
                .quantity = -0.09;
        }
        let output: Vec<_> = rows
            .iter()
            .map(|row| pipeline.observe(row).unwrap())
            .collect();
        assert_eq!(output[3]["account_position_matches"], false);
        assert_eq!(output[3]["risk"]["status"], "unavailable");
    }
}
