//! Journalable snapshot evidence and observed-only shadow advisor presentation.

use hedger_core::hedge_episode::{EpisodeStatus, ObservedEpisode};
use hedger_core::hedge_policy::{BASE_ATOMS_PER_UNIT, QUOTE_ATOMS_PER_UNIT};
use hedger_core::hedge_profit::ProfitScope;
use hedger_core::portfolio::{Portfolio, PositionKind};
use hedger_core::shadow_exit::{
    AskLevel, CloseEstimate, ShadowAdvisor, ShadowAssessment, ShadowEvidence,
};
use hedger_core::technical_exit::{ExitKind, TechnicalContext};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::thalex_account::ThalexSnapshot;
use crate::thalex_exit_evidence::{
    self, ExitEvidence, ExitEvidenceReason, ExitFundingEvidence, quote_micros,
};
use crate::thalex_profit::atoms;

const FRESH_NS: u64 = 15_000_000_000;
const SHADOW_CLIP_BASE: i64 = 10_000_000;
const MAX_SLIPPAGE_BPS: u32 = 22;
const ATTOS_PER_MICRO: i128 = 1_000_000_000_000;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ShadowConfig {
    /// Explicit operator assumption for simulation; never an account-rate certificate.
    pub(crate) taker_fee_ppb: Option<i64>,
}

pub(crate) fn parse_fee_bps(value: &str) -> Result<i64, &'static str> {
    atoms(&Value::String(value.into()), 5)
        .filter(|value| (0..=1_000_000_000).contains(value))
        .ok_or("--shadow-taker-fee-bps requires an exact nonnegative rate up to 10000 bps")
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ShadowRecord {
    pub(crate) evidence: ExitEvidence,
    pub(crate) mark_price_quote: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) mark_time_ms: Option<u64>,
    pub(crate) mark_age_ns: Option<u64>,
    pub(crate) net_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) net_gamma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) technical: Option<TechnicalContext>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) net_delta_valid_for_ns: Option<u64>,
    pub(crate) required_margin_quote: Option<i64>,
    pub(crate) available_margin_quote: Option<i64>,
    pub(crate) margin_equity_quote: Option<i64>,
    pub(crate) taker_fee_ppb: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) session_fees_quote: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) average_entry_price_quote: Option<i64>,
    pub(crate) account_wall_ns: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reconciled_through_wall_ns: Option<u64>,
    #[serde(default)]
    pub(crate) reconciled_fill_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) episode_funding_quote: Option<i64>,
    #[serde(default)]
    pub(crate) fee_bound_verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) post_margin: Option<crate::thalex_margin::MarginProjection>,
}

impl ShadowRecord {
    pub(crate) fn from_snapshot(snapshot: &ThalexSnapshot, config: ShadowConfig) -> Self {
        let reconciliation = crate::thalex_reconcile::reconcile(snapshot).ok();
        // Published Delta 1 tier-1 ceiling, inclusive of clearing. Higher
        // observed or explicitly configured rates make the bound stricter.
        // https://thalex.com/trading-information/fees (verified 2026-12-09).
        let taker_fee_ppb = snapshot
            .recent_trades
            .rows
            .iter()
            .filter(|row| row["maker_taker"] == "taker")
            .filter_map(|row| atoms(&row["fee_rate"], 9))
            .chain(config.taker_fee_ppb)
            .chain([500_000])
            .max();
        let mut portfolio = Portfolio::default();
        let net_delta = portfolio
            .apply(snapshot.observation.clone())
            .ok()
            .and_then(|_| {
                portfolio
                    .account(
                        &snapshot.observation.account,
                        snapshot.completed_received_ns,
                        FRESH_NS,
                    )
                    .and_then(|view| {
                        let greeks = view.greeks("BTC");
                        let delta = greeks.delta?;
                        let valid_for_ns = view
                            .positions
                            .iter()
                            .filter(|(_, position)| {
                                position.kind == PositionKind::Option
                                    && position.underlying.as_deref() == Some("BTC")
                            })
                            .try_fold(FRESH_NS, |remaining, (instrument, _)| {
                                let mark = snapshot.option_marks.get(instrument)?;
                                let valid_for_ns = FRESH_NS.checked_sub(mark.source_age_ns?)?;
                                mark.fresh.then_some(remaining.min(valid_for_ns))
                            })?;
                        (valid_for_ns > 0).then_some((delta, valid_for_ns, greeks.gamma))
                    })
            });
        Self {
            evidence: thalex_exit_evidence::normalize_snapshot(snapshot),
            mark_price_quote: snapshot.perp_ticker.as_ref().and_then(|ticker| {
                ticker
                    .mark
                    .as_ref()
                    .filter(|mark| mark.fresh)
                    .and_then(|_| quote_micros(&ticker.value["mark_price"], true))
            }),
            mark_time_ms: snapshot
                .perp_ticker
                .as_ref()
                .and_then(|ticker| ticker.mark.as_ref())
                .filter(|mark| mark.fresh)
                .and_then(|mark| mark.source_ns)
                .map(|time| time / 1_000_000),
            mark_age_ns: snapshot
                .perp_ticker
                .as_ref()
                .and_then(|ticker| ticker.mark.as_ref())
                .and_then(|mark| mark.source_age_ns),
            net_delta: net_delta.map(|(delta, _, _)| delta),
            net_gamma: net_delta.and_then(|(_, _, gamma)| gamma),
            technical: None,
            net_delta_valid_for_ns: net_delta.map(|(_, valid_for_ns, _)| valid_for_ns),
            // Margin is conservatively quantized for diagnostic display only.
            // Values beyond the quote quantum remain unavailable rather than guessed.
            required_margin_quote: quote_micros(&snapshot.raw_account["required_margin"], true),
            available_margin_quote: quote_micros(&snapshot.raw_account["remaining_margin"], false),
            margin_equity_quote: quote_micros(&snapshot.raw_account["margin"], false),
            taker_fee_ppb,
            session_fees_quote: snapshot
                .perp_position
                .as_ref()
                .and_then(|row| quote_micros(&row["session_fees"], true)),
            average_entry_price_quote: snapshot
                .perp_position
                .as_ref()
                .and_then(|row| quote_micros(&row["average_price"], true)),
            account_wall_ns: snapshot.account_received_wall_ns,
            reconciled_through_wall_ns: reconciliation.as_ref().map(|proof| proof.through_wall_ns),
            reconciled_fill_count: reconciliation.as_ref().map_or(0, |proof| proof.fill_count),
            episode_funding_quote: reconciliation
                .as_ref()
                .and_then(|proof| proof.funding_quote),
            fee_bound_verified: true,
            post_margin: taker_fee_ppb
                .and_then(|rate| crate::thalex_margin::project(snapshot, rate)),
        }
    }
}

#[derive(Clone, Copy)]
struct FundingBaseline {
    session_start_ns: u64,
    wall_ns: u64,
    total_attos: i128,
}

/// Estimated full-short best asks in Thalex USD. Never consumed by execution.
#[derive(Clone, Copy, Serialize)]
pub(crate) struct ExitLevels {
    #[serde(serialize_with = "serialize_episode")]
    episode: u64,
    observed_ms: u64,
    valid_until_ms: u64,
    net_be: f64,
    recovery: Option<f64>,
    target_usd: Option<f64>,
}

fn serialize_episode<S: serde::Serializer>(id: &u64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(id)
}

fn freshness(record: &ShadowRecord, assessment: &ShadowAssessment) -> u64 {
    let account_age = assessment
        .as_of_wall_ns
        .saturating_sub(record.account_wall_ns);
    let fresh_ns = FRESH_NS
        .saturating_sub(account_age)
        .min(FRESH_NS.saturating_sub(assessment.book_age_ns.unwrap_or(0)))
        .min(FRESH_NS.saturating_sub(record.mark_age_ns.unwrap_or(FRESH_NS)))
        .min(record.net_delta_valid_for_ns.unwrap_or(FRESH_NS));
    record
        .evidence
        .funding
        .portfolio_received_wall_ns
        .map_or(fresh_ns, |wall| {
            fresh_ns.min(FRESH_NS.saturating_sub(assessment.as_of_wall_ns.saturating_sub(wall)))
        })
}

pub(crate) struct ShadowState {
    advisor: ShadowAdvisor,
    baseline: Option<FundingBaseline>,
    record: Option<ShadowRecord>,
    assessment: Option<ShadowAssessment>,
    revision: u64,
    funding_reason: &'static str,
}

impl Default for ShadowState {
    fn default() -> Self {
        Self {
            advisor: ShadowAdvisor::new(SHADOW_CLIP_BASE, MAX_SLIPPAGE_BPS),
            baseline: None,
            record: None,
            assessment: None,
            revision: 0,
            funding_reason: "Waiting for an observed flat funding baseline.",
        }
    }
}

impl ShadowState {
    pub(crate) fn gap(&mut self) {
        self.baseline = None;
        self.record = None;
        self.assessment = None;
        self.funding_reason = "Funding continuity lost; a new observed flat baseline is required.";
    }

    pub(crate) fn update(
        &mut self,
        episode: &ObservedEpisode,
        scope: &ProfitScope,
        record: Option<&ShadowRecord>,
    ) {
        if let Some(record) = record {
            self.record = Some(record.clone());
        }
        let Some(record) = &self.record else { return };
        let view = episode.view();
        let current = (view.observed_source_wall_ns == Some(record.account_wall_ns))
            .then(|| funding_total(&record.evidence.funding))
            .flatten();
        if view.status == EpisodeStatus::Flat && view.active.is_none() && view.reconciled {
            self.baseline = current
                .filter(|_| record.evidence.funding.position_base_nanos == Some(0))
                .map(|(session_start_ns, wall_ns, total_attos)| FundingBaseline {
                    session_start_ns,
                    wall_ns,
                    total_attos,
                });
        }
        let funding = (view.reconciled
            && view.observed_source_wall_ns == record.reconciled_through_wall_ns)
            .then_some(record.episode_funding_quote)
            .flatten()
            .or_else(|| {
                self.baseline
                    .zip(current)
                    .and_then(|(baseline, (session, wall, total))| {
                        let same_position = record.evidence.funding.position_base_nanos
                            == view.observed_position_base;
                        let start_precedes_episode = view
                            .active
                            .as_ref()
                            .is_none_or(|active| baseline.wall_ns < active.id);
                        (session == baseline.session_start_ns
                            && wall >= baseline.wall_ns
                            && same_position
                            && start_precedes_episode)
                            .then(|| total.checked_sub(baseline.total_attos))
                            .flatten()
                            .and_then(|delta| i64::try_from(delta.div_euclid(ATTOS_PER_MICRO)).ok())
                    })
            });
        self.funding_reason = if funding.is_some() && record.episode_funding_quote.is_some() {
            "Episode funding from native fills, settlement receipts and atomic current accrual."
        } else if funding.is_some() {
            "Observed BTC perpetual funding delta since flat in the current 08:00 UTC session."
        } else if record.evidence.funding.reason
            == ExitEvidenceReason::PerpetualFundingReceiptsUncorrelated
        {
            "Separate account reads supplied the funding components; a same-observation total is unavailable."
        } else {
            "Episode funding is not attributable across the required baseline, positions and funding session."
        };
        let book = record.evidence.book.as_ref().ok();
        let instrument = record.evidence.instrument.as_ref().ok();
        let as_of = record
            .evidence
            .as_of_wall_ns
            .unwrap_or(record.account_wall_ns);
        let evidence = ShadowEvidence {
            scope: scope.clone(),
            as_of_wall_ns: as_of,
            book_source_wall_ns: book.map(|book| book.source_wall_ns),
            book_age_ns: book.map(|book| book.age_ns),
            book_fresh: book.is_some_and(|book| book.age_ns <= FRESH_NS),
            best_bid_price_quote: book.map(|book| book.best_bid_quote_micros),
            asks: book.map_or_else(Vec::new, |book| {
                book.asks
                    .iter()
                    .map(|level| AskLevel {
                        price_quote: level.price_quote_micros,
                        quantity_base: level.quantity_base_nanos,
                    })
                    .collect()
            }),
            mark_price_quote: record.mark_price_quote,
            taker_fee_ppb: record.taker_fee_ppb,
            // This is sufficient only for an observed simulation under a named
            // operator assumption; execution retains a separate explicit blocker.
            fee_verified: record.taker_fee_ppb.is_some(),
            fee_basis_price_quote: record.evidence.fee_basis_price_quote,
            minimum_fee_quote: Some(record.evidence.fee_minimum_quote_micros),
            fee_quantum_quote: Some(record.evidence.fee_quantum_quote_micros),
            lot_step_base: instrument.map(|instrument| instrument.lot_base_nanos),
            min_order_base: instrument.map(|instrument| instrument.min_base_nanos),
            funding_quote: funding,
            funding_verified: funding.is_some(),
            current_net_delta: record
                .net_delta_valid_for_ns
                .filter(|&valid_for_ns| valid_for_ns > 0)
                .and(record.net_delta),
            current_required_margin_quote: record.required_margin_quote,
            current_available_margin_quote: record.available_margin_quote,
            current_margin_equity_quote: record.margin_equity_quote,
            projected_required_margin_quote: record
                .post_margin
                .as_ref()
                .map(|margin| margin.required_quote),
            projected_available_margin_quote: record
                .post_margin
                .as_ref()
                .map(|margin| margin.available_quote),
            projected_margin_equity_quote: record
                .post_margin
                .as_ref()
                .map(|margin| margin.equity_quote),
        };
        self.revision = self.revision.saturating_add(1);
        self.assessment = Some(self.advisor.observe_with_market(
            episode,
            &evidence,
            self.revision,
            record.technical.as_ref(),
            record.net_gamma,
        ));
    }

    pub(crate) fn assessment(&self) -> Option<&ShadowAssessment> {
        self.assessment.as_ref()
    }

    pub(crate) fn exit_levels(&self) -> Option<ExitLevels> {
        let record = self.record.as_ref()?;
        let assessment = self.assessment.as_ref()?;
        let tick = record.evidence.instrument.as_ref().ok()?.tick_quote_micros;
        let ttl = freshness(record, assessment);
        if ttl < 1_000_000 {
            return None;
        }
        let usd = |amount: i64| amount as f64 / QUOTE_ATOMS_PER_UNIT as f64;
        let price = |target| assessment.cover_ask_for_net(tick, target).map(usd);
        Some(ExitLevels {
            episode: assessment.episode_id?,
            observed_ms: assessment.as_of_wall_ns.div_ceil(1_000_000),
            valid_until_ms: assessment.as_of_wall_ns.checked_add(ttl)? / 1_000_000,
            net_be: price(0)?,
            recovery: assessment.recovery_target_quote.and_then(price),
            target_usd: assessment.recovery_target_quote.map(usd),
        })
    }

    pub(crate) fn view(&self) -> Value {
        let (Some(record), Some(assessment)) = (&self.record, &self.assessment) else {
            return unavailable("Waiting for fresh, durably recorded shadow cost evidence.");
        };
        let quote =
            |value: Option<i64>| value.map(|value| value as f64 / QUOTE_ATOMS_PER_UNIT as f64);
        let base = |value: i64| value as f64 / BASE_ATOMS_PER_UNIT as f64;
        let close = |estimate: CloseEstimate| {
            json!({
                "quantity":base(estimate.quantity_base),"buy_cost":quote(Some(estimate.notional_quote)),
                "fee":quote(estimate.taker_fee_quote),"average_price":quote(Some(estimate.average_price_quote)),
                "impact_bps":estimate.worst_impact_bps,
                "incremental_pnl":quote(estimate.pnl_after_taker_fee_quote),
                "remaining_inventory":-base(estimate.remaining_short_base),
                "post_net_delta":estimate.post_cover_net_delta,
            })
        };
        let proposal = assessment.proposal.as_ref().map(|proposal| json!({
            "id":format!("{}:{}",proposal.episode_id,proposal.revision),
            "quantity":base(proposal.quantity_base),"side":"buy","reduce_only":true,
            "kind":proposal.kind,
            "reason":match proposal.kind {
                ExitKind::Recovery => "Recovery · Net marked P&L recovered the observed loss. The simulated clip is profitable after fees.",
                ExitKind::GammaScalp => "Gamma scalp · Fast downside move reclaimed a level. The simulated clip is profitable after fees.",
                ExitKind::Defensive => "Defensive · Bullish break held above a level. Simulate covering half at a loss to restore upside exposure.",
            },
        }));
        let mut fresh_ns = freshness(record, assessment);
        if (assessment.rehedge.is_some()
            || assessment
                .proposal
                .is_some_and(|p| p.kind != ExitKind::Recovery))
            && let Some(market) = &record.technical
        {
            let until_ms = market.trade_ms.min(market.received_ms).saturating_add(5000);
            fresh_ns = fresh_ns.min(
                until_ms
                    .saturating_mul(1_000_000)
                    .saturating_sub(assessment.as_of_wall_ns),
            );
        }
        let mut reasons = labels(&assessment.reasons);
        let book = record.evidence.book.as_ref().ok();
        let displayed = book.and_then(|b| b.displayed_ask_nanos).map(base);
        let outright = book.and_then(|b| b.outright_ask_nanos()).map(base);
        if assessment.funding_quote.is_none() && assessment.episode_id.is_some() {
            reasons.push(self.funding_reason.into());
        }
        if record.taker_fee_ppb.is_none() {
            reasons.push("Configure an explicit taker fee assumption for shadow estimates.".into());
        }
        // Matching history and counters reconciles the observations; it does not
        // certify that the venue's delayed history database omitted no executions.
        let mut execution_blockers = vec!["fill history uncertified".to_owned()];
        execution_blockers.push("operator limits unverified".into());
        if record.post_margin.is_none() {
            execution_blockers.push("post trade margin unverified".into());
        }
        execution_blockers.push("Automatic trading is disabled.".into());
        if !record.fee_bound_verified {
            execution_blockers.push(
                "Account fee schedule is not verified; configured fees are simulation assumptions."
                    .into(),
            );
        }
        let margin_view = json!({"required":quote(assessment.current_required_margin_quote),"available":quote(assessment.current_available_margin_quote),
                "equity":quote(assessment.current_margin_equity_quote),
                "post_required":quote(record.post_margin.as_ref().map(|margin| margin.required_quote)),
                "post_available":quote(record.post_margin.as_ref().map(|margin| margin.available_quote)),
                "post_equity":quote(record.post_margin.as_ref().map(|margin| margin.equity_quote)),
                "quantity":record.post_margin.as_ref().map(|margin| base(margin.quantity_base)),
                "limit_price":quote(record.post_margin.as_ref().map(|margin| margin.limit_price_quote)),
                "basis":"conservative_venue_buyback_bound",
                "status":if record.post_margin.is_some() { "pass" } else { "waiting" }});
        json!({
            "exit_levels":self.exit_levels(),
            "rehedge":assessment.rehedge,
            "technical":record.technical,"net_gamma":record.net_gamma,
            "displayed_ask_btc":displayed,"outright_ask_btc":outright,
            "insufficient_whole_depth":assessment.insufficient_whole_depth,
            "status":assessment.status,"reasons":reasons,"execution_blockers":execution_blockers,
            "shadow_only":true,"orders_enabled":false,"basis":"observed_only","stale":false,
            "clip_quantity":base(assessment.clip_base),"max_slippage_bps":assessment.max_slippage_bps,
            "net_pnl":quote(assessment.net_pnl_quote),"net_liquidation_pnl":quote(assessment.net_liquidation_quote),
            "recovery_target":quote(assessment.recovery_target_quote),"provisional_recovery":quote(assessment.provisional_recovery_quote),
            "funding":quote(assessment.funding_quote),"funding_source":self.funding_reason,
            "realised_funding": record.evidence.funding.realised_perpetual_funding_quote_attos.map(|value| value as f64 / 1e18),
            "unrealised_funding": record.evidence.funding.unrealised_perpetual_funding_quote_attos.map(|value| value as f64 / 1e18),
            "session_fees":quote(record.session_fees_quote),
            "average_entry_price":quote(record.average_entry_price_quote),
            "fee_rate_bps":record.taker_fee_ppb.map(|rate| rate as f64 / 100_000.0),
            "fee_bound_verified":record.fee_bound_verified,
            "fee_source":if record.fee_bound_verified { "Published Delta 1 fee ceiling, raised to any higher observed or configured rate." } else if record.taker_fee_ppb.is_some() { "Operator-configured shadow estimate. Account fee schedule unverified." } else { "Account taker fee not configured." },
            "history_reconciled":record.reconciled_through_wall_ns == Some(record.account_wall_ns),
            "fill_completeness_certified":false,
            "reconciled_through_wall_ns":record.reconciled_through_wall_ns,
            "reconciled_fill_count":record.reconciled_fill_count,
            "whole_quantity":record.evidence.funding.position_base_nanos.and_then(i64::checked_neg).filter(|&quantity| quantity > 0).map(base),
            "whole_close":assessment.whole_close.map(close),"clip":assessment.clip.map(close),
            "proposal":proposal,"as_of_wall_ns":assessment.as_of_wall_ns,"fresh_for_ms":fresh_ns/1_000_000,
            "margin":margin_view,
        })
    }
}

fn funding_total(funding: &ExitFundingEvidence) -> Option<(u64, u64, i128)> {
    if !funding.same_observation {
        return None;
    }
    let portfolio_wall = match funding.portfolio_received_wall_ns {
        Some(wall) => wall,
        None if funding.reason == ExitEvidenceReason::FlatFundingBaseline
            && funding.position_base_nanos == Some(0)
            && funding.unrealised_perpetual_funding_quote_attos == Some(0) =>
        {
            funding.account_received_wall_ns
        }
        None => return None,
    };
    Some((
        funding.session_start_wall_ns?,
        funding.account_received_wall_ns.max(portfolio_wall),
        funding
            .realised_perpetual_funding_quote_attos?
            .checked_add(funding.unrealised_perpetual_funding_quote_attos?)?,
    ))
}

fn labels(value: &impl Serialize) -> Vec<String> {
    serde_json::to_value(value)
        .ok()
        .and_then(|value| value.as_array().cloned())
        .map_or_else(Vec::new, |rows| {
            rows.iter()
                .filter_map(Value::as_str)
                .map(|text| match text {
                    "insufficient_clip_depth" => {
                        "Outright ask depth cannot cover the clip. Implied size is excluded.".into()
                    }
                    _ => text.replace('_', " "),
                })
                .collect()
        })
}

pub(crate) fn unavailable(reason: &str) -> Value {
    json!({"status":"blocked","reasons":[reason],"execution_blockers":["Fill history is uncertified.","Operator execution limits are unverified.","Post-trade margin is unverified."],
        "shadow_only":true,"orders_enabled":false,"basis":"observed_only","stale":true,"clip_quantity":0.01,
        "net_pnl":null,"net_liquidation_pnl":null,"recovery_target":null,"provisional_recovery":null,"funding":null,"whole_close":null,"clip":null,"proposal":null,
        "margin":{"required":null,"available":null,"equity":null,"post_required":null,"post_available":null,"post_equity":null,"status":"waiting"}})
}

pub(crate) fn expire(view: &mut Value, reason: &str) {
    if !view.is_object() {
        *view = unavailable(reason);
        return;
    }
    view["stale"] = json!(true);
    view["status"] = json!("blocked");
    view["reasons"] = json!([reason]);
    for name in [
        "exit_levels",
        "rehedge",
        "technical",
        "net_gamma",
        "displayed_ask_btc",
        "outright_ask_btc",
        "insufficient_whole_depth",
        "net_pnl",
        "net_liquidation_pnl",
        "recovery_target",
        "funding",
        "realised_funding",
        "unrealised_funding",
        "session_fees",
        "average_entry_price",
        "whole_quantity",
        "whole_close",
        "clip",
        "proposal",
    ] {
        view[name] = Value::Null;
    }
}

/// Decay against the original snapshot completion, including later stream events
/// and queue/disk delay. A clock anomaly expires rather than renews a quote.
pub(crate) fn age_quote(view: &mut Value, now_wall_ns: Option<u64>) {
    let remaining = view["fresh_for_ms"].as_u64().unwrap_or(0);
    let age = view["as_of_wall_ns"]
        .as_u64()
        .zip(now_wall_ns)
        .and_then(|(then, now)| now.checked_sub(then))
        .map(|age| age / 1_000_000);
    let remaining = age.map_or(0, |age| remaining.saturating_sub(age));
    view["fresh_for_ms"] = json!(remaining);
    if remaining == 0 {
        expire(
            view,
            "Shadow evidence has expired; waiting for a fresh snapshot.",
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thalex_exit_evidence::{
        ExitBook, ExitBookLevel, ExitEvidenceReason, ExitInstrument,
    };
    use hedger_core::hedge_episode::{EpisodeEvent, EpisodeFill, EpisodeSnapshot};
    use hedger_core::hedge_ledger::FillAttribution;
    use hedger_core::hedge_policy::HedgeSide;
    use hedger_core::portfolio::AccountKey;

    const ORIGIN: u64 = 1_800_000_000_000_000_000;
    const SECOND: u64 = 1_000_000_000;
    fn scope() -> ProfitScope {
        ProfitScope {
            account: AccountKey {
                venue: "thalex-testnet".into(),
                account: "synthetic-shadow".into(),
            },
            market: "BTC-PERPETUAL".into(),
            quote_currency: "USD".into(),
        }
    }
    fn position(t: u64, quantity: i64, mark: i64) -> EpisodeEvent {
        EpisodeEvent::Snapshot(EpisodeSnapshot {
            scope: scope(),
            position_base: quantity,
            outstanding_orders: 0,
            mark_price_quote: Some(mark * QUOTE_ATOMS_PER_UNIT),
            mark_fresh: true,
            source_wall_ns: ORIGIN + t * SECOND,
        })
    }
    fn sell(t: u64) -> EpisodeEvent {
        EpisodeEvent::Fill(EpisodeFill {
            scope: scope(),
            id: format!("sell-{t}"),
            side: HedgeSide::Sell,
            quantity_base: 100_000_000,
            price_quote: 100_000 * QUOTE_ATOMS_PER_UNIT,
            fee_quote: Some(QUOTE_ATOMS_PER_UNIT),
            source_ns: ORIGIN + t * SECOND,
            origin: FillAttribution::Unknown,
        })
    }
    fn record(t: u64, position: i64, mark: i64) -> ShadowRecord {
        let wall = ORIGIN + t * SECOND;
        ShadowRecord {
            reconciled_through_wall_ns: None,
            reconciled_fill_count: 0,
            episode_funding_quote: None,
            fee_bound_verified: false,
            post_margin: None,
            evidence: ExitEvidence {
                as_of_wall_ns: Some(wall + 100_000_000),
                book: Ok(ExitBook {
                    displayed_ask_nanos: None,
                    asks: vec![ExitBookLevel {
                        price_quote_micros: mark * QUOTE_ATOMS_PER_UNIT,
                        quantity_base_nanos: BASE_ATOMS_PER_UNIT,
                    }],
                    best_bid_quote_micros: (mark - 1) * QUOTE_ATOMS_PER_UNIT,
                    best_ask_quote_micros: mark * QUOTE_ATOMS_PER_UNIT,
                    source_wall_ns: wall + 50_000_000,
                    received_wall_ns: wall + 80_000_000,
                    received_ns: 80_000_000,
                    age_ns: 50_000_000,
                }),
                instrument: Ok(ExitInstrument {
                    lot_base_nanos: 100_000,
                    min_base_nanos: 100_000,
                    tick_quote_micros: QUOTE_ATOMS_PER_UNIT,
                    max_base_nanos: None,
                }),
                funding: ExitFundingEvidence {
                    account_received_wall_ns: wall,
                    portfolio_received_wall_ns: Some(wall + 1),
                    session_start_wall_ns: Some(ORIGIN - SECOND),
                    position_base_nanos: Some(position),
                    realised_perpetual_funding_quote_attos: Some(8_000_000_000_000_000),
                    unrealised_perpetual_funding_quote_attos: Some(0),
                    same_observation: true,
                    latest_settlement: None,
                    reason: ExitEvidenceReason::EpisodeFundingRequiresFlatBaseline,
                },
                close_fee_rate_ppm: None,
                close_fee_reason: ExitEvidenceReason::AccountTakerFeeScheduleUnverified,
                post_fill_margin_reason: ExitEvidenceReason::PostFillMarginUnverified,
                fee_basis_price_quote: Some(mark * QUOTE_ATOMS_PER_UNIT),
                fee_minimum_quote_micros: 100,
                fee_quantum_quote_micros: 100,
            },
            mark_price_quote: Some(mark * QUOTE_ATOMS_PER_UNIT),
            mark_time_ms: None,
            mark_age_ns: Some(100_000_000),
            net_delta: Some(0.2),
            net_gamma: None,
            technical: None,
            net_delta_valid_for_ns: Some(FRESH_NS),
            required_margin_quote: Some(10_000 * QUOTE_ATOMS_PER_UNIT),
            available_margin_quote: Some(90_000 * QUOTE_ATOMS_PER_UNIT),
            margin_equity_quote: Some(100_000 * QUOTE_ATOMS_PER_UNIT),
            taker_fee_ppb: Some(500_000),
            session_fees_quote: Some(2 * QUOTE_ATOMS_PER_UNIT),
            average_entry_price_quote: Some(100_000 * QUOTE_ATOMS_PER_UNIT),
            account_wall_ns: wall,
        }
    }

    fn news_sample(t: u64, price: f64) -> ShadowRecord {
        let mut row = record(t, -100_000_000, 100_000);
        let trade_ms = row.account_wall_ns / 1_000_000;
        row.technical = Some(TechnicalContext {
            trade_ms,
            received_ms: trade_ms + 10,
            session: 1,
            high: price,
            low: price,
            price,
            higher_target: None,
            level: "ORH".into(),
            level_price: 100000.,
            move_bps: 2.,
            speed_z: 2.4,
            closes: [price; 3],
        });
        row
    }

    #[test]
    fn headline_windows_use_causal_samples_for_the_authenticated_account() {
        let h = crate::chart_history::History::default();
        let a = scope().account;
        let at = ORIGIN / 1_000_000 + 1000;
        let items = json!([{"cursor":"revision2","observed_ms":at,"published_ms":at-300,"received_ms":at-5,"backfill":false}]);
        for t in [0, 1, 5, 10, 15, 16, 25, 35, 45, 55, 60] {
            let mut row = news_sample(t, 100000. + 10. * t as f64);
            if t == 15 {
                row.net_delta = Some(-0.1);
            }
            h.record(&a, &row, None, &ShadowState::default());
        }
        let view =
            |elapsed| h.headline_windows(Some(&a), &items, at + elapsed)["revision2"].clone();
        assert!(view(0)["developing"].is_null());
        assert_eq!(view(0)["arrival"]["btc_usdt"], 100000.);
        assert_eq!(view(0)["arrival"]["perp_btc"], -0.1);
        assert_eq!(view(0)["arrival"]["or_level"], "ORH");
        assert_eq!(view(5000)["developing"]["speed_z"], 2.4);
        assert!(view(14999)["after_15s"].is_null());
        let settled = view(60000);
        let after = &settled["after_15s"];
        assert_eq!(after["btc_usdt"], 100150.);
        assert!((after["velocity_bp_s"].as_f64().unwrap() - 1.).abs() < 1e-9);
        assert_eq!(after["against_initial_perp"], true);
        assert_eq!(after["against_initial_delta"], false);
        assert_eq!(after["net_delta_btc"], -0.1);
        assert_eq!(settled["after_60s"]["btc_usdt"], 100600.);
        assert!(settled["developing"].is_null());
        let mut other = a.clone();
        other.account = "unrelated".into();
        assert!(
            h.headline_windows(Some(&other), &items, at + 60000)
                .is_null()
        );
        assert!(h.headline_windows(None, &items, at + 60000).is_null());
    }

    #[test]
    fn headline_windows_exclude_expired_delta_gaps_and_backfills() {
        let mut windows = crate::news_window::Windows::default();
        let mut row = news_sample(0, 100000.);
        row.net_delta_valid_for_ns = Some(10);
        windows.record(&row);
        windows.record(&news_sample(5, 99950.));
        windows.interrupt();
        windows.record(&news_sample(15, 99800.));
        let at = ORIGIN / 1_000_000 + 1000;
        let mut event = json!({"cursor":"a","observed_ms":at,"published_ms":at,"received_ms":at,"backfill":false});
        let read = |item: &Value| windows.join(std::slice::from_ref(item), at + 15000);
        let view = read(&event);
        assert!(view["a"]["arrival"].is_object());
        assert!(view["a"]["arrival"]["net_delta_btc"].is_null());
        assert!(view["a"]["after_15s"].is_null());
        assert!(view["a"]["developing"].is_null());
        event["backfill"] = json!(true);
        assert!(read(&event)["a"].is_null());
        event["backfill"] = json!(false);
        event["published_ms"] = json!(at - 300001);
        assert!(read(&event)["a"].is_null());
    }

    #[test]
    fn chart_keeps_recorded_perp_and_mark_distinct_from_the_range_level() {
        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(10, 0, 100_000)));
        tracker.apply(&sell(20)).unwrap();
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        let mut row = record(30, -100_000_000, 100_440);
        row.technical = news_sample(30, 100_432.5).technical;
        let book = row.evidence.book.as_mut().unwrap();
        book.asks[0].quantity_base_nanos = 6_800_000;
        book.displayed_ask_nanos = Some(500_000_000);
        shadow.update(&tracker, &scope(), Some(&row));
        let h = crate::chart_history::History::default();
        let key = scope().account;
        h.record(&key, &row, None, &shadow);
        let chart = h.chart(&Default::default(), Some(&key), 6, 0, 0, false);
        let d = &chart["decisions"][0];
        assert_eq!(d["signal_price"], 100_432.5);
        assert_eq!(d["mark_price"], 100_440.0);
        assert_eq!(d["level_price"], 100_000.0);
        assert_eq!(d["depth"]["levels"], 1);
        assert_eq!(d["depth"]["outright_btc"], 0.0068);
        assert_eq!(d["depth"]["displayed_btc"], 0.5);
    }

    #[test]
    fn attributed_funding_and_costs_produce_only_one_observed_shadow_crossing() {
        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(10, 0, 100_000)));
        tracker.apply(&sell(20)).unwrap();
        shadow.update(&tracker, &scope(), None);
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(30, -100_000_000, 100_440)));
        let below = shadow.view();
        assert_eq!(below["recovery_target"], 45.0);
        // Fee bound is $5.10 after per-lot rounding at the higher fee index.
        assert_eq!(below["exit_levels"]["net_be"], 99_939.0);
        assert_eq!(below["exit_levels"]["recovery"], 99_489.0);
        assert_eq!(below["exit_levels"]["target_usd"], 45.0);
        let mut expired = below.clone();
        age_quote(&mut expired, Some(ORIGIN + 50 * SECOND));
        assert!(expired["exit_levels"].is_null());
        assert_eq!(below["funding"], 0.0);
        assert!(below["proposal"].is_null());
        tracker.apply(&position(40, -100_000_000, 99_000)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(40, -100_000_000, 99_000)));
        let crossed = shadow.view();
        assert_eq!(crossed["status"], "proposed");
        assert_eq!(crossed["proposal"]["quantity"], 0.01);
        assert_eq!(crossed["clip"]["remaining_inventory"], -0.09);
        assert_eq!(crossed["clip"]["post_net_delta"], 0.21000000000000002);
        assert_eq!(crossed["orders_enabled"], false);
        assert!(!crossed["execution_blockers"].as_array().unwrap().is_empty());
        assert!(crossed["margin"]["post_required"].is_null());
        shadow.update(&tracker, &scope(), Some(&record(40, -100_000_000, 99_000)));
        assert!(shadow.view()["proposal"].is_null());
    }

    #[test]
    fn funding_cannot_be_adopted_mid_episode_or_across_settlement_or_snapshot_mismatch() {
        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        tracker.apply(&sell(20)).unwrap();
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(30, -100_000_000, 100_440)));
        assert!(shadow.view()["funding"].is_null());
        assert!(shadow.exit_levels().is_none());
        assert!(shadow.view()["proposal"].is_null());
        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(10, 0, 100_000)));
        tracker.apply(&sell(20)).unwrap();
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        let mut next = record(30, -100_000_000, 100_440);
        next.evidence.funding.session_start_wall_ns = Some(ORIGIN + SECOND);
        shadow.update(&tracker, &scope(), Some(&next));
        assert!(shadow.view()["funding"].is_null());
        let wrong = record(29, -100_000_000, 100_440);
        shadow.update(&tracker, &scope(), Some(&wrong));
        assert!(shadow.view()["funding"].is_null());
        shadow.gap();
        shadow.update(&tracker, &scope(), Some(&record(30, -100_000_000, 100_440)));
        assert!(shadow.view()["funding"].is_null());
    }

    #[test]
    fn mixed_funding_reads_and_legacy_records_cannot_verify_a_shadow_crossing() {
        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(10, 0, 100_000)));
        tracker.apply(&sell(20)).unwrap();
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(30, -100_000_000, 100_440)));
        assert_eq!(shadow.view()["recovery_target"], 45.0);

        tracker.apply(&position(40, -100_000_000, 99_000)).unwrap();
        let mut mixed = record(40, -100_000_000, 99_000);
        mixed.evidence.funding.same_observation = false;
        mixed.evidence.funding.reason = ExitEvidenceReason::PerpetualFundingReceiptsUncorrelated;
        mixed
            .evidence
            .funding
            .realised_perpetual_funding_quote_attos = Some(7_000_000_000_000_001);
        mixed
            .evidence
            .funding
            .unrealised_perpetual_funding_quote_attos = Some(2_000_000_000_000_000);
        let mut legacy = serde_json::to_value(&mixed).unwrap();
        legacy["evidence"]["funding"]["reason"] = json!("episode_funding_requires_flat_baseline");
        legacy["evidence"]["funding"]
            .as_object_mut()
            .unwrap()
            .remove("same_observation");
        let legacy: ShadowRecord = serde_json::from_value(legacy).unwrap();
        assert!(!legacy.evidence.funding.same_observation);
        assert_eq!(
            legacy
                .evidence
                .funding
                .realised_perpetual_funding_quote_attos,
            Some(7_000_000_000_000_001)
        );
        for input in [&mixed, &legacy] {
            shadow.update(&tracker, &scope(), Some(input));
            let view = shadow.view();
            assert_eq!(view["status"], "blocked");
            assert!(view["funding"].is_null());
            assert!(view["net_liquidation_pnl"].is_null());
            assert!(view["proposal"].is_null());
        }
    }

    #[test]
    fn funding_quantization_is_conservative_for_both_signs_and_both_receipts_precede_entry() {
        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        let mut baseline = record(10, 0, 100_000);
        baseline.evidence.funding.portfolio_received_wall_ns = Some(ORIGIN + 25 * SECOND);
        shadow.update(&tracker, &scope(), Some(&baseline));
        tracker.apply(&sell(20)).unwrap();
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(30, -100_000_000, 100_440)));
        assert!(shadow.view()["funding"].is_null());
        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(10, 0, 100_000)));
        tracker.apply(&sell(20)).unwrap();
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        let mut debit = record(30, -100_000_000, 100_440);
        debit
            .evidence
            .funding
            .unrealised_perpetual_funding_quote_attos = Some(-1);
        shadow.update(&tracker, &scope(), Some(&debit));
        assert_eq!(shadow.view()["funding"], -0.000001);
    }

    #[test]
    fn missing_explicit_fee_setting_blocks_economics_without_assuming_zero() {
        assert_eq!(parse_fee_bps("5").unwrap(), 500_000);
        assert_eq!(parse_fee_bps("0").unwrap(), 0);
        assert!(parse_fee_bps("-1").is_err());
        assert!(parse_fee_bps("NaN").is_err());
        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(10, 0, 100_000)));
        tracker.apply(&sell(20)).unwrap();
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        let mut input = record(30, -100_000_000, 100_440);
        input.taker_fee_ppb = None;
        shadow.update(&tracker, &scope(), Some(&input));
        let view = shadow.view();
        assert_eq!(view["status"], "blocked");
        assert!(view["fee_rate_bps"].is_null());
        assert!(view["clip"]["fee"].is_null());
        assert!(view["proposal"].is_null());
    }

    #[test]
    fn old_quote_cannot_be_renewed_by_a_later_event_or_clock_rollback() {
        let mut quote = json!({"as_of_wall_ns":ORIGIN,"fresh_for_ms":15000,"proposal":{"quantity":0.01},"clip":{"quantity":0.01},"stale":false});
        age_quote(&mut quote, Some(ORIGIN + 20 * SECOND));
        assert_eq!(quote["stale"], true);
        assert!(quote["proposal"].is_null());
        assert!(quote["clip"].is_null());
        let mut quote = json!({"as_of_wall_ns":ORIGIN,"fresh_for_ms":15000,"proposal":{"quantity":0.01},"stale":false});
        age_quote(&mut quote, Some(ORIGIN - 1));
        assert_eq!(quote["fresh_for_ms"], 0);
        assert!(quote["proposal"].is_null());
    }

    #[test]
    fn projected_cover_delta_expires_with_the_oldest_required_option_mark() {
        let mut snapshot = crate::dashboard_state::demo_snapshot();
        let oldest = snapshot.option_marks.values_mut().next().unwrap();
        oldest.source_age_ns = Some(FRESH_NS - 100_000_000);
        let observed = ShadowRecord::from_snapshot(&snapshot, ShadowConfig::default());
        assert!(observed.net_delta.is_some());
        assert_eq!(observed.net_delta_valid_for_ns, Some(100_000_000));

        let mut tracker = ObservedEpisode::new(scope());
        let mut shadow = ShadowState::default();
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        shadow.update(&tracker, &scope(), Some(&record(10, 0, 100_000)));
        tracker.apply(&sell(20)).unwrap();
        tracker.apply(&position(30, -100_000_000, 100_440)).unwrap();
        let mut current = record(30, -100_000_000, 100_440);
        current.net_delta_valid_for_ns = observed.net_delta_valid_for_ns;
        shadow.update(&tracker, &scope(), Some(&current));
        let mut quote = shadow.view();
        assert_eq!(quote["fresh_for_ms"], 100);
        assert!(quote["clip"]["post_net_delta"].is_number());
        age_quote(
            &mut quote,
            current
                .evidence
                .as_of_wall_ns
                .map(|time| time + 100_000_000),
        );
        assert_eq!(quote["stale"], true);
        assert!(quote["clip"]["post_net_delta"].is_null());
    }
    #[test]
    fn broken_episode_still_publishes_cost_quotes_and_native_session_values() {
        let mut tracker = ObservedEpisode::new(scope());
        tracker.apply(&position(10, 0, 100_000)).unwrap();
        tracker.apply(&sell(20)).unwrap();
        tracker
            .apply(&EpisodeEvent::Gap {
                reason: "observer_restart".into(),
            })
            .unwrap();
        tracker.apply(&position(30, -90_000_000, 99_000)).unwrap();
        let mut shadow = ShadowState::default();
        let mut input = record(30, -90_000_000, 99_000);
        input.evidence.funding.same_observation = false;
        input.evidence.funding.reason = ExitEvidenceReason::PerpetualFundingReceiptsUncorrelated;
        shadow.update(&tracker, &scope(), Some(&input));
        let mut view = shadow.view();
        assert_eq!(view["whole_close"]["quantity"], 0.09);
        assert_eq!(view["whole_close"]["average_price"], 99_000.0);
        assert_eq!(view["fee_rate_bps"], 5.0);
        assert_eq!(view["session_fees"], 2.0);
        assert_eq!(view["average_entry_price"], 100_000.0);
        assert_eq!(view["realised_funding"], 0.008);
        assert_eq!(view["unrealised_funding"], 0.0);
        assert!(view["funding"].is_null());
        assert!(view["net_pnl"].is_null());
        assert!(view["proposal"].is_null());
        expire(&mut view, "expired");
        for field in [
            "session_fees",
            "average_entry_price",
            "realised_funding",
            "unrealised_funding",
            "whole_close",
        ] {
            assert!(view[field].is_null(), "{field}");
        }
    }
}
