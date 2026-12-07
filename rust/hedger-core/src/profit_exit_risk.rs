//! Read-only portfolio assessment for a short-perpetual profit candidate.
//!
//! The caller supplies reconciled position and Greek evidence in the same
//! receipt clock. Delta stress uses local gamma sensitivity. Portfolio margin
//! requires a venue what-if for the exact buyback, since removing the short
//! can increase the margin requirement for the remaining portfolio.

use serde::{Deserialize, Serialize};

use crate::hedge_policy::{BASE_ATOMS_PER_UNIT, HedgeSide, INTENT_DEADLINE_NS};
use crate::hedge_profit::{ProfitProposal, ProfitScope};

const BASIS_POINTS: u32 = 10_000;

/// Operator-selected portfolio constraints for one profit candidate scope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExitRiskLimits {
    /// Account, instrument, and quote currency to which these limits apply.
    pub scope: ProfitScope,
    /// Maximum local receipt age of the mark, risk evidence, and margin projection.
    pub max_age_ns: u64,
    /// Inclusive lower bound on base and stressed post-exit delta, in underlying units.
    pub min_post_exit_net_delta: f64,
    /// Inclusive upper bound on base and stressed post-exit delta, in underlying units.
    pub max_post_exit_net_delta: f64,
    /// Size of each symmetric price shock in whole units of the quote currency.
    pub stress_price_move: f64,
    /// Minimum free margin, before and after the exit, in quote atoms.
    pub min_available_margin_quote: i64,
    /// Maximum margin utilization, before and after the exit, in basis points.
    pub max_margin_utilization_bps: u32,
}

impl ExitRiskLimits {
    /// Check the identifiers, delta band, stress move, freshness, and margin limits.
    ///
    /// # Errors
    ///
    /// Returns an invalid configuration error if any setting is unusable.
    pub fn validate(&self) -> Result<(), crate::CoreError> {
        if [
            &self.scope.account.venue,
            &self.scope.account.account,
            &self.scope.market,
            &self.scope.quote_currency,
        ]
        .into_iter()
        .any(|identifier| identifier.trim().is_empty())
            || self.max_age_ns == 0
            || !self.min_post_exit_net_delta.is_finite()
            || !self.max_post_exit_net_delta.is_finite()
            || self.min_post_exit_net_delta > self.max_post_exit_net_delta
            || !self.stress_price_move.is_finite()
            || self.stress_price_move <= 0.0
            || self.min_available_margin_quote < 0
            || self.max_margin_utilization_bps > BASIS_POINTS
        {
            return Err(crate::CoreError::InvalidConfig(
                "invalid profit exit risk limits".into(),
            ));
        }
        Ok(())
    }
}

/// Venue margin facts in the scope's quote atoms.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ExitRiskMargin {
    /// Initial margin required by the venue.
    pub required_margin_quote: Option<i64>,
    /// Equity the venue can use as collateral.
    pub margin_equity_quote: Option<i64>,
    /// Margin available after open-order reservations and, for a projection, exit costs.
    pub available_margin_quote: Option<i64>,
}

impl ExitRiskMargin {
    fn utilization_bps(self) -> Option<i128> {
        let requirement = i128::from(self.required_margin_quote?);
        let equity = i128::from(self.margin_equity_quote?);
        if requirement < 0 || equity <= 0 {
            return None;
        }
        // Round toward higher utilization so sub-basis-point breaches still block.
        Some((requirement * i128::from(BASIS_POINTS) + equity - 1) / equity)
    }
}

/// Fresh venue what-if result for executing the entire candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedExitMargin {
    /// Exact candidate supplied to the margin scenario, including scope and revision.
    pub candidate: ProfitProposal,
    /// Local receipt timestamp of the venue scenario in nanoseconds.
    pub received_ns: u64,
    /// Venue margin after the exit and its costs, including reserved open-order margin.
    pub margin: ExitRiskMargin,
}

/// Read-only portfolio facts corresponding to one reconciled account revision.
#[derive(Clone, Debug, PartialEq)]
pub struct ExitRiskEvidence {
    /// Account, hedge contract, and quote currency shared by these values.
    pub scope: ProfitScope,
    /// Oldest local receipt timestamp of the reconciled facts used here, in nanoseconds.
    pub received_ns: u64,
    /// Verified account revision, which must match the proposal's source revision.
    pub source_version: u64,
    /// Signed position in a linear perpetual, in base atoms.
    pub position_base: i64,
    /// Combined options and perpetual delta, in underlying units.
    pub net_delta: Option<f64>,
    /// Combined gamma, in underlying delta per one unit of quote price movement.
    pub gamma: Option<f64>,
    /// Current venue margin, preserving unavailable fields.
    pub current_margin: ExitRiskMargin,
    /// Candidate-specific post-exit margin where a venue calculation is available.
    pub projected_margin: Option<ProjectedExitMargin>,
}

/// Evidence or configuration needed to complete the risk assessment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitRiskUnavailable {
    /// The operator has not selected limits for the assessed route.
    MissingLimits,
    /// The supplied limits are invalid.
    InvalidLimits,
    /// The limits or evidence describe a different scope from the candidate.
    ScopeMismatch,
    /// Reconciled portfolio evidence is absent.
    MissingEvidence,
    /// The candidate and account evidence refer to different revisions.
    RevisionMismatch,
    /// A required timestamp is zero, future-dated, or older than the configured bound.
    StaleEvidence,
    /// Aggregate portfolio net delta is unavailable or non-finite.
    NetDelta,
    /// Aggregate portfolio gamma is unavailable or non-finite.
    Gamma,
    /// The post-exit or stressed delta cannot be represented as a finite value.
    StressDelta,
    /// Current margin utilization or available margin is unusable.
    CurrentMargin,
    /// A usable venue what-if is unavailable for this exact exit and revision.
    ProjectedMargin,
}

/// A known failing condition in the read-only assessment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitRiskBlock {
    /// The candidate is outside the local receipt deadline.
    ExpiredCandidate,
    /// The proposed shape or timestamps are invalid.
    InvalidCandidate,
    /// The position is no longer short enough for the proposed buyback.
    InsufficientShort,
    /// The post-exit delta with no price move is outside the configured band.
    PostExitDelta,
    /// At least one stressed post-exit delta is outside the configured band.
    StressedPostExitDelta,
    /// Current available margin or utilization fails the configured limits.
    CurrentMargin,
    /// Post-exit available margin or utilization fails the configured limits.
    ProjectedMargin,
}

/// Outcome of comparing a profit candidate with available risk facts and limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "status", content = "reason", rename_all = "snake_case")]
pub enum ExitRiskStatus {
    /// All supplied facts are usable and both exposure and margin are within limits.
    WithinLimits,
    /// The assessment requires additional or corrected input.
    Unavailable(ExitRiskUnavailable),
    /// A candidate or measured exposure fails a check.
    Blocked(ExitRiskBlock),
}

/// Shadow diagnostics for the candidate, including measurable values on incomplete checks.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExitRiskAssessment {
    /// First failing check, or confirmation that the supplied facts meet the limits.
    #[serde(flatten)]
    pub status: ExitRiskStatus,
    /// Signed perpetual position in base atoms after a full buyback, if it fits.
    pub post_exit_position_base: Option<i64>,
    /// Current net portfolio delta in underlying units.
    pub net_delta: Option<f64>,
    /// Estimated post-buyback portfolio delta in underlying units.
    pub post_exit_net_delta: Option<f64>,
    /// Current portfolio gamma, in underlying delta per quote price unit.
    pub gamma: Option<f64>,
    /// Local post-exit delta estimate after the configured downward price shock.
    pub down_stress_net_delta: Option<f64>,
    /// Local post-exit delta estimate after the configured upward price shock.
    pub up_stress_net_delta: Option<f64>,
    /// Margin fields observed for the candidate's account.
    pub current_margin: ExitRiskMargin,
    /// Current initial margin divided by margin equity, rounded up to basis points.
    pub current_margin_utilization_bps: Option<i128>,
    /// Venue what-if margin fields bound to the exact candidate, when available.
    pub projected_margin: Option<ExitRiskMargin>,
    /// Venue what-if initial margin divided by margin equity, rounded up to basis points.
    pub projected_margin_utilization_bps: Option<i128>,
}

/// Assess one profit candidate using timestamps in the caller's local receipt clock.
///
/// A reduce-only buy of a linear perpetual adds its underlying quantity to net
/// delta and leaves portfolio gamma unchanged. The stressed deltas apply local
/// gamma to symmetric price moves. Use the returned status before interpreting
/// diagnostics, which can also describe stale or incomplete evidence.
pub fn assess(
    candidate: &ProfitProposal,
    limits: Option<&ExitRiskLimits>,
    evidence: Option<&ExitRiskEvidence>,
    now_ns: u64,
) -> ExitRiskAssessment {
    let scoped = evidence.filter(|facts| facts.scope == candidate.scope);
    let post_exit_position_base = scoped.and_then(|facts| {
        (candidate.side == HedgeSide::Buy
            && candidate.reduce_only
            && candidate.quantity_base > 0
            && facts.position_base < 0)
            .then(|| facts.position_base + candidate.quantity_base)
            .filter(|position| *position <= 0)
    });
    let net_delta = scoped
        .and_then(|facts| facts.net_delta)
        .filter(|delta| delta.is_finite());
    let gamma = scoped
        .and_then(|facts| facts.gamma)
        .filter(|gamma| gamma.is_finite());
    let post_exit_net_delta = post_exit_position_base
        .and(net_delta)
        .map(|delta| delta + candidate.quantity_base as f64 / BASE_ATOMS_PER_UNIT as f64)
        .filter(|delta| delta.is_finite());
    let delta_shock = limits
        .filter(|limits| limits.scope == candidate.scope && limits.stress_price_move > 0.0)
        .zip(gamma)
        .map(|(limits, gamma)| gamma * limits.stress_price_move)
        .filter(|change| change.is_finite());
    let stressed = post_exit_net_delta.zip(delta_shock);
    let current_margin = scoped.map_or_else(ExitRiskMargin::default, |facts| facts.current_margin);
    let projection = scoped
        .and_then(|facts| facts.projected_margin.as_ref())
        .filter(|projection| projection.candidate == *candidate);
    let projected_margin = projection.map(|projection| projection.margin);
    let mut report = ExitRiskAssessment {
        status: ExitRiskStatus::WithinLimits,
        post_exit_position_base,
        net_delta,
        post_exit_net_delta,
        gamma,
        down_stress_net_delta: stressed
            .map(|(delta, shock)| delta - shock)
            .filter(|delta| delta.is_finite()),
        up_stress_net_delta: stressed
            .map(|(delta, shock)| delta + shock)
            .filter(|delta| delta.is_finite()),
        current_margin,
        current_margin_utilization_bps: current_margin.utilization_bps(),
        projected_margin,
        projected_margin_utilization_bps: projected_margin
            .and_then(ExitRiskMargin::utilization_bps),
    };
    report.status = assess_status(candidate, limits, evidence, projection, now_ns, &report);
    report
}

fn assess_status(
    candidate: &ProfitProposal,
    limits: Option<&ExitRiskLimits>,
    evidence: Option<&ExitRiskEvidence>,
    projection: Option<&ProjectedExitMargin>,
    now_ns: u64,
    report: &ExitRiskAssessment,
) -> ExitRiskStatus {
    use ExitRiskStatus::{Blocked, Unavailable, WithinLimits};

    let candidate_received_ns = candidate.provenance.received_ns;
    let mark_received_ns = candidate.mark_received_ns;
    if candidate.side != HedgeSide::Buy
        || !candidate.reduce_only
        || candidate.quantity_base <= 0
        || candidate.provenance.sequence.is_none()
        || mark_received_ns == 0
        || mark_received_ns > candidate_received_ns
        || candidate_received_ns > now_ns
        || candidate.expires_ns < candidate_received_ns
    {
        return Blocked(ExitRiskBlock::InvalidCandidate);
    }
    if now_ns > candidate.expires_ns || now_ns - candidate_received_ns > INTENT_DEADLINE_NS {
        return Blocked(ExitRiskBlock::ExpiredCandidate);
    }

    let Some(limits) = limits else {
        return Unavailable(ExitRiskUnavailable::MissingLimits);
    };
    if limits.validate().is_err() {
        return Unavailable(ExitRiskUnavailable::InvalidLimits);
    }
    if limits.scope != candidate.scope {
        return Unavailable(ExitRiskUnavailable::ScopeMismatch);
    }
    let Some(evidence) = evidence else {
        return Unavailable(ExitRiskUnavailable::MissingEvidence);
    };
    if evidence.scope != candidate.scope {
        return Unavailable(ExitRiskUnavailable::ScopeMismatch);
    }
    if evidence.source_version != candidate.source_version {
        return Unavailable(ExitRiskUnavailable::RevisionMismatch);
    }
    if !is_fresh(evidence.received_ns, now_ns, limits.max_age_ns)
        || !is_fresh(mark_received_ns, now_ns, limits.max_age_ns)
    {
        return Unavailable(ExitRiskUnavailable::StaleEvidence);
    }
    if report.post_exit_position_base.is_none() {
        return Blocked(ExitRiskBlock::InsufficientShort);
    }
    if report.net_delta.is_none() {
        return Unavailable(ExitRiskUnavailable::NetDelta);
    }
    let Some(post_exit_net_delta) = report.post_exit_net_delta else {
        return Unavailable(ExitRiskUnavailable::StressDelta);
    };
    let delta_band = limits.min_post_exit_net_delta..=limits.max_post_exit_net_delta;
    if !delta_band.contains(&post_exit_net_delta) {
        return Blocked(ExitRiskBlock::PostExitDelta);
    }
    if report.gamma.is_none() {
        return Unavailable(ExitRiskUnavailable::Gamma);
    }
    let Some((down, up)) = report.down_stress_net_delta.zip(report.up_stress_net_delta) else {
        return Unavailable(ExitRiskUnavailable::StressDelta);
    };
    if !delta_band.contains(&down) || !delta_band.contains(&up) {
        return Blocked(ExitRiskBlock::StressedPostExitDelta);
    }
    match margin_within_limits(
        report.current_margin,
        report.current_margin_utilization_bps,
        limits,
    ) {
        Some(true) => {}
        Some(false) => return Blocked(ExitRiskBlock::CurrentMargin),
        None => return Unavailable(ExitRiskUnavailable::CurrentMargin),
    }

    let Some(projection) = projection.filter(|projection| {
        projection.received_ns >= candidate_received_ns
            && is_fresh(projection.received_ns, now_ns, limits.max_age_ns)
    }) else {
        return Unavailable(ExitRiskUnavailable::ProjectedMargin);
    };
    match margin_within_limits(
        projection.margin,
        report.projected_margin_utilization_bps,
        limits,
    ) {
        Some(true) => WithinLimits,
        Some(false) => Blocked(ExitRiskBlock::ProjectedMargin),
        None => Unavailable(ExitRiskUnavailable::ProjectedMargin),
    }
}

fn is_fresh(received_ns: u64, now_ns: u64, max_age_ns: u64) -> bool {
    received_ns != 0
        && now_ns
            .checked_sub(received_ns)
            .is_some_and(|age| age <= max_age_ns)
}

fn margin_within_limits(
    margin: ExitRiskMargin,
    utilization_bps: Option<i128>,
    limits: &ExitRiskLimits,
) -> Option<bool> {
    Some(
        margin.available_margin_quote? >= limits.min_available_margin_quote
            && utilization_bps? <= i128::from(limits.max_margin_utilization_bps),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hedge_policy::{CLIP_BASE, QUOTE_ATOMS_PER_UNIT as Q};
    use crate::portfolio::{AccountKey, Provenance};

    const RECEIVED_NS: u64 = 1_000_000_000;
    const NOW_NS: u64 = RECEIVED_NS + 10_000_000;

    fn candidate() -> ProfitProposal {
        ProfitProposal {
            scope: ProfitScope {
                account: AccountKey {
                    venue: "thalex-testnet".into(),
                    account: "trader".into(),
                },
                market: "BTC-PERPETUAL".into(),
                quote_currency: "USD".into(),
            },
            episode_id: 2,
            provenance: Provenance {
                session: 1,
                sequence: Some(3),
                received_ns: RECEIVED_NS,
                source_ns: None,
            },
            source_version: 3,
            mark_received_ns: RECEIVED_NS - 1_000_000,
            quantity_base: CLIP_BASE,
            side: HedgeSide::Buy,
            reduce_only: true,
            expires_ns: RECEIVED_NS + INTENT_DEADLINE_NS,
            target_quote: 50 * Q,
            liquidatable_pnl_quote: 51 * Q,
        }
    }

    fn limits(candidate: &ProfitProposal) -> ExitRiskLimits {
        ExitRiskLimits {
            scope: candidate.scope.clone(),
            max_age_ns: 400_000_000,
            min_post_exit_net_delta: -0.05,
            max_post_exit_net_delta: 0.05,
            stress_price_move: 500.0,
            min_available_margin_quote: 200 * Q,
            max_margin_utilization_bps: 6_000,
        }
    }

    fn margin(required: i64, available: i64) -> ExitRiskMargin {
        ExitRiskMargin {
            required_margin_quote: Some(required * Q),
            margin_equity_quote: Some(1_000 * Q),
            available_margin_quote: Some(available * Q),
        }
    }

    fn evidence(candidate: &ProfitProposal) -> ExitRiskEvidence {
        ExitRiskEvidence {
            scope: candidate.scope.clone(),
            received_ns: RECEIVED_NS - 5_000_000,
            source_version: candidate.source_version,
            position_base: -2 * CLIP_BASE,
            net_delta: Some(-0.01),
            gamma: Some(0.000_02),
            current_margin: margin(200, 800),
            projected_margin: Some(ProjectedExitMargin {
                candidate: candidate.clone(),
                received_ns: RECEIVED_NS + 5_000_000,
                margin: margin(300, 700),
            }),
        }
    }

    #[test]
    fn short_buyback_adds_exact_clip_to_position_and_raises_net_delta() {
        let candidate = candidate();
        let result = assess(
            &candidate,
            Some(&limits(&candidate)),
            Some(&evidence(&candidate)),
            NOW_NS,
        );
        assert_eq!(result.status, ExitRiskStatus::WithinLimits);
        assert_eq!(result.post_exit_position_base, Some(-CLIP_BASE));
        assert_eq!(result.post_exit_net_delta, Some(0.0));
        assert_eq!(result.down_stress_net_delta, Some(-0.01));
        assert_eq!(result.up_stress_net_delta, Some(0.01));
    }

    #[test]
    fn a_buyback_may_flatten_but_cannot_invert_the_short() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let mut evidence = evidence(&candidate);
        evidence.position_base = -CLIP_BASE;
        assert_eq!(
            assess(&candidate, Some(&limits), Some(&evidence), NOW_NS).post_exit_position_base,
            Some(0)
        );
        evidence.position_base += 1;
        let result = assess(&candidate, Some(&limits), Some(&evidence), NOW_NS);
        assert_eq!(
            result.status,
            ExitRiskStatus::Blocked(ExitRiskBlock::InsufficientShort)
        );
        assert_eq!(result.post_exit_position_base, None);
    }

    #[test]
    fn candidate_expires_after_the_inclusive_receipt_deadline() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let evidence = evidence(&candidate);
        assert_eq!(
            assess(
                &candidate,
                Some(&limits),
                Some(&evidence),
                candidate.expires_ns
            )
            .status,
            ExitRiskStatus::WithinLimits
        );
        let result = assess(
            &candidate,
            Some(&limits),
            Some(&evidence),
            candidate.expires_ns + 1,
        );
        assert_eq!(
            result.status,
            ExitRiskStatus::Blocked(ExitRiskBlock::ExpiredCandidate)
        );
        assert_eq!(result.post_exit_net_delta, Some(0.0));
    }

    #[test]
    fn missing_limits_preserve_post_exit_delta_gamma_and_current_margin() {
        let candidate = candidate();
        let mut evidence = evidence(&candidate);
        evidence.projected_margin = None;
        let result = assess(&candidate, None, Some(&evidence), NOW_NS);
        assert_eq!(
            result.status,
            ExitRiskStatus::Unavailable(ExitRiskUnavailable::MissingLimits)
        );
        assert_eq!(result.post_exit_net_delta, Some(0.0));
        assert_eq!(result.gamma, evidence.gamma);
        assert_eq!(result.down_stress_net_delta, None);
        assert_eq!(result.current_margin, evidence.current_margin);
    }

    #[test]
    fn missing_or_nonfinite_greeks_cannot_be_treated_as_zero() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let mut evidence = evidence(&candidate);
        evidence.gamma = Some(f64::NAN);
        let result = assess(&candidate, Some(&limits), Some(&evidence), NOW_NS);
        assert_eq!(
            result.status,
            ExitRiskStatus::Unavailable(ExitRiskUnavailable::Gamma)
        );
        assert_eq!(result.gamma, None);
        assert_eq!(result.post_exit_net_delta, Some(0.0));
        evidence.net_delta = None;
        assert_eq!(
            assess(&candidate, Some(&limits), Some(&evidence), NOW_NS).status,
            ExitRiskStatus::Unavailable(ExitRiskUnavailable::NetDelta)
        );
    }

    #[test]
    fn gamma_stress_can_breach_limits_with_unstressed_delta_inside_band() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let mut evidence = evidence(&candidate);
        evidence.gamma = Some(0.000_2);
        evidence.projected_margin = None;
        let result = assess(&candidate, Some(&limits), Some(&evidence), NOW_NS);
        assert_eq!(
            result.status,
            ExitRiskStatus::Blocked(ExitRiskBlock::StressedPostExitDelta)
        );
        assert_eq!(result.post_exit_net_delta, Some(0.0));
        assert_eq!(result.down_stress_net_delta, Some(-0.1));
        assert_eq!(result.up_stress_net_delta, Some(0.1));
    }

    #[test]
    fn negative_gamma_reverses_direction_of_the_delta_shocks() {
        let candidate = candidate();
        let mut evidence = evidence(&candidate);
        evidence.gamma = Some(-0.000_02);
        let result = assess(
            &candidate,
            Some(&limits(&candidate)),
            Some(&evidence),
            NOW_NS,
        );
        assert_eq!(result.down_stress_net_delta, Some(0.01));
        assert_eq!(result.up_stress_net_delta, Some(-0.01));
    }

    #[test]
    fn a_venue_margin_increase_can_block_a_reduce_only_buy() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let mut evidence = evidence(&candidate);
        evidence.projected_margin.as_mut().unwrap().margin = margin(790, 210);
        let result = assess(&candidate, Some(&limits), Some(&evidence), NOW_NS);
        assert_eq!(
            result.status,
            ExitRiskStatus::Blocked(ExitRiskBlock::ProjectedMargin)
        );
        assert_eq!(result.current_margin_utilization_bps, Some(2_000));
        assert_eq!(result.projected_margin_utilization_bps, Some(7_900));
    }

    #[test]
    fn healthy_current_margin_requires_a_candidate_specific_projection() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let mut evidence = evidence(&candidate);
        let projection = evidence.projected_margin.take().unwrap();
        let result = assess(&candidate, Some(&limits), Some(&evidence), NOW_NS);
        assert_eq!(
            result.status,
            ExitRiskStatus::Unavailable(ExitRiskUnavailable::ProjectedMargin)
        );
        for unmatched in [
            ProfitProposal {
                quantity_base: candidate.quantity_base + 1,
                ..candidate.clone()
            },
            ProfitProposal {
                source_version: candidate.source_version + 1,
                ..candidate.clone()
            },
            ProfitProposal {
                episode_id: candidate.episode_id - 1,
                ..candidate.clone()
            },
            ProfitProposal {
                scope: ProfitScope {
                    market: "ETH-PERPETUAL".into(),
                    ..candidate.scope.clone()
                },
                ..candidate.clone()
            },
        ] {
            evidence.projected_margin = Some(ProjectedExitMargin {
                candidate: unmatched,
                ..projection.clone()
            });
            let result = assess(&candidate, Some(&limits), Some(&evidence), NOW_NS);
            assert_eq!(
                result.status,
                ExitRiskStatus::Unavailable(ExitRiskUnavailable::ProjectedMargin)
            );
            assert_eq!(result.projected_margin, None);
        }
    }

    #[test]
    fn current_and_projected_margin_checks_are_independent() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let mut evidence = evidence(&candidate);
        evidence.current_margin = margin(600, 199);
        let result = assess(&candidate, Some(&limits), Some(&evidence), NOW_NS);
        assert_eq!(
            result.status,
            ExitRiskStatus::Blocked(ExitRiskBlock::CurrentMargin)
        );
        assert_eq!(result.current_margin_utilization_bps, Some(6_000));
        assert_eq!(result.projected_margin_utilization_bps, Some(3_000));
    }

    #[test]
    fn risk_facts_must_match_revision_and_receipt_window() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let mut evidence = evidence(&candidate);
        evidence.source_version += 1;
        assert_eq!(
            assess(&candidate, Some(&limits), Some(&evidence), NOW_NS).status,
            ExitRiskStatus::Unavailable(ExitRiskUnavailable::RevisionMismatch)
        );
        evidence.source_version = candidate.source_version;
        evidence.received_ns = NOW_NS + 1;
        assert_eq!(
            assess(&candidate, Some(&limits), Some(&evidence), NOW_NS).status,
            ExitRiskStatus::Unavailable(ExitRiskUnavailable::StaleEvidence)
        );
        evidence.received_ns = NOW_NS - limits.max_age_ns - 1;
        assert_eq!(
            assess(&candidate, Some(&limits), Some(&evidence), NOW_NS).status,
            ExitRiskStatus::Unavailable(ExitRiskUnavailable::StaleEvidence)
        );
    }

    #[test]
    fn margin_utilization_rounds_up_without_monetary_float_conversion() {
        let candidate = candidate();
        let limits = limits(&candidate);
        let mut evidence = evidence(&candidate);
        let projection = evidence.projected_margin.as_mut().unwrap();
        projection.margin.required_margin_quote = Some(600 * Q + 1);
        let result = assess(&candidate, Some(&limits), Some(&evidence), NOW_NS);
        assert_eq!(
            result.status,
            ExitRiskStatus::Blocked(ExitRiskBlock::ProjectedMargin)
        );
        assert_eq!(result.projected_margin_utilization_bps, Some(6_001));
    }
}
