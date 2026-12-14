//! Whitelisted dashboard evidence and the display-only advisor response.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MAX_ACCOUNT_AGE_MS: u64 = 15_000;
const MAX_POSITIONS: usize = 32;
const MAX_CONTEXT_BYTES: usize = 16 * 1024;

const SUMMARY_AMOUNTS: &[&str] = &[
    "equity",
    "margin_equity",
    "available_margin",
    "required_margin",
    "margin_utilization_pct",
    "realized_pnl",
    "unrealized_pnl",
    "fees",
    "funding",
];
const GREEK_AMOUNTS: &[&str] = &[
    "delta",
    "gamma",
    "vega",
    "theta",
    "cash_delta",
    "cash_gamma",
];
const POSITION_AMOUNTS: &[&str] = &[
    "mark_price",
    "realized_pnl",
    "unrealized_pnl",
    "delta",
    "gamma",
    "vega",
    "theta",
    "cash_delta",
    "cash_gamma",
];
const POSITION_GREEK_SOURCES: &[&str] = &[
    "unavailable",
    "linear_perpetual",
    "venue",
    "venue_and_calculated_forward_black76",
];
const EPISODE_ERRORS: &[&str] = &[
    "fills match the observed account position",
    "awaiting observed flat",
    "pending position",
    "missing mark",
    "stale mark",
    "missing fees",
    "discontinuity",
    "out of order",
    "invalid snapshot",
    "invalid fill",
    "conflicting fill",
    "capacity",
    "unsupported long",
    "unobserved flat boundary",
    "position mismatch",
    "unresolved orders",
    "overflow",
    "scope mismatch",
];
const EPISODE_REASONS: &[&str] = &[
    "Waiting for a fresh Thalex account snapshot.",
    "The account has no open BTC perpetual position.",
    "The account has a BTC perpetual position. Episode metrics require reconciled fills and costs.",
    "Waiting for the first account observation and an observed flat baseline.",
    "Waiting for the latest hedge evidence to be durably journaled and reconciled.",
    "Account or activity feed is not live; current episode valuation is unavailable.",
    "The hedge mark has expired; waiting for a fresh valuation.",
];
const FUNDING_SOURCES: &[&str] = &[
    "Episode funding from native fills, settlement receipts and atomic current accrual.",
    "Waiting for an observed flat funding baseline.",
    "Funding continuity lost; a new observed flat baseline is required.",
    "Observed BTC perpetual funding delta since flat in the current 08:00 UTC session.",
    "Separate account reads supplied the funding components; a same-observation total is unavailable.",
    "Episode funding is not attributable across the required baseline, positions and funding session.",
];
const SHADOW_REASONS: &[&str] = &[
    "no active short",
    "history discontinuity",
    "position unreconciled",
    "mark unavailable",
    "scope mismatch",
    "stale revision",
    "stale account",
    "missing actual fees",
    "unverified funding",
    "unverified taker fee",
    "book unavailable",
    "stale book",
    "invalid book",
    "Available outright ask depth cannot cover the full short; clip quotes are shown separately.",
    "insufficient clip depth",
    "Outright ask depth cannot cover the clip. Implied size is excluded.",
    "clip slippage exceeded",
    "unprofitable clip",
    "missing lot metadata",
    "invalid clip lot",
    "invalid whole lot",
    "insufficient short",
    "outstanding orders",
    "awaiting post fill book",
    "arithmetic overflow",
    "Configure an explicit taker fee assumption for shadow estimates.",
    "Waiting for shadow evidence.",
    "Waiting for fresh, durably recorded shadow cost evidence.",
    "Account or activity feed is not live.",
    "The latest hedge evidence is waiting for durable acknowledgment.",
    "Portfolio or order activity changed; waiting for a newer account and open-order snapshot.",
    "The episode journal is not available.",
    "The hedge mark is no longer fresh.",
    "Shadow book or account evidence has expired.",
    "Shadow evidence has expired; waiting for a fresh snapshot.",
];
const EXECUTION_BLOCKERS: &[&str] = &[
    "Automatic trading is disabled.",
    "Operator budget blocks additional risk.",
    "fill history uncertified",
    "operator limits unverified",
    "post trade margin unverified",
    "Fill history is uncertified.",
    "Operator execution limits are unverified.",
    "Post-trade margin is unverified.",
    "Account fee schedule is not verified; configured fees are simulation assumptions.",
];

/// A fresh, sanitized snapshot with a local identity for request revalidation.
#[derive(Clone, Debug)]
pub(crate) struct Context {
    pub data: Value,
    pub exposure_key: String,
    pub as_of_wall_ms: u64,
    pub delta: Option<f64>,
    pub margin_pct: Option<f64>,
    pub pnl: Option<f64>,
    pub evidence_keys: Vec<String>,
}

/// Display text and citations from the provider. This type has no execution fields.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Advice {
    pub title: String,
    pub body: String,
    pub severity: String,
    pub stance: String,
    pub evidence_keys: Vec<String>,
    pub scenarios: Vec<Scenario>,
    pub uncertainties: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Scenario {
    pub condition: String,
    pub consequence: String,
}

/// Project the public dashboard view into the provider's evidence contract.
pub(crate) fn build(
    view: &Value,
    scope_key: &str,
    activity_generation: u64,
    now_wall_ms: u64,
) -> Result<Context, &'static str> {
    let connection = &view["connection"];
    if connection["account"] != "live" || connection["activity"] != "live" {
        return Err("account_or_activity_not_live");
    }
    let account_age_ms = connection["account_age_ms"]
        .as_u64()
        .filter(|&age| age <= MAX_ACCOUNT_AGE_MS && age <= now_wall_ms)
        .ok_or("account_age_unavailable_or_stale")?;
    let positions = view["positions"]
        .as_array()
        .ok_or("positions_unavailable")?;
    if positions.len() > MAX_POSITIONS {
        return Err("too_many_positions");
    }
    let mut positions = positions
        .iter()
        .map(position)
        .collect::<Result<Vec<_>, _>>()?;
    positions.sort_unstable_by(|left, right| {
        left["instrument"]
            .as_str()
            .cmp(&right["instrument"].as_str())
    });
    if positions
        .windows(2)
        .any(|rows| rows[0]["instrument"] == rows[1]["instrument"])
    {
        return Err("duplicate_position_instrument");
    }

    let summary = with_numbers(&view["summary"], SUMMARY_AMOUNTS, json!({}));
    let greeks = aggregate_greeks(&view["greeks"]);
    let exposure_key = exposure_key(scope_key, activity_generation, &positions, &greeks)?;
    let delta = finite_number(&greeks["delta"]);
    let margin_pct = finite_number(&summary["margin_utilization_pct"]);
    let pnl = finite_number(&summary["unrealized_pnl"]);
    let mut data = json!({
        "as_of_wall_ms": now_wall_ms,
        "account_age_ms": account_age_ms,
        "currency": "USD",
        "mode": "advisory_only",
        "option_entry": "manual",
        "inputs": {
            "opening_range": "not_joined",
            "speed": "not_joined",
            "acceptance": "not_joined",
            "basis": "not_joined",
            "news": "not_connected",
        },
        "summary": summary,
        "greeks": greeks,
        "positions": positions,
        "hedge": hedge(&view["hedge"]),
    });
    // Optional headlines must never displace required portfolio evidence.
    if view["public_news"]["provider"] == "Oggregator" {
        data["inputs"]["news"] = view["public_news"].clone();
        if serde_json::to_vec(&data)
            .map_err(|_| "context_serialization_failed")?
            .len()
            > MAX_CONTEXT_BYTES
        {
            data["inputs"]["news"] = json!("omitted_size_limit");
        }
    }
    if serde_json::to_vec(&data)
        .map_err(|_| "context_serialization_failed")?
        .len()
        > MAX_CONTEXT_BYTES
    {
        return Err("context_too_large");
    }

    // Reactions are timestamped observations. Their updates do not change headline identity.
    if data["inputs"]["news"].is_object()
        && let Some(windows) = view["headline_windows"].as_object()
    {
        let mut selected = serde_json::Map::new();
        for headline in data["inputs"]["news"]["unverified_headlines"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if let Some(key) = headline["cursor"].as_str()
                && let Some(window) = windows.get(key)
            {
                selected.insert(key.to_owned(), window.clone());
            }
        }
        if !selected.is_empty() {
            data["headline_windows"] = Value::Object(selected);
            if serde_json::to_vec(&data)
                .map_err(|_| "context_serialization_failed")?
                .len()
                > MAX_CONTEXT_BYTES
            {
                data.as_object_mut()
                    .ok_or("context_serialization_failed")?
                    .remove("headline_windows");
            }
        }
    }
    let mut evidence_keys = Vec::new();
    for path in ["summary", "greeks", "hedge"] {
        collect_evidence(path, &data[path], &mut evidence_keys);
    }
    evidence_keys.push("positions".into());
    Ok(Context {
        data,
        exposure_key,
        as_of_wall_ms: now_wall_ms,
        delta,
        margin_pct,
        pnl,
        evidence_keys,
    })
}

fn finite_number(value: &Value) -> Option<f64> {
    value.as_f64().filter(|number| number.is_finite())
}

fn with_numbers(value: &Value, keys: &[&str], mut object: Value) -> Value {
    for &key in keys {
        let field = &value[key];
        object[key] = if finite_number(field).is_some() {
            field.clone()
        } else {
            Value::Null
        };
    }
    object
}

fn known_label<'a>(value: &'a Value, allowed: &[&str]) -> Option<&'a str> {
    value.as_str().filter(|text| allowed.contains(text))
}

fn instrument(value: &Value) -> Option<&str> {
    value.as_str().filter(|text| {
        !text.is_empty()
            && text.len() <= 96
            && text.as_bytes()[0].is_ascii_alphanumeric()
            && text
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"-._".contains(&byte))
    })
}

fn position(value: &Value) -> Result<Value, &'static str> {
    if value["stale"].as_bool() != Some(false) {
        return Err("position_stale_or_unavailable");
    }
    let name = instrument(&value["instrument"]).ok_or("invalid_position_instrument")?;
    let kind = known_label(&value["kind"], &["option", "perpetual", "other"])
        .ok_or("invalid_position_kind")?;
    if finite_number(&value["quantity"]).is_none() {
        return Err("invalid_position_quantity");
    }
    let underlying = match &value["underlying"] {
        Value::Null => None,
        value => Some(instrument(value).ok_or("invalid_position_underlying")?),
    };
    let data = json!({
        "instrument": name,
        "underlying": underlying,
        "kind": kind,
        "option_right": known_label(&value["option_right"], &["call", "put"]),
        "expiry": value["expiry"].as_u64(),
        "quantity": value["quantity"],
        "greek_source": known_label(&value["greek_source"], POSITION_GREEK_SOURCES),
        "stale": false,
    });
    Ok(with_numbers(value, POSITION_AMOUNTS, data))
}

fn aggregate_greeks(value: &Value) -> Value {
    let data = json!({
        "underlying": known_label(&value["underlying"], &["BTC"]),
        "index": finite_number(&value["index"]),
        "status": known_label(&value["status"], &["ready", "partial", "unavailable"]),
        "source": known_label(&value["source"], &[
            "portfolio", "portfolio_with_calculated_forward_black76", "unavailable",
        ]),
    });
    with_numbers(value, GREEK_AMOUNTS, data)
}

fn hedge(value: &Value) -> Value {
    let reason = value["reason"].as_str().filter(|text| {
        EPISODE_REASONS.contains(text)
            || text
                .strip_prefix("Observed accounting: ")
                .and_then(|text| {
                    text.strip_suffix(
                        ". Funding and exit costs are unverified; no profit exit is armed.",
                    )
                    .or_else(|| text.strip_suffix(". Automatic trading is disabled."))
                })
                .is_some_and(|label| EPISODE_ERRORS.contains(&label))
    });
    let data = json!({
        "state": known_label(&value["state"], &["observing", "flat", "awaiting_sync", "blocked"]),
        "journal_status": known_label(&value["journal_status"], &["starting", "durable", "error"]),
        "history_status": known_label(&value["history_status"], &[
            "awaiting_flat", "flat", "pending_reconciliation", "mark_unavailable", "observing", "incomplete",
        ]),
        "reason": reason,
        "history_continuous": value["history_continuous"].as_bool(),
        "reconciled": value["reconciled"].as_bool(),
        "valuation_fresh": value["valuation_fresh"].as_bool(),
        "shadow_exit": shadow_exit(&value["shadow_exit"]),
    });
    with_numbers(
        value,
        &[
            "inventory",
            "max_inventory",
            "realized_pnl",
            "unrealized_pnl",
            "fees",
            "worst_pnl",
            "observed_recovery_amount",
        ],
        data,
    )
}

fn shadow_exit(value: &Value) -> Value {
    if !value.is_object() {
        return Value::Null;
    }
    let observed = value["shadow_only"] == true
        && value["orders_enabled"] == false
        && value["basis"] == "observed_only";
    let stale = value["stale"].as_bool().filter(|_| observed);
    let costs = if stale == Some(false) {
        value
    } else {
        &Value::Null
    };
    let data = json!({
        "basis": observed.then_some("observed_only"),
        "stale": stale,
        "fill_completeness_certified": value["fill_completeness_certified"].as_bool(),
        "status": known_label(&value["status"], &[
            "awaiting_episode", "blocked", "awaiting_loss", "below_target", "awaiting_fresh_crossing",
            "proposed", "already_proposed",
        ]),
        "reasons": known_labels(&value["reasons"], SHADOW_REASONS, FUNDING_SOURCES, 24),
        "execution_blockers": known_labels(&value["execution_blockers"], EXECUTION_BLOCKERS, &[], 8),
        "funding_source": known_label(&costs["funding_source"], FUNDING_SOURCES),
        "fee_source": known_label(&costs["fee_source"], &[
            "Published Delta 1 fee ceiling, raised to any higher observed or configured rate.",
            "Operator-configured shadow estimate. Account fee schedule unverified.",
            "Account taker fee not configured.",
        ]),
        "whole_close": close_cost(&costs["whole_close"]),
        "clip": close_cost(&costs["clip"]),
        "margin": shadow_margin(&costs["margin"]),
    });
    with_numbers(
        costs,
        &[
            "clip_quantity",
            "max_slippage_bps",
            "net_pnl",
            "net_liquidation_pnl",
            "recovery_target",
            "provisional_recovery",
            "funding",
            "realised_funding",
            "unrealised_funding",
            "session_fees",
            "average_entry_price",
            "fee_rate_bps",
            "whole_quantity",
        ],
        data,
    )
}

fn known_labels<'a>(
    value: &'a Value,
    first: &[&str],
    second: &[&str],
    max: usize,
) -> Option<Vec<&'a str>> {
    let rows = value.as_array()?;
    let labels: Vec<_> = rows
        .iter()
        .filter_map(Value::as_str)
        .filter(|text| first.contains(text) || second.contains(text))
        .take(max)
        .collect();
    (!labels.is_empty()).then_some(labels)
}

fn close_cost(value: &Value) -> Value {
    if value.is_object() {
        with_numbers(
            value,
            &[
                "quantity",
                "buy_cost",
                "fee",
                "average_price",
                "impact_bps",
                "incremental_pnl",
                "remaining_inventory",
                "post_net_delta",
            ],
            json!({}),
        )
    } else {
        Value::Null
    }
}

fn shadow_margin(value: &Value) -> Value {
    if !value.is_object() {
        return Value::Null;
    }
    with_numbers(
        value,
        &[
            "required",
            "available",
            "equity",
            "post_required",
            "post_available",
            "post_equity",
        ],
        json!({"status": known_label(&value["status"], &["waiting", "pass", "blocked"]),
            "basis":known_label(&value["basis"], &["conservative_venue_buyback_bound"])}),
    )
}

fn collect_evidence(path: &str, value: &Value, evidence: &mut Vec<String>) {
    match value {
        Value::Object(fields) => {
            for (key, value) in fields {
                collect_evidence(&format!("{path}.{key}"), value, evidence);
            }
        }
        Value::Null => {}
        _ => evidence.push(path.into()),
    }
}

fn greek_availability(value: &Value) -> [bool; 6] {
    std::array::from_fn(|index| !value[GREEK_AMOUNTS[index]].is_null())
}

fn exposure_key(
    scope_key: &str,
    activity_generation: u64,
    positions: &[Value],
    greeks: &Value,
) -> Result<String, &'static str> {
    let instruments: Vec<_> = positions
        .iter()
        .map(|position| {
            let qty = finite_number(&position["quantity"]).unwrap_or_default();
            let qty = if qty == 0.0 { 0.0 } else { qty };
            (
                &position["instrument"],
                &position["underlying"],
                &position["kind"],
                &position["option_right"],
                &position["expiry"],
                qty.to_bits(),
                &position["greek_source"],
                greek_availability(position),
            )
        })
        .collect();
    let key = serde_json::to_vec(&(
        scope_key,
        activity_generation,
        instruments,
        &greeks["source"],
        greek_availability(greeks),
    ))
    .map_err(|_| "exposure_serialization_failed")?;
    Ok(format!("{:x}", Sha256::digest(key)))
}

/// Detect material changes for notifications. These defaults are not trading limits.
pub(crate) fn changed(previous: &Context, current: &Context) -> Option<&'static str> {
    if previous.exposure_key != current.exposure_key {
        Some("exposure_changed")
    } else if material_move(previous.delta, current.delta, 0.02) {
        Some("delta_changed")
    } else if material_move(previous.margin_pct, current.margin_pct, 5.0) {
        Some("margin_changed")
    } else if material_move(previous.pnl, current.pnl, 10.0) {
        Some("pnl_changed")
    } else {
        None
    }
}

fn material_move(previous: Option<f64>, current: Option<f64>, threshold: f64) -> bool {
    match (previous, current) {
        (Some(previous), Some(current)) => {
            let movement = (current - previous).abs();
            // Account marks and Greeks arrive as binary floats. Include a threshold
            // landing one rounding step below its decimal representation.
            movement >= threshold
                || (movement > 0.0
                    && threshold - movement <= f64::EPSILON * previous.abs().max(current.abs()))
        }
        (None, None) => false,
        _ => true,
    }
}

impl Context {
    pub(crate) fn add_etf_flows(&mut self, flows: Value) {
        self.data["inputs"]["sosovalue"] = flows;
        if serde_json::to_vec(&self.data).is_ok_and(|v| v.len() <= MAX_CONTEXT_BYTES) {
            self.evidence_keys.push("inputs.sosovalue".into());
        } else if let Some(inputs) = self.data["inputs"].as_object_mut() {
            inputs.remove("sosovalue");
        }
    }
}

/// Verify that an in-flight response still refers to current dashboard evidence.
pub(crate) fn compatible(original: &Context, current: &Context) -> bool {
    changed(original, current).is_none()
        && original.data["inputs"]["sosovalue"] == current.data["inputs"]["sosovalue"]
        && original.data["inputs"]["news"] == current.data["inputs"]["news"]
        && original
            .evidence_keys
            .iter()
            .all(|key| current.evidence_keys.contains(key))
}

/// Validate the display-only contract and the provider's citations against its input.
pub(crate) fn validate_reply(content: &Value, context: &Context) -> Result<Advice, &'static str> {
    let reply = Advice::deserialize(content).map_err(|_| "invalid_advice_schema")?;
    if !bounded_text(&reply.title, 160)
        || !bounded_text(&reply.body, 4_000)
        || !matches!(reply.severity.as_str(), "info" | "warning" | "critical")
        || !matches!(
            reply.stance.as_str(),
            "wait" | "review_hedge" | "review_risk"
        )
        || reply.scenarios.len() > 3
        || reply.uncertainties.len() > 8
        || reply.scenarios.iter().any(|scenario| {
            !bounded_text(&scenario.condition, 250) || !bounded_text(&scenario.consequence, 400)
        })
        || reply
            .uncertainties
            .iter()
            .any(|text| !bounded_text(text, 300))
    {
        return Err("invalid_advice_content");
    }
    if !(1..=12).contains(&reply.evidence_keys.len())
        || reply.evidence_keys.iter().enumerate().any(|(index, key)| {
            !context.evidence_keys.contains(key) || reply.evidence_keys[..index].contains(key)
        })
    {
        return Err("invalid_advice_evidence");
    }
    Ok(reply)
}

fn bounded_text(text: &str, max_bytes: usize) -> bool {
    text.len() <= max_bytes && !text.trim().is_empty() && !text.chars().any(char::is_control)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dashboard_state::DashboardState;

    const NOW: u64 = 1_796_659_200_000;

    fn live_view() -> Value {
        DashboardState::demo(NOW).view(NOW)
    }

    fn context(view: &Value) -> Context {
        build(view, "private-account-scope", 1, NOW).unwrap()
    }

    fn reply() -> Value {
        json!({
            "title": "Review net BTC delta",
            "body": "The fresh snapshot reports positive net BTC delta.",
            "severity": "info",
            "stance": "wait",
            "evidence_keys": ["greeks.delta", "positions"],
            "scenarios": [{"condition": "If BTC falls", "consequence": "Positive delta could contribute a mark-to-market loss."}],
            "uncertainties": ["Funding is unavailable."],
        })
    }

    #[test]
    fn sosovalue_is_citable_only_while_present_and_fits_the_budget() {
        let mut original = context(&live_view());
        let mut current = context(&live_view());
        original.add_etf_flows(json!({"BTC":[{"date":"2026-12-11","net_inflow_usd":42}]}));
        assert!(
            original
                .evidence_keys
                .iter()
                .any(|k| k == "inputs.sosovalue")
        );
        assert!(!compatible(&original, &current));
        current.add_etf_flows(json!("x".repeat(MAX_CONTEXT_BYTES)));
        assert!(current.data["inputs"].get("sosovalue").is_none());
        assert!(
            !current
                .evidence_keys
                .iter()
                .any(|k| k == "inputs.sosovalue")
        );
    }

    #[test]
    fn context_projects_the_dashboard_without_identifiers_or_raw_rows() {
        let mut view = live_view();
        view["account_label"] = json!("secret-account");
        view["connection"]["last_error"] = json!("secret-endpoint");
        view["instance_id"] = json!("secret-dashboard");
        view["control_token"] = json!("secret-token");
        view["positions"][0]["raw"] = json!({"value": "secret-position"});
        view["hedge"]["reason"] = json!("secret-reason");
        view["hedge"]["shadow_exit"] = json!({
            "status": "blocked",
            "basis": "observed_only",
            "shadow_only": true,
            "orders_enabled": false,
            "stale": false,
            "reasons": ["unverified funding", "secret-shadow-reason"],
            "execution_blockers": ["fill history uncertified", "secret-blocker"],
            "proposal": {"id": "secret-order", "side": "buy", "quantity": 1},
            "clip": {"buy_cost": 25.0, "fee": null, "order_id": "secret-order"},
        });
        let context = context(&view);
        assert_eq!(context.data["greeks"]["delta"], 0.25);
        assert_eq!(context.data["positions"].as_array().unwrap().len(), 3);
        let shadow = &context.data["hedge"]["shadow_exit"];
        assert_eq!(shadow["reasons"], json!(["unverified funding"]));
        assert_eq!(
            shadow["execution_blockers"],
            json!(["fill history uncertified"])
        );
        assert_eq!(shadow["clip"]["buy_cost"], 25.0);
        assert!(shadow["clip"]["fee"].is_null());
        let serialized = context.data.to_string();
        for sentinel in [
            "secret-",
            "private-account-scope",
            "demo-order",
            "activity",
            "proposal",
        ] {
            assert!(!serialized.contains(sentinel), "unexpected {sentinel}");
        }
    }

    #[test]
    fn context_keeps_reported_zeroes_and_preserves_missing_inputs() {
        let context = context(&live_view());
        assert_eq!(context.as_of_wall_ms, NOW);
        assert_eq!(context.data["summary"]["fees"], 0.0);
        assert!(context.data["summary"]["funding"].is_null());
        assert!(context.data["summary"]["equity"].is_null());
        assert!(
            context
                .evidence_keys
                .iter()
                .any(|key| key == "summary.fees")
        );
        assert!(
            !context
                .evidence_keys
                .iter()
                .any(|key| key == "summary.funding")
        );
        assert_eq!(context.data["inputs"]["opening_range"], "not_joined");
        assert_eq!(context.data["inputs"]["news"], "not_connected");
    }

    #[test]
    fn headline_comparisons_are_scoped_and_do_not_invalidate_inflight_advice() {
        let mut view = live_view();
        view["public_news"] =
            json!({"provider":"Oggregator","unverified_headlines":[{"cursor":"c2"}]});
        let before = context(&view);
        view["headline_windows"] = json!({"c1":{"old":true},"c2":{"arrival":{"speed_z":1.5}}});
        let after = context(&view);
        assert_eq!(
            after.data["headline_windows"],
            json!({"c2":{"arrival":{"speed_z":1.5}}})
        );
        assert!(compatible(&before, &after));
        view["headline_windows"]["c2"] = json!("x".repeat(MAX_CONTEXT_BYTES));
        let limited = context(&view);
        assert!(limited.data.get("headline_windows").is_none());
        assert_eq!(limited.data["inputs"]["news"], view["public_news"]);
    }

    #[test]
    fn headlines_are_optional_and_never_trigger_hedge_calls() {
        let mut view = live_view();
        let baseline = context(&view);
        view["public_news"] =
            json!({"provider":"Oggregator","unverified_headlines":[{"text":"wire report"}]});
        let fresh = context(&view);
        assert_eq!(fresh.data["inputs"]["news"], view["public_news"]);
        assert_eq!(changed(&baseline, &fresh), None);
        assert!(!compatible(&fresh, &baseline));
        view["public_news"]["unverified_headlines"][0]["text"] =
            json!("x".repeat(MAX_CONTEXT_BYTES));
        assert_eq!(context(&view).data["inputs"]["news"], "omitted_size_limit");
    }

    #[test]
    fn exposure_key_ignores_position_order_revision_prices_and_daily_marks() {
        let mut view = live_view();
        let original = context(&view);
        view["revision"] = json!(77);
        view["daily_marks"] = json!([{ "amount": 999999.0 }]);
        view["greeks"]["index"] = json!(81000.0);
        view["positions"][0]["mark_price"] = json!(3.2);
        view["positions"].as_array_mut().unwrap().reverse();
        let current = context(&view);
        assert!(compatible(&original, &current));
    }

    #[test]
    fn exposure_key_invalidates_manual_activity_account_changes_and_quantity_updates() {
        let mut view = live_view();
        let original = context(&view);
        let manual_activity = build(&view, "private-account-scope", 2, NOW).unwrap();
        let new_account = build(&view, "another-account-scope", 1, NOW).unwrap();
        view["positions"][0]["quantity"] = json!(-0.5);
        let new_quantity = context(&view);
        for update in [&manual_activity, &new_account, &new_quantity] {
            assert_eq!(changed(&original, update), Some("exposure_changed"));
            assert!(!compatible(&original, update));
        }
    }

    #[test]
    fn build_rejects_disconnected_stale_and_malformed_evidence() {
        let mut view = live_view();
        view["connection"]["activity"] = json!("connecting");
        assert_eq!(
            build(&view, "scope", 1, NOW).unwrap_err(),
            "account_or_activity_not_live"
        );
        view["connection"]["activity"] = json!("live");
        view["connection"]["account_age_ms"] = json!(15_001);
        assert_eq!(
            build(&view, "scope", 1, NOW).unwrap_err(),
            "account_age_unavailable_or_stale"
        );
        view["connection"]["account_age_ms"] = json!(0);
        view["positions"][0]["stale"] = json!(true);
        assert_eq!(
            build(&view, "scope", 1, NOW).unwrap_err(),
            "position_stale_or_unavailable"
        );
        view["positions"][0]["stale"] = json!(false);
        view["positions"][0]["quantity"] = json!("0.5");
        assert_eq!(
            build(&view, "scope", 1, NOW).unwrap_err(),
            "invalid_position_quantity"
        );
        view["positions"][0]["quantity"] = json!(0.5);
        view["positions"][0]["instrument"] = json!("Inject\ntext");
        assert_eq!(
            build(&view, "scope", 1, NOW).unwrap_err(),
            "invalid_position_instrument"
        );
    }

    #[test]
    fn build_caps_position_count_and_serialized_context() {
        let mut view = live_view();
        let row = view["positions"][0].clone();
        view["positions"] = json!(vec![&row; 33]);
        assert_eq!(
            build(&view, "scope", 1, NOW).unwrap_err(),
            "too_many_positions"
        );
        view["positions"] = Value::Array(
            (0..32)
                .map(|index| {
                    let mut row = row.clone();
                    row["instrument"] = json!(format!("BTC-{}-{index}", "0".repeat(80)));
                    for &key in POSITION_AMOUNTS {
                        row[key] = json!(-0.12345678901234567);
                    }
                    row
                })
                .collect(),
        );
        assert_eq!(
            build(&view, "scope", 1, NOW).unwrap_err(),
            "context_too_large"
        );
    }

    #[test]
    fn stale_shadow_costs_are_removed_even_if_a_projection_retains_numbers() {
        let mut view = live_view();
        view["hedge"]["shadow_exit"]["stale"] = json!(true);
        view["hedge"]["shadow_exit"]["provisional_recovery"] = json!(20.0);
        let context = context(&view);
        assert!(context.data["hedge"]["shadow_exit"]["provisional_recovery"].is_null());
    }

    #[test]
    fn notification_thresholds_and_unknown_amounts_invalidate_in_flight_advice() {
        let mut view = live_view();
        view["greeks"]["delta"] = json!(0.10);
        view["summary"]["margin_utilization_pct"] = json!(10.0);
        view["summary"]["unrealized_pnl"] = json!(20.0);
        let baseline = context(&view);
        view["greeks"]["delta"] = json!(0.12);
        assert_eq!(changed(&baseline, &context(&view)), Some("delta_changed"));
        view["greeks"]["delta"] = json!(0.101);
        view["summary"]["margin_utilization_pct"] = json!(15.0);
        assert_eq!(changed(&baseline, &context(&view)), Some("margin_changed"));
        view["summary"]["margin_utilization_pct"] = json!(11.0);
        view["summary"]["unrealized_pnl"] = json!(30.0);
        assert_eq!(changed(&baseline, &context(&view)), Some("pnl_changed"));
        view["summary"]["unrealized_pnl"] = Value::Null;
        assert!(!compatible(&baseline, &context(&view)));
    }

    #[test]
    fn validator_requires_known_observed_evidence() {
        let context = context(&live_view());
        assert!(validate_reply(&reply(), &context).is_ok());
        for invalid in [
            "summary.funding",
            "activity.order_id",
            "external.news",
            "hedge.proposal",
        ] {
            let mut model = reply();
            model["evidence_keys"] = json!([invalid]);
            assert_eq!(
                validate_reply(&model, &context).unwrap_err(),
                "invalid_advice_evidence"
            );
        }
    }

    #[test]
    fn validator_rejects_order_parameters_tool_calls_and_unknown_stances() {
        let context = context(&live_view());
        for forbidden in ["action", "quantity", "tool_calls"] {
            let mut model = reply();
            model[forbidden] = json!("buy");
            assert_eq!(
                validate_reply(&model, &context).unwrap_err(),
                "invalid_advice_schema"
            );
        }
        let mut model = reply();
        model["scenarios"][0]["quantity"] = json!(0.01);
        assert_eq!(
            validate_reply(&model, &context).unwrap_err(),
            "invalid_advice_schema"
        );
        model = reply();
        model["stance"] = json!("market_buy");
        assert_eq!(
            validate_reply(&model, &context).unwrap_err(),
            "invalid_advice_content"
        );
    }
}
