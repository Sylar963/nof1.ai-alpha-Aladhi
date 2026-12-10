//! Conservative filled-buyback margin bounds from the venue's order scenarios.

use serde::{Deserialize, Serialize};

use crate::thalex_account::ThalexSnapshot;
use crate::thalex_exit_evidence::quote_micros;
use crate::thalex_profit::atoms;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MarginProjection {
    pub(crate) quantity_base: i64,
    pub(crate) limit_price_quote: i64,
    pub(crate) required_quote: i64,
    pub(crate) equity_quote: i64,
    pub(crate) available_quote: i64,
    pub(crate) fee_bound_quote: i64,
    pub(crate) received_wall_ns: u64,
}

pub(crate) fn project(snapshot: &ThalexSnapshot, fee_ppb: i64) -> Option<MarginProjection> {
    let observation = snapshot.perp_margin.as_ref()?;
    if snapshot
        .completed_received_ns
        .checked_sub(observation.received_ns)?
        > 15_000_000_000
    {
        return None;
    }
    let quantity = observation.value["quantity_base"]
        .as_i64()
        .filter(|value| *value > 0)?;
    let limit = observation.value["limit_price_quote"]
        .as_i64()
        .filter(|value| *value > 0)?;
    let position = atoms(&snapshot.perp_position.as_ref()?["position"], 9)?;
    if position.checked_neg()? != quantity || fee_ppb < 0 {
        return None;
    }
    let venue = &observation.value["venue"];
    let current = quote_micros(&venue["current"]["required_margin"], true)?;
    let buy = quote_micros(&venue["with_buy"]["required_margin"], true)?;
    if current < 0 || buy < 0 {
        return None;
    }
    // For a non-flipping reduction of a short linear perpetual, roll contingency
    // cannot increase. In each loss scenario the venue either includes the buy
    // (adverse branch) or omits its beneficial P&L. Its order IMR therefore bounds
    // the filled reduction's IMR from above; it is not an exact filled margin.
    // https://thalex.com/trading-information/portfolio-margin
    let required = current.max(buy);
    let equity = quote_micros(&snapshot.raw_account["margin"], false)?;
    let mark = snapshot
        .perp_ticker
        .as_ref()
        .and_then(|ticker| quote_micros(&ticker.value["mark_price"], false))
        .filter(|value| *value > 0)?;
    let index = snapshot
        .perp_ticker
        .as_ref()
        .and_then(|ticker| quote_micros(&ticker.value["index"], true))
        .filter(|value| *value > 0)?;
    let lot = snapshot
        .perp_instrument
        .as_ref()
        .and_then(|instrument| atoms(&instrument.value["volume_tick_size"], 9))
        .filter(|value| *value > 0)?;
    if quantity % lot != 0 {
        return None;
    }
    let per_lot = (i128::from(index.max(limit))
        .checked_mul(i128::from(lot))?
        .checked_mul(i128::from(fee_ppb))?
        .checked_add(1_000_000_000_000_000_000 - 1)?)
        / 1_000_000_000_000_000_000;
    let per_lot = ((per_lot + 99) / 100 * 100).max(100);
    let fee = i64::try_from(per_lot.checked_mul(i128::from(quantity / lot))?).ok()?;
    let impact = i64::try_from(
        (i128::from(limit.saturating_sub(mark).max(0)) * i128::from(quantity) + 999_999_999)
            / 1_000_000_000,
    )
    .ok()?;
    let post_equity = equity.checked_sub(impact)?.checked_sub(fee)?;
    Some(MarginProjection {
        quantity_base: quantity,
        limit_price_quote: limit,
        required_quote: required,
        equity_quote: post_equity,
        available_quote: post_equity.checked_sub(required)?,
        fee_bound_quote: fee,
        received_wall_ns: observation.received_wall_ns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thalex_account::ThalexRpcObservation;
    use serde_json::json;

    fn snapshot() -> ThalexSnapshot {
        let mut snapshot = crate::thalex_reconcile::tests::native_snapshot();
        let observation = |value| ThalexRpcObservation {
            value,
            received_ns: 1_500_000_000,
            received_wall_ns: snapshot.account_received_wall_ns + 500_000_000,
            mark: None,
        };
        snapshot.perp_instrument = Some(observation(json!({"volume_tick_size":"0.0001"})));
        snapshot.perp_margin = Some(observation(
            json!({"quantity_base":20_000_000,"limit_price_quote":100_100_000_000_i64,
            "venue":{"current":{"required_margin":100},"with_buy":{"required_margin":140}}}),
        ));
        let ticker = &mut snapshot.perp_ticker.as_mut().unwrap().value;
        ticker["mark_price"] = json!(100000);
        ticker["index"] = json!(100000);
        snapshot
    }

    #[test]
    fn venue_bound_deducts_adverse_execution_and_fragmented_fee_costs() {
        let result = project(&snapshot(), 500_000).unwrap();
        assert_eq!(result.required_quote, 140_000_000);
        assert_eq!(result.fee_bound_quote, 1_020_000);
        assert_eq!(result.equity_quote, 1_196_980_000);
        assert_eq!(result.available_quote, 1_056_980_000);
    }

    #[test]
    fn changed_inventory_stale_responses_and_invalid_scenarios_cannot_publish_a_bound() {
        let mut snapshot = snapshot();
        snapshot.perp_margin.as_mut().unwrap().value["quantity_base"] = json!(10_000_000);
        assert!(project(&snapshot, 500_000).is_none());
        snapshot.perp_margin.as_mut().unwrap().value["quantity_base"] = json!(20_000_000);
        snapshot.perp_margin.as_mut().unwrap().value["venue"]["with_buy"]["required_margin"] =
            json!(-1);
        assert!(project(&snapshot, 500_000).is_none());
        snapshot.completed_received_ns = 50_000_000_000;
        assert!(project(&snapshot, 500_000).is_none());
    }
}
