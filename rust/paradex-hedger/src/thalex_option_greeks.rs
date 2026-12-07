//! Explicit model completion of Greeks absent from a native option ticker.

use hedger_core::option_greeks::{ForwardOptionInput, forward_option_greeks};
use hedger_core::portfolio::{Greeks, OptionRight};
use serde_json::{Value, json};

pub(crate) fn resolve(
    ticker: &Value,
    instrument: Option<&Value>,
    source_ns: Option<u64>,
    native: Greeks,
) -> (Greeks, Value) {
    let Some((input, index)) = inputs(ticker, instrument, source_ns) else {
        return (
            native,
            json!({"status":"unavailable", "reason":"missing_or_invalid_model_inputs"}),
        );
    };
    let Ok(model) = forward_option_greeks(&input) else {
        return (
            native,
            json!({"status":"unavailable", "reason":"invalid_model_domain"}),
        );
    };
    // Reported IV is rounded. Reject a material convention/input mismatch,
    // rather than silently combining unrelated native and model sensitivities.
    if !native
        .delta
        .is_some_and(|delta| (delta - model.delta).abs() <= 1e-4)
    {
        return (
            native,
            json!({"status":"unavailable", "reason":"native_model_delta_mismatch", "model_delta":model.delta}),
        );
    }
    let greeks = Greeks {
        delta: native.delta,
        gamma: native.gamma.or(Some(model.gamma)),
        vega: native.vega.or(Some(model.vega_per_vol_point)),
        theta: native.theta.or(Some(model.theta_per_day)),
    };
    let source = |present: bool| {
        if present {
            "venue"
        } else {
            "calculated_forward_black76"
        }
    };
    (
        greeks,
        json!({
            "status":"calculated",
            "model":"black76_forward_zero_discount",
            "year_days":365.25,
            "time_basis":"venue_mark_timestamp",
            "forward":input.forward,
            "strike":input.strike,
            "iv":input.volatility,
            "seconds_to_expiry":input.seconds_to_expiry,
            "index":index,
            "model_delta":model.delta,
            "model_price":model.model_price,
            "field_sources": {
                "delta":"venue",
                "gamma":source(native.gamma.is_some()),
                "vega":source(native.vega.is_some()),
                "theta":source(native.theta.is_some()),
            },
            "units": {"delta":"underlying_units", "gamma":"underlying_delta_per_forward_price_unit", "vega":"quote_per_vol_point", "theta":"quote_per_day"},
        }),
    )
}

fn inputs(
    ticker: &Value,
    instrument: Option<&Value>,
    source_ns: Option<u64>,
) -> Option<(ForwardOptionInput, Option<f64>)> {
    let instrument = instrument?;
    if instrument["type"].as_str()? != "option" || instrument["base_currency"].as_str()? != "USD" {
        return None;
    }
    let right = match instrument["option_type"].as_str()? {
        "call" => OptionRight::Call,
        "put" => OptionRight::Put,
        _ => return None,
    };
    let expiry = instrument["expiration_timestamp"]
        .as_u64()?
        .checked_mul(1_000_000_000)?;
    let seconds_to_expiry = expiry.checked_sub(source_ns?)? as f64 / 1_000_000_000.0;
    let input = ForwardOptionInput {
        forward: number(&ticker["forward"])?,
        strike: number(&instrument["strike_price"])?,
        volatility: number(&ticker["iv"])?,
        seconds_to_expiry,
        right,
    };
    let index = number(&ticker["index"]).filter(|index| *index > 0.0);
    Some((input, index))
}

fn number(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse().ok())
        .filter(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ticker() -> Value {
        json!({"forward":47886.14803128338,"index":47614.386666666665,"iv":0.65797,"delta":0.5234593803675911})
    }

    fn instrument() -> Value {
        json!({"type":"option","option_type":"call","base_currency":"USD","strike_price":50000,"expiration_timestamp":1806048000_u64})
    }

    #[test]
    fn native_delta_and_complete_model_greeks_are_distinguished() {
        let native = Greeks {
            delta: Some(0.5234593803675911),
            ..Greeks::default()
        };
        let (greeks, evidence) = resolve(
            &ticker(),
            Some(&instrument()),
            Some(1796674474604929200),
            native,
        );
        assert_eq!(greeks.delta, native.delta);
        assert!(greeks.gamma.unwrap() > 0.0);
        assert!(greeks.vega.unwrap() > 0.0);
        assert!(greeks.theta.unwrap() < 0.0);
        assert_eq!(
            evidence["field_sources"]["gamma"],
            "calculated_forward_black76"
        );
    }

    #[test]
    fn absent_inputs_or_delta_disagreement_leave_missing_greeks_unknown() {
        let native = Greeks {
            delta: Some(0.9),
            ..Greeks::default()
        };
        assert!(resolve(&ticker(), None, Some(1), native).0.gamma.is_none());
        let (greeks, evidence) = resolve(
            &ticker(),
            Some(&instrument()),
            Some(1796674474604929200),
            native,
        );
        assert!(greeks.gamma.is_none());
        assert_eq!(evidence["reason"], "native_model_delta_mismatch");
    }

    #[test]
    fn expired_contract_does_not_gain_derived_greeks() {
        let (greeks, _) = resolve(
            &ticker(),
            Some(&instrument()),
            Some(1806048000000000000),
            Greeks::default(),
        );
        assert!(greeks.gamma.is_none());
    }
}
