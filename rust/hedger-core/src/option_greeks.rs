//! Zero-rate Black–76 pricing and sensitivities for European forward options.

pub use crate::portfolio::OptionRight;

const DAYS_PER_YEAR: f64 = 365.25;
const SECONDS_PER_YEAR: f64 = DAYS_PER_YEAR * 86_400.0;

/// Inputs for a single unit of a European option on a forward.
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardOptionInput {
    /// Forward price for the option's expiry, in quote currency per underlying unit.
    pub forward: f64,
    /// Strike in the same units as the forward.
    pub strike: f64,
    /// Annualized implied volatility as a fraction, e.g. `0.60` for 60%.
    pub volatility: f64,
    /// Expiry timestamp minus the valuation timestamp, in seconds.
    pub seconds_to_expiry: f64,
    /// Call or put.
    pub right: OptionRight,
}

/// Model price and sensitivities for one long unit of the option.
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardGreeks {
    /// Price derivative with respect to the forward, in underlying units.
    pub delta: f64,
    /// Change in delta per unit of forward price.
    pub gamma: f64,
    /// Price change in quote currency per one percentage point of implied volatility.
    pub vega_per_vol_point: f64,
    /// Price change in quote currency per elapsed calendar day, holding forward and IV fixed.
    pub theta_per_day: f64,
    /// Undiscounted option price in quote currency.
    pub model_price: f64,
}

/// An input or arithmetic result outside the domain of the model.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum GreekError {
    /// The forward is nonpositive or nonfinite.
    #[error("forward must be finite and positive")]
    InvalidForward,
    /// The strike is nonpositive or nonfinite.
    #[error("strike must be finite and positive")]
    InvalidStrike,
    /// Annualized volatility is nonpositive or nonfinite.
    #[error("volatility must be finite and positive")]
    InvalidVolatility,
    /// The option is expired or its time to expiry is nonfinite.
    #[error("time to expiry must be finite and positive")]
    InvalidTimeToExpiry,
    /// A model intermediate or result is outside the supported numeric range.
    #[error("option inputs are outside the model's numeric range")]
    OutsideNumericRange,
}

/// Computes Black–76 with zero discounting and a 365.25-day year.
///
/// # Errors
///
/// Returns [`GreekError`] for nonpositive or nonfinite inputs, or if the
/// calculation cannot represent the volatility scale or a finite result.
pub fn forward_option_greeks(input: &ForwardOptionInput) -> Result<ForwardGreeks, GreekError> {
    let ForwardOptionInput {
        forward,
        strike,
        volatility,
        seconds_to_expiry,
        right,
    } = *input;

    for (value, error) in [
        (forward, GreekError::InvalidForward),
        (strike, GreekError::InvalidStrike),
        (volatility, GreekError::InvalidVolatility),
        (seconds_to_expiry, GreekError::InvalidTimeToExpiry),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(error);
        }
    }

    let sqrt_years = seconds_to_expiry.sqrt() / SECONDS_PER_YEAR.sqrt();
    let total_volatility = volatility * sqrt_years;
    if !total_volatility.is_finite() || total_volatility == 0.0 {
        return Err(GreekError::OutsideNumericRange);
    }

    let moneyness = forward / strike;
    let log_moneyness = if moneyness.is_normal() {
        moneyness.ln()
    } else {
        forward.ln() - strike.ln()
    };
    let scaled_moneyness = log_moneyness / total_volatility;
    let d1 = scaled_moneyness + total_volatility / 2.0;
    let d2 = scaled_moneyness - total_volatility / 2.0;
    let density = normal_density(d1);

    let (delta, model_price, intrinsic_value) = match right {
        OptionRight::Call => {
            let delta = normal_cdf(d1);
            (
                delta,
                forward * delta - strike * normal_cdf(d2),
                forward - strike,
            )
        }
        OptionRight::Put => {
            let delta_magnitude = normal_cdf(-d1);
            (
                -delta_magnitude,
                strike * normal_cdf(-d2) - forward * delta_magnitude,
                strike - forward,
            )
        }
    };
    let greeks = ForwardGreeks {
        delta,
        gamma: density / total_volatility / forward,
        vega_per_vol_point: (forward * density) * (sqrt_years / 100.0),
        theta_per_day: -(forward * density) * (volatility / (2.0 * DAYS_PER_YEAR)) / sqrt_years,
        // Roundoff in the CDF can otherwise price a deep ITM option below parity.
        model_price: model_price.max(intrinsic_value).max(0.0),
    };
    if [
        greeks.delta,
        greeks.gamma,
        greeks.vega_per_vol_point,
        greeks.theta_per_day,
        greeks.model_price,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        Ok(greeks)
    } else {
        Err(GreekError::OutsideNumericRange)
    }
}

fn normal_density(x: f64) -> f64 {
    (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt()
}

// Abramowitz and Stegun 26.2.17, absolute CDF error below 7.5e-8.
fn normal_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.231_641_9 * x.abs());
    let polynomial =
        ((((1.330_274_429 * t - 1.821_255_978) * t + 1.781_477_937) * t - 0.356_563_782) * t
            + 0.319_381_530)
            * t;
    let tail = normal_density(x) * polynomial;
    if x < 0.0 { tail } else { 1.0 - tail }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ATM_CALL: ForwardOptionInput = ForwardOptionInput {
        forward: 100.0,
        strike: 100.0,
        volatility: 0.20,
        seconds_to_expiry: SECONDS_PER_YEAR,
        right: OptionRight::Call,
    };

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected} ± {tolerance}, got {actual}"
        );
    }

    #[test]
    fn matches_one_year_atm_call_reference() {
        let greeks = forward_option_greeks(&ATM_CALL).unwrap();
        assert_close(greeks.delta, 0.539_827_837_277, 7.5e-8);
        assert_close(greeks.gamma, 0.019_847_627_374, 1e-12);
        assert_close(greeks.vega_per_vol_point, 0.396_952_547_477, 1e-12);
        assert_close(greeks.theta_per_day, -0.010_867_968_446, 1e-12);
        assert_close(greeks.model_price, 7.965_567_455_406, 1.5e-5);
    }

    #[test]
    fn call_and_put_satisfy_zero_rate_parity() {
        let call = ForwardOptionInput {
            forward: 110.0,
            ..ATM_CALL
        };
        let call_greeks = forward_option_greeks(&call).unwrap();
        let put_greeks = forward_option_greeks(&ForwardOptionInput {
            right: OptionRight::Put,
            ..call
        })
        .unwrap();

        assert_close(
            call_greeks.model_price - put_greeks.model_price,
            10.0,
            1e-12,
        );
        assert_close(call_greeks.delta - put_greeks.delta, 1.0, 1e-15);
        assert_eq!(call_greeks.gamma, put_greeks.gamma);
        assert_eq!(
            call_greeks.vega_per_vol_point,
            put_greeks.vega_per_vol_point
        );
        assert_eq!(call_greeks.theta_per_day, put_greeks.theta_per_day);
    }

    #[test]
    fn sensitivities_match_finite_differences() {
        let greeks = forward_option_greeks(&ATM_CALL).unwrap();
        let bump_forward = |amount| {
            forward_option_greeks(&ForwardOptionInput {
                forward: ATM_CALL.forward + amount,
                ..ATM_CALL
            })
            .unwrap()
        };
        let up = bump_forward(0.1);
        let down = bump_forward(-0.1);
        assert_close(
            greeks.delta,
            (up.model_price - down.model_price) / 0.2,
            2e-5,
        );
        assert_close(greeks.gamma, (up.delta - down.delta) / 0.2, 1e-6);

        let bump_volatility = |amount| {
            forward_option_greeks(&ForwardOptionInput {
                volatility: ATM_CALL.volatility + amount,
                ..ATM_CALL
            })
            .unwrap()
            .model_price
        };
        assert_close(
            greeks.vega_per_vol_point,
            bump_volatility(0.005) - bump_volatility(-0.005),
            1e-5,
        );

        let bump_time = |seconds| {
            forward_option_greeks(&ForwardOptionInput {
                seconds_to_expiry: ATM_CALL.seconds_to_expiry + seconds,
                ..ATM_CALL
            })
            .unwrap()
            .model_price
        };
        assert_close(
            greeks.theta_per_day,
            bump_time(-43_200.0) - bump_time(43_200.0),
            1e-7,
        );
    }

    #[test]
    fn rejects_invalid_inputs_including_expired_options() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for (input, error) in [
                (
                    ForwardOptionInput {
                        forward: value,
                        ..ATM_CALL
                    },
                    GreekError::InvalidForward,
                ),
                (
                    ForwardOptionInput {
                        strike: value,
                        ..ATM_CALL
                    },
                    GreekError::InvalidStrike,
                ),
                (
                    ForwardOptionInput {
                        volatility: value,
                        ..ATM_CALL
                    },
                    GreekError::InvalidVolatility,
                ),
                (
                    ForwardOptionInput {
                        seconds_to_expiry: value,
                        ..ATM_CALL
                    },
                    GreekError::InvalidTimeToExpiry,
                ),
            ] {
                assert_eq!(forward_option_greeks(&input), Err(error));
            }
        }
    }
}
