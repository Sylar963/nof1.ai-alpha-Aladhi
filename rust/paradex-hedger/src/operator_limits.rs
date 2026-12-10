//! Explicit operator risk budgets for the read-only dashboard.

use std::collections::BTreeMap;
use std::env::{self, VarError};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::thalex_profit::atoms;

const CAPITAL: &str = "HEDGER_ACCOUNT_CAPITAL_USD";
const LOSS: &str = "HEDGER_MAX_LOSS_USD";
const TARGET: &str = "HEDGER_PROFIT_TARGET_USD";
const UTILIZATION: &str = "HEDGER_MAX_MARGIN_UTILIZATION_PCT";
const INITIAL: &str = "HEDGER_INITIAL_ORDER_BTC";
const INVENTORY: &str = "HEDGER_MAX_INVENTORY_BTC";
const MULTIPLIER: &str = "HEDGER_SCALE_MULTIPLIER";
const NAMES: [&str; 7] = [
    CAPITAL,
    LOSS,
    TARGET,
    UTILIZATION,
    INITIAL,
    INVENTORY,
    MULTIPLIER,
];
const MAX_ENV_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug)]
pub(crate) struct OperatorLimits {
    pub(crate) capital_quote: i64,
    pub(crate) max_loss_quote: i64,
    pub(crate) profit_target_quote: i64,
    /// None disables the operator utilization cap; venue margin rules still apply.
    pub(crate) max_utilization_bps: Option<i64>,
    pub(crate) sizing: Option<SizingLimits>,
}

#[derive(Clone, Debug)]
pub(crate) struct SizingLimits {
    pub(crate) initial_base: i64,
    pub(crate) max_inventory_base: i64,
    pub(crate) multiplier: u32,
}

impl SizingLimits {
    /// Additions are doubled independently of existing inventory and clipped to its cap.
    fn ladder(&self) -> Vec<f64> {
        let mut inventory = 0_i64;
        let mut next = self.initial_base;
        let mut ladder = Vec::new();
        while inventory < self.max_inventory_base && ladder.len() < 64 {
            let addition = next.min(self.max_inventory_base - inventory);
            ladder.push(addition as f64 / 1_000_000_000.0);
            inventory += addition;
            next = next.saturating_mul(i64::from(self.multiplier));
        }
        ladder
    }
}

impl OperatorLimits {
    pub(crate) fn load(path: Option<&Path>) -> Result<Option<Self>, &'static str> {
        let mut bytes = Zeroizing::new(Vec::new());
        if let Some(path) = path {
            if !fs::metadata(path).is_ok_and(|metadata| metadata.is_file()) {
                return Err("Could not read operator limit environment file");
            }
            File::open(path)
                .map_err(|_| "Could not read operator limit environment file")?
                .take((MAX_ENV_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .map_err(|_| "Could not read operator limit environment file")?;
            if bytes.len() > MAX_ENV_BYTES {
                return Err("Operator limit environment file exceeds 64 KiB");
            }
        }
        let file = std::str::from_utf8(&bytes)
            .map_err(|_| "Operator limit environment file must be UTF-8")?;
        Self::from_settings(file, |name| match env::var(name) {
            Ok(value) => Ok(Some(Zeroizing::new(value))),
            Err(VarError::NotPresent) => Ok(None),
            Err(VarError::NotUnicode(_)) => Err("Operator limit must be UTF-8"),
        })
    }

    fn from_settings(
        file: &str,
        process: impl Fn(&str) -> Result<Option<Zeroizing<String>>, &'static str>,
    ) -> Result<Option<Self>, &'static str> {
        let defaults: BTreeMap<_, _> = file
            .trim_start_matches('\u{feff}')
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                let line = line.strip_prefix("export ").unwrap_or(line).trim_start();
                let (name, value) = line.split_once('=')?;
                NAMES
                    .contains(&name.trim())
                    .then_some((name.trim(), value.trim()))
            })
            .collect();
        let mut settings = BTreeMap::new();
        for name in NAMES {
            let value = match process(name)? {
                Some(value) => Some(value),
                None => defaults.get(name).map(|raw| literal(raw)).transpose()?,
            };
            if let Some(value) = value.filter(|value| !value.trim().is_empty()) {
                settings.insert(name, value);
            }
        }
        if settings.is_empty() {
            return Ok(None);
        }
        let amount = |name| {
            settings
                .get(name)
                .and_then(|value| atoms(&Value::String(value.trim().to_owned()), 6))
                .filter(|&amount| amount > 0)
                .ok_or("Set positive HEDGER_ACCOUNT_CAPITAL_USD, HEDGER_MAX_LOSS_USD and HEDGER_PROFIT_TARGET_USD (up to six decimal places)")
        };
        let capital_quote = amount(CAPITAL)?;
        let max_loss_quote = amount(LOSS)?;
        if max_loss_quote >= capital_quote {
            return Err("HEDGER_MAX_LOSS_USD must be less than account capital");
        }
        let utilization = settings
            .get(UTILIZATION)
            .map(|value| {
                atoms(&Value::String(value.trim().to_owned()), 2)
                    .filter(|value| (0..=10_000).contains(value))
                    .ok_or("HEDGER_MAX_MARGIN_UTILIZATION_PCT must be 0..100 with up to two decimal places; 0 disables the cap")
            })
            .transpose()?
            .unwrap_or(0);
        let sizing = if [INITIAL, INVENTORY, MULTIPLIER]
            .iter()
            .any(|name| settings.contains_key(name))
        {
            let base = |name| {
                settings.get(name)
                .and_then(|value| atoms(&Value::String(value.trim().to_owned()), 9))
                .filter(|&value| value > 0)
                .ok_or("Set positive HEDGER_INITIAL_ORDER_BTC and HEDGER_MAX_INVENTORY_BTC (up to nine decimal places)")
            };
            let initial_base = base(INITIAL)?;
            let max_inventory_base = base(INVENTORY)?;
            let multiplier = settings
                .get(MULTIPLIER)
                .and_then(|value| value.trim().parse::<u32>().ok())
                .filter(|value| (2..=16).contains(value))
                .ok_or("HEDGER_SCALE_MULTIPLIER must be an integer from 2 to 16")?;
            if initial_base > max_inventory_base {
                return Err("Initial order exceeds the inventory cap");
            }
            Some(SizingLimits {
                initial_base,
                max_inventory_base,
                multiplier,
            })
        } else {
            None
        };
        Ok(Some(Self {
            capital_quote,
            max_loss_quote,
            profit_target_quote: amount(TARGET)?,
            max_utilization_bps: (utilization > 0).then_some(utilization),
            sizing,
        }))
    }

    pub(crate) fn view(&self) -> Value {
        let usd = |value: i64| value as f64 / 1_000_000.0;
        json!({
            "account_capital_usd":usd(self.capital_quote),
            "max_loss_usd":usd(self.max_loss_quote),
            "equity_floor_usd":usd(self.capital_quote - self.max_loss_quote),
            "profit_target_usd":usd(self.profit_target_quote),
            "max_margin_utilization_pct":self.max_utilization_bps.map_or(0.0, |value| value as f64 / 100.0),
            "margin_cap_enabled":self.max_utilization_bps.is_some(),
            "loss_basis":"equity_from_configured_capital",
            "scaling_policy":"Faster into winners; slower into losers. Entry and scaling triggers are not configured.",
            "sizing":self.sizing.as_ref().map(|sizing| json!({
                "initial_order_btc":sizing.initial_base as f64 / 1_000_000_000.0,
                "max_inventory_btc":sizing.max_inventory_base as f64 / 1_000_000_000.0,
                "scale_multiplier":sizing.multiplier,
                "addition_ladder_btc":sizing.ladder(),
                "trigger_status":"not_configured",
            })),
            "automatic_execution":false,
        })
    }
}

fn literal(raw: &str) -> Result<Zeroizing<String>, &'static str> {
    let value = if let Some(quote @ ('\'' | '"')) = raw.chars().next() {
        let (value, tail) = raw[1..]
            .split_once(quote)
            .ok_or("Invalid quoted operator limit")?;
        if !tail.trim().is_empty() && !tail.trim().starts_with('#') {
            return Err("Invalid quoted operator limit");
        }
        value
    } else {
        let comment = raw.char_indices().find_map(|(index, character)| {
            (character == '#' && (index == 0 || raw[..index].ends_with(char::is_whitespace)))
                .then_some(index)
        });
        raw[..comment.unwrap_or(raw.len())].trim_end()
    };
    Ok(Zeroizing::new(value.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETTINGS: &str =
        "HEDGER_ACCOUNT_CAPITAL_USD=1200\nHEDGER_MAX_LOSS_USD=150\nHEDGER_PROFIT_TARGET_USD=250\n";

    #[test]
    fn zero_disables_utilization_and_preserves_the_requested_budget() {
        let limits = OperatorLimits::from_settings(
            &format!("{SETTINGS}HEDGER_MAX_MARGIN_UTILIZATION_PCT=0"),
            |_| Ok(None),
        )
        .unwrap()
        .unwrap();
        assert_eq!(limits.max_utilization_bps, None);
        assert_eq!(limits.view()["equity_floor_usd"], 1050.0);
        assert_eq!(limits.view()["profit_target_usd"], 250.0);
    }

    #[test]
    fn process_overrides_file_with_exact_percent_and_literal_quotes() {
        let limits = OperatorLimits::from_settings(
            &format!("\u{feff}export {SETTINGS}HEDGER_MAX_MARGIN_UTILIZATION_PCT='80.25' # cap"),
            |name| Ok((name == TARGET).then(|| Zeroizing::new("300".into()))),
        )
        .unwrap()
        .unwrap();
        assert_eq!(limits.max_utilization_bps, Some(8025));
        assert_eq!(limits.profit_target_quote, 300_000_000);
    }

    #[test]
    fn doubling_additions_clip_the_last_order_to_the_inventory_cap() {
        let limits = OperatorLimits::from_settings(
            &format!("{SETTINGS}HEDGER_INITIAL_ORDER_BTC=0.01\nHEDGER_MAX_INVENTORY_BTC=0.2\nHEDGER_SCALE_MULTIPLIER=2"),
            |_| Ok(None),
        ).unwrap().unwrap();
        assert_eq!(
            limits.sizing.unwrap().ladder(),
            vec![0.01, 0.02, 0.04, 0.08, 0.05]
        );
    }

    #[test]
    fn incomplete_sizing_or_an_initial_order_above_the_cap_is_rejected() {
        for sizing in [
            "HEDGER_INITIAL_ORDER_BTC=0.01",
            "HEDGER_INITIAL_ORDER_BTC=0.3\nHEDGER_MAX_INVENTORY_BTC=0.2\nHEDGER_SCALE_MULTIPLIER=2",
            "HEDGER_INITIAL_ORDER_BTC=0.01\nHEDGER_MAX_INVENTORY_BTC=0.2\nHEDGER_SCALE_MULTIPLIER=0",
        ] {
            assert!(
                OperatorLimits::from_settings(&format!("{SETTINGS}{sizing}"), |_| Ok(None))
                    .is_err()
            );
        }
    }

    #[test]
    fn missing_invalid_or_excessive_limits_fail_instead_of_becoming_defaults() {
        for file in [
            "HEDGER_ACCOUNT_CAPITAL_USD=1200".to_owned(),
            SETTINGS.replace("150", "1200"),
            SETTINGS.replace("150", "-150"),
            SETTINGS.replace("250", "NaN"),
            SETTINGS.replace("250", "0.0000001"),
            format!("{SETTINGS}HEDGER_MAX_MARGIN_UTILIZATION_PCT=-1"),
            format!("{SETTINGS}HEDGER_MAX_MARGIN_UTILIZATION_PCT=100.01"),
            format!("{SETTINGS}HEDGER_MAX_MARGIN_UTILIZATION_PCT='0'garbage"),
        ] {
            assert!(OperatorLimits::from_settings(&file, |_| Ok(None)).is_err());
        }
        assert!(
            OperatorLimits::from_settings("OTHER_SECRET=irrelevant", |_| Ok(None))
                .unwrap()
                .is_none()
        );
    }
}
