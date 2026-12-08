//! Conservative normalization of private Thalex evidence for the shared ledger.

use crate::Result;
use crate::account_profit::{AccountLedgerRow, AccountProfit};
use crate::decimal::{decimal_parts, scaled_integer};
use crate::thalex_account::{ThalexSnapshot, trade_identity};
use hedger_core::hedge_ledger::{FillAttribution, HedgeFill, HedgeLedgerSnapshot};
use hedger_core::hedge_policy::HedgeSide;
use hedger_core::hedge_profit::{ProfitConfig, ProfitScope};
use hedger_core::portfolio::Provenance;
use hedger_core::profit_exit_risk::ExitRiskLimits;
use serde_json::{Value, json};

pub(crate) struct ThalexProfit {
    config: ProfitConfig,
    pipeline: AccountProfit,
    version: u64,
}

impl ThalexProfit {
    pub(crate) fn new(config: ProfitConfig, limits: Option<ExitRiskLimits>) -> Result<Self> {
        Ok(Self {
            pipeline: AccountProfit::new(config.clone(), limits)?,
            config,
            version: 0,
        })
    }

    pub(crate) fn observe(&mut self, snapshot: &ThalexSnapshot) -> Result<Value> {
        if snapshot.observation.account != self.config.scope.account
            || self.config.scope.market != crate::thalex_account::PERP_INSTRUMENT
        {
            return Err("private account does not match profit observer configuration".into());
        }
        self.version = self
            .version
            .checked_add(1)
            .ok_or("account shadow version exhausted")?;
        let position = match &snapshot.perp_position {
            Some(position) => atoms(&position["position"], 9)
                .ok_or("perpetual position is not exact in base units")?,
            None => 0,
        };
        let orders =
            u32::try_from(snapshot.open_orders.len()).map_err(|_| "too many account orders")?;
        let (fills, rejected) = normalize_fills(snapshot, &self.config.scope);
        let row = AccountLedgerRow {
            now_ns: snapshot.completed_received_ns,
            account: snapshot.observation.clone(),
            snapshot: HedgeLedgerSnapshot {
                scope: self.config.scope.clone(),
                provenance: snapshot.observation.provenance,
                version: self.version,
                position_base: position,
                outstanding_orders: orders,
                account_complete: true,
                // Exhausting paginated history does not prove a live fill
                // watermark. In particular, net-zero round trips can be absent.
                fills_complete: false,
                manual_action: false,
                funding_quote: None,
                valuation: None,
            },
            fills,
        };
        Ok(json!({
            "pipeline": self.pipeline.observe(&row)?,
            "normalization": {
                "accepted_trade_rows": row.fills.len(),
                "rejected_trade_rows": rejected,
                "history_pagination": snapshot.recent_trades.status,
                "fill_watermark_available": false,
                "episode_funding_available": false,
                "close_cost_bound_available": false,
                "metadata_matches_config": metadata_matches(snapshot, &self.config),
                "waiting_for": "certified_fill_stream_and_episode_costs",
            },
            "orders_enabled": false,
        }))
    }
}

fn metadata_matches(snapshot: &ThalexSnapshot, config: &ProfitConfig) -> bool {
    snapshot.perp_instrument.as_ref().is_some_and(|instrument| {
        atoms(&instrument.value["volume_tick_size"], 9) == Some(config.lot_step_base)
            && atoms(&instrument.value["min_order_amount"], 9) == Some(config.min_order_base)
    })
}

fn normalize_fills(snapshot: &ThalexSnapshot, scope: &ProfitScope) -> (Vec<HedgeFill>, usize) {
    let mut rejected = 0;
    let mut fills: Vec<_> = snapshot
        .recent_trades
        .rows
        .iter()
        .zip(&snapshot.recent_trades.row_received_ns)
        .filter_map(|(row, &received_ns)| {
            let fill = normalize_fill(
                row,
                scope,
                received_ns,
                snapshot.observation.provenance.session,
            );
            if fill.is_none() {
                rejected += 1;
            }
            fill
        })
        .collect();
    fills.sort_by(|left, right| {
        left.provenance
            .source_ns
            .cmp(&right.provenance.source_ns)
            .then_with(|| left.id.cmp(&right.id))
    });
    (fills, rejected)
}

fn normalize_fill(
    row: &Value,
    scope: &ProfitScope,
    received_ns: u64,
    session: u64,
) -> Option<HedgeFill> {
    if row["instrument_name"].as_str()? != scope.market {
        return None;
    }
    let side = match row["direction"].as_str()? {
        "buy" => HedgeSide::Buy,
        "sell" => HedgeSide::Sell,
        _ => return None,
    };
    let quantity = atoms(&row["amount"], 9).filter(|amount| *amount > 0)?;
    let price = atoms(&row["price"], 6).filter(|price| *price > 0)?;
    let fee = atoms(&row["fee"], 6).filter(|fee| *fee >= 0);
    Some(HedgeFill {
        scope: scope.clone(),
        id: trade_identity(row)?,
        side,
        quantity_base: quantity,
        price_quote: price,
        fee_quote: fee,
        provenance: Provenance {
            session,
            sequence: None,
            received_ns,
            source_ns: u64::try_from(atoms(&row["time"], 9)?).ok(),
        },
        // This backend has not submitted any orders. An arbitrary client ID or
        // bot label in venue data cannot establish ownership by this bot.
        attribution: FillAttribution::Unknown,
    })
}

pub(crate) fn atoms(value: &Value, places: i32) -> Option<i64> {
    let text = match value {
        Value::String(value) => value.clone(),
        Value::Number(value) => value.to_string(),
        _ => return None,
    };
    let (text, negative) = text
        .strip_prefix('-')
        .map_or((text.as_str(), false), |text| (text, true));
    let (coefficient, exponent) = match text.split_once(['e', 'E']) {
        Some((coefficient, exponent)) => (coefficient, exponent.parse::<i32>().ok()?),
        None => (text, 0),
    };
    let (whole, fraction) = decimal_parts(coefficient)?;
    let places = places.checked_add(exponent)?;
    let unsigned = if places >= 0 {
        scaled_integer(whole, fraction, u32::try_from(places).ok()?)?
    } else {
        let integer = scaled_integer(whole, fraction, 0)?;
        let divisor = 10_u128.checked_pow(places.unsigned_abs())?;
        if !integer.is_multiple_of(divisor) {
            return None;
        }
        integer / divisor
    };
    let signed = i128::try_from(unsigned).ok()?;
    i64::try_from(if negative {
        signed.checked_neg()?
    } else {
        signed
    })
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hedger_core::portfolio::AccountKey;

    #[test]
    fn exact_units_handle_signed_exponents_and_reject_sub_atom_precision() {
        assert_eq!(atoms(&json!("-0.010000000"), 9), Some(-10_000_000));
        assert_eq!(atoms(&json!("1e-2"), 9), Some(10_000_000));
        assert_eq!(atoms(&json!("0.0100000001"), 9), None);
        assert_eq!(atoms(&json!("1e1000000"), 9), None);
    }

    #[test]
    fn native_fill_identity_fee_and_origin_are_preserved_without_guessing() {
        let scope = ProfitScope {
            account: AccountKey {
                venue: "thalex-testnet".into(),
                account: "synthetic".into(),
            },
            market: "BTC-PERPETUAL".into(),
            quote_currency: "USD".into(),
        };
        let row = json!({"instrument_name":"BTC-PERPETUAL","trade_id":"t1","order_id":"o1","direction":"sell","amount":"0.1","price":"100000.10","fee":"1.5","time":"1796600000.5","client_order_id":123});
        let fill = normalize_fill(&row, &scope, 10, 1).unwrap();
        assert_eq!(fill.quantity_base, 100_000_000);
        assert_eq!(fill.price_quote, 100_000_100_000);
        assert_eq!(fill.fee_quote, Some(1_500_000));
        assert_eq!(fill.attribution, FillAttribution::Unknown);
    }
}
