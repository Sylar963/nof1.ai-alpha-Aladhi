//! Read-only depth projection for the dedicated Paradex delta socket.

use hedger_core::paradex_book::{
    ParadexBook, ParadexBookLevel, ParadexBookPackage, ParadexBookUpdate,
};
use serde_json::Value;
use std::num::NonZeroUsize;

pub(crate) struct ParadexShadow {
    book: ParadexBook,
    pub(crate) invalid_updates: u64,
}

impl ParadexShadow {
    pub(crate) fn new(capacity: NonZeroUsize) -> Self {
        Self {
            book: ParadexBook::new(capacity),
            invalid_updates: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.book.reset();
    }

    pub(crate) fn observe(&mut self, row: &Value) {
        let result = parse_update(row).and_then(|(package, sequence, bids, asks)| {
            self.book
                .observe(ParadexBookUpdate {
                    package,
                    sequence,
                    bids: &bids,
                    asks: &asks,
                })
                .map(|_| ())
                .map_err(|_| ())
        });
        if result.is_err() {
            self.book.reset();
            self.invalid_updates += 1;
        }
    }

    pub(crate) fn view(&self) -> (Option<u64>, Option<(ParadexBookLevel, ParadexBookLevel)>) {
        (self.book.sequence(), self.book.best_bid_ask())
    }
}

fn parse_update(
    row: &Value,
) -> Result<
    (
        ParadexBookPackage,
        u64,
        Vec<ParadexBookLevel>,
        Vec<ParadexBookLevel>,
    ),
    (),
> {
    let payload = row.get("payload").ok_or(())?;
    let package = match payload.get("pkg_type").and_then(Value::as_str) {
        Some("SNAPSHOT") => ParadexBookPackage::Snapshot,
        Some("DELTA") => ParadexBookPackage::Delta,
        _ => return Err(()),
    };
    let sequence = payload.get("seq_no").and_then(Value::as_u64).ok_or(())?;
    let bids = parse_levels(payload.get("bids").ok_or(())?)?;
    let asks = parse_levels(payload.get("asks").ok_or(())?)?;
    Ok((package, sequence, bids, asks))
}

fn parse_levels(value: &Value) -> Result<Vec<ParadexBookLevel>, ()> {
    let values = value.as_array().ok_or(())?;
    if values.len() > 4096 {
        return Err(());
    }
    values
        .iter()
        .map(|item| {
            let pair = item.as_array().ok_or(())?;
            if pair.len() != 2 {
                return Err(());
            }
            let price_mantissa = fixed_8(pair[0].as_str().ok_or(())?).ok_or(())?;
            let size_mantissa = fixed_8(pair[1].as_str().ok_or(())?).ok_or(())?;
            Ok(ParadexBookLevel {
                price_mantissa,
                size_mantissa,
            })
        })
        .collect()
}

fn fixed_8(value: &str) -> Option<i64> {
    if value.starts_with(['+', '-']) || value.contains(['e', 'E']) {
        return None;
    }
    let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
    if whole.is_empty()
        || fraction.len() > 8
        || !whole.bytes().all(|c| c.is_ascii_digit())
        || !fraction.bytes().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let whole = whole.parse::<i64>().ok()?;
    let scale = 10_i64.pow(u32::try_from(8 - fraction.len()).ok()?);
    let fraction = if fraction.is_empty() {
        0
    } else {
        fraction.parse::<i64>().ok()?
    };
    whole
        .checked_mul(100_000_000)?
        .checked_add(fraction.checked_mul(scale)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn exact_mantissas_and_consecutive_delta_project_best_prices() {
        let mut shadow = ParadexShadow::new(NonZeroUsize::new(4096).unwrap());
        shadow.observe(&json!({"payload":{"pkg_type":"SNAPSHOT","seq_no":10,"bids":[["60414.60000000","0.00057000"]],"asks":[["60530.00000000","0.00048000"]]}}));
        shadow.observe(&json!({"payload":{"pkg_type":"DELTA","seq_no":11,"bids":[["60415.00000001","0.00010000"]],"asks":[]}}));
        let (sequence, best) = shadow.view();
        assert_eq!(sequence, Some(11));
        assert_eq!(best.unwrap().0.price_mantissa, 6_041_500_000_001);
    }

    #[test]
    fn skipped_delta_invalidates_shadow() {
        let mut shadow = ParadexShadow::new(NonZeroUsize::new(4096).unwrap());
        shadow.observe(&json!({"payload":{"pkg_type":"SNAPSHOT","seq_no":10,"bids":[],"asks":[]}}));
        shadow.observe(&json!({"payload":{"pkg_type":"DELTA","seq_no":12,"bids":[],"asks":[]}}));
        assert_eq!(shadow.view().0, None);
        assert_eq!(shadow.invalid_updates, 1);
    }
}
