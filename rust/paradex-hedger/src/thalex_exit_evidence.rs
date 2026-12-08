//! Read-only Thalex evidence for shadow buyback estimates.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::decimal::{decimal_parts, scaled_integer};
use crate::thalex_account::{PERP_INSTRUMENT, ThalexRpcObservation, ThalexSnapshot, unix_time_ns};
use crate::thalex_profit::atoms;

const MAX_BOOK_LEVELS: usize = 4_096;
const QUOTE_PLACES: i32 = 6;
const BASE_PLACES: i32 = 9;
const FUNDING_PLACES: i32 = 18;
const NS_PER_HOUR: u64 = 3_600_000_000_000;
const NS_PER_DAY: u64 = 24 * NS_PER_HOUR;
const SETTLEMENT_OFFSET_NS: u64 = 8 * NS_PER_HOUR;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ExitEvidenceReason {
    BookUnavailable,
    BookTimestampInvalid,
    BookMalformed,
    BookEmpty,
    InstrumentUnavailable,
    InstrumentMalformed,
    AccountTakerFeeScheduleUnverified,
    PostFillMarginUnverified,
    PerpetualFundingRowMissing,
    PerpetualFundingRowInvalid,
    PerpetualFundingPrecisionUnavailable,
    EpisodeFundingRequiresFlatBaseline,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitEvidence {
    pub(crate) as_of_wall_ns: Option<u64>,
    pub(crate) book: Result<ExitBook, ExitEvidenceReason>,
    pub(crate) instrument: Result<ExitInstrument, ExitEvidenceReason>,
    pub(crate) funding: ExitFundingEvidence,
    pub(crate) close_fee_rate_ppm: Option<u64>,
    pub(crate) close_fee_reason: ExitEvidenceReason,
    pub(crate) post_fill_margin_reason: ExitEvidenceReason,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitBook {
    pub(crate) asks: Vec<ExitBookLevel>,
    pub(crate) best_bid_quote_micros: i64,
    pub(crate) best_ask_quote_micros: i64,
    pub(crate) source_wall_ns: u64,
    pub(crate) received_wall_ns: u64,
    pub(crate) received_ns: u64,
    /// Age from the last venue book update to completion of the snapshot.
    pub(crate) age_ns: u64,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitBookLevel {
    pub(crate) price_quote_micros: i64,
    /// Outright amount. Implied cross-instrument liquidity is excluded.
    pub(crate) quantity_base_nanos: i64,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitInstrument {
    pub(crate) lot_base_nanos: i64,
    pub(crate) min_base_nanos: i64,
    pub(crate) tick_quote_micros: i64,
    pub(crate) max_base_nanos: Option<i64>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitFundingEvidence {
    pub(crate) account_received_wall_ns: u64,
    /// The scheduled 08:00 UTC session boundary corresponding to account receipt.
    pub(crate) session_start_wall_ns: Option<u64>,
    pub(crate) position_base_nanos: Option<i64>,
    pub(crate) realised_perpetual_funding_quote_attos: Option<i128>,
    pub(crate) unrealised_perpetual_funding_quote_attos: Option<i128>,
    pub(crate) latest_settlement: Option<ExitFundingSettlement>,
    pub(crate) reason: ExitEvidenceReason,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitFundingSettlement {
    pub(crate) source_wall_ns: u64,
    pub(crate) received_ns: u64,
    /// Perpetual funding realised for the instrument across the settled session.
    pub(crate) realised_funding_quote_attos: Option<i128>,
}

pub(crate) fn normalize_snapshot(snapshot: &ThalexSnapshot) -> ExitEvidence {
    let book_as_of_wall_ns = snapshot.perp_book.as_ref().and_then(|book| {
        wall_at_completion(
            snapshot.completed_received_ns,
            book.received_ns,
            book.received_wall_ns,
        )
    });
    let as_of_wall_ns = book_as_of_wall_ns.or_else(|| {
        wall_at_completion(
            snapshot.completed_received_ns,
            snapshot.account_received_ns,
            snapshot.account_received_wall_ns,
        )
    });
    let instrument = normalize_instrument(snapshot.perp_instrument.as_ref());
    let book = normalize_book(
        snapshot.perp_book.as_ref(),
        book_as_of_wall_ns,
        instrument.as_ref().ok(),
    );
    let latest_settlement = snapshot
        .daily_marks
        .rows
        .iter()
        .zip(&snapshot.daily_marks.row_received_ns)
        .filter(|(row, _)| row["instrument_name"] == PERP_INSTRUMENT)
        .filter_map(|(row, &received_ns)| {
            let source_wall_ns = unix_time_ns(&row["time"])?;
            (source_wall_ns <= snapshot.account_received_wall_ns).then(|| ExitFundingSettlement {
                source_wall_ns,
                received_ns,
                realised_funding_quote_attos: funding_attos(&row["realized_funding_pnl"]),
            })
        })
        .max_by_key(|mark| mark.source_wall_ns);
    ExitEvidence {
        as_of_wall_ns,
        book,
        instrument,
        funding: normalize_funding(
            snapshot.perp_position.as_ref(),
            snapshot.account_received_wall_ns,
            latest_settlement,
        ),
        close_fee_rate_ppm: None,
        close_fee_reason: ExitEvidenceReason::AccountTakerFeeScheduleUnverified,
        // private/required_margin_for_order models inserting an open order.
        post_fill_margin_reason: ExitEvidenceReason::PostFillMarginUnverified,
    }
}

fn wall_at_completion(completed_ns: u64, received_ns: u64, received_wall_ns: u64) -> Option<u64> {
    received_wall_ns.checked_add(completed_ns.checked_sub(received_ns)?)
}

fn normalize_instrument(
    raw: Option<&ThalexRpcObservation>,
) -> Result<ExitInstrument, ExitEvidenceReason> {
    let instrument = &raw.ok_or(ExitEvidenceReason::InstrumentUnavailable)?.value;
    let malformed = ExitEvidenceReason::InstrumentMalformed;
    if instrument["instrument_name"] != PERP_INSTRUMENT {
        return Err(malformed);
    }
    let lot_base_nanos = positive_atoms(&instrument["volume_tick_size"], BASE_PLACES)
        .ok_or(malformed)?;
    let min_base_nanos =
        positive_atoms(&instrument["min_order_amount"], BASE_PLACES).ok_or(malformed)?;
    let tick_quote_micros = positive_atoms(&instrument["tick_size"], QUOTE_PLACES).ok_or(malformed)?;
    if min_base_nanos < lot_base_nanos || min_base_nanos % lot_base_nanos != 0 {
        return Err(malformed);
    }
    Ok(ExitInstrument {
        lot_base_nanos,
        min_base_nanos,
        tick_quote_micros,
        // The venue instrument response has no instrument-level maximum quantity.
        max_base_nanos: None,
    })
}

fn normalize_book(
    raw: Option<&ThalexRpcObservation>,
    as_of_wall_ns: Option<u64>,
    instrument: Option<&ExitInstrument>,
) -> Result<ExitBook, ExitEvidenceReason> {
    let book = raw.ok_or(ExitEvidenceReason::BookUnavailable)?;
    let malformed = ExitEvidenceReason::BookMalformed;
    if book
        .value
        .get("instrument_name")
        .is_some_and(|name| name != PERP_INSTRUMENT)
    {
        return Err(malformed);
    }
    let source_wall_ns = unix_time_ns(&book.value["time"])
        .filter(|time| *time != 0 && *time <= book.received_wall_ns)
        .ok_or(ExitEvidenceReason::BookTimestampInvalid)?;
    let age_ns = as_of_wall_ns
        .and_then(|wall| wall.checked_sub(source_wall_ns))
        .ok_or(ExitEvidenceReason::BookTimestampInvalid)?;
    let bids = book_levels(&book.value["bids"], false, instrument)?;
    let mut asks = book_levels(&book.value["asks"], true, instrument)?;
    let best_bid_quote_micros = bids.first().ok_or(ExitEvidenceReason::BookEmpty)?.price_quote_micros;
    let best_ask_quote_micros = asks.first().ok_or(ExitEvidenceReason::BookEmpty)?.price_quote_micros;
    if best_bid_quote_micros >= best_ask_quote_micros {
        return Err(malformed);
    }
    asks.retain(|level| level.quantity_base_nanos > 0);
    Ok(ExitBook {
        asks,
        best_bid_quote_micros,
        best_ask_quote_micros,
        source_wall_ns,
        received_wall_ns: book.received_wall_ns,
        received_ns: book.received_ns,
        age_ns,
    })
}

fn book_levels(
    side: &Value,
    ascending_price: bool,
    instrument: Option<&ExitInstrument>,
) -> Result<Vec<ExitBookLevel>, ExitEvidenceReason> {
    let malformed = ExitEvidenceReason::BookMalformed;
    let rows = side
        .as_array()
        .filter(|levels| levels.len() <= MAX_BOOK_LEVELS)
        .ok_or(malformed)?;
    let mut levels = Vec::with_capacity(rows.len());
    let mut previous_price = None;
    for row in rows {
        let Some([price, total, outright]) = row.as_array().map(Vec::as_slice) else {
            return Err(malformed);
        };
        let price_quote_micros = positive_atoms(price, QUOTE_PLACES).ok_or(malformed)?;
        let total = positive_atoms(total, BASE_PLACES).ok_or(malformed)?;
        let quantity_base_nanos = atoms(outright, BASE_PLACES)
            .filter(|outright| (0..=total).contains(outright))
            .ok_or(malformed)?;
        if previous_price.is_some_and(|previous| {
            if ascending_price {
                previous >= price_quote_micros
            } else {
                previous <= price_quote_micros
            }
        }) || instrument.is_some_and(|instrument| {
            price_quote_micros % instrument.tick_quote_micros != 0
                || quantity_base_nanos % instrument.lot_base_nanos != 0
        }) {
            return Err(malformed);
        }
        levels.push(ExitBookLevel {
            price_quote_micros,
            quantity_base_nanos,
        });
        previous_price = Some(price_quote_micros);
    }
    Ok(levels)
}

fn positive_atoms(value: &Value, places: i32) -> Option<i64> {
    atoms(value, places).filter(|value| *value > 0)
}

fn funding_attos(value: &Value) -> Option<i128> {
    let wire_number;
    let text = match value {
        Value::String(text) => text.as_str(),
        Value::Number(number) => {
            wire_number = number.to_string();
            &wire_number
        }
        _ => return None,
    };
    let (unsigned, negative) = text
        .strip_prefix('-')
        .map_or((text, false), |unsigned| (unsigned, true));
    let (coefficient, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((coefficient, exponent)) => (coefficient, exponent.parse::<i32>().ok()?),
        None => (unsigned, 0),
    };
    let (whole, fraction) = decimal_parts(coefficient)?;
    let places = FUNDING_PLACES.checked_add(exponent)?;
    let unsigned_attos = if let Ok(places) = u32::try_from(places) {
        scaled_integer(whole, fraction, places)?
    } else {
        let divisor = 10_u128.checked_pow(places.unsigned_abs())?;
        let integer = scaled_integer(whole, fraction, 0)?;
        if !integer.is_multiple_of(divisor) {
            return None;
        }
        integer / divisor
    };
    let attos = i128::try_from(unsigned_attos).ok()?;
    Some(if negative { -attos } else { attos })
}

fn normalize_funding(
    position: Option<&Value>,
    account_received_wall_ns: u64,
    latest_settlement: Option<ExitFundingSettlement>,
) -> ExitFundingEvidence {
    let session_start_wall_ns = account_received_wall_ns
        .checked_sub(SETTLEMENT_OFFSET_NS)
        .map(|since_epoch_offset| {
            account_received_wall_ns - (since_epoch_offset % NS_PER_DAY)
        });
    let perpetual = position.filter(|row| row["instrument_name"] == PERP_INSTRUMENT);
    let position_base_nanos = perpetual.and_then(|row| atoms(&row["position"], BASE_PLACES));
    let realised_perpetual_funding_quote_attos =
        perpetual.and_then(|row| funding_attos(&row["realised_perpetual_funding"]));
    // The account-breakdown schema separates this component from positional P&L.
    let unrealised_perpetual_funding_quote_attos =
        perpetual.and_then(|row| funding_attos(&row["unrealised_pnl_perpetual"]));
    let reason = match (position, perpetual, position_base_nanos) {
        (None, _, _) => ExitEvidenceReason::PerpetualFundingRowMissing,
        (_, None, _) | (_, _, None) => ExitEvidenceReason::PerpetualFundingRowInvalid,
        _ if realised_perpetual_funding_quote_attos.is_none()
            || unrealised_perpetual_funding_quote_attos.is_none() =>
        {
            ExitEvidenceReason::PerpetualFundingPrecisionUnavailable
        }
        _ => ExitEvidenceReason::EpisodeFundingRequiresFlatBaseline,
    };
    ExitFundingEvidence {
        account_received_wall_ns,
        session_start_wall_ns,
        position_base_nanos,
        realised_perpetual_funding_quote_attos,
        unrealised_perpetual_funding_quote_attos,
        latest_settlement,
        reason,
    }
}
