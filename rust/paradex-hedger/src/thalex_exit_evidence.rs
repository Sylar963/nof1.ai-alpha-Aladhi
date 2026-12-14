//! Read-only Thalex evidence for shadow buyback estimates.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::decimal::{decimal_parts, scaled_integer};
use crate::thalex_account::{PERP_INSTRUMENT, ThalexRpcObservation, ThalexSnapshot, unix_time_ns};
use crate::thalex_profit::atoms;

const MAX_BOOK_LEVELS: usize = 4_096;
const QUOTE_PLACES: i32 = 6;
const BASE_PLACES: i32 = 9;
const QUOTE_ATTO_PLACES: i32 = 18;
const NS_PER_HOUR: u64 = 3_600_000_000_000;
const NS_PER_DAY: u64 = 24 * NS_PER_HOUR;
const SETTLEMENT_OFFSET_NS: u64 = 8 * NS_PER_HOUR;
const MAX_OBSERVATION_AGE_NS: u64 = 15_000_000_000;
const QUOTE_ATTOS_PER_MICRO: i128 = 1_000_000_000_000;
const PUBLISHED_TRADE_FEE_MINIMUM_QUOTE_MICROS: i64 = 100;
const SHADOW_FEE_QUANTUM_QUOTE_MICROS: i64 = 100;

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
    PerpetualFundingReceiptsStale,
    PerpetualFundingReceiptsUncorrelated,
    PerpetualFundingSessionMismatch,
    PerpetualFundingPrecisionUnavailable,
    FlatFundingBaseline,
    EpisodeFundingRequiresFlatBaseline,
    AtomicBreakdownFunding,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitEvidence {
    pub(crate) as_of_wall_ns: Option<u64>,
    pub(crate) book: Result<ExitBook, ExitEvidenceReason>,
    pub(crate) instrument: Result<ExitInstrument, ExitEvidenceReason>,
    pub(crate) funding: ExitFundingEvidence,
    /// BTC/USD index price at the last ticker mark, rounded up to quote micros.
    pub(crate) fee_basis_price_quote: Option<i64>,
    /// The published minimum per trade, independent of the account's fee tier.
    pub(crate) fee_minimum_quote_micros: i64,
    /// Conservative rounding increment for the shadow estimate.
    pub(crate) fee_quantum_quote_micros: i64,
    pub(crate) close_fee_rate_ppm: Option<u64>,
    pub(crate) close_fee_reason: ExitEvidenceReason,
    pub(crate) post_fill_margin_reason: ExitEvidenceReason,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitBook {
    pub(crate) asks: Vec<ExitBookLevel>,
    /// Sum of displayed ask sizes including implied liquidity, for diagnostics only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) displayed_ask_nanos: Option<i64>,
    pub(crate) best_bid_quote_micros: i64,
    pub(crate) best_ask_quote_micros: i64,
    pub(crate) source_wall_ns: u64,
    pub(crate) received_wall_ns: u64,
    pub(crate) received_ns: u64,
    /// Age from the last venue book update to completion of the snapshot.
    pub(crate) age_ns: u64,
}

impl ExitBook {
    pub(crate) fn outright_ask_nanos(&self) -> Option<i64> {
        self.asks
            .iter()
            .try_fold(0_i64, |sum, ask| sum.checked_add(ask.quantity_base_nanos))
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExitBookLevel {
    pub(crate) price_quote_micros: i64,
    /// Exit asks are outright only. Manual sell bids use total displayed size.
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
    pub(crate) portfolio_received_wall_ns: Option<u64>,
    /// The scheduled 08:00 UTC session boundary corresponding to account receipt.
    pub(crate) session_start_wall_ns: Option<u64>,
    pub(crate) position_base_nanos: Option<i64>,
    pub(crate) realised_perpetual_funding_quote_attos: Option<i128>,
    pub(crate) unrealised_perpetual_funding_quote_attos: Option<i128>,
    /// The exact funding components describe the same account observation.
    #[serde(default)]
    pub(crate) same_observation: bool,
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
    let account_as_of_wall_ns = wall_at_completion(
        snapshot.completed_received_ns,
        snapshot.account_received_ns,
        snapshot.account_received_wall_ns,
    );
    // Both clocks map monotonic completion to wall time. Use the later mapping
    // conservatively if the system clock moved between the two RPC receipts.
    let as_of_wall_ns = book_as_of_wall_ns.max(account_as_of_wall_ns);
    let instrument = normalize_instrument(snapshot.perp_instrument.as_ref());
    let book = normalize_book(
        snapshot.perp_book.as_ref(),
        as_of_wall_ns,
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
                realised_funding_quote_attos: quote_attos(&row["realized_funding_pnl"]),
            })
        })
        .max_by_key(|mark| mark.source_wall_ns);
    ExitEvidence {
        as_of_wall_ns,
        book,
        instrument,
        funding: normalize_funding(snapshot, latest_settlement),
        fee_basis_price_quote: normalize_fee_basis(snapshot),
        fee_minimum_quote_micros: PUBLISHED_TRADE_FEE_MINIMUM_QUOTE_MICROS,
        fee_quantum_quote_micros: SHADOW_FEE_QUANTUM_QUOTE_MICROS,
        close_fee_rate_ppm: None,
        close_fee_reason: ExitEvidenceReason::AccountTakerFeeScheduleUnverified,
        // private/required_margin_for_order models inserting an open order.
        post_fill_margin_reason: ExitEvidenceReason::PostFillMarginUnverified,
    }
}

fn wall_at_completion(completed_ns: u64, received_ns: u64, received_wall_ns: u64) -> Option<u64> {
    received_wall_ns.checked_add(completed_ns.checked_sub(received_ns)?)
}

fn normalize_fee_basis(snapshot: &ThalexSnapshot) -> Option<i64> {
    let ticker = snapshot.perp_ticker.as_ref()?;
    if ticker
        .value
        .get("instrument_name")
        .is_some_and(|name| name != PERP_INSTRUMENT)
    {
        return None;
    }
    // The ticker's index is sampled at mark_timestamp, regardless of receipt time.
    let source_wall_ns = unix_time_ns(&ticker.value["mark_timestamp"])?;
    if source_wall_ns == 0 || source_wall_ns > ticker.received_wall_ns {
        return None;
    }
    let completed_wall_ns = wall_at_completion(
        snapshot.completed_received_ns,
        ticker.received_ns,
        ticker.received_wall_ns,
    )?;
    if completed_wall_ns.checked_sub(source_wall_ns)? > MAX_OBSERVATION_AGE_NS {
        return None;
    }
    quote_micros(&ticker.value["index"], true).filter(|price| *price > 0)
}

pub(crate) fn normalize_instrument(
    raw: Option<&ThalexRpcObservation>,
) -> Result<ExitInstrument, ExitEvidenceReason> {
    let instrument = &raw.ok_or(ExitEvidenceReason::InstrumentUnavailable)?.value;
    let malformed = ExitEvidenceReason::InstrumentMalformed;
    if instrument["instrument_name"] != PERP_INSTRUMENT {
        return Err(malformed);
    }
    let lot_base_nanos =
        positive_atoms(&instrument["volume_tick_size"], BASE_PLACES).ok_or(malformed)?;
    let min_base_nanos =
        positive_atoms(&instrument["min_order_amount"], BASE_PLACES).ok_or(malformed)?;
    let tick_quote_micros =
        positive_atoms(&instrument["tick_size"], QUOTE_PLACES).ok_or(malformed)?;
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

pub(crate) fn normalize_book(
    raw: Option<&ThalexRpcObservation>,
    as_of_wall_ns: Option<u64>,
    instrument: Option<&ExitInstrument>,
) -> Result<ExitBook, ExitEvidenceReason> {
    normalize_order_book(raw, as_of_wall_ns, instrument).map(|(book, _)| book)
}

#[derive(Clone, Copy)]
enum BookSide {
    Bid,
    Ask,
}

/// Return the same validated snapshot with its bid ladder for manual sells.
pub(crate) fn normalize_order_book(
    raw: Option<&ThalexRpcObservation>,
    as_of_wall_ns: Option<u64>,
    instrument: Option<&ExitInstrument>,
) -> Result<(ExitBook, Vec<ExitBookLevel>), ExitEvidenceReason> {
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
    let (bids, _) = book_levels(&book.value["bids"], BookSide::Bid, instrument)?;
    let (mut asks, displayed_ask_nanos) =
        book_levels(&book.value["asks"], BookSide::Ask, instrument)?;
    let best_bid_quote_micros = bids
        .first()
        .ok_or(ExitEvidenceReason::BookEmpty)?
        .price_quote_micros;
    let best_ask_quote_micros = asks
        .first()
        .ok_or(ExitEvidenceReason::BookEmpty)?
        .price_quote_micros;
    if best_bid_quote_micros >= best_ask_quote_micros {
        return Err(malformed);
    }
    asks.retain(|level| level.quantity_base_nanos > 0);
    Ok((
        ExitBook {
            asks,
            displayed_ask_nanos,
            best_bid_quote_micros,
            best_ask_quote_micros,
            source_wall_ns,
            received_wall_ns: book.received_wall_ns,
            received_ns: book.received_ns,
            age_ns,
        },
        bids,
    ))
}

fn book_levels(
    side: &Value,
    direction: BookSide,
    instrument: Option<&ExitInstrument>,
) -> Result<(Vec<ExitBookLevel>, Option<i64>), ExitEvidenceReason> {
    let mut displayed = Some(0_i64);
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
        displayed = displayed.and_then(|sum| sum.checked_add(total));
        let outright = atoms(outright, BASE_PLACES)
            .filter(|outright| (0..=total).contains(outright))
            .ok_or(malformed)?;
        if previous_price.is_some_and(|previous| {
            if matches!(direction, BookSide::Ask) {
                previous >= price_quote_micros
            } else {
                previous <= price_quote_micros
            }
        }) || instrument.is_some_and(|instrument| {
            price_quote_micros % instrument.tick_quote_micros != 0
                || outright % instrument.lot_base_nanos != 0
                || (matches!(direction, BookSide::Bid) && total % instrument.lot_base_nanos != 0)
        }) {
            return Err(malformed);
        }
        // The total already includes outright size.
        levels.push(ExitBookLevel {
            price_quote_micros,
            quantity_base_nanos: match direction {
                BookSide::Bid => total,
                BookSide::Ask => outright,
            },
        });
        previous_price = Some(price_quote_micros);
    }
    Ok((levels, displayed))
}

fn positive_atoms(value: &Value, places: i32) -> Option<i64> {
    atoms(value, places).filter(|value| *value > 0)
}

/// Converts an exact signed wire decimal to quote micros with directional rounding.
pub(crate) fn quote_micros(value: &Value, ceil: bool) -> Option<i64> {
    let attos = quote_attos(value)?;
    let micros = attos.div_euclid(QUOTE_ATTOS_PER_MICRO);
    let round_up = ceil && attos.rem_euclid(QUOTE_ATTOS_PER_MICRO) != 0;
    i64::try_from(micros + i128::from(round_up)).ok()
}

pub(crate) fn quote_attos(value: &Value) -> Option<i128> {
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
    let places = QUOTE_ATTO_PLACES.checked_add(exponent)?;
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
    snapshot: &ThalexSnapshot,
    latest_settlement: Option<ExitFundingSettlement>,
) -> ExitFundingEvidence {
    let position_base_nanos = snapshot.perp_position.as_ref().and_then(perp_quantity);
    let (realised_perpetual_funding_quote_attos, unrealised_perpetual_funding_quote_attos, reason) =
        match current_funding(snapshot, position_base_nanos) {
            Ok((realised, unrealised, reason)) => (Some(realised), Some(unrealised), reason),
            Err(reason) => (None, None, reason),
        };
    ExitFundingEvidence {
        account_received_wall_ns: snapshot.account_received_wall_ns,
        portfolio_received_wall_ns: if reason == ExitEvidenceReason::AtomicBreakdownFunding {
            Some(snapshot.account_received_wall_ns)
        } else {
            snapshot
                .perp_funding
                .as_ref()
                .map(|portfolio| portfolio.received_wall_ns)
        },
        session_start_wall_ns: settlement_session_start(snapshot.account_received_wall_ns),
        position_base_nanos,
        realised_perpetual_funding_quote_attos,
        unrealised_perpetual_funding_quote_attos,
        same_observation: matches!(
            reason,
            ExitEvidenceReason::FlatFundingBaseline | ExitEvidenceReason::AtomicBreakdownFunding
        ),
        latest_settlement,
        reason,
    }
}

fn current_funding(
    snapshot: &ThalexSnapshot,
    position_base_nanos: Option<i64>,
) -> Result<(i128, i128, ExitEvidenceReason), ExitEvidenceReason> {
    let missing = ExitEvidenceReason::PerpetualFundingRowMissing;
    let invalid = ExitEvidenceReason::PerpetualFundingRowInvalid;
    let breakdown = snapshot.perp_position.as_ref().ok_or(missing)?;
    let position_base_nanos = position_base_nanos.ok_or(invalid)?;
    // Both fields are in the same instrument row of private/account_breakdown.
    // unrealised_pnl_perpetual is its funding component, distinct from positional P&L.
    // https://thalex.com/docs/ (Account breakdown schema).
    if let (Some(realised), Some(unrealised)) = (
        quote_attos(&breakdown["realised_perpetual_funding"]),
        quote_attos(&breakdown["unrealised_pnl_perpetual"]),
    ) {
        if position_base_nanos == 0 && unrealised != 0 {
            return Err(ExitEvidenceReason::PerpetualFundingRowInvalid);
        }
        if snapshot
            .completed_received_ns
            .checked_sub(snapshot.account_received_ns)
            .is_none_or(|age| age > MAX_OBSERVATION_AGE_NS)
        {
            return Err(ExitEvidenceReason::PerpetualFundingReceiptsStale);
        }
        let completed_wall = wall_at_completion(
            snapshot.completed_received_ns,
            snapshot.account_received_ns,
            snapshot.account_received_wall_ns,
        )
        .ok_or(ExitEvidenceReason::PerpetualFundingReceiptsStale)?;
        if settlement_session_start(completed_wall)
            != settlement_session_start(snapshot.account_received_wall_ns)
        {
            return Err(ExitEvidenceReason::PerpetualFundingSessionMismatch);
        }
        return Ok((
            realised,
            unrealised,
            ExitEvidenceReason::AtomicBreakdownFunding,
        ));
    }
    let portfolio = snapshot.perp_funding.as_ref();
    let flat_without_accrual = position_base_nanos == 0
        && [
            "unrealised_pnl",
            "unrealised_pnl_positional",
            "unrealised_pnl_perpetual",
        ]
        .iter()
        .all(|field| quote_attos(&breakdown[*field]) == Some(0));
    let portfolio_receipt = if let Some(portfolio) = portfolio {
        if perp_quantity(&portfolio.value) != Some(position_base_nanos) {
            return Err(invalid);
        }
        if portfolio.received_ns < snapshot.account_received_ns
            || portfolio.received_wall_ns < snapshot.account_received_wall_ns
        {
            return Err(ExitEvidenceReason::PerpetualFundingReceiptsStale);
        }
        Some((portfolio.received_ns, portfolio.received_wall_ns))
    } else {
        // The portfolio can omit a flat instrument even while the breakdown
        // retains its previously realised funding for this settlement session.
        if !flat_without_accrual {
            return Err(missing);
        }
        None
    };
    let account_session = settlement_session_start(snapshot.account_received_wall_ns)
        .ok_or(ExitEvidenceReason::PerpetualFundingSessionMismatch)?;
    for (received_ns, received_wall_ns) in [
        Some((
            snapshot.account_received_ns,
            snapshot.account_received_wall_ns,
        )),
        portfolio_receipt,
    ]
    .into_iter()
    .flatten()
    {
        let stale = ExitEvidenceReason::PerpetualFundingReceiptsStale;
        let completed_wall_ns = wall_at_completion(
            snapshot.completed_received_ns,
            received_ns,
            received_wall_ns,
        )
        .filter(|completed| completed - received_wall_ns <= MAX_OBSERVATION_AGE_NS)
        .ok_or(stale)?;
        if settlement_session_start(received_wall_ns) != Some(account_session)
            || settlement_session_start(completed_wall_ns) != Some(account_session)
        {
            return Err(ExitEvidenceReason::PerpetualFundingSessionMismatch);
        }
    }
    let precision = ExitEvidenceReason::PerpetualFundingPrecisionUnavailable;
    let realised = quote_attos(&breakdown["realised_perpetual_funding"]).ok_or(precision)?;
    let Some(portfolio) = portfolio else {
        return Ok((realised, 0, ExitEvidenceReason::FlatFundingBaseline));
    };
    let unrealised =
        quote_attos(&portfolio.value["unrealised_perpetual_funding"]).ok_or(precision)?;
    // Same inventory on two RPCs cannot rule out an intervening cover and reopen.
    // Only an explicit zero-accrual flat breakdown proves an atomic pair here.
    let reason = if flat_without_accrual && unrealised == 0 {
        ExitEvidenceReason::FlatFundingBaseline
    } else {
        ExitEvidenceReason::PerpetualFundingReceiptsUncorrelated
    };
    Ok((realised, unrealised, reason))
}

fn perp_quantity(row: &Value) -> Option<i64> {
    if row["instrument_name"] != PERP_INSTRUMENT {
        return None;
    }
    atoms(&row["position"], BASE_PLACES)
}

fn settlement_session_start(wall_ns: u64) -> Option<u64> {
    let since_epoch_offset = wall_ns.checked_sub(SETTLEMENT_OFFSET_NS)?;
    Some(wall_ns - since_epoch_offset % NS_PER_DAY)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::dashboard_state::demo_snapshot;

    const SECOND: u64 = 1_000_000_000;
    const SESSION_START: u64 = 100 * NS_PER_DAY + SETTLEMENT_OFFSET_NS;

    fn observation(value: Value, received_ns: u64, received_wall_ns: u64) -> ThalexRpcObservation {
        ThalexRpcObservation {
            value,
            received_ns,
            received_wall_ns,
            mark: None,
        }
    }

    fn funding_snapshot() -> ThalexSnapshot {
        let mut snapshot = demo_snapshot();
        snapshot.account_received_ns = SECOND;
        snapshot.account_received_wall_ns = SESSION_START + SECOND;
        snapshot.completed_received_ns = 3 * SECOND;
        snapshot.perp_position = Some(json!({
            "instrument_name": PERP_INSTRUMENT,
            "position": "-0.010000000",
            "realised_perpetual_funding": "0.000000000000000001",
        }));
        snapshot.perp_funding = Some(observation(
            json!({
                "instrument_name": PERP_INSTRUMENT,
                "position": -0.01,
                "unrealised_perpetual_funding": "-15011001e-18",
            }),
            2 * SECOND,
            SESSION_START + 2 * SECOND,
        ));
        snapshot
    }

    fn flat_funding_snapshot_without_portfolio_row() -> ThalexSnapshot {
        let mut snapshot = funding_snapshot();
        snapshot.perp_position = Some(json!({
            "instrument_name": PERP_INSTRUMENT,
            "position": 0,
            "unrealised_pnl": 0,
            "unrealised_pnl_positional": "0.000000000000000000",
            "unrealised_pnl_perpetual": "-0",
            "realised_perpetual_funding": "0.00815115",
        }));
        snapshot.perp_funding = None;
        snapshot
    }

    #[test]
    fn matching_perpetual_rows_keep_exact_funding_components_without_certifying_a_total() {
        let snapshot = funding_snapshot();
        let funding = normalize_snapshot(&snapshot).funding;
        assert_eq!(funding.session_start_wall_ns, Some(SESSION_START));
        assert_eq!(
            funding.portfolio_received_wall_ns,
            Some(SESSION_START + 2 * SECOND)
        );
        assert_eq!(funding.position_base_nanos, Some(-10_000_000));
        assert_eq!(funding.realised_perpetual_funding_quote_attos, Some(1));
        assert_eq!(
            funding.unrealised_perpetual_funding_quote_attos,
            Some(-15_011_001)
        );
        assert_eq!(
            funding.reason,
            ExitEvidenceReason::PerpetualFundingReceiptsUncorrelated
        );
        assert!(!funding.same_observation);
    }

    #[test]
    fn funding_rejects_account_totals_and_positional_pnl_fallbacks() {
        let mut snapshot = funding_snapshot();
        snapshot.raw_account["realised_perpetual_funding"] = json!(25);
        snapshot.perp_position.as_mut().unwrap()["realised_perpetual_funding"] = Value::Null;
        snapshot.perp_funding.as_mut().unwrap().value["unrealised_perpetual_funding"] = Value::Null;
        let funding = normalize_snapshot(&snapshot).funding;
        assert_eq!(
            funding.reason,
            ExitEvidenceReason::PerpetualFundingPrecisionUnavailable
        );
        assert_eq!(funding.realised_perpetual_funding_quote_attos, None);
        assert_eq!(funding.unrealised_perpetual_funding_quote_attos, None);
    }

    #[test]
    fn flat_rows_keep_native_counters_without_certifying_accrual_from_separate_reads() {
        let mut snapshot = funding_snapshot();
        snapshot.perp_position = Some(
            serde_json::from_str(
                r#"{
            "instrument_name": "BTC-PERPETUAL",
            "position": 0,
            "realised_perpetual_funding": 0.008151150000000001
        }"#,
            )
            .unwrap(),
        );
        let portfolio = snapshot.perp_funding.as_mut().unwrap();
        portfolio.value["position"] = json!(0);
        portfolio.value["unrealised_perpetual_funding"] = json!(0);
        let funding = normalize_snapshot(&snapshot).funding;
        assert_eq!(funding.position_base_nanos, Some(0));
        assert_eq!(
            funding.realised_perpetual_funding_quote_attos,
            Some(8_151_150_000_000_001)
        );
        assert_eq!(funding.unrealised_perpetual_funding_quote_attos, Some(0));
        assert!(!funding.same_observation);
    }

    #[test]
    fn atomic_breakdown_supplies_exact_funding_without_a_separate_portfolio_read() {
        let mut snapshot = flat_funding_snapshot_without_portfolio_row();
        snapshot.perp_position.as_mut().unwrap()["position"] = json!("-0.01");
        snapshot.perp_position.as_mut().unwrap()["unrealised_pnl_perpetual"] =
            json!("-0.000000000000000001");
        let funding = normalize_snapshot(&snapshot).funding;
        assert_eq!(funding.reason, ExitEvidenceReason::AtomicBreakdownFunding);
        assert_eq!(
            funding.portfolio_received_wall_ns,
            Some(snapshot.account_received_wall_ns)
        );
        assert_eq!(
            funding.realised_perpetual_funding_quote_attos,
            Some(8_151_150_000_000_000)
        );
        assert_eq!(funding.unrealised_perpetual_funding_quote_attos, Some(-1));
        assert!(funding.same_observation);
    }

    #[test]
    fn atomic_funding_does_not_depend_on_positional_pnl_fields() {
        for field in ["unrealised_pnl", "unrealised_pnl_positional"] {
            let mut snapshot = flat_funding_snapshot_without_portfolio_row();
            snapshot
                .perp_position
                .as_mut()
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert_eq!(
                normalize_snapshot(&snapshot)
                    .funding
                    .unrealised_perpetual_funding_quote_attos,
                Some(0)
            );
        }
        let mut snapshot = flat_funding_snapshot_without_portfolio_row();
        snapshot.perp_position.as_mut().unwrap()["unrealised_pnl_perpetual"] = Value::Null;
        assert_eq!(
            normalize_snapshot(&snapshot)
                .funding
                .unrealised_perpetual_funding_quote_attos,
            None
        );
        snapshot.perp_position.as_mut().unwrap()["unrealised_pnl_perpetual"] = json!("1e-18");
        assert_eq!(
            normalize_snapshot(&snapshot).funding.reason,
            ExitEvidenceReason::PerpetualFundingRowInvalid
        );
    }

    #[test]
    fn atomic_breakdown_can_supply_explicit_zero_funding_on_an_active_position() {
        let mut snapshot = flat_funding_snapshot_without_portfolio_row();
        snapshot.perp_position.as_mut().unwrap()["position"] = json!("-0.001");
        let funding = normalize_snapshot(&snapshot).funding;
        assert_eq!(funding.reason, ExitEvidenceReason::AtomicBreakdownFunding);
        assert_eq!(funding.unrealised_perpetual_funding_quote_attos, Some(0));
        assert!(funding.same_observation);
    }

    #[test]
    fn funding_journal_round_trips_amounts_larger_than_u64_without_losing_attos() {
        let mut snapshot = funding_snapshot();
        snapshot.perp_position.as_mut().unwrap()["realised_perpetual_funding"] =
            json!("127.000000000000000001");
        let evidence = normalize_snapshot(&snapshot);
        let encoded = serde_json::to_value(&evidence).unwrap();
        let decoded: ExitEvidence = serde_json::from_value(encoded).unwrap();
        assert_eq!(
            decoded.funding.realised_perpetual_funding_quote_attos,
            Some(127_000_000_000_000_000_001),
        );
    }

    #[test]
    fn funding_rejects_position_mismatches_and_sub_atto_amounts() {
        let mut snapshot = funding_snapshot();
        snapshot.perp_funding.as_mut().unwrap().value["position"] = json!(-0.05);
        assert_eq!(
            normalize_snapshot(&snapshot).funding.reason,
            ExitEvidenceReason::PerpetualFundingRowInvalid,
        );
        let mut snapshot = funding_snapshot();
        snapshot.perp_funding.as_mut().unwrap().value["unrealised_perpetual_funding"] =
            json!("1e-19");
        assert_eq!(
            normalize_snapshot(&snapshot).funding.reason,
            ExitEvidenceReason::PerpetualFundingPrecisionUnavailable,
        );
    }

    #[test]
    fn funding_rejects_stale_receipts_and_settlement_rollover() {
        let mut snapshot = funding_snapshot();
        snapshot.completed_received_ns = snapshot.account_received_ns + MAX_OBSERVATION_AGE_NS + 1;
        assert_eq!(
            normalize_snapshot(&snapshot).funding.reason,
            ExitEvidenceReason::PerpetualFundingReceiptsStale,
        );
        let mut snapshot = funding_snapshot();
        snapshot.account_received_wall_ns = SESSION_START - SECOND;
        snapshot.perp_funding.as_mut().unwrap().received_wall_ns = SESSION_START;
        assert_eq!(
            normalize_snapshot(&snapshot).funding.reason,
            ExitEvidenceReason::PerpetualFundingSessionMismatch,
        );
    }

    #[test]
    fn fee_basis_uses_fresh_index_and_rounds_up_to_quote_micros() {
        let mut snapshot = funding_snapshot();
        snapshot.perp_ticker = Some(observation(
            json!({
                "index": "45000.123456000000000001",
                "mark_price": 55_000,
                "mark_timestamp": SESSION_START / SECOND,
            }),
            2 * SECOND,
            SESSION_START + 2 * SECOND,
        ));
        let evidence = normalize_snapshot(&snapshot);
        assert_eq!(evidence.fee_basis_price_quote, Some(45_000_123_457));
        assert_eq!(evidence.close_fee_rate_ppm, None);

        snapshot.completed_received_ns = MAX_OBSERVATION_AGE_NS + 1;
        assert_eq!(normalize_snapshot(&snapshot).fee_basis_price_quote, None);
    }

    #[test]
    fn quote_micros_round_signed_wire_decimals_in_the_requested_direction() {
        for (wire, floor, ceil) in [
            ("1e-18", 0, 1),
            ("-1e-18", -1, 0),
            ("75482.00456251077", 75_482_004_562, 75_482_004_563),
            ("-75482.00456251077", -75_482_004_563, -75_482_004_562),
            ("1.000001", 1_000_001, 1_000_001),
        ] {
            let value = serde_json::from_str(wire).unwrap();
            assert_eq!(quote_micros(&value, false), Some(floor));
            assert_eq!(quote_micros(&value, true), Some(ceil));
        }
        assert_eq!(quote_micros(&json!("1e-19"), true), None);
        assert_eq!(quote_micros(&json!("9223372036854.7758071"), true), None);
    }

    #[test]
    fn first_five_bids_include_outright_and_implied_once_and_exclude_level_six() {
        let rows = json!([
            [47454, 0.0155, 0.0155],
            [47453, 0.0155, 0.0155],
            [47452, 0.0155, 0.0155],
            [47451, 0.0155, 0.0155],
            [47450, 5.0155, 0.0155],
            [47449, 2, 0.01]
        ]);
        let (bids, _) = book_levels(&rows, BookSide::Bid, None).unwrap();
        assert_eq!(
            bids.iter()
                .take(5)
                .map(|l| l.quantity_base_nanos)
                .sum::<i64>(),
            5_077_500_000
        );
        assert_eq!(bids[5].quantity_base_nanos, 2_000_000_000);
    }

    #[test]
    fn exit_book_excludes_implied_amounts_and_retains_venue_timing() {
        let mut snapshot = funding_snapshot();
        snapshot.perp_book = Some(observation(
            json!({
                "time": SESSION_START / SECOND,
                "bids": [[100, 0.02, 0.02]],
                "asks": [[101, 0.04, 0], [102, 0.03, 0.01]],
            }),
            2 * SECOND,
            SESSION_START + 2 * SECOND,
        ));
        let book = normalize_snapshot(&snapshot).book.unwrap();
        assert_eq!(book.age_ns, 3 * SECOND);
        assert_eq!(book.displayed_ask_nanos, Some(70_000_000));
        assert_eq!(book.best_ask_quote_micros, 101_000_000);
        assert_eq!(
            book.asks,
            vec![ExitBookLevel {
                price_quote_micros: 102_000_000,
                quantity_base_nanos: 10_000_000,
            }]
        );
    }
    #[test]
    fn completion_uses_later_clock_mapping_and_accounts_for_it_in_book_age() {
        let mut snapshot = funding_snapshot();
        snapshot.perp_book = Some(observation(
            json!({"time": SESSION_START / SECOND,
                "bids": [[100, 0.02, 0.02]], "asks": [[101, 0.03, 0.03]]}),
            2 * SECOND,
            SESSION_START + SECOND,
        ));
        let evidence = normalize_snapshot(&snapshot);
        assert_eq!(evidence.as_of_wall_ns, Some(SESSION_START + 3 * SECOND));
        assert_eq!(evidence.book.unwrap().age_ns, 3 * SECOND);
    }
}
