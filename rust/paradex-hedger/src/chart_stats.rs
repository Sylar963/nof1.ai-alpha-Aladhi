//! Causal chart bars, rolling price statistics, basis, and Tijuana opening ranges.

use std::collections::BTreeMap;

use hedger_core::{
    Config, NS,
    range::{RangeState, levels_from_high_low},
};
use serde_json::{Value, json};

use crate::chart_feed::Minute;

const RANGE_SECONDS: i64 = 15 * 60;
const Z_WINDOW: usize = 30;

pub(crate) fn tail_minutes(tf: i64) -> usize {
    (Z_WINDOW + 4) * tf as usize
}

/// Build causal chart statistics from one-minute spot and perp candles.
pub(crate) fn calculate(spot: &[Minute], perp: &[Minute], tf: i64, now: i64) -> Value {
    let tf_seconds = tf.max(1).saturating_mul(60);
    let spot_rows = valid_rows(spot, now);
    let perp_rows = valid_rows(perp, now);
    let spot_bars = aggregate(&spot_rows, tf_seconds, now);
    let perp_bars = aggregate(&perp_rows, tf_seconds, now);
    let (primary, source, primary_rows) = if !perp_rows.is_empty() {
        (&perp_bars, "perp", perp_rows.as_slice())
    } else if !spot_rows.is_empty() {
        (&spot_bars, "spot", spot_rows.as_slice())
    } else {
        (&BTreeMap::new(), "none", &[][..])
    };
    let candles: Vec<Minute> = primary.values().copied().collect();
    let prices: Vec<Option<f64>> = candles.iter().map(|c| Some(c.close)).collect();
    let z_scores = |values: &[Option<f64>]| {
        let mut results = Vec::with_capacity(candles.len());
        let mut offset = 0;
        for run in candles.chunk_by(|a, b| b.time - a.time == tf_seconds) {
            results.extend(rolling_z(&values[offset..offset + run.len()]));
            offset += run.len();
        }
        results
    };
    let mut speeds = vec![None; candles.len()];
    for index in 1..candles.len() {
        if candles[index].time - candles[index - 1].time == tf_seconds
            && candles[index - 1].close != 0.0
        {
            speeds[index] =
                Some((candles[index].close / candles[index - 1].close - 1.0) * 10_000.0);
        }
    }
    let mut accelerations = vec![None; candles.len()];
    for index in 1..candles.len() {
        if let (Some(current), Some(previous)) = (speeds[index], speeds[index - 1]) {
            accelerations[index] = Some(current - previous);
        }
    }
    let price_z = z_scores(&prices);
    let speed_z = z_scores(&speeds);
    let accel_z = z_scores(&accelerations);
    let bases: Vec<Option<f64>> = candles
        .iter()
        .map(|candle| {
            let spot = spot_bars.get(&candle.time)?.close;
            let perp = perp_bars.get(&candle.time)?.close;
            Some((perp / spot - 1.) * 10_000.)
        })
        .collect();
    let basis_z = z_scores(&bases);
    let bars: Vec<Value> = candles
        .iter()
        .enumerate()
        .map(|(index, candle)| {
            json!({
                "time": candle.time,
                "open": finite(candle.open),
                "high": finite(candle.high),
                "low": finite(candle.low),
                "close": finite(candle.close),
                "spot": spot_bars.get(&candle.time).map(|c|c.close),
                "perp": perp_bars.get(&candle.time).map(|c|c.close),
                "basis": finite_option(bases[index]),
                "upper":finite_option(price_z[index].map(|s|s.mean+2.*s.sigma)),
                "lower":finite_option(price_z[index].map(|s|s.mean-2.*s.sigma)),
                "price_z": finite_option(price_z[index].map(|s|s.score)),
                "speed_z": finite_option(speed_z[index].map(|s|s.score)),
                "accel_z": finite_option(accel_z[index].map(|s|s.score)),
                "basis_z": finite_option(basis_z[index].map(|s|s.score)),
            })
        })
        .collect();

    json!({
        "bars": bars,
        "source": source,
        "ranges": opening_ranges(primary_rows, now),
        "spot_ranges": opening_ranges(&spot_rows, now),
    })
}

/// Compare consecutive Tijuana sessions before the incremental chart response
/// drops older candles. A developing candle can alert but cannot set the record.
pub(crate) fn two_session_targets(minutes: &[Minute], now: i64) -> Option<Value> {
    let ranges = opening_ranges(minutes, now);
    let [prior, current] = ranges.last_chunk::<2>()?;
    let start = prior["start"].as_i64()?;
    let split = current["start"].as_i64()?;
    let end = current["end"].as_i64()?;
    if prior["next"].as_i64()? != split || now < end || now >= current["next"].as_i64()? {
        return None;
    }
    let rows = &minutes[minutes.partition_point(|m| m.time < start)..];
    let last = rows.last()?;
    if last.time != now.div_euclid(60) * 60
        || rows
            .iter()
            .enumerate()
            .any(|(i, m)| m.time != start + i as i64 * 60)
    {
        return None;
    }
    let reached = |session: &Value| -> Option<(usize, Option<f64>)> {
        let from = session["end"].as_i64()?;
        let until = session["next"].as_i64()?.min(now);
        let high = rows
            .iter()
            .filter(|m| m.time >= from && m.time + 60 <= until && (m.time + 60) % 360 == 0)
            .map(|m| m.close)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut hit = (0, None);
        for n in 1..=4 {
            let price = session["levels"][format!("U{n}")].as_f64()?;
            if high >= price || (high - price).abs() < 1e-8 {
                hit = (n, Some(price));
            }
        }
        Some(hit)
    };
    let (previous, old_price) = reached(prior)?;
    let (today, new_price) = reached(current)?;
    let number = previous.max(today);
    let from_prior = old_price > new_price;
    Some(json!({
        "previous":previous, "today":today, "price":last.close,
        "high":if from_prior { old_price } else { new_price },
        "high_number": if from_prior { previous } else { today },
        "from_prior":from_prior, "number":number,
        "projection":current["levels"][format!("U{number}")],
    }))
}

pub(crate) fn exit_context(
    sample: &crate::chart_feed::PerpSample,
    as_of_ns: u64,
) -> Option<hedger_core::technical_exit::TechnicalContext> {
    let now = i64::try_from(as_of_ns / NS).ok()?;
    let ms = as_of_ns / 1_000_000;
    if ms.checked_sub(sample.trade_ms)? > 5000 || ms.checked_sub(sample.received_ms)? > 5000 {
        return None;
    }
    let rows = &sample.minutes;
    let [before, first, second, current] = rows.last_chunk::<4>()?;
    if current.time != now / 60 * 60 || before.time != current.time - 180 {
        return None;
    }
    let sessions = opening_ranges(rows, now);
    let session = sessions.last()?;
    if now >= session["next"].as_i64()? || before.time < session["end"].as_i64()? {
        return None;
    }
    let (level, level_price) = session["levels"]
        .as_object()?
        .iter()
        .filter(|(name, _)| name.as_str() != "ORM")
        .filter_map(|(name, price)| Some((name, price.as_f64()?)))
        .min_by(|a, b| {
            let rank = |p: f64| {
                if p <= current.close {
                    current.close - p
                } else {
                    p
                }
            };
            rank(a.1).total_cmp(&rank(b.1))
        })?;
    let higher_target = session["levels"]
        .as_object()?
        .iter()
        .filter(|(name, _)| name.starts_with('U') || name.starts_with('D'))
        .filter_map(|(_, price)| price.as_f64())
        .filter(|price| *price > level_price)
        .min_by(f64::total_cmp);
    let tail = &rows[rows.len().saturating_sub(tail_minutes(6))..];
    let chart = calculate(&[], tail, 6, now);
    let [prev, bar] = chart["bars"].as_array()?.last_chunk::<2>()?;
    if bar["time"].as_i64()? != now / 360 * 360 {
        return None;
    }
    Some(hedger_core::technical_exit::TechnicalContext {
        trade_ms: sample.trade_ms,
        received_ms: sample.received_ms,
        session: session["start"].as_i64()?,
        high: current.high,
        higher_target,
        level: level.clone(),
        level_price,
        move_bps: (current.close / prev["close"].as_f64()? - 1.0) * 10_000.0,
        speed_z: bar["speed_z"].as_f64()?,
        closes: [before.close, first.close, second.close],
        low: current.low,
        price: current.close,
    })
}

fn valid_rows(minutes: &[Minute], now: i64) -> Vec<Minute> {
    let mut rows: Vec<Minute> = minutes
        .iter()
        .copied()
        .filter(|minute| minute.time <= now)
        .collect();
    rows.sort_by_key(|minute| minute.time);
    rows.dedup_by_key(|minute| minute.time);
    rows
}

/// Only the current candle may be partial. Every included minute must be present,
/// so the spot and perpetual closes for a bucket always reference the same minute.
fn aggregate(minutes: &[Minute], step: i64, now: i64) -> BTreeMap<i64, Minute> {
    let bucket = |m: &Minute| m.time.div_euclid(step) * step;
    minutes
        .chunk_by(|a, b| bucket(a) == bucket(b))
        .filter_map(|rows| {
            let first = rows.first()?;
            let time = bucket(first);
            let last = rows.last()?;
            let required = now.div_euclid(60) * 60;
            if first.time != time
                || last.time != required.min(time + step - 60)
                || (last.time - time) / 60 + 1 != rows.len() as i64
            {
                return None;
            }
            Some((
                time,
                Minute {
                    time,
                    open: first.open,
                    close: last.close,
                    high: rows
                        .iter()
                        .map(|r| r.high)
                        .fold(f64::NEG_INFINITY, f64::max),
                    low: rows.iter().map(|r| r.low).fold(f64::INFINITY, f64::min),
                },
            ))
        })
        .collect()
}

fn opening_ranges(minutes: &[Minute], now: i64) -> Vec<Value> {
    let config = Config::default();
    let mut sessions = Vec::new();
    let mut next = 0;
    for minute in minutes.iter().copied() {
        if minute.time < 0 {
            continue;
        }
        if minute.time >= next {
            let Ok(event_ns) = u64::try_from(i128::from(minute.time) * i128::from(NS)) else {
                continue;
            };
            let Ok((_, start_ns, next_ns)) = RangeState::window(event_ns, &config) else {
                continue;
            };
            let start = (start_ns / i128::from(NS)) as i64;
            next = (next_ns / i128::from(NS)) as i64;
            let end = start + RANGE_SECONDS;
            let first = minutes.partition_point(|m| m.time < start);
            let last = minutes.partition_point(|m| m.time < end);
            let opening = &minutes[first..last];
            let levels = if now >= end
                && opening.len() == 15
                && opening
                    .iter()
                    .enumerate()
                    .all(|(i, m)| m.time == start + i as i64 * 60)
            {
                let high = opening
                    .iter()
                    .map(|m| m.high)
                    .fold(f64::NEG_INFINITY, f64::max);
                let low = opening.iter().map(|m| m.low).fold(f64::INFINITY, f64::min);
                levels_from_high_low(high, low)
            } else {
                BTreeMap::new()
            };
            sessions.push(json!({"start":start,"end":end,"next":next,"levels":levels}));
        }
    }
    sessions
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Statistic {
    score: f64,
    mean: f64,
    sigma: f64,
}

fn rolling_z(values: &[Option<f64>]) -> Vec<Option<Statistic>> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let value = (*value)?;
            let start = index.saturating_add(1).saturating_sub(Z_WINDOW);
            if index + 1 < Z_WINDOW || values[start..=index].iter().any(Option::is_none) {
                return None;
            }
            let window = &values[start..=index];
            let mean = window.iter().flatten().sum::<f64>() / window.len() as f64;
            let variance = window
                .iter()
                .flatten()
                .map(|sample| (sample - mean).powi(2))
                .sum::<f64>()
                / window.len() as f64;
            if variance == 0.0 {
                None
            } else {
                let sigma = variance.sqrt();
                Some(Statistic {
                    score: (value - mean) / sigma,
                    mean,
                    sigma,
                })
            }
        })
        .collect()
}

fn finite(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

fn finite_option(value: Option<f64>) -> Value {
    value.map_or(Value::Null, finite)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregation_ignores_future_and_aligns_to_epoch_buckets() {
        let rows = [
            Minute {
                time: 60,
                open: 1.0,
                high: 2.0,
                low: 0.5,
                close: 1.5,
            },
            Minute {
                time: 120,
                open: 1.5,
                high: 3.0,
                low: 1.0,
                close: 2.0,
            },
            Minute {
                time: 180,
                open: 2.0,
                high: 4.0,
                low: 1.5,
                close: 3.0,
            },
        ];
        assert!(aggregate(&rows[..2], 180, 180).is_empty());
        let mut aligned = rows;
        for row in &mut aligned {
            row.time -= 60;
        }
        let out = aggregate(&aligned[..2], 180, 60);
        assert_eq!(out.len(), 1);
        let candle = out.values().next().expect("aggregated candle");
        assert_eq!(
            (
                candle.time,
                candle.open,
                candle.high,
                candle.low,
                candle.close
            ),
            (0, 1.0, 3.0, 0.5, 2.0)
        );
    }

    #[test]
    fn rolling_z_uses_only_trailing_values() {
        let values: Vec<Option<f64>> = (0..30).map(|value| Some(value as f64)).collect();
        let z = rolling_z(&values);
        assert_eq!(z[28], None);
        assert!(z[29].is_some_and(|value| value.score > 0.0));
        assert!(rolling_z(&[Some(4.0); 30])[29].is_none());
    }

    #[test]
    fn core_level_calculation_contains_or_and_targets() {
        let levels = levels_from_high_low(110.0, 100.0);
        assert_eq!(levels["ORH"], 110.0);
        assert_eq!(levels["ORL"], 100.0);
        assert_eq!(levels["ORM"], 105.0);
        assert!(levels["U1"] > levels["ORM"]);
        assert!(levels["D1"] < levels["ORM"]);
    }

    #[test]
    fn chart_output_uses_only_synchronized_closes_for_basis() {
        let spot = [Minute {
            time: 60,
            open: 100.0,
            high: 101.0,
            low: 99.0,
            close: 100.0,
        }];
        let perp = [Minute {
            time: 60,
            open: 101.0,
            high: 102.0,
            low: 100.0,
            close: 101.0,
        }];
        let output = calculate(&spot, &perp, 1, 60);
        let bar = &output["bars"][0];
        assert_eq!(bar["spot"], json!(100.0));
        assert_eq!(bar["perp"], json!(101.0));
        assert!((bar["basis"].as_f64().expect("basis") - 100.0).abs() < 1e-8);
    }

    #[test]
    fn missing_minutes_block_the_whole_bucket_and_restart_z_warmup() {
        let rows: Vec<_> = (0..100)
            .filter(|i| *i != 62)
            .map(|i| Minute {
                time: i * 60,
                open: 100.,
                high: 200.,
                low: 90.,
                close: 100. + i as f64,
            })
            .collect();
        let response = calculate(&rows, &rows, 6, 99 * 60);
        let bars = response["bars"].as_array().unwrap();
        assert!(!bars.iter().any(|b| b["time"] == 3600));
        let response = calculate(&rows, &rows, 1, 99 * 60);
        assert!(response["bars"][61]["price_z"].is_number());
        assert!(response["bars"][62]["price_z"].is_null());
        assert!(response["bars"][62]["basis_z"].is_null());
        assert!(response["bars"][91]["price_z"].is_number());
    }

    #[test]
    fn two_session_high_and_projection_use_only_completed_six_minute_closes() {
        let (_, start, next) = RangeState::window(1_700_000_000 * NS, &Config::default()).unwrap();
        let start = (start / i128::from(NS)) as i64;
        let next = (next / i128::from(NS)) as i64;
        let now = next + 24 * 60;
        let mut rows: Vec<_> = (start..=now)
            .step_by(60)
            .map(|time| {
                let (mid, half) = if time < next {
                    (50_000., 50.)
                } else {
                    (50_200., 75.)
                };
                Minute {
                    time,
                    high: mid + half,
                    low: mid - half,
                    open: mid,
                    close: mid,
                }
            })
            .collect();
        let empty = two_session_targets(&rows, now).unwrap();
        assert!(empty["high"].is_null() && empty["projection"].is_null());
        rows[17].high = 51_500.;
        rows[17].close = 50_565.;
        let last = rows.len() - 1;
        rows[last - 1].close = 50_550.;
        rows[last].close = 52_000.;
        let pair = two_session_targets(&rows, now).unwrap();
        assert_eq!(pair["previous"], 3);
        assert_eq!(pair["today"], 1);
        assert!((pair["high"].as_f64().unwrap() - 50_565.).abs() < 1e-8);
        assert!((pair["projection"].as_f64().unwrap() - 50_965.66).abs() < 1e-8);
        rows[last - 1].close = 50_680.;
        let newer = two_session_targets(&rows, now).unwrap();
        assert_eq!(newer["high_number"], 2);
        assert_eq!(newer["number"], 3);
        assert_eq!(newer["from_prior"], false);
        assert!(two_session_targets(&rows[1..], now).is_none());
        rows.remove(80);
        assert!(two_session_targets(&rows, now).is_none());
    }

    #[test]
    fn exit_inputs_match_six_minute_chart_and_reject_gaps_and_clock_skew() {
        let (_, start, _) = RangeState::window(1_700_000_000 * NS, &Config::default()).unwrap();
        let start = (start / i128::from(NS)) as i64;
        let minutes: Vec<_> = (0..240)
            .map(|i| Minute {
                time: start + i * 60,
                open: 100.,
                high: 102.,
                low: 98.,
                close: 100. + (i % 7) as f64 / 10.,
            })
            .collect();
        let now = minutes.last().unwrap().time;
        let ms = now as u64 * 1000;
        let mut sample = crate::chart_feed::PerpSample {
            trade_ms: ms,
            received_ms: ms,
            minutes,
        };
        let ctx = exit_context(&sample, ms * 1_000_000).unwrap();
        let chart = calculate(&[], &sample.minutes, 6, now);
        assert_eq!(
            ctx.speed_z,
            chart["bars"].as_array().unwrap().last().unwrap()["speed_z"]
                .as_f64()
                .unwrap()
        );
        assert_eq!(
            ctx.level_price,
            chart["ranges"][0]["levels"][&ctx.level].as_f64().unwrap()
        );
        assert!(exit_context(&sample, (ms + 5001) * 1_000_000).is_none());
        assert!(exit_context(&sample, (ms - 1) * 1_000_000).is_none());
        sample.minutes.remove(223);
        assert!(exit_context(&sample, ms * 1_000_000).is_none());
    }

    #[test]
    fn opening_range_requires_all_fifteen_minutes_and_elapsed_window() {
        let config = Config::default();
        let event = u64::try_from(1_700_000_000_i128 * i128::from(NS)).expect("positive epoch");
        let (_, start_ns, _) = RangeState::window(event, &config).expect("session window");
        let start = (start_ns / i128::from(NS)) as i64;
        let rows: Vec<Minute> = (0..15)
            .map(|index| Minute {
                time: start + index * 60,
                open: 100.0,
                high: 101.0 + index as f64,
                low: 99.0 - index as f64,
                close: 100.0,
            })
            .collect();
        let end = start + RANGE_SECONDS;
        let forming = opening_ranges(&rows, end - 1);
        assert!(
            forming[0]["levels"]
                .as_object()
                .expect("levels map")
                .is_empty()
        );
        assert!(opening_ranges(&rows[1..], end)[0]["levels"]["ORH"].is_null());
        let complete = opening_ranges(&rows, end);
        assert_eq!(complete[0]["levels"]["ORH"], json!(115.0));
        for tf in [1, 3, 6, 15, 60] {
            let chart = calculate(&rows, &rows, tf, end);
            assert_eq!(chart["ranges"], json!(complete));
        }
    }
}
