//! Shadow-only filters for a short hedge against positive BTC gamma.

use serde::{Deserialize, Serialize};

/// The economic reason for a simulated buyback.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitKind {
    /// Marked hedge profit recovered the worst observed loss.
    Recovery,
    /// A fast decline reclaimed a range level with a profitable FIFO clip.
    GammaScalp,
    /// A confirmed bullish break threatens a losing hedge.
    Defensive,
}

/// Causal Binance perpetual inputs retained alongside the account observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TechnicalContext {
    /// Exchange time of the latest trade.
    pub trade_ms: u64,
    /// Local wall time of receipt.
    pub received_ms: u64,
    /// Tijuana opening time in epoch seconds.
    pub session: i64,
    /// Next higher numbered target by price, when one exists.
    pub higher_target: Option<f64>,
    /// Current one-minute high.
    pub high: f64,
    /// Closest opening-range boundary or target at or below the market.
    pub level: String,
    /// Price of that level in USDT.
    pub level_price: f64,
    /// Return in basis points from the prior six-minute close.
    pub move_bps: f64,
    /// Six-minute return standardized against the chart's trailing window.
    pub speed_z: f64,
    /// Last three completed one-minute closes, oldest first.
    pub closes: [f64; 3],
    /// Current one-minute low.
    pub low: f64,
    /// Most recent trade.
    pub price: f64,
}

impl TechnicalContext {
    fn fresh(&self, as_of_ns: u64) -> Option<()> {
        let now = as_of_ns / 1_000_000;

        if now.checked_sub(self.trade_ms)? > 5000
            || now.checked_sub(self.received_ms)? > 5000
            || now / 60_000 != self.trade_ms / 60_000
            || self.level_price <= 0.0
            || self.low <= 0.0
            || self.price < self.low
            || self.price > self.high
            || ![
                self.price,
                self.low,
                self.high,
                self.level_price,
                self.speed_z,
                self.move_bps,
            ]
            .into_iter()
            .chain(self.closes)
            .all(f64::is_finite)
        {
            return None;
        }
        Some(())
    }

    pub(crate) fn signal(&self, as_of_ns: u64, latest_fill_ns: u64) -> Option<ExitKind> {
        self.fresh(as_of_ns)?;
        let minute = self.trade_ms / 60_000 * 60_000;
        if self.price < self.level_price || self.price > self.level_price * 1.0004 {
            return None;
        }
        let [before, first, second] = self.closes;
        let fill_ms = latest_fill_ns / 1_000_000;
        if self.speed_z <= -1.5
            && self.move_bps < 0.0
            && second > self.level_price
            && self.low <= self.level_price
            && minute > fill_ms
        {
            return Some(ExitKind::GammaScalp);
        }
        if self.speed_z >= 1.5
            && self.move_bps > 0.0
            && before <= self.level_price
            && first > self.level_price
            && second > self.level_price
            && minute.checked_sub(120_000)? > fill_ms
        {
            return Some(ExitKind::Defensive);
        }
        None
    }
}

/// Manual re-hedge review only. This carries no order instructions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct RehedgeAlert {
    /// True for rejection of the next target, false for a failed breakout.
    pub higher_rejection: bool,
    /// Binance reference level in USDT.
    pub level: f64,
    /// Observed positive net BTC delta at the alert.
    pub delta: f64,
}

pub(crate) struct Breakout {
    pub(crate) inventory: i64,
    pub(crate) session: i64,
    pub(crate) level: f64,
    pub(crate) higher: Option<f64>,
}

impl Breakout {
    pub(crate) fn review(
        &self,
        market: &TechnicalContext,
        now: u64,
        fill: u64,
        short: i64,
        delta: f64,
    ) -> Option<RehedgeAlert> {
        market.fresh(now)?;
        let minute = market.trade_ms / 60_000 * 60_000;
        if short >= self.inventory
            || market.session != self.session
            || minute <= fill / 1_000_000
            || !delta.is_finite()
            || delta <= 0.001
        {
            return None;
        }
        let rejected = |level: f64| market.price < level && market.price >= level * 0.9996;
        let previous = market.closes[2];
        if previous >= self.level
            && rejected(self.level)
            && market.speed_z <= -1.5
            && market.move_bps < 0.
        {
            return Some(RehedgeAlert {
                higher_rejection: false,
                level: self.level,
                delta,
            });
        }
        let level = self.higher?;
        (market.high >= level
            && previous < level
            && rejected(level)
            && market.speed_z >= 1.5
            && market.move_bps > 0.)
            .then_some(RehedgeAlert {
                higher_rejection: true,
                level,
                delta,
            })
    }
}
