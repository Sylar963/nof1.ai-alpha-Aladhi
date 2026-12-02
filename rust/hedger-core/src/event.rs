//! Typed application input boundary; raw exchange payloads belong to adapters.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Supported independent public market-data sources.
pub enum Source {
    /// Binance spot quote and transaction stream.
    BinanceSpot,
    /// Binance perpetual quote stream.
    BinancePerpBook,
    /// Binance perpetual transaction stream.
    BinancePerpMarket,
    /// Paradex API quote and price-forming transaction stream.
    Paradex,
    /// Thalex testnet observations archived beside the production measurements.
    ThalexTestnet,
}
impl Source {
    /// Sources in the version-one production measurement snapshot.
    pub const ALL: [Self; 4] = [
        Self::BinanceSpot,
        Self::BinancePerpBook,
        Self::BinancePerpMarket,
        Self::Paradex,
    ];
    /// Return the stable source name used by capture and snapshot schemas.
    pub fn name(self) -> &'static str {
        match self {
            Self::BinanceSpot => "binance_spot",
            Self::BinancePerpBook => "binance_perp_book",
            Self::BinancePerpMarket => "binance_perp_market",
            Self::Paradex => "paradex",
            Self::ThalexTestnet => "thalex_testnet",
        }
    }
    /// Resolve a capture source name, leaving unknown streams unsupported.
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .chain([Self::ThalexTestnet])
            .find(|source| source.name() == value)
    }
}

#[derive(Clone, Debug)]
/// Normalized observation or explicit continuity and quality signal.
pub enum Payload {
    /// A validated quote midpoint, distinct from transaction evidence.
    Quote {
        /// Validated positive market price used for measurement.
        price: f64,
    },
    /// A validated price-forming transaction.
    Trade {
        /// Selected exchange transaction timestamp in epoch nanoseconds.
        event_ns: u64,
        /// Validated positive market price used for measurement.
        price: f64,
        /// Validated positive underlying transaction quantity.
        size: f64,
        /// Aggressor direction: +1 buy, -1 sell, or 0 unknown.
        side: i8,
        /// Stable deduplication identity supplied by the adapter.
        identity: String,
    },
    /// Rejected transaction retaining usable source time for coverage invalidation.
    InvalidTrade {
        /// Selected exchange transaction timestamp in epoch nanoseconds.
        event_ns: Option<u64>,
    },
    /// Rejected quote requiring previous quote evidence to be cleared.
    InvalidQuote,
    /// Malformed envelope payload without usable measurement evidence.
    InvalidRecord,
    /// Lifecycle or sequence discontinuity requiring fresh state.
    Break,
    /// Historical reconstruction with unknown original receipt evidence.
    Recovered,
    /// Transaction category ineligible to establish price or opening-range levels.
    NonPriceTrade,
    /// Paradex BBO without API-executable scalar prices.
    UnavailableQuote,
    /// Unrelated record that can still advance the shared availability clock.
    Ignore,
}

#[derive(Clone, Debug)]
/// An available source observation with independent receipt and exchange provenance.
pub struct Event {
    /// Originating market-data source.
    pub source: Option<Source>,
    /// Original local receipt timestamp in monotonic nanoseconds.
    pub receipt_ns: u64,
    /// Earliest availability timestamp in monotonic nanoseconds.
    pub available_ns: u64,
    /// Original UTC receipt timestamp in epoch nanoseconds, if recorded.
    pub wall_ns: Option<u64>,
    /// Capture-order sequence establishing this observed prefix.
    pub sequence: Option<u64>,
    /// Exchange sequence carried by the source envelope, without clock conversion.
    pub source_sequence: Option<u64>,
    /// Original exchange publication timestamp, independently of transaction time.
    pub source_event_time_ns: Option<u64>,
    /// Original exchange transaction timestamp; does not establish receipt availability.
    pub source_transaction_time_ns: Option<u64>,
    /// Original capture sequence when this event came through an execution index.
    pub original_capture_sequence: Option<u64>,
    /// Parent-tape sequence when this event belongs to a reconstructed batch.
    pub parent_capture_sequence: Option<u64>,
    /// Connection identity attached to the event.
    pub session: Option<String>,
    /// Native instrument identifier, absent until observed.
    pub market: Option<String>,
    /// Native channel, or captured observation kind when absent.
    pub channel: String,
    /// Optional frame ordinal detecting gaps within a connection.
    pub ordinal: Option<u64>,
    /// Typed observation or explicit data-quality transition.
    pub payload: Payload,
}
