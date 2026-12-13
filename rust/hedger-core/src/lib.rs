//! Receipt-causal measurement domain. No network, filesystem or clock access.
#![deny(missing_docs)]

pub mod config;
pub mod encounter;
pub mod engine;
pub mod event;
pub mod range;
pub mod stream;

pub use config::Config;
pub use engine::{Engine, Snapshot};
pub use event::{Event, Payload, Source};

/// Nanoseconds per second.
pub const NS: u64 = 1_000_000_000;
/// Fixed measurement horizons in seconds.
pub const HORIZONS: [usize; 4] = [1, 5, 30, 120];
/// Behavioral contract identifier, distinct from build metadata.
pub const VERSION: &str = "speed-acceptance-v1";

/// A rejected configuration or event boundary.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// A configuration value is unsupported or outside its valid bounds.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// An input event contains invalid values or timestamps.
    #[error("invalid event: {0}")]
    InvalidEvent(String),
    /// A requested snapshot cursor precedes already-observed data.
    #[error("snapshot time must be at or after the last available record")]
    SnapshotBeforeCursor,
}
pub mod binance_bridge;
pub mod book;
pub mod hedge_episode;
pub mod hedge_ledger;
pub mod hedge_policy;
pub mod hedge_profit;
pub mod option_greeks;
pub mod paradex_book;
pub mod portfolio;
pub mod profit_exit_risk;
pub mod shadow_exit;
pub mod slsg;
pub mod technical_exit;
