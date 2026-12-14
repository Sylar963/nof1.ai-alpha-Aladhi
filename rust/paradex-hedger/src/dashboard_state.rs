//! Bounded read-only dashboard projection of normalized Thalex evidence.

use std::collections::BTreeMap;

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use hedger_core::portfolio::{
    AccountKey, AccountMetrics, AccountObservation, AccountPayload, ApplyOutcome, Greeks,
    MAX_ACCOUNT_POSITIONS, OptionRight, Portfolio, Position, PositionKind, PositionOrigin,
    Provenance,
};
use ring::digest::{SHA256, digest};
use serde::Serialize;
use serde_json::{Value, json};

use crate::thalex_account::{
    OptionGreekEvidence, OptionMark, PERP_INSTRUMENT, ThalexHistory, ThalexHistoryStatus,
    ThalexRpcObservation, ThalexSnapshot, trade_identity, unix_time_ns,
};

const VENUE: &str = "thalex-testnet";
const UNDERLYING: &str = "BTC";
const NS_PER_MS: u64 = 1_000_000;
const MAX_ACCOUNT_AGE_NS: u64 = 15_000 * NS_PER_MS;
const MAX_ACTIVITY_ROWS: usize = 200;
const ACTIVITY_CONFLICT: &str = "Thalex returned conflicting evidence for a trade ID";

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ConnectionStatus {
    #[default]
    Connecting,
    Live,
    Stale,
    Disconnected,
    Error,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ActivitySource {
    Stream,
    History,
}

#[derive(Debug, Serialize)]
pub(crate) struct ActivityRow {
    id: String,
    time_ms: u64,
    instrument: String,
    side: &'static str,
    quantity: f64,
    price: f64,
    fee: Option<f64>,
    origin: &'static str,
    #[serde(skip)]
    cover_terms: Option<(i64, i64)>,
    source: ActivitySource,
    #[serde(skip)]
    time_ns: u64,
}

impl ActivityRow {
    /// Normalize the shared native trade schema for both history and streaming fills.
    pub(crate) fn from_thalex(row: &Value, source: ActivitySource) -> Option<Self> {
        let time_ns = unix_time_ns(&row["time"])?;
        let instrument = row["instrument_name"]
            .as_str()
            .filter(|name| valid_instrument(name))?;
        let side = match row["direction"].as_str()? {
            "buy" => "buy",
            "sell" => "sell",
            _ => return None,
        };
        Some(Self {
            id: trade_identity(row)?,
            time_ms: time_ns / NS_PER_MS,
            instrument: instrument.to_owned(),
            side,
            quantity: positive(&row["amount"])?,
            price: number(&row["price"])?,
            fee: match &row["fee"] {
                Value::Null => None,
                value => Some(number(value)?),
            },
            origin: "unknown",
            cover_terms: if instrument == PERP_INSTRUMENT {
                crate::thalex_profit::atoms(&row["amount"], 9)
                    .map(|n| if side == "sell" { -n } else { n })
                    .zip(crate::thalex_profit::atoms(&row["price"], 6))
            } else {
                None
            },
            source,
            time_ns,
        })
    }

    fn attribute(&mut self, account: &AccountKey, covers: &crate::control_execution::DeskCovers) {
        self.origin = match self
            .cover_terms
            .and_then(|(qty, price)| covers.origin(account, &self.id, qty, price))
        {
            Some(hedger_core::hedge_ledger::FillAttribution::Manual) => "manual (desk)",
            Some(hedger_core::hedge_ledger::FillAttribution::Bot) => "bot",
            _ => "unknown",
        };
    }

    fn sort_key(&self) -> (u64, &str) {
        (self.time_ns, &self.id)
    }

    fn merge(&mut self, row: Self) -> Result<bool, &'static str> {
        if self.time_ns != row.time_ns
            || self.instrument != row.instrument
            || self.side != row.side
            || self.quantity != row.quantity
            || self.price != row.price
            || self.cover_terms != row.cover_terms
            || self.fee.zip(row.fee).is_some_and(|(old, new)| old != new)
        {
            return Err(ACTIVITY_CONFLICT);
        }
        let fee = self.fee.or(row.fee);
        let source = if row.source == ActivitySource::Stream {
            row.source
        } else {
            self.source
        };
        let changed = fee != self.fee || source != self.source || self.origin != row.origin;
        self.origin = row.origin;
        self.fee = fee;
        self.source = source;
        Ok(changed)
    }
}

#[derive(Default)]
struct Connection {
    status: ConnectionStatus,
    detail: Option<&'static str>,
}

#[derive(Default)]
pub(crate) struct DashboardState {
    pub(crate) desk_covers: crate::control_execution::DeskCovers,
    revision: u64,
    advisor_generation: u64,
    scope: Option<AccountKey>,
    account: Connection,
    activity: Connection,
    activity_conflict: bool,
    latest: Option<LatestSnapshot>,
    trades: Vec<ActivityRow>,
    episode: Option<(Option<AccountKey>, Value)>,
    episode_failed: bool,
    episode_pending_sequence: u64,
    order_activity_wall_ns: Option<u64>,
    advisor_after_wall_ns: Option<u64>,
    operator_limits: Option<crate::operator_limits::OperatorLimits>,
    operator_limits_error: Option<&'static str>,
}

impl DashboardState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn chart_account(&self) -> Option<AccountKey> {
        self.latest.as_ref()?;
        if self.episode_failed {
            return None;
        }
        self.scope.clone()
    }

    pub(crate) fn configure_operator_limits(
        &mut self,
        limits: Result<Option<crate::operator_limits::OperatorLimits>, &'static str>,
    ) {
        match limits {
            Ok(limits) => {
                self.operator_limits = limits;
                self.operator_limits_error = None;
            }
            Err(error) => {
                self.operator_limits = None;
                self.operator_limits_error = Some(error);
            }
        }
        self.bump_revision();
    }

    /// Create a synthetic read-only dashboard through the normal observation path.
    pub(crate) fn demo(now_ms: u64) -> Self {
        let mut state = Self::new();
        let snapshot = demo_snapshot();
        if let Err(detail) = state.on_snapshot(&snapshot, now_ms, 1) {
            state.account_status(ConnectionStatus::Error, Some(detail));
            return state;
        }
        if let Some(row) = snapshot
            .account_trades
            .rows
            .first()
            .and_then(|row| ActivityRow::from_thalex(row, ActivitySource::Stream))
            && let Err(detail) = state.on_activity(&snapshot.observation.account, row)
        {
            state.activity_status(ConnectionStatus::Error, Some(detail));
            return state;
        }
        state.activity_status(ConnectionStatus::Live, None);
        state
    }

    /// Apply a full snapshot using the service clock and a monotonic watch-run epoch.
    /// The epoch increases when a new watch starts with a reset adapter receipt clock.
    pub(crate) fn on_snapshot(
        &mut self,
        snapshot: &ThalexSnapshot,
        now_ms: u64,
        read_epoch: u64,
    ) -> Result<(), &'static str> {
        let observation = &snapshot.observation;
        self.check_scope(&observation.account)?;
        if !matches!(observation.payload, AccountPayload::Snapshot { .. }) {
            return Err("Dashboard requires a full Thalex account snapshot");
        }
        let observed = (
            read_epoch,
            observation.provenance.session,
            observation.provenance.sequence,
            observation.provenance.received_ns,
        );
        if self
            .latest
            .as_ref()
            .is_some_and(|latest| observed <= latest.observed)
        {
            return Ok(());
        }
        let age_ns = snapshot
            .completed_received_ns
            .checked_sub(snapshot.account_received_ns)
            .filter(|_| observation.provenance.received_ns == snapshot.account_received_ns)
            .ok_or("Invalid Thalex account receipt times")?;
        let raw_positions = snapshot.raw_account["portfolio"]
            .as_array()
            .ok_or("Missing Thalex position records")?;
        if raw_positions.len() > MAX_ACCOUNT_POSITIONS {
            return Err("Thalex dashboard position limit exceeded");
        }
        let mut portfolio = Portfolio::default();
        // Full reads may begin a new private receipt clock. Use the shared portfolio
        // for each authoritative snapshot without carrying that clock into this service.
        let applied = portfolio
            .apply(observation.clone())
            .map_err(|_| "Invalid Thalex portfolio observation")?;
        if applied != ApplyOutcome::Applied {
            return Err("Thalex account snapshot could not be reconciled");
        }
        let account_view = portfolio
            .account(
                &observation.account,
                snapshot.completed_received_ns,
                MAX_ACCOUNT_AGE_NS,
            )
            .ok_or("Thalex account snapshot could not be reconciled")?;
        let raw_by_name: BTreeMap<_, _> = raw_positions
            .iter()
            .filter_map(|row| Some((row["instrument_name"].as_str()?, row)))
            .collect();
        let perp_ticker = snapshot.perp_ticker.as_ref();
        let index = MarkIndex::new(
            perp_ticker.map(|ticker| &ticker.value),
            perp_ticker.and_then(|ticker| ticker.mark.as_ref()),
        );
        let details = account_view
            .positions
            .keys()
            .map(|name| {
                let evidence = snapshot.option_greek_evidence.get(name);
                let (ticker, mark) = if name == PERP_INSTRUMENT {
                    (
                        perp_ticker.map(|ticker| &ticker.value),
                        perp_ticker.and_then(|ticker| ticker.mark.as_ref()),
                    )
                } else {
                    (
                        evidence.map(|evidence| &evidence.ticker.value),
                        snapshot.option_marks.get(name),
                    )
                };
                let calculated = evidence.is_some_and(|evidence| {
                    evidence.calculation["field_sources"]
                        .as_object()
                        .is_some_and(|sources| {
                            sources
                                .values()
                                .any(|source| source == "calculated_forward_black76")
                        })
                });
                let expiry = evidence
                    .and_then(|evidence| evidence.instrument.as_ref())
                    .and_then(|metadata| metadata.value["expiration_timestamp"].as_u64());
                (
                    name.clone(),
                    PositionDetails::new(
                        raw_by_name.get(name.as_str()).copied(),
                        ticker,
                        mark,
                        calculated,
                        expiry,
                    ),
                )
            })
            .collect();
        self.bind_scope(&observation.account)?;
        let requested_after = |at| {
            snapshot.account_requested_wall_ns.is_some_and(|requested| {
                requested > at && requested <= snapshot.account_received_wall_ns
            })
        };
        if self.order_activity_wall_ns.is_some_and(requested_after) {
            self.order_activity_wall_ns = None;
        }
        if self.advisor_after_wall_ns.is_some_and(requested_after) {
            self.advisor_after_wall_ns = None;
        }
        self.latest = Some(LatestSnapshot {
            portfolio,
            observed,
            snapshot_ns: snapshot.completed_received_ns,
            received_ms: now_ms,
            age_ns,
            index,
            details,
            readiness: crate::dashboard_readiness::SnapshotEvidence::from_snapshot(snapshot),
        });
        self.account_status(ConnectionStatus::Live, None);
        self.bump_revision();
        // The private stream can precede the durable order receipt.
        for trade in &mut self.trades {
            trade.attribute(&observation.account, &self.desk_covers);
        }
        for native in snapshot
            .account_trades
            .rows
            .iter()
            .chain(&snapshot.recent_trades.rows)
        {
            if let Some(row) = ActivityRow::from_thalex(native, ActivitySource::History) {
                // The account snapshot is independently authoritative. Trade conflicts
                // are preserved as an activity error without discarding account values.
                let _ = self.on_activity(&observation.account, row);
            }
        }
        Ok(())
    }

    /// Apply a normalized fill to the most recent activity window in venue time order.
    pub(crate) fn on_activity(
        &mut self,
        account: &AccountKey,
        mut row: ActivityRow,
    ) -> Result<(), &'static str> {
        self.bind_scope(account)?;
        row.attribute(account, &self.desk_covers);
        if let Some(previous) = self
            .trades
            .iter_mut()
            .find(|previous| previous.id == row.id)
        {
            match previous.merge(row) {
                Ok(true) => self.bump_revision(),
                Ok(false) => {}
                Err(error) => {
                    if !self.activity_conflict {
                        self.activity_conflict = true;
                        if self.activity.status == ConnectionStatus::Live {
                            self.bump_advisor_generation();
                        }
                        self.bump_revision();
                    }
                    return Err(error);
                }
            }
            return Ok(());
        }
        let index = self
            .trades
            .partition_point(|entry| entry.sort_key() > row.sort_key());
        if index < MAX_ACTIVITY_ROWS {
            if self.trades.len() == MAX_ACTIVITY_ROWS {
                self.trades.pop();
            }
            self.trades.insert(index, row);
            self.bump_revision();
        }
        Ok(())
    }

    /// Suspend shadow proposals after scoped orders change until a newer full read.
    pub(crate) fn on_order_activity(
        &mut self,
        account: &AccountKey,
        rows: &[Value],
        snapshot: bool,
        received_wall_ns: Option<u64>,
    ) -> Result<(), &'static str> {
        self.bind_scope(account)?;
        if snapshot
            || rows.iter().any(|row| {
                crate::testnet_cover::order_targets_perpetual(row, "account.orders").unwrap_or(true)
            })
        {
            // Only a later authoritative account read can supersede an order update.
            // An unavailable clock fails closed rather than renewing an old quote.
            self.invalidate_shadow_after(received_wall_ns);
        }
        Ok(())
    }

    /// Every fill changes advisor exposure; BTC fills also expire shadow hedge Greeks.
    pub(crate) fn on_portfolio_activity(
        &mut self,
        account: &AccountKey,
        row: &Value,
        received_wall_ns: Option<u64>,
    ) -> Result<(), &'static str> {
        self.bind_scope(account)?;
        if row["instrument_name"]
            .as_str()
            .is_none_or(|name| name.starts_with("BTC-"))
        {
            self.invalidate_shadow_after(received_wall_ns);
        } else {
            self.invalidate_advisor_after(received_wall_ns);
        }
        Ok(())
    }

    fn invalidate_shadow_after(&mut self, received_wall_ns: Option<u64>) {
        let at = received_wall_ns.unwrap_or(u64::MAX);
        self.order_activity_wall_ns =
            Some(self.order_activity_wall_ns.map_or(at, |old| old.max(at)));
        self.bump_advisor_generation();
        self.bump_revision();
    }

    /// Update account connectivity using a service-owned, sanitized message.
    pub(crate) fn account_status(
        &mut self,
        status: ConnectionStatus,
        detail: Option<&'static str>,
    ) {
        if self.account.status != status || self.account.detail != detail {
            if self.account.status == ConnectionStatus::Live && status != ConnectionStatus::Live {
                self.bump_advisor_generation();
            }
            self.account = Connection { status, detail };
            self.bump_revision();
        }
    }

    /// Update activity connectivity independently of account polling and fill completeness.
    pub(crate) fn activity_status(
        &mut self,
        status: ConnectionStatus,
        detail: Option<&'static str>,
    ) {
        if self.activity.status != status || self.activity.detail != detail {
            if self.activity.status == ConnectionStatus::Live
                && status != ConnectionStatus::Live
                && !self.activity_conflict
            {
                self.bump_advisor_generation();
            }
            self.activity = Connection { status, detail };
            self.bump_revision();
        }
    }

    /// Pin an authenticated source to the dashboard's one Thalex testnet account.
    pub(crate) fn bind_scope(&mut self, account: &AccountKey) -> Result<(), &'static str> {
        self.check_scope(account)?;
        if self.scope.is_none() {
            self.scope = Some(account.clone());
            self.bump_advisor_generation();
            self.bump_revision();
        }
        Ok(())
    }

    /// Require a new account read after private activity starts or reconnects.
    pub(crate) fn advisor_stream_started(&mut self, received_wall_ns: Option<u64>) {
        self.invalidate_advisor_after(received_wall_ns);
    }

    fn invalidate_advisor_after(&mut self, received_wall_ns: Option<u64>) {
        let at = received_wall_ns.unwrap_or(u64::MAX);
        self.advisor_after_wall_ns = Some(self.advisor_after_wall_ns.map_or(at, |old| old.max(at)));
        self.bump_advisor_generation();
    }

    /// Wait for a newer full account read after scoped activity or stream startup.
    pub(crate) fn advisor_source(&self, now_ms: u64) -> Option<(Value, String, u64)> {
        if self.order_activity_wall_ns.is_some() || self.advisor_after_wall_ns.is_some() {
            return None;
        }
        let account = serde_json::to_vec(self.scope.as_ref()?).ok()?;
        let scope_key = URL_SAFE_NO_PAD.encode(digest(&SHA256, &account).as_ref());
        Some((self.view(now_ms), scope_key, self.advisor_generation))
    }

    /// Receive a durable accounting projection from the single journal worker.
    pub(crate) fn episode_update(&mut self, account: Option<AccountKey>, value: Value) {
        if self.episode_failed {
            return;
        }
        self.episode = Some((account, value));
        self.bump_revision();
    }

    /// Mark source evidence as pending until its durable worker acknowledgment.
    pub(crate) fn episode_pending(&mut self, sequence: u64) {
        self.episode_pending_sequence = self.episode_pending_sequence.max(sequence);
        self.bump_revision();
    }

    /// Latch loss of the event queue so an earlier queued view cannot hide it.
    pub(crate) fn episode_error(&mut self, reason: &'static str) {
        let error = crate::episode_runtime::error_view(reason);
        if self.episode.as_ref().is_some_and(|(account, _)| {
            account
                .as_ref()
                .is_some_and(|account| self.scope.as_ref() != Some(account))
        }) {
            self.episode = None;
        }
        if let Some((_, view)) = &mut self.episode {
            if let (Some(view), Some(error)) = (view.as_object_mut(), error.as_object()) {
                view.extend(error.clone());
            }
        } else {
            self.episode = Some((None, error));
        }
        self.episode_failed = true;
        self.bump_revision();
    }

    /// Render a JSON view using the latest observations and the caller's current receipt time.
    pub(crate) fn view(&self, now_ms: u64) -> Value {
        let context = self
            .latest
            .as_ref()
            .zip(self.scope.as_ref())
            .and_then(|(latest, scope)| {
                let elapsed_ns = now_ms
                    .saturating_sub(latest.received_ms)
                    .saturating_mul(NS_PER_MS);
                let age = latest.age_ns.saturating_add(elapsed_ns);
                let account = latest.portfolio.account(
                    scope,
                    latest.snapshot_ns.saturating_add(elapsed_ns),
                    MAX_ACCOUNT_AGE_NS,
                )?;
                Some((latest, account, elapsed_ns, age))
            });
        let account_age_ns = context.as_ref().map(|(_, _, _, age)| *age);
        let account_status = match (self.account.status, account_age_ns) {
            (ConnectionStatus::Live, Some(age)) if age < MAX_ACCOUNT_AGE_NS => {
                ConnectionStatus::Live
            }
            (ConnectionStatus::Live, Some(_)) => ConnectionStatus::Stale,
            (ConnectionStatus::Live, None) => ConnectionStatus::Connecting,
            (status, _) => status,
        };
        let activity_status =
            if self.activity_conflict && self.activity.status == ConnectionStatus::Live {
                ConnectionStatus::Error
            } else {
                self.activity.status
            };
        let account_live = account_status == ConnectionStatus::Live;
        let activity_live = activity_status == ConnectionStatus::Live;
        let metrics = context.as_ref().map(|(_, account, _, _)| account.metrics);
        let summary = summary(metrics);
        let (positions, greeks, inventory) = context.map_or_else(
            || {
                (
                    Vec::new(),
                    aggregate_greeks(Greeks::default(), None, false),
                    None,
                )
            },
            |(latest, account, elapsed_ns, _)| {
                let mut btc_mark_expired = false;
                let mut calculated = false;
                let positions: Vec<_> = account
                    .positions
                    .iter()
                    .filter_map(|(name, position)| {
                        let details = latest.details.get(name)?;
                        let current =
                            account_live && details.greeks_current(position.kind, elapsed_ns);
                        if position.underlying.as_deref() == Some(UNDERLYING) {
                            btc_mark_expired |= position.kind == PositionKind::Option && !current;
                            calculated |= current && details.calculated;
                        }
                        Some(details.view(position, account_live, elapsed_ns))
                    })
                    .collect();
                let greeks = if account_live && !btc_mark_expired {
                    account.greeks(UNDERLYING)
                } else {
                    Greeks::default()
                };
                let index = account_live
                    .then(|| latest.index.fresh_index(elapsed_ns))
                    .flatten();
                let inventory = Some(
                    account
                        .positions
                        .get(PERP_INSTRUMENT)
                        .map_or(0.0, |position| position.quantity),
                );
                (
                    positions,
                    aggregate_greeks(greeks, index, calculated),
                    inventory,
                )
            },
        );
        let mut hedge = hedge(inventory, account_live);
        let mut acknowledged = 0;
        if let Some((account, projection)) = &self.episode {
            // Replayed journal values remain hidden until their account is authenticated.
            if account
                .as_ref()
                .is_none_or(|account| self.scope.as_ref() == Some(account))
                && let (Some(hedge), Some(projection)) =
                    (hedge.as_object_mut(), projection.as_object())
            {
                hedge.extend(projection.clone());
                acknowledged = projection
                    .get("receipt_sequence")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
            }
        }
        let pending = acknowledged < self.episode_pending_sequence;
        let mark_current = self.latest.as_ref().is_some_and(|latest| {
            latest.index.is_fresh(
                now_ms
                    .saturating_sub(latest.received_ms)
                    .saturating_mul(NS_PER_MS),
            )
        });
        if !account_live || !activity_live || pending {
            hedge["reconciled"] = json!(false);
            hedge["valuation_fresh"] = json!(false);
            hedge["unrealized_pnl"] = Value::Null;
            if hedge["state"] != "blocked" {
                hedge["state"] = json!("awaiting_sync");
                hedge["history_status"] = json!("pending_reconciliation");
                hedge["reason"] = json!(if pending {
                    "Waiting for the latest hedge evidence to be durably journaled and reconciled."
                } else {
                    "Account or activity feed is not live; current episode valuation is unavailable."
                });
                if pending {
                    hedge["journal_status"] = json!("starting");
                }
            }
        } else if inventory.is_some_and(|inventory| inventory != 0.0) && !mark_current {
            hedge["valuation_fresh"] = json!(false);
            hedge["unrealized_pnl"] = Value::Null;
            if hedge["state"] != "blocked" {
                hedge["history_status"] = json!("mark_unavailable");
                hedge["reason"] =
                    json!("The hedge mark has expired; waiting for a fresh valuation.");
            }
        }
        let shadow_reason = if !account_live || !activity_live {
            Some("Account or activity feed is not live.")
        } else if pending {
            Some("The latest hedge evidence is waiting for durable acknowledgment.")
        } else if self.order_activity_wall_ns.is_some() {
            Some(
                "Portfolio or order activity changed; waiting for a newer account and open-order snapshot.",
            )
        } else if hedge["journal_status"] != "durable" {
            Some("The episode journal is not available.")
        } else if inventory.is_some_and(|inventory| inventory != 0.0) && !mark_current {
            Some("The hedge mark is no longer fresh.")
        } else {
            None
        };
        if shadow_reason.is_some() || hedge["reconciled"] != true {
            hedge["short_ownership"] = Value::Null;
        }
        if hedge.get("shadow_exit").is_none() {
            hedge["shadow_exit"] =
                crate::shadow_runtime::unavailable("Waiting for shadow evidence.");
        }
        if let Some(shadow) = hedge.get_mut("shadow_exit") {
            let elapsed = shadow["publication_ms"]
                .as_u64()
                .and_then(|published| now_ms.checked_sub(published));
            let expired = elapsed
                .is_none_or(|elapsed| elapsed >= shadow["fresh_for_ms"].as_u64().unwrap_or(0));
            if let Some(reason) = shadow_reason {
                crate::shadow_runtime::expire(shadow, reason);
            } else if expired {
                crate::shadow_runtime::expire(
                    shadow,
                    "Shadow book or account evidence has expired.",
                );
            }
        }
        let journal_durable = hedge["journal_status"] == "durable";
        let execution_readiness =
            crate::dashboard_readiness::checks(crate::dashboard_readiness::Context {
                account_live,
                activity_live,
                pending,
                portfolio_pending: self.order_activity_wall_ns.is_some()
                    || self.advisor_after_wall_ns.is_some(),
                hedge: &hedge,
                summary: &summary,
                snapshot: self.latest.as_ref().map(|latest| &latest.readiness),
                limits: self.operator_limits.as_ref(),
                limits_error: self.operator_limits_error,
            });
        if let Some(blockers) = hedge["shadow_exit"]["execution_blockers"].as_array_mut() {
            if execution_readiness[1]["status"] == "pass" {
                blockers.retain(|value| value != "operator limits unverified");
            } else if execution_readiness[1]["status"] == "blocked" {
                for value in blockers.iter_mut() {
                    if value == "operator limits unverified" {
                        *value = json!("Operator budget blocks additional risk.");
                    }
                }
            }
        }
        let error = self
            .account
            .detail
            .or(self.activity.detail)
            .or(self.activity_conflict.then_some(ACTIVITY_CONFLICT));
        json!({
            "schema_version": 1,
            "revision": self.revision,
            "mode": "read_only",
            "orders_enabled": false,
            "venue": VENUE,
            "account_label": self.scope.as_ref().map(|_| "Thalex testnet account"),
            "connection": {
                "account": account_status,
                "activity": activity_status,
                "account_age_ms": account_age_ns.map(|age| age / NS_PER_MS),
                "last_error": error,
            },
            "summary": summary,
            "greeks": greeks,
            "positions": positions,
            "activity": self.trades,
            "hedge": hedge,
            "operator_risk": self.operator_limits.as_ref().map(|limits| limits.view()),
            "readiness": [
                readiness("read_only", "Read-only service", true, "Order submission is disabled."),
                readiness("account", "Account snapshot", account_live, if account_live { "Thalex account snapshot is fresh." } else { "Fresh Thalex account data required." }),
                readiness("activity", "Private activity connection", activity_live, "Private trade stream connectivity."),
                readiness("journal", "Durable episode journal", journal_durable, "Observed hedge events must be saved before their accounting is published."),
                execution_readiness[0],
                execution_readiness[1],
                execution_readiness[2],
                execution_readiness[3],
            ],
        })
    }

    fn check_scope(&self, account: &AccountKey) -> Result<(), &'static str> {
        if account.venue != VENUE
            || account.account.trim().is_empty()
            || self.scope.as_ref().is_some_and(|scope| scope != account)
        {
            return Err("Thalex dashboard account scope mismatch");
        }
        Ok(())
    }

    fn bump_revision(&mut self) {
        self.revision = self.revision.saturating_add(1);
    }

    fn bump_advisor_generation(&mut self) {
        self.advisor_generation = self.advisor_generation.saturating_add(1);
    }
}

struct LatestSnapshot {
    portfolio: Portfolio,
    observed: (u64, u64, Option<u64>, u64),
    snapshot_ns: u64,
    received_ms: u64,
    age_ns: u64,
    index: MarkIndex,
    details: BTreeMap<String, PositionDetails>,
    readiness: crate::dashboard_readiness::SnapshotEvidence,
}

struct MarkIndex {
    index: Option<f64>,
    age_ns: Option<u64>,
}

impl MarkIndex {
    fn new(ticker: Option<&Value>, mark: Option<&OptionMark>) -> Self {
        Self {
            index: ticker.and_then(|value| positive(&value["index"])),
            age_ns: mark
                .filter(|mark| mark.fresh)
                .and_then(|mark| mark.source_age_ns),
        }
    }

    fn is_fresh(&self, elapsed_ns: u64) -> bool {
        self.age_ns
            .is_some_and(|age| age.saturating_add(elapsed_ns) < MAX_ACCOUNT_AGE_NS)
    }

    fn fresh_index(&self, elapsed_ns: u64) -> Option<f64> {
        self.index.filter(|_| self.is_fresh(elapsed_ns))
    }
}

struct PositionDetails {
    average_price: Option<f64>,
    account_mark_price: Option<f64>,
    ticker_mark_price: Option<f64>,
    realized_pnl: Option<f64>,
    unrealized_pnl: Option<f64>,
    index: MarkIndex,
    calculated: bool,
    expiry: Option<u64>,
}

impl PositionDetails {
    fn new(
        row: Option<&Value>,
        ticker: Option<&Value>,
        mark: Option<&OptionMark>,
        calculated: bool,
        expiry: Option<u64>,
    ) -> Self {
        let raw = |key: &str| row.and_then(|row| number(&row[key]));
        Self {
            average_price: raw("average_price"),
            account_mark_price: raw("mark_price"),
            ticker_mark_price: ticker.and_then(|ticker| number(&ticker["mark_price"])),
            realized_pnl: raw("session_realised_pnl")
                .or_else(|| raw("realised_pnl"))
                .or_else(|| raw("realized_pnl")),
            unrealized_pnl: raw("unrealised_pnl").or_else(|| raw("unrealized_pnl")),
            index: MarkIndex::new(ticker, mark),
            calculated,
            expiry,
        }
    }

    fn greeks_current(&self, kind: PositionKind, elapsed_ns: u64) -> bool {
        match kind {
            PositionKind::Option => self.index.is_fresh(elapsed_ns),
            PositionKind::Perpetual => true,
            PositionKind::Other => false,
        }
    }

    fn view(&self, position: &Position, account_live: bool, elapsed_ns: u64) -> Value {
        let current = account_live && self.greeks_current(position.kind, elapsed_ns);
        let scale = |value| {
            if current {
                product(value, Some(position.quantity))
            } else {
                None
            }
        };
        let delta = scale(position.per_unit.delta);
        let gamma = scale(position.per_unit.gamma);
        let vega = scale(position.per_unit.vega);
        let theta = scale(position.per_unit.theta);
        let index = account_live
            .then(|| self.index.fresh_index(elapsed_ns))
            .flatten();
        let source = match position.kind {
            _ if [delta, gamma, vega, theta].iter().all(Option::is_none) => "unavailable",
            PositionKind::Perpetual => "linear_perpetual",
            PositionKind::Option if self.calculated => "venue_and_calculated_forward_black76",
            PositionKind::Option => "venue",
            PositionKind::Other => "unavailable",
        };
        let mark_price = self.account_mark_price.or_else(|| {
            self.index
                .is_fresh(elapsed_ns)
                .then_some(self.ticker_mark_price)
                .flatten()
        });
        json!({
            "instrument": position.instrument,
            "underlying": position.underlying,
            "kind": position.kind,
            "option_right": position.option_right,
            "expiry": self.expiry,
            "quantity": position.quantity,
            "average_price": self.average_price,
            "mark_price": mark_price,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "cash_delta": product(delta, index),
            "cash_gamma": cash_gamma(gamma, index),
            "greek_source": source,
            "stale": !account_live || (position.kind == PositionKind::Option && !current),
        })
    }
}

fn summary(metrics: Option<&AccountMetrics>) -> Value {
    let margin_equity = metrics.and_then(|metrics| metrics.margin_equity);
    let required_margin = metrics.and_then(|metrics| metrics.required_margin);
    let utilization = required_margin
        .zip(margin_equity)
        .and_then(|(required, margin)| {
            (required >= 0.0 && margin > 0.0)
                .then(|| required / margin * 100.0)
                .and_then(finite)
        });
    json!({
        "currency": "USD",
        "equity": metrics.and_then(|metrics| metrics.equity),
        "margin_equity": margin_equity,
        "available_margin": metrics.and_then(|metrics| metrics.available_margin),
        "required_margin": required_margin,
        "margin_utilization_pct": utilization,
        "realized_pnl": metrics.and_then(|metrics| metrics.realized_pnl),
        "unrealized_pnl": metrics.and_then(|metrics| metrics.unrealized_pnl),
        "fees": metrics.and_then(|metrics| metrics.fees),
        "funding": metrics.and_then(|metrics| metrics.funding),
    })
}

fn aggregate_greeks(greeks: Greeks, index: Option<f64>, calculated: bool) -> Value {
    let cash_delta = product(greeks.delta, index);
    let cash_gamma = cash_gamma(greeks.gamma, index);
    let available = [
        greeks.delta,
        greeks.gamma,
        greeks.vega,
        greeks.theta,
        cash_delta,
        cash_gamma,
    ];
    let status = if available.iter().all(Option::is_some) {
        "ready"
    } else if available.iter().any(Option::is_some) {
        "partial"
    } else {
        "unavailable"
    };
    let source = match (status, calculated) {
        ("unavailable", _) => "unavailable",
        (_, true) => "portfolio_with_calculated_forward_black76",
        _ => "portfolio",
    };
    json!({
        "underlying": UNDERLYING,
        "delta": greeks.delta,
        "gamma": greeks.gamma,
        "vega": greeks.vega,
        "theta": greeks.theta,
        "cash_delta": cash_delta,
        "cash_gamma": cash_gamma,
        "index": index,
        "status": status,
        "source": source,
    })
}

fn hedge(inventory: Option<f64>, account_live: bool) -> Value {
    let (state, reason) = if !account_live {
        (
            "awaiting_sync",
            "Waiting for a fresh Thalex account snapshot.",
        )
    } else if inventory == Some(0.0) {
        ("flat", "The account has no open BTC perpetual position.")
    } else {
        (
            "awaiting_sync",
            "The account has a BTC perpetual position. Episode metrics require reconciled fills and costs.",
        )
    };
    json!({
        "state": state,
        "inventory": inventory,
        "max_inventory": null,
        "worst_pnl": null,
        "target": null,
        "realized_pnl": null,
        "unrealized_pnl": null,
        "candidate": null,
        "reason": reason,
    })
}

fn readiness(id: &str, label: &str, pass: bool, detail: &str) -> Value {
    json!({"id": id, "label": label, "status": if pass { "pass" } else { "waiting" }, "detail": detail})
}

fn valid_instrument(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_/+.".contains(&byte))
}

fn number(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse().ok())
        .and_then(finite)
}

fn positive(value: &Value) -> Option<f64> {
    number(value).filter(|value| *value > 0.0)
}

fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

fn product(value: Option<f64>, factor: Option<f64>) -> Option<f64> {
    finite(value? * factor?)
}

fn cash_gamma(gamma: Option<f64>, index: Option<f64>) -> Option<f64> {
    let index = index?;
    finite(gamma? * index * index * 0.01)
}

pub(crate) fn demo_snapshot() -> ThalexSnapshot {
    const CALL: &str = "BTC-26MAR27-75000-C";
    const PUT: &str = "BTC-26MAR27-70000-P";
    const WALL_NS: u64 = 1_796_659_200_000_000_000;
    let received_ns = 100 * NS_PER_MS;
    let completed_ns = 350 * NS_PER_MS;
    let scope = AccountKey {
        venue: VENUE.into(),
        account: "synthetic-dashboard".into(),
    };
    let mark = || OptionMark {
        received_ns: 200 * NS_PER_MS,
        source_ns: Some(WALL_NS - 250 * NS_PER_MS),
        source_age_ns: Some(500 * NS_PER_MS),
        fresh: true,
    };
    let ticker = |price: f64| ThalexRpcObservation {
        value: json!({"index": 75_000.0, "mark_price": price}),
        received_ns: 200 * NS_PER_MS,
        received_wall_ns: WALL_NS + 100 * NS_PER_MS,
        mark: Some(mark()),
    };
    let evidence = |price| OptionGreekEvidence {
        ticker: ticker(price),
        instrument: Some(ThalexRpcObservation {
            value: json!({"expiration_timestamp": 1_806_048_000_u64}),
            received_ns,
            received_wall_ns: WALL_NS,
            mark: None,
        }),
        calculation: json!({"field_sources": {"delta": "venue", "gamma": "calculated_forward_black76", "vega": "calculated_forward_black76", "theta": "calculated_forward_black76"}}),
    };
    let option = |name: &str, quantity, right, per_unit| Position {
        instrument: name.into(),
        underlying: Some(UNDERLYING.into()),
        kind: PositionKind::Option,
        option_right: Some(right),
        origin: PositionOrigin::Unknown,
        quantity,
        per_unit,
    };
    let metrics = AccountMetrics {
        currency: "USD".into(),
        equity: None,
        margin_equity: Some(125_430.0),
        available_margin: Some(102_780.0),
        required_margin: Some(22_650.0),
        realized_pnl: Some(14.38),
        unrealized_pnl: Some(168.75),
        fees: Some(0.0),
        funding: None,
        ..AccountMetrics::default()
    };
    let positions = vec![
        option(
            CALL,
            0.5,
            OptionRight::Call,
            Greeks {
                delta: Some(0.625),
                gamma: Some(0.0002),
                vega: Some(125.0),
                theta: Some(-25.0),
            },
        ),
        option(
            PUT,
            -0.25,
            OptionRight::Put,
            Greeks {
                delta: Some(-0.25),
                gamma: Some(0.0001),
                vega: Some(92.0),
                theta: Some(-17.0),
            },
        ),
        Position {
            instrument: PERP_INSTRUMENT.into(),
            underlying: Some(UNDERLYING.into()),
            kind: PositionKind::Perpetual,
            option_right: None,
            origin: PositionOrigin::Unknown,
            quantity: -0.125,
            per_unit: Greeks {
                delta: Some(1.0),
                gamma: Some(0.0),
                vega: Some(0.0),
                theta: Some(0.0),
            },
        },
    ];
    let history = |rows: Vec<Value>| ThalexHistory {
        row_received_ns: vec![300 * NS_PER_MS; rows.len()],
        rows,
        status: ThalexHistoryStatus::Exhausted,
        requested_since_wall_ns: WALL_NS - 86_400_000_000_000,
        requested_through_wall_ns: WALL_NS,
        oldest_source_wall_ns: None,
        received_ns: Some(300 * NS_PER_MS),
    };
    let perp = json!({"instrument_name": PERP_INSTRUMENT, "position": -0.125,
        "average_price": 75_050.0,"mark_price": 75_100.0,"unrealised_pnl": -6.25});
    ThalexSnapshot {
        observation: AccountObservation {
            account: scope,
            provenance: Provenance {
                session: 1,
                sequence: Some(1),
                received_ns,
                source_ns: None,
            },
            payload: AccountPayload::Snapshot { metrics, positions },
        },
        account_received_ns: received_ns,
        account_received_wall_ns: WALL_NS,
        account_requested_wall_ns: Some(WALL_NS - NS_PER_MS),
        orders_received_ns: 150 * NS_PER_MS,
        completed_received_ns: completed_ns,
        option_marks: BTreeMap::from([(CALL.into(), mark()), (PUT.into(), mark())]),
        option_greek_evidence: BTreeMap::from([
            (CALL.into(), evidence(3_250.0)),
            (PUT.into(), evidence(1_375.0)),
        ]),
        open_orders: Vec::new(),
        raw_account: json!({"portfolio": [
            {"instrument_name": CALL,"position": 0.5,"average_price": 2_850.0,"mark_price": 3_250.0,"unrealised_pnl": 200.0,"session_realised_pnl": 0.0},
            {"instrument_name": PUT,"position": -0.25,"average_price": 1_275.0,"mark_price": 1_375.0,"unrealised_pnl": -25.0},
            &perp,
        ]}),
        perp_position: Some(perp),
        perp_funding: None,
        perp_instrument: None,
        perp_ticker: Some(ticker(75_100.0)),
        perp_book: None,
        perp_margin: None,
        recent_trades: history(Vec::new()),
        account_trades: history(vec![
            json!({"trade_id": "demo-3", "order_id": "demo-order-3", "instrument_name": PERP_INSTRUMENT, "direction": "sell", "amount": 0.125, "price": 75_050.0, "fee": 0.4, "time": 1_796_659_191}),
            json!({"trade_id": "demo-2", "order_id": "demo-order-2", "instrument_name": PUT, "direction": "sell", "amount": 0.25, "price": 1275.0, "fee": 0.0, "time": 1_796_659_163}),
            json!({"trade_id": "demo-1", "order_id": "demo-order-1", "instrument_name": CALL, "direction": "buy", "amount": 0.5, "price": 2850.0, "fee": 0.0, "time": 1_796_659_137}),
        ]),
        daily_marks: history(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(view: &Value, key: &str) -> f64 {
        view[key].as_f64().unwrap()
    }

    #[test]
    fn waiting_state_distinguishes_unknown_data_from_a_flat_account() {
        let view = DashboardState::new().view(0);
        assert_eq!(view["orders_enabled"], false);
        assert_eq!(view["connection"]["account"], "connecting");
        assert_eq!(view["greeks"]["status"], "unavailable");
        assert_eq!(view["hedge"]["state"], "awaiting_sync");
        assert!(view["hedge"]["inventory"].is_null());
    }

    #[test]
    fn projection_preserves_reported_zeroes_and_unknown_values() {
        let view = DashboardState::demo(1_000).view(1_000);
        assert_eq!(view["summary"]["fees"], 0.0);
        assert!(view["summary"]["funding"].is_null());
        assert!(view["summary"]["equity"].is_null());
        assert_eq!(view["summary"]["margin_equity"], 125_430.0);
        let call = &view["positions"][1];
        assert_eq!(call["realized_pnl"], 0.0);
        assert_eq!(call["unrealized_pnl"], 200.0);
        assert!(view["positions"][0]["realized_pnl"].is_null());
    }

    #[test]
    fn portfolio_scales_two_options_and_short_perpetual_once() {
        let view = DashboardState::demo(1_000).view(1_000);
        let greeks = &view["greeks"];
        assert_eq!(greeks["status"], "ready");
        assert_eq!(
            greeks["source"],
            "portfolio_with_calculated_forward_black76"
        );
        assert_eq!(read(greeks, "delta"), 0.25);
        assert!((read(greeks, "gamma") - 0.000_075).abs() < 1e-12);
        assert_eq!(read(greeks, "vega"), 39.5);
        assert_eq!(read(greeks, "theta"), -8.25);
        assert_eq!(read(greeks, "cash_delta"), 18_750.0);
        assert!((read(greeks, "cash_gamma") - 4218.75).abs() < 1e-8);
        assert_eq!(view["positions"][0]["delta"], 0.0625);
    }

    #[test]
    fn stale_or_disconnected_accounts_keep_last_known_positions() {
        let mut state = DashboardState::demo(1_000);
        assert_eq!(state.view(1_010)["connection"]["account_age_ms"], 260);
        assert_eq!(state.view(15_749)["connection"]["account"], "live");
        let stale = state.view(15_750);
        assert_eq!(stale["connection"]["account"], "stale");
        assert_eq!(stale["positions"][0]["quantity"], -0.25);
        assert_eq!(stale["positions"][0]["stale"], true);
        assert!(stale["greeks"]["delta"].is_null());
        state.account_status(
            ConnectionStatus::Disconnected,
            Some("Account feed disconnected"),
        );
        let disconnected = state.view(1_020);
        assert_eq!(disconnected["connection"]["account"], "disconnected");
        assert_eq!(disconnected["connection"]["activity"], "live");
        assert_eq!(disconnected["positions"][0]["quantity"], -0.25);
    }

    #[test]
    fn option_mark_expires_before_the_account_receipt() {
        let state = DashboardState::demo(1_000);
        let view = state.view(15_500);
        assert_eq!(view["connection"]["account"], "live");
        assert_eq!(view["greeks"]["status"], "unavailable");
        assert_eq!(view["positions"][0]["stale"], true);
        assert!(view["positions"][0]["delta"].is_null());
    }

    #[test]
    fn account_metrics_cannot_be_reinterpreted_as_hedge_episode_metrics() {
        let view = DashboardState::demo(1_000).view(1_000);
        let hedge = &view["hedge"];
        assert_eq!(hedge["inventory"], -0.125);
        assert_eq!(hedge["state"], "awaiting_sync");
        for key in [
            "worst_pnl",
            "realized_pnl",
            "unrealized_pnl",
            "target",
            "candidate",
        ] {
            assert!(hedge[key].is_null(), "{key}");
        }
        assert_eq!(view["summary"]["realized_pnl"], 14.38);
        assert!(
            view["readiness"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| { row["id"] == "fill_sync" && row["status"] == "waiting" })
        );
    }

    #[test]
    fn scope_conflicts_cannot_overwrite_account_or_activity() {
        let mut state = DashboardState::demo(1_000);
        let mut snapshot = demo_snapshot();
        snapshot.observation.account.account = "different".into();
        let before = state.view(1_000);
        assert!(state.on_snapshot(&snapshot, 1_000, 1).is_err());
        assert!(
            state
                .on_activity(
                    &snapshot.observation.account,
                    ActivityRow::from_thalex(
                        &snapshot.account_trades.rows[0],
                        ActivitySource::Stream,
                    )
                    .unwrap()
                )
                .is_err()
        );
        assert_eq!(state.view(1_000), before);
    }

    #[test]
    fn advisor_source_requires_an_authenticated_scope_and_keeps_its_identifier_private() {
        let mut state = DashboardState::new();
        assert!(state.advisor_source(0).is_none());
        let account = AccountKey {
            venue: VENUE.into(),
            account: "synthetic-account-id".into(),
        };
        state.bind_scope(&account).unwrap();
        let (view, key, generation) = state.advisor_source(0).unwrap();
        assert_eq!(generation, 1);
        assert_eq!(URL_SAFE_NO_PAD.decode(&key).unwrap().len(), 32);
        assert!(!view.to_string().contains(&account.account));

        state.bind_scope(&account).unwrap();
        let (_, rebound_key, rebound_generation) = state.advisor_source(0).unwrap();
        assert_eq!((rebound_key, rebound_generation), (key.clone(), generation));

        let mut other = DashboardState::new();
        other
            .bind_scope(&AccountKey {
                venue: VENUE.into(),
                account: "another-synthetic-account-id".into(),
            })
            .unwrap();
        assert_ne!(other.advisor_source(0).unwrap().1, key);
    }

    #[test]
    fn advisor_generation_tracks_lost_connections_and_ignores_detail_changes() {
        let mut state = DashboardState::demo(1_000);
        let (_, key, generation) = state.advisor_source(1_000).unwrap();
        state.activity_status(ConnectionStatus::Live, Some("Changed detail"));
        assert_eq!(state.advisor_source(1_000).unwrap().2, generation);
        state.activity_status(ConnectionStatus::Disconnected, None);
        assert_eq!(state.advisor_source(1_000).unwrap().2, generation + 1);
        state.activity_status(ConnectionStatus::Connecting, None);
        assert_eq!(state.advisor_source(1_000).unwrap().2, generation + 1);
        state.activity_status(ConnectionStatus::Live, None);
        state.account_status(ConnectionStatus::Disconnected, None);
        let (view, current_key, current_generation) = state.advisor_source(1_000).unwrap();
        assert_eq!(view["connection"]["account"], "disconnected");
        assert_eq!(current_key, key);
        assert_eq!(current_generation, generation + 2);
    }

    #[test]
    fn advisor_reconnect_waits_for_an_account_request_started_after_the_stream() {
        let mut state = DashboardState::demo(1_000);
        let (_, scope, generation) = state.advisor_source(1_000).unwrap();
        let mut native = demo_snapshot();
        let reconnected_at = native.account_received_wall_ns + 10;

        state.activity_status(ConnectionStatus::Disconnected, None);
        state.advisor_stream_started(Some(reconnected_at));
        state.activity_status(ConnectionStatus::Live, None);
        assert!(state.advisor_source(1_000).is_none());

        native.account_requested_wall_ns = Some(reconnected_at - 1);
        native.account_received_wall_ns = reconnected_at + 10;
        native.observation.provenance.sequence = Some(2);
        state.on_snapshot(&native, 1_001, 1).unwrap();
        assert!(state.advisor_source(1_001).is_none());

        native.account_requested_wall_ns = Some(reconnected_at + 11);
        native.observation.provenance.sequence = Some(3);
        state.on_snapshot(&native, 1_002, 1).unwrap();
        assert!(state.advisor_source(1_002).is_none());

        native.account_received_wall_ns = reconnected_at + 20;
        native.observation.provenance.sequence = Some(4);
        state.on_snapshot(&native, 1_003, 1).unwrap();
        let (_, resumed_scope, resumed_generation) = state.advisor_source(1_003).unwrap();
        assert_eq!(resumed_scope, scope);
        assert_eq!(resumed_generation, generation + 2);
    }

    #[test]
    fn snapshot_reconnect_rebases_client_receipt_and_retains_activity() {
        let mut state = DashboardState::demo(1_000);
        let mut snapshot = demo_snapshot();
        snapshot.account_received_wall_ns += 1;
        snapshot.account_received_ns /= 2;
        snapshot.observation.provenance.received_ns = snapshot.account_received_ns;
        let AccountPayload::Snapshot { positions, .. } = &mut snapshot.observation.payload else {
            panic!("expected synthetic snapshot");
        };
        positions.clear();
        snapshot.raw_account["portfolio"] = json!([]);
        state.on_snapshot(&snapshot, 1_010, 2).unwrap();
        state.on_snapshot(&demo_snapshot(), 1_011, 1).unwrap();
        let view = state.view(1_011);
        assert_eq!(view["connection"]["account_age_ms"], 301);
        assert_eq!(view["hedge"]["state"], "flat");
        assert_eq!(view["hedge"]["inventory"], 0.0);
        assert_eq!(view["positions"], json!([]));
        assert_eq!(view["activity"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn wall_clock_rollback_does_not_suppress_new_receipt_evidence() {
        let mut state = DashboardState::demo(1_000);
        let mut snapshot = demo_snapshot();
        snapshot.account_received_wall_ns -= 10_000_000_000;
        snapshot.observation.provenance.sequence = Some(2);
        state.on_snapshot(&snapshot, 1_010, 1).unwrap();
        assert_eq!(state.view(1_010)["connection"]["account_age_ms"], 250);
        // Duplicating that same receipt must not rejuvenate its freshness.
        state.on_snapshot(&snapshot, 2_010, 1).unwrap();
        assert_eq!(state.view(2_010)["connection"]["account_age_ms"], 1250);
    }

    #[test]
    fn stream_and_history_share_trade_ids_and_preserve_conflicts() {
        let snapshot = demo_snapshot();
        let scope = &snapshot.observation.account;
        let native = &snapshot.account_trades.rows[0];
        let mut state = DashboardState::demo(1_000);
        state
            .on_activity(
                scope,
                ActivityRow::from_thalex(native, ActivitySource::History).unwrap(),
            )
            .unwrap();
        assert_eq!(state.view(1_000)["activity"][0]["source"], "stream");
        let mut conflict = native.clone();
        conflict["amount"] = json!(2.0);
        assert!(
            state
                .on_activity(
                    scope,
                    ActivityRow::from_thalex(&conflict, ActivitySource::History).unwrap()
                )
                .is_err()
        );
        let view = state.view(1_000);
        assert_eq!(view["activity"].as_array().unwrap().len(), 3);
        assert_eq!(view["activity"][0]["quantity"], 0.125);
        assert_eq!(view["activity"][0]["origin"], "unknown");
        assert_eq!(view["connection"]["activity"], "error");
    }

    #[test]
    fn activity_window_retains_newest_trades_without_rewinding_on_old_history() {
        let snapshot = demo_snapshot();
        let scope = &snapshot.observation.account;
        let mut state = DashboardState::new();
        let mut row = snapshot.account_trades.rows[0].clone();
        for index in 1..=250 {
            row["trade_id"] = json!(format!("t{index}"));
            row["time"] = json!(index);
            state
                .on_activity(
                    scope,
                    ActivityRow::from_thalex(&row, ActivitySource::Stream).unwrap(),
                )
                .unwrap();
        }
        row["trade_id"] = json!("late-history");
        row["time"] = json!(50);
        state
            .on_activity(
                scope,
                ActivityRow::from_thalex(&row, ActivitySource::History).unwrap(),
            )
            .unwrap();
        let view = state.view(0);
        let trades = view["activity"].as_array().unwrap();
        assert_eq!(trades.len(), MAX_ACTIVITY_ROWS);
        assert_eq!(trades[0]["time_ms"], 250_000);
        assert_eq!(trades.last().unwrap()["time_ms"], 51_000);
    }
    #[test]
    fn hedge_publication_waits_for_the_latest_durable_acknowledgment() {
        let mut state = DashboardState::demo(1_000);
        let account = demo_snapshot().observation.account;
        let projection = json!({"state":"observing","journal_status":"durable","history_status":"observing","reconciled":true,"valuation_fresh":true,"receipt_sequence":1,"short_ownership":{"unknown_btc":0.125},"unrealized_pnl":20.0,"worst_pnl":-40.0});
        state.episode_update(Some(account.clone()), projection.clone());
        state.episode_pending(2);
        let pending = state.view(1_000);
        assert_eq!(pending["hedge"]["reconciled"], false);
        assert!(pending["hedge"]["short_ownership"].is_null());
        assert!(pending["hedge"]["unrealized_pnl"].is_null());
        assert_eq!(pending["hedge"]["worst_pnl"], -40.0);
        let mut durable = projection;
        durable["receipt_sequence"] = json!(2);
        state.episode_update(Some(account), durable);
        assert_eq!(state.view(1_000)["hedge"]["unrealized_pnl"], 20.0);
        assert_eq!(
            state.view(1_000)["hedge"]["short_ownership"]["unknown_btc"],
            0.125
        );
        let expired_mark = state.view(15_500);
        assert_eq!(expired_mark["connection"]["account"], "live");
        assert_eq!(expired_mark["hedge"]["valuation_fresh"], false);
        assert!(expired_mark["hedge"]["unrealized_pnl"].is_null());
    }

    #[test]
    fn foreign_journal_values_remain_hidden_and_queue_fault_is_sticky() {
        let mut state = DashboardState::demo(1_000);
        let mut foreign = demo_snapshot().observation.account;
        foreign.account = "another-fixture-account".into();
        state.episode_update(
            Some(foreign),
            json!({"worst_pnl":-999.0,"journal_status":"durable"}),
        );
        assert!(state.view(1_000)["hedge"]["worst_pnl"].is_null());
        state.episode_error("Hedge accounting input lost");
        state.episode_update(None, json!({"journal_status":"durable"}));
        let view = state.view(1_000);
        assert_eq!(view["hedge"]["journal_status"], "error");
        assert!(view["hedge"]["worst_pnl"].is_null());
    }
    #[test]
    fn order_activity_expires_shadow_until_a_causally_newer_account_read() {
        let mut state = DashboardState::demo(1_000);
        let mut native = demo_snapshot();
        let account = native.observation.account.clone();
        let (_, advisor_scope, advisor_generation) = state.advisor_source(1000).unwrap();
        let shadow = json!({"journal_status":"durable","receipt_sequence":1,"shadow_exit":{"stale":false,"publication_ms":1000,"fresh_for_ms":1000,"proposal":{"quantity":0.01}}});
        state.episode_update(Some(account.clone()), shadow.clone());
        assert_eq!(state.view(1000)["hedge"]["shadow_exit"]["stale"], false);
        state
            .on_order_activity(
                &account,
                &[json!({"instrument_name":"ETH-PERPETUAL"})],
                false,
                Some(native.account_received_wall_ns + 10),
            )
            .unwrap();
        assert_eq!(state.view(1000)["hedge"]["shadow_exit"]["stale"], false);
        assert_eq!(state.advisor_source(1000).unwrap().2, advisor_generation);
        state
            .on_order_activity(
                &account,
                &[json!({"instrument_name":PERP_INSTRUMENT})],
                false,
                Some(native.account_received_wall_ns + 10),
            )
            .unwrap();
        assert_eq!(state.view(1000)["hedge"]["shadow_exit"]["stale"], true);
        assert!(state.advisor_source(1000).is_none());
        native.account_requested_wall_ns = Some(native.account_received_wall_ns + 5);
        native.account_received_wall_ns += 20;
        native.observation.provenance.sequence = Some(2);
        state.on_snapshot(&native, 1001, 1).unwrap();
        state.episode_update(Some(account.clone()), shadow.clone());
        assert_eq!(state.view(1001)["hedge"]["shadow_exit"]["stale"], true);
        assert!(state.advisor_source(1001).is_none());
        native.account_received_wall_ns += 6;
        native.account_requested_wall_ns = Some(native.account_received_wall_ns - 1);
        native.observation.provenance.sequence = Some(3);
        state.on_snapshot(&native, 1002, 1).unwrap();
        state.episode_update(Some(account), shadow);
        assert_eq!(state.view(1002)["hedge"]["shadow_exit"]["stale"], false);
        let (_, resumed_scope, resumed_generation) = state.advisor_source(1002).unwrap();
        assert_eq!(resumed_scope, advisor_scope);
        assert_eq!(resumed_generation, advisor_generation + 1);
    }

    #[test]
    fn option_fills_and_perpetual_combo_orders_expire_old_shadow_greeks() {
        let native = demo_snapshot();
        for row in [
            json!({"instrument_name":"BTC-26MAR27-50000-C"}),
            json!({"instrument_name":"BTC-26MAR27-PERPETUAL"}),
            json!({"instrument_name":"COMBO","legs":[{"instrument_name":PERP_INSTRUMENT}]}),
        ] {
            let mut state = DashboardState::demo(1000);
            let account = &native.observation.account;
            state.episode_update(Some(account.clone()),json!({"journal_status":"durable","receipt_sequence":1,"shadow_exit":{"stale":false,"publication_ms":1000,"fresh_for_ms":1000,"clip":{"post_net_delta":0.5}}}));
            if row["instrument_name"] == "BTC-26MAR27-50000-C" {
                state
                    .on_portfolio_activity(account, &row, Some(native.account_received_wall_ns + 1))
                    .unwrap();
            } else {
                state
                    .on_order_activity(
                        account,
                        &[row],
                        false,
                        Some(native.account_received_wall_ns + 1),
                    )
                    .unwrap();
            }
            let shadow = &state.view(1000)["hedge"]["shadow_exit"];
            assert_eq!(shadow["stale"], true);
            assert!(shadow["clip"].is_null());
            assert!(state.advisor_source(1000).is_none());
        }
    }

    #[test]
    fn non_btc_fill_expires_advisor_without_invalidating_btc_shadow() {
        let mut native = demo_snapshot();
        let mut state = DashboardState::demo(1000);
        let generation = state.advisor_source(1000).unwrap().2;
        let receipt = native.account_received_wall_ns + 1;
        state
            .on_portfolio_activity(
                &native.observation.account,
                &json!({"instrument_name":"ETH-PERPETUAL"}),
                Some(receipt),
            )
            .unwrap();
        assert!(state.advisor_source(1000).is_none());
        assert!(state.order_activity_wall_ns.is_none());
        native.account_requested_wall_ns = Some(receipt + 1);
        native.account_received_wall_ns = receipt + 2;
        native.observation.provenance.sequence = Some(2);
        state.on_snapshot(&native, 1001, 1).unwrap();
        assert_eq!(state.advisor_source(1001).unwrap().2, generation + 1);
    }

    #[test]
    fn shadow_quotes_expire_without_new_revision_and_are_hidden_while_pending() {
        let mut state = DashboardState::demo(1_000);
        let account = demo_snapshot().observation.account;
        let value = json!({"journal_status":"durable","receipt_sequence":1,"shadow_exit":{"stale":false,"publication_ms":1000,"fresh_for_ms":100,"clip":{"quantity":0.01},"proposal":{"quantity":0.01},"execution_blockers":["No execution"]}});
        state.episode_update(Some(account.clone()), value.clone());
        let fresh = state.view(1099);
        assert_eq!(fresh["hedge"]["shadow_exit"]["stale"], false);
        let expired = state.view(1100);
        assert_eq!(fresh["revision"], expired["revision"]);
        assert!(expired["hedge"]["shadow_exit"]["proposal"].is_null());
        state.episode_pending(2);
        let pending = state.view(1000);
        assert!(pending["hedge"]["shadow_exit"]["clip"].is_null());
        state.episode_error("Storage error");
        let error = state.view(1000);
        assert_eq!(error["hedge"]["shadow_exit"]["stale"], true);
    }
}
