//! Durable observed hedge accounting on a bounded worker, independent of the UI loop.

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use ring::digest::{SHA256, digest};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::JoinHandle;
use tokio::sync::oneshot;

use hedger_core::hedge_episode::{EpisodeEvent, EpisodeFill, EpisodeSnapshot, ObservedEpisode};
use hedger_core::hedge_ledger::FillAttribution;
use hedger_core::hedge_policy::{BASE_ATOMS_PER_UNIT, BOT_CAP, HedgeSide, QUOTE_ATOMS_PER_UNIT};
use hedger_core::hedge_profit::ProfitScope;
use hedger_core::portfolio::AccountKey;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chart_history::History;
use crate::control_execution::DeskCovers;
use crate::episode_journal::{Journal, JournalError};
use crate::portfolio_db::{Archive, marked_pnl};
use crate::shadow_runtime::{ShadowConfig, ShadowRecord, ShadowState};
use crate::thalex_account::{PERP_INSTRUMENT, ThalexSnapshot, trade_identity, unix_time_ns};
use crate::thalex_profit::atoms;

const QUEUE_CAPACITY: usize = 16;
const BATCH_EVENTS: usize = 32;
const MAX_INPUT_FILLS: usize = 16_384;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    schema_version: u32,
    #[serde(default)]
    native_rebuild: bool,
    scope: ProfitScope,
    events: Vec<EpisodeEvent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shadow: Option<Box<ShadowRecord>>,
}

struct Queued {
    sequence: u64,
    command: Command,
}

enum Command {
    ConfirmManual {
        token: String,
        result: oneshot::Sender<bool>,
    },
    Batch(Batch),
    Gap,
    Snapshot(Box<ThalexSnapshot>, Option<crate::chart_feed::PerpSample>),
    Trade {
        account: AccountKey,
        row: Value,
    },
}

/// Producer handles never perform filesystem I/O or wait for the journal worker.
#[derive(Clone)]
pub(crate) struct EpisodeSink {
    sender: SyncSender<Queued>,
    feed: Arc<std::sync::Mutex<crate::chart_feed::Feed>>,
    sequence: Arc<AtomicU64>,
    failed: Arc<AtomicBool>,
}

impl EpisodeSink {
    fn send(&self, command: Command) -> Result<u64, &'static str> {
        let sequence = self
            .sequence
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        if self.failed.load(Ordering::Acquire)
            || self.sender.try_send(Queued { sequence, command }).is_err()
        {
            self.failed.store(true, Ordering::Release);
            return Err("Hedge journal unavailable or overloaded; episode continuity lost");
        }
        Ok(sequence)
    }

    pub(crate) fn confirm_manual(
        &self,
        token: String,
    ) -> Result<(u64, oneshot::Receiver<bool>), &'static str> {
        let (result, receipt) = oneshot::channel();
        let sequence = self.send(Command::ConfirmManual { token, result })?;
        Ok((sequence, receipt))
    }

    pub(crate) fn connected(&self, account: &AccountKey) -> Result<u64, &'static str> {
        self.send(Command::Batch(Batch {
            schema_version: 1,
            native_rebuild: false,
            shadow: None,
            scope: scope(account),
            events: vec![],
        }))
    }

    pub(crate) fn gap(&self) -> Result<u64, &'static str> {
        self.send(Command::Gap)
    }

    pub(crate) fn trade(
        &self,
        account: &AccountKey,
        row: &Value,
    ) -> Result<Option<u64>, &'static str> {
        if row["instrument_name"]
            .as_str()
            .is_some_and(|name| name != PERP_INSTRUMENT)
        {
            return Ok(None);
        }
        self.send(Command::Trade {
            account: account.clone(),
            row: row.clone(),
        })
        .map(Some)
    }

    pub(crate) fn snapshot(&self, snapshot: Box<ThalexSnapshot>) -> Result<u64, &'static str> {
        let sample = self
            .feed
            .try_lock()
            .ok()
            .and_then(|feed| feed.perp_sample());
        self.send(Command::Snapshot(snapshot, sample))
    }
}

/// Start one owner of the journal and its replay-derived financial state.
#[cfg(test)]
pub(crate) fn start(
    path: PathBuf,
    publish: impl FnMut(Option<AccountKey>, Value) + Send + 'static,
) -> std::io::Result<(EpisodeSink, JoinHandle<()>)> {
    start_with_config(
        path,
        ShadowConfig::default(),
        DeskCovers::default(),
        History::default(),
        Default::default(),
        publish,
    )
}

pub(crate) fn start_with_config(
    path: PathBuf,
    config: ShadowConfig,
    covers: DeskCovers,
    history: History,
    feed: Arc<std::sync::Mutex<crate::chart_feed::Feed>>,
    mut publish: impl FnMut(Option<AccountKey>, Value) + Send + 'static,
) -> std::io::Result<(EpisodeSink, JoinHandle<()>)> {
    let (sender, receiver) = mpsc::sync_channel(QUEUE_CAPACITY);
    let failed = Arc::new(AtomicBool::new(false));
    let worker_failed = failed.clone();
    let worker = std::thread::Builder::new()
        .name("hedge-episode-journal".into())
        .spawn(move || {
            let mut last_scope = None;
            let mut last_view = json!({});
            let result = run(
                &path,
                config,
                &receiver,
                &covers,
                &history,
                &worker_failed,
                &mut |account, view| {
                    last_scope = account.clone();
                    last_view = view.clone();
                    publish(account, view);
                },
            );
            if let Err(error) = result {
                eprintln!("Episode recording stopped: {error}");
                worker_failed.store(true, Ordering::Release);
                if error.contains("scope") {
                    publish(None, error_view(error));
                    return;
                }
                if let (Some(previous), Some(error)) =
                    (last_view.as_object_mut(), error_view(error).as_object())
                {
                    previous.extend(error.clone());
                }
                publish(last_scope, last_view);
            }
        })?;
    Ok((
        EpisodeSink {
            feed,
            sender,
            failed,
            sequence: Arc::new(AtomicU64::new(0)),
        },
        worker,
    ))
}

fn run(
    path: &std::path::Path,
    config: ShadowConfig,
    receiver: &mpsc::Receiver<Queued>,
    covers: &DeskCovers,
    history: &History,
    failed: &AtomicBool,
    publish: &mut impl FnMut(Option<AccountKey>, Value),
) -> Result<(), &'static str> {
    let mut archive = Archive::open(path)?;
    let mut state = Replay::default();
    let mut journal = Journal::open_rotating(path, |seq, hash, record| {
        let batch: Batch =
            serde_json::from_value(record).map_err(|_| "Invalid hedge journal event schema")?;
        state.apply(&batch)?;
        state.project(&batch, history, &mut archive, (seq, hash))
    })
    .map_err(|err| match err {
        JournalError::Replay(reason) => reason,
        _ => "Hedge journal could not be opened or validated",
    })?;
    archive.finish_replay()?;
    // A restart cannot establish what happened while the observer was offline.
    if let Some(scope) = state.scope.clone() {
        let batch = Batch {
            schema_version: 1,
            native_rebuild: false,
            shadow: None,
            scope,
            events: vec![EpisodeEvent::Gap {
                reason: "observer_restart".into(),
            }],
        };
        journal
            .append(&serde_json::to_value(&batch).map_err(|_| "Hedge event serialization failed")?)
            .map_err(|_| "Hedge restart gap could not be persisted")?;
        state.apply(&batch)?;
        state.project(&batch, history, &mut archive, journal.tip())?;
    }
    publish(
        state.scope.as_ref().map(|scope| scope.account.clone()),
        state.view(),
    );
    while let Ok(queued) = receiver.recv() {
        check_input(failed, &mut state, &mut journal)?;
        let mut confirmation = None;
        let batches = match queued.command {
            Command::ConfirmManual { token, result } => {
                let batch = state.confirm_manual(&token);
                confirmation = Some((result, batch.is_some()));
                batch.into_iter().collect()
            }
            Command::Batch(batch) => vec![batch],
            Command::Snapshot(snapshot, sample) => {
                state.validate_account(&snapshot.observation.account)?;
                let native = crate::thalex_reconcile::reconcile(&snapshot).ok();
                let rebuild = native
                    .as_ref()
                    .is_some_and(|native| state.needs_native_rebuild(native));
                let mut events = match native.as_ref() {
                    Some(native) => native
                        .events
                        .iter()
                        .enumerate()
                        .filter(|(index, _)| rebuild || *index > 0 || native.events.len() == 1)
                        .map(|(_, event)| event.clone())
                        .collect(),
                    None => match normalize_snapshot(&snapshot) {
                        Ok(events) => events,
                        Err(error) => {
                            persist_gap(&mut state, &mut journal, "invalid_snapshot_input")?;
                            return Err(error);
                        }
                    },
                };
                if native.is_none() {
                    guard_history_order(&mut events, state.tracker.as_ref());
                }
                let mut shadow = ShadowRecord::from_snapshot(&snapshot, config);
                shadow.technical = sample.and_then(|sample| {
                    crate::chart_stats::exit_context(&sample, shadow.evidence.as_of_wall_ns?)
                });
                events
                    .chunks(BATCH_EVENTS)
                    .enumerate()
                    .map(|(index, events)| Batch {
                        schema_version: 1,
                        native_rebuild: rebuild && index == 0,
                        shadow: events
                            .iter()
                            .any(|event| matches!(event, EpisodeEvent::Snapshot(observed) if observed.source_wall_ns == snapshot.account_received_wall_ns))
                            .then(|| Box::new(shadow.clone())),
                        scope: scope(&snapshot.observation.account),
                        events: events.to_vec(),
                    })
                    .collect()
            }
            Command::Trade { account, row } => {
                state.validate_account(&account)?;
                let normalized = match normalize_fill(&account, &row) {
                    Ok(fill) => fill,
                    Err(error) => {
                        persist_gap(&mut state, &mut journal, "invalid_trade_input")?;
                        return Err(error);
                    }
                };
                let Some(fill) = normalized else {
                    continue;
                };
                vec![Batch {
                    schema_version: 1,
                    native_rebuild: false,
                    shadow: None,
                    scope: scope(&account),
                    events: vec![EpisodeEvent::Fill(fill)],
                }]
            }
            Command::Gap => {
                let Some(scope) = state.scope.clone() else {
                    let mut view = state.view();
                    view["receipt_sequence"] = json!(queued.sequence);
                    publish(None, view);
                    continue;
                };
                vec![Batch {
                    schema_version: 1,
                    native_rebuild: false,
                    shadow: None,
                    scope,
                    events: vec![EpisodeEvent::Gap {
                        reason: "connection_interrupted".into(),
                    }],
                }]
            }
        };
        for mut batch in batches {
            // A native rebuild after a gap starts a fresh tracker. Carry over only
            // exact opening executions confirmed in the durable account journal.
            if let Some(tracker) = state.tracker.as_ref() {
                for event in &mut batch.events {
                    if let EpisodeEvent::Fill(fill) = event
                        && fill.origin == FillAttribution::Unknown
                        && fill.side == HedgeSide::Sell
                        && !state.manual_openings.is_empty()
                        && (batch.native_rebuild || !tracker.has_seen_fill(fill))
                        && state.manual_openings.contains(&opening_key(fill))
                    {
                        fill.origin = FillAttribution::Manual;
                    }
                }
            }
            for event in &mut batch.events {
                if let EpisodeEvent::Fill(fill) = event
                    && fill.origin == FillAttribution::Unknown
                    && fill.scope.market == PERP_INSTRUMENT
                    && covers.matches(
                        &fill.scope.account,
                        &fill.id,
                        if fill.side == HedgeSide::Buy {
                            fill.quantity_base
                        } else {
                            -fill.quantity_base
                        },
                        fill.price_quote,
                    )
                {
                    fill.origin = FillAttribution::Manual;
                }
            }
            check_input(failed, &mut state, &mut journal)?;
            state.validate_scope(&batch)?;
            batch.events.retain(|event| match event {
                _ if batch.native_rebuild => true,
                EpisodeEvent::Fill(fill) => !state
                    .tracker
                    .as_ref()
                    .is_some_and(|tracker| tracker.can_skip_fill(fill)),
                _ => true,
            });
            if batch.events.is_empty() && state.scope.is_some() {
                continue;
            }
            let value =
                serde_json::to_value(&batch).map_err(|_| "Hedge event serialization failed")?;
            journal
                .append(&value)
                .map_err(|_| "Hedge journal write failed")?;
            state.apply(&batch)?;
            state.project(&batch, history, &mut archive, journal.tip())?;
            check_input(failed, &mut state, &mut journal)?;
        }
        let mut view = state.view();
        view["receipt_sequence"] = json!(queued.sequence);
        if let Some(shadow) = view.get_mut("shadow_exit") {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()
                .and_then(|elapsed| u64::try_from(elapsed.as_nanos()).ok());
            crate::shadow_runtime::age_quote(shadow, now);
        }
        // One acknowledgment covers every chunk of this source observation.
        publish(
            state.scope.as_ref().map(|scope| scope.account.clone()),
            view,
        );
        if let Some((result, accepted)) = confirmation {
            let _ = result.send(accepted);
        }
    }
    Ok(())
}

fn persist_gap(
    state: &mut Replay,
    journal: &mut Journal,
    reason: &str,
) -> Result<(), &'static str> {
    if let Some(scope) = state.scope.clone() {
        let batch = Batch {
            schema_version: 1,
            native_rebuild: false,
            shadow: None,
            scope,
            events: vec![EpisodeEvent::Gap {
                reason: reason.into(),
            }],
        };
        journal
            .append(&serde_json::to_value(&batch).map_err(|_| "Hedge event serialization failed")?)
            .map_err(|_| "Hedge gap persistence failed")?;
        state.apply(&batch)?;
    }
    Ok(())
}

fn check_input(
    failed: &AtomicBool,
    state: &mut Replay,
    journal: &mut Journal,
) -> Result<(), &'static str> {
    if failed.load(Ordering::Acquire) {
        persist_gap(state, journal, "input_overflow_or_invalid")?;
        return Err("Hedge input lost; restart the observer after checking its journal");
    }
    Ok(())
}

// Fees can arrive late. They do not identify the opening execution.
fn opening_key(fill: &EpisodeFill) -> [u8; 32] {
    let bytes = serde_json::to_vec(&(
        &fill.scope,
        &fill.id,
        fill.side,
        fill.source_ns,
        fill.price_quote,
        fill.quantity_base,
    ))
    .expect("serializable fill identity");
    digest(&SHA256, &bytes)
        .as_ref()
        .try_into()
        .expect("SHA256 length")
}

struct ManualReview {
    token: String,
    fill: EpisodeFill,
    remaining: i64,
}

#[derive(Default)]
struct Replay {
    manual_openings: BTreeSet<[u8; 32]>,
    scope: Option<ProfitScope>,
    tracker: Option<ObservedEpisode>,
    shadow: ShadowState,
    reconstructed_episode_id: Option<u64>,
}

impl Replay {
    fn project(
        &self,
        batch: &Batch,
        history: &History,
        archive: &mut Archive,
        tip: (u64, &str),
    ) -> Result<(), &'static str> {
        let gap = batch.events.iter().find_map(|e| match e {
            EpisodeEvent::Gap { reason } => Some(reason.as_str()),
            _ => None,
        });
        let view = self.tracker.as_ref().map(ObservedEpisode::view);
        archive.persist(
            tip,
            &batch.scope.account,
            batch.shadow.as_deref(),
            view.as_ref(),
            &batch.events,
        )?;
        if let Some(reason) = gap {
            history.interruption(reason);
        }
        if let Some(record) = batch.shadow.as_ref() {
            history.record(
                &batch.scope.account,
                record,
                marked_pnl(view.as_ref()),
                &self.shadow,
            );
        }
        Ok(())
    }

    fn review(&self) -> Option<ManualReview> {
        let tracker = self.tracker.as_ref()?;
        let (fill, remaining) = tracker.unassigned_short()?;
        let active = tracker.view().active?;
        let terms = serde_json::to_vec(&(
            opening_key(&fill),
            remaining,
            active.id,
            active.short_base,
            active.fill_count,
        ))
        .ok()?;
        Some(ManualReview {
            token: URL_SAFE_NO_PAD.encode(digest(&SHA256, &terms).as_ref()),
            fill,
            remaining,
        })
    }

    fn confirm_manual(&self, token: &str) -> Option<Batch> {
        let review = self.review().filter(|review| review.token == token)?;
        let mut fill = review.fill;
        fill.origin = FillAttribution::Manual;
        Some(Batch {
            schema_version: 1,
            scope: fill.scope.clone(),
            native_rebuild: false,
            events: vec![EpisodeEvent::Fill(fill)],
            shadow: None,
        })
    }

    fn needs_native_rebuild(&self, native: &crate::thalex_reconcile::Reconciliation) -> bool {
        let Some(tracker) = &self.tracker else {
            return true;
        };
        let view = tracker.view();
        let first_fill = native.events.iter().find_map(|event| match event {
            EpisodeEvent::Fill(fill) => Some(fill.source_ns),
            _ => None,
        });
        let closed = matches!(native.events.last(), Some(EpisodeEvent::Snapshot(snapshot)) if snapshot.position_base == 0);
        // Late history may enrich a previously established flat baseline. Never
        // replace an equal/newer archive and erase its observed drawdown.
        if closed && view.active.is_none() && first_fill.is_some() {
            return view
                .archived
                .as_ref()
                .is_none_or(|archived| first_fill > Some(archived.id));
        }
        matches!(
            view.status,
            hedger_core::hedge_episode::EpisodeStatus::AwaitingFlat
                | hedger_core::hedge_episode::EpisodeStatus::Incomplete
        )
    }

    fn validate_account(&self, account: &AccountKey) -> Result<(), &'static str> {
        self.validate_scope(&Batch {
            schema_version: 1,
            native_rebuild: false,
            shadow: None,
            scope: scope(account),
            events: vec![],
        })
    }

    fn validate_scope(&self, batch: &Batch) -> Result<(), &'static str> {
        if batch.schema_version != 1
            || batch.events.len() > BATCH_EVENTS
            || batch.scope.account.venue != "thalex-testnet"
            || batch.scope.account.account.trim().is_empty()
            || batch.scope.market != PERP_INSTRUMENT
            || batch.scope.quote_currency != "USD"
            || self
                .scope
                .as_ref()
                .is_some_and(|scope| scope != &batch.scope)
        {
            return Err("Hedge journal account or market scope mismatch");
        }
        if let Some(record) = &batch.shadow {
            let snapshots: Vec<_> = batch
                .events
                .iter()
                .filter_map(|event| match event {
                    EpisodeEvent::Snapshot(snapshot) => Some(snapshot),
                    _ => None,
                })
                .collect();
            let expected_snapshots = if batch.native_rebuild
                && snapshots
                    .first()
                    .is_some_and(|snapshot| snapshot.source_wall_ns < record.account_wall_ns)
            {
                2
            } else {
                1
            };
            if snapshots.len() != expected_snapshots
                || snapshots
                    .last()
                    .is_none_or(|snapshot| snapshot.source_wall_ns != record.account_wall_ns)
                || record.evidence.funding.account_received_wall_ns != record.account_wall_ns
                || record.mark_price_quote.is_some()
                    && snapshots.last().is_none_or(|snapshot| {
                        !snapshot.mark_fresh || snapshot.mark_price_quote != record.mark_price_quote
                    })
                || record
                    .taker_fee_ppb
                    .is_some_and(|rate| !(0..=1_000_000_000).contains(&rate))
            {
                return Err("Shadow evidence is not bound to its account snapshot");
            }
        }
        for event in &batch.events {
            let scope = match event {
                EpisodeEvent::Fill(fill) => Some(&fill.scope),
                EpisodeEvent::Snapshot(snapshot) => Some(&snapshot.scope),
                EpisodeEvent::Gap { .. } => None,
            };
            if scope.is_some_and(|scope| scope != &batch.scope) {
                return Err("Hedge event scope mismatch");
            }
        }
        Ok(())
    }

    fn apply(&mut self, batch: &Batch) -> Result<(), &'static str> {
        self.validate_scope(batch)?;
        if self.scope.is_none() {
            self.scope = Some(batch.scope.clone());
            self.tracker = Some(ObservedEpisode::new(batch.scope.clone()));
        }
        if batch.native_rebuild {
            if !matches!(batch.events.first(), Some(EpisodeEvent::Snapshot(snapshot)) if snapshot.position_base == 0 && snapshot.outstanding_orders == 0)
            {
                return Err("Native history reconstruction requires a flat boundary");
            }
            // A flat-only observation can recover the existing tracker directly.
            // Replacing it would discard the last closed episode during restart.
            if batch.events.len() > 1 {
                self.tracker = Some(ObservedEpisode::new(batch.scope.clone()));
                self.reconstructed_episode_id = batch.events.iter().find_map(|event| match event {
                    EpisodeEvent::Fill(fill) => Some(fill.source_ns),
                    _ => None,
                });
            }
            self.shadow.gap();
        }
        let tracker = self.tracker.as_mut().ok_or("Hedge tracker unavailable")?;
        for event in &batch.events {
            // The domain quarantines rejected evidence; replay must reproduce the
            // rejection rather than prevent later independently observed flat recovery.
            if tracker.apply(event).is_ok() {
                match event {
                    EpisodeEvent::Fill(fill)
                        if fill.side == HedgeSide::Sell
                            && fill.origin == FillAttribution::Manual
                            && tracker.has_seen_fill(fill) =>
                    {
                        self.manual_openings.insert(opening_key(fill));
                    }
                    EpisodeEvent::Snapshot(snapshot)
                        if !batch.native_rebuild
                            && snapshot.position_base == 0
                            && snapshot.outstanding_orders == 0
                            && tracker.view().reconciled =>
                    {
                        self.manual_openings.clear();
                    }
                    _ => {}
                }
            }
            if matches!(event, EpisodeEvent::Gap { .. }) {
                self.shadow.gap();
            }
        }
        self.shadow
            .update(tracker, &batch.scope, batch.shadow.as_deref());
        Ok(())
    }

    fn view(&self) -> Value {
        let Some(tracker) = &self.tracker else {
            return json!({"state":"awaiting_sync","journal_status":"durable","history_status":"awaiting_flat","reconciled":false,"valuation_fresh":false,"reason":"Waiting for the first account observation and an observed flat baseline.","target":null,"candidate":null});
        };
        let view = tracker.view();
        let active = view.active.as_ref();
        let ownership = tracker.short_ownership().map(|lots| {
            let btc = |atoms: i64| atoms as f64 / BASE_ATOMS_PER_UNIT as f64;
            json!({
                "review":self.review().map(|r|json!({
                    "token":r.token,
                    "time_ms":r.fill.source_ns/1_000_000,
                    "opened_btc":btc(r.fill.quantity_base),
                    "remaining_btc":btc(r.remaining),
                    "price":r.fill.price_quote as f64/QUOTE_ATOMS_PER_UNIT as f64,
                })),
                "manual_btc":btc(lots.manual_base),
                "bot_btc":btc(lots.bot_base),
                "unknown_btc":btc(lots.unknown_base),
                "at_add_threshold":lots.manual_base + lots.bot_base + lots.unknown_base >= BOT_CAP,
            })
        });
        let as_quote =
            |value: Option<i64>| value.map(|value| value as f64 / QUOTE_ATOMS_PER_UNIT as f64);
        let max_inventory =
            active.map(|episode| episode.max_short_base as f64 / BASE_ATOMS_PER_UNIT as f64);
        let last_episode = view.archived.as_ref().map(|episode| {
            let after_fees = episode.history_continuous
                .then(|| episode.realized_gross_quote.zip(episode.fees_quote))
                .flatten()
                .and_then(|(gross, fees)| gross.checked_sub(fees));
            json!({
                "id":episode.id,
                "realized_pnl":as_quote(episode.history_continuous.then_some(episode.realized_gross_quote).flatten()),
                "fees":as_quote(episode.history_continuous.then_some(episode.fees_quote).flatten()),
                "history_continuous":episode.history_continuous,
                "after_fees_pnl":as_quote(after_fees),
                "worst_pnl":if self.reconstructed_episode_id == Some(episode.id) {None} else {as_quote(episode.worst_observed_pnl_quote)},
                "accounting_basis":if self.reconstructed_episode_id == Some(episode.id) {"reconstructed_fills"} else {"observed_fills_and_marks"},
                "max_inventory":episode.max_short_base as f64 / BASE_ATOMS_PER_UNIT as f64,
            })
        });
        let active_state = if active.is_some() {
            "observing"
        } else if view.reconciled {
            "flat"
        } else {
            "awaiting_sync"
        };
        let reason = serde_json::to_value(view.reason)
            .ok()
            .and_then(|value| value.as_str().map(|value| value.replace('_', " ")))
            .unwrap_or_else(|| "fills match the observed account position".into());
        json!({
            "state":active_state,
            "short_ownership":ownership,
            "journal_status":"durable",
            "history_status":view.status,
            "history_continuous":active.is_some_and(|episode| episode.history_continuous),
            "reconciled":view.reconciled,
            "valuation_fresh":view.valuation_fresh,
            "max_inventory":max_inventory,
            "realized_pnl":as_quote(active.and_then(|episode| episode.realized_gross_quote)),
            "unrealized_pnl":as_quote(view.valuation_fresh.then(|| active.and_then(|episode| episode.unrealized_gross_quote)).flatten()),
            "fees":as_quote(active.and_then(|episode| episode.fees_quote)),
            "worst_pnl":as_quote(active.and_then(|episode| episode.worst_observed_pnl_quote)),
            "observed_recovery_amount":as_quote(active.and_then(|episode| episode.provisional_recovery_quote)),
            "reason":format!("Observed accounting: {}. Automatic trading is disabled.", reason),
            "target":null,"candidate":null,"funding":null,"close_cost":null,
            "last_episode":last_episode,
            "shadow_exit":self.shadow.view(),
        })
    }
}

pub(crate) fn error_view(reason: &'static str) -> Value {
    json!({"shadow_exit":crate::shadow_runtime::unavailable(reason),"state":"blocked","journal_status":"error","history_status":"incomplete","history_continuous":false,"reconciled":false,"valuation_fresh":false,"reason":reason,"target":null,"candidate":null,"unrealized_pnl":null})
}

fn scope(account: &AccountKey) -> ProfitScope {
    ProfitScope {
        account: account.clone(),
        market: PERP_INSTRUMENT.into(),
        quote_currency: "USD".into(),
    }
}

pub(crate) fn normalize_fill(
    account: &AccountKey,
    row: &Value,
) -> Result<Option<EpisodeFill>, &'static str> {
    match row["instrument_name"].as_str() {
        Some(PERP_INSTRUMENT) => {}
        Some(_) => return Ok(None),
        None => return Err("Trade activity has no instrument scope"),
    }
    Ok(Some(EpisodeFill {
        scope: scope(account),
        id: trade_identity(row).ok_or("Invalid hedge trade identity")?,
        side: match row["direction"].as_str() {
            Some("buy") => HedgeSide::Buy,
            Some("sell") => HedgeSide::Sell,
            _ => return Err("Invalid hedge trade side"),
        },
        quantity_base: atoms(&row["amount"], 9)
            .filter(|value| *value > 0)
            .ok_or("Invalid hedge trade quantity")?,
        price_quote: atoms(&row["price"], 6)
            .filter(|value| *value > 0)
            .ok_or("Invalid hedge trade price")?,
        fee_quote: if row["fee"].is_null() {
            None
        } else {
            atoms(&row["fee"], 6)
        },
        source_ns: unix_time_ns(&row["time"]).ok_or("Invalid hedge trade timestamp")?,
        origin: FillAttribution::Unknown,
    }))
}

fn guard_history_order(events: &mut Vec<EpisodeEvent>, tracker: Option<&ObservedEpisode>) {
    let mut groups = std::collections::BTreeMap::new();
    if let Some(tracker) = tracker {
        for (at, side, price) in tracker.observed_fill_terms() {
            let group = groups.entry(at).or_insert((side, price, false, false));
            group.2 |= group.0 != side || group.1 != price;
        }
    }
    for fill in events.iter().filter_map(|event| match event {
        EpisodeEvent::Fill(fill) => Some(fill),
        _ => None,
    }) {
        let known = tracker
            .is_some_and(|tracker| tracker.can_skip_fill(fill) || tracker.has_seen_fill(fill));
        let group =
            groups
                .entry(fill.source_ns)
                .or_insert((fill.side, fill.price_quote, false, false));
        group.2 |= group.0 != fill.side || group.1 != fill.price_quote;
        group.3 |= !known;
    }
    let mut guarded = Vec::with_capacity(events.len());
    for event in events.drain(..) {
        if let EpisodeEvent::Fill(fill) = &event
            && groups
                .get(&fill.source_ns)
                .is_some_and(|group| group.2 && group.3)
        {
            // Opaque execution IDs are not a venue sequence. Do not invent FIFO
            // order for economically different historical fills sharing a timestamp.
            groups.remove(&fill.source_ns);
            guarded.push(EpisodeEvent::Gap {
                reason: "ambiguous_history_fill_order".into(),
            });
        }
        guarded.push(event);
    }
    *events = guarded;
}

fn normalize_snapshot(snapshot: &ThalexSnapshot) -> Result<Vec<EpisodeEvent>, &'static str> {
    let scope = scope(&snapshot.observation.account);
    let position_base = snapshot.perp_position.as_ref().map_or(Ok(0), |row| {
        atoms(&row["position"], 9).ok_or("Inexact hedge position")
    })?;
    let mut orders = 0_u32;
    for row in &snapshot.open_orders {
        if crate::testnet_cover::order_targets_perpetual(row, "private/open_orders")
            .map_err(|_| "Open order instrument unavailable")?
        {
            orders = orders.checked_add(1).ok_or("Too many hedge orders")?;
        }
    }
    let ticker = snapshot.perp_ticker.as_ref();
    let account_event = EpisodeEvent::Snapshot(EpisodeSnapshot {
        scope,
        position_base,
        outstanding_orders: orders,
        mark_price_quote: ticker
            .and_then(|ticker| {
                crate::thalex_exit_evidence::quote_micros(&ticker.value["mark_price"], true)
            })
            .filter(|value| *value > 0),
        mark_fresh: ticker
            .and_then(|ticker| ticker.mark.as_ref())
            .is_some_and(|mark| mark.fresh),
        source_wall_ns: snapshot.account_received_wall_ns,
    });
    if snapshot.recent_trades.rows.len() > MAX_INPUT_FILLS {
        return Err("Hedge history exceeds the input limit");
    }
    let mut fills = Vec::new();
    for row in &snapshot.recent_trades.rows {
        if let Some(fill) = normalize_fill(&snapshot.observation.account, row)?
            && fill.source_ns <= snapshot.account_received_wall_ns
        {
            fills.push(fill);
        }
    }
    fills.sort_by_key(|fill| fill.source_ns);
    let mut events: Vec<_> = fills.into_iter().map(EpisodeEvent::Fill).collect();
    events.push(account_event);
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn native_history_rebuild_recovers_inventory_fees_and_funding_in_the_durable_projection() {
        let snapshot = crate::thalex_reconcile::tests::native_snapshot();
        let proof = crate::thalex_reconcile::reconcile(&snapshot).unwrap();
        let shadow = ShadowRecord::from_snapshot(&snapshot, ShadowConfig::default());
        let batch = Batch {
            schema_version: 1,
            native_rebuild: true,
            scope: scope(&snapshot.observation.account),
            events: proof.events,
            shadow: Some(Box::new(shadow)),
        };
        let serialized = serde_json::to_vec(&batch).unwrap();
        let batch: Batch = serde_json::from_slice(&serialized).unwrap();
        let mut replay = Replay::default();
        replay.apply(&batch).unwrap();
        let view = replay.view();
        assert_eq!(view["reconciled"], true);
        assert_eq!(view["fees"], 0.003);
        assert_eq!(view["shadow_exit"]["history_reconciled"], true);
        assert_eq!(view["shadow_exit"]["fill_completeness_certified"], false);
        assert!(
            view["shadow_exit"]["execution_blockers"]
                .as_array()
                .unwrap()
                .contains(&json!("fill history uncertified"))
        );
        assert_eq!(view["shadow_exit"]["funding"], 0.05);
    }

    #[test]
    fn reopening_journal_restores_chart_values_and_restart_boundary() {
        let tmp = Temp::new();
        let snapshot = crate::thalex_reconcile::tests::native_snapshot();
        let scope = scope(&snapshot.observation.account);
        let batch = Batch {
            schema_version: 1,
            native_rebuild: true,
            scope: scope.clone(),
            events: crate::thalex_reconcile::reconcile(&snapshot)
                .unwrap()
                .events,
            shadow: Some(Box::new(ShadowRecord::from_snapshot(
                &snapshot,
                ShadowConfig::default(),
            ))),
        };
        let restart = Batch {
            schema_version: 1,
            native_rebuild: false,
            scope: scope.clone(),
            events: vec![EpisodeEvent::Gap {
                reason: "observer_restart".into(),
            }],
            shadow: None,
        };
        let mut later: Batch =
            serde_json::from_value(serde_json::to_value(&batch).unwrap()).unwrap();
        let shadow = later.shadow.as_mut().unwrap();
        let time = shadow.account_wall_ns;
        shadow.account_wall_ns += 80_000_000_000;
        shadow.evidence.funding.account_received_wall_ns = shadow.account_wall_ns;
        for event in &mut later.events {
            if let EpisodeEvent::Snapshot(s) = event
                && s.source_wall_ns == time
            {
                s.source_wall_ns += 80_000_000_000;
            }
        }
        let (mut journal, _) = Journal::open(&tmp.journal()).unwrap();
        for b in [batch, restart, later] {
            journal.append(&serde_json::to_value(b).unwrap()).unwrap();
        }
        drop(journal);
        let mut archive = Archive::open(&tmp.journal()).unwrap();
        let mut replay = Replay::default();
        let history = History::default();
        let _journal = Journal::open_rotating(&tmp.journal(), |seq, hash, row| {
            let b: Batch = serde_json::from_value(row).unwrap();
            replay.apply(&b)?;
            replay.project(&b, &history, &mut archive, (seq, hash))
        })
        .unwrap();
        archive.finish_replay().unwrap();
        let chart = history.chart(&Default::default(), Some(&scope.account), 6, 0, 0, false);
        let samples = chart["history"].as_array().unwrap();
        assert_eq!(samples.len(), 2);
        for key in ["equity", "hedge", "delta", "margin", "mark"] {
            assert!(samples[0][key].is_number(), "{key}");
            assert_eq!(samples[0][key], samples[1][key], "{key}");
        }
        assert_eq!(samples[1]["gap"]["reason"], "restart");
    }

    #[test]
    fn late_closed_history_is_published_durably_and_survives_restart_without_invented_drawdown() {
        let temp = Temp::new();
        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start(temp.journal(), move |_, view| {
            let _ = tx.send(view);
        })
        .unwrap();
        let mut weak = crate::thalex_reconcile::tests::closed_snapshot();
        weak.recent_trades.status = crate::thalex_account::ThalexHistoryStatus::Unavailable;
        let sequence = sink.snapshot(Box::new(weak)).unwrap();
        let view = receive(&rx, |view| view["receipt_sequence"] == sequence);
        assert!(view["last_episode"].is_null());
        let mut strong = crate::thalex_reconcile::tests::closed_snapshot();
        strong.account_received_wall_ns += 1;
        let sequence = sink.snapshot(Box::new(strong)).unwrap();
        let view = receive(&rx, |view| view["receipt_sequence"] == sequence);
        assert_eq!(view["last_episode"]["realized_pnl"], 2.12);
        assert_eq!(view["last_episode"]["fees"], 0.004);
        assert_eq!(view["last_episode"]["after_fees_pnl"], 2.116);
        assert!(view["last_episode"]["worst_pnl"].is_null());
        assert_eq!(
            view["last_episode"]["accounting_basis"],
            "reconstructed_fills"
        );
        let closed = view["last_episode"].clone();
        drop(sink);
        worker.join().unwrap();
        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start(temp.journal(), move |_, view| {
            let _ = tx.send(view);
        })
        .unwrap();
        let mut current = crate::thalex_reconcile::tests::closed_snapshot();
        current.account_received_wall_ns += 2;
        let sequence = sink.snapshot(Box::new(current)).unwrap();
        let view = receive(&rx, |view| view["receipt_sequence"] == sequence);
        assert_eq!(view["state"], "flat");
        assert_eq!(view["last_episode"], closed);
        drop(sink);
        worker.join().unwrap();
    }

    #[test]
    fn repeated_or_older_native_closed_history_does_not_replace_observed_drawdown() {
        let native = crate::thalex_reconcile::tests::closed_snapshot();
        let mut proof = crate::thalex_reconcile::reconcile(&native).unwrap();
        let EpisodeEvent::Fill(first) = &proof.events[1] else {
            panic!("first fill missing");
        };
        let mark = EpisodeEvent::Snapshot(EpisodeSnapshot {
            scope: first.scope.clone(),
            position_base: -30_000_000,
            outstanding_orders: 0,
            mark_price_quote: Some(100_500 * QUOTE_ATOMS_PER_UNIT),
            mark_fresh: true,
            source_wall_ns: first.source_ns + 1,
        });
        let mut observed = proof.events.clone();
        observed.insert(3, mark);
        let mut replay = Replay::default();
        replay
            .apply(&Batch {
                schema_version: 1,
                native_rebuild: false,
                scope: scope(&native.observation.account),
                events: observed,
                shadow: None,
            })
            .unwrap();
        let closed = replay.view()["last_episode"].clone();
        assert!(closed["worst_pnl"].as_f64().unwrap() < -10.0);
        assert!(!replay.needs_native_rebuild(&proof));
        for event in &mut proof.events {
            match event {
                EpisodeEvent::Fill(fill) => fill.source_ns -= 1_000_000_000,
                EpisodeEvent::Snapshot(snapshot) => snapshot.source_wall_ns -= 1_000_000_000,
                _ => {}
            }
        }
        assert!(!replay.needs_native_rebuild(&proof));
        assert_eq!(replay.view()["last_episode"], closed);
    }

    #[test]
    fn flat_recovery_after_a_restart_gap_preserves_the_last_closed_episode() {
        let mut replay = Replay::default();
        replay
            .apply(&batch(vec![
                snapshot(100, 0, 100_000),
                fill("open", 200, HedgeSide::Sell, 100_000_000, 100_000),
                snapshot(300, -100_000_000, 100_000),
                fill("close", 400, HedgeSide::Buy, 100_000_000, 100_100),
                snapshot(500, 0, 100_100),
            ]))
            .unwrap();
        let closed = replay.view()["last_episode"].clone();
        assert_eq!(closed["fees"], 2.0);
        replay
            .apply(&batch(vec![EpisodeEvent::Gap {
                reason: "observer_restart".into(),
            }]))
            .unwrap();

        let mut recovered = batch(vec![snapshot(600, 0, 100_100)]);
        recovered.native_rebuild = true;
        replay.apply(&recovered).unwrap();
        let view = replay.view();
        assert_eq!(view["state"], "flat");
        assert_eq!(view["reconciled"], true);
        assert_eq!(view["last_episode"], closed);
    }

    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new() -> Self {
            Self(std::env::temp_dir().join(format!(
                    "hedge-runtime-{}-{}",
                    std::process::id(),
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                )))
        }
        fn journal(&self) -> PathBuf {
            self.0.join("events.ndjson")
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn account() -> AccountKey {
        AccountKey {
            venue: "thalex-testnet".into(),
            account: "synthetic-episode-test".into(),
        }
    }
    fn fill(id: &str, source_ns: u64, side: HedgeSide, quantity: i64, price: i64) -> EpisodeEvent {
        EpisodeEvent::Fill(EpisodeFill {
            scope: scope(&account()),
            id: id.into(),
            side,
            quantity_base: quantity,
            price_quote: price * QUOTE_ATOMS_PER_UNIT,
            fee_quote: Some(QUOTE_ATOMS_PER_UNIT),
            source_ns,
            origin: FillAttribution::Unknown,
        })
    }
    fn snapshot(source_ns: u64, position: i64, mark: i64) -> EpisodeEvent {
        EpisodeEvent::Snapshot(EpisodeSnapshot {
            scope: scope(&account()),
            source_wall_ns: source_ns,
            position_base: position,
            outstanding_orders: 0,
            mark_price_quote: Some(mark * QUOTE_ATOMS_PER_UNIT),
            mark_fresh: true,
        })
    }
    fn batch(events: Vec<EpisodeEvent>) -> Batch {
        Batch {
            schema_version: 1,
            native_rebuild: false,
            shadow: None,
            scope: scope(&account()),
            events,
        }
    }
    fn receive(receiver: &mpsc::Receiver<Value>, predicate: impl Fn(&Value) -> bool) -> Value {
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        loop {
            let view = receiver
                .recv_timeout(deadline.saturating_duration_since(std::time::Instant::now()))
                .unwrap();
            if predicate(&view) {
                return view;
            }
        }
    }

    #[test]
    fn manual_confirmation_is_durable_per_lot_and_cannot_rebook_stale_inventory() {
        let temp = Temp::new();
        let open = fill("entry", 200, HedgeSide::Sell, 30_000_000, 100_000);
        let cover = fill("cover", 400, HedgeSide::Buy, 10_000_000, 99_000);
        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start(temp.journal(), move |_, value| {
            let _ = tx.send(value);
        })
        .unwrap();
        let send = |events| {
            let seq = sink.send(Command::Batch(batch(events))).unwrap();
            receive(&rx, |v| v["receipt_sequence"] == seq)
        };
        let token = |v: &Value| {
            v["short_ownership"]["review"]["token"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        let initial = send(vec![
            snapshot(100, 0, 100_000),
            open.clone(),
            snapshot(300, -30_000_000, 100_000),
        ]);
        let partial = send(vec![cover.clone(), snapshot(500, -20_000_000, 99_000)]);
        assert_eq!(partial["short_ownership"]["review"]["remaining_btc"], 0.02);
        assert_eq!(partial["short_ownership"]["review"]["opened_btc"], 0.03);
        let confirm = |token| {
            let (seq, ack) = sink.confirm_manual(token).unwrap();
            let view = receive(&rx, |v| v["receipt_sequence"] == seq);
            (ack.blocking_recv().unwrap(), view)
        };
        assert!(!confirm(token(&initial)).0);
        let (ok, updated) = confirm(token(&partial));
        assert!(ok);
        assert_eq!(updated["short_ownership"]["manual_btc"], 0.02);
        assert!(updated["short_ownership"]["review"].is_null());
        for key in ["realized_pnl", "fees", "worst_pnl"] {
            assert_eq!(updated[key], partial[key]);
        }
        assert!(!confirm(token(&partial)).0);
        drop(sink);
        worker.join().unwrap();

        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start(temp.journal(), move |_, value| {
            let _ = tx.send(value);
        })
        .unwrap();
        let restart = receive(&rx, |v| v["history_status"] == "incomplete");
        assert!(restart["short_ownership"].is_null());
        let mut rebuild = batch(vec![
            snapshot(100, 0, 100_000),
            open,
            cover,
            snapshot(600, -20_000_000, 99_000),
        ]);
        rebuild.native_rebuild = true;
        let seq = sink.send(Command::Batch(rebuild)).unwrap();
        let view = receive(&rx, |v| v["receipt_sequence"] == seq);
        assert_eq!(view["short_ownership"]["manual_btc"], 0.02);
        let seq = sink
            .send(Command::Batch(batch(vec![
                fill("other", 700, HedgeSide::Sell, 10_000_000, 100_000),
                snapshot(800, -30_000_000, 100_000),
            ])))
            .unwrap();
        let view = receive(&rx, |v| v["receipt_sequence"] == seq);
        assert_eq!(view["short_ownership"]["manual_btc"], 0.02);
        assert_eq!(view["short_ownership"]["unknown_btc"], 0.01);
        drop(sink);
        worker.join().unwrap();
    }

    #[test]
    fn receipt_arriving_after_stream_is_journaled_once_without_rebooking_cover() {
        let temp = Temp::new();
        let covers = DeskCovers::default();
        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start_with_config(
            temp.journal(),
            ShadowConfig::default(),
            covers.clone(),
            History::default(),
            Default::default(),
            move |_, value| {
                let _ = tx.send(value);
            },
        )
        .unwrap();
        let mut cover = fill("trade:order:0", 300, HedgeSide::Buy, 10_000_000, 99_000);
        if let EpisodeEvent::Fill(row) = &mut cover {
            row.fee_quote = Some(0);
        }
        let first = sink
            .send(Command::Batch(batch(vec![
                snapshot(100, 0, 100_000),
                fill("open", 200, HedgeSide::Sell, 20_000_000, 100_000),
                cover.clone(),
                snapshot(400, -10_000_000, 99_000),
            ])))
            .unwrap();
        let before = receive(&rx, |value| value["receipt_sequence"] == first);
        assert_eq!(before["realized_pnl"], 10.0);
        covers.record_fixture(
            &account().account,
            "order",
            "trade",
            10_000_000,
            99_000 * QUOTE_ATOMS_PER_UNIT,
        );
        for _ in 0..2 {
            let sequence = sink
                .send(Command::Batch(batch(vec![cover.clone()])))
                .unwrap();
            let after = receive(&rx, |value| value["receipt_sequence"] == sequence);
            assert_eq!(after["realized_pnl"], 10.0);
            assert_eq!(after["short_ownership"]["unknown_btc"], 0.01);
        }
        drop(sink);
        worker.join().unwrap();
        let (_journal, records) = Journal::open(&temp.journal()).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1]["events"][0]["origin"], "manual");
        let mut replay = Replay::default();
        for record in records {
            replay
                .apply(&serde_json::from_value(record).unwrap())
                .unwrap();
        }
        assert_eq!(replay.view()["realized_pnl"], 10.0);
    }

    #[test]
    fn durable_actor_replays_drawdown_without_claiming_offline_continuity() {
        let temp = Temp::new();
        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start(temp.journal(), move |_, value| {
            let _ = tx.send(value);
        })
        .unwrap();
        sink.send(Command::Batch(batch(vec![snapshot(100, 0, 100_000)])))
            .unwrap();
        sink.send(Command::Batch(batch(vec![
            fill("short", 200, HedgeSide::Sell, 100_000_000, 100_000),
            snapshot(300, -100_000_000, 100_400),
        ])))
        .unwrap();
        let loss = receive(&rx, |value| value["worst_pnl"] == -41.0);
        assert_eq!(loss["observed_recovery_amount"], 41.0);
        assert_eq!(loss["short_ownership"]["unknown_btc"], 0.1);
        assert_eq!(loss["short_ownership"]["at_add_threshold"], true);
        let sequence = sink
            .send(Command::Batch(batch(vec![
                fill("add", 400, HedgeSide::Sell, 100_000_000, 100_200),
                snapshot(500, -200_000_000, 100_100),
                fill("partial", 600, HedgeSide::Buy, 100_000_000, 99_900),
                snapshot(700, -100_000_000, 99_900),
            ])))
            .unwrap();
        let partial = receive(&rx, |value| value["receipt_sequence"] == sequence);
        assert_eq!(partial["realized_pnl"], 10.0);
        assert_eq!(partial["unrealized_pnl"], 30.0);
        assert_eq!(partial["max_inventory"], 0.2);
        assert_eq!(partial["fees"], 3.0);
        assert_eq!(partial["worst_pnl"], -41.0);
        assert!(partial["target"].is_null() && partial["candidate"].is_null());
        drop(sink);
        worker.join().unwrap();
        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start(temp.journal(), move |_, value| {
            let _ = tx.send(value);
        })
        .unwrap();
        let restored = receive(&rx, |value| value["worst_pnl"] == -41.0);
        assert_eq!(restored["history_status"], "incomplete");
        assert!(restored["short_ownership"].is_null());
        assert_eq!(restored["realized_pnl"], 10.0);
        assert!(restored["unrealized_pnl"].is_null());
        assert_eq!(restored["valuation_fresh"], false);
        drop(sink);
        worker.join().unwrap();
    }

    #[test]
    fn duplicate_history_is_not_appended_and_scope_error_is_visible_without_foreign_pnl() {
        let temp = Temp::new();
        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start(temp.journal(), move |account, value| {
            let _ = tx.send((account, value));
        })
        .unwrap();
        let events = vec![
            snapshot(100, 0, 100_000),
            fill("short", 200, HedgeSide::Sell, 100_000_000, 100_000),
            snapshot(300, -100_000_000, 100_400),
        ];
        sink.send(Command::Batch(batch(events))).unwrap();
        let repeated = fill("short", 200, HedgeSide::Sell, 100_000_000, 100_000);
        for _ in 0..5 {
            sink.send(Command::Batch(batch(vec![repeated.clone()])))
                .unwrap();
        }
        let mut wrong = scope(&account());
        wrong.account.account = "another-synthetic-account".into();
        sink.send(Command::Batch(Batch {
            schema_version: 1,
            native_rebuild: false,
            shadow: None,
            scope: wrong,
            events: vec![],
        }))
        .unwrap();
        drop(sink);
        worker.join().unwrap();
        let (journal, records) = Journal::open(&temp.journal()).unwrap();
        assert_eq!(records.len(), 1);
        drop(journal);
        let (account, error) = rx.try_iter().last().unwrap();
        assert!(account.is_none());
        assert_eq!(error["journal_status"], "error");
        assert!(error["worst_pnl"].is_null());
    }

    #[test]
    fn overflow_is_latched_and_persists_a_gap_before_any_more_financial_publication() {
        let temp = Temp::new();
        let (tx, rx) = mpsc::channel();
        let (sink, worker) = start(temp.journal(), move |_, value| {
            let _ = tx.send(value);
        })
        .unwrap();
        sink.send(Command::Batch(batch(vec![snapshot(100, 0, 100_000)])))
            .unwrap();
        receive(&rx, |value| value["state"] == "flat");
        sink.failed.store(true, Ordering::Release);
        sink.sender
            .send(Queued {
                sequence: 2,
                command: Command::Gap,
            })
            .unwrap();
        let error = receive(&rx, |value| value["journal_status"] == "error");
        assert_eq!(error["history_continuous"], false);
        assert_eq!(error["valuation_fresh"], false);
        assert!(sink.connected(&account()).is_err());
        drop(sink);
        worker.join().unwrap();
        let (journal, records) = Journal::open(&temp.journal()).unwrap();
        assert_eq!(records.last().unwrap()["events"][0]["type"], "gap");
        drop(journal);
    }

    #[test]
    fn normalization_keeps_signed_rebates_and_unknown_subatom_fees_and_excludes_options() {
        let row = json!({"instrument_name":PERP_INSTRUMENT,"trade_id":"t1","order_id":"o1","direction":"sell","amount":"0.1","price":"100000.10","fee":"-0.25","time":"1796600000.500000001"});
        let fill = normalize_fill(&account(), &row).unwrap().unwrap();
        assert_eq!(fill.quantity_base, 100_000_000);
        assert_eq!(fill.price_quote, 100_000_100_000);
        assert_eq!(fill.fee_quote, Some(-250_000));
        assert_eq!(fill.source_ns, 1_796_600_000_500_000_001);
        assert_eq!(fill.origin, FillAttribution::Unknown);
        let mut tiny_fee = row.clone();
        tiny_fee["fee"] = json!("8.250000000000000001e-7");
        assert!(
            normalize_fill(&account(), &tiny_fee)
                .unwrap()
                .unwrap()
                .fee_quote
                .is_none()
        );
        let mut option = row;
        option["instrument_name"] = json!("BTC-26MAR27-75000-C");
        assert!(normalize_fill(&account(), &option).unwrap().is_none());
    }

    #[test]
    fn history_fills_are_before_account_reconciliation_and_never_from_its_future() {
        let mut native = crate::dashboard_state::demo_snapshot();
        native.account_received_wall_ns = 300;
        native.open_orders = vec![json!({"instrument_name":"BTC-26MAR27-75000-C"})];
        native.recent_trades.rows = vec![
            json!({"instrument_name":PERP_INSTRUMENT,"trade_id":"future","order_id":"o1","direction":"sell","amount":"0.1","price":"100000","fee":"1","time":"0.000000301"}),
            json!({"instrument_name":PERP_INSTRUMENT,"trade_id":"past","order_id":"o2","direction":"sell","amount":"0.1","price":"100000","fee":"1","time":"0.000000200"}),
        ];
        let events = normalize_snapshot(&native).unwrap();
        assert_eq!(events.len(), 2);
        assert!(matches!(&events[0], EpisodeEvent::Fill(fill) if fill.source_ns == 200));
        assert!(
            matches!(&events[1], EpisodeEvent::Snapshot(snapshot) if snapshot.outstanding_orders == 0)
        );
    }
    #[test]
    fn pending_fill_hides_the_preceding_marked_value() {
        let mut state = Replay::default();
        state
            .apply(&batch(vec![
                snapshot(100, 0, 100_000),
                fill("short", 200, HedgeSide::Sell, 100_000_000, 100_000),
                snapshot(300, -100_000_000, 100_400),
            ]))
            .unwrap();
        assert_eq!(state.view()["unrealized_pnl"], -40.0);
        state
            .apply(&batch(vec![fill(
                "add",
                400,
                HedgeSide::Sell,
                100_000_000,
                100_100,
            )]))
            .unwrap();
        let pending = state.view();
        assert!(pending["unrealized_pnl"].is_null());
        assert_eq!(pending["worst_pnl"], -41.0);
        assert_eq!(pending["valuation_fresh"], false);
    }

    #[test]
    fn rejected_native_input_records_a_gap_and_foreign_scope_wins_before_normalization() {
        for foreign in [false, true] {
            let temp = Temp::new();
            let (tx, rx) = mpsc::channel();
            let (sink, worker) = start(temp.journal(), move |account, value| {
                let _ = tx.send((account, value));
            })
            .unwrap();
            sink.send(Command::Batch(batch(vec![snapshot(100, 0, 100_000)])))
                .unwrap();
            let mut native = crate::dashboard_state::demo_snapshot();
            native.observation.account = account();
            if foreign {
                native.observation.account.account = "foreign-synthetic".into();
            }
            native.perp_position.as_mut().unwrap()["position"] = json!("inexact");
            sink.snapshot(Box::new(native)).unwrap();
            drop(sink);
            worker.join().unwrap();
            let (scope, error) = rx.try_iter().last().unwrap();
            assert_eq!(error["journal_status"], "error");
            let (journal, records) = Journal::open(&temp.journal()).unwrap();
            if foreign {
                assert!(scope.is_none());
                assert_eq!(records.len(), 1);
                assert!(error["reason"].as_str().unwrap().contains("scope"));
            } else {
                assert_eq!(records.last().unwrap()["events"][0]["type"], "gap");
            }
            drop(journal);
        }
    }
    #[test]
    fn interrupted_archive_does_not_present_partial_realized_pnl_as_a_final_result() {
        let mut state = Replay::default();
        state
            .apply(&batch(vec![
                snapshot(100, 0, 100_000),
                fill("short", 200, HedgeSide::Sell, 100_000_000, 100_000),
                snapshot(300, -100_000_000, 100_400),
                EpisodeEvent::Gap {
                    reason: "offline".into(),
                },
                snapshot(400, 0, 100_000),
            ]))
            .unwrap();
        let last = &state.view()["last_episode"];
        assert_eq!(last["history_continuous"], false);
        assert!(last["realized_pnl"].is_null() && last["fees"].is_null());
        assert!(last["after_fees_pnl"].is_null());
        assert_eq!(last["worst_pnl"], -41.0);
    }
    #[test]
    fn closed_hedge_result_separates_gross_gain_from_fees_and_remains_visible_at_flat() {
        let mut state = Replay::default();
        let fills = [
            ("s1", 200, HedgeSide::Sell, 16_400_000, 100_002, 387_000),
            ("s2", 200, HedgeSide::Sell, 33_600_000, 100_001, 792_800),
            ("b1", 400, HedgeSide::Buy, 2_900_000, 99_960, 68_400),
            ("b2", 400, HedgeSide::Buy, 13_500_000, 99_982, 318_300),
            ("b3", 400, HedgeSide::Buy, 33_600_000, 99_983, 792_100),
        ];
        state
            .apply(&batch(vec![snapshot(100, 0, 100_000)]))
            .unwrap();
        for (id, at, side, quantity, price, fee) in &fills[..2] {
            let mut event = fill(id, *at, *side, *quantity, *price);
            if let EpisodeEvent::Fill(fill) = &mut event {
                fill.fee_quote = Some(*fee);
            }
            state.apply(&batch(vec![event])).unwrap();
        }
        // An old account state can arrive just after the stream executions.
        state
            .apply(&batch(vec![snapshot(201, 0, 100_000)]))
            .unwrap();
        assert_eq!(state.view()["reconciled"], false);
        state
            .apply(&batch(vec![snapshot(300, -50_000_000, 100_000)]))
            .unwrap();
        for (id, at, side, quantity, price, fee) in &fills[2..] {
            let mut event = fill(id, *at, *side, *quantity, *price);
            if let EpisodeEvent::Fill(fill) = &mut event {
                fill.fee_quote = Some(*fee);
            }
            state.apply(&batch(vec![event])).unwrap();
        }
        state
            .apply(&batch(vec![snapshot(500, 0, 100_000)]))
            .unwrap();
        let view = state.view();
        assert_eq!(view["state"], "flat");
        assert!(view["realized_pnl"].is_null());
        assert_eq!(view["last_episode"]["realized_pnl"], 0.9966);
        assert_eq!(view["last_episode"]["fees"], 2.3586);
        assert_eq!(view["last_episode"]["after_fees_pnl"], -1.362);
        assert_eq!(view["last_episode"]["max_inventory"], 0.05);
        assert_eq!(view["last_episode"]["history_continuous"], true);
    }
    #[test]
    fn ambiguous_historical_fill_ties_never_invent_fifo_profit() {
        let mut events = vec![
            fill("z", 200, HedgeSide::Sell, 10_000_000, 100_000),
            fill("a", 200, HedgeSide::Sell, 10_000_000, 110_000),
            snapshot(300, -20_000_000, 105_000),
        ];
        guard_history_order(&mut events, None);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, EpisodeEvent::Gap { .. }))
        );
        let mut state = Replay::default();
        state
            .apply(&batch(vec![snapshot(100, 0, 100_000)]))
            .unwrap();
        state.apply(&batch(events)).unwrap();
        assert_eq!(state.view()["history_status"], "incomplete");
        assert!(state.view()["realized_pnl"].is_null());
    }

    #[test]
    fn portfolio_snapshot_counts_roll_and_combo_orders_that_can_change_perpetual_inventory() {
        let mut native = crate::dashboard_state::demo_snapshot();
        native.open_orders = vec![
            json!({"instrument_name":"BTC-26MAR27-PERPETUAL"}),
            json!({"instrument_name":"COMBO","legs":[{"instrument_name":PERP_INSTRUMENT}]}),
            json!({"instrument_name":"ETH-26MAR27-10000-C"}),
        ];
        let events = normalize_snapshot(&native).unwrap();
        let Some(EpisodeEvent::Snapshot(snapshot)) = events.last() else {
            panic!("missing account snapshot")
        };
        assert_eq!(snapshot.outstanding_orders, 2);
    }

    #[test]
    fn truncated_history_cannot_order_a_new_tie_after_an_omitted_stream_fill() {
        let mut state = Replay::default();
        state
            .apply(&batch(vec![
                snapshot(100, 0, 100_000),
                fill("observed", 200, HedgeSide::Sell, 10_000_000, 100_000),
            ]))
            .unwrap();
        let mut events = vec![
            fill("history-only", 200, HedgeSide::Sell, 10_000_000, 110_000),
            snapshot(300, -20_000_000, 105_000),
        ];
        guard_history_order(&mut events, state.tracker.as_ref());
        assert!(
            events
                .iter()
                .any(|event| matches!(event, EpisodeEvent::Gap { .. }))
        );
    }

    #[test]
    fn historical_ties_preserve_already_observed_stream_order_and_allow_equal_price_lots() {
        let first = fill("z", 200, HedgeSide::Sell, 10_000_000, 100_000);
        let second = fill("a", 200, HedgeSide::Sell, 10_000_000, 110_000);
        let mut state = Replay::default();
        state
            .apply(&batch(vec![
                snapshot(100, 0, 100_000),
                first.clone(),
                second.clone(),
                snapshot(300, -20_000_000, 105_000),
            ]))
            .unwrap();
        let mut events = vec![second, first, snapshot(400, -20_000_000, 105_000)];
        guard_history_order(&mut events, state.tracker.as_ref());
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, EpisodeEvent::Gap { .. }))
        );
        state.apply(&batch(events)).unwrap();
        state
            .apply(&batch(vec![
                fill("cover", 500, HedgeSide::Buy, 10_000_000, 100_000),
                snapshot(600, -10_000_000, 100_000),
            ]))
            .unwrap();
        assert_eq!(state.view()["realized_pnl"], 0.0);
        let mut equal = vec![
            fill("x", 200, HedgeSide::Sell, 10_000_000, 100_000),
            fill("y", 200, HedgeSide::Sell, 10_000_000, 100_000),
        ];
        guard_history_order(&mut equal, None);
        assert!(
            !equal
                .iter()
                .any(|event| matches!(event, EpisodeEvent::Gap { .. }))
        );
    }

    #[test]
    fn shadow_evidence_roundtrips_with_legacy_journal_and_is_bound_to_one_snapshot() {
        let native = crate::dashboard_state::demo_snapshot();
        let record = ShadowRecord::from_snapshot(
            &native,
            ShadowConfig {
                taker_fee_ppb: Some(500_000),
            },
        );
        let events = normalize_snapshot(&native).unwrap();
        let mut batch = Batch {
            schema_version: 1,
            native_rebuild: false,
            scope: scope(&native.observation.account),
            events,
            shadow: Some(Box::new(record)),
        };
        let mut replay = Replay::default();
        replay.apply(&batch).unwrap();
        let encoded = serde_json::to_value(&batch).unwrap();
        let decoded: Batch = serde_json::from_value(encoded).unwrap();
        let mut restored = Replay::default();
        restored.apply(&decoded).unwrap();
        assert_eq!(replay.view()["shadow_exit"], restored.view()["shadow_exit"]);
        assert_eq!(restored.view()["shadow_exit"]["fee_rate_bps"], 5.0);
        assert_eq!(restored.view()["shadow_exit"]["orders_enabled"], false);
        batch.shadow.as_mut().unwrap().account_wall_ns += 1;
        assert!(replay.validate_scope(&batch).is_err());
        let old = serde_json::from_value::<Batch>(
            json!({"schema_version":1,"scope":batch.scope,"events":[]}),
        )
        .unwrap();
        assert!(old.shadow.is_none());
    }

    #[test]
    fn replay_keeps_mixed_short_ownership_and_releases_threshold_after_cover() {
        let mut bot = fill("bot", 200, HedgeSide::Sell, 60_000_000, 100_000);
        let mut trader = fill("manual", 300, HedgeSide::Sell, 40_000_000, 100_000);
        if let EpisodeEvent::Fill(row) = &mut bot {
            row.origin = FillAttribution::Bot;
        }
        if let EpisodeEvent::Fill(row) = &mut trader {
            row.origin = FillAttribution::Manual;
        }
        let batches = [
            batch(vec![
                snapshot(100, 0, 100_000),
                bot,
                trader,
                snapshot(400, -100_000_000, 100_000),
            ]),
            batch(vec![
                fill("cover", 500, HedgeSide::Buy, 10_000_000, 99_000),
                snapshot(600, -90_000_000, 99_000),
            ]),
        ];
        let mut replay = Replay::default();
        for batch in batches {
            let encoded = serde_json::to_vec(&batch).unwrap();
            replay
                .apply(&serde_json::from_slice(&encoded).unwrap())
                .unwrap();
        }
        assert_eq!(
            replay.view()["short_ownership"],
            json!({"review":null,"manual_btc":0.04,"bot_btc":0.05,"unknown_btc":0.0,"at_add_threshold":false})
        );
    }
}

#[test]
fn temporary_shadow_review() {
 use std::io::BufRead;
 let file=std::fs::File::open(concat!(env!("CARGO_MANIFEST_DIR"),"/../../data/hedger/episode-journal.ndjson")).unwrap();
 let mut state=Replay::default();
 let mut counts=std::collections::BTreeMap::new();
 for line in std::io::BufReader::new(file).lines(){
 let line=line.unwrap();let env:serde_json::Value=serde_json::from_str(&line).unwrap(); let batch:Batch=serde_json::from_value(env["payload"].clone()).unwrap(); state.apply(&batch).unwrap();
 if let (Some(a),Some(record))=(state.shadow.assessment(),batch.shadow.as_ref()){
 let count=counts.entry(format!("{:?}",a.status)).or_insert(0); *count+=1;
 if a.proposal.is_some() || a.rehedge.is_some() || (*count==1 && format!("{:?}",a.status)=="AlreadyProposed"){println!("{} {} {:?} {:?} {:?} {:?}",a.revision,a.as_of_wall_ns,a.status,a.proposal.map(|p|p.kind),a.rehedge,record.technical.as_ref().map(|m|m.price));}
 }
 }
 println!("{:?}",counts);
}
