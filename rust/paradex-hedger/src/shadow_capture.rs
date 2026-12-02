//! Merge public feed arrivals into one measurement owner and an independent journal worker.

use crate::Result;
use crate::binance_rest::BinanceRest;
use crate::binance_shadow::BinanceShadow;
use crate::capture_writer::CaptureJournal;
use crate::live_capture::capture_row;
use crate::normalize::normalize;
use crate::public_transport::{LiveBinanceBook, PublicFeed, TransportEvent, subscribe};
use crate::shared_books::{MAX_AGE_NS, PARADEX_UNIT, SharedBooks};
use hedger_core::{Config, Engine, Source};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch};

const JOURNAL_BYTES: usize = 16 * 1024 * 1024;
const MERGE_ITEMS: usize = 32;
const JOURNAL_ITEMS: usize = 4096;
const JOURNAL_BATCH: usize = 256;

struct JournalRow {
    record: Map<String, Value>,
    _bytes: OwnedSemaphorePermit,
}

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let mut output = None;
    let mut seconds = None;
    let mut with_books = false;
    let mut with_thalex = false;
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--output") if output.is_none() => {
                output = Some(PathBuf::from(
                    args.next().ok_or("--output requires a directory")?,
                ))
            }
            Some("--seconds") if seconds.is_none() => {
                seconds = Some(args.next().ok_or("--seconds requires a value")?)
            }
            Some("--with-books") if !with_books => with_books = true,
            Some("--with-thalex-testnet") if !with_thalex => with_thalex = true,
            _ => {
                return Err(
                    "shadow-public accepts --seconds N --output NEW_DIR [--with-books] [--with-thalex-testnet]".into(),
                );
            }
        }
    }
    let seconds = seconds
        .and_then(|value| value.to_str().and_then(|text| text.parse::<u64>().ok()))
        .filter(|value| (1..=3600).contains(value))
        .ok_or("--seconds must be 1..=3600")?;
    let output = output.ok_or("--output is required")?;
    let _ = rustls::crypto::ring::default_provider().install_default();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(capture(output, seconds, with_books, with_thalex))
}

async fn capture(
    directory: PathBuf,
    seconds: u64,
    with_books: bool,
    with_thalex: bool,
) -> Result<()> {
    let config = Config::default();
    let sources: Vec<Source> = Source::ALL
        .into_iter()
        .chain(with_thalex.then_some(Source::ThalexTestnet))
        .collect();
    let mut manifest = json!({"capture_schema_version":1,"producer":"rust-shadow-public-v1",
        "sources":sources.iter().map(|source| source.name()).collect::<Vec<_>>(),"symbol":"BTCUSDT","paradex_market":"BTC-USD-PERP",
        "measurement_config":config,"ordering":"merge arrival order; original receipts retained"});
    let mut book_units = json!({"paradex":{"market":"BTC-USD-PERP","tick_size":PARADEX_UNIT,
        "step_size":PARADEX_UNIT,"depth_feed":"replacement_snapshot_15"}});
    let mut feeds = Vec::new();
    for &source in &sources {
        let market = match source {
            Source::Paradex => "BTC-USD-PERP",
            Source::ThalexTestnet => crate::thalex_public::MARKET,
            _ => "BTCUSDT",
        };
        let book = if with_books && matches!(source, Source::BinanceSpot | Source::BinancePerpBook)
        {
            let rest = BinanceRest::new(source, market)?;
            let metadata = rest.exchange_info().await?;
            let shadow = BinanceShadow::new(source, market, &metadata)?;
            manifest["binance_book_units"][source.name()] =
                json!({"tick_size":shadow.tick_size(),"step_size":shadow.step_size()});
            book_units[source.name()] = json!({"market":market,"tick_size":shadow.tick_size(),
                "step_size":shadow.step_size(),"depth_feed":"sequenced_deltas"});
            Some(LiveBinanceBook::new(rest, shadow))
        } else {
            None
        };
        feeds.push((source, PublicFeed::new(source, market)?, book));
    }
    if with_thalex {
        book_units["thalex_testnet"] = json!({"market":crate::thalex_public::MARKET,"tick_size":"1",
            "step_size":"0.0001","depth_feed":"ticker_bbo","network":"testnet","sequence":"local_frame_ordinal"});
    }
    manifest["book_units"] = book_units.clone();
    let journal =
        CaptureJournal::create(&directory, manifest.as_object().ok_or("invalid manifest")?)?;
    let (journal_tx, journal_rx) = mpsc::channel::<JournalRow>(JOURNAL_ITEMS);
    let (completion_tx, completion_rx) = std::sync::mpsc::channel();
    let writer = std::thread::spawn(move || write_journal(journal, journal_rx, completion_rx));
    let epoch = Instant::now();
    let (stop_tx, stop_rx) = watch::channel(false);
    let (merge_tx, mut merge_rx) = mpsc::channel(MERGE_ITEMS);
    let mut readers = Vec::new();
    let mut forwarders = Vec::new();
    for (source, feed, book) in feeds {
        let (mut receiver, task) = subscribe(feed, epoch, stop_rx.clone(), book);
        readers.push(task);
        let sender = merge_tx.clone();
        forwarders.push(tokio::spawn(async move {
            while let Some(event) = receiver.recv().await {
                if sender.send((source, event)).await.is_err() {
                    break;
                }
            }
        }));
    }
    drop(merge_tx);
    let budget = Arc::new(Semaphore::new(JOURNAL_BYTES));
    let mut state = SharedState::new(config)?;
    let mut stopped = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(seconds);
    let outcome: Result<()> = async {
        loop {
            let next = tokio::select! {
                biased;
                _ = tokio::time::sleep_until(deadline), if !stopped => {
                    stopped = true;
                    let _ = stop_tx.send(true);
                    continue;
                }
                event = merge_rx.recv() => event,
            };
            let Some((source, event)) = next else {
                break;
            };
            let available_ns = u64::try_from(epoch.elapsed().as_nanos())?;
            let record = state.apply(source, event, available_ns)?;
            let size = serde_json::to_vec(&record)?.len() + 1;
            let bytes = Arc::clone(&budget)
                .try_acquire_many_owned(u32::try_from(size)?)
                .map_err(|_| "shared journal wire-byte budget exhausted")?;
            journal_tx
                .try_send(JournalRow {
                    record,
                    _bytes: bytes,
                })
                .map_err(|_| "shared journal queue unavailable")?;
        }
        Ok(())
    }
    .await;
    let _ = stop_tx.send(true);
    // Release merger backpressure before joining producers after an error.
    drop(merge_rx);
    let mut task_failed = false;
    for task in readers {
        task_failed |= task.await.is_err();
    }
    for task in forwarders {
        task_failed |= task.await.is_err();
    }
    drop(journal_tx);
    let all_sources_observed = sources.iter().all(|source| {
        state
            .market_records
            .get(source.name())
            .copied()
            .unwrap_or(0)
            > 0
    });
    let _ = completion_tx.send(outcome.is_ok() && !task_failed && all_sources_observed);
    let writer_result = writer
        .join()
        .map_err(|_| "shared journal worker panicked")?;
    let journal_closed =
        writer_result.map_err(|error| format!("shared journal failed: {error}"))?;
    outcome?;
    if task_failed {
        return Err("a public feed task failed".into());
    }
    if !all_sources_observed {
        return Err(format!(
            "incomplete public feed coverage; observed {:?}",
            state.market_records
        )
        .into());
    }
    if !journal_closed {
        return Err("shared journal did not close healthy".into());
    }
    let snapshot = state.engine.snapshot(None)?;
    let now = snapshot.as_of_ns.ok_or("missing final shadow clock")?;
    let report = json!({"schema_version":2,"observed_records":state.sequence,
        "market_records":state.market_records,"books":state.books.snapshot(now, &book_units),
        "book_max_age_ns":MAX_AGE_NS,"snapshot":snapshot});
    crate::write_output(&directory.join("shadow.json"), |writer| {
        serde_json::to_writer_pretty(&mut *writer, &report)?;
        writer.write_all(b"\n")?;
        Ok(())
    })?;
    println!("shared public shadow recorded {} events", state.sequence);
    if with_books
        && [Source::BinanceSpot, Source::BinancePerpBook]
            .iter()
            .any(|source| state.books.at(*source, now).is_none())
    {
        return Err("capture saved without both Binance books synchronized at the final observed prefix; see shadow.json".into());
    }
    Ok(())
}

struct SharedState {
    engine: Engine,
    sequence: u64,
    ordinals: BTreeMap<Source, (u64, u64)>,
    market_records: BTreeMap<String, u64>,
    books: SharedBooks,
}

impl SharedState {
    fn new(config: Config) -> Result<Self> {
        Ok(Self {
            engine: Engine::new(config)?,
            sequence: 0,
            ordinals: BTreeMap::new(),
            market_records: BTreeMap::new(),
            books: SharedBooks::default(),
        })
    }

    fn apply(
        &mut self,
        source: Source,
        event: TransportEvent,
        available_ns: u64,
    ) -> Result<Map<String, Value>> {
        let (ordinal, session) = self.ordinals.entry(source).or_default();
        let (observed_source, observed_session, row) = capture_row(event, ordinal, session)?;
        if observed_source != source {
            return Err("source mismatch in shared feed queue".into());
        }
        let Value::Object(mut record) = row else {
            return Err("expected feed object".into());
        };
        record.insert("source".into(), json!(source.name()));
        record.insert(
            "session_id".into(),
            json!(format!("{}-{observed_session}", source.name())),
        );
        record.insert("capture_schema_version".into(), json!(1));
        record.insert("available_monotonic_ns".into(), json!(available_ns));
        let next = self
            .sequence
            .checked_add(1)
            .ok_or("shared sequence overflow")?;
        let event = normalize(&record, next)?;
        self.books.observe(source, &record, &event);
        self.engine.observe(event)?;
        self.sequence = next;
        if matches!(
            record.get("kind").and_then(Value::as_str),
            Some("bbo" | "depth" | "trade")
        ) {
            *self.market_records.entry(source.name().into()).or_default() += 1;
        }
        Ok(record)
    }
}

fn write_journal(
    mut journal: CaptureJournal,
    mut receiver: mpsc::Receiver<JournalRow>,
    completion: std::sync::mpsc::Receiver<bool>,
) -> io::Result<bool> {
    while let Some(first) = receiver.blocking_recv() {
        let mut rows = vec![first];
        while rows.len() < JOURNAL_BATCH {
            match receiver.try_recv() {
                Ok(row) => rows.push(row),
                Err(_) => break,
            }
        }
        let (records, permits): (Vec<_>, Vec<_>) =
            rows.into_iter().map(|row| (row.record, row._bytes)).unzip();
        journal.append_batch(&records)?;
        drop(permits);
    }
    if completion.recv() != Ok(true) {
        journal.fail()?;
        return Ok(false);
    }
    journal.close()?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::public_transport::{Receipt, WireFormat};

    fn frame(source: Source, receipt: u64, bid: &str, ask: &str) -> TransportEvent {
        TransportEvent::Frame {
            source,
            session_id: 1,
            receipt: Receipt {
                wall_ns: receipt,
                monotonic_ns: receipt,
            },
            row: json!({"kind":"bbo","market":"BTCUSDT","payload":{"b":bid,"a":ask}}),
            raw: b"{}".to_vec(),
            wire_format: WireFormat::Text,
        }
    }

    #[test]
    fn merged_sources_share_basis_without_rewriting_receipts() {
        let mut state = SharedState::new(Config::default()).unwrap();
        for source in [Source::BinanceSpot, Source::BinancePerpBook] {
            state
                .apply(
                    source,
                    TransportEvent::SessionStarted {
                        source,
                        session_id: 1,
                        receipt: Receipt {
                            wall_ns: 1,
                            monotonic_ns: 1,
                        },
                    },
                    1,
                )
                .unwrap();
        }
        state
            .apply(
                Source::BinanceSpot,
                frame(Source::BinanceSpot, 10, "100", "102"),
                20,
            )
            .unwrap();
        let record = state
            .apply(
                Source::BinancePerpBook,
                frame(Source::BinancePerpBook, 9, "101", "103"),
                21,
            )
            .unwrap();
        assert_eq!(record["received_monotonic_ns"], 9);
        assert_eq!(record["available_monotonic_ns"], 21);
        let view = state.engine.snapshot(None).unwrap();
        assert_eq!(view.capture_sequence, Some(4));
        assert!(view.basis.values().any(|basis| basis.bps.is_some()));
    }

    #[test]
    fn journal_replay_preserves_shared_measurement_state() {
        let directory =
            std::env::temp_dir().join(format!("shared-shadow-replay-{}", std::process::id()));
        let manifest = json!({"capture_schema_version":1});
        let mut journal =
            CaptureJournal::create(&directory, manifest.as_object().unwrap()).unwrap();
        let mut state = SharedState::new(Config::default()).unwrap();
        let source = Source::BinanceSpot;
        let start = TransportEvent::SessionStarted {
            source,
            session_id: 1,
            receipt: Receipt {
                wall_ns: 1,
                monotonic_ns: 1,
            },
        };
        let rows = vec![
            state.apply(source, start, 1).unwrap(),
            state
                .apply(source, frame(source, 10, "100", "102"), 20)
                .unwrap(),
        ];
        journal.append_batch(&rows).unwrap();
        journal.close().unwrap();
        let capture = crate::capture::Capture::open(&directory).unwrap();
        let mut replay = Engine::new(Config::default()).unwrap();
        capture
            .visit::<io::Error>(|_, event| replay.observe(event).map_err(io::Error::other))
            .unwrap();
        assert_eq!(
            serde_json::to_value(state.engine.snapshot(None).unwrap()).unwrap(),
            serde_json::to_value(replay.snapshot(None).unwrap()).unwrap()
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_feed_gap_clears_only_its_own_measurement_evidence() {
        use crate::public_transport::GapReason;
        let mut state = SharedState::new(Config::default()).unwrap();
        for source in [Source::BinanceSpot, Source::BinancePerpBook] {
            state
                .apply(
                    source,
                    TransportEvent::SessionStarted {
                        source,
                        session_id: 1,
                        receipt: Receipt {
                            wall_ns: 1,
                            monotonic_ns: 1,
                        },
                    },
                    1,
                )
                .unwrap();
            state
                .apply(source, frame(source, 10, "100", "102"), 20)
                .unwrap();
        }
        state
            .apply(
                Source::BinancePerpBook,
                TransportEvent::Gap {
                    source: Source::BinancePerpBook,
                    session_id: 1,
                    receipt: Receipt {
                        wall_ns: 21,
                        monotonic_ns: 21,
                    },
                    reason: GapReason::QueueOverflow,
                },
                21,
            )
            .unwrap();
        let snapshot = state.engine.snapshot(None).unwrap();
        assert_eq!(
            snapshot.sources[&Source::BinanceSpot].quote.price,
            Some(101.0)
        );
        assert_eq!(snapshot.sources[&Source::BinancePerpBook].quote.price, None);
        assert!(snapshot.basis.values().all(|basis| basis.bps.is_none()));
    }

    #[test]
    fn merged_book_prefix_expires_duplicates_and_recovers_only_after_new_data() {
        use crate::public_transport::GapReason;
        let source = Source::Paradex;
        let receipt = |ns| Receipt {
            wall_ns: ns,
            monotonic_ns: ns,
        };
        let depth = |ns, sequence, session_id| TransportEvent::Frame {
            source,
            session_id,
            receipt: receipt(ns),
            raw: Vec::new(),
            wire_format: WireFormat::Binary,
            row: json!({"kind":"depth","market":"BTC-USD-PERP","payload":{
                "seq_no":sequence,"pkg_type":"SNAPSHOT","bids":[["100.01","0.001"]],"asks":[["100.02","0.002"]]}}),
        };
        let start = |ns, session_id| TransportEvent::SessionStarted {
            source,
            session_id,
            receipt: receipt(ns),
        };
        let mut state = SharedState::new(Config::default()).unwrap();
        state.apply(source, start(1, 1), 1).unwrap();
        state.apply(source, depth(10, 50, 1), 20).unwrap();
        assert!(state.books.at(source, 19).is_none());
        assert_eq!(
            state.books.at(source, 20).unwrap().top.bid.price_ticks,
            10_001_000_000
        );

        state
            .apply(source, depth(MAX_AGE_NS + 11, 50, 1), MAX_AGE_NS + 11)
            .unwrap();
        assert!(state.books.at(source, MAX_AGE_NS + 11).is_none());
        state
            .apply(
                source,
                TransportEvent::Gap {
                    source,
                    session_id: 1,
                    receipt: receipt(MAX_AGE_NS + 12),
                    reason: GapReason::ConnectionClosed,
                },
                MAX_AGE_NS + 12,
            )
            .unwrap();
        state
            .apply(source, start(MAX_AGE_NS + 13, 2), MAX_AGE_NS + 13)
            .unwrap();
        assert!(state.books.at(source, MAX_AGE_NS + 13).is_none());
        state
            .apply(source, depth(MAX_AGE_NS + 14, 1, 2), MAX_AGE_NS + 14)
            .unwrap();
        assert_eq!(state.books.at(source, MAX_AGE_NS + 14).unwrap().sequence, 1);
    }
}
