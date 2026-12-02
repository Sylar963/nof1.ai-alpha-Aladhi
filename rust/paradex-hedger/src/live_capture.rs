//! One-source public feed capture with a dedicated durable journal worker.

use crate::Result;
use crate::binance_rest::BinanceRest;
use crate::binance_shadow::BinanceShadow;
use crate::capture_writer::CaptureJournal;
use crate::paradex_shadow::ParadexShadow;
use crate::public_transport::{
    LiveBinanceBook, PublicFeed, TransportEvent, TransportReceiver, WireFormat, subscribe,
};
use base64::Engine as _;
use hedger_core::Source;
use serde_json::{Value, json};
use std::ffi::OsString;
use std::io;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::sync::watch;

const MAX_BATCH_RECORDS: usize = 256;
const BATCH_WIRE_TARGET: usize = 2 * 1024 * 1024;

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let mut source = None;
    let mut market = None;
    let mut seconds = None;
    let mut output = None;
    let mut with_book = false;
    while let Some(flag) = args.next() {
        if flag == "--with-book" {
            if with_book {
                return Err("duplicate --with-book".into());
            }
            with_book = true;
            continue;
        }
        let slot = match flag.to_str() {
            Some("--source") => &mut source,
            Some("--market") => &mut market,
            Some("--seconds") => &mut seconds,
            Some("--output") => &mut output,
            _ => {
                return Err(
                    format!("unknown capture-public argument {}", flag.to_string_lossy()).into(),
                );
            }
        };
        if slot.is_some() {
            return Err(format!(
                "duplicate capture-public argument {}",
                flag.to_string_lossy()
            )
            .into());
        }
        *slot = Some(
            args.next()
                .ok_or("capture-public argument requires a value")?,
        );
    }
    let source_label = source
        .as_deref()
        .and_then(|v| v.to_str())
        .ok_or("--source must name a public feed")?;
    let delta_feed = source_label == "paradex_deltas";
    let source = if delta_feed {
        Some(Source::Paradex)
    } else {
        Source::parse(source_label)
    }
    .ok_or("--source must name a public feed")?;
    let market = market
        .as_deref()
        .and_then(|v| v.to_str())
        .ok_or("--market is required")?;
    if with_book && !matches!(source, Source::BinanceSpot | Source::BinancePerpBook) {
        return Err("--with-book requires binance_spot or binance_perp_book".into());
    }
    let seconds: u64 = seconds
        .as_deref()
        .and_then(|v| v.to_str())
        .ok_or("--seconds is required")?
        .parse()?;
    if seconds == 0 || seconds > 3600 {
        return Err("--seconds must be 1..=3600".into());
    }
    let directory = output.map(PathBuf::from).ok_or("--output is required")?;
    let feed = if delta_feed {
        PublicFeed::new_paradex_deltas(market)?
    } else {
        PublicFeed::new(source, market)?
    };
    rustls::crypto::ring::default_provider()
        .install_default()
        .map_err(|_| "could not select Rustls ring crypto provider")?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let mut manifest = json!({"capture_schema_version":1,"source":source_label,"market":market,"producer":"rust-public-capture-v1"});
        let book = if with_book {
            let rest = BinanceRest::new(source, market)?;
            let metadata = rest.exchange_info().await?;
            let shadow = BinanceShadow::new(source, &market.to_ascii_uppercase(), &metadata)?;
            manifest["binance_book_units"] = json!({"tick_size":shadow.tick_size(),"step_size":shadow.step_size()});
            Some(LiveBinanceBook::new(rest, shadow))
        } else {
            None
        };
        let journal = CaptureJournal::create(&directory, manifest.as_object().ok_or("invalid manifest")?)?;
        capture(feed, source_label.to_owned(), journal, seconds, book).await
    })
}

async fn capture(
    feed: PublicFeed,
    source_label: String,
    journal: CaptureJournal,
    seconds: u64,
    book: Option<LiveBinanceBook>,
) -> Result<()> {
    let (stop_tx, stop_rx) = watch::channel(false);
    let with_book = book.is_some();
    let (receiver, mut transport_task) = subscribe(feed, Instant::now(), stop_rx, book);
    let worker_label = source_label.clone();
    let (completion_tx, completion_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        capture_worker(receiver, journal, &worker_label, with_book, completion_rx)
    });
    let transport_result = tokio::select! {
        result = &mut transport_task => result,
        _ = tokio::time::sleep(Duration::from_secs(seconds)) => {
            let _ = stop_tx.send(true);
            transport_task.await
        }
    };
    let _ = completion_tx.send(transport_result.is_ok());
    let outcome = worker.join().map_err(|_| "capture worker panicked")?;
    transport_result?;
    let count = outcome?;
    println!("captured {count} public records from {source_label}");
    Ok(())
}

fn capture_worker(
    mut receiver: TransportReceiver,
    mut journal: CaptureJournal,
    source_label: &str,
    with_book: bool,
    producer_completion: std::sync::mpsc::Receiver<bool>,
) -> io::Result<u64> {
    let mut count = 0u64;
    let mut market_frames = 0u64;
    let mut ordinal = 0u64;
    let mut last_session = 0u64;
    let mut last_book = None;
    let mut shadow = if source_label == "paradex_deltas" {
        let capacity = NonZeroUsize::new(4096).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "invalid shadow book capacity")
        })?;
        Some(ParadexShadow::new(capacity))
    } else {
        None
    };
    let mut batch = Vec::with_capacity(MAX_BATCH_RECORDS);
    while let Some(event) = receiver.blocking_recv() {
        batch.clear();
        let mut wire_bytes = 0;
        let mut next = Some(event);
        while let Some(event) = next {
            if let TransportEvent::Frame { raw, .. } = &event {
                wire_bytes += raw.len();
            }
            if with_book {
                match &event {
                    TransportEvent::SessionStarted { .. } | TransportEvent::Gap { .. } => {
                        last_book = None
                    }
                    TransportEvent::Frame { row, .. } => {
                        if let Some(view) = row.get("binance_book") {
                            last_book = Some(view.clone());
                        }
                    }
                }
            }
            if let Some(shadow) = shadow.as_mut() {
                match &event {
                    TransportEvent::SessionStarted { .. } | TransportEvent::Gap { .. } => {
                        shadow.reset()
                    }
                    TransportEvent::Frame { row, .. } if row["kind"] == "depth" => {
                        shadow.observe(&row["payload"])
                    }
                    _ => {}
                }
            }
            let (_source, session, row) = capture_row(event, &mut ordinal, &mut last_session)?;
            let Value::Object(mut record) = row else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "decoded frame is not an object",
                ));
            };
            if matches!(
                record.get("kind").and_then(Value::as_str),
                Some("trade" | "bbo" | "depth")
            ) {
                market_frames += 1;
            }
            record.insert("capture_schema_version".into(), json!(1));
            record.insert("source".into(), json!(source_label));
            record.insert(
                "session_id".into(),
                json!(format!("{source_label}-{session}")),
            );
            batch.push(record);
            count += 1;
            next = if batch.len() == MAX_BATCH_RECORDS || wire_bytes >= BATCH_WIRE_TARGET {
                None
            } else {
                receiver.try_recv().ok()
            };
        }
        journal.append_batch(&batch)?;
    }
    if producer_completion.recv() != Ok(true) {
        journal.fail()?;
        return Err(io::Error::other("public transport terminated abnormally"));
    }
    if market_frames == 0 {
        journal.fail()?;
        return Err(io::Error::new(
            io::ErrorKind::NotConnected,
            "no public market frames received; capture marked failed",
        ));
    }
    journal.close()?;
    if with_book {
        let last_book = last_book.unwrap_or(Value::Null);
        println!("binance book at last observed event: {last_book}");
        if last_book["best"].is_null() {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                "capture saved without a synchronized two-sided Binance book at the final event",
            ));
        }
    }
    if let Some(shadow) = shadow {
        let (sequence, best) = shadow.view();
        println!(
            "paradex delta shadow: sequence={sequence:?}, best={best:?}, invalid_updates={}",
            shadow.invalid_updates
        );
    }
    Ok(count)
}

pub(crate) fn capture_row(
    event: TransportEvent,
    ordinal: &mut u64,
    last_session: &mut u64,
) -> io::Result<(Source, u64, Value)> {
    match event {
        TransportEvent::SessionStarted {
            source,
            session_id,
            receipt,
        } => {
            *last_session = session_id;
            *ordinal = 0;
            Ok((
                source,
                session_id,
                json!({"kind":"connection_start","received_at_ns":receipt.wall_ns,"received_monotonic_ns":receipt.monotonic_ns}),
            ))
        }
        TransportEvent::Gap {
            source,
            session_id,
            receipt,
            reason,
        } => {
            let mut row = json!({"kind":"gap","reason":reason.name(),"received_at_ns":receipt.wall_ns,"received_monotonic_ns":receipt.monotonic_ns});
            if matches!(
                reason,
                crate::public_transport::GapReason::DepthCoverageExhausted
                    | crate::public_transport::GapReason::DepthSequenceGap
            ) {
                row["measurement_scope"] = json!("depth");
            }
            Ok((source, session_id, row))
        }
        TransportEvent::Frame {
            source,
            session_id,
            receipt,
            row,
            raw,
            wire_format,
        } => {
            if session_id != *last_session {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "frame before session start",
                ));
            }
            let Value::Object(mut object) = row else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "decoded frame is not an object",
                ));
            };
            // A REST response has a receipt time and session but no WebSocket ordinal.
            let kind = object.get("kind").and_then(Value::as_str);
            let alignment = kind == Some("depth_alignment");
            if !matches!(kind, Some("depth_snapshot" | "depth_alignment")) {
                *ordinal = ordinal.checked_add(1).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "frame ordinal overflow")
                })?;
                if object
                    .get("frame_ordinal")
                    .is_some_and(|value| value.as_u64() != Some(*ordinal))
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "transport frame ordinal mismatch",
                    ));
                }
                object.insert("frame_ordinal".into(), json!(*ordinal));
            }
            object.insert("received_at_ns".into(), json!(receipt.wall_ns));
            object.insert("received_monotonic_ns".into(), json!(receipt.monotonic_ns));
            match wire_format {
                _ if alignment => {}
                WireFormat::Text => {
                    object.insert(
                        "raw".into(),
                        json!(String::from_utf8(raw).map_err(|_| io::Error::new(
                            io::ErrorKind::InvalidData,
                            "non UTF-8 text frame"
                        ))?),
                    );
                    object.insert("raw_encoding".into(), json!("utf-8"));
                }
                WireFormat::Binary => {
                    object.insert(
                        "raw".into(),
                        json!(base64::engine::general_purpose::STANDARD.encode(raw)),
                    );
                    object.insert("raw_encoding".into(), json!("base64"));
                }
            }
            Ok((source, session_id, Value::Object(object)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::public_transport::{GapReason, Receipt};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn binary_frame_preserves_wire_bytes_and_receipt_lineage() {
        let row = json!({"kind":"depth","market":"BTC-USD-PERP"});
        let event = TransportEvent::Frame {
            source: Source::Paradex,
            session_id: 1,
            receipt: Receipt {
                wall_ns: 9,
                monotonic_ns: 7,
            },
            row,
            raw: vec![0, 255],
            wire_format: WireFormat::Binary,
        };
        let (source, session, row) = capture_row(event, &mut 0, &mut 1).unwrap();
        assert_eq!((source, session), (Source::Paradex, 1));
        assert_eq!(row["raw"], "AP8=");
        assert_eq!(row["frame_ordinal"], 1);
        assert_eq!(row["received_monotonic_ns"], 7);
    }

    #[test]
    fn rest_snapshot_does_not_advance_the_websocket_frame_ordinal() {
        let mut ordinal = 9;
        let mut session = 2;
        let event = TransportEvent::Frame {
            source: Source::BinanceSpot,
            session_id: session,
            receipt: Receipt {
                wall_ns: 12,
                monotonic_ns: 11,
            },
            row: json!({"kind":"depth_snapshot","source_sequence":123}),
            raw: b"{\"lastUpdateId\":123}".to_vec(),
            wire_format: WireFormat::Text,
        };
        let (_, _, row) = capture_row(event, &mut ordinal, &mut session).unwrap();
        assert!(row.get("frame_ordinal").is_none());
        assert_eq!(ordinal, 9);
        assert_eq!(row["received_monotonic_ns"], 11);
        assert_eq!(row["raw"], "{\"lastUpdateId\":123}");
    }

    #[test]
    fn gap_only_run_marks_journal_failed() {
        let path = std::env::temp_dir().join(format!(
            "rust-gap-only-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let manifest = json!({"capture_schema_version":1})
            .as_object()
            .unwrap()
            .clone();
        let journal = CaptureJournal::create(&path, &manifest).unwrap();
        let rx = crate::public_transport::test_receiver([TransportEvent::Gap {
            source: Source::Paradex,
            session_id: 1,
            receipt: Receipt {
                wall_ns: 10,
                monotonic_ns: 5,
            },
            reason: GapReason::ConnectFailed,
        }]);
        let (tx, completion) = std::sync::mpsc::channel();
        tx.send(true).unwrap();
        let error = capture_worker(rx, journal, "paradex", false, completion).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotConnected);
        assert!(crate::capture::Capture::open(&path).is_err());
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn producer_failure_cannot_close_a_partial_capture_healthy() {
        let path = std::env::temp_dir().join(format!(
            "rust-producer-failure-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let manifest = json!({"capture_schema_version":1})
            .as_object()
            .unwrap()
            .clone();
        let journal = CaptureJournal::create(&path, &manifest).unwrap();
        let rx = crate::public_transport::test_receiver([
            TransportEvent::SessionStarted {
                source: Source::Paradex,
                session_id: 1,
                receipt: Receipt {
                    wall_ns: 10,
                    monotonic_ns: 5,
                },
            },
            TransportEvent::Frame {
                source: Source::Paradex,
                session_id: 1,
                receipt: Receipt {
                    wall_ns: 11,
                    monotonic_ns: 6,
                },
                row: json!({"kind":"bbo"}),
                raw: b"{}".to_vec(),
                wire_format: WireFormat::Text,
            },
        ]);
        let (tx, completion) = std::sync::mpsc::channel();
        tx.send(false).unwrap();
        assert!(capture_worker(rx, journal, "paradex", false, completion).is_err());
        let status: Value =
            serde_json::from_slice(&std::fs::read(path.join("status.json")).unwrap()).unwrap();
        assert_eq!(status["failed"], true);
        assert_eq!(status["closed"], false);
        std::fs::remove_dir_all(path).unwrap();
    }
}
