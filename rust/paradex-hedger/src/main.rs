//! Rust capture/replay, account dashboard, and explicit manual testnet cover.

mod account_cli;
mod account_profit;
mod advisor_api;
mod advisor_context;
mod advisor_provider;
mod advisor_runtime;
mod auto_exit;
mod binance_alignment;
mod binance_public;
mod binance_rest;
mod binance_shadow;
mod capture;
mod capture_writer;
mod chart_feed;
mod venue_feed;
mod chart_history;
mod chart_stats;
mod control_commands;
mod control_execution;
mod dashboard_control;
mod dashboard_readiness;
mod dashboard_server;
mod dashboard_state;
mod decimal;
mod desk_bridge;
mod episode_journal;
mod episode_runtime;
mod fill_history;
mod frame_cli;
mod hedge_profit_cli;
mod live_capture;
mod news;
mod news_window;
mod normalize;
mod operator_limits;
mod paradex_public;
mod paradex_shadow;
mod portfolio_db;
mod public_transport;
mod shadow_capture;
mod shadow_runtime;
mod shared_books;
mod sosovalue;
mod testnet_cover;
mod thalex_account;
mod thalex_activity;
mod thalex_depth;
mod thalex_exit_evidence;
mod thalex_margin;
mod thalex_option_greeks;
mod thalex_profit;
mod thalex_public;
mod thalex_reconcile;

use capture::{Capture, read_input};
use hedger_core::{Config, Engine, Snapshot};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use shared_books::SharedBooks;
use std::collections::BTreeMap;
use std::error::Error;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "\
Usage:
  paradex-hedger testnet-cover-once --env-file FILE --output NEW_PRIVATE_FILE
  paradex-hedger serve [--env-file FILE] [--listen 127.0.0.1:8787] [--poll-ms N] [--venue-tickers BTC,ETH,SOL,NVDA,TSLA] [--demo] [--no-open] [--duration N] [--episode-journal FILE] [--shadow-taker-fee-bps N]
  paradex-hedger replay --capture DIR [--config FILE] [--checkpoints FILE] --output FILE
  paradex-hedger bench --capture DIR [--config FILE] --iterations N --output FILE
  paradex-hedger decode-frame --source SOURCE --input FILE [--format text|binary]
  paradex-hedger capture-public --source SOURCE|paradex_deltas --market MARKET --seconds N --output NEW_DIR [--with-book]
  paradex-hedger shadow-public --seconds N --output NEW_DIR [--with-books] [--with-thalex-testnet]
  paradex-hedger profit-replay --config FILE --input FILE --output NEW_FILE
  paradex-hedger account-credentials --venue thalex-testnet [--env-file FILE]
  paradex-hedger account-snapshot --venue thalex-testnet [--env-file FILE] --output NEW_FILE
  paradex-hedger account-watch --venue thalex-testnet [--env-file FILE] --seconds N --output NEW_FILE [--poll-ms N] [--max-updates N] [--profit-config FILE] [--risk-limits FILE]
  paradex-hedger account-profit-replay --profit-config FILE --input FILE --output NEW_FILE [--risk-limits FILE]

Replay writes NDJSON snapshots for a closed capture.
Checkpoints are JSON objects in an array, ordered by sequence, with an optional now_ns.
Capture records may be up to 8 MiB including the newline.";
const BENCH_MAX_RECORDS: u64 = 200_000;
const BENCH_MAX_CAPTURE_BYTES: u64 = 64 * 1024 * 1024;
const BENCH_MAX_SAMPLES: u64 = 5_000_000;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Options {
    capture: PathBuf,
    config: Option<PathBuf>,
    output: PathBuf,
    mode: Mode,
}

enum Mode {
    Replay { checkpoints: Option<PathBuf> },
    Bench { iterations: u64 },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    sequence: u64,
    now_ns: Option<u64>,
}

#[derive(Serialize)]
struct ReplayRow {
    sequence: u64,
    snapshot: Snapshot,
    #[serde(skip_serializing_if = "Option::is_none")]
    books: Option<BTreeMap<&'static str, Value>>,
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let command = if args.first().is_some_and(|arg| arg == "testnet-cover-once") {
        testnet_cover::run(args.into_iter().skip(1))
    } else if args
        .first()
        .is_some_and(|arg| arg == "serve" || arg == "recorder" || arg == "dashboard")
    {
        dashboard_server::run(args.into_iter())
    } else if args.first().is_some_and(|arg| {
        arg == "account-credentials"
            || arg == "account-snapshot"
            || arg == "account-watch"
            || arg == "account-profit-replay"
    }) {
        account_cli::run(args.into_iter())
    } else if args.first().is_some_and(|arg| arg == "profit-replay") {
        hedge_profit_cli::run(args.into_iter().skip(1))
    } else if args.first().is_some_and(|arg| arg == "shadow-public") {
        shadow_capture::run(args.into_iter().skip(1))
    } else if args.first().is_some_and(|arg| arg == "capture-public") {
        live_capture::run(args.into_iter().skip(1))
    } else if args.first().is_some_and(|arg| arg == "decode-frame") {
        frame_cli::run(args.into_iter().skip(1))
    } else {
        parse_args(args.into_iter()).and_then(|options| {
            if let Some(options) = options {
                run(options)?;
            } else {
                println!("{USAGE}");
            }
            Ok(())
        })
    };
    match command {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("paradex-hedger: {error}");
            ExitCode::FAILURE
        }
    }
}

fn parse_args(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>> {
    let command = args.next().ok_or(USAGE)?;
    if command == "--help" || command == "-h" {
        return Ok(None);
    }
    let replay = match command.to_str() {
        Some("replay") => true,
        Some("bench") => false,
        _ => return Err(USAGE.into()),
    };
    let mut capture = None;
    let mut config = None;
    let mut output = None;
    let mut checkpoints = None;
    let mut iterations = None;
    while let Some(flag) = args.next() {
        let slot = match flag.to_str() {
            Some("--capture") => &mut capture,
            Some("--config") => &mut config,
            Some("--output") => &mut output,
            Some("--checkpoints") if replay => &mut checkpoints,
            Some("--iterations") if !replay => &mut iterations,
            Some("--help" | "-h") => return Ok(None),
            _ => return Err(format!("unexpected argument {}", flag.to_string_lossy()).into()),
        };
        if slot.is_some() {
            return Err(format!("duplicate option {}", flag.to_string_lossy()).into());
        }
        *slot = Some(
            args.next()
                .ok_or_else(|| format!("{} requires a value", flag.to_string_lossy()))?,
        );
    }
    let mode = if replay {
        Mode::Replay {
            checkpoints: checkpoints.map(PathBuf::from),
        }
    } else {
        let iterations = iterations
            .as_deref()
            .and_then(|value| value.to_str())
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|&value| value > 0)
            .ok_or("--iterations must be a positive integer")?;
        Mode::Bench { iterations }
    };
    Ok(Some(Options {
        capture: capture
            .map(PathBuf::from)
            .ok_or("required option --capture missing")?,
        config: config.map(PathBuf::from),
        output: output
            .map(PathBuf::from)
            .ok_or("required option --output missing")?,
        mode,
    }))
}

fn run(options: Options) -> Result<()> {
    let capture = Capture::open(&options.capture)?;
    let output = output_path(&options.output, &capture.directory)?;
    let config = options
        .config
        .as_deref()
        .map(read_json)
        .transpose()?
        .unwrap_or_default();

    match options.mode {
        Mode::Replay { checkpoints } => {
            let checkpoints = read_checkpoints(checkpoints.as_deref(), capture.durable_records)?;
            let engine = Engine::new(config)?;
            write_output(&output, |writer| {
                replay(&capture, engine, &checkpoints, writer)
            })
        }
        Mode::Bench { iterations } => {
            let report = benchmark(&capture, config, iterations)?;
            write_output(&output, |writer| {
                serde_json::to_writer_pretty(&mut *writer, &report)?;
                writer.write_all(b"\n")?;
                Ok(())
            })
        }
    }
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = read_input(&path.canonicalize()?)?;
    serde_json::from_slice(&bytes).map_err(|error| format!("{}: {error}", path.display()).into())
}

fn read_checkpoints(path: Option<&Path>, last_sequence: u64) -> Result<Vec<Checkpoint>> {
    let checkpoints: Vec<Checkpoint> = path.map(read_json).transpose()?.unwrap_or_default();
    let mut previous = 0;
    for checkpoint in &checkpoints {
        if checkpoint.sequence == 0
            || checkpoint.sequence < previous
            || checkpoint.sequence > last_sequence
        {
            return Err(format!(
                "checkpoint sequences must be ordered integers in 1..={last_sequence}"
            )
            .into());
        }
        if checkpoint.now_ns.is_some_and(|now| now > i64::MAX as u64) {
            return Err("checkpoint now_ns is outside the supported range".into());
        }
        previous = checkpoint.sequence;
    }
    Ok(checkpoints)
}

fn replay(
    capture: &Capture,
    mut engine: Engine,
    checkpoints: &[Checkpoint],
    writer: &mut impl Write,
) -> Result<()> {
    let mut checkpoints = checkpoints.iter().peekable();
    let final_only = checkpoints.peek().is_none();
    let mut books = capture
        .book_units
        .as_ref()
        .map(SharedBooks::with_units)
        .unwrap_or_default();
    capture.visit_with_row::<Box<dyn Error>>(|sequence, event, row| {
        if capture.book_units.is_some()
            && let Some(source) = event.source
        {
            books.observe(source, row, &event);
        }
        engine.observe(event)?;
        while let Some(checkpoint) =
            checkpoints.next_if(|checkpoint| checkpoint.sequence == sequence)
        {
            write_snapshot(
                writer,
                sequence,
                engine.snapshot(checkpoint.now_ns)?,
                &books,
                capture.book_units.as_ref(),
            )?;
        }
        Ok(())
    })?;
    if final_only {
        write_snapshot(
            writer,
            capture.durable_records,
            engine.snapshot(None)?,
            &books,
            capture.book_units.as_ref(),
        )?;
    }
    Ok(())
}

fn write_snapshot(
    writer: &mut impl Write,
    sequence: u64,
    snapshot: Snapshot,
    books: &SharedBooks,
    units: Option<&Value>,
) -> Result<()> {
    let books = units
        .zip(snapshot.as_of_ns)
        .map(|(units, now)| books.snapshot(now, units));
    serde_json::to_writer(
        &mut *writer,
        &ReplayRow {
            sequence,
            snapshot,
            books,
        },
    )?;
    writer.write_all(b"\n")?;
    Ok(())
}

fn output_path(path: &Path, capture_directory: &Path) -> Result<PathBuf> {
    let name = path.file_name().ok_or("output must be a file path")?;
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent.canonicalize()?;
    if parent.starts_with(capture_directory) {
        return Err("output must be outside the capture directory".into());
    }
    let output = parent.join(name);
    match output.symlink_metadata() {
        Ok(_) => Err(format!("output already exists: {}", output.display()).into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(output),
        Err(error) => Err(error.into()),
    }
}

struct StagingFile(PathBuf);

impl StagingFile {
    fn create(output: &Path) -> io::Result<(Self, File)> {
        Self::create_mode(output, false)
    }

    fn create_mode(output: &Path, private: bool) -> io::Result<(Self, File)> {
        #[cfg(not(unix))]
        if private {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "private report output requires Unix file permissions",
            ));
        }
        for attempt in 0..1000 {
            let name = format!(".paradex-hedger-{}-{attempt}.tmp", std::process::id());
            let path = output.with_file_name(name);
            if path == output {
                continue;
            }
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            if private {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&path) {
                Ok(file) => return Ok((Self(path), file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "could not allocate an output staging file",
        ))
    }
}

impl Drop for StagingFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn write_output(path: &Path, write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    let (staging, file) = StagingFile::create(path)?;
    publish_output(path, staging, file, write)
}

fn write_private_output(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let (staging, file) = StagingFile::create_mode(path, true)?;
    publish_output(path, staging, file, write)
}

fn publish_output(
    path: &Path,
    staging: StagingFile,
    file: File,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let mut writer = BufWriter::new(file);
    write(&mut writer)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    // Publish the complete file atomically. A concurrently created destination wins.
    fs::hard_link(&staging.0, path)?;
    Ok(())
}

#[derive(Serialize)]
struct Distribution {
    samples: usize,
    total_ns: u64,
    p50_ns: u64,
    p95_ns: u64,
    p99_ns: u64,
    p999_ns: u64,
    max_ns: u64,
}

impl Distribution {
    fn of(mut samples: Vec<u64>) -> Self {
        samples.sort_unstable();
        let percentile = |fraction_per_mille: usize| {
            let rank = (samples.len() * fraction_per_mille).div_ceil(1000);
            samples.get(rank.saturating_sub(1)).copied().unwrap_or(0)
        };
        Self {
            samples: samples.len(),
            total_ns: samples.iter().copied().fold(0u64, u64::saturating_add),
            p50_ns: percentile(500),
            p95_ns: percentile(950),
            p99_ns: percentile(990),
            p999_ns: percentile(999),
            max_ns: percentile(1000),
        }
    }
}

#[derive(Serialize)]
struct Benchmark {
    schema_version: u64,
    package_version: &'static str,
    build_profile: &'static str,
    target_arch: &'static str,
    target_os: &'static str,
    available_parallelism: Option<usize>,
    config: Config,
    capture_manifest_sha256: String,
    capture_records_sha256: String,
    capture_records_sha256_scope: &'static str,
    capture_records: u64,
    capture_bytes: u64,
    iterations: u64,
    normalized_event_preload_per_pass: Distribution,
    normalized_event_preload_scope: &'static str,
    core_observe_per_event: Distribution,
    core_observe_per_pass: Distribution,
    snapshot_projection_per_pass: Distribution,
    snapshot_serialization_per_pass: Distribution,
    serialized_snapshot_bytes: usize,
    capture_records_per_second: Option<f64>,
    core_observe_records_per_second: Option<f64>,
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn records_per_second(records: u64, total_ns: u64) -> Option<f64> {
    (total_ns > 0).then(|| records as f64 * hedger_core::NS as f64 / total_ns as f64)
}

fn benchmark(capture: &Capture, config: Config, iterations: u64) -> Result<Benchmark> {
    if capture.durable_records > BENCH_MAX_RECORDS
        || capture.durable_bytes > BENCH_MAX_CAPTURE_BYTES
    {
        return Err(
            "benchmark preload is limited to 200,000 records and 64 MiB per capture".into(),
        );
    }
    let total_records = capture
        .durable_records
        .checked_mul(iterations)
        .filter(|&count| count <= BENCH_MAX_SAMPLES)
        .ok_or("benchmark is limited to 5,000,000 event samples across all iterations")?;

    config.validate()?;
    let mut parses = Vec::new();
    let mut observes = Vec::with_capacity(usize::try_from(total_records)?);
    let mut observe_passes = Vec::new();
    let mut snapshots = Vec::new();
    let mut serializations = Vec::new();
    let mut records_sha256 = None;
    let mut serialized_snapshot_bytes = 0;
    for _ in 0..iterations {
        let mut events = Vec::with_capacity(usize::try_from(capture.durable_records)?);
        let parse_start = Instant::now();
        let digest = capture.visit_with_digest::<Box<dyn Error>>(|_, event| {
            events.push(event);
            Ok(())
        })?;
        parses.push(elapsed_ns(parse_start));
        if records_sha256
            .as_ref()
            .is_some_and(|expected| expected != &digest)
        {
            return Err("capture record bytes changed between benchmark iterations".into());
        }
        records_sha256 = Some(digest);

        let timed_events = events.clone();
        let mut engine = Engine::new(config.clone())?;
        let pass_start = Instant::now();
        for event in events {
            engine.observe(event)?;
        }
        std::hint::black_box(&engine);
        observe_passes.push(elapsed_ns(pass_start));

        let snapshot_start = Instant::now();
        let snapshot = engine.snapshot(None)?;
        snapshots.push(elapsed_ns(snapshot_start));
        let serialization_start = Instant::now();
        let bytes = serde_json::to_vec(&snapshot)?;
        serializations.push(elapsed_ns(serialization_start));
        serialized_snapshot_bytes = bytes.len();

        let mut latency_engine = Engine::new(config.clone())?;
        for event in timed_events {
            let start = Instant::now();
            latency_engine.observe(event)?;
            std::hint::black_box(&latency_engine);
            observes.push(elapsed_ns(start));
        }
    }
    let normalized_event_preload_per_pass = Distribution::of(parses);
    let core_observe_per_pass = Distribution::of(observe_passes);
    Ok(Benchmark {
        schema_version: 1,
        package_version: env!("CARGO_PKG_VERSION"),
        build_profile: if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        target_arch: std::env::consts::ARCH,
        target_os: std::env::consts::OS,
        available_parallelism: std::thread::available_parallelism().ok().map(usize::from),
        config,
        capture_manifest_sha256: capture.manifest_sha256.clone(),
        capture_records_sha256: records_sha256.ok_or("benchmark requires a capture pass")?,
        capture_records_sha256_scope: "verified NDJSON record bytes, including newlines, in capture order",
        capture_records: capture.durable_records,
        capture_bytes: capture.durable_bytes,
        iterations,
        core_observe_records_per_second: records_per_second(
            total_records,
            core_observe_per_pass.total_ns,
        ),
        capture_records_per_second: records_per_second(
            total_records,
            normalized_event_preload_per_pass.total_ns,
        ),
        normalized_event_preload_per_pass,
        normalized_event_preload_scope: "segment I/O, durable validation, record SHA-256, JSON parsing, and normalization",
        core_observe_per_event: Distribution::of(observes),
        core_observe_per_pass,
        snapshot_projection_per_pass: Distribution::of(snapshots),
        snapshot_serialization_per_pass: Distribution::of(serializations),
        serialized_snapshot_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn parse(args: &[&str]) -> Result<Option<Options>> {
        parse_args(args.iter().map(OsString::from))
    }

    #[test]
    fn replay_requires_capture_and_output() {
        assert!(parse(&["replay", "--capture", "fixture"]).is_err());
        let arguments = parse(&["replay", "--capture", "fixture", "--output", "result"]).unwrap();
        assert!(matches!(
            arguments.unwrap().mode,
            Mode::Replay { checkpoints: None }
        ));
    }

    #[test]
    fn bench_requires_positive_iterations() {
        let base = ["bench", "--capture", "fixture", "--output", "result"];
        assert!(parse(&base).is_err());
        assert!(parse(&[base.as_slice(), &["--iterations", "0"]].concat()).is_err());
    }

    #[test]
    fn output_cannot_be_inside_capture_or_replace_an_existing_file() {
        let directory = std::env::current_dir().unwrap().canonicalize().unwrap();
        assert!(output_path(&directory.join("future.ndjson"), &directory).is_err());
        let current_crate = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(
            output_path(
                &current_crate.join("Cargo.toml"),
                Path::new("/does-not-exist")
            )
            .is_err()
        );
    }

    #[test]
    fn atomic_publish_removes_incomplete_or_conflicting_output() {
        let directory =
            std::env::temp_dir().join(format!("paradex-output-test-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("out.ndjson");
        let result = write_output(&path, |writer| {
            writer.write_all(b"partial result")?;
            Err("simulated replay failure".into())
        });
        assert!(result.is_err());
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);

        fs::write(&path, b"existing output").unwrap();
        assert!(
            write_output(&path, |writer| {
                writer.write_all(b"new result")?;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(fs::read(&path).unwrap(), b"existing output");
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn distribution_uses_nearest_rank() {
        let stats = Distribution::of((1..=1000).rev().collect());
        assert_eq!(stats.p50_ns, 500);
        assert_eq!(stats.p95_ns, 950);
        assert_eq!(stats.p99_ns, 990);
        assert_eq!(stats.p999_ns, 999);
        assert_eq!(stats.max_ns, 1000);
    }

    fn assert_reference_value(
        expected: &serde_json::Value,
        actual: &serde_json::Value,
        path: &str,
    ) {
        use serde_json::Value;
        match (expected, actual) {
            (Value::Object(left), Value::Object(right)) => {
                assert_eq!(left.len(), right.len(), "object length: {path}");
                for (key, value) in left {
                    let actual = right
                        .get(key)
                        .unwrap_or_else(|| panic!("missing {path}.{key}"));
                    if key != "config_version" {
                        assert_reference_value(value, actual, &format!("{path}.{key}"));
                    }
                }
            }
            (Value::Array(left), Value::Array(right)) => {
                assert_eq!(left.len(), right.len(), "array length: {path}");
                for (index, (left, right)) in left.iter().zip(right).enumerate() {
                    assert_reference_value(left, right, &format!("{path}[{index}]"));
                }
            }
            (Value::Number(left), Value::Number(right)) => {
                if (left.is_u64() || left.is_i64()) && !path.contains(".config.") {
                    assert_eq!(left, right, "integer field: {path}");
                } else {
                    let left = left.as_f64().unwrap();
                    let right = right.as_f64().unwrap();
                    let tolerance = 1e-9_f64.max(1e-10 * left.abs().max(right.abs()));
                    assert!(
                        right.is_finite() && (left - right).abs() <= tolerance,
                        "derived numeric field {path}: {left} != {right}"
                    );
                }
            }
            _ => assert_eq!(expected, actual, "discrete state: {path}"),
        }
    }

    #[test]
    fn frozen_python_prefixes_match_the_rust_application_without_a_python_runtime() {
        use serde_json::Value;
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures/v1");
        let manifest: Value = read_json(&fixtures.join("manifest.json")).unwrap();
        assert_eq!(manifest["synthetic_test_only"], true);
        let prefix = format!("{}/rust-", hedger_core::VERSION);
        let mut checked = 0;
        for case in manifest["cases"].as_array().unwrap() {
            let directory = fixtures.join(case["name"].as_str().unwrap());
            for (name, expected) in case["sha256"].as_object().unwrap() {
                let bytes = fs::read(directory.join(name)).unwrap();
                assert_eq!(
                    format!("{:x}", Sha256::digest(bytes)),
                    expected.as_str().unwrap(),
                    "frozen input changed: {}",
                    directory.join(name).display()
                );
            }
            let capture = Capture::open(&directory.join("capture")).unwrap();
            let config: Config = read_json(&directory.join("config.json")).unwrap();
            let checkpoints = read_checkpoints(
                Some(&directory.join("checkpoints.json")),
                capture.durable_records,
            )
            .unwrap();
            let mut output = Vec::new();
            replay(
                &capture,
                Engine::new(config).unwrap(),
                &checkpoints,
                &mut output,
            )
            .unwrap();
            let actual: Vec<Value> = String::from_utf8(output)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            let expected: Vec<Value> = fs::read_to_string(directory.join("expected.ndjson"))
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(expected.len(), actual.len());
            for (expected, actual) in expected.iter().zip(&actual) {
                assert_reference_value(expected, actual, case["name"].as_str().unwrap());
                let version = actual["snapshot"]["config_version"].as_str().unwrap();
                let digest = version
                    .strip_prefix(&prefix)
                    .expect("Rust config fingerprint prefix");
                assert!(digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
                for source in actual["snapshot"]["sources"].as_object().unwrap().values() {
                    for encounter in source["encounters"].as_array().unwrap() {
                        assert_eq!(encounter["config_version"].as_str(), Some(version));
                    }
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 159);
    }
}
