# Paradex Rust backend: M0–M1

This workspace implements the offline measurement slice of the Rust migration.
It has no credentials, live exchange connection, order submission, Python FFI or
LLM dependency. The existing browser UI and running Python collectors are unchanged.

## Architecture

```text
closed capture NDJSON
        |
        v
paradex-hedger: bounded reader -> JSON normalization -> typed Event
                                                        |
                                                        v
hedger-core: owned source state -> range / streams / encounters -> Snapshot
                                                        |
                                                        v
paradex-hedger: checkpoints / JSON export / benchmark presentation
```

`hedger-core` performs no filesystem, network or clock calls. It implements
independent source measurements, fixed-grid speed and percentiles, opening ranges,
acceptance/rejection encounters, staleness, gaps, deduplication and quote basis.
The application crate owns archive validation, normalization, monotonic timing
and atomic output publication. Rust tests are inline beneath the implementation
in each behavior-bearing source file. Missing public API docs fail library builds.

Prices and quantities in this measurement slice use validated finite binary64,
matching the Python measurement engine. Exact wire-decimal trade identities are
retained for deduplication. Exact tick/lot order quantities belong to the future
execution adapter; this executable cannot submit orders.

## Build and test

Rust 1.100.1 is pinned in `rust-toolchain.toml`; dependencies are locked. With a
normal rustup installation, run from the repository root:

```bash
cd rust
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all --check
cargo build --release --locked
cd ..
```

This workspace also has a non-root development installation under the ignored
`rust/.toolchain/` directory. From the repository root, enable it with:

```bash
export CARGO_HOME="$PWD/rust/.toolchain/cargo"
export RUSTUP_HOME="$PWD/rust/.toolchain/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
```

That compiler/cache directory is not part of a commit or runtime deployment.
The release executable is under
`rust/target/release/paradex-hedger`.

## Run replay

```bash
rust/target/release/paradex-hedger replay \
  --capture rust/fixtures/v1/complete-range-and-encounters/capture \
  --config rust/fixtures/v1/complete-range-and-encounters/config.json \
  --checkpoints rust/fixtures/v1/complete-range-and-encounters/checkpoints.json \
  --output /tmp/paradex-measurements.ndjson
```

The output file must not exist or be inside the source capture. Records are
validated before a completed output is published. Without `--checkpoints`, the
CLI writes the final snapshot. A checkpoint array contains objects such as:

```json
[{"sequence": 4}, {"sequence": 4, "now_ns": 103000000000}]
```

Sequence restricts observed records. Optional `now_ns` projects an elapsed quiet
interval without applying another event or training the committed estimator.
A projection cannot precede the observed prefix. Repeated polls do not mutate it.

Only healthy closed captures or frozen checkpoints are accepted. Reader limits:

- JSON metadata/checkpoint input: 2 MiB per file.
- Archived NDJSON row: 8 MiB, including duplicated raw and decoded data.
- Benchmark preload: at most 200,000 records and 64 MiB per capture.
- Benchmark event timing samples: at most 5,000,000 across iterations.

Captures created with larger custom Python writer limits require a corresponding
reviewed reader-limit change. Invalid timestamps, discontinuous capture sequences,
truncated rows and inconsistent durable totals fail explicitly. Optional malformed
source clocks follow measurement invalidation rules rather than becoming valid
fallback timestamps. Signed session boundaries support openings before epoch zero
while receipt and source input clocks remain nonnegative.

## Parity and benchmark evidence

The checked-in `fixtures/v1` bundle is synthetic test data, not trading history.
The full 159-checkpoint fixture comparison also runs inside `cargo test`, using
the frozen expected outputs without requiring Python.
Its manifest identifies the Python revision, exact dirty-source hashes, fixture
hashes and numeric tolerances. It covers normal and faulty streams, full Tijuana
opening-range behavior, acceptance/rejection, exact/expired deadlines, large
nanosecond clocks, native Paradex prices, epoch boundaries and rotated segments.
Do not overwrite a released fixture bundle to hide a regression.

Run the validation helper from the repository root:

```bash
venv/bin/python scripts/validate_rust_measurements.py self-test
venv/bin/python scripts/validate_rust_measurements.py check \
  --fixtures rust/fixtures/v1 \
  --binary rust/target/release/paradex-hedger \
  --output data/research/rust-m0-m1-validation \
  --iterations 100
```

The output directory must be new. The helper compares every requested snapshot,
then profiles the Python reference and invokes the Rust benchmark on the same
record counts. It checks discrete state/timestamps exactly, finite derived floats
with absolute tolerance 1e-9 and relative tolerance 1e-10, and implementation
configuration fingerprints separately, including each encounter's fingerprint.

```bash
rust/target/release/paradex-hedger bench \
  --capture rust/fixtures/v1/grid-and-basis/capture \
  --iterations 100 --output /tmp/paradex-grid-benchmark.json
```

Benchmark output separates archive I/O/JSON normalization/raw-record SHA-256,
core observation, snapshot projection and serialization. It includes sample
counts, p50/p95/p99/p99.9/max, capture counts and raw-record/manifest fingerprints.
Python `observe` includes normalization; the Rust typed-event kernel excludes
it. The report does not label their ratio as an apples-to-apples speedup.
These synthetic offline measurements do not establish live event-to-order
latency, venue acknowledgment latency, profitable hedging or a Binance lead.

## Remaining migration work

M2 adds public WebSocket/SBE ingestion, book reconstruction and capture workers.
M3 adds read-only private account synchronization and portfolio state. Reviewed
hedge policy, order lifecycle and execution come after those foundations. Browser
API replacement and Rust report generation are not included in M0–M1. The current
Python implementation remains the reference for capabilities not replaced yet.

See the [design](../docs/superpowers/specs/2026-11-30-paradex-rust-backend-design.md)
and [implementation plan](../docs/superpowers/plans/2026-11-30-paradex-rust-m0-m1.md).
