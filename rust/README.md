# Paradex Rust backend: M0–M1 and M2 in progress

This workspace implements offline measurement and the first read-only public
feed capture slice of the Rust migration, plus a shadow-only short-hedge profit
observer. Explicit account commands can load Thalex testnet credentials for
read-only access; the executable cannot submit orders and has no Python FFI or
LLM dependency. The existing browser UI and running Python collectors are
unchanged.

## Architecture

```text
public WebSocket -> bounded decoder -> durable capture journal
                                       |
                                       v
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

## Review the first hedge profit candidate

The `profit-replay` command evaluates normalized short-episode account evidence,
not a public market capture. It is an offline observer; it cannot execute orders.

```bash
rust/target/release/paradex-hedger profit-replay \
  --config rust/fixtures/profit-assist/v1/config.json \
  --input rust/fixtures/profit-assist/v1/observations.ndjson \
  --output /tmp/hedge-profit-shadow.ndjson
```

The [synthetic fixture](fixtures/profit-assist/v1/README.md) has an earlier hedge
loss of 45 USD, followed by profit recovering to 45 USD after assumed close costs.
That fresh monetary crossing produces one 0.01 BTC reduce-only buy candidate.
The first cut proposes at most once per short episode; additions and partial
closes retain the episode until confirmed flat. Both manual and bot activity
must be included in the supplied ledger. Manual intervention requires a new
crossing on fresh evidence; an already-met target is not reused.

The config has no trading defaults. Fixture account names, lot rules and close
costs are invented test inputs, not live metadata. Complete history from verified
flat is required; startup during a short episode cannot establish its true prior
loss. No negative PnL history means the loss-based target is unavailable.

Inputs are bounded to 64 MiB, 200,000 rows and 128 KiB per row. Each row contains
`now_ns` and an `observation` with a scoped account, contiguous provenance,
position, episode PnL components and freshness/history evidence. Reports are
published atomically to a new path with Unix owner-only permissions. All output
rows are labeled `shadow_only` and retain the original normalized observation,
separate realized/unrealized amounts, the available target and observer result.
Stale or discontinuous evidence produces an error row without a proposal;
processing can recover after a subsequent verified flat baseline. Malformed
JSON, scope mismatches and input limits abort without publishing a partial report.
Actual account-ledger integration, Greek/risk
checks, durable order handling and venue execution remain unfinished.

## Read-only account and fill integration

Credentials are loaded only by explicit private-account commands, using process
values and an optional literal dotenv file. Production Thalex access is rejected.
Keys, tokens and private positions are not printed. New account output files
are created with Unix mode 0600.

```bash
rust/target/release/paradex-hedger account-credentials \
  --venue thalex-testnet --env-file .env

rust/target/release/paradex-hedger account-snapshot \
  --venue thalex-testnet --env-file .env --output /tmp/account-snapshot.json

rust/target/release/paradex-hedger account-watch \
  --venue thalex-testnet --env-file .env --seconds 30 \
  --max-updates 10 --output /tmp/account-watch.ndjson
```

The watch retains explicit reconnect breaks, native account fields, open orders,
bounded account-wide option/perp trade history, a separate BTC perpetual history,
daily-settlement history, instrument metadata,
book/ticker observations and per-option Greek timing. Receipts use one monotonic
clock across reconnects; publication age is checked against separate wall-clock
evidence. Snapshots and polling are read-only reconciliation tools, not a
validated 350 ms private execution feed.

The live ticker currently supplies delta and pricing inputs, without gamma,
vega or theta. The adapter retains venue delta and can fill missing sensitivities
from an explicitly labeled zero-discount Black–76 forward model using the
expiry contract, ticker forward, IV and mark timestamp. It uses a 365.25-day year,
vega per volatility point and theta per calendar day. Native/model delta must
agree within 1e-4; missing/stale inputs or a convention mismatch leave the
sensitivities unavailable. `option_greek_evidence` retains the raw public inputs
and field provenance. Watch rows also show aggregate BTC cash delta and cash
gamma (`gamma * index^2 * 0.01`) without rounding away small gamma values.

### Current launch and GUI status

Run the Rust read-only observer from the repository root:

```bash
rust/target/release/paradex-hedger account-watch \
  --venue thalex-testnet --env-file .env --seconds 60 \
  --output "/tmp/thalex-watch-$(date +%s).ndjson"
```

This records account observations, fills and Greek diagnostics. It cannot place
profit-taking orders. The new Rust backend is not yet wired to live browser
controls. `./run-desktop.sh` launches the legacy Python/NiceGUI application;
its Start action does not launch this Rust observer. Browser replay remains
available separately, with its existing Python replay API.

Optional `--profit-config FILE` and `--risk-limits FILE` on `account-watch` run
the shared shadow pipeline. Config scope must match the authenticated account.
Paginated trade-history exhaustion is not proof of a current fill watermark.
This path therefore reports incomplete fills and unavailable episode funding
or close costs rather than inventing profit eligibility. It cannot yet produce
live-eligible profit proposals from polling alone. Watch output is bounded to
128 MiB and is published only when the bounded run completes successfully.

For certified normalized account/fill evidence, use:

```bash
rust/target/release/paradex-hedger account-profit-replay \
  --profit-config rust/fixtures/profit-assist/v2/config.json \
  --risk-limits rust/fixtures/profit-assist/v2/risk-limits.json \
  --input rust/fixtures/profit-assist/v2/account-ledger.ndjson \
  --output /tmp/account-profit-shadow.ndjson
```

The shared FIFO ledger derives realized and unrealized hedge PnL from exact
fills, deduplicates partial fills and preserves manual/unknown/bot attribution.
Unknown origin is not attributed to this bot. Missing fees/funding, inconsistent
inventory or lost continuity withhold complete profit evidence. A close followed
by a new short between account observations requires explicit episode-boundary
replay; the ledger withholds eligibility instead of merging their loss histories.

The exit-risk assessment computes post-buyback net delta, local gamma stress
and margin diagnostics. Operator limits have no defaults. It requires fresh,
candidate-specific post-exit margin evidence; current margin or a hypothetical
inserted-order requirement cannot replace that proof. The synthetic fixture has
no such projection, so its risk assessment remains unavailable. These are shadow
diagnostics, not order authorizations. Paradex private-account ingestion remains
a separate adapter task; both venues use the same core ledger and risk logic.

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

Inspect one recorded public WebSocket frame directly with:

```bash
rust/target/debug/paradex-hedger decode-frame \
  --source paradex --input /tmp/paradex-frame.sbe --format binary
```

Binance combined-stream frames use `--format text` (the default) and one of
`binance_spot`, `binance_perp_book`, or `binance_perp_market`. The command reads
at most 2 MiB and prints a decoded observation. The caller must attach receipt
time, session identity and frame ordinal before normalization. The core also
provides a bounded Binance spot/USD-M depth book using exact tick and lot units;
its caller must install a REST snapshot and bridge buffered diffs before the
book is available.

Capture one live public feed into a new directory:

```bash
rust/target/debug/paradex-hedger capture-public \
  --source paradex_deltas --market BTC-USD-PERP --seconds 60 \
  --output data/market_capture/rust-deltas-example
```

Supported sources are `binance_spot`, `binance_perp_book`,
`binance_perp_market`, `paradex` and `paradex_deltas`. Paradex's snapshot
feed and delta feed run on separate sockets because the venue rejects both
book channels on one SBE session. The journal preserves raw wire frames,
decoded payloads, independent exchange clocks, local receipt clocks,
connection identity, ordinals and explicit gaps. It closes only after at least
one market frame; a gap-only run is marked failed. A dedicated worker batches
records into the existing closed-capture format. The transport bounds queued
wire bytes to 4 MiB and queued events to 4,096 per source, retaining a slot for
an explicit gap if either limit is exceeded. The delta source also prints a
read-only exact-mantissa book projection. Public captures use no credentials.

Add `--with-book` to a `binance_spot` or `binance_perp_book` capture to
reconstruct depth. The CLI loads the market's exact price tick and quantity lot
from exchange metadata and includes both in the manifest. It starts buffering
diffs before requesting a 1,000-level REST snapshot. The journal retains the
snapshot body, session, and receipt time alongside the WebSocket frames. The
`binance_book` field records sequence and best bid/ask in integer ticks and lots
when the updates support a two-sided book. Reconnects discard the previous
session's book and stop any in-flight snapshot request. If the final event has
no synchronized book, the CLI keeps the public archive and exits with an error.

Run the four existing sources through the shared measurement engine with:

```bash
rust/target/release/paradex-hedger shadow-public \
  --seconds 60 --output data/market_capture/shared-shadow-example --with-books
```

The merger preserves original source receipts and assigns shared availability
time and capture sequence at measurement entry. A separate worker writes the
journal. `shadow.json` contains the final measurement prefix and the shared
top-of-book view for Paradex's 15-level replacements and, with `--with-books`,
both sequenced Binance depth feeds. A gap or new connection clears that source's
book. Duplicate sequences cannot refresh the three-second receipt-age limit.
The `book_units` manifest field identifies each source's market, units and feed
type. Paradex uses the SBE wire scale. Binance uses its instrument tick and lot
sizes. `replay` reconstructs the same view at each requested checkpoint for
archives carrying `book_units`. The command requires market observations from
every selected source. With books enabled, it checks both Binance views at the
final event. Partial data remains available in explicitly failed captures.
New Binance journals include Python-compatible `depth_alignment` evidence.
Depth coverage exhaustion triggers a replacement snapshot and preserves
independent quote and transaction measurements through depth-scoped metadata.

Add `--with-thalex-testnet` to include the public `BTC-PERPETUAL` ticker in the
same capture and replay. The archive labels it `thalex_testnet` and retains
both the original ticker and its local receipt. Its book view contains displayed
top-of-book prices and sizes. Its sequence is the local frame ordinal. Thalex
testnet prices stay out of the production opening range, speed and basis.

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

The five-minute recovery/soak validation and its remaining warmup findings are
recorded in the [M2 validation report](../docs/superpowers/reports/2026-12-02-m2-recovery-and-soak.md).
Use `scripts/validate_public_shadow.py` to compare a closed capture's live
report with replay and inspect stale projections, delays and warmup readiness.
The loopback disconnect/recovery regression requires permission to bind a local
socket when running tests inside a restricted sandbox.

Remaining M2 validation includes reconnect behavior under sustained live load
and 120-second measurement coverage on the Paradex feed. The shared projection
currently exposes top of book. Thalex testnet ingestion covers the public BTC
perpetual ticker. Full Thalex depth and options feeds are separate work.
M3 adds read-only private account synchronization and portfolio state. Reviewed
hedge policy, order lifecycle and execution come after those foundations. Browser
API replacement and Rust report generation are not included in M0–M1. The current
Python implementation remains the reference for capabilities not replaced yet.

See the [design](../docs/superpowers/specs/2026-11-30-paradex-rust-backend-design.md)
and [implementation plan](../docs/superpowers/plans/2026-11-30-paradex-rust-m0-m1.md).
