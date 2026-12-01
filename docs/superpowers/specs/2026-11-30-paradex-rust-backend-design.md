# Paradex Rust backend migration design

Date: 2026-11-30, America/Los_Angeles.

Status: architecture approved for execution; M0–M1 delivered for user review.
The full design remains a target. See the
[M0–M1 evidence](../reports/2026-11-30-paradex-rust-m0-m1-validation.md)
for the implemented boundary; M2–M5 remain future work.

## Approved scope and current evidence

The user selected: "Entire new Paradex backend in Rust; keep the browser UI
(Recommended)". Rust will own capture, normalization, market state, portfolio
state, measurement, hedge policy, risk enforcement, execution, replay, reports
and the API serving the existing browser interface.

The user buys options manually. Automated execution is limited to authorized
Paradex perpetual hedges. The current Hyperliquid/Thalex application remains a
separate legacy system; migrating its unrelated features is outside this scope.
Existing numbered roadmap acceptance gates remain in force. Migration milestones
below are foundations, not acceptance or activation of later roadmap phases.

At the design baseline the repository had no Cargo workspace and neither `cargo`
nor `rustc` was available on PATH. M0 now supplies `rust/` and an ignored local
toolchain; [build instructions](../../../rust/README.md) describe its use.
The latest checks passed 284 selected Python
capture/replay/research tests and six browser tests. Several reconstruction,
scheduled capture and portfolio additions exist as uncommitted local work.
Preserve that work and identify its exact revision in reference fixtures.

The current benchmark measures Python replay throughput and startup, not live
market-event-to-order latency. No measurement currently proves that Python
violates the requested 350 ms budget. Rust is the selected implementation
direction; latency improvement must be demonstrated by measurement.

## Deployment and code boundaries

Use one Cargo workspace under `rust/`, initially with two crates:

- `hedger-core`: typed events, books, ranges, speed/acceptance, portfolio state,
  risk and policy transitions, and replay simulation. It performs no network,
  filesystem, model or wall-clock calls.
- `paradex-hedger`: one deployed executable containing network adapters, runtime
  scheduling, capture/journal persistence, the browser API, report commands and
  mode selection. Use Tokio for asynchronous I/O. Isolate blocking persistence
  and report computation from network tasks and the state processor.

Modules provide separation inside these crates. Separate services, a message
broker, a Python extension layer and unsafe optimization are not initial
requirements. Pin and test the toolchain and dependency lockfile when creating
the workspace. Introduce dependencies only for the milestone being implemented.

```mermaid
flowchart TD
    PUBLIC["Binance and Paradex public feeds"] --> INPUT["Rust adapters and bounded event queues"]
    PRIVATE["Paradex account snapshots and private updates"] --> INPUT
    REPLAY["Recorded events and injected clock"] --> INPUT
    INPUT --> CORE["Shared Rust core: one state owner per run"]
    CORE --> STATE["Books, OR, speed, acceptance, portfolio and equity"]
    STATE --> POLICY["Deterministic hedge policy and hard risk checks"]
    POLICY --> INTENT["Bounded intents with identity, expiry and risk reservation"]
    INTENT --> EXEC["Paradex execution worker or replay simulator"]
    EXEC -->|"Acknowledgments, fills and reconciliation"| INPUT
    CORE --> VIEW["API snapshots and browser UI"]
    CORE --> STORAGE["Capture and journal workers"]
    ADVISER["Background model and headline scanner"] -->|"Validated advisory events with expiry"| INPUT
```

The live policy and replay policy use the same transition functions. Live mode
supplies real receipt times and venue events; replay supplies recorded receipt
availability and an injected clock. Execution and external I/O implementations
change by mode, not policy calculations.

## Event ordering and numeric contracts

- Preserve original receipt time, availability time, exchange event time, source
  identity, connection identity and sequence/provenance independently.
- Assign deterministic ingestion order. A late source event may correct a
  historical observation only after it becomes available; it cannot move a
  decision into the past.
- Replay cursor bounds include both time and original sequence. Same-time
  records after the bound stay unavailable, including continuation requests.
- Decode and normalize once into typed events. Generic JSON is a wire/archive
  representation, not the core's mutable state model.
- Validate prices and order quantities against instrument tick/lot metadata
  using exact scaled units. Derived speed and Greeks may use finite floating
  point values; their units and numerical comparison tolerances are explicit.
- Snapshot installation, contiguous deltas, deduplication, stale data and
  reconnect gaps remain separate events. An invalid book is unavailable until
  resynchronized. Recovered trade history remains explicitly ineligible for
  original receipt-latency claims.

Public feed tasks may run concurrently. The core owns mutable state exclusively
and applies events serially, avoiding shared mutable books and competing risk
writers. UI and report consumers receive projections, not mutable references.

## Preserved measurement and replay behavior

The first port preserves the existing measurement contract:

- Independent Binance spot/perpetual and Paradex streams; quote speed and
  transaction evidence remain distinct.
- Tijuana opening window 20:00 inclusive to 20:15 exclusive, independently of
  six-minute contextual candles. Preserve timezone and DST handling.
- T1 at midpoint plus/minus 0.33% of midpoint; subsequent targets spaced by
  twice the opening-range width. Targets can lie inside the opening range.
- Fixed one-second sampling with past-only history; 1/5/30/120-second speed,
  acceleration and percentile measurements.
- Encounter arrival, dwell, occupancy, reclaims, acceptance and rejection;
  exact deadline inclusion; after-deadline prints excluded from the encounter.
- Missing, stale, malformed and clock-mismatched observations retain explicit
  unavailable/incomplete states. A first invalid opening print must not be
  erased by later range initialization.
- Cursor-time features and user labels remain distinct from later outcome
  measurements. State polling and playback speed cannot train the estimator.
- Simulated fills require recorded executable liquidity and configured latency,
  fees and capacity. Preserve Binance reference versus Paradex execution prices.

The simple replay breakout baseline remains a separately named teaching policy.
It is not the user's full portfolio hedger. Existing acceptance thresholds are
provisional measurements; migration does not promote them into trading rules.

## Portfolio, policy and execution boundaries

The portfolio service starts with a venue snapshot and reconciles sequenced
private updates, reconnects and fills. Expose account equity, collateral, margin
requirements, positions, PnL, fees/funding and supported Greeks with provenance
and freshness. Read margin requirements from the account's actual Paradex
configuration. Do not infer that a Thalex margin percentage has the same meaning.

Missing portfolio fields or unsupported instruments produce incomplete exposure,
not zero exposure. Separate account positions from bot-owned orders and hedge
inventory; manual option purchases enter through account observations.

The intended hedge policy consumes level/speed context and portfolio/equity state.
It must distinguish protection, range scalping, hedge release, re-hedging and
emergency handling. Exact target-delta bands, equity protection rules, emergency
limits and margin ceilings require their own reviewed policy specification and
scenarios before activation. The migration foundation emits observations only.

Deterministic limits are authoritative. Model/headline workers provide structured,
versioned advisory events with timestamps and expiry. They cannot submit orders,
block protection processing or override hard limits. They operate asynchronously
outside the market-event-to-order computation path.

The eventual execution adapter supports only the approved perpetual markets and
market orders for the bot. A 0.01 BTC clip is the user's initial sizing intent;
actual allowed increments and capacity are checked against live venue metadata.
Larger adjustments require explicit inventory and outstanding-order accounting.
Uncertain submission outcomes enter reconciliation, not blind retries.

Use intent identifiers, risk reservations, intent expiry and a final freshness/
risk check before submission. A trade intent must be durably journaled before
being sent. The execution worker awaits that barrier without blocking the core;
the durability wait counts toward the deadline and can cause the intent to expire.
After restart, reconcile venue state before enabling new submissions.

## Bounded work and latency evidence

Record these stages independently using monotonic clocks:

1. Local frame receipt and decode completion.
2. Queue entry, core application and policy decision.
3. Risk approval, journal completion and order write completion.
4. Venue acknowledgment and fills when observed.

The requested 350 ms budget is the design ceiling for locally received evidence
through local order submission. An intent that exceeds its deadline is rejected
and reevaluated using current state. Network delivery, venue acknowledgment and
fills have separate measured durations; the process cannot guarantee their maxima.

Collect p50/p95/p99/p99.9, observed maximum, deadline misses, queue age, source/book
age, CPU and memory. Benchmark release builds with hardware, dataset hash, load,
configuration and build revision recorded. Compare against a measured Python
reference on the same inputs; replay throughput alone is not a trading latency
measurement. A 50 ms Binance lead remains a hypothesis requiring timestamped
feed and execution evidence.

All queues and retained histories are bounded. Critical feed/account overflow
invalidates affected state and requires resynchronization; it is never a silent
drop. UI snapshots may be coalesced. Journal failure prevents new submissions.
Offline report processing cannot occupy the core's execution thread.

## Compatibility and migration acceptance

Preserve the existing raw-capture schema and browser API contract during staged
replacement. Rebuild derived caches from immutable raw data rather than depending
on Python implementation-specific cache layouts. Schema or endpoint changes are
versioned and migrate clients explicitly. Existing archives are never overwritten.

The Python implementation remains a temporary behavioral reference and fallback
for unreplaced tools. Each accepted Rust replacement becomes the authoritative
implementation for that capability. Remove its runtime Python dependency at
cutover; do not maintain duplicate production policy engines indefinitely.

Use the following milestones, independently of numbered product-roadmap phases:

| Milestone | Deliverable | Required evidence before advancing |
| --- | --- | --- |
| M0 | Toolchain, immutable reference fixtures, baseline profiler and typed event contract | Identified reference revision, fixture hashes, current behavior and measured baseline; no asserted speedup |
| M1 | Rust offline reader and measurement core | Matching OR/feature/state results on frozen fixtures; exact cursor/deadline behavior; release benchmark |
| M2 | Public live capture, books, durable journal and shadow observations | Feed protocol tests; gap/reconnect/overflow/recovery checks; bounded queues; real public-feed observations |
| M3 | Read-only live portfolio, account risk state and archived portfolio replay | Snapshot/update/reconnect tests; reconciled account/Greek/PnL/margin evidence; no order permissions required |
| M4 | Reviewed hedge policy and execution simulation | Independently specified trading scenarios; risk/intent/restart tests; fees, funding, margin and inventory accounting |
| M5 | Paradex execution, API/report replacement and deployment cutover | Paper/testnet evidence, latency/soak results, browser contract tests and operator-reviewed activation criteria |

Production order activation remains a separate explicit user action. Completing a
migration milestone does not mark a product-roadmap phase accepted.

For M1, compare discrete states, sequences, timestamps and exact monetary/order
units exactly. Compare finite derived floating values with absolute tolerance
1e-9 and relative tolerance 1e-10, recording units and boundary-sensitive cases
in fixture metadata. A changed trading-state transition always fails parity,
even if the underlying numeric difference falls within tolerance.

The first implementation slice is M0 followed by M1. It creates an offline Rust
executable that reads existing capture fixtures and emits comparable measurements.
It does not request credentials, transmit orders, replace the running recorder,
modify existing local features or unlock later roadmap packages.

## Alternatives considered

Rust only for execution while retaining Python core/research would reduce the
initial port, but leaves two backend implementations and additional contracts
to maintain. The user selected migration of the complete new Paradex backend.

A rewrite of the entire legacy application adds unrelated exchange, model and
UI work. Keeping the browser UI and limiting the backend scope preserves useful
work and makes behavior comparisons reviewable.

## References

- [Current measurement contract](../../speed_acceptance.md)
- [Existing capture contract](../../market_data_capture.md)
- [Current replay workflow](../../paradex_replay.md)
- [Product roadmap status](../../roadmap/STATUS.md)
- [Tokio runtime and blocking work](https://docs.rs/tokio/latest/tokio/)
- [Rust performance and memory model overview](https://rust-lang.org/)
