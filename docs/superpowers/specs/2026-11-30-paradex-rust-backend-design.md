# Rust multi-venue backend migration design

Created 2026-11-30. Updated 2026-12-08, America/Los_Angeles.

Current priority: **trader-led hedge assistance; autonomous strategy entries are
deferred**. Reuse the Rust state, journals, replay, risk and execution foundations
for a future strategy producer, with an entry permission separate from hedge
management. No working entry switch or model-driven orders are requested now.
The next increment is asynchronous AI hedge advice in shadow mode; models are
not connected to the Rust trading path yet. See the
[current authority contract](2026-12-07-adaptive-hedge-controller-draft.md#current-priority-and-deferred-entries--2026-12-08).
The user reports the four controlled cover checks passed. This does not complete
M2–M5, accept Phase 1 or remove automated-execution evidence gates.

Status: **M0–M1 implemented and committed as `9d432aa`. M2 public capture is
in progress. M3–M5 incomplete; portfolio and provisional policy foundations added
on 2026-12-07. Adaptive model discussion precedes further strategy/execution work.** User acceptance remains separate from
implementation status. The architecture below describes the target backend.

## Historical implementation position on 2026-12-07

| Milestone | Current implementation | Remaining work |
| --- | --- | --- |
| M0 | Pinned toolchain, locked workspace, typed event boundary, frozen Python reference cases and baseline profiles | Maintain provenance as the reference changes |
| M1 | Offline capture reader, OR, speed, acceptance, source lifecycle and basis measurements, replay CLI and benchmarks | Preserve parity during integration |
| M2 | Public Binance/Paradex adapters, bounded merger, shared live OR/speed/acceptance/basis engine, independent journal worker, exact-unit books, snapshot alignment evidence and automatic reseeding, shared top-of-book projection, optional Thalex testnet ticker | Reconnect validation under live load and Paradex 120-second baseline coverage |
| M3 | Bounded portfolio/fill ledger; read-only Thalex account CLI; account-wide trade history; two manual call buys verified; native delta plus explicitly modeled Greeks match UI exposure | Validate a short episode and certified fill continuity/costs; add Paradex private adapter |
| M4 | First-profit observer joined to account/Greek risk diagnostics; synthetic release replay and 258 workspace tests; no orders | Operator limits, real post-exit margin proof, full adaptive rules and execution simulation |
| M5 | Pending | Execution adapter, browser API/report replacement and deployment validation |

`shadow-public` merges the four existing sources into one measurement owner
using the same engine as offline `replay`. `--with-books` enables live Binance
book alignment. `capture-public` remains the focused single-source entry point,
including a separate Paradex delta socket. The shared capture and replay expose
fresh exact-unit top of book for the Binance feeds and Paradex replacement
snapshots. Optional Thalex testnet BTC perpetual ticker observations enter the
same journal with their own source identity and appear in the shared book view.
They are excluded from the production OR, speed and basis calculations.

```mermaid
flowchart LR
    WS["Public WebSocket adapters"] --> DEC["Decode and per-feed book update"]
    REST["Binance metadata and depth snapshot"] --> DEC
    DEC --> Q["Bounded event and wire-byte queue"]
    Q --> LIVE["Shared live measurement owner"]
    LIVE --> JOURNAL["Independent journal worker"]
    LIVE --> OUT["OR, speed, acceptance and basis snapshots"]
    JOURNAL --> TAPE["Closed capture"]
    TAPE --> REPLAY["Offline Rust measurement core"]
    REPLAY --> OUT
```

Recorded release observations include concurrent 20-second BTCUSDT Spot and
USD-M captures with synchronized books and zero gaps. Python reconstructed
all 354 depth projections from their archived raw payloads. Earlier debug
captures recorded queue overflows. These observations cover short runs.
See the [M0–M1 evidence](../reports/2026-11-30-paradex-rust-m0-m1-validation.md)
and [M2 capture evidence](../reports/2026-11-30-paradex-rust-m2-protocol-slice.md).
The [2026-12-01 code review](../reports/2026-12-01-paradex-rust-migration-review.md)
records corrected journal, transport and snapshot-coverage bugs. New captures
emit the alignment evidence required by Python reconstruction and automatically
reseed exhausted depth coverage. The [shared live validation](../reports/2026-12-02-shared-public-shadow.md)
records the merged-source implementation and its live/replay checks.

## Approved scope and current evidence

On 2026-12-02 the user clarified the venue scope with "use both" and
"we are multi venue", while asking to continue the current implementation
and add Thalex ingestion afterward. The first Thalex adapter consumes the public
testnet BTC perpetual ticker. Thalex depth, options and account data require
their own subscriptions and validation.

The measurement, portfolio and risk domain belongs to the shared core. Venue
adapters own authentication, native instrument identifiers, subscription formats,
margin semantics and order translation. Each future account event and execution
intent must identify its venue and account. A new venue uses the shared state,
policy and replay pipeline. Native fields and unavailable data retain their
provenance so risk calculations can distinguish venue-specific semantics.

The user selected: "Entire new Paradex backend in Rust; keep the browser UI
(Recommended)". Rust will own capture, normalization, market state, portfolio
state, measurement, hedge policy, risk enforcement, execution, replay, reports
and the API serving the existing browser interface.

### Single authoritative runtime and NiceGUI deprecation

On 2026-12-07 the user required a single source of truth and explicitly asked
to mark NiceGUI deprecated for future trimming. The project's NiceGUI app and
desktop launcher are now **DEPRECATED**. The replacement is one shared Rust
backend with one browser UI; the current browser cutover remains unfinished.
This is a project decision, not upstream-library lifecycle guidance.

- The venue supplies authoritative executions, positions, balances and native
  margin facts, scoped by venue/account/instrument.
- The Rust domain reconciles those facts into one application state and owns
  measurements, calculated Greeks, hedge episodes, proposals and risk decisions.
  The same core functions serve live observations and offline replay.
- The immutable event journal preserves evidence and provenance. Read models and
  UI caches are derived and rebuildable, not independent financial truth.
- The browser renders backend values and sends commands to that backend. It
  must not recalculate financial state or implement a second hedge/risk engine.
- Credentials and effective runtime configuration are resolved and validated
  backend-side. Environment/config input files may be separate; the UI consumes
  one sanitized effective configuration and cannot maintain competing defaults.
- Legacy Python/NiceGUI stays outside the new runtime. Frozen Python references
  and replay compatibility can remain during migration, without silently serving
  as the live bot or a fallback in the new launch path.

The [deprecation/removal inventory](../../../src/gui/DEPRECATED_NICEGUI.md)
identifies entry points and modules to trim after replacement and dependency
checks. It explicitly preserves browser replay assets, user data and reference
fixtures. The existing legacy launcher still functions and is marked deprecated;
no duplicate Rust/NiceGUI live dashboard or second policy implementation is to
be introduced as a migration shortcut. No trading activation follows from this
deprecation decision.

The first read-only dashboard slice (2026-12-07) uses `run-bot.sh` to launch
`paradex-hedger serve`, embedding `src/gui/live_web/` without a Python process.
One Rust projection owns account/position/Greek presentation and bounded recent
activity. Full Thalex testnet snapshots and a separate authenticated trade/order
subscription retain independent connection state. The initial HTTP interface was
GET-only, loopback-only, with exact Host/Origin checks and no trading controls. Browser
polls consume a schema version, per-process instance ID and monotonic revision;
financial calculations remain backend-side. See [runtime instructions](../../../rust/README.md)
and [validation evidence](../reports/2026-12-07-live-dashboard.md).

The subsequent observed-episode slice adds a bounded private event journal,
restart replay, FIFO short accounting, and durable publication acknowledgments.
It preserves recorded drawdown through additions and partial closes while
suspending valuation after gaps; it does not certify unknown trades or offline
P&L. See [observed ledger validation](../reports/2026-12-07-live-hedge-ledger.md).
Certified fill continuity, episode costs/funding, operator limits and projected
post-trade margin remain unresolved. Connected private subscriptions do not satisfy
those requirements. That observed-ledger slice introduced no order endpoint or
implicit live-trading authorization.

On 2026-12-08 the user authorized cost-aware observed shadow exits and then an
explicit one-shot Thalex testnet execution test. The separate
`testnet-cover-once` command can buy 0.01 BTC reduce-only against an existing
manual short; it cannot create entries, trade options, override its venue/size,
or arm automatic advisor execution. See [validation](../reports/2026-12-08-shadow-exits-and-testnet-cover.md).
The browser subsequently gained explicit manual testnet cover commands, sharing
the fixed one-shot checks. Automatic trading and autonomous entries remain off;
production/numbered-phase gates remain intact.

The user buys options manually. Future automatic hedge execution remains scoped
to separately authorized venue/account/perpetual routes. The current executable
manual cover route is Thalex testnet only. The legacy Hyperliquid/Thalex application remains a
separate legacy system; migrating its unrelated features is outside this scope.
Existing numbered roadmap acceptance gates remain in force. Migration milestones
below are foundations, not acceptance or activation of later roadmap phases.

At the design baseline the repository had no Cargo workspace and neither `cargo`
nor `rustc` was available on PATH. M0 now supplies `rust/` and an ignored local
toolchain; [build instructions](../../../rust/README.md) describe its use.
The baseline checks passed 284 selected Python
capture/replay/research tests and six browser tests. Several reconstruction,
scheduled capture and portfolio additions exist as uncommitted local work.
Preserve that work and identify its exact revision in reference fixtures.

M0–M1 release benchmarks measure the Rust typed measurement core and archive
processing separately. The Python reference includes normalization. Their
timing scopes differ. Live event-to-order latency remains unmeasured, and the
350 ms budget still requires validation once the execution path exists.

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
