# Paradex Rust M0–M1 Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development. The user has selected cheaper coding agents and inline tests below the production code.

**Goal:** Ship a working offline Rust measurement executable with capture provenance, Python parity evidence and release-build benchmarks.

**Architecture:** A pure `hedger-core` crate owns measurement state. The `paradex-hedger` CLI crate owns filesystem/JSON capture adapters and presentation. Inject event clocks; core code never reads the clock, filesystem or network.

**Tech Stack:** Rust stable, Cargo workspace, serde/serde_json, chrono/chrono-tz, sha2, thiserror. Pin the installed toolchain and lock dependencies after successful verification.

**Spec:** `docs/superpowers/specs/2026-11-30-paradex-rust-backend-design.md`.

## Global constraints

- Scope approval and the execution request authorize M0–M1, not live trading.
- Stay on the current branch; preserve all existing uncommitted work. Roadmap instructions override the skill's default worktree/commit conventions.
- No commits, pushes, credentials, private API requests or production cutover in this task.
- Rust tests live in `#[cfg(test)] mod tests` below their real implementation file.
- Use the current Python measurement implementation as a reference, recording file hashes because its source is not fully committed.
- Exact discrete parity; finite floating parity uses absolute tolerance 1e-9 and relative tolerance 1e-10. Configuration fingerprints identify each implementation and are compared separately from behavior.
- Bound capture line sizes and retained histories. Reject unhealthy/open captures and broken durable prefixes.

## Interfaces

The root owns workspace manifests, `config.rs`, `event.rs`, `engine.rs`, `lib.rs`, fixture/profiling scripts and integration. Independent agents own only their assigned files.

```rust
pub const NS: u64 = 1_000_000_000;
pub const HORIZONS: [usize; 4] = [1, 5, 30, 120];
pub struct Engine { /* owned measurement state */ }
impl Engine {
    pub fn new(config: Config) -> Result<Self, CoreError>;
    pub fn observe(&mut self, event: Event) -> Result<(), CoreError>;
    pub fn snapshot(&self, now: Option<u64>) -> Result<Snapshot, CoreError>;
}
```

`Event` contains optional known source, original receipt/availability/wall times,
sequence, session, market, channel and frame ordinal. Its typed `Payload`
distinguishes quotes, trades, invalid observations, lifecycle breaks, recovered
history, non-price-forming trades and ignored records. Domain types have no JSON
payload maps. Serialization is permitted for snapshots/configuration.

## Task 1: Fixed-grid stream measurement

Files: `rust/hedger-core/src/stream.rs`, inline tests.

- [x] Write failing tests for fixed-grid speed, historical percentile warmup, bounded history, staleness and non-training snapshot projection.
- [x] Port `_Baseline` and `_Stream`, preserving one-second grids and strict snapshot-time semantics.
- [x] Expose `Stream::{new,advance,put,clear,invalidate,view}` and serializable `HorizonView`/`StreamView`.
- [x] Validate with `cargo test -p hedger-core stream --locked`; review spec and code quality before integration.

## Task 2: Session range and encounter state

Files: `rust/hedger-core/src/range.rs`, `encounter.rs`, inline tests.

- [x] Write failing tests for Tijuana summer/winter windows, exact range cutoff, incomplete coverage, target formulas and encounter deadlines.
- [x] Port `_Range` with explicit event time, receipt-gap evidence and non-clearing failure state.
- [x] Port `_Encounter` with typed rows, exact deadline inclusion, occupancy, flow, acceptance and rejection.
- [x] Validate with `cargo test -p hedger-core --locked`; review spec and code quality.

## Task 3: Capture adapter and offline CLI

Files: `rust/paradex-hedger/src/{main,capture,normalize}.rs`, inline tests.

- [x] Test healthy/closed metadata, contiguous capture sequences, durable byte/record totals, truncated/oversized records and read failures.
- [x] Normalize the existing capture schema into `Event`; preserve invalid trade/quote events rather than silently inventing prices.
- [x] Implement `replay --capture DIR --config FILE --checkpoints FILE --output FILE` and `bench --capture DIR --config FILE --iterations N --output FILE`.
- [x] Stream captures without loading the tape into memory. Checkpoints restrict output to already-observed prefixes.
- [x] Validate CLI failures and output with inline tests and a real frozen fixture; review spec and code quality.

## Task 4: Shared core, fixtures, profiling and integration

Files: core config/events/engine, `scripts/validate_rust_measurements.py`, `rust/README.md`, fixtures and evidence under `rust/fixtures/` and `docs/superpowers/reports/`.

- [x] Establish toolchain, minimal workspace manifests and locked dependencies.
- [x] Port source lifecycle, deduplication, malformed/late/clock-mismatched observations, independent sources and basis measurements into `Engine`.
- [x] Generate deterministic capture fixtures from the existing measurement scenarios, with snapshots at explicitly named capture-sequence checkpoints and source hashes.
- [x] Execute both engines against the same frozen inputs. Compare nested behavioral state, including encounter transitions and missing-data reasons; do not loosen tolerances to hide defects.
- [x] Profile the Python measurement kernel and Rust release kernel separately from capture parsing and snapshot serialization; record scope, hardware, samples and build identity.
- [x] Run `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked`, parity validation and relevant existing Python tests.
- [x] Run independent final spec/code review; fix verified findings and repeat only affected checks.
- [x] Record delivered scope and exact gaps. M1 is complete only if required measurement parity passes; any remaining behavior stays explicitly unported.

## Preflight interface review

| Pair | Shared contract | Resolution |
| --- | --- | --- |
| 1 / 2 | Encounter arrival horizons | Both use `stream::HorizonView`; range code does not import stream internals. |
| 1 / 4 | Config and stream fields | Root defines config first; stream exposes price/receipt/freshness fields needed by source reconciliation. |
| 2 / 4 | Range and encounter rows | Root supplies event order; range owns window logic; encounter owns per-arrival updates. |
| 3 / 4 | Event and snapshot types | Adapter constructs typed events; CLI consumes only public `Engine` methods. |
| 1 / 1 | Clock projection | View clones measurement state and never mutates the live baseline. |
| 2 / 2 | Range/encounter cutoffs | Range end is exclusive; encounter deadline is inclusive. |
| 3 / 3 | Input/output durability | Refuse output overwrite and invalid source provenance. |
| 4 / 4 | Versioning/parity | Record implementation fingerprints without pretending Python/Rust fingerprints are identical. |
