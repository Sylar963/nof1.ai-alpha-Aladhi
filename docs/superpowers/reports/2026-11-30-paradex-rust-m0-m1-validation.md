# Rust offline measurement validation: M0–M1

Date: 2026-11-30, America/Los_Angeles.

Status: **READY FOR USER REVIEW** for the offline migration slice. The Rust
implementation is delivered; live capture, private account synchronization,
hedge execution and browser API cutover remain later milestones. No numbered
product-roadmap phase is accepted by this record.

## Delivered boundary

- A pinned Rust 1.100.1 Cargo workspace with locked dependencies.
- `hedger-core`: pure owned measurement state; no filesystem, network or clock calls.
- `paradex-hedger`: bounded capture validation, normalization, checkpoint replay,
  atomic output publication and separately scoped release profiling.
- Inline Rust tests below the behavior they cover, including a native application
  test against every frozen Python checkpoint without invoking Python.
- Temporary Python fixture/validation tooling, independent of Rust runtime use.
- A persistent ignored development compiler/cache under `rust/.toolchain/`.

The browser and existing Python collectors remain unchanged. Independent agents
implemented the stream, range/encounter and CLI boundaries; a separate reviewer
checked domain behavior and the assembled implementation. Verified findings on
source provenance, malformed clocks, archive-size limits, signed epoch boundaries,
input hashes and rotated benchmark workloads were resolved and validated.

## Verification

| Check | Result |
| --- | --- |
| Native Rust unit/application tests | 57 passed |
| Frozen synthetic reference scenarios | 11 passed, 2003 input records |
| Observed-prefix comparisons | 159 passed |
| Python/Rust validator self-tests | 7 passed on Python 3.12 and 3.14 |
| External parity runner | Passed on Python 3.12 and 3.14 |
| Existing selected Python capture/replay/research regressions | 284 passed, warnings treated as errors |
| Strict workspace Clippy, formatting and missing API documentation checks | Passed |
| Real recorded capture | 14747 records, final observed-prefix snapshot matched Python |

The real capture includes Binance spot, Binance perpetual quote/trade feeds and
Paradex. Its comparison checks the final prefix, not every intermediate event.
The synthetic fixture suite checks opening coverage, independent streams, speed,
percentiles, acceptance/rejection, exact/expired deadlines, first clock mismatch,
source gaps, deduplication, stale projection, large integer clocks, native Paradex
prices, epoch boundaries and two-segment rotation. Both entry-time evidence and
configuration metadata retain explicit identities.

Discrete states, reasons, timestamps and sequences match exactly. Derived floats
use absolute tolerance 1e-9 and relative tolerance 1e-10. Python and Rust config
fingerprints have separate formats; the validator checks format, encounter/top-level
consistency, repeatability and distinction across resolved configurations.

## Release profile

Hardware: AMD Ryzen 7 5700X 8-Core Processor; Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39.
The benchmark ran in the development environment, without dedicated-CPU isolation.
Inputs were previously recorded public observations. No live exchange request,
model inference, private credential or real order was involved.

| Measurement | Observed result | Scope |
| --- | --- | --- |
| Per-event p50 | 0.099 microseconds | Typed event through core observation |
| Per-event p99 | 0.297 microseconds | Same scope; 147,470 samples |
| Per-event p99.9 | 2.595 microseconds | Same scope |
| Per-event observed maximum | 175.074 microseconds | Same scope, not a guaranteed maximum |
| Whole core pass median | 2.576 ms | 14,747 typed events |
| Preload/normalization pass median | 131.128 ms | Archive I/O, validation, SHA-256, JSON parsing and normalization |
| Profiled whole-child peak RSS | 20.055 MiB | Separate whole benchmark invocation |
| Profiled user/system CPU | 1.200/0.073 seconds | Same whole-child invocation |

The reference workload used 100 iterations per synthetic case; the real Rust
capture benchmark used ten iterations. Optimization barriers retain observed core
state during timing. Per-event core timing excludes parsing,
networking, order signing, durable order intent, risk/portfolio policy, venue
acknowledgment and fills. The Python `observe` baseline includes normalization;
its ratio against the Rust typed kernel is not reported as a comparable speedup.
The future 350 ms event-to-order ceiling and a 50 ms Binance lead remain unproven.

## Provenance and artifacts

- Release executable SHA-256: `5dda5df46e423a8a72198fd90cbcde8783fa6287d2294f935d7272fe76ad411b`.
- Real tape SHA-256: `4da942aea96d2fa1643d36abcc46a73bb566cc969422dca1e66088901414bd8c`.
- Fixture bundle and its source hashes: `rust/fixtures/v1/manifest.json`.
- Full results: `data/research/rust-m0-m1-20261130-verified/report.json`.
- Real-input comparison: `real-capture-parity.json` in the same directory.
- Real release profile: `real-capture-bench.json` in the same directory.
- CPU/memory resource scope: `resource-profile.json` in the same directory.
- Rust source/build-input hashes: `source-provenance.json` in the same directory.

The `data/` artifacts are local and ignored. Source, frozen synthetic fixtures,
this report and [operator commands](../../../rust/README.md) are reviewable files.
Commands use a fresh output directory and refuse to overwrite existing outputs.

## Remaining scope

M2 adds Rust public WebSockets/SBE decoding, books and durable capture workers.
M3 adds the read-only private portfolio/account service. The reviewed hedge policy,
execution lifecycle, reports and browser API migration follow their milestone and
product acceptance gates. The temporary Python reference remains in place for
capabilities not yet replaced. This milestone does not arm trading.
