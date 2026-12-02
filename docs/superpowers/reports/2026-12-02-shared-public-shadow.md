# Shared public measurement validation

Date 2026-12-02, America/Los_Angeles. M2 remains in progress.

The `shadow-public` command starts the four existing Binance/Paradex feeds with
a common monotonic epoch. Feed adapters send events through a bounded merger.
One measurement owner assigns availability time and global sequence, normalizes
each event, and applies the existing Rust engine. A separate worker persists the
records. The final report represents the last applied event prefix.

Per-source transport queues retain their 4 MiB wire-byte budget and 4,096 event
limit. The merger holds at most 32 events. The journal has a 16 MiB serialized
record budget and 4,096 event limit. Overflow or worker failure makes the capture
fail explicitly. These byte budgets cover their named representations. Decoded
JSON objects, book state and a writer batch consume additional bounded memory.

The new Binance alignment records carry the original WebSocket ordinals and
the replay statuses produced by the shared bridge. Python book reconstruction
can consume new captures. Earlier development archives retain their previous
format. Coverage exhaustion now emits a depth gap and requests a replacement
snapshot within the existing session/cooldown rules. Depth-only resets preserve
the independent quote and transaction measurements in Rust.

## Evidence

- 151 native Rust tests passed, including the frozen M1 parity suite, merged
  source/replay tests, alignment fixtures and reseed/recovery cases.
- Strict workspace Clippy, formatting and the release build passed.
- The first combined run failed at the original small journal queue and marked
  its archive failed. The item limit and batch size were adjusted under the
  fixed byte budget.
- A subsequent 45-second run recorded 96,738 events. It observed one USD-M depth
  coverage exhaustion and installed a replacement snapshot. Python reconstructed
  805 Binance book states and matched all 147 same-sequence BBO checks.
- The final 30-second run recorded 31,069 events across all four feeds with zero
  gaps. Both Binance books were synchronized at its final event. Python book
  reconstruction produced 535 book states and matched 104 same-sequence BBO
  checks. Its final Rust measurement snapshot equaled default Rust replay
  exactly, including timestamps and configuration identity.

The final capture is `data/market_capture/rust-m2-shared-prefix-20261202`.
Its report is `shadow.json` in that directory, and its replay output is
`data/research/rust-m2-shared-prefix-replay-20261202.ndjson`. Local data artifacts
are ignored by Git.

| Source | Market observations | Receipt-to-measurement-entry p99 | Observed maximum |
| --- | --- | --- | --- |
| Binance Spot | 6,890 | 0.572 ms | 2.782 ms |
| Binance perpetual book | 23,353 | 1.488 ms | 2.203 ms |
| Binance perpetual market | 570 | 1.651 ms | 2.090 ms |
| Paradex | 218 | 0.553 ms | 1.396 ms |

Timing uses the archived difference between local original receipt and shared
availability. It includes decoding and queue delay and ends before core
application. Order-path timing will include policy, risk and submission when
those components are implemented. These short runs leave sustained load,
extended reconnect behavior and full 120-second baseline warmup to validate.

## Venue scope

The user confirmed a multi-venue backend and requested Thalex ingestion after
the shared backend. The first adapter adds the public BTC perpetual ticker from
Thalex testnet to the shared journal. The feed uses its local frame ordinal for
book updates. The [Thalex instrument specifications](https://thalex.com/trading-information/contract-specifications/perpetuals)
and the testnet `public/instruments` response agreed on a price tick of 1 USD
and a size increment of 0.0001 BTC for this instrument. The archived raw ticker
retains the exchange's mark timestamp. The top-of-book view uses local receipt
time for quote age. The testnet stream stays outside production measurements.

## Sustained capture and book replay

- A three-minute Binance/Paradex run closed with 301,903 events and no recorded
  connection or depth gaps. Both Binance quote streams and the USD-M trade stream
  reported 58 prior samples for their 120-second percentile at the final cursor.
- A three-minute run including Thalex testnet closed with 183,997 events, including
  1,015 Thalex ticker observations. All four book views were fresh at the final
  cursor. Replay matched both the measurement snapshot and all four book views
  exactly.
- A 25-second run on the final build closed with 23,436 events, including 111
  Thalex ticker observations. Replay again matched the live measurements and
  four book views exactly. Projecting the same prefix three seconds plus one
  nanosecond later returned four stale books with their prices withheld.
- Python reconstructed 442 Binance depth states from the final run and matched
  all 85 same-sequence BBO cross-checks. The Rust workspace passed 154 tests,
  strict Clippy, formatting and a release build.

Paradex quote intervals exceeded the three-second freshness threshold in both
long runs, including a 5.69-second interval in the run with Thalex. The Paradex
120-second quote horizon reported insufficient coverage. Neither long run
exercised a live reconnect. The deterministic regression exercised a gap, a new
session, and replacement depth with a restarted sequence.

Local archives are under `data/market_capture/`. The sustained combined run is
`rust-m2-multivenue-20261202` and the final-build run is
`rust-m2-raw-grid-20261202`.
