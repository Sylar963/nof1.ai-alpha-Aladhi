# Rust M2 public capture slice

Started: 2026-11-30; updated: 2026-12-01, America/Los_Angeles.
Status: **IN PROGRESS**.

Rust now decodes bounded public Binance Spot, Binance USD-M and Paradex SBE 1:1
frames, preserves raw wire bytes and receipt/exchange provenance, and records one
live source per process into the closed capture format. A dedicated journal
worker batches ordered records with durable status publication. Public feed
tasks reconnect with explicit gap events. A capture containing only gaps is
marked failed.

The pure core has a bounded Binance snapshot/diff bridge and spot/futures book
in exact tick/lot units, plus a Paradex book in exact SBE mantissas. The live
Paradex delta socket drives a read-only book projection. The snapshot/BBO/trade
and delta subscriptions use separate Paradex SBE sessions; the venue explicitly
rejected a combined subscription because their book messages are ambiguous.

## Verification

- The Rust workspace tests, strict Clippy and formatting checks passed.
- Eight frame types from an earlier recorded public capture matched the Python
  decoder on kind, channel, market, payload, source clocks and sequence.
- A five-second Binance Spot capture closed with 47 records; 41 market frames
  matched Python decoding. It recorded three queue-overflow gaps. A later
  five-second run with a larger bounded queue closed with 487 records; 485
  market frames matched, and one overflow gap remained. No zero-gap throughput
  claim follows from these short runs.
- A four-second Paradex snapshot/BBO/trade capture closed with 15 records,
  including 11 market frames; no gaps. A separate four-second delta capture
  closed with 5 records, including 3 depth frames; no gaps. All 14 market
  frames matched Python decoding of the archived raw SBE bytes.
- A six-second Paradex delta shadow capture closed with 47 records, including
  45 depth frames; no gaps. All 45 raw frames matched Python decoding. The
  Rust book reached the last observed sequence `7754256994` with zero invalid
  updates and an available two-sided best bid/ask.
- Four-second Binance USD-M book and market captures closed with 188 and 39
  records. All 184 book frames and all 38 market/funding frames matched Python
  wire decoding. The book feed recorded two queue-overflow gaps; the market
  feed recorded none.
- The later transport has a 4 MiB queued wire-byte budget and a 4,096-event
  ceiling. A five-second Spot capture closed with 2,262 records and zero gaps;
  all 2,261 market frames matched Python wire decoding. A 20-second USD-M book
  capture closed with 32,915 records and zero gaps; all 32,914 market frames
  matched Python decoding. Earlier short book runs with this queue design did
  record gaps, so the longer clean run does not establish a no-loss guarantee.

## Live Binance depth alignment

`capture-public --with-book` is available for Spot and USD-M book captures.
Metadata supplies exact tick and lot sizes. The first WebSocket diff triggers
a public REST depth request, and the connection continues accepting bounded
diffs during the request. The snapshot and its alignment state are journaled
with the session that requested it. A gap discards pending snapshot work and
clears book availability. REST throttling delays apply across reconnects.

| BTCUSDT release run | Duration | Records | Gaps | Book projections matched Python |
| --- | --- | --- | --- | --- |
| Spot | 20 s | 8,283 | 0 | 179 |
| USD-M book | 20 s | 28,425 | 0 | 175 |

The live captures ran concurrently in separate processes and both finished with
a synchronized two-sided book. Python rebuilt each book from the raw REST and
WebSocket payloads using Decimal and the existing depth sequence checker. All
36,704 WebSocket market frames matched Python wire decoding, and all 354 depth
projections matched sequence and top levels. Both journals reopened in Rust
measurement replay. The local artifacts are `rust-m2-live-book-release-spot-20261201`
and `rust-m2-live-book-release-perp-20261201` under `data/market_capture/`.
An earlier USD-M debug run aligned successfully and later lost state after
two event-queue overflows.

These are short read-only public-feed observations, not latency, throughput or
trading readiness guarantees. The capture files are ignored local data under
`data/market_capture/`; the corresponding test command is in
[`rust/README.md`](../../../rust/README.md).

## Remaining M2 work

The live command captures one source per process. Shared shadow measurements
across feeds and longer queue, reconnect, book-gap and timing validation remain.

Protocol references: [Paradex SBE](https://docs.paradex.trade/ws/general-information/binary-encoding-sbe),
[Paradex schema 1:1](https://github.com/tradeparadex/paradex-py/blob/main/paradex_py/api/sbe/paradex_1_0.xml),
[Binance Spot streams](https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md),
[Binance USD-M stream routing](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Important-WebSocket-Change-Notice).
