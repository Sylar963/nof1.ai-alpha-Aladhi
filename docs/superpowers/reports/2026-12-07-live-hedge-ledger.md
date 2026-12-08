# Live observed hedge ledger

Date: 2026-12-07, America/Los_Angeles. Status: READY FOR USER REVIEW.
User authorization: “ok lets do it” following the live hedge ledger and episode
P&L proposal. Orders remain disabled. This slice does not complete migration
M2–M5 or accept/unlock later numbered product phases.

## Implemented behavior

The Rust dashboard now consumes one observed short-hedge accounting projection.
A scoped Thalex testnet account is bound to BTC-PERPETUAL/USD. The tracker begins
from an observed flat position without outstanding scoped orders. Starting with
an existing short does not invent its entry lots or prior loss history.

Native execution identities merge stream and history fills. Exact integer FIFO
accounting with i128 intermediate arithmetic tracks gross realized P&L, gross
unrealized P&L, signed known fees (including rebates), maximum short inventory,
worst observed marked P&L after known fees, and its provisional loss-recovery
amount. Additions and partial closes retain the episode. Confirmed flat archives
it; a later short starts another episode. No funding, exit-cost or target values
are invented. Unrepresentable sub-micro-USD fees remain explicitly unknown.

A bounded dedicated worker normalizes private evidence, appends immutable scoped
events, syncs the journal and applies the domain tracker. It publishes one
acknowledgment after all chunks of a source observation are durable. The network
and browser loop never wait for filesystem sync. New account/fill evidence masks
prior current valuation until the corresponding acknowledgment arrives. Current
perpetual-mark freshness expires independently of account freshness.

Account replies assembled before a newer WebSocket fill wait for a covering
snapshot. History rows after the precise account-read timestamp are deferred,
including rows admitted by the venue's rounded history upper bound. Exact
repeated and safely obsolete history rows are omitted before append; conflicting
same-ID evidence still reaches validation. Queue overflow, malformed native
inputs and lost connections invalidate current episode accounting. Normalization
and overflow errors persist a sanitized gap when storage remains writable.

The private journal defaults to `data/hedger/episode-journal.ndjson`, with a
`--episode-journal FILE` override. It requires a single writer and a regular,
owner-only 0600 file; new directories use 0700. Records have schema, sequence and
SHA-256 chain validation. Complete corrupt records are retained and block
reporting. A torn unterminated tail is truncated only to its validated prefix.
File/directory creation and event durability are synced. Bounds are 256 MiB,
200,000 records and 256 KiB per row; automatic segment rotation is not included.

Restart replays the stored events and appends an offline gap. Earlier observed
loss and maximum inventory survive, while current valuation remains unavailable
until a new observed flat baseline. Matching net inventory alone cannot prove
that offsetting trades did not change the cost basis while offline. Incomplete
closed episodes retain their historical observed loss but withhold a final
realized P&L and total fee figure. A journal/account mismatch never displays the
other account's financial fields; its sanitized error remains visible.

The UI labels realized/open P&L as gross, loss recovery as provisional, and
shows fill history, reconciliation, valuation and journal status. The last
closed episode initially had a collapsible summary; the follow-up below makes
its result directly visible. Browser code formats backend numbers;
it does not calculate accounting or authorize exits.

## Validation

- **327 Rust tests passed:** 155 core and 172 application; zero ignored.
- **7 inline JavaScript tests passed.**
- Strict workspace Clippy, Rust formatting, shell syntax and whitespace checks
  passed. Locked offline release builds succeeded.
- The synthetic lifecycle shorted 0.10 BTC at 100,000, observed a 100,400 mark,
  and recorded a 41 USD loss including its 1 USD fee. An addition and partial
  buyback retained that loss and 0.20 BTC maximum inventory. The partial close
  produced 10 USD realized gross, 30 USD unrealized gross and 3 USD known fees.
  Replay retained the 41 USD observed loss and suspended current valuation after
  its restart gap.
- Tests cover duplicates, conflicts, missing fees, rebates, cold mid-short
  startup, partial/final closes, separate episodes, stale marks, late account
  replies, out-of-order evidence, journal locks and permissions, tampering,
  torn writes, queue loss, normalization gaps, foreign-account failures,
  pending acknowledgments and incomplete archived results.
- Read-only Thalex testnet on a separate bounded observer: both feeds reached
  live, two option positions loaded, journal status was durable and the scoped
  BTC perpetual account was flat. A second process reopened the same journal,
  retained prior records, appended its restart gap and returned to an observed
  flat baseline. The file mode was verified as 0600. No orders/cancels were sent.
- Actual Rust-served synthetic dashboard rendering passed in Chrome at
  1440 × 1200 and 400 × 1000. Desktop/mobile screenshots are local under
  `/tmp/hedge-episode-validation/`; real private journal data is not committed.

## Limits and next validation

This is observed accounting, not a certified complete execution ledger. The
current Thalex subscriptions/history do not provide a proven fill watermark.
P&L sampling follows the account observer; worst observed P&L cannot represent
unseen intrapoll or offline extremes. Funding and close costs are absent, loss
recovery is provisional, and no profit candidate or execution path is armed.
Price comparison/execution latency and the user's 350 ms budget were not
benchmarked by this dashboard/accounting slice.

After restarting `./run-bot.sh`, the first trader-led testnet episode should
start while the observer has seen flat. Check each new manual short fill,
addition, partial close and final flat against the venue. The journal and UI
should preserve that episode's observed loss and peak inventory. This live
manual-fill test remains outstanding; no trades were manufactured to pass it.
Certified history/cost evidence and risk limits are required before connecting
shadow profit candidates and then any separately authorized testnet execution.

## Follow-up: manual round-trip realized result

The first trader-led round trip exposed an account reply that still reported the
previous position a few milliseconds after independent execution notifications.
The immediate position-mismatch rule invalidated the episode and hid its closed
result. The corrected tracker keeps this state pending, retaining FIFO lots and
withholding valuation. Deferral is bounded to three lagging replies within
15 seconds from the first pending fill. Unexpected inventory, persistent delay,
gaps, conflicting fills and truly out-of-order evidence still fail closed. A
separate reconciled snapshot watermark admits partial executions delivered
around deferred replies without treating them as proven old fills.

The dashboard now shows **Last closed hedge** directly, with separate gross
realized P&L, known fees and the after-fee result before funding. Account-wide
realized P&L remains distinct and can include option-entry fees and other venue
accounting. An incomplete archive still withholds its final result. No changes
to the journal event schema or original journal records are required: replay
recovers the episode with the corrected reducer.

Validation used an anonymous five-fill reproduction, strict core regressions,
and a private copy of the trader's actual journal. Replay recovered continuous
observed history and exact FIFO results; the real browser displayed all three
closed-result fields in an expanded panel. The original live journal and account
were not modified; no orders or cancellations were submitted. Raw account records and native trade/account identifiers remain outside
committed fixtures. Funding attribution
and automated exit authorization remain unresolved.

Post-fix verification: **334 Rust tests passed** (161 core, 173 application),
seven frontend tests passed, strict Clippy/format checks passed, and a locked
release build succeeded. Read-only browser validation against the replayed
private journal confirmed that the closed hedge panel is directly visible and
formats gross, fees and after-fee P&L separately.
