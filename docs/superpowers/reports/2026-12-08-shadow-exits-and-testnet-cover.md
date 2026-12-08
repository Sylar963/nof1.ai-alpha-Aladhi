# Cost-aware shadow exits and one-shot testnet cover

Date: 2026-12-08, America/Los_Angeles. Status: READY FOR USER REVIEW.

The user authorized the cost-aware advisor, then asked to test actual testnet
orders and agreed to one 0.01 BTC reduce-only market buy against an existing
manually controlled short. No automatic policy or production route was enabled.

## Completed

The observed advisor is wired into the existing journal worker and dashboard.
Each snapshot supplies scoped native lot metadata, outright book depth, a fresh
index/mark, explicit fee assumptions, exact funding counters and portfolio facts.
Evidence is journaled with its one matching account snapshot before publication.
Old journal rows remain readable; new evidence-bearing rows require this reader.

The pure advisor estimates full-short liquidation and exact FIFO clip economics,
conservatively rounding fee/index/lot fragmentation. It tracks worst sampled net
loss, requires a fresh recovery crossing after intervening fills or data gaps,
and records at most one observed proposal per episode. A nonpositive estimated
clip profit is not emitted as a take-profit proposal. Proposals always remain
observed-only: certified fill history, operator limits and actual post-fill
margin are still separate execution blockers.

Scoped realized funding is paired with native `private/portfolio` unrealized
funding, never account-wide funding. Baselines require observed flat inventory,
matching snapshots and a common 08:00 UTC session. A missing flat portfolio row
can supply a diagnostic zero-accrual baseline only when all native unrealized
P&L components explicitly report zero with exactly zero position. No active
position uses that shortcut. Unavailable funding, settlement rollover, mismatched
positions, mid-episode startup or interruption leaves funding unverified.

The account taker fee is not inferred from past fills. There is no verified
account-fee RPC here, so the default is unknown. `--shadow-taker-fee-bps N` is an
explicit operator simulation assumption, labeled as such. The published standard
[Delta 1 fee schedule](https://thalex.com/trading-information/fees) supplies the
minimum-fee convention; configuration does not certify the actual account rate.

The browser renders the advisor, quote estimates, remaining inventory/post-cover
delta, net recovery threshold and missing-evidence reasons separately from the
invariant execution blockers. Quote lifetime is tied to original source evidence
and elapsed queue/disk time. GETs, duplicate fills and later stream updates cannot
renew an old quote. Pending, replayed, stale or failed evidence clears actionable
presentation.

`testnet-cover-once` is an isolated operator-initiated execution test. Its only
order is BTC-PERPETUAL buy 0.01 BTC, market, immediate-or-cancel, reduce-only and
collar clamp on Thalex testnet. There is no quantity, side or venue override. It
checks the authenticated account, an existing sufficiently large short, scoped
open/conditional orders, native lots and fresh outright depth. It records a
private, synced intent before sending. Unique receipt paths prevent accidental
reuse, and ambiguous responses are recorded without automatic retry.

This command does not use an advisor proposal as authorization, calculate
profitability or claim post-fill portfolio margin approval. The 22 bps threshold
is an observed preflight sweep-impact check, not an execution-price guarantee;
Thalex's market collar governs the submitted market order. Entries remain under
the trader's control.

## Validation

- **373 Rust tests passed**: 173 core and 200 application, zero ignored.
- **9 frontend tests passed**. Strict workspace Clippy, formatting and whitespace
  checks passed, and the locked release build succeeded.
- Core cases cover cost-adjusted recovery, conservative fee minimum/rounding,
  fragmented FIFO lots, unprofitable clips, unknown costs, insufficient depth,
  slippage, stale/crossed quotes, scope and revision checks, duplicate observations
  and manual-fill crossing barriers.
- Runtime cases cover funding baseline provenance, sub-micro signed funding,
  session rollover, replay, old journal compatibility, snapshot binding, pending
  acknowledgments and quote expiry without a new revision.
- Real read-only Thalex testnet: both account/activity feeds reached live; the
  scoped perp position was flat; the journal and advisor panel were available.
  Native funding rows were absent in this session and fee assumptions unset, so
  those values remained unavailable. No missing values were treated as zero.
- The integrated browser rendered the live advisor and execution blockers.
  Synthetic Chrome fixtures also exercised desktop/mobile proposal rendering and
  stale-state clearing without financial calculations in browser code.
- Seven in-memory WebSocket execution tests cover exact request shape, preflight
  rejection, partial IOC fills, scope/ack identity, uncertain disconnect/malformed
  replies with exactly one insert, mismatched post-position and private receipts.
- The actual `testnet-cover-once` command authenticated and read the account. It
  refused the flat BTC position before any insert or intent receipt. **No order
  was submitted and no position was created.**

## Next live check

Keep the dashboard running, use an existing trader-opened short of at least
0.01 BTC, and invoke the single-cover command with a new receipt path. The live
insert/acknowledgment/fill path remains unexercised against Thalex in this run
because the account was flat. The dashboard will observe the resulting venue
facts; uncorrelated ownership remains unknown. Automatic advisor execution still
requires a separately completed and authorized execution/risk connection.
