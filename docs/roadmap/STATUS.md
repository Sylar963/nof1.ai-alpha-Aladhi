# Trading roadmap status

Updated: 2026-12-13, America/Los_Angeles.

## Current authorization

- Active phase: **1, AI Trading**.
- Current stage: **Trader-led hedge assistant with asynchronous AI shadow advice implemented. Autonomous strategy entries deferred. Full migration and automatic hedging incomplete.**
- The user requested the nine-phase roadmap and reusable phase prompts.
- The user explicitly requires one phase at a time, with no advancement until
  they say the current phase is done.
- The Rust browser, observed hedge ledger, explicit manual testnet cover and
  OpenRouter shadow advisor are implemented. The user reports the four controlled
  cover checks passed. Advisor software validation passes (460 Rust tests, 21
  browser-unit tests, strict Clippy, release build and headless Chrome). Live
  portfolio ingestion passed. The user reported "ok AI replied , continue" on
  2026-12-10, resolving the earlier operator-visible authorization blocker.
  A read-only check found the local advisor live but no retained assistant message;
  no further model request was issued. This is operator-reported reply evidence,
  not independent validation of response content, usage or latency. See the
  [advisor validation record](../superpowers/reports/2026-12-09-ai-shadow-advisor-validation.md).
  Certified fills, attributable costs and funding, operator limits and post-exit margin evidence
  still gate automatic hedge execution. See the revised [Phase 1 prompt](prompts/phase-01-ai-trading.md)
  and [controller authority contract](../superpowers/specs/2026-12-07-adaptive-hedge-controller-draft.md#current-priority-and-deferred-entries--2026-12-08).
- No phase has been accepted. Future phase prompts are prepared but locked.
- NiceGUI and its desktop/Python UI entry points are **DEPRECATED in this project**
  by explicit user instruction on 2026-12-07. The supported target is one Rust
  runtime and one browser UI, with backend-owned state/calculations/configuration.
  See the [removal inventory](../../src/gui/DEPRECATED_NICEGUI.md). The replacement
  Rust browser dashboard exists; legacy files remain pending removal.
- The [extended roadmap](extended/README.md) and its prompts are prepared. Its
  integrated review waits for acceptance of all nine phases; Phases 10–18 wait
  for that review to pass and receive user acceptance. Phase 1 remains active.

## Phase register

| Phase | Name | State | User acceptance |
| --- | --- | --- | --- |
| 1 | AI trading | Active; hedge assistant first, strategy entries deferred | Pending |
| 2 | Isolated single-model agents | Locked | Not requested |
| 3 | Cooperative multi-model environment | Locked | Not requested |
| 4 | Intelligent risk management | Locked | Not requested |
| 5 | Journal and analytics | Locked | Not requested |
| 6 | Automatic model switching | Locked | Not requested |
| 7 | Copy trading | Locked | Not requested |
| 8 | Additional trader tools | Locked | Not requested |
| 9 | Notifications and reports | Locked | Not requested |

## Architecture decision: new Paradex backend

The user's 2026-12-08 scope update takes precedence over the historical progress
notes below. Preserve reusable portfolio, journal, risk, replay and execution
infrastructure for a future strategy producer. The OpenRouter worker supplies
structured, expiring advice outside the 350 ms path. Automatic hedge management
and autonomous entries require distinct permissions. The user's "ok 1-4 pass"
records operator acceptance of the controlled cover checks. Phase 1 acceptance
and authorization of autonomous orders remain pending.

The user clarified "use both" and "we are multi venue" on 2026-12-02. Continue
the current shared Rust backend and Binance/Paradex integration, then add
Thalex ingestion through a venue adapter. The shared domain and policy remain
common to the venues.

On 2026-11-30 the user requested Rust migration and selected this scope verbatim:
**"Entire new Paradex backend in Rust; keep the browser UI (Recommended)"**.

This supersedes the Python implementation baseline for the new Paradex backend.
The legacy Hyperliquid/Thalex application is outside the rewrite. The
[Rust migration design](../superpowers/specs/2026-11-30-paradex-rust-backend-design.md)
has been approved for execution by the user's request to execute code with
sub-agents, inline tests and clean architecture. M0–M1 is implemented and
**READY FOR USER REVIEW**, with [validation evidence](../superpowers/reports/2026-11-30-paradex-rust-m0-m1-validation.md).
The user then said "commit and continue". M0–M1 was committed as `9d432aa`;
the M2 implementation now captures public Binance and Paradex feeds, aligns live
Binance snapshots and diffs, and projects Paradex delta depth, with
[capture evidence](../superpowers/reports/2026-11-30-paradex-rust-m2-protocol-slice.md).
The [2026-12-01 migration review](../superpowers/reports/2026-12-01-paradex-rust-migration-review.md)
records corrected journal, transport and snapshot-coverage bugs and the open
archive compatibility issue. M2 remains **IN PROGRESS**.
On 2026-12-02, new captures gained alignment evidence and automatic reseeding.
The shared public command now runs the existing measurement engine live across
Binance and Paradex, with exact replay parity and an independent journal worker.
Shared capture and replay now expose fresh top of book in each venue's own
units, with an opt-in public BTC perpetual ticker from Thalex testnet.
See the [shared validation](../superpowers/reports/2026-12-02-shared-public-shadow.md).
The full backend migration is not complete. On 2026-12-07 the user requested
completion of M2–M5, then asked to settle an adaptive model informed by SLSG
before continuing strategy work. Read-only portfolio reconciliation and
unwired policy/SLSG drafts have been added; these are not completed M3–M5 or
approved trading behavior. See the [adaptive controller discussion](../superpowers/specs/2026-12-07-adaptive-hedge-controller-draft.md).
Existing captures, behavioral tests and local uncommitted work must be preserved.
Performance gains require profiling and parity evidence.

No numbered phase is accepted or unlocked by this decision. The current active
phase and all later product-phase acceptance gates remain unchanged. Migration
milestones must not be used to activate locked product features or production
orders.

On 2026-12-07 the user authorized the first Rust-served read-only live dashboard.
`run-bot.sh` is the canonical Rust/browser launcher. Full account polling and a
separate authenticated Thalex testnet trade/order subscription feed one bounded
Rust projection; the browser only formats backend financial values. This slice
has no order routes, certified fill watermark, durable private activity journal,
or live hedge episode target. It does not complete M2–M5 or unlock trading.
See [dashboard validation](../superpowers/reports/2026-12-07-live-dashboard.md).

The user then authorized live hedge episode accounting. The same Rust dashboard
now derives diagnostic FIFO short P&L and observed drawdown from scope-bound
fills, persists/replays normalized events, and waits for durable acknowledgment
before showing current values. Reconnect/restart gaps preserve observed history
without asserting continuity; certified fill completeness and trade authorization
remain unresolved. See [episode ledger validation](../superpowers/reports/2026-12-07-live-hedge-ledger.md).

On 2026-12-08 the cost-aware observed shadow advisor gained scoped funding,
conservative book/fee estimates, snapshot-bound replay inputs and fresh-crossing
signals. The user then explicitly requested actual testnet order testing and
agreed to one 0.01 BTC reduce-only market buy against an existing manual short.
`testnet-cover-once` provides that isolated operator-triggered path with durable
intent/outcome receipts and no automatic retry. Live validation found the account
flat and correctly sent no order. Automatic advisor execution, production trading
and numbered phase acceptance remain disabled/unaccepted.

The Rust dashboard now connects the separate **AI Chat** transport to one
bounded OpenRouter worker for questions and proactive portfolio reviews. The
advisor uses selected live positions, Greeks, P&L, margin and hedge evidence.
Opening range, speed, acceptance and cross-venue basis are not joined to the
advisor context. The UI-6 news overlay and optional advisor input use the
[public Oggregator feed](../../rust/README.md#public-news-ingestion).
The wire compares BTC velocity, six-minute Z, opening-range levels and portfolio exposure at local receipt and after 15 and 60 seconds. News has no order authority. Advice expires or becomes historical
when its evidence changes. The operator retains order authority. Setup and
provider disclosure are in the [Rust dashboard guide](../../rust/README.md#ai-hedge-advisor).

## Current hedge-accounting increment — 2026-12-10

After the user reported a successful AI reply, implementation moved to the
accounting prerequisites for small hedge profit-taking. Flat startup and late
history can now recover the last fully closed short's FIFO P&L and fees, without
inventing interim drawdown. Missing flat perpetual rows require account-wide
fee reconciliation including option trades. Fill-completeness certification
remains explicitly false and an execution blocker. No orders were sent.

Validation: 493 Rust tests, 22 frontend tests, strict Clippy, formatting and
release build pass. See [closed hedge recovery evidence](../superpowers/reports/2026-12-10-closed-hedge-accounting.md).
Next: specify post-cover net BTC delta bounds and minimum free margin, then wire
and replay the candidate risk checks. Automatic trading remains off.

## How to maintain this file

During the active phase, record completed work, current blockers and evidence
links. Use **IN PROGRESS**, **INCOMPLETE**, or **READY FOR USER REVIEW** as
appropriate. Record **ACCEPTED BY USER** only after an unambiguous user approval
of that phase; include the exact message, date and evidence version reviewed.
Never infer acceptance from test results, a commit, a merged PR or an agent's
completion report.

After acceptance, unlock only the next phase. Acceptance alone does not start
it: wait for its launch prompt or an explicit request to begin. Record any
later user-authorized change to the sequence or acceptance process here.

After Phase 9 acceptance, check all nine acceptance records and unlock only the
extended roadmap's Review R0. Run it only on request/prompt. Supplemental Phase 10
still requires R0 PASS, explicit user review acceptance and a start request/prompt.

## Phase 1 progress

M2 recovery/soak checks completed on 2026-12-02. The five-minute run recorded
169,987 events with zero gaps and exact measurement/book replay parity.
Loopback reconnect and stale-data tests passed. Full Paradex warmup remained
unavailable under the three-second freshness rule, so M2 stays **IN PROGRESS**.
See the [recovery/soak evidence](../superpowers/reports/2026-12-02-m2-recovery-and-soak.md).

- [x] Master roadmap created.
- [x] Phase 1 implementation plan created.
- [x] Launch prompts for all nine phases created.
- [ ] Refresh the baseline claim-to-code audit at implementation start.
- [ ] Implement the Phase 1 work packages.
- [ ] Complete acceptance tests and integration evidence.
- [ ] Present the Phase 1 review package.
- [ ] Receive and record the user's Phase 1 acceptance.

## Acceptance history

None. Completing this planning request does not complete Phase 1.
