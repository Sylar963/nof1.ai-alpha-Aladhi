# Trading roadmap status

Updated: 2026-12-02, America/Los_Angeles.

## Current authorization

- Active phase: **1, AI Trading**.
- Current stage: **Phase 1 feature work pending; Rust M0–M1 committed, M2 public capture in progress**.
- The user requested the nine-phase roadmap and reusable phase prompts.
- The user explicitly requires one phase at a time, with no advancement until
  they say the current phase is done.
- Next action: finish live recovery and Paradex warmup validation for M2, then continue the read-only account and portfolio foundation. The [Phase 1 prompt](prompts/phase-01-ai-trading.md) remains the entry point for its product features.
- No phase has been accepted. Future phase prompts are prepared but locked.
- The [extended roadmap](extended/README.md) and its prompts are prepared. Its
  integrated review waits for acceptance of all nine phases; Phases 10–18 wait
  for that review to pass and receive user acceptance. Phase 1 remains active.

## Phase register

| Phase | Name | State | User acceptance |
| --- | --- | --- | --- |
| 1 | AI trading | Active; ready to begin implementation | Pending |
| 2 | Isolated single-model agents | Locked | Not requested |
| 3 | Cooperative multi-model environment | Locked | Not requested |
| 4 | Intelligent risk management | Locked | Not requested |
| 5 | Journal and analytics | Locked | Not requested |
| 6 | Automatic model switching | Locked | Not requested |
| 7 | Copy trading | Locked | Not requested |
| 8 | Additional trader tools | Locked | Not requested |
| 9 | Notifications and reports | Locked | Not requested |

## Architecture decision: new Paradex backend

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
The full backend migration is not complete. The remainder of M2 and M3–M5 remain future work.
Existing captures, behavioral tests and local uncommitted work must be preserved.
Performance gains require profiling and parity evidence.

No numbered phase is accepted or unlocked by this decision. The current active
phase and all later product-phase acceptance gates remain unchanged. Migration
milestones must not be used to activate locked product features or production
orders.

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
