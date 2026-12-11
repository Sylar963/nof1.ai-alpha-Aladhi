# Closed hedge accounting recovery

Date: 2026-12-10, America/Los_Angeles.

Scope: first accounting increment after the user reported a successful AI reply.
Automatic trading remains disabled. No new venue order or model request was sent.

## Changes

A flat account now reconstructs its most recent complete flat-to-flat short
hedge from native position-after transitions. FIFO gains, signed fees and the
result after fees survive the durable journal and restart, including when the
full history arrives after the account has already established a flat baseline.
Same/older history does not replace an existing closed episode or erase its
observed drawdown. A fills-only reconstruction is labeled `reconstructed_fills`;
its historical drawdown remains unavailable because interim marks were not seen.
Closed-hedge realized P&L is explicitly before funding.

An absent flat perpetual row no longer implies a zero fee counter. The fallback
requires exhausted account-wide history covering the settlement session, a
matching account fee total including options, and agreement on the perpetual
fill identities, quantities, prices, timestamps, position-after values and fees.
Missing history, duplicate identities, corrections, future prints, mismatched
counters and conflicting history reads cannot establish that fallback.

Native history reconciliation remains distinct from fill-completeness
certification. The shadow state now explicitly publishes
`fill_completeness_certified: false` and retains its execution blocker even when
inventory and session fees match. The AI receives this boolean as hedge evidence.
No execution route, risk limit or trading permission is expanded.

Existing uncommitted readiness tests and the flat-only restart preservation fix
were retained. The only additional browser behavior is an explanation for the
unavailable drawdown on reconstructed history.

## Validation

- Rust workspace tests: 493 passed (183 core, 310 application).
- Browser JavaScript self-tests: 22 passed.
- Strict Clippy across all targets/features: passed.
- Formatting, release build and diff whitespace checks: passed.
- New cases cover partial buybacks then full close, multiple completed episodes,
  missing cost basis, unsupported long history, absent flat position rows with
  option fees, conflicting account/perpetual histories, late-history recovery,
  durable restart and preservation of previously observed drawdown.

A temporary observer using the new release reached live Thalex testnet account
and activity feeds with numeric equity and a durable journal. AI was disabled,
automatic orders were off and the existing dashboard was left running. No closed
hedge was published in that snapshot, so a live closed-hedge P&L result was not
independently verified. The actual recovery paths above were verified with
controlled native-shaped histories and durable replay.

The concrete FIFO fixture realizes $2.12 gross less $0.004 fees, leaving $2.116
before funding. These are synthetic test values, not live trading results.

The user stated "ok AI replied , continue". A local GET found the advisor live
and automatic orders off, with no retained assistant message in that instance.
No new model request was made to reproduce the reply, so its content, cost and
latency remain operator-reported rather than independently inspected.

## Next boundary

Before qualifying a first 0.01 BTC automatic cover, the post-cover total BTC
delta band and minimum remaining free margin need explicit values. Existing
capital, loss-budget and margin-cap settings should be reused. Fill-completeness
evidence and deterministic candidate checks remain prerequisites; this increment
does not certify them or complete Phase 1.
