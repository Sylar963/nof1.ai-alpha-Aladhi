# First short-hedge profit observer: validation

Date: 2026-12-07, America/Los_Angeles.
Status: **Offline shadow behavior implemented and validated. No venue orders.**
Reference HEAD: `d0a890f`, with uncommitted workspace changes.

## User rule represented

The trader leads entries. The initial bot feature helps collect small hedge
profits when the trader leaves them open. The requested positive profit is at
least the magnitude of the short hedge's own earlier negative PnL, separately
from option PnL. One episode includes additions and partial closes and lasts
until confirmed flat on the short side. A fresh monetary target crossing may
qualify without another OR/reversal setup. Manual intervention still requires
new qualifying evidence.

The pure `hedger_core::hedge_profit` observer tracks exact cumulative episode
amounts supplied by its caller: realized/unrealized trade PnL, fees, signed
funding and estimated remaining close costs. It compares conservative current
profit against the magnitude of the worst observed negative marked episode PnL.
Estimated future close costs affect the current profit test, rather than
artificially increasing the historical loss reference.

The first cut reports at most one reduce-only buy candidate per episode, using
the explicit configured clip and lot rules. It cannot submit an order. Zero
negative PnL history gives no positive loss-based target. History must begin at a
verified flat baseline; startup during a short cannot establish its earlier loss.

The `profit-replay` CLI streams normalized account observations through the same
observer. It retains input provenance, separate PnL components, current position,
available target, observer summary and candidate in each report row. Expected
data failures produce unavailable/error rows and allow recovery after verified
flat. Malformed JSON, scope mismatches and input-limit failures abort publication.
Reports use exclusive atomic publication and Unix mode 0600.

## Validation

- All **209 workspace tests** passed: 100 core and 109 application tests.
- The new feature contributes **16 core and seven application tests**.
- Strict workspace Clippy across all targets passed with warnings denied.
- Formatting and release build passed using the pinned Rust toolchain and
  locked offline dependency set.
- Tests cover exact threshold behavior, fees/funding, partial closes and scaling,
  one-candidate behavior, manual-action evidence barriers, missing/stale marks,
  startup and continuity loss, incomplete zero positions, verified-flat recovery,
  final realized PnL without a price mark, deadlines and arithmetic overflow.
- A second read-only code review identified cases subsequently fixed and tested:
  absent price stamps, funding crossing on an unchanged fresh mark, uncertain
  flat state, unrelated terminal PnL after gaps, config-error redaction and
  nonregular input handling. Full original observations preserve accounting
  components in the review artifact.

The fixture is synthetic. A 0.10 BTC short first shows -45 USD. At break-even
there is no candidate. At +45 marked profit with one dollar of estimated close
cost there is still no candidate. At +46 marked profit, conservative profit is
+45, producing one 0.01 BTC candidate at row 5. Later ticks, a partial close and
an addition do not produce another first candidate. Row 9 verifies flat; a new
episode then reaches its own ten-dollar target and produces a candidate at row 11.
Hypothetical partial fills are explicit fixture inputs; the CLI does not simulate
execution or infer fills from price.

The release executable reproduced these two candidates. Additional executable
checks verified owner-only permissions, refusal to overwrite an existing report,
redacted malformed-config values and immediate rejection of a named FIFO.

Local evidence:

- `data/research/hedge-profit-20261207/run-yxms9nz6/shadow.ndjson`
- `data/research/hedge-profit-20261207/run-yxms9nz6/validation.json`

SHA-256 provenance:

| Artifact | SHA-256 |
| --- | --- |
| Release binary | `5a8a07f423c816c6a991486f15bbbf0a728bc0b42a4ea260f1de44ef4764edce` |
| Synthetic config | `f2f08a75272a1e52bde99dba84d3f7b34fbbde7cf8f2ce4a87bdf6544898aba5` |
| Synthetic observations | `906337d02c0e75d900c945644b3e69c803bef59c4de190507cc8868d4b6c0823` |
| Shadow report | `35c0443cc90b86a86d784cc587df189f8a343a22a9c603af01631db1e2ae22bc` |

## Remaining boundary

Actual account/fill-ledger integration, production campaign attribution, premium
recovery accounting, option Greeks, net-delta/margin hard gates, durable intents,
restart reconciliation and venue execution are not implemented by this observer.
Its expiry encodes the 350 ms local trigger budget and evidence freshness; this
is not an end-to-end latency measurement. There was no live account authentication
or trade in this validation. The monetary rule does not yet adjust itself using
gamma. Repeated harvesting requires a separately defined rearming rule.

The profit target applies to the total episode; one partial clip does not bank
the full displayed target. Candidate emission also consumes the observer's one
shadow opportunity even though no order is sent. That latch is not an order
submission/retry protocol.

M3–M5 and the complete adaptive controller remain incomplete. No numbered
product phase or migration milestone is declared accepted by this report.
