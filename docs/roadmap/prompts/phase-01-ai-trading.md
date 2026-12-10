# Phase 1 trader-led hedge assistant launch prompt

Continue Phase 1 with the user's current hedge-first scope. Autonomous strategy
entries are deferred. This prompt does not authorize option purchases, new
directional exposure, automatic hedge additions or strategy activation.

Read `AGENTS.md`, `docs/roadmap/STATUS.md`, the current scope override in
`docs/roadmap/phase-01-ai-trading.md`, `rust/README.md` and
`docs/superpowers/specs/2026-12-07-adaptive-hedge-controller-draft.md` first.
For Rust changes use `.agents/skills/rust-best-practices/SKILL.md`. Consult
`requirements.txt` and `.agents/skills/nof1-stack-and-testing/SKILL.md` when
touching the legacy Python stack or its tests. Reuse the shared Rust backend and
browser UI; NiceGUI remains deprecated.

Portfolio/Greeks/equity observation, durable observed hedge accounting, public
OR/speed/replay foundations, a shadow profit observer and the fixed operator
cover exist. The user reports the four controlled cover checks passed. One
OpenRouter shadow advisor is now connected to the Rust dashboard. Read its latest
validation evidence in STATUS.md before extending or repeating work. Automatic
advisor execution and the full migration are incomplete.

Maintain and validate the implemented shadow increment; use its current evidence
to identify any remaining work rather than rebuilding it:

1. An asynchronous AI hedge advisor in shadow mode, using actual available
   backend data with explicit source, freshness and portfolio revision. Inventory
   missing/unjoined inputs honestly, including OR/speed and news. Never invent
   features, news or accounting values.
2. Structured, validated and journaled hedge analysis/recommendations in the
   browser, with provider/model, evidence, expiry, latency and cost. Manual
   intervention invalidates old-portfolio advice. Review and disclose the model
   data contract before connecting a provider; exclude secrets and unnecessary
   account identifiers from inputs.
3. Preserve deterministic Rust authority over future actions: exposure, scope,
   hard limits, costs, post-cover margin, freshness and order lifecycle. LLM
   output is advice, never permission. Keep model calls outside the 350 ms path.
4. Scenario/replay coverage for stale or malformed advice, missing evidence,
   manual intervention, outages and restart. Validate live advisory integration
   separately; do not claim tests establish trading profitability.

Retain the extension point for a future strategy producer sharing the same
state, journal, risk gate and execution infrastructure. Its entry permission is
a separate default-off capability, deferred for later implementation. Do not
build a second engine, add a working entry toggle or enable new order types now.
Managing existing hedges and opening new exposure remain different authorities.
Do not expand the currently executable fixed testnet cover route.

Preserve unknown funding/fees, uncertified fills and missing projected margin
as blockers. Do not repeat operator tests or broaden reviews without a new
failure or material evidence gap. Do not enable production or model-triggered
orders. Automatic hedge management needs a separately reviewed execution and
evidence package and explicit authorization.

Stay on the current branch. Preserve user changes. Commit, push or open a PR
only when requested. Ask only for material missing information after checking
existing configuration, and continue independent work while waiting.

Update `STATUS.md` and Phase 1 evidence with exact claims, tests, operational
results and limits. Mark the increment READY FOR USER REVIEW only when its
evidence is complete; do not mark Phase 1 accepted or start Phase 2 without
explicit user acceptance and a request to continue that phase.
