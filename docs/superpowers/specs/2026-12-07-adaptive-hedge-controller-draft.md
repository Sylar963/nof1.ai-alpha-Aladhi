# Adaptive hedge controller — model discussion

Status: **DRAFT; shared hedge-management authority and waiting for new qualifying
evidence after manual intervention confirmed. Adaptive market rules and risk
settings remain unapproved.**
Date: 2026-12-07, America/Los_Angeles.

## Current priority and deferred entries — 2026-12-08

The user reports that the four controlled cover checks passed: an existing
manual short, one cover, fill/inventory/fee/P&L/receipt verification and restart
without resubmission. Record this as operator-reported evidence, not an
independent receipt audit in this turn. It does not activate automatic trading
or accept a migration milestone or numbered roadmap phase.

The current product is a **trader-led hedge assistant**. The trader opens options
and leads discretionary perp hedging; the first bot-managed action remains a
small reduction of existing short inventory. Autonomous strategy entries are
**DEFERRED and disabled**. Preserve their extension point without building an
active toggle, strategy entry rules or a second trading engine now.

### Reusable infrastructure and separate authority

Future policies reuse market/portfolio state, journals, causal replay, risk
assessment, intent lifecycle, venue adapters and browser reporting. The existing
standalone cover executor and provisional domain policy are separate pieces;
this does not claim that a generic strategy executor is operational today.

| Producer | Purpose | Current authority |
| --- | --- | --- |
| Trader command | Explicit supported testnet cover | Existing fixed reduce-only command |
| Hedge policy | Manage existing option/perp exposure | Shadow; automatic execution still requires its risk/evidence gates |
| AI advisor | Explain context and recommend hedge actions | OpenRouter background worker; structured, expiring advice only |
| Future strategy policy | Propose independent directional exposure | Deferred; no entry permission or active switch |

An eventual mode control must distinguish **automatic hedge management** from
**autonomous strategy entries**. Enabling one must not enable the other. Entry
permission must be enforced in Rust, default off, and scoped to venue/account/
instrument and limits. A UI switch or model instruction alone grants no authority.
Pending orders, unknown outcomes and ownership must reconcile before mode changes
can permit new activity. Manual inventory must not become bot-owned strategy
inventory merely because a mode changes.

Proposals should carry purpose (hedge management or strategy entry), source/owner,
scope, portfolio revision, evidence timestamps, expiry and exposure change.
Both future producers pass the same deterministic risk/execution authority;
neither calls a venue directly. This is a design contract, not a claim that new
configuration keys or a generic proposal API have already been implemented.

### Implemented increment: asynchronous AI hedge advice

The command composer has distinct Commands / AI Chat modes. AI Chat highlights
the panel white and preserves a separate draft; it never routes chat text to the
order command endpoint. Backend-authored opinions/alerts can appear proactively
in a bounded conversation feed, with an unread indicator while Commands is
selected. No prompt or automatic mode/focus change is required for an incoming
alert. The Rust runtime now supplies live chat and metric-triggered shadow advice
when fresh reconciled evidence, provider configuration and request budget are available.
Demo mode leaves the provider disabled.

The display contract is `advisor` schema version 1, a connection
status and a bounded `messages` list of unique IDs, title, body, severity,
optional trigger description and creation time in wall-clock milliseconds.
These are backend-produced observations, not frontend financial calculations.
The advisor worker owns metric triggers, evidence/revision validation,
cooldowns, deduplication, expiry and scenario analysis. The UI renders text
literally and does not promise predictions or convert an opinion into an order.

Connect one bounded advisor beside the Rust loop. Supply an explicit inventory
of real available positions/Greeks, hedge P&L/drawdown, margin, costs and any
causally joined OR/speed/acceptance/basis evidence. Missing or unjoined inputs
stay unavailable. News is optional until a real timestamped feed is connected.

Return structured analysis, evidence and a suggested allowed action or wait.
Validate schema, scope, portfolio revision and expiry; manual intervention
invalidates old-portfolio advice. Record model/provider, input provenance, result,
latency and cost. Exclude secrets and unnecessary account identifiers. Review
and disclose the portfolio-data transfer contract before connecting a provider.

Model calls stay outside the 350 ms path. Rust enforces hard limits, freshness
and order authorization; models can advise on risk but cannot edit limits or
bypass missing fill, funding, fee or projected-margin evidence. Start with
displayed/journaled recommendations and no model-triggered orders. Evaluate
recorded scenarios and real advisory results before separately authorizing an
automatic hedge-management connection.

The user requested completion of Rust M2–M5, then introduced SLSG and clarified:
they want one system that adapts to market behavior, rather than choosing among
strategies. They also said most hedges are manual and asked to settle the model
first. This pauses further strategy and execution implementation while retaining
the independent measurement and portfolio foundations. It does not accept a
migration milestone or activate a numbered product phase.

## First increment: trader-led hedge profit assistance

The user subsequently narrowed the initial feature: they lead trading, open
options and discretionary perp hedges, and want the bot to take small profits
from existing hedges when they hesitate to do so. Broader adaptive entry and
re-hedging behavior remains future scope. Shared management authority and
attribution still apply to this smaller increment.

The candidate action is a small reduce-only market buy against a reconciled
existing short hedge. The previously requested 0.01 BTC clip remains a sizing
intent, subject to actual inventory, venue size rules and current risk checks.
The initial feature's authority is limited to reducing existing hedges. Automatic
option trades, hedge additions or averaging into exposure are not part of it.

Observe hedge profit after fees/funding and estimated close costs, its peak and
giveback, combined portfolio equity, net delta, option gamma and current execution
capacity together. Preserve realized and unrealized amounts separately so that
closing a portion does not falsely look like profit disappearing. Manual position
changes require reconciliation and must not manufacture a new profit peak or
erase existing risk history.

The user subsequently clarified that reaching the monetary profit objective
should justify the small exit itself, helping collect hedge profits they
otherwise miss. A fresh crossing of that objective can therefore qualify for
this narrow profit-assistance behavior without another OR/reversal confirmation.
This does not authorize other discretionary adjustments using old market signals.

The allowed delta after closing a clip, the full accounting contract and future
repeated-exit rules still need specification. A profitable hedge can coexist
with a losing combined position; one partial exit does not establish recovery
of the option's cost. The first implementation is a shadow-only observation
component, disconnected from venue orders and from the provisional broad policy.

### Confirmed objective: recover premium while retaining the call

The user clarified that they budget for the purchased call expiring worthless,
then trade the underlying to try to recover its cost while retaining the option
for a rebound. This defines a discretionary cost-recovery objective. It does not
require the controller to keep delta neutral or to reproduce ideal continuous
Black–Scholes hedging.

Treat the paid premium as a recovery target, while continuing to use the option's
actual current value and Greeks for portfolio equity, exposure and margin. The
operator's willingness to lose the premium is not an instruction to mark an
existing option to zero in account state.

For an explicitly attributed option/hedge campaign, the proposed ledger tracks:

- Call acquisition cost: actual premium paid plus option entry fees.
- Net realized hedge result: gains and losses from closed hedge quantities,
  less booked hedge fees, plus signed booked funding, counted once.
- Remaining premium to recover: acquisition cost minus net realized hedge result,
  floored at zero for display, with any surplus shown separately.
- Open hedge unrealized PnL and estimated close costs, separately from realized
  recovery, to reveal losses still carried against apparently recovered costs.
- Combined marked portfolio PnL and exposure, independently of these metrics.

For example, 598 of acquisition cost and 400 of net realized hedge gains leaves
198 unrecovered. Floating hedge gains do not count as realized recovery. New call
purchases increase the target; subsequent hedge losses reduce recovery. Require
campaign attribution and consistent valuation currency before claiming coverage.
The eventual campaign/allocation rules remain unspecified for overlapping calls.

"Premium recovered" is an accounting milestone, not an irreversible risk-free
state. Open hedge losses and subsequent trading must remain visible. The initial
bot feature helps realize small hedge profits under the reviewed exit rules;
it does not automatically expand inventory in pursuit of the recovery target.

### Inventory risk and prior adverse PnL inform the requested profit

The user explained that 0.1 BTC inventory is substantial for their account and
that they ask for about 40–50 of profit because that was approximately the
negative drawdown they endured: "So I ask at least my drawdown". These figures
describe their example, not default position sizes or configured profit limits.

The user then explicitly confirmed the reference is "the short hedge loss".
Use the short hedge's own negative PnL history to establish the requested profit
reference, separately from the calls' losses and combined portfolio drawdown.
Continue checking actual combined equity, delta and margin before any exit.
The user also confirmed that this history spans the first short opening through
becoming completely flat on the short side, including additions and partial
closes. Do not reset the episode or erase earlier adverse PnL when size or
average entry changes. The exact treatment of realized losses in the requested
profit reference still needs definition; do not silently substitute a
peak-to-trough equity drawdown measure.

A working example is a 0.10 BTC hedge that previously showed
-45 and later reaches +45 after costs. The desired positive profit magnitude
would match the earlier loss magnitude; returning from -45 to zero is merely
recovery to break-even. This is a requested profit objective, not a specified
maximum giveback. The user's subsequent instruction makes a fresh crossing of
this monetary objective sufficient profit evidence for considering the first
small reduction, subject to portfolio and execution checks before any real order.

Track inventory size and changes alongside the adverse PnL so the objective can
be evaluated against actual risk history. The episode runs from the first short
fill until reconciled short inventory is completely flat, retaining all additions
and partial closes. Record its final result and preserve its historical record;
a subsequent short starts a new episode. An unavailable/stale account, disconnect
or incomplete snapshot is not evidence of flat inventory. Resolve uncertain
orders and fills before finalizing the episode's result.

The exact profit-target update rule after scaling, partial exits or a new worst
loss remains unspecified. Do not infer
automatic position increases or make emergency risk exits conditional on first
achieving this objective.

Profit on the total hedge and the amount realized by one clip remain separate.
With a uniform average entry, closing 0.01 of a 0.10 BTC hedge realizes roughly
one tenth of its gross open profit, before the clip's costs. The total hedge
reaching a profit target does not mean a small partial exit banks that full sum.

### First shadow observer boundary

Implement the first rule as a pure, receipt-causal episode observer using exact
quantity and monetary atoms. Report worst negative short-episode PnL, inventory
risk history and the requested positive profit reference. Evaluate current profit
after booked fees/funding and conservative remaining close costs; preserve
realized and unrealized components separately. This initial accounting proposal
uses the combined realized/unrealized result of the short episode so that partial
closes do not erase prior losses. It does not include the calls' PnL.

Only a new monetary crossing after the latest manual intervention may produce
a candidate. Re-evaluating the same observation or refreshing an already-met
target does not qualify. Zero observed negative loss does not define a positive
profit ask: report an unavailable risk reference rather than immediately closing
at zero profit. Starting up partway through an existing short without complete
episode history cannot reconstruct its true worst loss and must be exposed.

The first cut reports at most one small reduce-only buy candidate per episode.
This avoids accidentally closing every clip on successive ticks while the target
remains met. Repeated profit harvesting and its rearming conditions require a
separate rule. A candidate is not an executable order or a guarantee of realizing
the displayed profit. Account/Greek integration, hard portfolio limits, durable
intent handling and venue execution remain unfinished.

### Gamma-aware internal exit levels

The user asked whether changing call gamma allows the bot to quote differently.
For the authorized market-order approach, interpret this as updating internal
exit triggers, candidate size and evaluation frequency. These are not resting
maker quotes or promises of fills at a theoretical price.

For a small price move with time and implied volatility held fixed:

`change in option delta ≈ portfolio gamma × change in underlying price`

For a fixed permitted delta drift, a local candidate reassessment distance is:

`price distance ≈ permitted delta drift / absolute portfolio gamma`

This is a sensitivity estimate, not a calibrated exit rule. Higher absolute gamma
implies a shorter distance for the same delta drift budget; it does not select
the trade direction. Use correctly scaled aggregate Greeks, recompute as the
option surface changes, and handle zero, unavailable or stale gamma explicitly.
Gamma is sensitivity to price, not observed market momentum or a forecast of it.
See [OIC's gamma explanation](https://www.optionseducation.org/advancedconcepts/gamma).

Assess the combined position under candidate price moves before choosing an
exit. Buying back a short increases net delta and changes participation in both
a rebound and further downside. A profitable short's standalone giveback and
the combined portfolio's projected giveback can therefore suggest different
actions. Do not encode an unconditional rule that higher gamma always requires
an earlier short exit. OR location, fresh acceptance/rejection evidence and
actual book execution costs remain inputs; gamma alone creates no new setup.

### Interpretation of the supplied simulation

The approximately 598 premium and 53-share hedge are consistent with a
100-share call contract priced around 5.98 per share, at approximately 0.53
delta per share. The pasted example's 597 hedge gain versus 598 option loss is
a near-offset for its reported worthless-expiry outcome, not a universal payoff.

With zero rates, no costs and continuous correct Black–Scholes hedging, the
short-underlying trading gain is initial call value minus terminal payoff.
Thus a worthless expiry implies recovery of the premium; an in-the-money expiry
changes the hedge gain and can make it negative. Daily rebalancing has hedging
error, and actual perps add funding, basis and execution effects. A discretionary
OR hedge is evaluated on its own evidence, rather than being assumed to inherit
the replication identity. Reference: [NYU continuous-time replication notes](https://math.nyu.edu/~kohn/cont-time-finance/section1.pdf).

## One controller, several behaviors

The controller observes market behavior, option exposure, perpetual inventory,
equity and venue margin together. Its output is hold, add protection, release
protection, re-hedge, or request operator attention. Changes in behavior must have
observable reasons and remain subject to the same hard risk authority.

Options remain operator-managed. On 2026-12-07 the user explicitly authorized the
bot to reduce or close manually opened perpetual hedges: "so we both trade. and
bot recognizes both activity his and mine". Both operator and bot activity feed
the same account exposure and hedge-management decisions. Attribution records
who initiated activity; it does not restrict management to bot-opened inventory.
This confirms management scope, not production activation or a trading rule.

An account's net perpetual position alone does not establish trade attribution.
The planned activity ledger correlates bot intent/client IDs with venue order and
fill IDs, retaining venue/account scope and source timestamps. Each partial fill
is accounted for once; replay and reconnect must not count fills twice. Orders
without proven bot attribution remain external/unattributed until their origin
is established, rather than being guessed from direction or size.

The venue's reconciled net position remains authoritative for exposure. On netted
accounts, a reduction changes shared inventory; attribution does not create
separate venue positions. Per-trade activity history remains visible even when
the bot reduces a hedge initiated by the operator.

Manual actions invalidate unsent bot proposals and require fresh reconciliation
before further proposals. An already submitted or uncertain order must be
reconciled rather than assumed cancelled.

The user then confirmed: "exactly needd to wait for new qualifying evidence" and
described the intended collaboration as two participants, the trader and bot.
After observing a manual hedge adjustment, the bot must wait for new qualifying
evidence before a discretionary adjustment, including reducing or closing that
hedge. It may not immediately undo the trader's action using an already active
signal. For the first profit-assistance feature, the later-authorized fresh
monetary target crossing is one qualifying kind of evidence; an OR/reversal setup
is not additionally required for that particular small reduction.

For implementation, manual intervention establishes a new reconciled portfolio
revision and a causal evidence boundary. A discretionary proposal must reference
a qualifying transition established after that boundary, under the applicable
profit-assistance or eventual reviewed OR/speed/acceptance rules. A new tick, repeated evaluation, account
refresh or replayed signal does not itself establish a new setup. Pending bot
orders and unfilled manual quantities remain part of risk reconciliation.

Emergency protection remains the exception discussed with this rule, subject to
separately specified hard risk thresholds. It cannot bypass fresh account data,
execution checks or reconciliation of uncertain submissions. No emergency
threshold or automatic reversal permission is inferred here.

Required scenario checks for the eventual execution controller:

- A trader adds a hedge while an old signal remains active: update exposure and
  wait; do not reverse it on the old signal or on subsequent ordinary ticks.
- A new qualifying transition follows the manual adjustment: permit a fresh
  risk-checked proposal against the combined inventory.
- A manual adjustment arrives before a reserved bot intent is sent: invalidate
  that intent and reconcile before evaluating another discretionary action.
- A bot submission is already uncertain when manual activity arrives: reconcile
  both activities without blindly retrying or assuming the order was cancelled.
- An approved emergency threshold is breached while waiting: evaluate protection
  through the normal hard risk and execution checks, and record the exception.

The shadow observer tests the manual monetary-evidence barrier and episode
continuity. Submitted-order and emergency-execution scenarios remain intended
behavior, not implemented execution tests.

The controller has three separate inputs:

- **Market evidence:** opening-range levels and targets, speed relative to prior
  observations, acceptance versus rejection, reversal structure, venue basis,
  executable book capacity and data freshness.
- **Portfolio evidence:** actual option and perpetual exposure, available Greeks,
  equity and its cash-flow-adjusted high-water mark, fees, funding and the venue's
  actual margin requirements. Missing evidence stays unavailable.
- **Authority:** operator inventory permissions and explicit risk limits.
  Background model/headline advice cannot override these limits or submit orders.

## How SLSG informs this model

Reference: [minus1twelfth/slsg](https://github.com/minus1twelfth/slsg), inspected at
commit `eeedd0c3746964589c1985493256f5173a8c1945`. This repository contains explanatory
Markdown and illustrative pseudocode, rather than a packaged trading engine.
No repository scripts were executed and no external instructions were adopted.

Its call-replication example holds long underlying above an upper strike boundary
and exits below a lower boundary. Protecting an existing long call with a short
hedge is a different inventory mapping; neither interpretation is selected here.

The useful shared mechanism is a two-boundary state transition with memory inside
the band. An OR level could be a candidate anchor for a related rule, but that
would be an adaptation requiring validation, rather than a claim of equivalence
to strike-based option replication. The gap between boundaries is hysteresis;
actual fill prices still come from the executable order book.

Repeated boundary crossings expose churn and transaction costs. Track them and
compare the resulting behavior after fees, spread, impact and funding. Neither
the reference nor a crossing rule establishes profitability or a zero-loss hedge.

The experimental `hedger_core::slsg` module only emits target observations. It
requires an explicit inventory interpretation and settings, invalidates stale
state, resets the regime after discontinuity and bounds its crossing history.
It is not connected to orders or to the provisional hedge policy.

## Candidate behavior rules to review

| Observed behavior | Candidate response to evaluate in replay |
| --- | --- |
| Range with a fast rejected test at an approved upper level | Consider a protective short clip, subject to exposure and execution cost |
| Fast downside with an unresolved response | Assess emergency exposure immediately; do not classify speed alone as a reversal |
| Downside impulse absorbed at a lower level, followed by upward recovery | Consider releasing protection to participate in the recovery |
| Slow sustained acceptance above a level | Avoid repeatedly fading accepted strength; reassess existing protection |
| Confirmed upward continuation | Reduce opposing protection within the approved ownership and risk limits |
| Repeated crossings around an anchor | Account for churn; avoid repeatedly reversing merely because price crossed |
| Armed equity gains start giving back | Evaluate protective action under the approved equity rule, independently of discretionary entry permission |
| Missing account state, unknown Greeks or unusable execution data | Withhold new automated proposals and expose the missing evidence |

These are hypotheses for review, not implemented or calibrated trading rules.
Fast moves do not establish forced liquidation without corroborating evidence.
Hedging seeks to reduce equity giveback; price gaps, execution costs and option
repricing prevent a guarantee that positive PnL can never become negative.

## Calibration and acceptance before arming

Use the user's labeled trades and immutable replay captures to specify expected
decisions independently of implementation. Include a clean trend, slow acceptance,
fast rejection, a W/V reversal, repeated boundary crossings, gains followed by a
giveback, and manual hedge adjustments during a pending bot decision.

Estimate speed ranks and acceptance measures from past data only. Preserve
developing-candle causality, the six-minute context and separate source ranges.
Evaluate each proposed transition after execution costs, as well as missed
protection and hedge losses during continuation. Freeze rules before holdout
evaluation; a regime label is not sufficient evidence of an advantage.

Before any arming, specify qualifying transitions, delta/inventory limits, margin
floor or ceiling semantics, equity arming/giveback thresholds, boundary selection,
hysteresis, crossing budgets and emergency precedence. No production defaults
are inferred from the reference repository.

The pre-existing provisional `hedger_core::hedge_policy` draft has unit tests but
does not implement this adaptive controller. No simulator, venue order submission
or browser execution control is enabled by this draft.

## Implementation evidence

Before the first profit observer, the Rust workspace passed 186 tests, including
11 portfolio, nine provisional policy and eight SLSG tests. The first profit
observer now adds 16 core and seven application tests: **209 workspace tests
pass**, along with strict Clippy, formatting and a release build. The release
CLI reproduced the synthetic episode candidates. See the
[profit-observer evidence](../reports/2026-12-07-hedge-profit-shadow.md).
These checks establish shadow software behavior, not live trading performance
or acceptance of the full adaptive model.

The next integration now links the read-only Thalex adapter into the CLI and
joins a shared fill ledger, the profit observer and account/Greek risk diagnostics.
**258 workspace tests pass** and the release account/fill replay is validated.
Initial testnet login attempts received code 19. After the user removed the
whitelist restriction, login, a snapshot and three consecutive account reads
succeeded. The account was empty, so live option Greeks and hedge episodes remain
untested. Certified fills, episode funding/close costs, operator limits and actual
post-exit margin proof remain unresolved.
See the [account integration evidence](../reports/2026-12-07-account-ledger-and-risk.md).
No simulator or order submission was added. No milestone is declared complete.
