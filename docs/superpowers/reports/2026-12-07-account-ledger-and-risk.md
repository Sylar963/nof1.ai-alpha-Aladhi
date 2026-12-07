# Read-only account, executed-fill ledger and profit-exit risk integration

Date: 2026-12-07, America/Los_Angeles.
Status: **Shadow integration validated offline; read-only testnet connectivity
verified after the user removed the whitelist restriction.**
Reference HEAD: `d0a890f`, with uncommitted workspace changes.

## Implemented

The shared `hedge_ledger` derives short-episode trade PnL from exact executed
fills using bounded FIFO lots. It retains realized and unrealized components,
fees and signed episode funding, stable fill IDs and manual/bot/unknown origin.
It requires a certified flat baseline and fill watermark, reconciles against the
account's actual position and withholds complete history after missing evidence.
Identical partial fills do not count twice. Unknown activity requires fresh
evidence as manual intervention would; it is not attributed to this bot.

One account frame cannot represent a closed episode and a newly opened short
between snapshots. Such a batch reports `unobserved_flat_boundary` rather than
transferring the old episode's drawdown to the new one. Raw fills remain in the
report for explicit boundary replay. Funding, fees or valuation inputs missing
from a record remain unavailable rather than becoming zero.

The shared exit assessment computes post-buyback net delta and local gamma
stress against explicitly supplied limits. Current venue margin and a
candidate-bound post-exit margin projection are separate inputs. Missing limits,
Greeks, freshness, reconciled position or projected margin prevent a complete
risk result. The assessment is a diagnostic, not an order authorization.

The application joins account reconciliation, the fill ledger, the profit
observer and risk diagnostics through `account-profit-replay`. Monetary and
quantity accounting stays in integer atoms; diagnostic Greek inputs retain
validated finite floating-point measurements. A snapshot's position must agree
with the inventory used for portfolio Greeks before it supplies risk evidence.
Account payload decoding now supports fractional Greeks together with the
workspace's exact-decimal JSON mode, preserving the existing serialized schema.

Read-only `account-credentials`, `account-snapshot` and `account-watch` commands
link the native Thalex testnet adapter into the executable. The adapter reads
account breakdown, open orders, bounded perpetual trade/daily-mark history,
instrument metadata and book/ticker data, plus option Greeks. It retains raw
native evidence and per-component timing. Local receipts use one monotonic clock
across reconnects; source publication age uses separate wall-clock evidence.
Reconnect failures publish explicit invalidation observations. Reports are
owner-only and never overwrite existing files. Watch output is capped at 128 MiB.

## Validation

- **258 workspace tests passed:** 132 core and 126 application tests.
- Strict Clippy across all targets passed with warnings denied.
- Formatting and locked offline release build passed.
- The release CLI ran the seven-row synthetic account/fill fixture end to end.
  Row 4 proposed one 0.01 BTC buyback after the prior -45 USD hedge loss reached
  +45 USD profit. A manual partial close retained 4.50 USD realized and 40.50 USD
  unrealized. An addition preserved the episode. Fully closing the short
  archived 52.50 USD gross trade profit under the fixture's zero-cost assumptions.
- With the illustrative limits, diagnostics showed post-buyback delta of 0.41,
  while the risk result remained `unavailable/projected_margin`. Without limits
  it was `unavailable/missing_limits`. Neither path enables orders.
- Removing fill completeness from the fixture withheld all profit candidates.
- Tests also cover signed gamma stress, current-versus-projected margin changes,
  exact candidate binding, duplicates, malformed/private config, missing native
  fields, stale/future marks, history truncation and reconnects.

Local evidence (synthetic data only):

- `data/research/account-shadow-20261207/run-6v0n00gn/ledger-risk.ndjson`
- `data/research/account-shadow-20261207/run-6v0n00gn/without-limits.ndjson`
- `data/research/account-shadow-20261207/run-6v0n00gn/incomplete-report.ndjson`
- `data/research/account-shadow-20261207/run-6v0n00gn/validation.json`

| Artifact | SHA-256 |
| --- | --- |
| Release executable | `a7a1d4585922d6b7c3949dd0f69a64012de06474fd17dca0be71f471d24c1b3c` |
| Account/fill fixture | `355fd002132f5bded4b9a90f8458fa09f410a56bc5f310ce34a4366b210c014c` |
| Account/risk replay | `5b6e7e7013554f049e5d945506e11a9bec0c5d7b75b33e3cb4e95621c0873f90` |

## Actual testnet attempts

Credential-presence checks found all three required settings. No process
environment values override the supplied dotenv file. The Rust command reached
the testnet WebSocket endpoint, but `public/login` was rejected with code **19**.
A separate diagnostic using the reference RS512 JWT protocol and the same
configured account also received code 19. No portfolio was read and no account
snapshot was published. No token, key material or account identifier was printed.
The exact reason for rejection is not established by this numeric code alone.

The user has been asked to verify that the configured key ID, RSA key file and
account belong to the same active Thalex testnet account. Production was not
attempted and the dotenv file was not changed.

The user identified the whitelist restriction and removed it. A subsequent
release-executable snapshot succeeded, followed by a bounded watch containing
three consecutive snapshots. Each reconciled account view was `ready`, sequences
were 1/2/3 and local receipts increased monotonically. Both the snapshot and watch
showed zero positions and zero open orders in the configured testnet account.
Perpetual metadata, ticker and book reads succeeded; the bounded trade and
daily-mark histories were exhausted with no trade rows. Reports remained mode
0600. No orders were submitted and no secrets or account identifiers were printed.

Retest evidence:

- `data/research/account-shadow-20261207/whitelist-retest-vo590wsh/snapshot.json`
- `data/research/account-shadow-20261207/whitelist-retest-vo590wsh/watch.ndjson`
- `data/research/account-shadow-20261207/whitelist-retest-vo590wsh/validation.json`

Snapshot SHA-256: `e6eada925c6429b6862969000d0823f06ea2c94ac155ed08e0a31ee9fb76faaa`.
Watch SHA-256: `8ffc43fcb476f00944193a8dc2394bc5771385347737676c9205f4948b84e241`.

## Remaining before real portfolio comparison or execution

Authentication and empty-account reads are now verified. Live option Greeks and
hedge-episode accounting remain untested because the observed account was flat.
Thalex's paginated trade history can lag: page exhaustion does not certify a
real-time fill watermark or prove that intervening round trips are present.
The optional live profit bridge therefore reports incomplete fill evidence;
it does not silently promote polling data to a complete hedge episode. Certified
private fill-stream synchronization, attributable episode funding and a bounded
close-cost estimate remain necessary for live profit eligibility.

The venue's `required_margin_for_order` describes a hypothetical inserted order;
it is not treated as a proven post-fill collateral projection. Projected margin
remains unavailable in this integration. Operator limits are also still unset.
Daily-mark cash accounting and overlapping option-premium recovery allocation
remain separate from this entry-price/FIFO trade-PnL ledger.

Private ingestion is currently implemented for Thalex testnet. Paradex uses the
same shared domain and risk interfaces but its private adapter remains unfinished.
The current polling tool is not a validated 350 ms execution feed. Durable order
intents, submission, restart reconciliation, browser controls and broader adaptive
trading remain incomplete. M2's previously recorded sparse Paradex warmup caveat
also remains. No migration milestone or numbered phase is declared complete.

Protocol references: [official Thalex Python SDK](https://github.com/thalextech/thalex_py)
and [Thalex API documentation](https://thalex.com/docs/).
