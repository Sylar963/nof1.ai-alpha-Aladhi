# Manual option trade review and Greek completion

Date: 2026-12-07, America/Los_Angeles.
Status: **Two manual testnet option executions and current inventory verified;
derived Greeks checked against the user's UI screenshot. No automated orders.**

## Findings and change

The configured testnet account now has two long BTC call positions. The returned
bounded account-wide execution history contains their two buys. No BTC perpetual
fills or current short position were found in the captured window. Exact entries,
fees, quantities and the private review are retained in owner-only local files,
rather than copied into repository documentation.

Previously, private history capture was filtered to BTC perpetuals, so it could
not review those option executions. Snapshots now retain an additional bounded
account-wide trade history while keeping the separate perpetual-only history
used by the hedge normalizer. Filtering and pagination tests cover both scopes.

The user's screenshot showed nonzero cash gamma, vega and theta, despite gamma
being rounded to 0.0000. Live `public/ticker` reads confirmed that the endpoint
currently returns delta, IV, index and forward, but lacks gamma, vega and theta.
Native account-position rows also lacked those sensitivities. The previous
adapter was expecting unavailable native fields, rather than calculating them.

The new pure Rust `option_greeks` module implements zero-discount Black–76
forward pricing and sensitivities for a European option. The adapter retains
native delta and calculates missing gamma, vega and theta from the ticker's
forward, IV and mark timestamp, and the contract's strike, right and exact expiry.
The year has 365.25 days, vega is per one volatility percentage point, and theta
is per calendar day. Native/model delta agreement within 1e-4 checks the
convention against the rounded venue IV before using the calculated fields.

Every sensitivity is labeled with its source. Raw ticker/instrument evidence,
timestamps and calculation inputs are preserved; stale marks, absent inputs,
expired options or a delta mismatch do not gain derived sensitivities. Model
status is distinct from mark freshness at completed snapshot time. These are
explicit model estimates, not new exchange-published gamma fields.

The watch additionally exposes BTC cash delta and cash gamma, using the index
and full-precision aggregate sensitivities. The cash-gamma convention is
`gamma * index^2 * 0.01`; vega/theta retain their explicit units. A small positive
gamma is never changed to zero merely because a UI would round it to four decimals.

## Validation

- All **266 workspace tests passed**: 136 core, 130 application.
- Strict Clippy passed with warnings denied; formatting passed.
- Model tests include known ATM values, call/put parity, finite differences and
  invalid/expired inputs. Adapter tests cover native/model source separation,
  missing inputs and delta mismatch. Account-wide history has a scope regression.
- Two actual read-only account updates supplied fresh Greeks for both positions.
  Their model cash-gamma, vega and daily theta rounded to the user's displayed
  values. Current precise values and their pricing inputs are in the private
  review; price-sensitive values are not assumed constant across captures.
- No perp hedge episode, drawdown history or profit-taking exit was validated:
  the returned activity consists of option purchases.

Private local evidence:

- `data/research/account-shadow-20261207/manual-trades-review-78dq2nmv/snapshot.json`
- `data/research/account-shadow-20261207/manual-trades-review-78dq2nmv/greeks-watch.ndjson`
- `data/research/account-shadow-20261207/manual-trades-review-78dq2nmv/manual-review.json`

## Launch boundary

The Rust account observer is launched from the CLI with `account-watch`. The
legacy desktop launcher still starts the Python application; it does not control
the Rust observer. Live browser integration, certified private fill continuity,
episode costs/funding, operator limits, actual post-exit margin and order
execution remain unfinished. No trading activation follows from these tests.

Primary references: [Thalex's portfolio-Greeks explanation](https://support.thalex.com/hc/en-us/articles/8778601002641-Where-can-I-find-the-portfolio-Greeks),
[official published Greeks tool](https://thalextech.github.io/greeks/),
and [official API SDK](https://github.com/thalextech/thalex_py).
