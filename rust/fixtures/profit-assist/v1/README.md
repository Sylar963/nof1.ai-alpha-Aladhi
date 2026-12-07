# Synthetic short-hedge profit episodes

These observations are constructed test cases, not exchange records. The account,
lot limits, timestamps, close costs and PnL are illustrative. They are not live
settings or evidence that venue reconciliation works.

Quantity atoms are 1e-9 BTC; quote atoms are 1e-6 USD. A 0.10 BTC short first
shows -45 USD marked PnL. Returning to zero is insufficient. At +45 USD marked
PnL, the assumed one-dollar close cost leaves only +44 USD, also insufficient.
At +46 USD marked PnL, the remaining close cost leaves +45 USD, matching its
earlier loss magnitude. Only then does the observer report the first 0.01 BTC
reduce-only buy candidate (row 5).

Subsequent profitable observations, a synthetic partial close and a manual
addition remain in the same episode and produce no further candidates in this
first-cut observer. Row 9 confirms flat and archives that episode. A second
episode then incurs -10 USD marked PnL and reaches +10 USD after close costs,
producing another candidate at row 11.

The partial close is supplied as hypothetical reconciled account evidence. The
CLI does not execute a proposal, simulate its fill or infer fills from prices.

Run from the repository root after building the Rust executable:

```bash
rust/target/release/paradex-hedger profit-replay \
  --config rust/fixtures/profit-assist/v1/config.json \
  --input rust/fixtures/profit-assist/v1/observations.ndjson \
  --output /tmp/hedge-profit-shadow.ndjson
```

The destination must be new. Reports are published atomically with Unix owner-only
permissions. Every output row is marked `shadow_only` and includes the input
observation, separate realized/unrealized amounts, observer result and target
(when available). Candidates are not orders. Source-state errors are reported as
unavailable rows; later confirmed flat can establish a new complete baseline.
