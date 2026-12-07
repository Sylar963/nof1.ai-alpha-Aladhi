# Synthetic account and executed-fill reconciliation

These are invented observations for testing the shared pipeline, with explicit
complete fill watermarks. They are not Thalex history records, actual prices,
recommended risk limits or proof of live account synchronization.

The fixture starts flat, sells 0.10 BTC at 100,000, observes a 100,450 mark
(-45 USD), returns to break-even and reaches a 99,550 mark (+45 USD). Row 4
produces one 0.01 BTC shadow buyback candidate. A manual 0.01 BTC partial close
realizes 4.50 USD and retains 40.50 USD unrealized. An addition preserves the
episode. The final buy closes the whole short and yields 52.50 USD gross trade
PnL across the episode. Fees, funding and close costs are explicitly zero in
this illustrative case; missing values are tested separately.

The supplied Greeks are diagnostic fixture values, not an option pricing model.
The optional risk limits permit its delta stress, but the assessment remains
unavailable because no candidate-specific post-fill margin calculation exists.
Without the limits file it instead reports `missing_limits`. No orders are sent.

```bash
rust/target/release/paradex-hedger account-profit-replay \
  --profit-config rust/fixtures/profit-assist/v2/config.json \
  --risk-limits rust/fixtures/profit-assist/v2/risk-limits.json \
  --input rust/fixtures/profit-assist/v2/account-ledger.ndjson \
  --output /tmp/account-profit-shadow.ndjson
```
