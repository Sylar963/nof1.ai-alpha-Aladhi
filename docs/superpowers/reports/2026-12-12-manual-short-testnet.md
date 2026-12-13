# Thalex testnet · First manual short ownership test

December 12, 2026 · BTC-PERPETUAL · Rust dashboard

**Ready for a supervised accounting test.** The read-only check found an existing
open fill eligible for review. Start there if it is still visible and you recognize
it. You do not need to place an order to test ownership.

## Start the release

From the repository root, stop the previous dashboard with Ctrl+C in its terminal
if it is running. Use the same working directory and journal for each restart.

```bash
ADVISOR_ENABLED=false ./run-bot.sh --no-open
```

Open [the local dashboard](http://127.0.0.1:8787). This launch isolates accounting
from paid advisor calls. The explicit cover command remains available with valid
testnet credentials. Automatic entries, profit taking and emergency execution
are disabled. Do not run two writers against the same journal.

## Check the charts before reviewing a fill

1. Check both Binance status labels. Compare the current BTCUSDT candle with
   the same Binance market and interval. Switch rapidly from 1m through 15m
   and back to 6m. The selected timeframe and candles must agree.
2. Enable OR, Targets and Fit levels. Verify the 20:00–20:15 Tijuana high and
   low against the 15 one-minute candles. They must stay unchanged across chart
   intervals. Spot OR deliberately changes the reference market.
3. Open Indices and Basis. Compare the displayed premium or discount to the
   two closes. Try all four Z-scores and the ±2σ overlay. Blank warmup and gap
   periods are expected. Check that both feeds show stream. Foreground chart
   requests should be about 500 ms apart. REST indicates a five-second fallback.
   The Z-scores still measure candle changes. Never use them as tick triggers.
4. Hover over historical candles. Check the equity and net delta readouts
   against the account history when it exists. Move over a data gap and
   verify that the chart does not invent a balance. Try the 30m and 1d views.
5. Toggle the defensive band. Only the plot should change. Check that the
   short gauge reads the filled position against 0.10 BTC. Inspect recent
   fills against the B and S markers, using Thalex execution prices in USD.
6. Expand and restore the chart. Switch between Commands and AI Chat without
   entering an order. Confirm automatic trading remains disabled.

## What to check

| Step | Action | Expected result |
| --- | --- | --- |
| 1 · Baseline | Verify the Thalex testnet account and compare the BTC perpetual position with the venue. | Account and activity are live, equity is present, journal is durable, reconciliation is matched. Wait if feeds are stale or orders are pending. |
| 2 · Record | In **Current hedge episode**, note signed inventory, Manual, Bot, Unattributed, fees, gross realized P&L and worst observed P&L. | The three positive short balances sum to the magnitude of the short. An unknown fill stays unattributed. |
| 3 · Identify | Compare the oldest offered sell with your Thalex history using browser-local time, opening price, original amount and remaining quantity. | Only your own verified sell qualifies. If it is ambiguous, stop. There is no bulk assignment or undo control. |
| 4 · Confirm | Select **Mark as my short** and confirm once. Wait for the next snapshot. | Manual increases by the remaining amount. Unattributed falls by exactly that amount. Bot, signed inventory, fees, realized P&L and venue order count stay unchanged in the absence of other fills. Marks, equity and drawdown can move with price. |
| 5 · Repeat and restart | Check the next fill separately if there is one. Restart using the same command and wait for a fresh account and history match. | The same fill cannot be counted twice. During recovery the breakdown is hidden. A matching rebuilt opening restores the declaration. A different sell requires its own confirmation. |

**Example.** If you opened 0.03 BTC and already covered 0.01 BTC, only 0.02 BTC
moves to Manual. Recent activity may still show an unknown exchange origin.
Your declaration applies to the open FIFO balance and does not rewrite exchange evidence.

## Optional second test involving an actual testnet order

Skip this section to keep the test observational. If you independently choose to
reduce an existing testnet short, check available margin, delta, book and pending
orders first. The manual command does not enforce the future automatic risk policy.

1. With at least 0.01 BTC short, entering `cover 0.01 BTC` in **Commands** requests
   one real testnet reduce-only market buy. Never repeat a request with an uncertain outcome.
2. Compare the executed quantity and price with Thalex. A partial fill reduces the
   oldest short lots by the actual filled quantity. A zero fill changes no inventory.
   A matching reconciled dashboard receipt should show **manual (desk)** in Recent activity.
3. Compare gross realized P&L and fees separately. Check **Last closed hedge** when flat.
   Archived results exclude funding. Historical reconstruction cannot recover
   unobserved drawdown.
4. If existing exposure crosses 0.10 BTC, watch the threshold note. It appears
   at or above 0.10 BTC of combined filled shorts and clears below it. No need to
   increase exposure to test this. The offline policy also counts pending sells.
   The note never enables orders.

## Stop conditions and evidence to keep

Stop on account mismatch, stale data, journal failure, conflicting fills, an
unexpected order, or a missing or duplicated balance. If a confirmation reports
changed evidence, review the new lot from scratch. After a timeout, inspect the
dashboard and venue before taking any further action.

Record local time, original and remaining BTC, before/after owner balances,
gross realized P&L, fees, observed result after restart, and any error message.
Redact account identifiers and credentials. Never share the raw private journal.

## Validation performed

- 513 Rust tests and 29 browser-side tests passed. Release build, strict
  workspace Clippy, formatting and whitespace checks passed.
- A separate browser check displayed both public feeds and authenticated
  equity and delta samples, tested interval switching and checked desktop
  and narrow layouts. No real order or ownership request was sent.
- Synthetic Chrome check confirmed the button submits a single ownership request.
  Journal tests covered partial covers, stale and repeated confirmation, replay,
  matching history recovery and a new unassigned sell.
- A separate read-only Thalex testnet session with a temporary journal showed
  live account and activity, available equity, durable accounting, matched
  inventory and an eligible review. AI and automatic trading were off.
- No live declaration or order was submitted. Live confirmation, persistence
  against your usual journal, and optional order behavior remain operator checks.
  This test does not validate autonomous trading, strategy returns or 350 ms latency.
