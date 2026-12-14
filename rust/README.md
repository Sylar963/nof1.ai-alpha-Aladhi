# Paradex Rust backend: M0–M1 and M2 in progress

This workspace implements offline measurement and the first read-only public
feed capture slice of the Rust migration, plus a shadow-only short-hedge profit
observer. Explicit account commands can load Thalex testnet credentials for
read-only access. The dashboard supports manual testnet market sells and reduce-only
buys. The `testnet-cover-once` CLI supports only the fixed reduce-only buy. Rust
serves the live browser dashboard and can connect its advisory worker to
OpenRouter. The executable runs without Python, and existing replay assets and
running Python collectors remain separate.

## Continuous portfolio recording on Linux

The testnet recorder owns Thalex connections, accounting, the optional AI
advisor and the existing explicit manual order controls. The dashboard serves
the embedded UI and forwards API requests over a private Unix socket.
Only the dashboard listens on TCP, at `127.0.0.1:8787` by default.
Both processes must use the same user, socket and browser address.
Only the recorder reads the environment file. Auto exits start disarmed on each recorder launch.

From the project root, stop any combined observer using this journal first.
Run in separate terminals, starting the recorder first.

```bash
./run-bot.sh recorder
./run-bot.sh dashboard
```

Stop and relaunch only the dashboard for UI updates. The recorder keeps
running while the dashboard is down. Use the combined launcher below for
short sessions if desired. To run isolated demos, add `--demo` to the
recorder and pass the same separate `--socket` and `--listen` to both.
The default socket is `data/hedger/recorder.sock` in a private 0700 directory.
A second writer cannot take the journal or socket lock.

### DigitalOcean or local systemd

Use a dedicated unprivileged Linux user, local persistent disk and a private
checkout at `~/nof1.ai-alpha-Aladhi`. Adjust both unit paths for another
location. Provision the existing testnet environment file and private key
with 0600 permissions. Build with the project's Rust toolchain on the target
machine. The SQLite library is bundled. The optional SQLite CLI is useful
for read-only queries.

```bash
(cd rust && cargo build --release --locked -p paradex-hedger)
mkdir -p ~/.config/systemd/user
install -m 0644 deploy/systemd/hedge-*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now hedge-recorder.service hedge-dashboard.service
systemctl --user status hedge-recorder.service hedge-dashboard.service
journalctl --user -u hedge-recorder.service -n 30
```

For unattended startup after reboot and logout, enable lingering for the
service user on the host with `sudo loginctl enable-linger "$USER"`.
For a remote machine use an SSH tunnel from the workstation.

```bash
ssh -N -L 8787:127.0.0.1:8787 user@your-droplet
```

Open `http://127.0.0.1:8787/`. Keep this trading UI on loopback.
After building a new UI, use `systemctl --user restart hedge-dashboard.service`.
Backend updates require a separate recorder restart and can leave an
observation gap. A fatal persistence error exits the recorder so systemd
can restart it. Repeated failures reach the service start limit. Check the
logs and free space before restarting.

### Storage and recovery

- The journal is the recovery source. The first file stays at
  `data/hedger/episode-journal.ndjson`. Subsequent files end in
  `.part-00000001`, `.part-00000002` and so on. Sequence and SHA-256 links
  continue across files. Startup streams and validates the entire chain
  before starting account reads. Startup time grows with retained history.
- `data/hedger/episode-journal.ndjson.sqlite3` holds one portfolio row per
  durable account snapshot, including snapshots before the migration when
  the journal contains the necessary evidence. It also indexes interruptions.
  A SQLite transaction updates the data and journal checkpoint together.
  On startup, a missing database is built from the journal. A matching
  checkpoint resumes indexing. A mismatched or ahead checkpoint blocks
  accounting. No historical values are invented for periods without readings.
- Charts retain their ten-second, 48-hour display window. The SQL data
  continues beyond that window. Monetary columns use millionths of a USD,
  `short_nbtc` uses billionths of BTC and `net_delta` uses BTC. Unavailable
  readings are NULL. Marked hedge P&L covers a reconciled, fresh active
  episode and excludes funding and prospective close costs. Session counters
  and per-snapshot P&L are levels and must not be summed across time.

```bash
sqlite3 -readonly data/hedger/episode-journal.ndjson.sqlite3 \
  "SELECT datetime(time_ns/1000000000,'unixepoch') AS utc,
          equity_micros/1e6 AS equity, hedge_pnl_micros/1e6 AS hedge_pnl,
          net_delta, required_margin_micros/1e6 AS required_margin
   FROM portfolio ORDER BY seq DESC LIMIT 10;"
du -sh data/hedger
df -h data/hedger
```

Rotation keeps every segment. Monitor disk space. Use encrypted off-host
backups and periodically test restoring them. For a consistent offline copy
stop the recorder, copy the journal and all numbered files, SQLite including
any WAL and SHM sidecars, advisor audit and testnet order receipts, preserving
private modes. Exclude the socket and lock file. Restart the recorder after
the copy. A live SQLite backup alone cannot restore the accounting journal.
To move from local to server, stop the old writer before copying and start
only the destination recorder. Never run both observers on the same account
as independent writers.

## Launch the live dashboard

From the repository root:

```bash
./run-bot.sh
```

The launcher builds the locked release executable, reads credentials from `.env`
inside Rust, and opens `http://127.0.0.1:8787/`. It never sources `.env` as shell
code and never starts Python or NiceGUI. Process environment settings take
precedence over the explicit environment file. The launcher runs the observer
from the project root, so a relative `THALEX_PRIVATE_KEY_PATH` resolves there.
Absolute private-key paths and `~/...` also work.

The currently supported private venue is **Thalex testnet**. Required settings
are `THALEX_NETWORK=testnet`, `THALEX_KEY_ID`, and `THALEX_PRIVATE_KEY_PATH`;
`THALEX_ACCOUNT` optionally pins the account. Neither settings nor key contents
are sent to the browser. Invalid credentials leave the dashboard available with
an error status so configuration can be corrected before restarting.

```bash
./run-bot.sh --demo                         # explicitly synthetic offline preview
./run-bot.sh --no-open                      # print URL without opening a browser
./run-bot.sh --env-file /absolute/config.env --listen 127.0.0.1:8788
./run-bot.sh --no-open --duration 30         # bounded connection check; no order without a command
```

The server binds only to a loopback address. Open the exact printed URL (the
Host/Origin guard deliberately rejects aliases). `serve --help` documents the
CLI; `--poll-ms` accepts 1000–60000 ms and defaults to 2000 ms. The browser polls
`GET /api/live/state` every 500 ms; full account reads run on a separate task
and private trade/order activity uses an independent authenticated WebSocket.
These polling intervals are observation cadence, not execution latency claims.
Ctrl-C stops observation; it does not undo an already submitted order.

### Venue indices and trades

Open **Indices** to compare BTC, ETH, SOL, NVDA and TSLA. **Paradex index**
also plots the BTC underlying on the main chart. This overlay uses the last
locally received index in each candle since startup, with no historical backfill.
The watchlist is public and read-only. Portfolio, advisor and order controls
remain scoped to BTC.

To change the list, pass base symbols to the live server or recorder.

```bash
./run-bot.sh --venue-tickers BTC,ETH,SOL,AAPL,NVDA,TSLA
```

BTC is always included. The limit is 12 distinct base symbols. Use matching
uppercase alphanumeric symbols after verifying that they refer to the same
underlying and units on both venues. The adapter pairs Paradex
`<BASE>-USD-PERP` market summary underlying prices with Binance `<BASE>USDT`
perpetual index prices. Thalex testnet adds `price_index.BTCUSD` and
`price_index.ETHUSD` only. A missing feed can remain at Waiting. These are
perpetual reference prices, including for equity-linked contracts.
No options chains or cash equity quotes are requested.

- The signed change beside each index is in basis points from the last
  sample at or before the common 10-second cutoff. The spread is
  `10000 × (Paradex / Binance − 1)` without a USD/USDT conversion.
- First +1 bp and First −1 bp compare each index against its own baseline.
  They show the first locally observed crossing in each direction and the
  delay to the next qualifying venue. At least two warmed-up indices are
  required. A single crossing is unconfirmed. Feed cadence and transport
  delays affect the order, so it cannot establish which trade caused a move.
- The trade line shows the latest Binance aggregate trade or Paradex FILL/RPI
  print received within ten seconds, including side, quantity, price and age.
  Indices expire after three seconds. Disconnects clear timing and trade data.
  A new continuous window is required after a gap. Demo makes no subscriptions.

### Chart workspace

The live dashboard independently reads public Binance BTCUSDT spot and USDⓈ-M
perpetual one-minute candles over HTTPS. It seeds up to 3,000 minutes per market,
then updates developing candles from public aggregate trade WebSockets.
The foreground chart requests the latest two bars every 500 ms and refreshes
full history and range levels every five seconds. HTTPS reconciles candles
every five seconds and provides the fallback labeled REST when the stream
has no fresh trades. These feeds supply chart and shadow observations. Account credentials
never go to Binance. The synthetic `--demo` workspace performs no live requests.

- Select 1m, 3m, 6m (default), 15m or 1h. Drag to pan, scroll or use +/− to
  zoom, and double-click or choose Latest to follow price. Expand moves the
  portfolio and commands below the chart. Layout preferences stay in this browser.
- OR and Targets use the core levels from 20:00–20:15 America/Tijuana.
  Spot OR selects the independent spot range. Fit levels includes off-screen
  targets in the price scale. A complete range needs all 15 minute candles.
- Indices also shows BTC spot, perpetual and Paradex index lines. Positive basis means
  the perpetual is above spot. Basis is measured in bps of spot. Thalex
  USD overlays are unconverted and independent of the Binance USDT basis.
- The four Z-scores use 30 consecutive chart bars including the developing
  bar and population standard deviation. Price is the close. Velocity is
  the change from the previous close in bps. Acceleration is the difference
  between consecutive velocity values. Gaps restart the warmup. Flat windows
  have no Z-score. These statistics do not drive the execution policy.
- Portfolio history is read from the authenticated account's durable episode
  snapshots. The server keeps the last observation per ten-second bucket for
  up to 48 hours. Marked hedge P&L is available for reconciled active shorts
  with known fees and excludes funding and close costs. Average entry excludes
  costs. Fills combine current BTC perpetual activity with the newest 2,048
  execution IDs from the last 48 hours of the authenticated Thalex journal,
  limited to visible candles. SQLite backfills the executions index from older
  journals on first startup. Full chart refreshes read it every five seconds.
  A marker starts with B (buy) or S (sell), followed by M (manual), A (bot)
  or ? (unconfirmed). Desk orders are manual. Conflicting executions are
  hidden. Hover or tap for execution time, quantity, price and known fee.
  Stale or missing account history cannot be reconstructed from Binance candles.
  Amber shading marks journaled interruptions, observer restarts or more
  than 75 seconds between snapshots. The portfolio note describes the longest
  break in view or the break under the cursor. Times use America/Tijuana.
  Keep the observer running for continuous recording. Closing the browser
  alone does not stop it.
- **News**, **Macro**, **AI notes** and **Adverse** toggle independent chart markers.
  Open **Chart events** for the latest 100 events in view. Hover or tap a
  marker to inspect it. These overlays have no order authority.
  - **N** shows Oggregator reports at local receipt time. Expand the wire
    to see publisher, publication time, provider classification and revision.
    The wire displays up to 20 distinct reports from the latest 100 deliveries
    within 48 hours. Only the latest revision appears. Storage keeps all revisions.
  - **M** shows scheduled events entered in UTC under **Manual calendar**.
    The browser keeps up to 128 entries locally and highlights the next event
    five minutes before its scheduled time. Chart labels use Tijuana time.
    This calendar has no live headline provider.
  - **AI** uses publication times from the current advisor thread. Expired or
    disconnected responses appear as historical. User messages stay off the chart.
  - **!** marks the first retained Thalex mark at least 10 bp above a sell or
    below a buy within 60 seconds after the fill. The live warning expires at
    the end of that window. This measures price movement, excluding fees.
    Ten-second sampling can miss moves or replace an earlier observation.
    Records without exchange mark timestamps and samples flagged with gaps
    are excluded. Restart the recorder and dashboard together after upgrading.
- **2D OR** is on by default and works without a position. It compares the
  current and previous Tijuana opening-range sessions separately for spot
  and perpetual. High is the highest U1–U4 price reached on a completed
  six-minute close after its own opening range. Projected maps the highest
  number reached to today's range. The indicator waits for continuous minute
  data and a finished opening range. It pulses within 4 bps on either side
  using the live trade stream. BOTH LEVELS requires two distinct prices in
  range simultaneously. REST fallback and demo feeds never flash. The
  readout stays live while panning, with lines only on the latest view.
  It is independent of the post-cover Review signal and sends no orders.
- **Shadow** replays journal evidence using the current rules. It displays
  up to 4,096 changes in the active short assessment over 48 hours. It uses the journal before ten-second chart
  sampling. Cover indicates a recovery crossing, Scalp a profitable reclaim,
  Defense a loss-taking half-cover and Review a manual re-short alert.
  Hold indicates a waiting condition and Blocked a failed check. Hover, tap or use the arrows to
  inspect a change. Latest follows the last change in the visible time range.
  The full exit estimate covers the whole episode. Clip P&L shows the
  incremental simulated buyback result. The timeline never sends orders.
- **Net BE** and **Recovery** are optional Thalex BTC-PERPETUAL best-ask
  estimates in USD for closing the entire observed short. Net BE targets zero
  net episode P&L. Recovery targets a profit equal to the magnitude of the
  worst observed negative net mark for that short. Recovery stays blank until
  a loss is observed. Both exclude the option premium and option P&L.
  Partial covers retain the episode's realized results and observed drawdown.
- Rust starts with the whole-close FIFO estimate including paid fees and
  attributed funding. It shifts all consumed asks by the same price change,
  preserves their quantities, holds the fee index fixed and recomputes the
  conservative exit fee at each trial price. The displayed best ask is rounded
  down to a venue tick. Unavailable funding, missing fees, insufficient depth
  or stale evidence can leave the estimates blank. The price estimates neither
  indicate executable size at that price nor authorize a trade.
- Dashed lines are current estimates. Step lines use the recorded ten-second
  samples reconstructed from journal evidence. Hover for a historical readout.
  Arrows indicate levels beyond the Binance USDT scale. **Fit levels** adds
  the selected hedge estimates to the price scale without converting currencies.
- The ±0.001 BTC band is a defensive reference. The short inventory gauge
  uses the shared 0.10 BTC add threshold. Neither control changes order settings.

Run `node src/gui/live_web/charts.test.js` for the chart utility tests and
`node src/gui/live_web/app.js --self-test` for dashboard controls.

The dashboard shows equity, margin, native P&L, backend-computed portfolio and
position Greeks, recent fills, data freshness, hedge inventory, and readiness.
For Thalex, equity uses the native `margin` balance (collateral plus unsettled
P&L), as defined in [Thalex's margin documentation](https://thalex.com/trading-information/portfolio-margin).
It remains distinct from available margin and cash-flow-adjusted equity.
Native and calculated Black ’76 Greeks are labeled. Unknown amounts stay
unavailable; stale observations are retained and labeled. Activity is bounded
to the latest 200 distinct native trade identities and merged across stream and
history. A new server instance resets browser revision ordering safely.

**Auto exits start off.** The command bar supports these whole phrases:

| Command | Action |
| --- | --- |
| `help` | List supported commands |
| `auto exits on` / `auto exits off` | Arm or disarm testnet profit-taking for this recorder session |
| `status` | Show connection status |
| `show portfolio` / `show positions` | Navigate to current positions |
| `show greeks` | Navigate to portfolio Greeks |
| `show trades` | Navigate to recent activity |
| `show hedge` / `show pnl` | Navigate to hedge accounting |
| `take 0.015` / `take 0.015 BTC` | Sell the specified BTC amount at market to open or increase a testnet short |
| `cover 0.01 BTC` / `buy back 0.01 BTC` | Request one fixed testnet short reduction |

Type a command and press **Run** or Enter. Example buttons only fill the input.
**Run or Enter submits the order immediately.** The `take 0.01` button gives
you an editable size. Use a positive decimal that meets the Thalex BTC-PERPETUAL
minimum and lot increment. The desk checks for a flat or short position, at most
0.10 BTC per sell and at most 0.30 BTC short after the requested sell, including
existing inventory. These limits use the position observed during preflight.
The desk subscribes to the full BTC perpetual order book for both directions.
Manual `take` checks total displayed bids across every price up to and including
22 bps below the best bid. Displayed size includes implied liquidity. The
preflight counts each price once and reports the first five levels' contribution
if depth is insufficient. Covers and shadow exits still use outright asks.
The book can move before execution. A market order can fill partially or
at a different price. Check the receipt and position before entering another order.

The **Commands / AI Chat** toggle keeps separate drafts and highlights the panel
white in AI mode. Command actions are handled in **Commands**.
Read commands navigate the existing backend data. Both orders reuse the one-shot
execution checks below and require a valid explicit `--env-file` (supplied by
the launcher). The parser is deterministic Rust: no model call, model cost, shell
execution, or inferred trading intent. Unsupported quantities and ambiguous
instructions are rejected. Demo supports read commands only.
Commands reuse the dashboard's loaded credentials; changing keys or accounts in
`.env` requires restarting the dashboard.

The command API requires the bound Host, same browser Origin on POST, and a
per-instance token. The browser polls the original request ID after a lost reply;
it never retries an order submission automatically. Existing private receipts
prevent resubmission of the same order ID. Receipts are stored automatically in
`testnet-orders/` beside the episode journal, in a 0700 directory with 0600 files.
An unknown outcome blocks further orders in that server instance. Check the venue
before restarting. Read requests and IDs are retained only in bounded memory.

A live activity connection does not certify a complete fill watermark. Fills without
verified ownership remain `unknown`; the UI does not infer that every non-bot
fill was manual.

The activity table labels an operator-requested BTC perpetual buy or sell as
`manual (desk)` when its authenticated fill matches a reconciled dashboard
receipt on venue, account, order, trade, leg, signed quantity and price. Receipt
lookup runs at startup and after reconciled dashboard commands. A fill arriving
first can gain its label on the next account refresh. The journal records
confirmed origin when it sees the matching execution again. The original
short retains its own attribution and covers consume FIFO lots.

Only private `cover-<compact UUID>.ndjson` files in the dashboard receipt
directory participate. Both directions share this filename format to prevent
request ID reuse across sides. Standalone CLI receipts elsewhere are outside this
lookup. Duplicate order claims, incomplete evidence and unverified external
orders cannot establish ownership. The lookup returns no matches if the scan
exceeds 4,096 directory entries or 16 MiB of receipt content. It does not
grant execution authority or certify history completeness.

In the current hedge panel, **Mark as my short** records your declaration
for the oldest outstanding unattributed sell. Check the opening time, price,
original size and remaining quantity first. This action only updates observed
FIFO accounting. It cannot submit an order or certify the exchange history.
The activity table keeps the independently observed order source. See the
[testnet checklist](../docs/superpowers/reports/2026-12-12-manual-short-testnet.md).

Readiness distinguishes **Awaiting data** (a refresh or durable acknowledgment is
pending), **Needs configuration**, **Partial data**, **Unavailable** (required
evidence is absent), and **Blocked**. The fill
check orders native trades using `position_after`, reconciles inventory and the
current-session fee counter, and publishes only after journal acknowledgment.
Equal timestamps are resolved by unique inventory transitions, not trade-ID order.
This is native-history reconciliation, not an invented exchange sequence. The
cost check reports observed fees, shadow close
estimates and funding counters separately from verified episode costs. Current
margin never substitutes for candidate-specific post-fill margin. These checks
do not enable automatic orders.

For a fresh, durably reconciled flat BTC perpetual hedge, close costs and funding
show **Not applicable**. Active-episode costs are not required when there is no
hedge to close; completed costs remain under **Last closed hedge**. Pending
reconciliation, stale feeds and journal faults still prevent this flat-state result.

The dashboard loads the following operator settings from `serve --env-file .env`
(process environment values take precedence). Restart the service after editing:

```dotenv
HEDGER_ACCOUNT_CAPITAL_USD=1200
HEDGER_MAX_LOSS_USD=150
HEDGER_PROFIT_TARGET_USD=250
HEDGER_MAX_MARGIN_UTILIZATION_PCT=0
HEDGER_INITIAL_ORDER_BTC=0.01
HEDGER_MAX_INVENTORY_BTC=0.2
HEDGER_SCALE_MULTIPLIER=2
```

The loss budget marks readiness blocked at equity of $1,050 or below. This is a
fixed capital baseline, so deposits and withdrawals require updating capital;
it is not a trailing stop. The $250 target is per trade and is displayed as a
goal. Margin utilization accepts percentages from 0 through 100, with up to
two decimal places; **0 disables this operator cap**, while venue margin rules
continue to apply. No budget is inferred if the settings are absent. Partial or
invalid settings show a configuration error rather than silently using defaults.

Sizing describes successive additions of 0.01, 0.02, 0.04, 0.08 and 0.05 BTC.
The last addition is clipped to the 0.20 BTC absolute perpetual inventory cap.
Readiness blocks further additions at that cap, independent of long/short side.
This is monitoring and a sizing schedule, not an order executor: automatic loss
stops, profit-taking and scaling are not enabled. Faster scaling into winners
and slower scaling into losers still need explicit price/time triggers. These
budget checks also do not replace the core candidate-specific delta/stress and
projected-margin execution checks.

### Public news ingestion

The non-demo recorder and combined server connect to the fixed public
[Oggregator status endpoint](https://api.oggregator.xyz/api/bot/status),
`/api/news/events` and `wss://api.oggregator.xyz/ws/news`. No settings or API
key are needed. Requests contain only public feed parameters. The account loop
runs independently of news network and disk work.

First launch records a live-only starting boundary. An empty wire is expected
until the next delivery. SQLite stores original event JSON, local arrival time,
an opaque resume cursor and detected gaps beside the episode journal in
`episode-journal.news.sqlite3`. Back up this file with SQLite-aware tooling
and monitor disk space. There is no automatic news pruning. Reconnects use REST
replay from the last committed cursor before resuming the WebSocket. An expired
cursor records a gap and restarts from the provider's retained boundary.
Upstream polling can miss headlines or delay delivery. Live status requires a
successful upstream poll within 45 seconds. GOOD and BAD are provider labels
and carry no assumed market direction. The macro endpoint supplies reported
figures without a scheduled release calendar. Scheduled events remain manual.

### BTC moves around headlines

The news wire and chart review match each revision by cursor and local receipt
time. Expand **News** to compare the arrival reading, developing move and
completed 15-second and 60-second observations. Each comparison uses the last
account snapshot completed by its cutoff and a Binance BTCUSDT perpetual trade
no more than five seconds old. Velocity divides the price change in basis points
by the actual seconds between trades. Six-minute Z uses the existing chart
return statistic. OR distance uses the recorded Tijuana range boundary or target.

The comparison shows the signed Thalex perpetual inventory and BTC net delta
at each reading. The news strip compares the BTC move with exposure at arrival.
Red means the move went against net delta. Yellow means it favored net delta
while going against the perpetual. Green means it favored net delta without a
known opposing hedge move. Gray labels historical, neutral or missing evidence.
A separate purple badge marks an absolute six-minute speed Z-score of at least
3. This display threshold does not identify liquidations or affect orders.
This is a directional comparison and excludes realized P&L, fees and option
repricing. A headline arriving before a move does not establish causality.
The recorder skips backfill, reports delayed over five minutes, unavailable
technical readings and comparisons spanning a session change or recording gap.
The index retains up to 65,536 snapshots within 48 hours, rebuilt from the
account journal. Advisor context includes matching observations when they fit
its size budget. These updates do not introduce new automatic calls or orders.

### AI hedge advisor

Set `SOSO_API_KEY` in the local `.env` and restart `./run-bot.sh` to enable
[SoSoValue](https://sosovalue.com/developer/docs) in the live advisor. Leave it
empty to disable the feed. Every 30 minutes the advisor requests US spot ETF
flows for BTC and ETH separately. SoSoValue receives only the API key and public
query parameters. OpenRouter receives up to five dated daily net inflows in USD
per asset under `inputs.sosovalue`. Figures may be preliminary. Failed series,
series more than four calendar days behind UTC and caches an hour old are omitted.
To check, ask the advisor for the latest reported BTC ETF flow and its date.

Open **AI Chat** to ask about current positions, hedge scenarios or portfolio
risk. The shadow advisor can also post proactive reviews when a portfolio
first becomes available or exposure, delta, margin or P&L changes materially.
Unread counts reflect incoming advisor messages. Each reply carries a data
timestamp and an expiry, and the browser marks stale replies as historical.
The advisor is advisory only. Order controls stay in **Commands**.

Configure `OPENROUTER_API_KEY` and `ADVISOR_MODEL` in the launcher environment
or its `.env` file. An empty `ADVISOR_MODEL` uses `LLM_MODEL`. Chat and proactive
reviews are enabled by default with a key and model. Set
`ADVISOR_AUTO_ENABLED=false` for chat only or `ADVISOR_ENABLED=false` to disable
the advisor. Demo mode uses synthetic dashboard data with the advisor disabled.

The dashboard sends OpenRouter selected positions, Greeks, P&L, margin, available
hedge evidence and chat. It excludes venue credentials, account and order IDs,
and raw fills from the portfolio projection. Opening range, speed, acceptance
and cross-venue basis are not joined to the live advisor context. When the feed is healthy,
the advisor can also receive up to three unverified public headlines published,
received and observed within five minutes. Backfill is excluded. Headlines
alone never trigger model calls or orders. The panel shows provider and model, request usage, last latency and
provider-reported token counts and cost. Missing usage values appear as **Unknown**.

The background worker has a bounded queue and defaults to 12 requests per hour,
a five-minute proactive cooldown, a 30-second provider timeout and a two-minute
advice lifetime. Automatic reviews may use half the hourly admission budget
(with a minimum of one); the rest remains available for chat. Notification
thresholds are a 0.02 BTC delta change, five margin percentage points or a $10
unrealized P&L change. They are notifications, not trading limits.
See [`.env.example`](../.env.example).

The browser submits chat to `POST /api/live/advisor/messages` and checks that request ID on
the same-origin receipt endpoint. The episode journal path determines the
advisor audit path, which defaults to `data/hedger/episode-journal.advisor.ndjson`.
The owner-only journal records sanitized request context, chat and outcomes.
Provider calls and audit writes run on the advisor worker. Retries are never
automatic. Restart restores consumed request IDs, budget and historical chat;
unconfirmed model requests are not sent again. The fixed provider endpoint is
`https://openrouter.ai/api/v1/chat/completions`. Authorization or billing rejection
pauses further AI requests and shows recovery steps; update the local provider
configuration and restart with `./run-bot.sh`. Portfolio observation continues.

### Live short-hedge accounting

The dashboard now tracks observed BTC perpetual short episodes from an observed
flat account with no outstanding scoped orders. It combines history and stream
fills by their native identity, uses exact integer FIFO accounting, and shows
gross realized/open trade P&L, known signed fees, maximum short inventory and
worst observed P&L after known fees. Additions and partial buybacks retain the
same episode. Confirmed flat archives it before a new episode starts.

A separate visible **Last closed hedge** panel retains the completed episode's
gross realized P&L, known fees and realized result after fees but before funding.
It is separate from the current episode and the venue's account-wide P&L. The
result stays unavailable when closed-episode history or fees are incomplete.
A flat startup can recover the latest complete short round trip from native
history, including FIFO realized gains and fees. If the venue omits the flat
perpetual row, the account-wide session fee counter is checked against all
instrument trades, including options; the perpetual fills must agree across
both history reads. Missing or contradictory evidence prevents reconstruction.
Late history can enrich a flat baseline. Replaying the same or older closed
hedge preserves an existing archive and its observed drawdown. History-only
reconstruction labels its source and leaves unsampled drawdown unavailable.
History reconciliation never supplies a fill-completeness certificate or enables
orders. Closed-hedge P&L remains before funding.

While fills await reconciliation, up to three replies showing the prior position
or a time-compatible prefix of pending fills can be deferred within 15 seconds
of the first pending fill. This handles account
reply latency without advancing current valuation. An unexpected position or a
persistent mismatch still invalidates the episode.

Funding and exit costs are excluded. **Observed loss recovery is provisional**;
it is not an armed profit target. Missing fees, stale marks, unmatched inventory,
late or conflicting fills and feed gaps suspend the appropriate accounting. A
startup during an existing short can reconstruct its entry lots from complete
native history containing a flat boundary. If that evidence is incomplete or
ambiguous, it still waits for a flat baseline; prior unsampled drawdown is not invented. A complete fill watermark,
funding/cost evidence, operator limits and candidate-bound projected margin are
still required before any future trading path can qualify.

A dedicated bounded worker normalizes events, appends to an owner-only,
SHA-256-chained journal, syncs it and then publishes accounting to the dashboard.
The network/UI loop never waits for disk sync. Pending observations hide prior
current valuations until their complete durable acknowledgment arrives. Queue
loss or a storage error blocks episode reporting; account/Greek viewing remains
available. Existing private journals require exact 0600 permissions and one
writer; account mismatches fail closed without displaying the other account's
financial values.

The default path is `data/hedger/episode-journal.ndjson`, resolved from the
launcher's project-root working directory. Override it explicitly when running
separate observers:

```bash
./run-bot.sh --episode-journal /private/path/hedge-events.ndjson
```

Restart replays the journal and records an offline gap. Complete native history
can restore an active episode when position-after transitions, a historical flat
boundary, current inventory and session fees reconcile. Otherwise valuation waits
for a new observed flat baseline. A reconstruction cannot recover unsampled marks
or drawdown across the gap; prior observations remain in the journal. Matching
inventory alone does not restore history. Incomplete final lines are repaired to the validated
prefix; corrupt complete records remain untouched and block reporting. Keep the
journal for recovery and investigation; never erase it to bypass a blocked state.
The episode journal rotates before exceeding 256 MiB or 200,000 records
per segment. Each row is limited to 256 KiB. Exact repeated historical fills
are omitted before append. Keep the original file and every numbered segment
together. The separate advisor audit log retains its own limits. Demo mode
uses synthetic data without opening a private journal.

Frontend assets live under `src/gui/live_web/` and are embedded at compile time.
UI edits require rebuilding, with no JavaScript package build step. Inline
frontend checks run with `node src/gui/live_web/app.js --self-test` from the
repository root. NiceGUI remains deprecated; the launcher for that compatibility
application is `run-desktop.sh`.

## Cost-aware observed exit advisor

The browser's **Shadow exit advisor** evaluates the combined observed FIFO
short. All proposals are simulations. A new reconciled fill and fresh qualifying
evidence are required before another suggestion. The loss history persists
until flat. The full liquidation estimate and Recovery price line are informational.

- **Recovery** uses a 0.01 BTC clip. Net marked hedge P&L must cross from below
  to at least the magnitude of the worst observed net loss. When only slippage
  fails, the advisor can wait for a new in-cap book while still recovered.
- **Gamma scalp** uses the smaller of 0.01 BTC and the remaining short before
  recovery. The exact size must meet the venue minimum and lot increment.
  The developing
  one-minute low must touch or penetrate a level from above and the latest
  trade reclaim it on a fast negative six-minute return (speed Z ≤ −1.5).
  Both profit-taking rules require strictly positive incremental FIFO P&L
  after the estimated exit fee.
- **Defense** requires negative marked hedge P&L and a losing buyback. A
  positive move (speed Z ≥ 1.5) must have two completed one-minute closes
  above a level after a close at or below it. The simulation covers half of
  current short inventory, rounded down to the venue lot, even if this
  increases net long delta. It checks depth and impact for the entire half.
  A subminimum size is blocked. Manual order controls remain separate.
- **Review** follows a defensive proposal and an observed reduction within
  the same short episode. It flags a fast downside failure through the
  breakout or a fast upside rejection at the next higher numbered target,
  once, while net delta is above +0.001 BTC. A new short addition cancels
  the watch. The delta shown is a snapshot, not an executable order.

The technical rules are provisional research settings. They require positive
BTC portfolio gamma, fresh delta and a Binance BTCUSDT perpetual trade at
most five seconds old. They use the current completed Tijuana opening range,
ORH, ORL and U1–U4 / D1–D4. The trade must be within 4 bps of the relevant
level. This proximity filter is separate from the 22 bps Thalex execution
impact check. Speed uses the same developing six-minute close-to-close return
and 30-bar Z score as the chart, regardless of the displayed timeframe.
Confirmation starts after the latest fill. Missing technical data disables
these signals without disabling recovery. Older journal rows cannot recreate
technical setups without their original market context. The remaining hedge
can still lose money.

The journal preserves snapshot-bound book, funding, portfolio and fee-assumption
evidence so replay uses the same inputs. Quotes expire at their original account,
mark/index and book lifetimes; stream updates and repeated GETs cannot renew them.
Replayed data, stale feeds, queue loss and missing costs suppress proposals.

Fresh buyback cost, volume-weighted average price, price impact, remaining
inventory and post-cover delta use the current account position and ask depth.
The adapter maintains all levels from `book.BTC-PERPETUAL.none.all.1000ms`,
including deltas and deletions, instead of the five-level `public/book` RPC.
Clip price and impact are shown independently of the full-close quote. If even
the full outright book cannot cover the short, the full-close estimate remains
unavailable with an insufficient-depth explanation. This alone leaves the
clip eligible. The panel shows the sum of displayed asks (including implied
sizes) alongside the outright sum across all levels. Both are diagnostics.
Older journal rows lack displayed totals, which remain unknown. Once new
rows are written use a reader that supports the optional displayed ask field.
Quotes remain visible after a history gap or mid-position startup; FIFO profit,
episode net P&L and recovery proposals still require continuous history.
Exchange-reported BTC perpetual realized funding, unrealized funding, fees paid
in the current settlement session and average entry price are displayed separately
from episode totals. The average buy price is a hypothetical close price, while
average entry price describes the existing position.

The canonical `./run-bot.sh` launcher supplies the trader-approved **5 bps** taker
fee assumption for shadow estimates. Override it with another rate as needed.
Direct `paradex-hedger serve` has no default account fee; there is no verified
account-fee RPC in this adapter. Fee configuration is separate from order commands:

```bash
./run-bot.sh --shadow-taker-fee-bps 5
```

The closing-fee bound uses the published standard Delta 1 ceiling (5 bps,
including clearing), raised to any higher configured or observed native taker
rate. It is a conservative fee bound, not an account-tier certificate. Estimates
use the higher of the fresh index and swept ask, native lot fragmentation, the
published minimum fee and conservative rounding. The 22 bps threshold measures
worst swept outright ask versus the visible best outright ask; it is not a
future market-fill guarantee.

The account breakdown's instrument row supplies both `realised_perpetual_funding`
and `unrealised_pnl_perpetual` atomically. The latter is the funding component,
separate from `unrealised_pnl_positional`. Episode funding combines native
`perpetual_funding_pnl` on closing trades, intervening daily-mark funding receipts
and current atomic unrealized funding. Opening additions realize no prior
funding. Every settlement boundary crossed by the episode requires its receipt
and matching inventory. Missing closing funding or settlement data stays unknown;
account-wide totals are never substituted.

For a current short the adapter queries `private/required_margin_for_order` for
its exact full-buyback amount and a tick-rounded limit 22 bps above the observed
ask. For a non-flipping reduction of a short linear perpetual, the venue's
adverse-order scenarios bound the filled position's loss margin, while closing
the short cannot increase its delta-one roll contingency. The larger of current
and with-buy margin supplies a conservative required-margin upper bound, not an
exact filled-margin result. Projected equity subtracts adverse execution and a
fragmented-fill fee bound. The amount, limit price and bound are shown in the
readiness evidence. Changed inventory or expired evidence invalidates the result.

## Auto exits V1 on Thalex testnet

Start with **Arm auto exits** in the hedge panel or enter `auto exits on` in
Commands and confirm. This applies to the combined BTC perpetual short,
including manual inventory. Closing the browser or restarting the gateway
leaves the recorder armed. **Disarm now** or `auto exits off` revokes pending
authorization. An order already sent still needs reconciliation. Restarting
the recorder disarms it. AI chat has no order authority.

Only new durably recorded Recovery and Gamma scalp proposals qualify.
The recorder ignores replay, Defense, Review and all entries. It requires
positive estimated FIFO profit after fees and passing Fill reconciliation,
Operator limits, Post-trade margin and Close costs checks. Configure the
operator settings described above. Full-close costs and projected margin
must be available even for a smaller buyback. These checks use reconciled
observations and cannot certify that the venue reported every fill.

The recorder shares one order slot with manual commands. It rechecks the
account and exact position, pending orders, lots and outright asks. The
worst swept price must fit 22 bp and stay at or below both the profitable
simulated average and the margin scenario price. Authorization expires
three seconds after assessment. A market IOC is reduce-only and capped at
0.01 BTC. Market movements can still produce a worse fill or loss.
Manual orders and skipped signals never trigger an automatic retry.
A new reconciled fill and fresh qualifying evidence are needed to propose again.

**First testnet run**

1. Verify the recorder starts disarmed and check readiness with your manual short.
2. Arm and check the status in a second browser. Old marks must produce zero attempts.
3. On a new qualifying signal, compare the attempt, fill and remaining short
   against Thalex. An automated buy is marked BA. The session estimate scales
   proposal profit by filled quantity. Use the hedge ledger for realized P&L.
4. Disarm and verify the state. Session counters reset when the recorder restarts.
   Inspect private `data/hedger/testnet-orders/auto-*.ndjson` receipts for
   persistent intent and outcome details. Unresolved automatic receipts lock
   order submission across restarts. Verify venue history and position before
   reconciling an unknown result. Never delete a receipt to bypass the lock.

## One-shot Thalex testnet cover

The usual control is `cover 0.01 BTC` in the dashboard command bar. The equivalent
operator-initiated CLI execution test is:

```bash
rust/target/release/paradex-hedger testnet-cover-once \
  --env-file "$PWD/.env" \
  --output "$PWD/data/hedger/testnet-cover-001.ndjson"
```

Run from the project root after building with `./run-bot.sh` or the Cargo build
instructions below. It uses Thalex testnet only and has no venue/side/quantity
overrides. It requires an existing BTC perpetual short of at least 0.01 BTC,
no scoped open/conditional orders, compatible lot rules and fresh outright depth.
A flat account is refused without creating an intent or sending an order.

The only insert is **buy 0.01 BTC, market, immediate-or-cancel, reduce-only,
collar clamp**. It writes and syncs an owner-only intent receipt before sending,
then records the acknowledgment, available fill evidence and checked post-order
position. IOC partial fills are recorded. Existing receipt paths are refused.
A timeout, disconnect or malformed acknowledgment is recorded as an unknown
submission outcome and is never automatically retried. Resolve an unknown outcome
against the venue/order identifiers before initiating another test.

The preflight 22 bps sweep threshold does not impose a hard market execution
price; Thalex's market collar protects the submitted market order. This manual
operator-sized test does not assess profitability or post-fill portfolio margin,
and does not arm automated advisor execution. The trader still controls entries.
The dashboard observes resulting venue facts; uncorrelated fill origins
remain unknown rather than being guessed from a label.

## Architecture

```text
public WebSocket -> bounded decoder -> durable capture journal
                                       |
                                       v
closed capture NDJSON
        |
        v
paradex-hedger: bounded reader -> JSON normalization -> typed Event
                                                        |
                                                        v
hedger-core: owned source state -> range / streams / encounters -> Snapshot
                                                        |
                                                        v
paradex-hedger: checkpoints / JSON export / benchmark presentation
```

`hedger-core` performs no filesystem, network or clock calls. It implements
independent source measurements, fixed-grid speed and percentiles, opening ranges,
acceptance/rejection encounters, staleness, gaps, deduplication and quote basis.
The application crate owns archive validation, normalization, monotonic timing
and atomic output publication. Rust tests are inline beneath the implementation
in each behavior-bearing source file. Missing public API docs fail library builds.

Prices and quantities in this measurement slice use validated finite binary64,
matching the Python measurement engine. Exact wire-decimal trade identities are
retained for deduplication. The isolated testnet cover command validates native lot increments before its
fixed order; public capture/replay commands never submit orders.

## Build and test

Rust 1.100.1 is pinned in `rust-toolchain.toml`; dependencies are locked. With a
normal rustup installation, run from the repository root:

```bash
cd rust
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all --check
cargo build --release --locked
cd ..
```

This workspace also has a non-root development installation under the ignored
`rust/.toolchain/` directory. From the repository root, enable it with:

```bash
export CARGO_HOME="$PWD/rust/.toolchain/cargo"
export RUSTUP_HOME="$PWD/rust/.toolchain/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
```

That compiler/cache directory is not part of a commit or runtime deployment.
The release executable is under
`rust/target/release/paradex-hedger`.

## Review the first hedge profit candidate

The `profit-replay` command evaluates normalized short-episode account evidence,
not a public market capture. It is an offline observer; it cannot execute orders.

```bash
rust/target/release/paradex-hedger profit-replay \
  --config rust/fixtures/profit-assist/v1/config.json \
  --input rust/fixtures/profit-assist/v1/observations.ndjson \
  --output /tmp/hedge-profit-shadow.ndjson
```

The [synthetic fixture](fixtures/profit-assist/v1/README.md) has an earlier hedge
loss of 45 USD, followed by profit recovering to 45 USD after assumed close costs.
That fresh monetary crossing produces one 0.01 BTC reduce-only buy candidate.
The first cut proposes at most once per short episode; additions and partial
closes retain the episode until confirmed flat. Both manual and bot activity
must be included in the supplied ledger. Manual intervention requires a new
crossing on fresh evidence; an already-met target is not reused.

The config has no trading defaults. Fixture account names, lot rules and close
costs are invented test inputs, not live metadata. Complete history from verified
flat is required; startup during a short episode cannot establish its true prior
loss. No negative PnL history means the loss-based target is unavailable.

Inputs are bounded to 64 MiB, 200,000 rows and 128 KiB per row. Each row contains
`now_ns` and an `observation` with a scoped account, contiguous provenance,
position, episode PnL components and freshness/history evidence. Reports are
published atomically to a new path with Unix owner-only permissions. All output
rows are labeled `shadow_only` and retain the original normalized observation,
separate realized/unrealized amounts, the available target and observer result.
Stale or discontinuous evidence produces an error row without a proposal;
processing can recover after a subsequent verified flat baseline. Malformed
JSON, scope mismatches and input limits abort without publishing a partial report.
Actual account-ledger integration, Greek/risk
checks, durable order handling and venue execution remain unfinished.

## Read-only account and fill integration

Credentials are loaded only by explicit private-account commands, using process
values and an optional literal dotenv file. Production Thalex access is rejected.
Keys, tokens and private positions are not printed. New account output files
are created with Unix mode 0600.

```bash
rust/target/release/paradex-hedger account-credentials \
  --venue thalex-testnet --env-file .env

rust/target/release/paradex-hedger account-snapshot \
  --venue thalex-testnet --env-file .env --output /tmp/account-snapshot.json

rust/target/release/paradex-hedger account-watch \
  --venue thalex-testnet --env-file .env --seconds 30 \
  --max-updates 10 --output /tmp/account-watch.ndjson
```

The watch retains explicit reconnect breaks, native account fields, open orders,
bounded account-wide option/perp trade history, a separate BTC perpetual history,
daily-settlement history, instrument metadata,
book/ticker observations and per-option Greek timing. Receipts use one monotonic
clock across reconnects; publication age is checked against separate wall-clock
evidence. Snapshots and polling are read-only reconciliation tools, not a
validated 350 ms private execution feed.

The live ticker currently supplies delta and pricing inputs, without gamma,
vega or theta. The adapter retains venue delta and can fill missing sensitivities
from an explicitly labeled zero-discount Black–76 forward model using the
expiry contract, ticker forward, IV and mark timestamp. It uses a 365.25-day year,
vega per volatility point and theta per calendar day. Native/model delta must
agree within 1e-4; missing/stale inputs or a convention mismatch leave the
sensitivities unavailable. `option_greek_evidence` retains the raw public inputs
and field provenance. Watch rows also show aggregate BTC cash delta and cash
gamma (`gamma * index^2 * 0.01`) without rounding away small gamma values.

### Current launch and GUI status

Run the Rust read-only observer from the repository root:

```bash
rust/target/release/paradex-hedger account-watch \
  --venue thalex-testnet --env-file .env --seconds 60 \
  --output "/tmp/thalex-watch-$(date +%s).ndjson"
```

This records account observations, fills and Greek diagnostics. It cannot place
profit-taking orders. The Rust browser dashboard has the explicit manual testnet
orders described above. `./run-desktop.sh` launches the legacy Python/NiceGUI application;
that application and launcher are **DEPRECATED for this project** and marked for
future trimming in [the removal inventory](../src/gui/DEPRECATED_NICEGUI.md).
Its Start action does not launch this Rust observer. Browser replay remains
available separately, with its existing Python replay API.

Optional `--profit-config FILE` and `--risk-limits FILE` on `account-watch` run
the shared shadow pipeline. Config scope must match the authenticated account.
Paginated trade-history exhaustion is not proof of a current fill watermark.
This path therefore reports incomplete fills and unavailable episode funding
or close costs rather than inventing profit eligibility. It cannot yet produce
live-eligible profit proposals from polling alone. Watch output is bounded to
128 MiB and is published only when the bounded run completes successfully.

For certified normalized account/fill evidence, use:

```bash
rust/target/release/paradex-hedger account-profit-replay \
  --profit-config rust/fixtures/profit-assist/v2/config.json \
  --risk-limits rust/fixtures/profit-assist/v2/risk-limits.json \
  --input rust/fixtures/profit-assist/v2/account-ledger.ndjson \
  --output /tmp/account-profit-shadow.ndjson
```

The shared FIFO ledger derives realized and unrealized hedge PnL from exact
fills, deduplicates partial fills and preserves manual/unknown/bot attribution.
Unknown origin is not attributed to this bot. Missing fees/funding, inconsistent
inventory or lost continuity withhold complete profit evidence. A close followed
by a new short between account observations requires explicit episode-boundary
replay; the ledger withholds eligibility instead of merging their loss histories.

The exit-risk assessment computes post-buyback net delta, local gamma stress
and margin diagnostics. Operator limits have no defaults. It requires fresh,
candidate-specific post-exit margin evidence; current margin or a hypothetical
inserted-order requirement cannot replace that proof. The synthetic fixture has
no such projection, so its risk assessment remains unavailable. These are shadow
diagnostics, not order authorizations. Paradex private-account ingestion remains
a separate adapter task; both venues use the same core ledger and risk logic.

## Run replay

```bash
rust/target/release/paradex-hedger replay \
  --capture rust/fixtures/v1/complete-range-and-encounters/capture \
  --config rust/fixtures/v1/complete-range-and-encounters/config.json \
  --checkpoints rust/fixtures/v1/complete-range-and-encounters/checkpoints.json \
  --output /tmp/paradex-measurements.ndjson
```

The output file must not exist or be inside the source capture. Records are
validated before a completed output is published. Without `--checkpoints`, the
CLI writes the final snapshot. A checkpoint array contains objects such as:

```json
[{"sequence": 4}, {"sequence": 4, "now_ns": 103000000000}]
```

Sequence restricts observed records. Optional `now_ns` projects an elapsed quiet
interval without applying another event or training the committed estimator.
A projection cannot precede the observed prefix. Repeated polls do not mutate it.

Inspect one recorded public WebSocket frame directly with:

```bash
rust/target/debug/paradex-hedger decode-frame \
  --source paradex --input /tmp/paradex-frame.sbe --format binary
```

Binance combined-stream frames use `--format text` (the default) and one of
`binance_spot`, `binance_perp_book`, or `binance_perp_market`. The command reads
at most 2 MiB and prints a decoded observation. The caller must attach receipt
time, session identity and frame ordinal before normalization. The core also
provides a bounded Binance spot/USD-M depth book using exact tick and lot units;
its caller must install a REST snapshot and bridge buffered diffs before the
book is available.

Capture one live public feed into a new directory:

```bash
rust/target/debug/paradex-hedger capture-public \
  --source paradex_deltas --market BTC-USD-PERP --seconds 60 \
  --output data/market_capture/rust-deltas-example
```

Supported sources are `binance_spot`, `binance_perp_book`,
`binance_perp_market`, `paradex` and `paradex_deltas`. Paradex's snapshot
feed and delta feed run on separate sockets because the venue rejects both
book channels on one SBE session. The journal preserves raw wire frames,
decoded payloads, independent exchange clocks, local receipt clocks,
connection identity, ordinals and explicit gaps. It closes only after at least
one market frame; a gap-only run is marked failed. A dedicated worker batches
records into the existing closed-capture format. The transport bounds queued
wire bytes to 4 MiB and queued events to 4,096 per source, retaining a slot for
an explicit gap if either limit is exceeded. The delta source also prints a
read-only exact-mantissa book projection. Public captures use no credentials.

Add `--with-book` to a `binance_spot` or `binance_perp_book` capture to
reconstruct depth. The CLI loads the market's exact price tick and quantity lot
from exchange metadata and includes both in the manifest. It starts buffering
diffs before requesting a 1,000-level REST snapshot. The journal retains the
snapshot body, session, and receipt time alongside the WebSocket frames. The
`binance_book` field records sequence and best bid/ask in integer ticks and lots
when the updates support a two-sided book. Reconnects discard the previous
session's book and stop any in-flight snapshot request. If the final event has
no synchronized book, the CLI keeps the public archive and exits with an error.

Run the four existing sources through the shared measurement engine with:

```bash
rust/target/release/paradex-hedger shadow-public \
  --seconds 60 --output data/market_capture/shared-shadow-example --with-books
```

The merger preserves original source receipts and assigns shared availability
time and capture sequence at measurement entry. A separate worker writes the
journal. `shadow.json` contains the final measurement prefix and the shared
top-of-book view for Paradex's 15-level replacements and, with `--with-books`,
both sequenced Binance depth feeds. A gap or new connection clears that source's
book. Duplicate sequences cannot refresh the three-second receipt-age limit.
The `book_units` manifest field identifies each source's market, units and feed
type. Paradex uses the SBE wire scale. Binance uses its instrument tick and lot
sizes. `replay` reconstructs the same view at each requested checkpoint for
archives carrying `book_units`. The command requires market observations from
every selected source. With books enabled, it checks both Binance views at the
final event. Partial data remains available in explicitly failed captures.
New Binance journals include Python-compatible `depth_alignment` evidence.
Depth coverage exhaustion triggers a replacement snapshot and preserves
independent quote and transaction measurements through depth-scoped metadata.

Add `--with-thalex-testnet` to include the public `BTC-PERPETUAL` ticker in the
same capture and replay. The archive labels it `thalex_testnet` and retains
both the original ticker and its local receipt. Its book view contains displayed
top-of-book prices and sizes. Its sequence is the local frame ordinal. Thalex
testnet prices stay out of the production opening range, speed and basis.

Only healthy closed captures or frozen checkpoints are accepted. Reader limits:

- JSON metadata/checkpoint input: 2 MiB per file.
- Archived NDJSON row: 8 MiB, including duplicated raw and decoded data.
- Benchmark preload: at most 200,000 records and 64 MiB per capture.
- Benchmark event timing samples: at most 5,000,000 across iterations.

Captures created with larger custom Python writer limits require a corresponding
reviewed reader-limit change. Invalid timestamps, discontinuous capture sequences,
truncated rows and inconsistent durable totals fail explicitly. Optional malformed
source clocks follow measurement invalidation rules rather than becoming valid
fallback timestamps. Signed session boundaries support openings before epoch zero
while receipt and source input clocks remain nonnegative.

## Parity and benchmark evidence

The checked-in `fixtures/v1` bundle is synthetic test data, not trading history.
The full 159-checkpoint fixture comparison also runs inside `cargo test`, using
the frozen expected outputs without requiring Python.
Its manifest identifies the Python revision, exact dirty-source hashes, fixture
hashes and numeric tolerances. It covers normal and faulty streams, full Tijuana
opening-range behavior, acceptance/rejection, exact/expired deadlines, large
nanosecond clocks, native Paradex prices, epoch boundaries and rotated segments.
Do not overwrite a released fixture bundle to hide a regression.

Run the validation helper from the repository root:

```bash
venv/bin/python scripts/validate_rust_measurements.py self-test
venv/bin/python scripts/validate_rust_measurements.py check \
  --fixtures rust/fixtures/v1 \
  --binary rust/target/release/paradex-hedger \
  --output data/research/rust-m0-m1-validation \
  --iterations 100
```

The output directory must be new. The helper compares every requested snapshot,
then profiles the Python reference and invokes the Rust benchmark on the same
record counts. It checks discrete state/timestamps exactly, finite derived floats
with absolute tolerance 1e-9 and relative tolerance 1e-10, and implementation
configuration fingerprints separately, including each encounter's fingerprint.

```bash
rust/target/release/paradex-hedger bench \
  --capture rust/fixtures/v1/grid-and-basis/capture \
  --iterations 100 --output /tmp/paradex-grid-benchmark.json
```

Benchmark output separates archive I/O/JSON normalization/raw-record SHA-256,
core observation, snapshot projection and serialization. It includes sample
counts, p50/p95/p99/p99.9/max, capture counts and raw-record/manifest fingerprints.
Python `observe` includes normalization; the Rust typed-event kernel excludes
it. The report does not label their ratio as an apples-to-apples speedup.
These synthetic offline measurements do not establish live event-to-order
latency, venue acknowledgment latency, profitable hedging or a Binance lead.

## Remaining migration work

The five-minute recovery/soak validation and its remaining warmup findings are
recorded in the [M2 validation report](../docs/superpowers/reports/2026-12-02-m2-recovery-and-soak.md).
Use `scripts/validate_public_shadow.py` to compare a closed capture's live
report with replay and inspect stale projections, delays and warmup readiness.
The loopback disconnect/recovery regression requires permission to bind a local
socket when running tests inside a restricted sandbox.

Remaining M2 validation includes reconnect behavior under sustained live load
and 120-second measurement coverage on the Paradex feed. The shared projection
currently exposes top of book. Thalex testnet ingestion covers the public BTC
perpetual ticker. Full Thalex depth and options feeds are separate work.
M3 adds read-only private account synchronization and portfolio state. Reviewed
hedge policy, order lifecycle and execution come after those foundations. Browser
API replacement and Rust report generation are not included in M0–M1. The current
Python implementation remains the reference for capabilities not replaced yet.

See the [design](../docs/superpowers/specs/2026-11-30-paradex-rust-backend-design.md)
and [implementation plan](../docs/superpowers/plans/2026-11-30-paradex-rust-m0-m1.md).
