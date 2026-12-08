# Read-only Rust dashboard validation

Date: 2026-12-07, America/Los_Angeles. Status: READY FOR USER REVIEW.
This evidence covers the dashboard slice, not completion of migration M2–M5 or
activation/acceptance of a numbered product phase.

## Result

`./run-bot.sh` launches the locked Rust release and its embedded browser UI.
The backend loads `.env` literally, uses the existing Thalex testnet read-only
adapter, and opens a loopback URL. No Python/NiceGUI process or JavaScript build
system is involved. NiceGUI remains marked deprecated for later trimming.

```mermaid
flowchart LR
    A[Thalex testnet full account reads] --> C[One bounded Rust dashboard projection]
    B[Thalex testnet private trade / order WebSocket] --> C
    P[Shared portfolio model and calculated Greeks] --> C
    C --> D[GET /api/live/state]
    D --> E[Browser formats values and freshness]
```

The projection preserves missing versus reported-zero values, distinct equity and
margin equity, quantity-weighted Greeks, native/calculated sources, receipt and
mark staleness, inventory, and the newest 200 distinct trade identities. History
and streamed trades merge by the shared native trade ID. Authenticated feeds are
bound to the same account. Trading provenance remains unknown without verified
ownership evidence; public/account data does not invent that provenance.

The HTTP service has only read routes, binds to loopback, enforces exact bound
Host and browser Origin, disables caching and frames, and exposes no environment
values, private keys, JWTs or raw account identifier. The browser uses textContent
for venue strings. Per-process instance IDs let an already-open tab accept a
restarted backend even when its revision counter resets. Equal revisions remain
acceptable because computed freshness can change without new source evidence.

Full-watch receipt clocks can restart without resetting the service clock.
Monotonic watch-run epochs order those snapshots; system wall-clock rollback
does not suppress new observations, and duplicate receipts do not renew freshness.
Parallel account/activity logins preserve fractional Unix-seconds `iat`, matching
the [official Python SDK](https://github.com/thalextech/thalex_py/blob/master/thalex/thalex.py).
This fixes intermittent identical-token login rejections introduced by starting
two read connections in the same second. Authentication errors remain sanitized.

## Validation

- Rust workspace: **289 tests passed** (136 core, 153 application), zero ignored.
  New checks cover projection/freshness, scoped bounded trade merging, protocol
  envelopes and acknowledgments, login precision, clock rollback, HTTP assets,
  Host/Origin rejection, forbidden write methods, secret-file routing, and CLI
  validation. Socket tests ran with loopback permission.
- Frontend: **6 inline Node tests passed**, including missing/zero values, small
  nonzero Greeks, literal DOM text, stale retention, exact revision handling and
  service restart recovery.
- Strict workspace Clippy and formatting passed; locked release builds succeeded.
- Integrated Rust-served demo opened successfully in headless Chromium at
  **1440 × 1000** and **400 × 930**; both screenshots were visually inspected.
  Synthetic fixtures are explicitly labeled; they include unavailable inputs.
- Real Thalex testnet: account and activity feeds both reached live, two current
  option positions and two distinct history trades were observed, aggregate
  Greeks were ready, and a subsequent poll remained fresh. Real browser rendering
  showed both positions and all six portfolio Greek/cash-Greek fields. It had
  zero trading buttons. No orders or cancellations were submitted.
- The canonical `run-bot.sh --demo --no-open --duration 2` path built the
  locked release, started its HTTP service, and exited successfully.
- Missing credentials kept HTTP available with error status and no synthetic
  fallback. A duration-limited observer exited successfully.

Temporary validation logs and synthetic screenshots are local under
`/tmp/hedge-dashboard-validation/`. No private account payload, key, or real
account screenshot is committed as a fixture. An initially occupied test port
was left untouched and validation moved to a separate port.

## Remaining work

A connected private stream is not a certified fill watermark. These connection
checks did not create a new trade to prove the notification path end to end.
They also do not prove reconnect fill continuity, durable private journaling,
hedge-episode recovery after restart, or automated profit capture. Session account
P&L is never presented as short-episode P&L. Drawdown target, episode costs and
funding, operator limits, and exact candidate-bound projected margin remain
unavailable until reconciled. No dashboard order endpoint or trading control
exists. Paradex private account integration remains separate unfinished work.

The next validation is a trader-led testnet short-hedge episode while this
observer is running: first verify each newly received manual fill and resulting
inventory; then certify fill/history reconciliation and measure the episode's
worst negative P&L through partial closes until confirmed flat. Shadow profit
candidates and risk evidence can then be joined to the same application state.

## Launcher follow-up: relative key path

The user's running dashboard reported credential load failure because the
launcher built and executed from `rust/`, while the configured private-key path
was relative to the project root. The launcher now returns to the project root
before executing the observer. The existing `.env` and key were left unchanged.
A bounded real testnet launch invoked from `/tmp` reached live account/activity
feeds, returned two positions and ready Greeks, and kept orders disabled. Shell
syntax and whitespace checks passed. Existing processes require a restart.
