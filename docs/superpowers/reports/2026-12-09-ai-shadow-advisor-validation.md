# AI shadow hedge advisor validation

Date: 2026-12-09, America/Los_Angeles.

Status: software implemented and validated; successful live model response
**INCOMPLETE** because OpenRouter rejects the configured key with HTTP 401.
Phase 1 acceptance and automatic order authority are unchanged.

## Implemented

The existing Rust dashboard now owns a bounded OpenRouter worker, a whitelist
portfolio projection, structured response validation and a separate owner-only,
hash-chained advisor journal. The worker has no exchange/order handle. Model
network calls and synchronized audit writes run outside account ingestion and
HTTP request processing. Commands and AI Chat use different endpoints and drafts.

Context includes available positions, Greeks, P&L, margin and hedge evidence.
Credentials, account/order IDs and raw fills are excluded from provider context.
Chat text is explicitly disclosed as shared with OpenRouter. Only recognized
numeric fields, instrument identifiers and bounded known labels are projected;
unknown measurements remain null. OR/speed/acceptance/basis are not joined to
this private dashboard context; news is not connected.

Automatic reviews begin with a nonempty fresh portfolio, then qualifying
exposure changes, a 0.02 BTC delta change, five margin percentage points or a
$10 unrealized-P&L change. These are notification thresholds, not trading limits.
Defaults are 12 admissions/hour, at most half used by automatic work (minimum one),
a five-minute proactive cooldown, 30-second provider timeout, 2,048 output tokens
and a two-minute advice lifetime. Automatic reviews can be disabled while chat
stays enabled. Demo never loads/calls the model provider.

A scoped trade/order update, disconnect, material risk change or missing evidence
invalidates old advice. Reconnecting the private stream requires a full account
read initiated after the reconnect. Any authenticated portfolio fill, including
non-BTC inventory changes, suspends advisor context until a causally newer read.
Replies are revalidated after the provider response and durable audit write.
Restart restores request IDs and admission budget, never resends an uncertain
request, marks prior advice historical and suppresses uncommitted replies.
Authorization/billing failure pauses provider use until restart and displays a
recovery message.

## Automated and browser checks

Commands use the repository-pinned Rust toolchain and locked offline dependencies:

- `cargo test --workspace --all-targets --locked --offline --quiet`: 460 passed
  (183 core + 277 application).
- `cargo clippy --all-targets --all-features --locked --offline -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `cargo build --release --locked --offline -p paradex-hedger`: passed.
- `node src/gui/live_web/app.js --self-test`: 21 passed.
- `git diff --check`: passed.

Inline tests exercise context sanitization, missing/freshness evidence, invalid
output/citations/tool calls, bounded provider responses, queue admission,
request deduplication, durable-before-provider barriers, journal failure,
in-flight manual exposure changes, shutdown, replay and authorization failure.
HTTP tests cover exact Origin/Host and per-instance token protection, request
size limits, disabled demo chat and isolation from order command responses.

Headless Chrome against the release demo with explicitly synthetic advisor
responses verified one chat POST plus same-ID receipt lookup, no chat-to-command
routing, separate drafts, proactive assistant-only unread notifications, stale
labels, literal text rendering, provider/usage display, white chat mode and a
390 px layout. This was a UI transport test, not a real model reply.

## Live read-only check

A temporary Thalex testnet observer loaded the existing local `.env`, obtained
live account and activity feeds, confirmed numeric equity, built fresh context
and queued one advisor question using the configured `x-ai/grok-4` model.
The check disabled automatic reviews, capped admissions at one, and used explicit
60-second/4,096-token test overrides. No order endpoint was called.

OpenRouter rejected the model request for authorization; no assistant reply was
published. A separate read-only request to `https://openrouter.ai/api/v1/key`
returned HTTP 401. No process key overrides the `.env` key. No secret or raw
portfolio payload was printed. Token usage and cost remain unknown.

The remaining live gate is to replace `OPENROUTER_API_KEY` locally with an active
key, restart, and validate one structured reply and its current-evidence check.
Actual `x-ai/grok-4` structured-output compatibility, reported usage and response
latency remain unverified behind the authorization rejection. Do not infer
profitability, automatic hedge readiness or completion of the wider migration.
