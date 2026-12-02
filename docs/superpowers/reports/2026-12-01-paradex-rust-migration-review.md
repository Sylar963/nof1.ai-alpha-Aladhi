# Rust migration review

Reviewed 2026-12-01, America/Los_Angeles. The review covers the current working
tree on top of commit `9d432aa`, including the uncommitted M2 implementation.

## Migration position

M0 and M1 are implemented. M2 has public feed decoding, capture, exact-unit book
state and live Binance snapshot alignment. Combining those feeds into one live
measurement owner remains pending. M3 portfolio/account state, M4 hedge policy
and simulation, and M5 execution/API cutover remain pending. The design now
distinguishes implemented behavior from the target architecture.

The current live command runs one source per process and updates a book inside
its feed task. Offline replay runs OR, speed and acceptance measurements. The
single live state owner in the target design is the main remaining M2 integration.
The previous 20-second captures demonstrate live snapshot/diff alignment. The
local 350 ms event-to-order budget requires an execution path and separate
measurements.

## Confirmed findings

| Priority | Finding | Disposition |
| --- | --- | --- |
| P1 | A bounded Binance REST snapshot could expose an incorrect best price after its known levels were removed, because deeper prices had incomplete coverage | Fixed with per-side snapshot coverage boundaries |
| P1 | Journal failure partway through a batch could publish record/byte totals for data that had not reached the sync barrier | Fixed by advancing durable totals only after batch synchronization |
| P1 | Transport panic could close a partial journal as healthy when the consumer received EOF | Fixed with an explicit producer-completion check before healthy close |
| P2 | Early worker errors could leave the journal open without a failed status | Fixed with best-effort failure publication when an unclosed journal is dropped |
| P2 | Capture directory creation did not sync the parent directory entry | Fixed |
| P2 | WebSocket handshake throttling did not honor the venue retry delay | Fixed with handshake cooldown handling |
| P2 | Cancelling an in-flight snapshot could permit a new REST request before the ordinary retry interval | Fixed by reserving the next request time before issuing the request |
| P2 | A ready frame could pass the expired absolute subscription deadline | Fixed with an explicit deadline check |
| P2 | REST snapshot receipt time included JSON parsing time | Fixed by stamping receipt before decoding |
| P2 | USD-M REST snapshot exchange E/T timestamps were omitted from normalized provenance | Fixed with checked timestamp conversion |
| P2 | Python book reconstruction expects alignment markers absent from Rust captures | Open compatibility issue |

The open compatibility issue is reproducible with
`reconstruct_books(capture_path, StringIO())` on the saved Rust release captures
`rust-m2-live-book-release-{spot,perp}-20261201`. The command produces zero book
states and reports 173 Spot and 172 USD-M `awaiting_seed` rows. Rust capture
measurement replay succeeds, and the archived depth projections were separately
reconstructed from raw payloads. The Python reconstruction consumer expects a
`depth_alignment` event with buffered ordinal evidence. Rust currently publishes
installation state on `depth_snapshot` and subsequent depth rows. Supporting
that consumer is required before accepting archive compatibility for M2.
When the covered portion of a capped snapshot is exhausted, the corrected book
returns unavailable prices. It recovers if covered prices return or a fresh
snapshot is installed. Automatic reseeding for this condition remains pending.

## Validation scope

Follow-up on 2026-12-02 resolved the two open implementation findings for new
captures. Rust now emits alignment records accepted by Python reconstruction,
and automatically requests a replacement snapshot after coverage exhaustion.
The saved development archives used in the original reproduction retain their
earlier format. The [shared public validation](2026-12-02-shared-public-shadow.md)
records live recovery, reconstruction and exact Rust replay parity.

Focused inline regressions cover the corrected failure cases. The final
workspace run passed 141 Rust tests, strict Clippy, formatting and a release
build. Frozen M1 Python parity checkpoints continue to run inside the native test suite.
The review does not substitute for sustained multi-feed and reconnect validation.
