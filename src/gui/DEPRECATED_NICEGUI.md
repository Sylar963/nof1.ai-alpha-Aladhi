# DEPRECATED: legacy NiceGUI application

Effective: 2026-12-07, America/Los_Angeles.

The user explicitly requested that NiceGUI be marked deprecated for future code
trimming and that the new hedger have a single authoritative runtime. This is
deprecation of this project's NiceGUI application, not a statement about the
upstream library's support status.

The replacement is the shared Rust backend and a browser UI. The Rust core owns
reconciled account state, measurements, calculated Greeks, hedge episodes, profit
rules and risk checks. The browser consumes versioned backend state and submits
commands to that backend; it must not implement a second trading engine or repeat
financial calculations as independent truth. The venue remains authoritative for
executed fills, inventory, balances and native margin facts.

## Removal candidates

| Path | Status and removal prerequisite |
| --- | --- |
| `main.py` | Deprecated NiceGUI entry point; remove after the supported Rust/browser launcher replaces it |
| `run-desktop.sh` | Deprecated legacy launcher; remove with the legacy entry point |
| `src/gui/app.py` | Deprecated NiceGUI navigation and app setup |
| `src/gui/pages/` | Deprecated NiceGUI pages, including the NiceGUI replay wrapper |
| `src/gui/components/` | Deprecated NiceGUI widgets |
| `src/gui/services/` | Legacy UI lifecycle/state/helpers; audit and extract any shared callers before removal |
| NiceGUI/desktop dependencies in `requirements.txt` | Retained while compatibility code/tests need them; remove after an import/dependency audit |
| Legacy Python engine/database integration | Trace callers before a later cleanup; this notice does not authorize indiscriminate backend deletion |

These files remain functional for compatibility. Deprecation does not mean that
all replacement features exist, or that any trading path is activated. Starting
the deprecated launcher still starts the legacy Python engine, not the Rust bot.

## Preserve during cleanup

- `src/gui/live_web/`: the Rust-served live dashboard; preserve it.
- `src/gui/replay_web/`: browser assets selected for reuse; not deprecated by
  this NiceGUI notice.
- `src/gui/replay_server.py`: separate Python replay compatibility/reference
  server; replace only when the Rust API passes the browser contract tests.
- Immutable recordings, user configuration and secrets, research/validation
  evidence and frozen reference fixtures.
- Shared helpers until their consumers are identified and migrated.

## Cutover conditions

Provide one documented Rust/browser launch path, complete live account/fill and
readiness reporting, preserve required replay/browser behavior, and verify that
UI changes cannot bypass backend risk decisions. Then remove legacy entry points
and unreferenced modules/dependencies and update installation/package metadata.
No supported new launcher should silently fall back to the legacy Python engine.

Canonical sources: [migration design](../../docs/superpowers/specs/2026-11-30-paradex-rust-backend-design.md)
and [Rust runtime instructions](../../rust/README.md).
