# M2 recovery and five-minute public-feed validation

Date 2026-12-02, America/Los_Angeles. Baseline commit `d0a890f`.

The current Binance/Paradex release executable ran for 300 requested seconds
with live Binance books enabled. It closed successfully after 302.3 seconds
elapsed with 169,987 durable records, 175,285,985 bytes and zero recorded gaps.
The run used the four existing production measurement sources.

## Results

| Check | Observed result |
| --- | --- |
| Live versus default Rust replay | Exact equality for the measurement snapshot and all three venue book views |
| Expired book projection | All three books reported stale and withheld executable prices at the original prefix plus three seconds and one nanosecond |
| Forced disconnect and recovery | Loopback WebSocket test observed close, gap, new session, rejected unseeded delta and replacement-snapshot recovery |
| Recovery shutdown | Stop interrupted reconnect backoff and released the transport task |
| Quote and book isolation | One venue's gap left the other venue's state intact |
| Exact units and delayed receipt | Regression tests cover integer prices/quantities and availability after receipt, with age based on original receipt |
| Native workspace tests | 158 passed |
| Validator tests | 4 passed |
| Strict Clippy and formatting | Passed |

The forced disconnect uses a loopback server through the actual transport
subscribe/reconnect path. The live exchange run did not encounter a disconnect.
These provide separate recovery and live-data evidence.

## Warmup findings

At the 180-second checkpoint, Binance Spot quotes and trades, USD-M quotes and
USD-M trades all had sufficient coverage and baseline samples for every horizon.
The final Spot trade stream had reset after a 3.0715-second interval between
prints near second 299. Its fresh price had returned, while its speed history
was still incomplete.

Paradex supplied 733 depth frames, 474 BBO frames and three trades. Depth
intervals exceeded three seconds 23 times, with a maximum of 6.1605 seconds.
The three trades had gaps of 40.9 and 19.0 seconds. The three-second freshness
rule prevented full quote/trade warmup. The final quote was recent but lacked
continuous history, and the final trade was stale. The validator preserves these
unavailable states and records readiness at 30-second replay checkpoints.

Complete warmup across every required stream was not achieved in this run.
The raw observations show the missing coverage. The freshness threshold was
kept at its configured value.

## Resources and delay

The monitored child peaked at 24,544 KiB RSS and used 8.10 user CPU seconds plus
8.81 system CPU seconds. The 151 two-second samples ended at 20,820 KiB RSS.
Every sample in the final minute was 20,820 KiB. This measures five minutes of
operation alongside the existing queue/history capacity tests.

| Source | Receipt-to-measurement-entry p99 | Observed maximum |
| --- | --- | --- |
| Binance Spot | 1.326 ms | 7.868 ms |
| Binance perpetual book | 2.907 ms | 5.931 ms |
| Binance perpetual market | 2.417 ms | 4.617 ms |
| Paradex | 0.250 ms | 0.557 ms |

The delay scope covers decoding and queueing up to measurement entry. Policy,
risk checks and order submission require their own measurements when implemented.

## Reproduction and artifacts

The added `scripts/validate_public_shadow.py` validates a closed shared capture,
compares live/replay measurements and books, projects stale data, reports delay
percentiles and preserves warmup failures. Its inline tests run with:

```bash
venv/bin/python -m pytest scripts/validate_public_shadow.py -q
venv/bin/python scripts/validate_public_shadow.py \
  --capture data/research/m2-validation-20261202/capture \
  --output data/research/m2-validation-recheck
```

The output directory must be new. The ignored local evidence is under
`data/research/m2-validation-20261202/`. It contains `resource-profile.json`,
`capture.log`, the closed `capture/` and `final-analysis/report.json` with
binary/tape hashes, warmup checkpoints, replay outputs and source diagnostics.

The current M2 acceptance record remains in progress because full Paradex
warmup was not demonstrated. The transport recovery, stale-data handling and
live/replay parity checks above passed.
