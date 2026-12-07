"""Validate a closed shared Rust capture and write reproducible replay evidence."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.market_data.storage import iter_capture_records


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def delay_summary(values):
    ordered = sorted(values)
    if not ordered:
        return {'samples': 0}
    def percentile(fraction):
        return ordered[math.ceil(len(ordered) * fraction) - 1] / 1_000_000
    return {
        'samples': len(ordered), 'p50_ms': percentile(.5),
        'p95_ms': percentile(.95), 'p99_ms': percentile(.99),
        'p999_ms': percentile(.999), 'max_ms': ordered[-1] / 1_000_000,
    }


def warmup_summary(snapshot):
    result = {}
    for source, state in snapshot['sources'].items():
        result[source] = {}
        for kind in ('quote', 'trade'):
            stream = state[kind]
            result[source][kind] = {
                'stream_reason': stream['reason'],
                'horizons': {
                    horizon: {'reason': view['reason'], 'baseline_samples': view['baseline_samples']}
                    for horizon, view in stream['horizons'].items()
                },
            }
    return result


def warmup_gaps(warmup):
    capabilities = {
        'binance_spot': ('quote', 'trade'),
        'binance_perp_book': ('quote',),
        'binance_perp_market': ('trade',),
        'paradex': ('quote', 'trade'),
    }
    incomplete = []
    for source, kinds in capabilities.items():
        for kind in kinds:
            stream = warmup[source][kind]
            horizons = {name: view['reason'] for name, view in stream['horizons'].items() if view['reason'] is not None}
            if stream['stream_reason'] is not None or horizons:
                incomplete.append({'source': source, 'stream': kind,
                                   'reason': stream['stream_reason'], 'horizons': horizons})
    return incomplete


def validate(capture, binary, output):
    capture = capture.resolve()
    binary = binary.resolve()
    live = json.loads((capture / 'shadow.json').read_bytes())
    if live.get('schema_version') != 2:
        raise ValueError('expected a shared shadow report with schema_version 2')
    manifest = json.loads((capture / 'manifest.json').read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    result = {'status': 'running', 'capture': str(capture), 'binary': str(binary),
              'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest()}
    write_json(output / 'report.json', result)
    counts = Counter()
    gaps = Counter()
    delays = defaultdict(lambda: array('Q'))
    records = 0
    last_receipt = {}
    spacing = {}
    freshness_ns = round(live['snapshot']['config']['max_age_s'] * 1_000_000_000)
    checkpoints = []
    next_checkpoint = 30_000_000_000
    for row in iter_capture_records(capture):
        records += 1
        if row['available_monotonic_ns'] >= next_checkpoint:
            checkpoints.append({'sequence': records})
            next_checkpoint = (row['available_monotonic_ns'] // 30_000_000_000 + 1) * 30_000_000_000
        source, kind = row.get('source'), row['kind']
        counts[(source, kind)] += 1
        if kind == 'gap':
            gaps[(source, row.get('reason'))] += 1
        if kind in ('trade', 'bbo', 'depth'):
            key = (source, kind)
            received = row['received_monotonic_ns']
            if key in last_receipt:
                interval = received - last_receipt[key]
                summary = spacing.setdefault(key, {'max_interval_ns': 0, 'intervals_over_freshness': 0})
                summary['max_interval_ns'] = max(summary['max_interval_ns'], interval)
                summary['intervals_over_freshness'] += interval > freshness_ns
            last_receipt[key] = received
            delay = row['available_monotonic_ns'] - row['received_monotonic_ns']
            if delay < 0:
                raise ValueError('observation availability precedes receipt')
            delays[source].append(delay)
    if records != live['observed_records']:
        raise ValueError('live report does not match the durable record prefix')
    record_hash = hashlib.sha256()
    for segment in sorted(capture.glob('records-*.ndjson')):
        with segment.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                record_hash.update(block)
    config = output / 'config.json'
    write_json(config, live['snapshot']['config'])
    replay = output / 'replay.ndjson'
    command = [str(binary), 'replay', '--capture', str(capture), '--config', str(config), '--output', str(replay)]
    subprocess.run(command, check=True, timeout=180)
    observed = json.loads(replay.read_bytes())
    if observed['snapshot'] != live['snapshot'] or observed.get('books') != live['books']:
        raise ValueError('live and replay measurement/book snapshots differ')
    if not checkpoints or checkpoints[-1]['sequence'] != records:
        checkpoints.append({'sequence': records})
    history_path = output / 'warmup-checkpoints.json'
    write_json(history_path, checkpoints)
    history_output = output / 'warmup.ndjson'
    subprocess.run(command[:-1] + [str(history_output), '--checkpoints', str(history_path)], check=True, timeout=180)
    trajectory = []
    first_ready = {}
    for line in history_output.read_text().splitlines():
        point = json.loads(line)
        summary = warmup_summary(point['snapshot'])
        missing = warmup_gaps(summary)
        for source, streams in summary.items():
            for kind, stream in streams.items():
                if stream['stream_reason'] is None and all(view['reason'] is None for view in stream['horizons'].values()):
                    first_ready.setdefault(f'{source}.{kind}', point['snapshot']['as_of_ns'])
        trajectory.append({'sequence': point['sequence'], 'as_of_ns': point['snapshot']['as_of_ns'],
                           'all_required_streams_ready': not missing, 'incomplete': missing})
    stale_now = live['snapshot']['as_of_ns'] + live['book_max_age_ns'] + 1
    checkpoints = output / 'stale-checkpoint.json'
    write_json(checkpoints, [{'sequence': records, 'now_ns': stale_now}])
    stale_output = output / 'stale.ndjson'
    subprocess.run(command[:-1] + [str(stale_output), '--checkpoints', str(checkpoints)], check=True, timeout=180)
    stale = json.loads(stale_output.read_bytes())
    if any(view['observation'] is not None for view in stale['books'].values()):
        raise ValueError('an expired book retained executable prices')
    warmup = warmup_summary(live['snapshot'])
    incomplete = warmup_gaps(warmup)
    result.update({
        'status': 'passed', 'records': records, 'capture_records_sha256': record_hash.hexdigest(),
        'record_counts': [{'source': source, 'kind': kind, 'count': count} for (source, kind), count in sorted(counts.items())],
        'gaps': [{'source': source, 'reason': reason, 'count': count} for (source, reason), count in sorted(gaps.items())],
        'receipt_to_measurement_entry': {source: delay_summary(values) for source, values in sorted(delays.items())},
        'observation_spacing': [{'source': source, 'kind': kind, **summary}
                                for (source, kind), summary in sorted(spacing.items())],
        'warmup': warmup, 'measurement_warmup_complete': not incomplete,
        'incomplete_measurement_streams': incomplete,
        'warmup_trajectory': trajectory, 'first_ready_ns_by_stream': first_ready,
        'ever_all_required_streams_ready': any(point['all_required_streams_ready'] for point in trajectory),
        'live_replay_measurements_equal': True, 'live_replay_books_equal': True,
        'stale_projection_withholds_all_books': True,
        'stale_book_states': {source: view['status'] for source, view in stale['books'].items()},
        'sources': manifest['sources'],
    })
    write_json(output / 'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--binary', type=Path, default=ROOT / 'rust/target/release/paradex-hedger')
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    try:
        result = validate(options.capture, options.binary, options.output)
    except Exception as error:
        report_path = options.output / 'report.json'
        if report_path.is_file():
            result = json.loads(report_path.read_bytes())
            result.update(status='failed', error=str(error))
            write_json(report_path, result)
        raise
    print(json.dumps({key: result[key] for key in ('status', 'records', 'gaps', 'live_replay_measurements_equal', 'live_replay_books_equal')}))


import unittest


class TestPublicShadowValidation(unittest.TestCase):
    def test_delay_percentiles_use_nanoseconds_and_nearest_rank(self):
        result = delay_summary(array('Q', range(1_000_000, 101_000_000, 1_000_000)))
        self.assertEqual(result['p50_ms'], 50)
        self.assertEqual(result['p99_ms'], 99)
        self.assertEqual(result['max_ms'], 100)

    def test_missing_samples_do_not_claim_a_zero_delay(self):
        self.assertEqual(delay_summary([]), {'samples': 0})

    def test_incomplete_warmup_retains_the_actual_reason(self):
        stream = {'reason': 'stale', 'horizons': {'120': {'reason': 'insufficient_coverage', 'baseline_samples': 0}}}
        result = warmup_summary({'sources': {'paradex': {'quote': stream, 'trade': stream}}})
        self.assertEqual(result['paradex']['quote']['stream_reason'], 'stale')
        self.assertEqual(result['paradex']['quote']['horizons']['120']['reason'], 'insufficient_coverage')

    def test_warmup_gate_ignores_streams_a_source_does_not_supply(self):
        ready = {'stream_reason': None, 'horizons': {'120': {'reason': None, 'baseline_samples': 30}}}
        unused = {'stream_reason': 'missing', 'horizons': {'120': {'reason': 'insufficient_coverage', 'baseline_samples': 0}}}
        warmup = {
            'binance_spot': {'quote': ready, 'trade': ready},
            'binance_perp_book': {'quote': ready, 'trade': unused},
            'binance_perp_market': {'quote': unused, 'trade': ready},
            'paradex': {'quote': ready, 'trade': ready},
        }
        self.assertEqual(warmup_gaps(warmup), [])
        warmup['paradex']['quote'] = unused
        self.assertEqual(warmup_gaps(warmup)[0]['source'], 'paradex')


if __name__ == '__main__':
    main()
