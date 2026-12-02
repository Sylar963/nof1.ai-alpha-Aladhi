"""Publish a 15-minute replay from verified market book reconstruction."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from heapq import merge
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.market_data.replay_batches import BATCH_NS, BATCH_ROOT


def json_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def reference_rows(path):
    available = 0
    for row in json_rows(path):
        available = max(available, row['received_monotonic_ns'])
        if row.get('source') == 'binance_perp_market' and row['kind'] in {'trade', 'gap', 'connection_end', 'quarantine'}:
            yield {**row, 'received_monotonic_ns': available}


def paradex_rows(path):
    previous_book = None
    for row in json_rows(path):
        if row['source'] != 'paradex_deltas':
            continue
        if row['status'] == 'book':
            levels = (row['bids'], row['asks'])
            if levels == previous_book:
                continue  # An unchanged top of book does not replenish liquidity.
            previous_book = levels
            payload = {'pkg_type': 'SNAPSHOT', 'bids': levels[0], 'asks': levels[1]}
            kind = 'depth'
        else:
            if previous_book is None:
                continue
            previous_book = None
            payload, kind = None, 'gap'
        yield {'capture_schema_version': 1, 'capture_sequence': row['capture_sequence'],
               'session_id': row['session_id'], 'source': 'paradex', 'market': 'BTC-USD-PERP',
               'kind': kind, 'source_sequence': row['source_sequence'],
               'received_at_ns': row['received_at_ns'], 'received_monotonic_ns': row['available_monotonic_ns'],
               'source_event_time_ns': row['source_event_time_ns'], 'source_transaction_time_ns': None,
               'payload': payload, 'encoding': 'reconstructed_public_deltas',
               'reconstruction_status': row['status'], 'window_seed': row.get('window_seed', False)}


def publish(reconstruction, audit, output, *, session_label=None, options=None, portfolio=None, reference_range=None):
    report = json.loads((reconstruction / 'report.json').read_text())
    capture = Path(report['capture'])
    validation = json.loads(audit.read_text())
    checks = validation['reconstruction'].get('same_sequence_snapshot_checks', 0)
    matches = validation['reconstruction'].get('same_sequence_depth_matches', 0)
    start, end = report['window_start_ns'], report['window_end_ns']
    duration = 2 * BATCH_NS if session_label else BATCH_NS
    if (not report['window_inside_capture'] or not isinstance(start, int) or end - start != duration
            or 'paradex_deltas' not in report['books_seeded_before_window'] or not report['raw_window_records']):
        raise ValueError('Replay needs the full requested window, a prior Paradex book seed and raw records')
    manifest = json.loads((capture / 'manifest.json').read_text())
    status = json.loads((capture / 'status.json').read_text())
    audited = validation['capture_outcome'] == 'completed' or (
        validation['capture_outcome'] is None and isinstance(manifest.get('replay_snapshot_of'), str))
    if (Path(validation['capture']).resolve() != capture.resolve() or not audited or not status['closed']
            or status['failed'] or not checks or matches != checks):
        raise ValueError('Replay needs a matching same-sequence audit from the same closed capture or frozen checkpoint')
    stamp = datetime.fromtimestamp(start // 1_000_000_000, timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    key = hashlib.sha256(str(capture).encode()).hexdigest()[:12]
    duration_minutes = duration // (60 * 1_000_000_000)
    destination = output / f'{stamp}-{key}-{duration_minutes}m-rebuilt'
    output.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    sources = [source for source in manifest['sources'] if source['name'] in {'paradex', 'binance_perp_market'}]
    staged = Path(mkdtemp(prefix=destination.name + '-', suffix='.tmp', dir=output))
    counts, first, last, size = Counter(), None, None, 0
    try:
        reference_seed = reconstruction / 'reference-seed.ndjson'
        seeds = json_rows(reference_seed) if reference_seed.is_file() else ()
        inputs = merge(seeds, reference_rows(reconstruction / 'raw-events.ndjson'), paradex_rows(reconstruction / 'books.ndjson'),
                       key=lambda row: row['capture_sequence'])
        with (staged / 'records-00000000000000000001.ndjson').open('xb') as stream:
            for sequence, row in enumerate(inputs, 1):
                original = row['capture_sequence']
                first = original if first is None else first
                last = original
                counts[row['kind']] += 1
                line = (json.dumps({**row, 'parent_capture_sequence': original, 'capture_sequence': sequence},
                                   separators=(',', ':'), allow_nan=False) + '\n').encode()
                stream.write(line)
                size += len(line)
        if not counts['trade'] or not counts['depth']:
            raise ValueError('Replay needs Binance trade and reconstructed Paradex book records')
        manifest.update(run_id=destination.name, sources=sources,
                        settings={**manifest['settings'], 'replay_training_only': True},
                        replay_batch={'parent_capture': str(capture), 'start_ns': start, 'end_ns': end,
                                      'first_parent_sequence': first, 'last_parent_sequence': last,
                                      'binance_trade_records': counts['trade'], 'paradex_depth_records': counts['depth'],
                                      'gaps': counts['gap'], 'book_source': 'paradex_deltas',
                                      'duration_minutes': duration_minutes, 'session_label': session_label,
                                      'reference_range': json.loads(reference_range.read_text())
                                      if reference_range and reference_range.is_file() else None,
                                      'reconstruction': str(reconstruction.resolve()),
                                      'same_sequence_snapshot_matches': matches})
        if options is not None and options.is_file():
            shutil.copyfile(options, staged / 'options.ndjson.gz')
        if portfolio is not None and portfolio.is_file():
            shutil.copyfile(portfolio, staged / 'positions.json')
        status = dict(durable_bytes=size, durable_records=sum(counts.values()), closed=True, failed=False)
        (staged / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        (staged / 'status.json').write_text(json.dumps(status) + '\n')
        staged.rename(destination)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reconstruction', required=True, type=Path)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=BATCH_ROOT)
    parser.add_argument('--session-label', choices=('Tijuana opening range', 'New York open'))
    parser.add_argument('--options', type=Path)
    parser.add_argument('--portfolio', type=Path)
    parser.add_argument('--reference-range', type=Path)
    args = parser.parse_args()
    print(publish(args.reconstruction, args.audit, args.output, session_label=args.session_label,
                  options=args.options, portfolio=args.portfolio, reference_range=args.reference_range))


if __name__ == '__main__':
    main()
