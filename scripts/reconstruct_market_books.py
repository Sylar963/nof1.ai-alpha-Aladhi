"""Reconstruct public Binance spot, Binance perp and Paradex order books locally."""

import argparse
import json
import shutil
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.market_data.book_reconstruction import reconstruct_books


def utc_ns(value):
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError('Provide an ISO timestamp with a UTC offset')
    return int(moment.timestamp() * 1_000_000_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--start', type=utc_ns)
    parser.add_argument('--end', type=utc_ns)
    parser.add_argument('--depth', type=int, default=15)
    parser.add_argument('--include-raw-window', action='store_true',
                        help='Copy all original records in the selected receipt-time window with their capture sequence')
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.capture.resolve()):
        parser.error('Output needs to be a new directory outside the capture')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(mkdtemp(prefix=args.output.name + '-', suffix='.tmp', dir=args.output.parent))
    try:
        raw_context = (staged / 'raw-events.ndjson').open('x') if args.include_raw_window else nullcontext()
        seed_context = (staged / 'full-seeds.ndjson').open('x') if args.include_raw_window else nullcontext()
        reference_context = (staged / 'reference-seed.ndjson').open('x') if args.include_raw_window else nullcontext()
        with (staged / 'books.ndjson').open('x') as stream, raw_context as raw, seed_context as seeds, reference_context as ref:
            report = reconstruct_books(args.capture, stream, start_ns=args.start, end_ns=args.end, depth=args.depth,
                                       raw_stream=raw, seed_stream=seeds, reference_seed_stream=ref)
        if not report['window_inside_capture']:
            raise ValueError('The recording does not cover the requested window')
        (staged / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        staged.rename(args.output)
    finally:
        if staged.exists():
            shutil.rmtree(staged)
    print(args.output / 'report.json')


if __name__ == '__main__':
    main()
