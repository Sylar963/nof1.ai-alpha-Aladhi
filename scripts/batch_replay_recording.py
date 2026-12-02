"""Publish 15-minute Arena Replay batches from an existing joint capture."""

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.market_data.replay_batches import BATCH_ROOT, publish_replay_batches


async def run(args):
    stop = asyncio.Event() if args.follow else None
    if stop is not None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:
                pass
    await publish_replay_batches(args.capture, args.output, stop=stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=BATCH_ROOT)
    parser.add_argument('--follow', action='store_true', help='publish new batches until the capture closes')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    print(f'Publishing 15-minute batches from {args.capture} to {args.output}', flush=True)
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
