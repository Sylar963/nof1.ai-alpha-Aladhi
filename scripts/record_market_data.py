import argparse
import asyncio
import logging
import signal
import sys
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.config_loader import CONFIG
from src.backend.market_data.feeds import EXECUTION_SOURCES
from src.backend.market_data.recorder import CaptureConfig, record_market_data


async def _run(config):
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    registered = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
            registered.append(sig)
        except NotImplementedError:
            pass
    try:
        run_dir = await record_market_data(config, stop=stop)
        print(f"Capture complete: {run_dir}")
    finally:
        for sig in registered:
            loop.remove_signal_handler(sig)


def main():
    parser = argparse.ArgumentParser(description="Record public Binance/Paradex market data; never submits orders.")
    parser.add_argument("--output", type=Path, help="Parent directory for a new capture run")
    parser.add_argument("--duration", type=float, help="Stop after this many seconds; otherwise run until Ctrl-C")
    parser.add_argument("--sources", help="Comma-separated public source names; defaults to all four groups")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--training-replay", action="store_true",
                        help="Record only Binance BTCUSDT perp trades and Paradex BTC-USD-PERP execution depth")
    profile.add_argument("--execution-study", action="store_true",
                         help="Record public Binance spot/perp feeds and Paradex trades, BBO, snapshots and separate deltas")
    parser.add_argument("--symbol", help="Binance spot/perpetual symbol, default BTCUSDT")
    parser.add_argument("--paradex-market", help="Paradex native market, default BTC-USD-PERP")
    parser.add_argument("--max-total-bytes", type=int, help="Capture record cap for this run; stop rather than delete")
    parser.add_argument("--max-file-bytes", type=int, help="Rotate NDJSON segments at this size")
    parser.add_argument("--max-queue-bytes", type=int, help="Maximum pending serialized data")
    args = parser.parse_args()
    try:
        config = CaptureConfig.from_config(CONFIG)
        changes = {field: value for field, value in {
            "output_dir": args.output, "duration": args.duration, "symbol": args.symbol,
            "paradex_market": args.paradex_market, "max_total_bytes": args.max_total_bytes,
            "max_file_bytes": args.max_file_bytes, "max_queue_bytes": args.max_queue_bytes,
        }.items() if value is not None}
        if args.sources is not None:
            changes["sources"] = tuple(s.strip() for s in args.sources.split(","))
        if args.training_replay:
            if args.sources is not None:
                parser.error("--training-replay selects its own sources")
            changes.update(sources=("binance_perp_market", "paradex"), replay_training_only=True)
        if args.execution_study:
            if args.sources is not None:
                parser.error("--execution-study selects its own sources")
            changes.update(sources=EXECUTION_SOURCES, execution_study=True)
        config = replace(config, **changes)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        asyncio.run(_run(config))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        logging.error("Capture stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
