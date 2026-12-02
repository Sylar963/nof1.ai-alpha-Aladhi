"""Capture and publish the daily Arena hedge practice windows."""

import argparse
import asyncio
import gzip
import json
import logging
import os
import signal
import subprocess
import sys
import time as wall_clock
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.market_data.feeds import EXECUTION_SOURCES
from src.backend.market_data.recorder import CaptureConfig, record_market_data


logger = logging.getLogger(__name__)
TIJUANA = ZoneInfo('America/Tijuana')
NEW_YORK = ZoneInfo('America/New_York')
PREROLL = timedelta(seconds=75)
POSTROLL = timedelta(seconds=5)
PARADEX_URL = 'https://api.prod.paradex.trade/v1'
# NYSE published full-day closures. Early closes retain their regular opening time.
NYSE_CLOSURES = frozenset('''2026-01-01 2026-01-19 2026-02-16 2026-04-03 2026-05-25
2026-06-19 2026-07-03 2026-09-07 2026-11-26 2026-12-25
2027-01-01 2027-01-18 2027-02-15 2027-03-26 2027-05-31 2027-06-18
2027-07-05 2027-09-06 2027-11-25 2027-12-24
2028-01-17 2028-02-21 2028-04-14 2028-05-29 2028-06-19 2028-07-04
2028-09-04 2028-11-23 2028-12-25'''.split())


@dataclass(frozen=True)
class Window:
    label: str
    start: datetime

    @property
    def end(self):
        return self.start + timedelta(minutes=30)

    @property
    def name(self):
        tag = 'ny-open' if self.label == 'New York open' else 'tijuana-range'
        return f'{self.start:%Y%m%dT%H%M%SZ}-{tag}'

    def display(self):
        return dict(label=self.label, start_utc=self.start.isoformat(), end_utc=self.end.isoformat(),
                    start_tijuana=self.start.astimezone(TIJUANA).isoformat(), end_tijuana=self.end.astimezone(TIJUANA).isoformat())


def upcoming_windows(now, tijuana_open, *, ny_every_day=False):
    windows = []
    for label, zone, starts in [('Tijuana opening range', TIJUANA, tijuana_open),
                                ('New York open', NEW_YORK, time(9, 30))]:
        for offset in range(10):
            day = now.astimezone(zone).date() + timedelta(days=offset)
            if (label == 'New York open' and not ny_every_day
                    and (day.weekday() >= 5 or day.isoformat() in NYSE_CLOSURES)):
                continue
            start = datetime.combine(day, starts, zone).astimezone(UTC)
            if start > now:
                windows.append(Window(label, start))
    return sorted(windows, key=lambda window: window.start)


async def wait_until(moment, cancel):
    while not cancel.is_set():
        seconds = (moment - datetime.now(UTC)).total_seconds()
        if seconds <= 0:
            return True
        try:
            await asyncio.wait_for(cancel.wait(), timeout=min(30, seconds))
        except TimeoutError:
            pass
    return False


async def capture_option_marks(path, stop):
    params = {'market': 'ALL', 'asset_kind': 'OPTION,PERP_OPTION', 'base_asset': 'BTC'}

    def save(available, payload):
        with gzip.open(path, 'at', encoding='utf-8') as handle:
            handle.write(json.dumps({'available_at_ns': available, 'payload': payload}, separators=(',', ':')) + '\n')

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12)) as client:
        while not stop.is_set():
            delay = 20
            try:
                async with client.get(PARADEX_URL + '/markets/summary', params=params) as response:
                    if response.status == 429 and response.headers.get('Retry-After', '').isdigit():
                        delay = max(delay, int(response.headers['Retry-After']))
                    response.raise_for_status()
                    body = await response.json()
                    available = wall_clock.time_ns()
                if not isinstance(body.get('results'), list) or not body['results']:
                    raise ValueError('empty BTC option market summary')
                await asyncio.to_thread(save, available, body)
            except (aiohttp.ClientError, TimeoutError, ValueError, OSError) as exc:
                logger.warning('BTC option marks unavailable: %s', exc)
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except TimeoutError:
                pass


async def snapshot_positions(token_file, destination):
    """Read the optional local token once. Retain only the signed open sizes."""
    if token_file is None:
        return
    try:
        if os.stat(token_file).st_mode & 0o077:
            raise ValueError('read-only token file must be private (chmod 600)')
        token = token_file.read_text().strip()
        if not token or any(character.isspace() for character in token):
            raise ValueError('invalid token file')
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12)) as client:
            async with client.get(PARADEX_URL + '/positions', headers={'Authorization': 'Bearer ' + token},
                                  allow_redirects=False) as response:
                if response.status != 200:
                    logger.warning('Paradex starting positions unavailable (HTTP %s)', response.status)
                    return
                body = await response.json()
                available = wall_clock.time_ns()
        rows = [{name: item.get(name) for name in ('market', 'size', 'side', 'status')}
                for item in body['results'] if item.get('status') == 'OPEN']
        with os.fdopen(os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as handle:
            json.dump(dict(available_at_ns=available, results=rows), handle)
    except (aiohttp.ClientError, TimeoutError, OSError, ValueError, KeyError):
        logger.warning('Could not save the optional Paradex starting positions; public capture continues')


def process_window(directory, source, window):
    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *map(str, args)], check=True)

    rebuilt = directory / 'reconstructed'
    audit = directory / 'feed-audit.json'
    run('reconstruct_market_books.py', '--capture', source, '--start', window.start.isoformat(), '--end',
        window.end.isoformat(), '--include-raw-window', '--output', rebuilt)
    run('audit_paradex_execution_feed.py', '--capture', source, '--output', audit)
    if window.label == 'Tijuana opening range':
        range_file = directory / 'opening-range.json'
        result = derive_evening_range(rebuilt / 'raw-events.ndjson', window)
        if result is not None:
            range_file.write_text(json.dumps(result, indent=2) + '\n')
        else:
            logger.warning('Evening range coverage is incomplete for %s', window.name)
    else:
        today = window.start.astimezone(TIJUANA).date()
        prior = today - timedelta(days=1)
        # The NY replay uses only the previous evening's saved range.
        candidates = sorted(directory.parent.glob('*-tijuana-range/opening-range.json'))
        range_file = next((path for path in reversed(candidates)
                           if json.loads(path.read_text())['tijuana_date'] == prior.isoformat()),
                          directory / 'missing-opening-range.json')
    run('publish_reconstructed_replay.py', '--reconstruction', rebuilt, '--audit', audit, '--session-label',
        window.label, '--options', directory / 'options.ndjson.gz', '--portfolio', directory / 'positions.json',
        '--reference-range', range_file)


def derive_evening_range(raw_path, window):
    start = int(window.start.timestamp()) * 1_000_000_000
    end = start + 15 * 60 * 1_000_000_000
    times = []
    prices = []
    with raw_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('source') != 'binance_perp_market':
                continue
            if row['kind'] in {'gap', 'quarantine', 'connection_end'} and start <= row['received_at_ns'] < end:
                return None
            when = row.get('source_transaction_time_ns')
            if row['kind'] == 'trade' and type(when) is int and start <= when < end:
                times.append(when)
                prices.append(Decimal(row['payload']['p']))
    edges = [start, *sorted(times), end]
    if not prices or min(prices) == max(prices) or any(b - a > 30_000_000_000 for a, b in zip(edges, edges[1:])):
        return None
    return dict(source='Binance BTCUSDT perpetual trades', tijuana_date=window.start.astimezone(TIJUANA).date().isoformat(),
                start_ns=start, end_ns=end, high=str(max(prices)), low=str(min(prices)))


async def capture_window(window, directory, cancel, token_file):
    directory.mkdir(parents=True)
    (directory / 'window.json').write_text(json.dumps(window.display(), indent=2) + '\n')
    marks_stop = asyncio.Event()
    options = asyncio.create_task(capture_option_marks(directory / 'options.ndjson.gz', marks_stop))

    async def seed_positions():
        if token_file is not None and await wait_until(window.start - timedelta(seconds=5), cancel):
            await snapshot_positions(token_file, directory / 'positions.json')

    positions = asyncio.create_task(seed_positions())
    timer = asyncio.create_task(wait_until(window.end + POSTROLL, cancel))
    stop = asyncio.Event()
    config = CaptureConfig(output_dir=directory / 'capture', sources=EXECUTION_SOURCES, execution_study=True,
                           max_total_bytes=8 * 1024**3)
    recorder = asyncio.create_task(record_market_data(config, stop=stop))
    try:
        await asyncio.wait((recorder, timer), return_when=asyncio.FIRST_COMPLETED)
        stop.set()
        source = await recorder
    finally:
        timer.cancel()
        marks_stop.set()
        if not positions.done() and datetime.now(UTC) < window.start - timedelta(seconds=5):
            positions.cancel()
        await asyncio.gather(timer, options, positions, return_exceptions=True)
    if not cancel.is_set():
        await asyncio.to_thread(process_window, directory, source, window)


async def serve(args):
    cancel = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, cancel.set)
    while not cancel.is_set():
        choices = upcoming_windows(datetime.now(UTC), args.tijuana_open, ny_every_day=args.ny_every_day)
        window = next(item for item in choices if not (args.output / item.name).exists())
        logger.info('Next capture: %s', window.display())
        if not await wait_until(window.start - PREROLL, cancel):
            break
        if datetime.now(UTC) >= window.start:
            logger.warning('Missed %s while the scheduler was offline or asleep', window.name)
            continue
        try:
            await capture_window(window, args.output / window.name, cancel, args.positions_token_file)
        except Exception:
            logger.exception('Capture or publishing failed for %s. Original observations remain in the session directory.', window.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tijuana-open', type=time.fromisoformat, default=time(20))
    parser.add_argument('--ny-every-day', action='store_true', help='Collect the New York clock window on closed-market days too')
    parser.add_argument('--output', type=Path, default=Path('data/daily_replay'))
    parser.add_argument('--positions-token-file', type=Path, help='Optional private file containing a Paradex read-only bearer token')
    parser.add_argument('--show-next', action='store_true')
    args = parser.parse_args()
    if args.tijuana_open.tzinfo is not None or args.tijuana_open.second or args.tijuana_open.microsecond:
        parser.error('--tijuana-open must be a local HH:MM')
    if args.show_next:
        print(json.dumps([item.display() for item in upcoming_windows(datetime.now(UTC), args.tijuana_open,
                                                                      ny_every_day=args.ny_every_day)[:4]], indent=2))
        return
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    asyncio.run(serve(args))


if __name__ == '__main__':
    main()
