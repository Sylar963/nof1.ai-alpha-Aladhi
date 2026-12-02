"""Publish finished quarter-hour replay files from a durable continuous capture."""

import asyncio
import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.backend.market_data.storage import CaptureStorageError


BATCH_NS = 15 * 60 * 1_000_000_000
BATCH_ROOT = Path('data/replay_batches')
MARKETS = {'binance_perp_market': ('BTCUSDT', 'trade'), 'paradex': ('BTC-USD-PERP', 'depth')}
LIFECYCLE = {'connection_attempt', 'connected', 'connection_end', 'gap', 'quarantine'}
logger = logging.getLogger(__name__)


class ReplayBatchWriter:
    def __init__(self, source: Path, output: Path = BATCH_ROOT):
        self.source = source.resolve()
        self.output = output
        self.manifest = json.loads((self.source / 'manifest.json').read_bytes())
        self.sources = [item for item in self.manifest.get('sources', []) if item.get('name') in MARKETS]
        if {item['name']: item['market'] for item in self.sources} != {name: pair[0] for name, pair in MARKETS.items()}:
            raise ValueError('15-minute training batches require Binance BTCUSDT perpetual trades and Paradex BTC-USD-PERP depth')
        self.output.mkdir(parents=True, exist_ok=True)
        self.key = hashlib.sha256(os.fsencode(self.source)).hexdigest()[:12]
        self.path_index = self.file_offset = self.bytes_read = self.sequence = 0
        self.wall_ns = 0
        self.window = None
        self.staged = self.destination = self.stream = None
        self.counts = Counter()
        self.records = self.bytes_written = 0
        self.first_sequence = self.last_sequence = None

    def _destination(self, window):
        stamp = datetime.fromtimestamp(window // 1_000_000_000, timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        return self.output / f'{stamp}-{self.key}-15m'

    def _start_window(self, window, *, complete_start):
        self.window = window
        self.counts.clear()
        self.records = self.bytes_written = 0
        self.first_sequence = self.last_sequence = None
        self.destination = self._destination(window)
        if complete_start and not self.destination.exists():
            self.staged = Path(tempfile.mkdtemp(prefix=self.destination.name + '-', suffix='.tmp', dir=self.output))
            self.stream = (self.staged / 'records-00000000000000000001.ndjson').open('xb')

    def _finish_window(self):
        if self.stream is None:
            return
        if not self.counts['trade'] or not self.counts['depth']:
            self.close()
            return
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        self.stream = None
        manifest = dict(self.manifest, run_id=self.destination.name, sources=self.sources,
                        settings={**self.manifest.get('settings', {}), 'replay_training_only': True},
                        replay_batch={
                            'parent_capture': str(self.source), 'start_ns': self.window,
                            'end_ns': self.window + BATCH_NS,
                            'first_parent_sequence': self.first_sequence, 'last_parent_sequence': self.last_sequence,
                            'binance_trade_records': self.counts['trade'], 'paradex_depth_records': self.counts['depth'],
                            'gaps': self.counts['gap'] + self.counts['quarantine'],
                        })
        status = dict(durable_records=self.records, durable_bytes=self.bytes_written, closed=True, failed=False)
        for name, data in [('manifest.json', manifest), ('status.json', status)]:
            with (self.staged / name).open('x') as stream:
                json.dump(data, stream)
                stream.flush()
                os.fsync(stream.fileno())
        try:
            self.staged.rename(self.destination)
            logger.info('Published %s (%s Binance trades, %s Paradex snapshots)',
                        self.destination, self.counts['trade'], self.counts['depth'])
        except OSError:
            if not self.destination.exists():
                raise
        finally:
            self.close()

    def _record(self, record):
        self.wall_ns = max(self.wall_ns, record['received_at_ns'])
        window = self.wall_ns // BATCH_NS * BATCH_NS
        if window != self.window:
            previous = self.window
            self._finish_window()
            # The initial fragment has no observations before its first receipt.
            self._start_window(window, complete_start=previous is not None or self.wall_ns == window)
        if self.stream is None:
            return
        source, kind = record.get('source'), record['kind']
        contract = MARKETS.get(source)
        if contract is None or (kind not in LIFECYCLE and (record.get('market'), kind) != contract):
            return
        self.records += 1
        self.counts[kind] += 1
        original = record['capture_sequence']
        self.first_sequence = self.first_sequence if self.first_sequence is not None else original
        self.last_sequence = original
        line = (json.dumps({**record, 'parent_capture_sequence': original, 'capture_sequence': self.records},
                           separators=(',', ':'), allow_nan=False) + '\n').encode()
        self.stream.write(line)
        self.bytes_written += len(line)

    def poll(self) -> bool:
        """Consume bytes committed by fsync and return whether the parent stopped."""
        status = json.loads((self.source / 'status.json').read_bytes())
        limit = status['durable_bytes']
        segments = sorted(self.source.glob('records-*.ndjson'))
        while self.bytes_read < limit and self.path_index < len(segments):
            with segments[self.path_index].open('rb') as stream:
                stream.seek(self.file_offset)
                while self.bytes_read < limit and (line := stream.readline(limit - self.bytes_read)):
                    if not line.endswith(b'\n'):
                        raise CaptureStorageError('replay batch encountered a torn durable record')
                    record = json.loads(line)
                    if record['capture_sequence'] != self.sequence + 1:
                        raise CaptureStorageError('replay batch source sequence is discontinuous')
                    self._record(record)
                    self.sequence += 1
                    self.bytes_read += len(line)
                    self.file_offset += len(line)
                if self.bytes_read < limit:
                    self.path_index += 1
                    self.file_offset = 0
        if self.bytes_read != limit or self.sequence != status['durable_records']:
            raise CaptureStorageError('replay batch source disagrees with its durable status')
        return status['closed'] or status['failed']

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.staged is not None:
            shutil.rmtree(self.staged, ignore_errors=True)
            self.staged = None


async def publish_replay_batches(source, output=BATCH_ROOT, *, stop=None):
    writer = ReplayBatchWriter(source, output)
    try:
        while True:
            final_poll = stop is None or stop.is_set()
            if await asyncio.to_thread(writer.poll) or final_poll:
                return
            try:
                await asyncio.wait_for(stop.wait(), timeout=1)
            except TimeoutError:
                pass
    finally:
        writer.close()
