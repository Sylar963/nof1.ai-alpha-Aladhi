"""Disk-backed replay index and immutable checkpoints of active captures."""

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from contextlib import closing
from uuid import uuid4

from src.backend.market_data.storage import iter_capture_records
from src.backtest.paradex_replay import inspect_capture, replay_records
from src.backend.market_data.trades import binance_trade_print, trade_print


INDEX_VERSION = 3


def has_binance_reference(manifest, market):
    return market == 'BTC-USD-PERP' and any(
        source.get('name') == 'binance_perp_market' and source.get('market') == 'BTCUSDT'
        for source in manifest.get('sources', [])
    )


def replay_index_path(source: Path, market: str, status: dict, manifest: bytes, cache_dir: Path) -> Path:
    segments = sorted(source.glob('records-*.ndjson'))
    tape = source / 'chart-trades.ndjson'
    files = segments + ([tape] if tape.exists() else [])
    signature = json.dumps([INDEX_VERSION, str(source), market, status, hashlib.sha256(manifest).hexdigest(),
                            [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]])
    key = hashlib.sha256(signature.encode()).hexdigest()[:24]
    return (cache_dir / f'{key}.sqlite').resolve()


def read_index_summary(path: Path) -> dict:
    with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)) as db:
        return json.loads(db.execute('SELECT value FROM metadata').fetchone()[0])


def _validate_checkpoint(path, manifest, status):
    try:
        stored_manifest = json.loads((path / 'manifest.json').read_text())
        stored_status = json.loads((path / 'status.json').read_text())
    except (OSError, ValueError) as exc:
        raise ValueError('existing checkpoint provenance is missing or invalid') from exc
    if stored_manifest != manifest or stored_status != status:
        raise ValueError('existing checkpoint provenance does not match the source durable prefix')


def snapshot_capture(source: Path, destination: Path) -> Path:
    source = Path(source).resolve()
    status = json.loads((source / 'status.json').read_text())
    if status.get('failed') or any(type(status.get(key)) is not int or status[key] <= 0
                                   for key in ('durable_bytes', 'durable_records')):
        raise ValueError('capture has no healthy durable checkpoint')
    manifest = json.loads((source / 'manifest.json').read_text())
    identity = json.dumps([str(source), manifest, status['durable_records'], status['durable_bytes']], sort_keys=True)
    key = hashlib.sha256(identity.encode()).hexdigest()[:24]
    path = Path(destination) / f"{source.name}-checkpoint-{status['durable_records']}-{key}"
    manifest.update(run_id=path.name, replay_snapshot_of=str(source),
                    snapshot_durable_records=status['durable_records'])
    checkpoint_status = {**status, 'closed': True}
    if path.exists():
        _validate_checkpoint(path, manifest, checkpoint_status)
        return path
    temporary = path.with_name(path.name + '-' + uuid4().hex + '.tmp')
    temporary.mkdir(parents=True)
    try:
        remaining = status['durable_bytes']
        for segment in sorted(source.glob('records-*.ndjson')):
            if not remaining:
                break
            with segment.open('rb') as incoming, (temporary / segment.name).open('xb') as outgoing:
                while remaining:
                    block = incoming.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    outgoing.write(block)
                    remaining -= len(block)
        if remaining:
            raise ValueError('durable checkpoint exceeds available capture bytes')
        (temporary / 'manifest.json').write_text(json.dumps(manifest))
        (temporary / 'status.json').write_text(json.dumps(checkpoint_status))
        for _ in iter_capture_records(temporary):
            pass
        try:
            temporary.rename(path)
        except OSError:
            try:
                _validate_checkpoint(path, manifest, checkpoint_status)
            except ValueError:
                pass
            else:
                shutil.rmtree(temporary)
                return path
            raise
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return path


class IndexedCapture:
    """Validate raw frames once; subsequent attempts read a compact SQLite cursor."""

    def __init__(self, source: Path, market='BTC-USD-PERP', cache_dir=Path('data/replay_cache')):
        self.source = Path(source).resolve()
        status = json.loads((self.source / 'status.json').read_text())
        if status.get('closed') is not True or status.get('failed'):
            raise ValueError('use a completed capture or a frozen checkpoint')
        directory = Path(cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = replay_index_path(self.source, market, status, (self.source / 'manifest.json').read_bytes(), directory)
        self.market = market
        self.built = not self.path.exists()
        if self.built:
            self._build()
        self.summary = read_index_summary(self.path)

    def first_trade_clock(self, *, binance_reference=False) -> int | None:
        count = 'reference_trade_count' if binance_reference else 'trade_count'
        if not self.summary[count]:
            return None
        kind = 'reference_trade' if binance_reference else 'trade'
        with closing(sqlite3.connect(f'{self.path.as_uri()}?mode=ro', uri=True)) as db:
            row = db.execute('SELECT replay_ns FROM events WHERE kind = ? ORDER BY sequence LIMIT 1', (kind,)).fetchone()
        return row[0] if row else None

    def clock_before_wall_cutoff(self, wall_ns: int) -> int:
        """Stop before the first event received after the requested wall time."""
        with closing(sqlite3.connect(f'{self.path.as_uri()}?mode=ro', uri=True)) as db:
            row = db.execute('SELECT replay_ns FROM events WHERE wall_ns > ? ORDER BY sequence LIMIT 1',
                             (wall_ns,)).fetchone()
        return row[0] - 1 if row else self.summary['last_replay_ns']

    def _build(self):
        summary = inspect_capture(self.source, self.market)
        temporary = self.path.with_name(self.path.name + '-' + uuid4().hex + '.tmp')
        db = sqlite3.connect(temporary)
        first = last = None
        count = trades = recovered_count = reference_trades = 0
        try:
            db.executescript('''
                PRAGMA journal_mode=OFF;
                CREATE TABLE events (sequence INTEGER PRIMARY KEY, replay_ns INTEGER, wall_ns INTEGER,
                                     session TEXT, kind TEXT, payload TEXT, event_ns INTEGER,
                                     transaction_ns INTEGER, original_sequence INTEGER);
                CREATE TABLE seen_trades (identity TEXT PRIMARY KEY);
                CREATE TABLE recovered (created_ns INTEGER, identity TEXT PRIMARY KEY, payload TEXT);
                CREATE TABLE metadata (value TEXT);
            ''')
            batch = []
            manifest = json.loads((self.source / 'manifest.json').read_text())
            binance_reference = has_binance_reference(manifest, self.market)
            provenance = manifest.get('trade_history')
            tape = self.source / 'chart-trades.ndjson'
            if provenance:
                digest = hashlib.sha256()
                with tape.open('rb') as file:
                    for line in file:
                        digest.update(line)
                        payload = json.loads(line)
                        parsed = trade_print(payload)
                        if parsed:
                            db.execute('INSERT OR IGNORE INTO recovered VALUES (?,?,?)',
                                       (parsed[0], parsed[3], json.dumps(payload)))
                if digest.hexdigest() != provenance['sha256']:
                    raise ValueError('historical trade sidecar hash does not match provenance')
            recovery = iter(db.execute('SELECT created_ns,payload FROM recovered ORDER BY created_ns,identity'))
            upcoming = next(recovery, None)

            def append(record, *, original=None):
                nonlocal count, first, last, trades, reference_trades
                if record['kind'] in {'trade', 'reference_trade'}:
                    is_reference = record['kind'] == 'reference_trade'
                    parsed = (binance_trade_print if is_reference else trade_print)(record['payload'])
                    if parsed is None:
                        return False
                    if not db.execute('INSERT OR IGNORE INTO seen_trades VALUES (?)', (parsed[3],)).rowcount:
                        return False
                    reference_trades += is_reference
                    trades += not is_reference
                count += 1
                replay_ns = record['received_monotonic_ns']
                batch.append((count, replay_ns, record['received_at_ns'], record['session_id'], record['kind'],
                              json.dumps(record.get('payload') or {}, separators=(',', ':')),
                              record.get('source_event_time_ns'), record.get('source_transaction_time_ns'), original))
                first = replay_ns if first is None else first
                last = replay_ns
                if len(batch) >= 2000:
                    db.executemany('INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)', batch)
                    batch.clear()
                return True

            for record in replay_records(self.source, self.market, binance_reference=binance_reference):
                if record['kind'] == 'bbo':
                    continue
                append(record, original=record['capture_sequence'])
                source_time = record.get('source_event_time_ns') or record['received_at_ns']
                if record['kind'] == 'depth':
                    while upcoming is not None and upcoming[0] <= source_time:
                        payload = json.loads(upcoming[1])
                        payload['recovered'] = True
                        payload['availability_basis'] = 'next recorded book after trade; original trade receive time unknown'
                        recovered_count += append({**record, 'kind': 'trade', 'payload': payload,
                                                   'source_event_time_ns': None,
                                                   'source_transaction_time_ns': upcoming[0]})
                        upcoming = next(recovery, None)
            db.executemany('INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)', batch)
            if manifest.get('settings', {}).get('replay_training_only') and not reference_trades:
                raise ValueError('This recording has no Binance BTCUSDT trades yet. Choose another recording or try again later.')
            summary.update(index_version=INDEX_VERSION, indexed_events=count,
                           first_replay_ns=first, last_replay_ns=last, market=self.market,
                           trade_count=trades, recovered_trade_count=recovered_count,
                           reference_trade_count=reference_trades,
                           price_basis='binance_perp' if reference_trades else 'trades' if trades else 'legacy_midpoint',
                           trade_history_provenance=provenance,
                           chart_history_start_ns=provenance['start_at_ms'] * 1000000 if provenance else None)
            db.execute('INSERT INTO metadata VALUES (?)', (json.dumps(summary),))
            db.commit()
            db.close()
            temporary.replace(self.path)
        except BaseException:
            db.close()
            temporary.unlink(missing_ok=True)
            raise

    def inspect(self, market):
        if market != self.market:
            raise ValueError('indexed market does not match replay settings')
        return dict(self.summary)

    def records(self, market):
        self.inspect(market)
        db = sqlite3.connect(f'{self.path.as_uri()}?mode=ro', uri=True, check_same_thread=False)
        try:
            for seq, replay_ns, wall_ns, session, kind, payload, event_ns, trade_ns, original in db.execute('SELECT * FROM events ORDER BY sequence'):
                yield {'capture_sequence': seq, 'received_monotonic_ns': replay_ns,
                       'received_at_ns': wall_ns, 'session_id': session, 'kind': kind,
                       'source': 'paradex', 'market': market, 'payload': json.loads(payload),
                       'source_event_time_ns': event_ns, 'source_transaction_time_ns': trade_ns,
                       'original_capture_sequence': original}
        finally:
            db.close()
