import hashlib
import json
from decimal import Decimal

import pytest
from aiohttp.test_utils import TestClient, TestServer

from src.backtest.paradex_replay import ParadexReplay, ReplayConfig
from src.backtest.replay_dataset import IndexedCapture
from src.backtest.replay_workbench import Candles, Workbench
from src.backtest.trade_history import recover_trade_history
from src.gui.replay_server import create_server


BASE = 1795632780000000000
NS = 1000000000


def book(second):
    return {'source': 'paradex', 'market': 'BTC-USD-PERP', 'session_id': 'one', 'kind': 'depth',
            'received_at_ns': BASE + int(second * NS), 'received_monotonic_ns': 10 * NS + int(second * NS),
            'source_event_time_ns': BASE + int(second * NS),
            'payload': {'pkg_type': 'SNAPSHOT', 'bids': [['100', '1']],
                        'asks': [['400' if int(second * 10) % 2 else '600', '1']]}}


def trade(receive, matched, price, identifier, size='.01'):
    record = book(receive)
    record.update(kind='trade', source_transaction_time_ns=BASE + int(matched * NS), payload={
        'market': 'BTC-USD-PERP', 'created_at_us': BASE // 1000 + int(matched * 1000000),
        'trade_id_low64': identifier, 'price': price, 'size': size, 'trade_type': 'RPI'})
    return record


def write_capture(path, records):
    path.mkdir()
    records = sorted(records, key=lambda row: row['received_monotonic_ns'])
    raw = b''.join((json.dumps({**row, 'capture_sequence': i}) + '\n').encode()
                   for i, row in enumerate(records, 1))
    (path / 'records-00000000000000000001.ndjson').write_bytes(raw)
    (path / 'manifest.json').write_text(json.dumps({'capture_schema_version': 1, 'run_id': path.name}))
    (path / 'status.json').write_text(json.dumps({'closed': True, 'failed': False,
                                                'durable_records': len(records), 'durable_bytes': len(raw)}))
    return path


def test_trade_candles_ignore_book_spikes_deduplicate_prints_and_cannot_show_future_highs(tmp_path):
    first = trade(.15, .1, '101', '1')
    duplicate = {**first, 'received_monotonic_ns': 10 * NS + 650000000, 'received_at_ns': BASE + 650000000}
    source = write_capture(tmp_path / 'capture', [book(i / 10) for i in range(20)] +
                           [first, trade(.45, .4, '102', '2', '.02'), duplicate])
    dataset = IndexedCapture(source, cache_dir=tmp_path / 'cache')
    desk = Workbench(dataset, ReplayConfig(fee_bps='0'), journal_dir=None, warmup_seconds=0)
    assert desk.engine.price_source == 'trades'
    assert not desk.state(frame=60)['candles']
    desk.advance(10 * NS + 200000000)
    current = desk.state(frame=60)['candles'][0]
    assert current['open'] == current['high'] == current['low'] == current['close'] == 101
    desk.advance(10 * NS + 700000000)
    bar = desk.state(frame=60)['candles'][0]
    assert bar['high'] == 102 and bar['low'] == 101 and bar['close'] == 102
    assert bar['volume'] == pytest.approx(.03)
    assert dataset.summary['trade_count'] == 2
    assert desk.engine.mark_price == 102
    assert desk.engine.midpoint > 200
    desk.engine.close()


def test_trade_chart_does_not_replace_executable_depth_prices(tmp_path):
    source = write_capture(tmp_path / 'capture', [book(i / 10) for i in range(20)] + [trade(.15, .1, '101', '1')])
    desk = Workbench(IndexedCapture(source, cache_dir=tmp_path / 'cache'), ReplayConfig(fee_bps='0'),
                     journal_dir=None, warmup_seconds=0)
    desk.advance(10 * NS + 200000000)
    desk.place({'side': 'buy', 'quantity': '.01', 'stop': '90', 'target': '650'})
    decision = next(event for event in desk.engine.events if event['actor'] == 'human' and event['action'] == 'order')
    assert decision['planned_protection'] == {'stop': Decimal('90'), 'target': Decimal('650')}
    assert decision['market_context']['chart_price'] == Decimal('101')
    assert decision['market_context']['paradex_book_valid']
    assert decision['market_context']['paradex_asks'][0][0] == Decimal('600')
    desk.advance(10 * NS + 400000000)
    assert desk.engine.accounts['human'].average_entry >= 400
    assert desk.engine.mark_price == 101
    desk.engine.close()


@pytest.mark.parametrize('interrupted', [False, True])
def test_binance_training_uses_causal_range_and_paradex_fills(tmp_path, interrupted):
    def reference(second, price, trade_id):
        row = book(second)
        return {**row, 'source': 'binance_perp_market', 'market': 'BTCUSDT', 'session_id': 'binance',
                'kind': 'trade', 'payload': {'a': trade_id, 'p': str(price), 'q': '.03', 'T': row['received_at_ns'] // 1_000_000}}

    ref = [reference(t, p, i) for i, (t, p) in enumerate([
        (-.15, 100), (.15, 101), (20.15, 102), (40.15, 101), (60.15, 101), (61.15, 103), (61.25, 104),
    ])]
    if interrupted:
        ref.append({**reference(30, 0, 7), 'kind': 'gap'})
    source = write_capture(tmp_path / 'capture', [book(i) for i in range(65)] + ref)
    manifest = source / 'manifest.json'
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()),
                                    'sources': [{'name': 'binance_perp_market', 'market': 'BTCUSDT'}],
                                    'settings': {'replay_training_only': True}}))
    config = ReplayConfig(session_timezone='UTC', range_start='18:53', range_minutes=1)
    desk = Workbench(IndexedCapture(source, cache_dir=tmp_path / 'cache'), config, journal_dir=None, warmup_seconds=0)
    desk.advance(int(71.1 * NS))
    assert desk.engine.price_source == 'binance_perp'
    assert desk.state(60)['candles'][-1]['close'] == 101
    assert desk.engine.range['complete'] is not interrupted
    assert not desk.engine.orders
    desk.advance(int(71.3 * NS))
    assert desk.state(60)['candles'][-1]['close'] == 104
    assert not desk.engine.accounts['bot'].position
    desk.advance(72 * NS)
    if not interrupted:
        assert desk.engine.accounts['bot'].average_entry == Decimal('600')
        assert desk.engine.mark_price == Decimal('350')
    else:
        assert not desk.engine.orders
    desk.close()


@pytest.mark.asyncio
async def test_picker_counts_durable_trades_and_replay_can_reach_a_late_first_trade(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / 'data' / 'market_capture'
    root.mkdir(parents=True)
    delayed = write_capture(root / 'sparse', [book(i) for i in range(20)] + [trade(10.5, 10.5, '123', '1')])
    quotes = write_capture(root / 'quotes', [book(i) for i in range(20)])
    manifest = quotes / 'manifest.json'
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), 'sources': [{
        'name': 'paradex', 'market': 'BTC-USD-PERP', 'channels': ['trades.BTC-USD-PERP'],
    }]}))
    async with TestClient(TestServer(create_server(delayed))) as client:
        result = await (await client.get('/api/captures')).json()
        items = {item['name']: item for item in result['captures']}
        assert items['quotes']['trade_count'] == 0
        assert items['quotes']['price_source'] == 'book midpoint'
        assert items['sparse']['trade_count'] == 1
        assert items['sparse']['started_at']

        loaded = await client.post('/api/sessions', json={'capture': str(delayed), 'timeframe': 60, 'warmup_seconds': 300})
        assert loaded.status == 200
        state = await loaded.json()
        assert state['awaiting_first_trade'] and not state['candles']
        assert state['last_price'] is None
        advanced = await client.post(f"/api/sessions/{state['id']}/advance", json={'timeframe': 60, 'jump': 'first_trade'})
        assert advanced.status == 200
        state = await advanced.json()
        assert not state['awaiting_first_trade']
        assert state['candles'][0]['close'] == 123
        assert state['clock_ns'] == 20_500_000_000


def test_opening_range_and_breakout_use_trade_prices_instead_of_book_midpoint(tmp_path):
    source = write_capture(tmp_path / 'capture', [book(i) for i in range(65)] +
                           [trade(.15, .1, '101', '1'), trade(20.15, 20.1, '102', '2'),
                            trade(61.15, 61.1, '103', '3')])
    config = ReplayConfig(session_timezone='UTC', range_start='18:53', range_minutes=1)
    desk = Workbench(IndexedCapture(source, cache_dir=tmp_path / 'cache'), config,
                     journal_dir=None, warmup_seconds=0)
    desk.advance(10 * NS + 60500000000)
    assert desk.engine.range['high'] == 102 and desk.engine.range['low'] == 101
    assert desk.engine.range['complete']
    assert not desk.engine.orders
    desk.advance(10 * NS + 61200000000)
    assert len(desk.engine.orders) == 1
    assert desk.engine.orders[0].actor == 'bot' and desk.engine.orders[0].side == 'buy'
    assert desk.engine.accounts['bot'].position == 0
    desk.engine.close()


@pytest.mark.parametrize('delayed_price,expected_high,expected_low', [('110', '110', '101'), ('95', '102', '95')])
@pytest.mark.parametrize('after_cutoff', [False, True])
@pytest.mark.parametrize('coverage_gap', [False, True])
def test_delayed_range_trade_uses_its_own_price_without_replacing_latest_mark(
        tmp_path, delayed_price, expected_high, expected_low, after_cutoff, coverage_gap):
    latest_time, latest_price = (61.1, '150') if after_cutoff else (20.1, '102')
    delayed_receive = 62.15 if after_cutoff else 21.15
    records = [book(i) for i in range(66)] + [
        trade(.15, .1, '101', '1'), trade(20.15, 20.1, '102', '2'),
        trade(delayed_receive, 10.1, delayed_price, '4')]
    if after_cutoff:
        records.append(trade(61.15, 61.1, latest_price, '3'))
    if coverage_gap:
        records.append({**book(5.1), 'kind': 'gap', 'payload': {}})
    source = write_capture(tmp_path / 'capture', records)
    config = ReplayConfig(session_timezone='UTC', range_start='18:53', range_minutes=1)
    desk = ParadexReplay(source, config, journal_dir=None)
    desk.baseline_enabled = False
    try:
        desk.advance_to(10 * NS + int((delayed_receive - .05) * NS))
        assert desk.range['high'] == Decimal('102') and desk.range['low'] == Decimal('101')
        assert desk.range['complete'] is (after_cutoff and not coverage_gap)
        desk.advance_to(10 * NS + int((delayed_receive + .05) * NS))
        assert desk.range['high'] == Decimal(expected_high)
        assert desk.range['low'] == Decimal(expected_low)
        assert desk.last_trade == desk.mark_price == desk.signal_price == Decimal(latest_price)
        assert desk.last_trade_time_ns == BASE + int(latest_time * NS)
        assert desk.range['complete'] is (after_cutoff and not coverage_gap)
        assert desk.range['coverage_ok'] is not coverage_gap
    finally:
        desk.close()


def test_late_print_updates_earlier_bar_without_changing_later_close_or_duplicating_volume():
    candles = Candles()
    candles.observe(10 * NS, Decimal('100'), Decimal('.1'))
    candles.observe(70 * NS, Decimal('105'), Decimal('.2'))
    candles.visible(60)
    candles.observe(20 * NS, Decimal('103'), Decimal('.3'))
    changed = candles.visible(60, since=60)
    assert [row['time'] for row in changed] == [0, 60]
    assert changed[0]['close'] == 103 and changed[0]['volume'] == pytest.approx(.4)
    assert changed[1]['close'] == 105


class Reply:
    def __init__(self, body):
        self.body = body
        self.content = json.dumps(body).encode()

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_recovered_tape_preserves_original_and_reveals_prints_only_after_known_book_time(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = write_capture(tmp_path / 'original', [book(i / 10) for i in range(20)])
    original = next(source.glob('records-*')).read_bytes()
    rows = [{'id': str(1000 + i), 'market': 'BTC-USD-PERP', 'created_at': BASE // 1000000 + offset,
             'price': value, 'size': '.01', 'side': 'BUY', 'trade_type': 'FILL'}
            for i, (offset, value) in enumerate([(-60000, '90'), (350, '104')])]
    requests = []

    def get(url, params, timeout):
        requests.append((url, params))
        return Reply({'results': list(reversed(rows)), 'next': None})

    recovered = recover_trade_history(source, tmp_path / 'repaired', warmup_hours=1, get=get)
    assert next(source.glob('records-*')).read_bytes() == original
    assert not (source / 'chart-trades.ndjson').exists()
    metadata = json.loads((recovered / 'manifest.json').read_text())['trade_history']
    assert metadata['original_receive_times_available'] is False
    assert metadata['sha256'] == hashlib.sha256((recovered / 'chart-trades.ndjson').read_bytes()).hexdigest()
    assert requests[0][0] == 'https://api.prod.paradex.trade/v1/trades'
    dataset = IndexedCapture(recovered, cache_dir=tmp_path / 'cache')
    desk = Workbench(dataset, ReplayConfig(), journal_dir=None, warmup_seconds=0)
    desk.advance(10 * NS + 300000000)
    assert desk.engine.mark_price == 90
    desk.advance(10 * NS + 400000000)
    assert desk.engine.mark_price == 104
    assert desk.state()['trade_history_provenance']['original_receive_times_available'] is False
    desk.finish()
    assert desk.engine.report()['price_source'] == 'trades'
    desk.engine.close()


def test_recovery_rejects_wrong_market_and_removes_only_its_temporary_output(tmp_path):
    source = write_capture(tmp_path / 'original', [book(0), book(1)])
    bad = {'id': '1', 'market': 'ETH-USD-PERP', 'created_at': BASE // 1000000,
           'price': '100', 'size': '1', 'trade_type': 'FILL'}
    with pytest.raises(ValueError, match='unexpected market'):
        recover_trade_history(source, tmp_path / 'repaired', get=lambda *args, **kwargs: Reply({'results': [bad]}))
    assert (source / 'manifest.json').exists()
    assert not list((tmp_path / 'repaired').iterdir())


def test_recovery_rejects_open_capture_before_requesting_or_copying_history(tmp_path):
    source = write_capture(tmp_path / 'original', [book(0), book(1)])
    status = json.loads((source / 'status.json').read_text())
    (source / 'status.json').write_text(json.dumps({**status, 'closed': False}))

    def unexpected_request(*args, **kwargs):
        pytest.fail('open captures must be rejected before fetching history')

    with pytest.raises(ValueError, match='closed'):
        recover_trade_history(source, tmp_path / 'repaired', get=unexpected_request)
    assert not (tmp_path / 'repaired').exists()
    assert not (source / 'chart-trades.ndjson').exists()
