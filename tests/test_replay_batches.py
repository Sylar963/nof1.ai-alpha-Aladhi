import json

from src.backend.market_data.replay_batches import BATCH_NS, ReplayBatchWriter
from src.backend.market_data.storage import iter_capture_records


def test_publishes_only_complete_durable_quarters_and_keeps_parent_order(tmp_path):
    source, output = tmp_path / 'source', tmp_path / 'batches'
    source.mkdir()
    (source / 'manifest.json').write_text(json.dumps({
        'capture_schema_version': 1, 'run_id': 'test', 'sources': [
            {'name': 'binance_perp_market', 'market': 'BTCUSDT'},
            {'name': 'paradex', 'market': 'BTC-USD-PERP'},
        ],
    }))
    start = 2 * BATCH_NS

    def line(sequence, wall_ns, source, market, kind):
        return (json.dumps(dict(capture_sequence=sequence, received_at_ns=wall_ns, source=source,
                                market=market, kind=kind)) + '\n').encode()

    binance = ('binance_perp_market', 'BTCUSDT')
    paradex = ('paradex', 'BTC-USD-PERP')
    first = b''.join([
        line(1, start - 10, *binance, 'trade'),
        line(2, start + 10, *binance, 'trade'),
        line(3, start + 20, *binance, 'funding'),
        line(4, start + 30, *paradex, 'depth'),
    ])
    second = b''.join([
        line(5, start + BATCH_NS - 1, *binance, 'trade'),
        line(6, start + BATCH_NS, *paradex, 'depth'),
    ])
    (source / 'records-0001.ndjson').write_bytes(first)
    (source / 'records-0002.ndjson').write_bytes(second + b'{')
    status = source / 'status.json'
    status.write_text(json.dumps(dict(durable_bytes=len(first), durable_records=4, closed=False, failed=False)))

    publisher = ReplayBatchWriter(source, output)
    try:
        assert not publisher.poll()
        assert not list(output.glob('*-15m/manifest.json'))
        status.write_text(json.dumps(dict(durable_bytes=len(first + second), durable_records=6, closed=False, failed=False)))
        assert not publisher.poll()
        manifest, = output.glob('*-15m/manifest.json')
        batch = json.loads(manifest.read_text())['replay_batch']
        assert (batch['start_ns'], batch['end_ns']) == (start, start + BATCH_NS)
        records = list(iter_capture_records(manifest.parent))
        assert [row['capture_sequence'] for row in records] == [1, 2, 3]
        assert [row['parent_capture_sequence'] for row in records] == [2, 4, 5]
        assert [row['kind'] for row in records] == ['trade', 'depth', 'trade']
        assert not publisher.poll()
        assert list(output.glob('*-15m/manifest.json')) == [manifest]
    finally:
        publisher.close()
