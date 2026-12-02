import io
import json
from collections import Counter

import pytest

from src.backend.market_data.book_reconstruction import reconstruct_books
from src.backend.market_data.execution_study import DeltaBook


@pytest.mark.parametrize('futures', [False, True])
def test_binance_snapshot_replay_delays_buffered_quotes_until_alignment(tmp_path, futures):
    origin = 'binance_perp_book' if futures else 'binance_spot'

    def event(sequence, kind, **fields):
        return dict(capture_sequence=sequence, received_at_ns=100 * sequence,
                    received_monotonic_ns=100 * sequence, source=origin, session_id='first', kind=kind, **fields)

    bridge = 10 if futures else 11
    records = [
        event(1, 'connected'),
        event(2, 'depth', frame_ordinal=7, depth_sequence_status='awaiting_snapshot',
              payload={'U': bridge, 'u': bridge, 'pu': 9, 'b': [['100', '0']], 'a': [['102', '2']]}),
        event(3, 'depth_snapshot', payload={'lastUpdateId': 10, 'bids': [['100', '1'], ['99', '2']], 'asks': [['102', '1']]}),
        event(4, 'depth_alignment', state='snapshot_installed', snapshot_id=10,
              buffered_update_statuses=[{'frame_ordinal': 7, 'status': 'bridged'}]),
        event(5, 'depth', depth_sequence_status='gap',
              payload={'U': 20, 'u': 20, 'pu': 19, 'b': [['99', '3']], 'a': []}),
    ]
    raw = ''.join(json.dumps(row) + '\n' for row in records)
    (tmp_path / 'records-1.ndjson').write_text(raw)
    (tmp_path / 'status.json').write_text(json.dumps(dict(closed=True, failed=False, durable_records=5,
                                                         durable_bytes=len(raw.encode()))))
    stream = io.StringIO()
    result = reconstruct_books(tmp_path, stream)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [row['status'] for row in rows] == ['connection_changed', 'book', 'nonconsecutive_delta']
    assert rows[1]['available_monotonic_ns'] == 400
    assert rows[1]['bids'] == [['99', '2']] and rows[1]['asks'] == [['102', '2']]
    assert result['book_states_in_window'][origin] == Counter(book=1, connection_changed=1, nonconsecutive_delta=1)


def test_paradex_nonconsecutive_deltas_require_a_new_seed():
    book = DeltaBook()

    def apply(sequence, package, *, bids=(), asks=()):
        return book.observe(dict(source_sequence=sequence, session_id='one',
                                 payload=dict(pkg_type=package, bids=bids, asks=asks)))

    assert apply(1, 'DELTA') == 'awaiting_seed'
    assert apply(2, 'SNAPSHOT', bids=[['100', '2']], asks=[['101', '3']]) == 'applied'
    assert apply(3, 'DELTA', asks=[['101', '0'], ['102', '2']]) == 'applied'
    assert 101 not in book.asks and book.asks[102] == 2
    assert apply(5, 'DELTA') == 'nonconsecutive_delta'
    assert book.top(15, 15) == ((), ())
    assert apply(6, 'DELTA') == 'awaiting_seed'
    assert apply(7, 'SNAPSHOT', bids=[['98', '2']], asks=[['104', '3']]) == 'applied'


def test_window_includes_full_prewindow_seed_and_only_reached_raw_rows(tmp_path):
    def event(sequence, when, package, bids, asks):
        return {'capture_sequence': sequence, 'received_at_ns': when, 'received_monotonic_ns': when,
                'source': 'paradex_deltas', 'session_id': 'one', 'source_sequence': sequence,
                'kind': 'depth', 'payload': {'pkg_type': package, 'bids': bids, 'asks': asks}}

    records = [event(1, 100, 'SNAPSHOT', [['101', '2'], ['100', '1']], [['105', '3'], ['106', '4']]),
               event(2, 200, 'DELTA', [['101', '0']], [['104', '1']]),
               event(3, 300, 'DELTA', [['102', '3']], [])]
    raw = ''.join(json.dumps(row) + '\n' for row in records)
    (tmp_path / 'records-1.ndjson').write_text(raw)
    (tmp_path / 'status.json').write_text(json.dumps(dict(closed=True, failed=False, durable_records=3,
                                                         durable_bytes=len(raw.encode()))))
    compact, raw_window, seeds = io.StringIO(), io.StringIO(), io.StringIO()
    report = reconstruct_books(tmp_path, compact, start_ns=150, end_ns=300, depth=1,
                               raw_stream=raw_window, seed_stream=seeds)
    assert report['window_inside_capture']
    assert json.loads(raw_window.getvalue())['capture_sequence'] == 2
    start, updated = map(json.loads, compact.getvalue().splitlines())
    assert start['window_seed'] and start['received_at_ns'] == 100
    assert start['bids'] == [['101', '2']] and updated['bids'] == [['100', '1']]
    assert len(json.loads(seeds.getvalue())['bids']) == 2
