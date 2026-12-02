"""Rebuild three public BTC books in the original observation order."""

import json
from collections import Counter, OrderedDict
from decimal import Decimal
from pathlib import Path

from src.backend.market_data.execution_study import DeltaBook, apply_levels, book_top
from src.backend.market_data.protocol import BinanceDepthSequence, SequenceGap
from src.backend.market_data.storage import iter_capture_records


BOOK_SOURCES = ('binance_spot', 'binance_perp_book', 'paradex_deltas')
STREAM_BREAKS = {'connection_end', 'gap', 'quarantine'}


class BinanceBook:
    def __init__(self, *, futures):
        self.futures = futures
        self.reset()

    def reset(self):
        self.session = self.sequence = self.snapshot = self.tracker = None
        self.buffer = []
        self.bids, self.asks = {}, {}

    def _apply_diff(self, payload):
        state = self.tracker.observe(payload)
        if state in {'bridged', 'continuous'}:
            apply_levels(self.bids, payload['b'])
            apply_levels(self.asks, payload['a'])
            self.sequence = payload['u']
        return state

    def observe(self, row):
        session = row['session_id']
        if self.session != session:
            self.reset()
            self.session = session
        kind = row['kind']
        if kind == 'depth_snapshot':
            self.snapshot = row['payload']
            return None
        if kind == 'depth_alignment':
            if row.get('state') != 'snapshot_installed' or self.snapshot is None:
                self.reset()
                return 'alignment_incomplete'
            if row['snapshot_id'] != self.snapshot['lastUpdateId']:
                self.reset()
                return 'alignment_snapshot_mismatch'
            self.tracker = BinanceDepthSequence(row['snapshot_id'], futures=self.futures)
            apply_levels(self.bids, self.snapshot['bids'])
            apply_levels(self.asks, self.snapshot['asks'])
            evidence = [{'frame_ordinal': ordinal, 'status': self._apply_diff(payload)}
                        for ordinal, payload in self.buffer]
            if evidence != row['buffered_update_statuses']:
                self.reset()
                return 'alignment_evidence_mismatch'
            self.buffer.clear()
            self.snapshot = None
            return 'applied' if self.sequence is not None else None
        if kind != 'depth':
            return None
        if self.tracker is None:
            if row.get('depth_sequence_status') != 'awaiting_snapshot':
                return 'awaiting_seed'
            self.buffer.append((row['frame_ordinal'], row['payload']))
            return None
        state = self._apply_diff(row['payload'])
        if state != row.get('depth_sequence_status'):
            self.reset()
            return 'alignment_evidence_mismatch'
        return 'applied' if state in {'bridged', 'continuous'} else None

    def top(self, bid_depth, ask_depth):
        return book_top(self.bids, self.asks, bid_depth, ask_depth)


def level_rows(levels):
    return [[format(price, 'f'), format(size, 'f')] for price, size in levels]


def reconstruct_books(capture: Path, stream, *, start_ns=None, end_ns=None, depth=15, raw_stream=None,
                      seed_stream=None, reference_seed_stream=None):
    """Write local L2 book states and gaps as NDJSON. Parent frames remain unchanged."""
    if (start_ns is None) != (end_ns is None) or (start_ns is not None and start_ns >= end_ns):
        raise ValueError('Expected a valid start and end, or omit both')
    if not 1 <= depth <= 1000:
        raise ValueError('Depth must be 1..1000')
    status = json.loads((capture / 'status.json').read_bytes())
    if status['closed'] is not True or status.get('failed'):
        raise ValueError('Reconstruction requires a healthy closed capture or frozen checkpoint')
    books = {'binance_spot': BinanceBook(futures=False), 'binance_perp_book': BinanceBook(futures=True),
             'paradex_deltas': DeltaBook()}
    latest = {}
    counts = {source: Counter() for source in books}
    bbo_checks = {source: Counter() for source in BOOK_SOURCES[:2]}
    bbo_cache = {source: OrderedDict() for source in bbo_checks}
    top_cache = {source: OrderedDict() for source in bbo_checks}
    observed = {}
    sources_covering_start = None
    source_bounds = {}
    available_ns = wall_ns = 0
    first_wall_ns = None
    reached_end = False
    reference_seed = None

    def write(entry):
        stream.write(json.dumps(entry, separators=(',', ':'), allow_nan=False) + '\n')

    def cross_check(source, sequence, values, *, bbo):
        own = bbo_cache[source] if bbo else top_cache[source]
        other = top_cache[source] if bbo else bbo_cache[source]
        if sequence in other:
            bbo_checks[source]['same_sequence_checks'] += 1
            bbo_checks[source]['exact_matches'] += values == other.pop(sequence)
        else:
            own[sequence] = values
            if len(own) > 4096:
                own.popitem(last=False)

    for row in iter_capture_records(capture):
        received_at_ns = row['received_at_ns']
        first_wall_ns = received_at_ns if first_wall_ns is None else first_wall_ns
        wall_ns = max(wall_ns, received_at_ns)
        available_ns = max(available_ns, row['received_monotonic_ns'])
        in_window = start_ns is None or start_ns <= wall_ns < end_ns
        if start_ns is not None and not reached_end and wall_ns >= end_ns:
            reached_end = True
        if in_window and sources_covering_start is None:
            seeds = [entry for entry in latest.values() if entry['status'] == 'book']
            sources_covering_start = [entry['source'] for entry in seeds]
            for entry in sorted(seeds, key=lambda item: item['capture_sequence']):
                write({**entry, 'window_seed': True})
                if seed_stream is not None:
                    book = books[entry['source']]
                    full = {**entry, 'window_seed': True, 'bids': level_rows(sorted(book.bids.items(), reverse=True)),
                            'asks': level_rows(sorted(book.asks.items()))}
                    seed_stream.write(json.dumps(full, separators=(',', ':'), allow_nan=False) + '\n')
            if reference_seed is not None and reference_seed_stream is not None:
                reference_seed_stream.write(json.dumps(reference_seed, separators=(',', ':')) + '\n')
        if in_window and raw_stream is not None:
            raw_stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
        source, kind = row.get('source'), row['kind']
        if start_ns is not None and wall_ns < start_ns and source == 'binance_perp_market':
            if kind in STREAM_BREAKS or kind == 'connected':
                reference_seed = None
            elif (kind == 'trade' and type(row.get('source_transaction_time_ns')) is int
                  and row['source_transaction_time_ns'] < start_ns):
                reference_seed = {**row, 'window_seed': True, 'received_monotonic_ns': available_ns}
        if source:
            bounds = source_bounds.setdefault(source, [wall_ns, wall_ns])
            bounds[1] = wall_ns
            if in_window:
                observed.setdefault(source, Counter())[kind] += 1
        if source not in books or reached_end:
            continue
        book = books[source]
        if in_window and source in bbo_checks and kind == 'bbo':
            tick = row['payload']
            cross_check(source, row['source_sequence'], tuple(Decimal(tick[key]) for key in ('b', 'B', 'a', 'A')), bbo=True)
        if kind in STREAM_BREAKS or kind == 'connected':
            book.reset()
            state = 'connection_changed' if kind == 'connected' else kind
        elif source == 'paradex_deltas':
            if kind != 'depth':
                continue
            state = book.observe(row)
        else:
            try:
                state = book.observe(row)
            except SequenceGap:
                book.reset()
                state = 'nonconsecutive_delta'
        if state is None:
            continue
        entry = {'source': source, 'market': row.get('market'), 'session_id': row['session_id'],
                 'capture_sequence': row['capture_sequence'], 'source_sequence': book.sequence,
                 'source_event_time_ns': row.get('source_event_time_ns'),
                 'received_at_ns': received_at_ns, 'available_wall_ns': wall_ns, 'available_monotonic_ns': available_ns,
                 'status': state}
        if state == 'applied':
            bids, asks = book.top(depth, depth)
            if bids and asks and bids[0][0] < asks[0][0]:
                entry.update(status='book', bids=level_rows(bids), asks=level_rows(asks),
                             tracked_bid_levels=len(book.bids), tracked_ask_levels=len(book.asks))
                if in_window and source in bbo_checks:
                    cross_check(source, book.sequence, (*bids[0], *asks[0]), bbo=False)
            else:
                entry['status'] = 'one_sided_or_crossed'
        latest[source] = entry
        if in_window:
            counts[source][entry['status']] += 1
            write(entry)
    covered = (first_wall_ns is not None and (start_ns is None or first_wall_ns <= start_ns and reached_end))
    return {'capture': str(capture.resolve()), 'window_start_ns': start_ns, 'window_end_ns': end_ns,
            'parent_start_ns': first_wall_ns, 'parent_end_ns': wall_ns, 'window_inside_capture': covered,
            'book_levels_in_output_per_side': depth, 'books_seeded_before_window': sources_covering_start or [],
            'raw_window_records': raw_stream is not None,
            'feed_counts_in_window': observed, 'book_states_in_window': counts, 'source_receipt_bounds': source_bounds,
            'binance_bbo_cross_checks': bbo_checks}
