"""Audit whether a captured Paradex delta book agrees with recorded snapshots."""

from collections import Counter, OrderedDict
from decimal import Decimal
from heapq import nlargest, nsmallest
from math import ceil
from pathlib import Path

from src.backend.market_data.storage import iter_capture_records


def apply_levels(levels, updates):
    """Apply absolute quantities. A zero quantity removes a level."""
    for price, quantity in updates:
        price, quantity = Decimal(price), Decimal(quantity)
        if (not price.is_finite() or not quantity.is_finite() or price <= 0 or quantity < 0):
            raise ValueError('invalid price or quantity in book update')
        if quantity:
            levels[price] = quantity
        else:
            levels.pop(price, None)


def book_top(bids, asks, bid_depth, ask_depth):
    return (tuple(nlargest(bid_depth, bids.items())), tuple(nsmallest(ask_depth, asks.items())))


class DeltaBook:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sequence = None
        self.session = None
        self.bids, self.asks = {}, {}

    def observe(self, record):
        sequence, session = record['source_sequence'], record['session_id']
        payload = record['payload']
        if payload['pkg_type'] == 'SNAPSHOT':
            self.reset()
        elif self.sequence is None:
            return 'awaiting_seed'
        elif session != self.session or sequence != self.sequence + 1:
            # A sequence jump is evidence against continuity, even if the cause is unknown.
            self.reset()
            return 'nonconsecutive_delta'
        self.sequence, self.session = sequence, session
        try:
            apply_levels(self.bids, payload['bids'])
            apply_levels(self.asks, payload['asks'])
        except ValueError:
            self.reset()
            return 'invalid_level'
        return 'applied'

    def top(self, bid_depth, ask_depth):
        return book_top(self.bids, self.asks, bid_depth, ask_depth)


def cadence(times):
    values = sorted((b - a) / 1_000_000 for a, b in zip(times, times[1:]) if b >= a)
    return {'observations': len(times),
            'p50_interval_ms': round(values[ceil(.5 * len(values)) - 1], 3) if values else None,
            'p95_interval_ms': round(values[ceil(.95 * len(values)) - 1], 3) if values else None,
            'max_interval_ms': round(values[-1], 3) if values else None,
            'intervals_over_2s': sum(value > 2000 for value in values)}


def audit_execution_study(capture: Path):
    book = DeltaBook()
    observed = Counter()
    times = {key: [] for key in ('bbo', 'snapshots', 'deltas', 'depth_changes')}
    snapshot_cache, book_cache = OrderedDict(), OrderedDict()
    levels = ('bids', 'asks')
    first_ns = last_ns = None
    outcome = None
    for row in iter_capture_records(capture):
        source, kind = row.get('source'), row['kind']
        ns = row['received_monotonic_ns']
        first_ns = ns if first_ns is None else first_ns
        last_ns = max(ns, last_ns or ns)
        if kind == 'run_end':
            outcome = row.get('outcome')
        if kind in {'gap', 'quarantine'}:
            observed[f'{source}_{kind}'] += 1
        if source == 'paradex_deltas' and kind in {'connected', 'gap', 'connection_end', 'quarantine'}:
            book.reset()
        if source == 'paradex' and kind == 'bbo':
            times['bbo'].append(ns)
        if source not in {'paradex', 'paradex_deltas'} or kind != 'depth':
            continue
        seq, payload = row['source_sequence'], row['payload']
        if source == 'paradex':
            times['snapshots'].append(ns)
            snapshot_cache[seq] = tuple(tuple(sorted(((Decimal(p), Decimal(q)) for p, q in payload[side] if Decimal(q)),
                                                    reverse=side == 'bids')) for side in levels)
        else:
            times['deltas'].append(ns)
            status = book.observe(row)
            observed[status] += 1
            if status != 'applied':
                continue
            rebuilt = book.top(15, 15)
            if rebuilt[0] and rebuilt[1] and rebuilt[0][0][0] >= rebuilt[1][0][0]:
                observed['crossed_states'] += 1
                continue
            if payload['bids'] or payload['asks']:
                times['depth_changes'].append(ns)
            book_cache[seq] = rebuilt
        if seq in snapshot_cache and seq in book_cache:
            recorded, rebuilt = snapshot_cache.pop(seq), book_cache.pop(seq)
            top_matches = recorded == rebuilt
            observed['same_sequence_snapshot_checks'] += 1
            observed['same_sequence_depth_matches'] += top_matches
        for cache in (snapshot_cache, book_cache):
            if len(cache) > 4096:
                cache.popitem(last=False)
    return {'capture': str(capture), 'capture_outcome': outcome,
            'recorded_seconds': (last_ns - first_ns) / 1e9 if last_ns is not None else None,
            'feeds': {name: cadence(samples) for name, samples in times.items()},
            'reconstruction': dict(observed)}
