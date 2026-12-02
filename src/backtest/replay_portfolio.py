"""Read-only BTC portfolio context from archived Paradex positions and marks."""

import gzip
import json
import re
from bisect import bisect_right
from decimal import Decimal, InvalidOperation


BTC_PERP = 'BTC-USD-PERP'
BTC_OPTION = re.compile(r'BTC-USD-\d{1,2}[A-Z]{3}\d{2}-\d+(?:\.\d+)?-[CP]')
MAX_AGE_NS = 60 * 1_000_000_000


def finite_decimal(value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


class ReplayPortfolio:
    def __init__(self, source):
        self.available_at_ns = None
        self.positions = {}
        self.excluded = []
        self.times = []
        self.snapshots = []
        self.initial_perp = Decimal(0)
        self.has_marks = (source / 'options.ndjson.gz').is_file()
        if not (source / 'positions.json').is_file():
            return
        state = json.loads((source / 'positions.json').read_text())
        self.available_at_ns = state['available_at_ns']
        if type(self.available_at_ns) is not int or self.available_at_ns <= 0:
            raise ValueError('Invalid portfolio availability timestamp')
        for row in state['results']:
            if row.get('status') != 'OPEN':
                continue
            market, side, size = row.get('market'), row.get('side'), finite_decimal(row.get('size'))
            if not isinstance(market, str) or side not in {'LONG', 'SHORT'} or size is None or (size < 0 and side == 'LONG'):
                raise ValueError('Invalid signed starting position')
            if not size:
                continue
            signed = abs(size) if side == 'LONG' else -abs(size)
            if market == BTC_PERP:
                self.initial_perp += signed
            elif BTC_OPTION.fullmatch(market):
                self.positions[market] = self.positions.get(market, Decimal(0)) + signed
            else:
                self.excluded.append(market)
        self.positions = {market: size for market, size in self.positions.items() if size}
        if self.positions and self.has_marks:
            with gzip.open(source / 'options.ndjson.gz', 'rt', encoding='utf-8') as stream:
                for line in stream:
                    batch = json.loads(line)
                    time = batch['available_at_ns']
                    if type(time) is not int or time <= 0:
                        raise ValueError('Invalid option mark availability timestamp')
                    self.times.append(max(self.times[-1] if self.times else 0, time))
                    self.snapshots.append({row['symbol']: row for row in batch['payload']['results']
                                           if row.get('symbol') in self.positions})

    def state(self, wall_ns, simulated_perp):
        context = dict(status='no_positions', public_marks_recorded=self.has_marks,
                       simulated_perp_btc=simulated_perp)
        if self.available_at_ns is None:
            return context
        if self.available_at_ns > wall_ns:
            return {**context, 'status': 'positions_not_reached'}
        index = bisect_right(self.times, wall_ns) - 1
        available = self.times[index] if index >= 0 else None
        rows = self.snapshots[index] if available is not None and wall_ns - available <= MAX_AGE_NS else {}
        delta = value = Decimal(0)
        missing_delta = []
        missing_price = []
        legs = []
        for market, size in self.positions.items():
            row = rows.get(market) or {}
            source_ms = row.get('created_at')
            fresh = type(source_ms) is int and 0 <= wall_ns - source_ms * 1_000_000 <= MAX_AGE_NS
            greeks = row.get('greeks') or {}
            option_delta = finite_decimal(greeks.get('delta')) if fresh else None
            mark = finite_decimal(row.get('mark_price')) if fresh else None
            if option_delta is None:
                missing_delta.append(market)
            else:
                delta += size * option_delta
            if mark is None or mark < 0:
                missing_price.append(market)
            else:
                value += size * mark
            legs.append(dict(market=market, size_btc=size, delta=option_delta, mark_usd=mark))
        return {**context, 'status': 'incomplete' if missing_delta else 'available',
                'positions_available_at_ns': self.available_at_ns, 'marks_available_at_ns': available,
                'dated_btc_option_positions': legs, 'excluded_markets': sorted(set(self.excluded)),
                'missing_delta_markets': missing_delta, 'missing_mark_markets': missing_price,
                'options_delta_btc': None if missing_delta else delta,
                'options_mark_value_usd': None if missing_price else value,
                'starting_perp_btc': self.initial_perp,
                'net_btc_delta': None if missing_delta or self.excluded else delta + self.initial_perp + simulated_perp}
