import gzip
import json
from datetime import UTC, datetime, time
from decimal import Decimal

from scripts.run_daily_hedge_replay import Window, derive_evening_range, upcoming_windows
from src.backtest.replay_portfolio import ReplayPortfolio


def test_schedule_uses_tijuana_evenings_and_new_york_market_days():
    now = datetime(2026, 11, 28, 4, 17, tzinfo=UTC)
    windows = upcoming_windows(now, time(20))
    assert windows[0].display()['start_tijuana'] == '2026-11-28T20:00:00-08:00'
    first_ny = next(window for window in windows if window.label == 'New York open')
    assert first_ny.display()['start_tijuana'] == '2026-11-30T06:30:00-08:00'
    assert first_ny.display()['end_tijuana'] == '2026-11-30T07:00:00-08:00'
    after_dst = datetime(2027, 3, 15, 12, tzinfo=UTC)
    first_ny = next(window for window in upcoming_windows(after_dst, time(20)) if window.label == 'New York open')
    assert first_ny.start.hour == 13 and first_ny.start.minute == 30


def test_evening_range_uses_only_first_15_minutes_and_rejects_a_gap(tmp_path):
    window = Window('Tijuana opening range', datetime(2026, 11, 29, 4, tzinfo=UTC))
    start = int(window.start.timestamp()) * 10**9
    tape = tmp_path / 'raw-events.ndjson'
    prices = [{'source': 'binance_perp_market', 'kind': 'trade', 'received_at_ns': start + offset * 10**9,
               'source_transaction_time_ns': start + offset * 10**9, 'payload': {'p': str(100 + offset)}}
              for offset in range(0, 1800, 10)]
    tape.write_text(''.join(json.dumps(row) + '\n' for row in prices))
    result = derive_evening_range(tape, window)
    assert result['low'] == '100' and result['high'] == '990'
    assert result['tijuana_date'] == '2026-11-28'
    prices[22]['kind'] = 'gap'
    tape.write_text(''.join(json.dumps(row) + '\n' for row in prices))
    assert derive_evening_range(tape, window) is None


def test_portfolio_uses_reached_marks_and_marks_stale_exposure_unknown(tmp_path):
    base = 1_795_839_800_000
    option = 'BTC-USD-11DEC26-60000-C'
    (tmp_path / 'positions.json').write_text(json.dumps({
        'available_at_ns': base * 1_000_000, 'results': [
            {'market': option, 'size': '-0.8', 'side': 'SHORT', 'status': 'OPEN'},
            {'market': 'BTC-USD-PERP', 'size': '0.1', 'side': 'LONG', 'status': 'OPEN'},
        ],
    }))
    with gzip.open(tmp_path / 'options.ndjson.gz', 'wt') as stream:
        for shift, delta in [(10, '0.5'), (20, '0.7')]:
            created = base + shift * 1000
            stream.write(json.dumps({'available_at_ns': (created + 20) * 1_000_000, 'payload': {'results': [
                {'symbol': option, 'created_at': created, 'greeks': {'delta': delta}, 'mark_price': '1200'},
            ]}}) + '\n')
    book = ReplayPortfolio(tmp_path)
    assert book.state((base - 1) * 1_000_000, Decimal('.25'))['status'] == 'positions_not_reached'
    view = book.state((base + 15_000) * 1_000_000, Decimal('.25'))
    assert view['options_delta_btc'] == Decimal('-.4')
    assert view['net_btc_delta'] == Decimal('-.05')
    assert book.state((base + 100_000) * 1_000_000, Decimal('.25'))['net_btc_delta'] is None
