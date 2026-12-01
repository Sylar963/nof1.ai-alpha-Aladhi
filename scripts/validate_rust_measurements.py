"""Freeze synthetic reference captures, check Rust parity, and profile the Python reference.

Validation tooling only: the Rust executable has no Python runtime dependency.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.market_data.calibration import CalibrationConfig, SpeedAcceptanceEngine

NS = 1_000_000_000
BASE = 1795579200 * NS  # 2026-11-25 04:00 UTC; Tijuana 20:00 the previous day.
DEFAULTS = dict(session_timezone='America/Tijuana', range_start='20:00', range_minutes=15,
                max_age_s=3, history_seconds=3600, min_baseline_samples=30, or_max_gap_s=30,
                band_bps=1, min_dwell_s=5, min_outside_fraction=.7, min_encounter_samples=3,
                encounter_timeout_s=120, recent_encounters=128, dedup_capacity=8192)
REFERENCE_FILES = ('src/backend/market_data/calibration.py', 'src/backend/market_data/trades.py',
                   'src/backend/market_data/feeds.py', 'src/backend/config_loader.py',
                   'scripts/validate_rust_measurements.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + '\n')


def quote(t, price, source='binance_spot', **extra):
    payload = dict(b=str(price), a=str(price))
    if source == 'paradex':
        payload = dict(bid_price=str(price), ask_price=str(price))
    return envelope(t, source, 'bbo', payload, **extra)


def envelope(t, source, kind, payload, *, event=None, session='a', shift=0, **extra):
    delta = round(t * NS)
    return dict(source=source, kind=kind, payload=payload, session_id=session,
                market='BTC-USD-PERP' if source == 'paradex' else 'BTCUSDT',
                received_monotonic_ns=100 * NS + delta + shift, received_at_ns=BASE + delta,
                source_transaction_time_ns=BASE + round((t if event is None else event) * NS), **extra)


def trade(t, price, source='binance_spot', *, event=None, **extra):
    event = t if event is None else event
    payload = dict(p=str(price), q='1.5', m=False, a=round((t + 10) * 1000))
    if source == 'paradex':
        payload = dict(price=str(price), size='.01', side='BUY', trade_type='FILL',
                       trade_id_low64=str(round((t+10)*1000)), created_at_us=(BASE+round(event*NS))//1000)
    return envelope(t, source, 'trade', payload, event=event, **extra)


def opening(seconds=60, **kwargs):
    return [trade(t, 99 if t == 0 else 101 if t == seconds-1 else 100, **kwargs)
            for t in range(-1, seconds+1)]


def cases():
    short = {**DEFAULTS, 'session_timezone': 'UTC', 'range_start': '04:00', 'range_minutes': 1}
    grid = []
    for t in range(185):
        price = 100 * math.exp(t * .0001)
        grid.extend((quote(t+.1, price), quote(t+.1, price+.02, 'binance_perp_book'),
                     trade(t+.1, price+.02, 'binance_perp_market'), quote(t+.1, price+.01, 'paradex')))
    yield 'grid-and-basis', DEFAULTS, grid
    levels = [*opening(900), trade(901, 102), trade(901.1, 102.2),
              *[trade(t, 102.2) for t in range(902, 908)], trade(908, 100.5)]
    yield 'complete-range-and-encounters', DEFAULTS, levels
    duplicate = trade(62.1, 999)
    duplicate['payload']['a'] = trade(62, 103)['payload']['a']
    invalid_payload = envelope(64.2, 'binance_spot', 'trade', [])
    rows = [*opening(), trade(61, 102), trade(62, 103), duplicate,
            dict(trade(62.2, 999), recovered=True), trade(62.4, 100, event=60),
            trade(63, 102), trade(64, 'nan'), invalid_payload, trade(65, 102),
            envelope(66, 'binance_spot', 'gap', {}), trade(67, 102, session='b')]
    yield 'breaks-invalid-dedup-and-recovery', short, rows
    rows = [trade(0, 999, event=1000), *[trade(t+.1, 99 if t==0 else 101 if t==59 else 100, event=t) for t in range(61)]]
    yield 'first-clock-mismatch', short, rows
    for suffix, last in [('exact', 63), ('after', 63.000000001)]:
        config = {**short, 'encounter_timeout_s': 2.0, 'min_dwell_s': 1, 'min_encounter_samples': 2}
        rows = [*opening(), trade(61, 102), trade(last, 102.5)]
        yield 'encounter-deadline-' + suffix, config, rows
    shifted = 2**53 + 1
    rows = [*opening(shift=shifted), trade(61, 102, shift=shifted), trade(63, 102.5, shift=shifted)]
    yield 'large-clock-deadline', config, rows
    rows = [quote(0, 100, frame_ordinal=1), quote(1.1, 101, frame_ordinal=2),
            quote(1.0, 99, frame_ordinal=3), quote(2, 102, frame_ordinal=5),
            quote(3, 'nan'), envelope(3.1, 'binance_spot', 'bbo', []), quote(4, 103),
            quote(5, 99, session='b'), envelope(6, 'unknown', 'control', {})]
    yield 'delayed-quotes-ordinals-sessions', short, rows
    rows = [quote(0, 100), envelope(.1, 'paradex', 'depth', {'pkg_type':'SNAPSHOT', 'bids':[['100','1']], 'asks':[['102','1']]}),
            envelope(.2, 'paradex', 'bbo', {'bid_price':None,'ask_price':None}),
            trade(.3, 102, 'paradex'), trade(.4, 103, 'paradex'),
            envelope(.5,'paradex','trade',{'trade_type':'LIQUIDATION'}),
            quote(.6, 103, 'paradex'), envelope(.7,'paradex','bbo', {'bid_price':None,'ask_price':None})]
    yield 'paradex-native-prices', short, rows
    yield 'rotated-segments', short, [quote(t,100+t) for t in range(6)]
    epoch = [{**trade(t,100+t), 'received_at_ns':t*NS, 'received_monotonic_ns':t*NS,
              'source_transaction_time_ns':t*NS} for t in (1,2)]
    yield 'epoch-windows', DEFAULTS, epoch


def freeze(destination):
    destination.mkdir(parents=True, exist_ok=False)
    reference = {name: digest(ROOT/name) for name in REFERENCE_FILES}
    manifest = dict(schema_version=1, synthetic_test_only=True,
                    reference_git_revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                    reference_file_sha256=reference, absolute_tolerance=1e-9, relative_tolerance=1e-10,
                    excluded_comparison_fields=['config_version'], cases=[])
    for name, config, rows in cases():
        directory = destination/name
        directory.mkdir()
        capture = directory/'capture'
        capture.mkdir()
        ordered = []
        available = 0
        for sequence, row in enumerate(rows, 1):
            row = {**row, 'capture_schema_version':1, 'capture_sequence':sequence}
            ordered.append(row)
        raw = b''.join((json.dumps(row, separators=(',',':'), allow_nan=False)+'\n').encode() for row in ordered)
        segment = capture/'records-00000000000000000001.ndjson'
        if name == 'rotated-segments':
            lines=raw.splitlines(keepends=True)
            segment.write_bytes(b''.join(lines[:len(lines)//2]))
            (capture/'records-00000000000000000002.ndjson').write_bytes(b''.join(lines[len(lines)//2:]))
        else:
            segment.write_bytes(raw)
        write_json(capture/'manifest.json', dict(capture_schema_version=1, run_id=name, synthetic_test_only=True))
        write_json(capture/'status.json',dict(closed=True, failed=False,durable_records=len(ordered),durable_bytes=len(raw)))
        write_json(directory/'config.json',config)
        selected = set([1,2,3,4,5,len(ordered), max(1,len(ordered)-1), *range(max(1,len(ordered)-10),len(ordered))])
        checkpoints, expected = [], []
        engine = SpeedAcceptanceEngine(CalibrationConfig(**config))
        for row in ordered:
            available=max(available,row['received_monotonic_ns'])
            engine.observe({**row,'available_monotonic_ns':available})
            if row['capture_sequence'] in selected:
                checkpoints.append(dict(sequence=row['capture_sequence']))
                expected.append(dict(sequence=row['capture_sequence'],snapshot=engine.snapshot()))
        for offset in (2_500_000_000, 10*NS):
            checkpoints.append(dict(sequence=len(ordered),now_ns=available+offset))
            expected.append(dict(sequence=len(ordered),snapshot=engine.snapshot(available+offset)))
        write_json(directory/'checkpoints.json',checkpoints)
        (directory/'expected.ndjson').write_text(''.join(json.dumps(item,sort_keys=True,allow_nan=False)+'\n' for item in expected))
        hashes={str(path.relative_to(directory)):digest(path) for path in directory.rglob('*') if path.is_file()}
        manifest['cases'].append(dict(name=name,records=len(ordered),checkpoints=len(checkpoints),sha256=hashes))
    write_json(destination/'manifest.json',manifest)
    return manifest


def differences(expected, actual, path='$'):
    if isinstance(expected, dict):
        if not isinstance(actual,dict): return [f'{path}: expected object, got {type(actual).__name__}']
        keys=set(expected)
        if keys != set(actual): return [f'{path}: keys {keys ^ set(actual)}']
        if 'config_version' in keys and (not isinstance(actual['config_version'],str) or not actual['config_version']):
            return [f'{path}: missing implementation configuration fingerprint']
        return [error for key in sorted(keys-{'config_version'}) for error in differences(expected[key],actual[key],f'{path}.{key}')]
    if isinstance(expected,list):
        if not isinstance(actual,list) or len(expected)!=len(actual): return [f'{path}: list length/type mismatch']
        return [error for i,(left,right) in enumerate(zip(expected,actual)) for error in differences(left,right,f'{path}[{i}]')]
    if isinstance(expected,bool) or expected is None or isinstance(expected,str):
        return [] if type(actual) is type(expected) and actual==expected else [f'{path}: {expected!r} != {actual!r}']
    if isinstance(expected,int):
        floating_config={'max_age_s','or_max_gap_s','band_bps','min_dwell_s','min_outside_fraction','encounter_timeout_s'}
        config_float=path.rsplit('.',1)[-1] in floating_config and '.config.' in path
        if type(actual) is int or (config_float and type(actual) is float):
            return [] if actual==expected else [f'{path}: {expected} != {actual}']
        return [f'{path}: integer field changed type or value: {actual!r}']
    if isinstance(expected,(int,float)) and isinstance(actual,(int,float)) and not isinstance(actual,bool):
        return [] if math.isfinite(actual) and math.isclose(expected,actual,rel_tol=1e-10,abs_tol=1e-9) else [f'{path}: {expected} != {actual}']
    return [f'{path}: unexpected type/value {actual!r}']


def validate_fingerprint(snapshot, implementation):
    version=snapshot.get('config_version')
    suffix=r'rust-[0-9a-f]{64}' if implementation=='rust' else r'[0-9a-f]{12}'
    if not isinstance(version,str) or not re.fullmatch('speed-acceptance-v1/'+suffix,version):
        raise ValueError(f'invalid {implementation} configuration fingerprint: {version!r}')
    for source in snapshot['sources'].values():
        for encounter in source['encounters']:
            if encounter['config_version'] != version:
                raise ValueError('encounter configuration fingerprint differs from its snapshot')
    return version


def read_records(directory):
    return [json.loads(line) for segment in sorted(directory.glob('records-*.ndjson'))
            for line in segment.read_text().splitlines()]


def check(fixtures, binary, output, iterations):
    manifest=json.loads((fixtures/'manifest.json').read_text())
    output.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',python=sys.version,platform=platform.platform(),processor=platform.processor(),
                binary=str(binary),binary_sha256=digest(binary),fixture_manifest_sha256=digest(fixtures/'manifest.json'),
                iterations=iterations,cases=[])
    fingerprints={'python':{},'rust':{}}
    for entry in manifest['cases']:
        directory=fixtures/entry['name']
        for name, expected_hash in entry['sha256'].items():
            if digest(directory/name)!=expected_hash: raise ValueError(f'fixture changed: {directory/name}')
        actual_path=output/(entry['name']+'.ndjson')
        command=[str(binary),'replay','--capture',str(directory/'capture'),'--config',str(directory/'config.json'),
                 '--checkpoints',str(directory/'checkpoints.json'),'--output',str(actual_path)]
        subprocess.run(command,check=True,capture_output=True,text=True)
        expected=[json.loads(line) for line in (directory/'expected.ndjson').read_text().splitlines()]
        actual=[json.loads(line) for line in actual_path.read_text().splitlines()]
        errors=differences(expected,actual)
        row=dict(name=entry['name'],records=entry['records'],checkpoints=len(expected),errors=errors[:30])
        if errors:
            result['cases'].append(row)
            result['status']='failed'
            write_json(output/'report.json',result)
            raise ValueError('\n'.join(errors[:30]))
        for implementation, snapshots in [('python',expected),('rust',actual)]:
            versions={validate_fingerprint(item['snapshot'],implementation) for item in snapshots}
            if len(versions)!=1:
                raise ValueError('configuration fingerprint changed within a replay')
            version=versions.pop()
            key=json.dumps(expected[0]['snapshot']['config'],sort_keys=True)
            known=fingerprints[implementation]
            if key in known and known[key]!=version:
                raise ValueError('same configuration produced different fingerprints')
            if key not in known and version in known.values():
                raise ValueError('different configurations produced the same fingerprint')
            known[key]=version
            row[implementation+'_config_version']=version
        records=read_records(directory/'capture')
        config=CalibrationConfig(**json.loads((directory/'config.json').read_text()))
        samples=[]
        for _ in range(iterations):
            engine=SpeedAcceptanceEngine(config)
            started=time.perf_counter_ns()
            for record in records: engine.observe(record)
            samples.append(time.perf_counter_ns()-started)
        row['python_observe_ns']=samples
        row['python_scope']='already-parsed capture records through Python observe, includes normalization, excludes snapshot/I/O'
        bench_path=output/(entry['name']+'-rust-bench.json')
        subprocess.run([str(binary),'bench','--capture',str(directory/'capture'),'--config',str(directory/'config.json'),
                        '--iterations',str(iterations),'--output',str(bench_path)],check=True,capture_output=True,text=True)
        row['rust_benchmark']=json.loads(bench_path.read_text())
        if row['rust_benchmark']['capture_records']!=len(records):
            raise ValueError('Python and Rust benchmark record counts differ')
        result['cases'].append(row)
    result['status']='passed'
    result['reference_sources_match_current']={name:digest(ROOT/name)==value for name,value in manifest['reference_file_sha256'].items()}
    write_json(output/'report.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    freeze_parser=sub.add_parser('freeze')
    freeze_parser.add_argument('--output',type=Path,required=True)
    check_parser=sub.add_parser('check')
    check_parser.add_argument('--fixtures',type=Path,default=ROOT/'rust/fixtures/v1')
    check_parser.add_argument('--binary',type=Path,default=ROOT/'rust/target/release/paradex-hedger')
    check_parser.add_argument('--output',type=Path,required=True)
    check_parser.add_argument('--iterations',type=int,default=3)
    sub.add_parser('self-test')
    args=parser.parse_args()
    if args.action=='freeze': print(json.dumps(freeze(args.output),indent=2))
    elif args.action=='check':
        if not 1<=args.iterations<=100: parser.error('iterations must be 1..100')
        result=check(args.fixtures.resolve(),args.binary.resolve(),args.output.resolve(),args.iterations)
        print(json.dumps(dict(status=result['status'],cases=len(result['cases']),report=str(args.output/'report.json'))))
    else:
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(ComparisonTests)
        if not unittest.TextTestRunner().run(suite).wasSuccessful(): raise SystemExit(1)


class ComparisonTests(unittest.TestCase):
    def test_discrete_states_are_exact(self):
        self.assertTrue(differences({'state':'arrival'},{'state':'acceptance'}))
    def test_integer_timestamps_are_exact(self):
        self.assertTrue(differences(2**53+1,2**53))
        self.assertTrue(differences(2**53+1,float(2**53+1)))
    def test_numeric_tolerance_does_not_accept_nonfinite(self):
        self.assertTrue(differences(1.0,float('nan')))
    def test_configuration_fingerprint_is_only_metadata_exclusion(self):
        self.assertFalse(differences({'config_version':'python','x':1},{'config_version':'rust','x':1}))
        self.assertTrue(differences({'config_version':'python','x':1},{'config_version':'rust','x':2}))
    def test_fingerprint_rejects_inconsistent_encounter_metadata(self):
        snapshot={'config_version':'speed-acceptance-v1/rust-'+'0'*64,
                  'sources':{'binance_spot':{'encounters':[{'config_version':'wrong'}]}}}
        with self.assertRaises(ValueError): validate_fingerprint(snapshot,'rust')
    def test_fingerprint_rejects_bogus_nonempty_version(self):
        with self.assertRaises(ValueError):
            validate_fingerprint({'config_version':'bogus','sources':{}},'rust')
    def test_reference_workload_reads_all_rotated_segments(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            (path/'records-0002.ndjson').write_text('{"capture_sequence":2}\n')
            (path/'records-0001.ndjson').write_text('{"capture_sequence":1}\n')
            self.assertEqual([row['capture_sequence'] for row in read_records(path)],[1,2])


if __name__=='__main__': main()
