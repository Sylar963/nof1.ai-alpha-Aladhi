'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { historyNotice, mergeMarket, mergeHistory, asOf, domain, sessions } = require('./charts.js');

test('overlapping requests replace a bucket only with its latest account observation', () => {
  const old = [
    { time: 123, delta: 1 },
    { time: 140, delta: 2 },
  ];
  const incoming = [
    { time: 125, delta: 0 },
    { time: 120, delta: -1 },
    { time: 170, delta: 3 },
  ];
  assert.deepEqual(mergeHistory(old, incoming, 150), [incoming[0], old[1]]);
  assert.deepEqual(mergeHistory(old, [], 180000), []);
});

test('crosshair never reads a future sample and leaves a discontinuity blank', () => {
  const rows = [
    { time: 100, equity: 0 },
    { time: 300, equity: 4 },
  ];
  assert.equal(asOf(rows, 99), null);
  assert.equal(asOf(rows, 109).equity, 0);
  assert.equal(asOf(rows, 299), null);
  assert.equal(asOf(rows, 300).equity, 4);
});

test('axis ignores missing evidence and displays a flat line without a zero denominator', () => {
  assert.equal(domain([null, undefined, NaN]), null);
  const [lo, hi] = domain([0, 0]);
  assert.ok(lo < 0 && hi > 0);
  assert.deepEqual(domain([1, 2, NaN], 0), [1, 2]);
});

test('New York session tracks daylight saving time while Tokyo stays fixed', () => {
  for (const [month, hour] of [
    ['01', 14],
    ['07', 13],
  ]) {
    const t = Date.parse('2026-' + month + '-12T00:00:00Z') / 1000;
    const windows = sessions(t, t + 86400);
    assert.equal(windows.find((w) => w.label === 'NY').start - t, hour * 3600 + 1800);
    assert.equal(windows.find((w) => w.label === 'Tokyo').start, t);
  }
});

test('stream updates replace bars and preserve session levels only for matching charts', () => {
  const old = {
    instance_id: 'a',
    timeframe: 6,
    source: 'perp',
    bars: [{ time: 0 }, { time: 360 }],
    ranges: [1],
    spot_ranges: [2],
  };
  const update = {
    ...old,
    tail: true,
    bars: [{ time: 360, close: 12 }, { time: 720 }],
    ranges: [],
    spot_ranges: [],
  };
  const merged = mergeMarket(old, update);
  assert.deepEqual(merged.bars, [{ time: 0 }, ...update.bars]);
  assert.deepEqual(merged.ranges, [1]);
  assert.deepEqual(merged.spot_ranges, [2]);
  for (const change of [{ instance_id: 'b' }, { timeframe: 1 }, { source: 'spot' }, { bars: [] }]) {
    assert.equal(mergeMarket(old, { ...update, ...change }), null);
  }
});

test('short restarts interrupt historical values and expose the reason under the cursor', () => {
  const gap = { from: 105, to: 111, reason: 'restart' };
  const rows = [
    { time: 105, delta: 1 },
    { time: 119, delta: 2, gap },
  ];
  assert.equal(asOf(rows, 105).delta, 1);
  assert.equal(asOf(rows, 108), null);
  assert.equal(asOf(rows, 119).delta, 2);
  assert.match(historyNotice([{ from: 1, to: 100, reason: 'connection' }, gap], 108), /Observer restart · 6s/);
  assert.equal(historyNotice([], 120), '');
});

test('markers merge receipt evidence by execution id without losing partial fills or guessing ownership', () => {
  const { visibleFills, fillText, fillLabel } = require('./charts.js');
  const trade = {
    id: '1',
    time_ms: 101000,
    side: 'buy',
    quantity: 0.01,
    price: 75000,
    instrument: 'BTC-PERPETUAL',
    origin: 'unknown',
  };
  const market = {
    instance_id: 1,
    authenticated: true,
    executions: {
      rows: [
        { ...trade, fee: -0.02 },
        { ...trade, id: '2', origin: 'bot' },
        { ...trade, id: '3' },
        { id: '4', conflict: true },
      ],
    },
  };
  const state = {
    instance_id: 1,
    activity: [
      { ...trade, origin: 'manual (desk)' },
      { ...trade, id: '4' },
      { ...trade, id: '5', instrument: 'BTC-CALL' },
    ],
  };
  const rows = visibleFills(market, state, 101, 102);
  assert.deepEqual(rows.map(fillLabel), ['BM', 'BA', 'B?']);
  assert.match(fillText(rows[0]), /manual \(desk\).*\n0.01 BTC @ 75,000.00 · Fee \$-0.02/);
  assert.deepEqual(visibleFills(market, state, 100, 101), []);
  assert.deepEqual(visibleFills({ ...market, authenticated: false }, state, 100, 102), []);
  const old = { ...market, bars: [{ time: 1 }] };
  const next = mergeMarket(old, { tail: true, instance_id: 1, authenticated: true, bars: [{ time: 1 }] });
  assert.deepEqual(next.executions, old.executions);
  assert.equal(mergeMarket(old, { ...next, authenticated: false }).executions, undefined);
});
