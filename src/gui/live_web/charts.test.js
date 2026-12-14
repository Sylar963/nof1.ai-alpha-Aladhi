'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const {
  liveExit,
  pastExit,
  exitSegments,
  historyNotice,
  mergeMarket,
  mergeHistory,
  asOf,
  domain,
  sessions,
} = require('./charts.js');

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
  state.activity.push({ ...trade, id: '3', origin: 'bot' });
  assert.deepEqual(visibleFills(market, state, 101, 102).map(fillLabel), ['BM', 'BA', 'BA']);
  assert.match(fillText(rows[0]), /manual \(desk\).*\n0.01 BTC @ 75,000.00 · Fee \$-0.02/);
  assert.deepEqual(visibleFills(market, state, 100, 101), []);
  assert.deepEqual(visibleFills({ ...market, authenticated: false }, state, 100, 102), []);
  const old = { ...market, bars: [{ time: 1 }] };
  const next = mergeMarket(old, { tail: true, instance_id: 1, authenticated: true, bars: [{ time: 1 }] });
  assert.deepEqual(next.executions, old.executions);
  assert.equal(mergeMarket(old, { ...next, authenticated: false }).executions, undefined);
});

test('current short levels disappear on stale, flat, disconnected or unreconciled evidence', () => {
  const levels = { net_be: 49950, recovery: 49915, target_usd: 0.7, valid_until_ms: 20000 };
  const market = { authenticated: true, instance_id: 'abc', now: 10 };
  const hedge = {
    inventory: -0.02,
    reconciled: true,
    valuation_fresh: true,
    journal_status: 'durable',
    shadow_exit: { stale: false, exit_levels: levels },
  };
  const state = { instance_id: 'abc', connection: { account: 'live', activity: 'live' }, hedge };
  assert.equal(liveExit(state, market, false), levels);
  for (const change of [
    { inventory: 0 },
    { reconciled: false },
    { valuation_fresh: false },
    { journal_status: 'starting' },
    { shadow_exit: { stale: true, exit_levels: levels } },
  ]) {
    assert.equal(liveExit({ ...state, hedge: { ...hedge, ...change } }, market, false), null);
  }
  assert.equal(liveExit(state, market, true), null);
  for (const change of [{ now: 20 }, { authenticated: false }, { instance_id: 'other' }]) {
    assert.equal(liveExit(state, { ...market, ...change }, false), null);
  }
});

test('recorded levels start when observed and stop at a gap, expiry or missing target', () => {
  const rows = [
    {
      time: 1,
      exit_levels: { observed_ms: 1500, valid_until_ms: 14000, episode: 'a', net_be: 200, recovery: 190 },
    },
    {
      time: 10,
      gap: { from: 7, to: 10 },
      exit_levels: { observed_ms: 11000, valid_until_ms: 16000, episode: 'b', net_be: 210, recovery: null },
    },
    { time: 22 },
  ];
  assert.equal(pastExit(rows, 1), null);
  assert.equal(pastExit(rows, 3).recovery, 190);
  assert.equal(pastExit(rows, 8), null);
  assert.equal(pastExit(rows, 16), null);
  assert.deepEqual(exitSegments(rows, 'net_be', 25), [
    { start: 1.5, end: 7, value: 200, episode: 'a' },
    { start: 11, end: 16, value: 210, episode: 'b' },
  ]);
  assert.deepEqual(exitSegments(rows, 'recovery', 25), [{ start: 1.5, end: 7, value: 190, episode: 'a' }]);
});

test('shadow changes survive overlapping updates, expire and clear on authentication loss', () => {
  const { mergeDecisions } = require('./charts.js');
  const data = { authenticated: true, now: 200 };
  const a = { time_ms: 100001, revision: 7, status: 'below_target' };
  const b = { time_ms: 100002, revision: 8, status: 'proposed' };
  const c = { time_ms: 100002, revision: 9, status: 'already_proposed' };
  const rows = mergeDecisions([a, b], { ...data, decisions: [c, b] });
  assert.deepEqual(rows, [a, b, c]);
  for (const change of [{ now: 172901 }, { authenticated: false }, { demo: true }]) {
    assert.deepEqual(mergeDecisions(rows, { ...data, ...change }), []);
  }
});

test('shadow review distinguishes simulated clip profit from full liquidation and missing inputs', () => {
  const { decisionText } = require('./charts.js');
  const d = { time_ms: 100001, status: 'proposed', clip_price: 50000, clip_btc: 0.01,
    marked_usd: 41, net_usd: 14, target_usd: 40, clip_pnl: 3.2 };
  const cover = decisionText(d);
  assert.match(cover, /Cover .*Net mark \$41.00.*Full exit \$14.00.*Target \$40.00.*0.01 BTC @ \$50,000.00.*Clip P&L \$3.20/);
  assert.match(decisionText({ ...d, status: 'awaiting_fresh_crossing' }), /Hold .*new crossing/);
  const blocked = decisionText({ time_ms: 100001, status: 'blocked', reasons: ['stale_book', 'unverified_funding'] });
  assert.match(blocked, /Blocked .*stale book, unverified funding/);
  assert.doesNotMatch(blocked, /\$/);
});

test('shadow markers identify a loss cut separately from recovery and gamma profit', () => {
  const { decisionText } = require('./charts.js');
  const base = { time_ms: 100000, status: 'proposed', level: 'ORH', level_price: 50000,
    clip_price: 50004, clip_btc: 0.05, speed_z: 2, post_delta: 0.17 };
  const cut = decisionText({ ...base, kind: 'defensive', clip_pnl: -4 });
  assert.match(cut, /Defense .*loss.*ORH.*Speed Z 2.00.*Post Δ 0.17000.*0.05 BTC/);
  assert.doesNotMatch(cut, /profitable/);
  assert.match(decisionText({ ...base, kind: 'gamma_scalp' }), /Scalp .*reclaimed/);
});

test('re-short review is manual and never displays buyback prices as entry quotes', () => {
  const { decisionText } = require('./charts.js');
  const d = { time_ms: 100001, status: 'below_target', clip_price: 50110, clip_btc: 0.01,
    speed_z: -2, rehedge: { higher_rejection: false, level: 50100, delta: 0.16 } };
  assert.match(decisionText(d), /Failed breakout.*Manual re-short review.*50,100.*0.16000/);
  assert.doesNotMatch(decisionText(d), /BTC @/);
  d.rehedge.higher_rejection = true;
  assert.match(decisionText(d), /Higher target rejected/);
});

test('2D OR flashes early and after slight penetration, with no double count at one level', () => {
  const { targetWatch } = require('./charts.js');
  const perp = { high: 50565, projection: 50965.66, price: 50550, previous: 3, today: 1,
    from_prior: true, high_number: 3, number: 3 };
  const market = { two_day: { perp }, perp_live: true, perp_stream: true };
  const read = () => targetWatch(market, false, false);
  assert.equal(read().signal, 'AT LEVEL');
  assert.deepEqual(read().lines.map(l => l.near), [true, false]);
  perp.price = 50575;
  assert.equal(read().signal, 'JUST ABOVE');
  perp.price = 50600;
  assert.equal(read().signal, '');
  perp.price = 50565;
  perp.projection = 50580;
  assert.equal(read().signal, 'BOTH LEVELS');
  perp.projection = perp.high;
  assert.equal(read().lines.length, 1);
  assert.equal(read().signal, 'AT LEVEL');
  assert.equal(targetWatch(market, true, false).lines.length, 0);
  assert.equal(targetWatch(market, false, true).signal, '');
  market.perp_stream = false;
  assert.equal(read().signal, '');
  market.perp_stream = true;
  market.demo = true;
  assert.equal(read().signal, '');
});

test('2D OR keeps spot and perpetual records separate across incremental chart updates', () => {
  const { targetWatch } = require('./charts.js');
  const base = { bars: [{ time: 360 }], spot_live: true, spot_stream: true, two_day: {} };
  const spot = { previous: 2, today: 1, high_number: 2, number: 2, high: 50000,
    projection: 51000, price: 50999, from_prior: true };
  const updated = mergeMarket(base, { ...base, tail: true, two_day: { spot } });
  assert.deepEqual(targetWatch(updated, true, false).lines.map(l => l.near), [false, true]);
  assert.equal(targetWatch(updated, false, false).signal, '');
});

const { macroEvents, advisorEvents, adverseEvents, liveAdverse } = require('./charts.js');

test('manual calendar validates UTC seconds, removes duplicates and sorts events', () => {
  const entry = {time: 200, title:' CPI '};
  assert.deepEqual(macroEvents([entry,null,entry,{time:100,title:'Jobs'}, {time:'200',title:'Jobs'},
    {time:300,title:' '}, {time:1e18,title:'Oops'}]), [{time:100,title:'Jobs'},{time:200,title:'CPI'}]);
  assert.deepEqual(macroEvents({}), []);
});

test('only assistant annotations from the current authenticated desk appear at publication', () => {
  const message = {role:'assistant',id:'a',created_wall_ms:105500,as_of_wall_ms:99000,
    expires_wall_ms:110000, stale:false,body:'Review hedge'};
  const state = {instance_id:'x', advisor:{schema_version:1,messages:[
    message,message,{...message,role:'user',id:'b'},{...message,id:'c',created_wall_ms:200000}]}};
  const market = {authenticated:true,instance_id:'x'};
  const events = advisorEvents(state,market,106,false);
  assert.equal(events.length,1);
  assert.equal(events[0].time,105.5);
  assert.equal(events[0].stale,false);
  assert.ok(advisorEvents(state,market,110,false)[0].stale);
  assert.ok(advisorEvents(state,market,106,true)[0].stale);
  for (const change of [{instance_id:'y'},{demo:true},{authenticated:false}])
    assert.deepEqual(advisorEvents(state,{...market,...change},106,false),[]);
});

test('first observed adverse mark per fill excludes earlier or missing timestamps, gaps, future and late marks', () => {
  const sell = {time_ms:100500,price:50000,side:'sell',quantity:0.01};
  const fills = [sell,{...sell,side:'buy'}];
  const marks = [ [100,50100],[101,null],[103,50049],[104,50050],[105,50100],[160,49950],[161,49000] ]
    .map(([time,mark])=>({time,mark,mark_time_ms:time*1000}));
  marks.splice(2,0,{time:102,mark:50200,mark_time_ms:102000,gap:{from:99}},
    {time:102,mark:50200,mark_time_ms:100500},{time:102,mark:50200});
  const events = adverseEvents(fills,marks,160);
  assert.deepEqual(events.map(e=>[e.time,e.fill.side,e.bps]),[[104,'sell',10],[160,'buy',10]]);
  assert.equal(adverseEvents(fills,marks,103).length,0);
  assert.equal(adverseEvents([sell],[{time:161,mark:50200,mark_time_ms:161000}],180).length,0);
});

test('adverse warning stops on stale data or after the observation window', () => {
  const state = {instance_id:'x',connection:{account:'live',activity:'live'}};
  const market = {instance_id:'x',authenticated:true,now:122};
  const event = {time:120,fill:{time_ms:100000}};
  assert.ok(liveAdverse(event,state,market,123,false));
  assert.equal(liveAdverse(event,state,market,123,true),false);
  assert.equal(liveAdverse(event,state,market,161,false),false);
  assert.equal(liveAdverse(event,state,{...market,now:100},123,false),false);
  state.connection.activity='stale';
  assert.equal(liveAdverse(event,state,market,123,false),false);
});

test('news markers use local availability and exclude future arrivals', () => {
  const { newsEvents } = require('./charts.js');
  const item = { text: '<bad>headline', published_ms: 4000, observed_ms: 8600, revision: 2 };
  const feed = { items: [item, { ...item, observed_ms: 9999 }] };
  assert.deepEqual(newsEvents(feed, 8), []);
  const events = newsEvents(feed, 9);
  assert.equal(events.length, 1);
  assert.equal(events[0].time, 8.6);
  assert.equal(events[0].published, 4);
  assert.equal(events[0].revision, 2);
});

test('each news revision displays only its own observed move and directional exposure', () => {
  const { newsEvents, reactionText, reactionRows } = require('./charts.js');
  const event = {text:'wire', published_ms:9000, observed_ms:10000};
  const arrival = {speed_z:1.2, btc_usdt:60000, or_level:'U2', level_usdt:60020, distance_bp:-3.33,
    perp_btc:-0.1, net_delta_btc:null};
  const developing = {...arrival, change_bp:7, velocity_bp_s:1.5, as_of_ms:14500, against_initial_perp:true};
  const [first, second] = newsEvents({items:[{...event,cursor:'1'}, {...event,cursor:'2'}],
    windows:{2:{arrival,developing}}},15);
  assert.deepEqual(reactionRows(first), []);
  const rows = reactionRows(second);
  assert.equal(rows.length, 2);
  const line = reactionText(...rows.at(-1));
  assert.match(line,/At \+4s.*\+1.50 bp\/s.*6m Z \+1.20.*U2.*Net Δ — BTC.*Against initial perp$/);
});

test('a recorder without the news field does not claim an empty 48-hour history', () => {
  const { newsEmpty } = require('./charts.js');
  assert.match(newsEmpty('unavailable'), /recorder version/);
  assert.match(newsEmpty('live'), /next delivery/);
  assert.match(newsEmpty('recovering'), /cursor/);
});

test('news color prioritizes arrival delta over the hedge and later position changes', () => {
  const { reactionSignal } = require('./charts.js');
  const arrival = { net_delta_btc: 0.095, perp_btc: -0.0268 };
  const row = { change_bp: 3.6, speed_z: 0.45, net_delta_btc: -0.1, against_initial_perp: true };
  assert.equal(reactionSignal(arrival, row, true).tone, 'hedge');
  assert.equal(reactionSignal(arrival, { ...row, change_bp: -3.6 }, true).tone, 'adverse');
  assert.equal(reactionSignal({ ...arrival, perp_btc: 0 }, row, true).tone, 'favorable');
  assert.equal(reactionSignal({ net_delta_btc: -0.1, perp_btc: -0.1 }, row, true).tone, 'adverse');
  for (const delta of [null, 0, undefined]) {
    assert.equal(reactionSignal({ ...arrival, net_delta_btc: delta }, row, true).tone, 'neutral');
  }
  assert.equal(reactionSignal(arrival, { change_bp: 0 }, true).tone, 'neutral');
  assert.equal(reactionSignal(arrival, arrival, true).tone, 'neutral');
});

test('extreme six-minute Z is independent of direction and expires with the reading', () => {
  const { reactionSignal } = require('./charts.js');
  const arrival = { net_delta_btc: 0.1, perp_btc: -0.05 };
  for (const speed_z of [-3, 3.2]) {
    const row = { speed_z, change_bp: -4 };
    const signal = reactionSignal(arrival, row, true);
    assert.equal(signal.tone, 'adverse');
    assert.equal(signal.extreme, true);
    const stale = reactionSignal(arrival, row, false);
    assert.equal(stale.tone, 'historical');
    assert.equal(stale.extreme, false);
  }
  assert.equal(reactionSignal(arrival, { speed_z: 2.99 }, true).extreme, false);
});

test('venue crossings require two comparable indices and separate up from down', () => {
  const { crossing, venueSpread } = require('./charts.js');
  const quotes = {
    binance: { index: 10000, move_bp: 2, up_ms: 430 },
    paradex: { index: 10002, move_bp: 3, up_ms: 320, down_ms: 100 },
    thalex: { age_ms: 4000 },
  };
  assert.deepEqual(crossing(quotes, 'up_ms'), ['Paradex', 'Binance +110ms']);
  assert.deepEqual(crossing(quotes, 'down_ms'), ['Paradex', 'No follow yet']);
  assert.equal(venueSpread(quotes), 2);
  quotes.binance.up_ms = 320;
  assert.deepEqual(crossing(quotes, 'up_ms'), ['Tie', 'Same ms']);
  delete quotes.binance.index;
  assert.deepEqual(crossing(quotes, 'up_ms'), ['—', '']);
  assert.equal(venueSpread(quotes), null);
});

test('shadow points use the recorded trigger source and never substitute a clip or level', () => {
  const { decisionPoint, decisionText } = require('./charts.js');
  const d = { status: 'proposed', time_ms: 1000, signal_price: 47123, mark_price: 47150, clip_price: 47180, level_price: 47120 };
  assert.deepEqual(decisionPoint(d), { price: 47150, source: 'Thalex mark USD' });
  for (const kind of ['gamma_scalp', 'defensive']) {
    assert.deepEqual(decisionPoint({ ...d, kind }), { price: 47123, source: 'Binance perp USDT' });
  }
  assert.match(decisionText({ ...d, status: 'below_target', rehedge: { level: 47120 } }), /Binance perp USDT 47,123/);
  assert.equal(decisionPoint({ ...d, mark_price: null }), null);
  assert.equal(decisionPoint({ ...d, status: 'blocked', signal_price: 0, mark_price: null }), null);
});

test('blocked shadow depth distinguishes outright asks from full displayed totals', () => {
  const { decisionText } = require('./charts.js');
  const d = { time_ms: 1000, status: 'blocked', reasons: ['insufficient_clip_depth'], clip_btc: 0.01,
    depth: { levels: 3, outright_btc: 0.0068, displayed_btc: 0.5 } };
  assert.match(decisionText(d), /Need 0.01 BTC · Outright 0.0068 BTC across 3 ask levels.*incl. implied 0.5 BTC/);
  d.depth.displayed_btc = null;
  assert.match(decisionText(d), /Displayed total unavailable/);
});
