'use strict';

// Market and portfolio timestamps are UTC seconds. Only axis labels use local time.
(() => {
  const finite = Number.isFinite;
  const between = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
  const num = (v, digits = 2) =>
    finite(v)
      ? v.toLocaleString('en-US', {
          minimumFractionDigits: digits,
          maximumFractionDigits: digits,
        })
      : '—';
  const money = (v) => (finite(v) ? '$' + num(v) : '—');
  const timeFormat = new Intl.DateTimeFormat('en-GB', {
    timeZone: 'America/Tijuana',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  });
  const dateFormat = new Intl.DateTimeFormat('en-GB', {
    timeZone: 'America/Tijuana',
    day: '2-digit',
    month: 'short',
  });
  const stamp = (t) => timeFormat.format(t * 1000);
  const date = (t) => dateFormat.format(t * 1000);
  const C = {
    up: '#32eb82',
    down: '#ff565d',
    grid: '#282828',
    axis: '#bcbcbc',
    text: '#ffffff',
    spot: '#ffab27',
    perp: '#60caff',
    index: '#c392ff',
    paradex: '#34e6ce',
    mark: '#ff85dc',
    entry: '#ffec65',
    net_be: '#50e4ff',
    recovery: '#ff92dc',
    equity: '#32eb82',
    delta: '#54dbff',
    hedge: '#75aaff',
    margin: '#ffab27',
  };

  const decisionKinds = {
    proposed: ['Cover', 'Recovery crossed with a profitable clip'],
    below_target: ['Hold', 'Net mark below recovery target'],
    awaiting_loss: ['Hold', 'Waiting for an observed net loss'],
    awaiting_fresh_crossing: ['Hold', 'Waiting for a new crossing from below'],
    already_proposed: ['Hold', 'Waiting for a new hedge fill'],
    blocked: ['Blocked', 'Assessment unavailable'],
  };

  function mergeDecisions(old, data) {
    if (!data.authenticated || data.demo) return [];
    const cutoff = (data.now - 172800) * 1000;
    const rows = new Map();
    for (const d of [...old, ...(data.decisions || [])]) {
      if (finite(d.time_ms) && d.time_ms >= cutoff && Number.isSafeInteger(d.revision)
          && Object.hasOwn(decisionKinds, d.status)) rows.set(d.revision, d);
    }
    return [...rows.values()].sort((a, b) => a.revision - b.revision).slice(-4096);
  }

  function decisionKind(d) {
    if (d.rehedge) return ['Review', d.rehedge.higher_rejection ? 'Higher target rejected' : 'Failed breakout'];
    if (d.status === 'proposed') {
      if (d.kind === 'defensive') return ['Defense', 'Bullish break held · cut half at a loss'];
      if (d.kind === 'gamma_scalp') return ['Scalp', 'Fast decline reclaimed a level'];
    }
    return decisionKinds[d.status];
  }

  function decisionPoint(d) {
    const valid = (v) => finite(v) && v > 0;
    const cover = decisionKind(d)[0] === 'Cover';
    if (!cover && valid(d.signal_price)) return { price: d.signal_price, source: 'Binance perp USDT' };
    if (valid(d.mark_price)) return { price: d.mark_price, source: 'Thalex mark USD' };
    return null;
  }

  function decisionText(d) {
    const [kind, explanation] = decisionKind(d);
    const reason = d.reasons?.map((r) => r === 'insufficient_clip_depth' ? 'insufficient outright clip depth' : r.replaceAll('_', ' ')).join(', ') || explanation;
    const t = d.time_ms / 1000;
    const seconds = new Date(d.time_ms).toISOString().slice(17, 23);
    const parts = [date(t) + ' ' + stamp(t) + ':' + seconds + ' TJ', kind + ' · ' + reason];
    const point = decisionPoint(d);
    parts.push(point ? point.source + ' ' + num(point.price) : 'Recorded price unavailable');
    if (d.rehedge) {
      parts.push('Manual re-short review', num(d.rehedge.level) + ' USDT',
        'Net Δ +' + num(d.rehedge.delta, 5) + ' BTC', 'Speed Z ' + num(d.speed_z));
      return parts.join('  |  ');
    }
    if (d.level && finite(d.level_price)) parts.push(d.level + ' ' + num(d.level_price) + ' USDT');
    if (finite(d.speed_z)) parts.push('Speed Z ' + num(d.speed_z));
    if (finite(d.post_delta)) parts.push('Post Δ ' + num(d.post_delta, 5));
    if (finite(d.marked_usd)) parts.push('Net mark ' + money(d.marked_usd));
    if (finite(d.net_usd)) parts.push('Full exit ' + money(d.net_usd));
    if (finite(d.target_usd)) parts.push('Target ' + money(d.target_usd));
    if (d.depth && finite(d.depth.outright_btc)) {
      const { levels, outright_btc, displayed_btc } = d.depth;
      parts.push('Need ' + d.clip_btc + ' BTC · Outright ' + outright_btc + ' BTC across ' + levels +
        (levels === 1 ? ' ask level' : ' ask levels'));
      parts.push(finite(displayed_btc) ? 'Full book incl. implied ' + displayed_btc + ' BTC' : 'Displayed total unavailable');
    }
    if (finite(d.clip_price)) parts.push('Simulated ' + d.clip_btc + ' BTC @ ' + money(d.clip_price));
    if (finite(d.clip_pnl)) parts.push('Clip P&L ' + money(d.clip_pnl));
    return parts.join('  |  ');
  }

  function targetWatch(market, spot, failed) {
    const key = spot ? 'spot' : 'perp';
    const name = spot ? 'Spot' : 'Perp';
    const data = market?.two_day?.[key];
    const empty = (note) => ({ title: '2D OR · ' + name, note, lines: [], signal: '' });
    if (failed || !market?.[key + '_live']) return empty('Feed unavailable');
    if (!data) return empty('Waiting for two complete opening ranges and continuous history');
    const reached = (n) => n ? 'U' + n : '—';
    const title = '2D OR · ' + name + ' · Prev ' + reached(data.previous) + ' / Today ' + reached(data.today);
    if (!finite(data.high) || !finite(data.projection)) {
      return { ...empty('No upside target reached on a 6m close'), title };
    }
    const live = market[key + '_stream'] && !market.demo;
    const zone = (value, label, color) => {
      const gap = (data.price / value - 1) * 10000;
      const near = live && Math.abs(gap) <= 4 + 1e-9;
      return { value, label, color, near, gap };
    };
    const same = Math.abs(data.high - data.projection) < 1e-8;
    const lines = [
      zone(data.high, (same ? 'High + projected' : 'High') +
        (data.from_prior ? ' · Prev ' : ' · Today ') + reached(data.high_number), C.up),
    ];
    if (!same) lines.push(zone(data.projection, 'Projected · Today ' + reached(data.number), C.perp));
    const hits = lines.filter((l) => l.near);
    const signal = hits.length === 2 ? 'BOTH LEVELS' : hits.length ? (hits[0].gap > 0 ? 'JUST ABOVE' : 'AT LEVEL') : '';
    const note = market.demo ? 'Demo' : !live ? 'Waiting for live trades' : signal || 'Watching ±4 bps';
    return { title, lines, signal, note };
  }

  function mergeMarket(old, data) {
    if (!data.tail) return data;
    const first = data.bars[0]?.time;
    if (
      !old ||
      old.instance_id !== data.instance_id ||
      old.timeframe !== data.timeframe ||
      old.source !== data.source ||
      !old.bars.some((bar) => bar.time === first)
    )
      return null;
    const bars = old.bars
      .filter((bar) => bar.time < first)
      .concat(data.bars)
      .slice(-3000);
    return {
      ...data,
      bars,
      ranges: old.ranges,
      spot_ranges: old.spot_ranges,
      executions: data.authenticated ? old.executions : undefined,
    };
  }

  // A receipt and a stream update can describe the same partial fill.
  function visibleFills(market, state, start, end) {
    if (!market?.authenticated) return [];
    const rows = new Map();
    if (state?.instance_id === market.instance_id) {
      for (const fill of state.activity || []) {
        if (fill.instrument === 'BTC-PERPETUAL') rows.set(fill.id, fill);
      }
    }
    for (const fill of market.executions?.rows || []) {
      const live = rows.get(fill.id);
      if (fill.conflict || (live && ['time_ms', 'side', 'quantity', 'price'].some((k) => live[k] !== fill[k]))) {
        rows.delete(fill.id);
        continue;
      }
      const desk = live?.origin === 'manual (desk)';
      if ((desk && fill.origin === 'bot') || (live?.origin === 'bot' && fill.origin === 'manual')) {
        rows.delete(fill.id);
        continue;
      }
      rows.set(fill.id, { ...fill, origin: desk || live?.origin === 'bot' ? live.origin : fill.origin, fee: fill.fee ?? live?.fee });
    }
    return [...rows.values()]
      .filter(
        (t) =>
          t.time_ms >= start * 1000 &&
          t.time_ms < end * 1000 &&
          finite(t.price) &&
          finite(t.quantity) &&
          ['buy', 'sell'].includes(t.side),
      )
      .sort((a, b) => a.time_ms - b.time_ms);
  }

  function fillLabel(fill) {
    const side = fill.side === 'buy' ? 'B' : 'S';
    return (
      side +
      (fill.origin === 'bot' ? 'A' : fill.origin === 'manual' || fill.origin === 'manual (desk)' ? 'M' : '?')
    );
  }

  function fillText(fill) {
    const when =
      stamp(fill.time_ms / 1000) + ':' + String(new Date(fill.time_ms).getUTCSeconds()).padStart(2, '0');
    const fee = finite(fill.fee) ? '$' + Number(fill.fee.toFixed(6)) : '—';
    return (
      when +
      ' TJ · ' +
      fill.side.toUpperCase() +
      ' · ' +
      (fill.origin || 'unknown') +
      '\n' +
      fill.quantity +
      ' BTC @ ' +
      num(fill.price) +
      ' · Fee ' +
      fee
    );
  }

  function mergeHistory(old, incoming, now) {
    const buckets = new Map();
    for (const rows of [old, incoming]) {
      for (const p of rows) {
        if (!finite(p.time) || p.time < now - 172800 || p.time > now) continue;
        const bucket = Math.floor(p.time / 10);
        if ((buckets.get(bucket)?.time ?? -1) <= p.time) buckets.set(bucket, p);
      }
    }
    return [...buckets.values()].sort((a, b) => a.time - b.time);
  }

  // Historical readouts never borrow a later reading or bridge an outage.
  function asOf(rows, t, maxAge = 75) {
    let low = 0,
      high = rows.length;
    while (low < high) {
      const i = (low + high) >>> 1;
      if (rows[i].time <= t) low = i + 1;
      else high = i;
    }
    const gap = rows[low]?.gap;
    if (gap && t > gap.from) return null;
    const p = rows[low - 1];
    return p && t - p.time <= maxAge ? p : null;
  }

  const exitKeys = ['net_be', 'recovery'];
  function liveExit(state, market, unavailable) {
    const hedge = state?.hedge;
    const quote = hedge?.shadow_exit;
    if (
      unavailable ||
      !market?.authenticated ||
      state?.instance_id !== market.instance_id ||
      state?.connection?.account !== 'live' ||
      state.connection.activity !== 'live' ||
      hedge?.journal_status !== 'durable' ||
      !hedge?.reconciled ||
      !hedge.valuation_fresh ||
      !(hedge.inventory < 0) ||
      quote?.stale !== false ||
      !(quote.exit_levels?.valid_until_ms > market.now * 1000)
    )
      return null;
    return quote.exit_levels;
  }

  function pastExit(rows, time) {
    const levels = asOf(rows, time)?.exit_levels;
    return levels && levels.observed_ms <= time * 1000 && time * 1000 < levels.valid_until_ms ? levels : null;
  }

  function exitSegments(rows, key, until) {
    const segments = [];
    for (let i = 0; i < rows.length; i++) {
      const levels = rows[i].exit_levels;
      if (!finite(levels?.[key])) continue;
      const next = rows[i + 1];
      const start = levels.observed_ms / 1000;
      const end = Math.min(
        until,
        levels.valid_until_ms / 1000,
        next?.gap?.from ?? (next?.exit_levels ? next.exit_levels.observed_ms / 1000 : (next?.time ?? Infinity)),
      );
      if (end > start) segments.push({ start, end, value: levels[key], episode: levels.episode });
    }
    return segments;
  }

  function domain(values, pad = 0.1) {
    let lo = Infinity,
      hi = -Infinity;
    for (const v of values)
      if (finite(v)) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    if (!finite(lo)) return null;
    const gap = hi === lo ? Math.max(Math.abs(lo) * 0.00001, 0.0001) : (hi - lo) * pad;
    return [lo - gap, hi + gap];
  }

  function surface(canvas, height) {
    const w = canvas.clientWidth;
    const h = height || canvas.clientHeight;
    const scale = Math.min(window.devicePixelRatio || 1, 3);
    if (height && canvas.style.height !== height + 'px') canvas.style.height = height + 'px';
    if (canvas.width !== Math.round(w * scale)) canvas.width = Math.round(w * scale);
    if (canvas.height !== Math.round(h * scale)) canvas.height = Math.round(h * scale);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '12px ' + getComputedStyle(canvas).fontFamily;
    ctx.textBaseline = 'middle';
    function label(text, x, y, color = C.axis, align = 'left') {
      ctx.fillStyle = color;
      ctx.textAlign = align;
      ctx.fillText(text, x, y);
    }
    function line(x, y, end, bottom, color = C.grid, dash = []) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.setLineDash(dash);
      ctx.moveTo(x, y);
      ctx.lineTo(end, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    function series(rows, key, x, y, color, gap) {
      let previous = -Infinity;
      ctx.beginPath();
      for (const p of rows) {
        if (!finite(p[key])) {
          previous = -Infinity;
          continue;
        }
        const px = x(p.time),
          py = y(p[key]);
        if (p.gap || p.time - previous > gap) {
          ctx.moveTo(px, py);
          ctx.lineTo(px + 1, py);
        } else ctx.lineTo(px, py);
        previous = p.time;
      }
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = color;
      ctx.stroke();
      ctx.lineWidth = 1;
    }
    return { ctx, w, h, label, line, series };
  }

  function paintBand({ ctx, line }, y, left, right, band) {
    ctx.fillStyle = '#32eb8226';
    ctx.fillRect(left, y(band), right - left, Math.max(2, y(-band) - y(band)));
    for (const bound of [-band, band]) line(left, y(bound), right, y(bound), '#32eb82a0', [4, 3]);
  }

  const zones = [
    ['Tokyo', 'Asia/Tokyo', 540, 900, '#72a9ff'],
    ['NY', 'America/New_York', 570, 960, '#c399ff'],
  ].map(([label, zone, start, end, color]) => ({
    label,
    start,
    end,
    color,
    fmt: new Intl.DateTimeFormat('en-GB', {
      timeZone: zone,
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    }),
  }));

  function sessions(from, to) {
    const result = [];
    for (const zone of zones) {
      for (let t = Math.floor(from / 86400) * 86400 - 86400; t < to + 86400; t += 86400) {
        // Both windows fall after the local DST transition. Sample offset near the opening.
        const probe = t + (zone.label === 'NY' ? 15 : 1) * 3600;
        const [h, m] = zone.fmt
          .format(probe * 1000)
          .split(':')
          .map(Number);
        const start = probe + (zone.start - h * 60 - m) * 60;
        const end = start + (zone.end - zone.start) * 60;
        if (start < to && end > from) result.push({ ...zone, start, end });
      }
    }
    return result;
  }

  function macroEvents(rows) {
    if (!Array.isArray(rows)) return [];
    const unique = new Map();
    for (const row of rows.slice(0, 128)) {
      const title = typeof row?.title === 'string' && row.title.trim();
      if (!title || title.length > 64 || !Number.isSafeInteger(row.time) ||
          row.time < 0 || row.time > 253402300799) continue;
      unique.set(row.time + '/' + title, { time: row.time, title });
    }
    return [...unique.values()].sort((a, b) => a.time - b.time);
  }

  function sameDesk(state, market) {
    return !!market?.authenticated && !market.demo && !!state && state.instance_id === market.instance_id;
  }

  const signed = (n, digits = 1) => (n > 0 ? '+' : '') + num(n, digits);

  function reactionSignal(arrival, row, live) {
    if (!live) return { tone: 'historical', label: 'Historical', extreme: false };
    const extreme = finite(row.speed_z) && Math.abs(row.speed_z) >= 3;
    const move = row.change_bp;
    const delta = arrival.net_delta_btc;
    if (!finite(move)) return { tone: 'neutral', label: 'Baseline', extreme };
    if (!finite(delta)) return { tone: 'neutral', label: 'Initial Δ unavailable', extreme };
    if (!move || !delta) return { tone: 'neutral', label: 'Neutral', extreme };
    if (move * delta < 0) return { tone: 'adverse', label: 'Against net Δ', extreme };
    if (finite(arrival.perp_btc) && move * arrival.perp_btc < 0)
      return { tone: 'hedge', label: 'Favors net Δ · Against perp', extreme };
    return { tone: 'favorable', label: 'Favors net Δ', extreme };
  }

  function reactionText(label, row, includeAdverse = true) {
    const move = finite(row.change_bp)
      ? signed(row.change_bp) + ' bp · ' + signed(row.velocity_bp_s, 2) + ' bp/s · '
      : '';
    const adverse = [];
    if (row.against_initial_perp === true) adverse.push('perp');
    if (row.against_initial_delta === true) adverse.push('net Δ');
    return label + ' · BTC ' + num(row.btc_usdt) + ' · ' + move +
      '6m Z ' + signed(row.speed_z, 2) + ' · ' + row.or_level + ' ' + num(row.level_usdt) +
      ' (' + signed(row.distance_bp) + ' bp) · Perp ' + signed(row.perp_btc, 4) +
      ' · Net Δ ' + signed(row.net_delta_btc, 4) + ' BTC' +
      (includeAdverse && adverse.length ? ' · Against initial ' + adverse.join(' + ') : '');
  }

  function reactionRows(event) {
    const w = event?.reaction;
    if (!w?.arrival) return [];
    const rows = [['Arrival', w.arrival], ['+15s', w.after_15s], ['+60s', w.after_60s]];
    if (w.developing && !w.after_60s) {
      const seconds = Math.floor(w.developing.as_of_ms / 1000 - event.time);
      rows.push(['At +' + seconds + 's', w.developing]);
    }
    return rows.filter(([, row]) => row);
  }

  function newsEmpty(status) {
    switch (status) {
      case 'unavailable': return 'No news data from recorder. Check the recorder version.';
      case 'live': return 'Waiting for the next delivery since recording began';
      case 'disabled': return 'News is disabled';
      case 'recovering': return 'Restoring feed from the saved cursor';
      default: return 'Waiting for a healthy feed';
    }
  }

  function newsEvents(feed, now) {
    if (!Array.isArray(feed?.items)) return [];
    return feed.items.slice(0, 20).filter((item) =>
      typeof item?.text === 'string' && item.text && finite(item.published_ms) &&
      finite(item.observed_ms) && item.observed_ms <= now * 1000 && item.observed_ms >= (now - 172800) * 1000
    ).map((item) => ({
      kind: 'news', time: item.observed_ms / 1000, title: item.text, source: item.source,
      published: item.published_ms / 1000, revision: item.revision, backfill: item.backfill,
      classification: item.classification, reaction: feed.windows?.[item.cursor],
    }));
  }

  function advisorEvents(state, market, now, offline) {
    const advisor = state?.advisor;
    if (!sameDesk(state, market) || advisor?.schema_version !== 1 || !Array.isArray(advisor.messages)) return [];
    const events = new Map();
    for (const msg of advisor.messages) {
      if (msg?.role !== 'assistant' || !msg.id || !msg.body || !finite(msg.created_wall_ms)) continue;
      const time = msg.created_wall_ms / 1000;
      if (time > now || time < now - 172800) continue;
      events.set(msg.id, { kind: 'ai', time, title: msg.title || 'Advisor', body: msg.body,
        stale: offline || msg.stale !== false || msg.expires_wall_ms <= now * 1000 });
    }
    return [...events.values()];
  }

  // Account sample time can differ from the exchange mark time. Never substitute it.
  function adverseEvents(fills, samples, now) {
    if (!fills.length) return [];
    const marks = samples.filter((p) => !p.gap && p.time <= now && finite(p.mark) && p.mark > 0 &&
      Number.isSafeInteger(p.mark_time_ms) && p.mark_time_ms > fills[0].time_ms && p.mark_time_ms <= now * 1000)
      .sort((a, b) => a.mark_time_ms - b.mark_time_ms);
    const events = [];
    let start = 0;
    for (const fill of fills) {
      if (!(fill.price > 0 && fill.quantity > 0)) continue;
      while (start < marks.length && marks[start].mark_time_ms <= fill.time_ms) start++;
      for (let i = start; i < marks.length; i++) {
        const { mark_time_ms, mark } = marks[i];
        if (mark_time_ms > fill.time_ms + 60000) break;
        const time = mark_time_ms / 1000;
        const bps = (mark - fill.price) * (fill.side === 'sell' ? 10000 : -10000) / fill.price;
        if (bps + 1e-9 < 10) continue;
        events.push({ kind: 'adverse', time, fill, mark, bps });
        break;
      }
    }
    return events.sort((a, b) => a.time - b.time);
  }

  function watchAvailable(state, market, now, unavailable) {
    return !unavailable && sameDesk(state, market) && state.connection?.account === 'live' &&
      state.connection.activity === 'live' && Math.abs(now - market.now) <= 5;
  }

  function liveAdverse(event, state, market, now, unavailable) {
    return watchAvailable(state, market, now, unavailable) && event.time <= now && now <= event.fill.time_ms / 1000 + 60;
  }

  const venueNames = { binance: 'Binance', paradex: 'Paradex', thalex: 'Thalex' };
  function crossing(venues, key) {
    const ready = Object.keys(venueNames).filter((k) => finite(venues[k]?.move_bp) && finite(venues[k].index));
    if (ready.length < 2) return ['—', ''];
    const hits = ready.filter((k) => finite(venues[k][key])).sort((a, b) => venues[a][key] - venues[b][key]);
    if (!hits.length) return ['—', ''];
    const [first, next] = hits;
    if (!next) return [venueNames[first], 'No follow yet'];
    const lag = venues[next][key] - venues[first][key];
    return lag ? [venueNames[first], venueNames[next] + ' +' + lag + 'ms'] : ['Tie', 'Same ms'];
  }

  function venueSpread(row) {
    const b = row.binance?.index, p = row.paradex?.index;
    return finite(b) && finite(p) && b > 0 && p > 0 ? ((p - b) / b) * 10000 : null;
  }

  if (typeof document === 'undefined') {
    if (typeof module !== 'undefined')
      module.exports = {
        macroEvents, advisorEvents, adverseEvents, liveAdverse, newsEvents, newsEmpty, reactionSignal, reactionText, reactionRows,
        crossing, venueSpread,
        mergeDecisions,
        decisionText,
        decisionPoint,
        liveExit,
        pastExit,
        exitSegments,
        visibleFills,
        fillLabel,
        fillText,
        historyNotice,
        targetWatch,
        mergeMarket,
        mergeHistory,
        asOf,
        domain,
        sessions,
      };
    return;
  }

  const el = (id) => document.getElementById(id);
  const text = (id, s) => {
    if (el(id).textContent !== s) el(id).textContent = s;
  };
  const canvas = el('market-canvas');
  const defaults = {
    tf: 6,
    layers: ['or', 'targets', 'fills', 'z', 'basis', 'band'],
    span: 7200,
    z: 'speed_z',
    metric: 'equity',
  };
  let prefs = defaults;
  try {
    prefs = JSON.parse(localStorage.getItem('hedge.layout.v1')) || defaults;
  } catch {
    /* private browsing */
  }
  let tf = [1, 3, 6, 15, 60].includes(prefs.tf) ? prefs.tf : 6;
  let span = [1800, 7200, 86400, 172800].includes(prefs.span) ? prefs.span : 7200;
  const layers = new Set(Array.isArray(prefs.layers) ? prefs.layers : defaults.layers);
  if (prefs.news !== false) layers.add('news');
  if (!prefs.eventsInitialized) for (const key of ['macro', 'ai', 'adverse']) layers.add(key);
  if (prefs.twoDay !== false) layers.add('twoDay');
  for (const [id, key] of [
    ['z-kind', 'z'],
    ['metric-kind', 'metric'],
  ]) {
    if ([...el(id).options].some((o) => o.value === prefs[key])) el(id).value = prefs[key];
  }
  function controls() {
    for (const button of document.querySelectorAll('[data-layer],[data-tf],[data-window]')) {
      const d = button.dataset;
      const active = d.layer ? layers.has(d.layer) : d.tf ? Number(d.tf) === tf : Number(d.window) === span;
      button.setAttribute('aria-pressed', String(active));
      if (C[d.layer]) button.style.setProperty('--swatch', C[d.layer]);
    }
    el('venue-board').hidden = !layers.has('comparison');
    paintVenues();
    try {
      localStorage.setItem(
        'hedge.layout.v1',
        JSON.stringify({ tf, span, eventsInitialized: true, news: layers.has('news'), twoDay: layers.has('twoDay'), layers: [...layers], z: el('z-kind').value, metric: el('metric-kind').value }),
      );
    } catch {
      /* persistence is optional */
    }
  }

  let state = null,
    market = null,
    history = [],
    decisions = [],
    inView = [],
    selected = null,
    hover = null,
    drag = null,
    range = null;
  let count = window.innerWidth < 640 ? 48 : 112,
    anchor = null,
    offline = false,
    failed = false;
  let request = null,
    timer,
    frame,
    generation = 0;
  let venueDeadline = 0;
  function paintVenues() {
    if (!layers.has('comparison')) return;
    const rows = el('venue-rows');
    const unavailable = failed || performance.now() > venueDeadline;
    const entries = unavailable ? [] : Object.entries(market?.venues || {});
    text('venue-status', market?.demo ? 'Demo · public feeds off' : !market ? 'Connecting…' :
      unavailable ? 'Stale · waiting for refresh' : '10s window · local receipt');
    const fragment = document.createDocumentFragment();
    const price = (n) => num(n, n < 1 ? 7 : n < 100 ? 4 : 2);
    for (const [ticker, venues] of entries) {
      const row = document.createElement('tr');
      function cell(main, detail, tone) {
        const td = document.createElement('td');
        td.textContent = main;
        if (tone > 0 || tone < 0) td.dataset.tone = tone > 0 ? 'up' : 'down';
        if (detail) {
          const small = document.createElement('small');
          small.textContent = detail;
          td.append(small);
        }
        row.append(td);
        return td;
      }
      cell(ticker);
      for (const key of Object.keys(venueNames)) {
        const quote = venues[key];
        const trade = quote?.trade;
        const change = finite(quote?.move_bp) ? '  ' + signed(quote.move_bp, 2) : '';
        const caption = trade ? trade.side + ' ' + trade.size + ' @ ' + price(trade.price) + ' · ' + num(trade.age_ms / 1000, 1) + 's' : '';
        const label = !quote ? '—' : finite(quote.index) ? price(quote.index) + change : finite(quote.age_ms) ? 'Stale' : 'Waiting';
        const td = cell(label, caption, quote?.move_bp);
        if (finite(quote?.age_ms)) td.title = 'Index received ' + quote.age_ms + ' ms ago';
      }
      const spread = venueSpread(venues);
      cell(signed(spread, 2), '', spread);
      for (const key of ['up_ms', 'down_ms']) cell(...crossing(venues, key));
      fragment.append(row);
    }
    rows.replaceChildren(fragment);
  }
  setInterval(() => {
    if (performance.now() > venueDeadline && el('venue-rows').childElementCount) paintVenues();
  }, 500);

  function draw() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      paintMarket();
      paintHistory();
    });
  }

  const calendarKey = 'hedge.calendar.v1';
  const eventKinds = { news: ['N', C.perp, 79], macro: ['M', C.spot, 28], ai: ['AI', C.index, 45], adverse: ['!', C.down, 62] };
  const when = (time) => date(time) + ' ' + stamp(time) + ' TJ';
  let calendar = [];
  let adverse = [];
  let reviewKey = '';
  function saveCalendar(rows) {
    calendar = macroEvents(rows);
    try {
      localStorage.setItem(calendarKey, JSON.stringify(calendar));
      text('macro-error', '');
    } catch {
      text('macro-error', 'Storage unavailable. Changes last only until reload.');
    }
    renderCalendar();
    draw();
  }
  function renderCalendar() {
    const list = el('macro-list');
    list.replaceChildren();
    for (const item of calendar) {
      const row = document.createElement('div');
      row.textContent = when(item.time) + ' · ' + item.title;
      const button = document.createElement('button');
      button.textContent = 'Remove';
      button.onclick = () => saveCalendar(calendar.filter((other) => other !== item));
      row.append(button);
      list.append(row);
    }
  }
  try {
    calendar = macroEvents(JSON.parse(localStorage.getItem(calendarKey)));
  } catch {
    text('macro-error', 'Could not read this browser’s calendar.');
  }
  renderCalendar();
  el('macro-form').onsubmit = (e) => {
    e.preventDefault();
    const time = Date.parse(el('macro-utc').value + 'Z') / 1000;
    const title = el('macro-title').value.trim();
    const next = macroEvents([...calendar, { time, title }]);
    if (next.length === calendar.length) {
      text('macro-error', calendar.length >= 128 ? 'Calendar full. Remove an event.' : 'Enter a unique event and valid UTC time.');
      return;
    }
    saveCalendar(next);
    e.target.reset();
  };

  function eventText(event) {
    const prefix = when(event.time) + ' · ';
    if (event.kind === 'news') return prefix + event.source + ' · published ' + when(event.published) +
      ' · rev ' + event.revision + ' · ' + event.classification + (event.backfill ? ' · backfill' : '') + ' — ' + event.title +
      (reactionRows(event).map(([label, row]) => '\n' + reactionText(label, row)).join('') || '\nNo matching BTC snapshot');
    if (event.kind === 'ai') return prefix + (event.stale ? 'AI · Historical · ' : 'AI · ') + event.title + ' — ' + event.body;
    if (event.kind === 'macro') return prefix + 'Macro · ' + event.title;
    const fill = event.fill;
    return prefix + fill.side.toUpperCase() + ' ' + fill.quantity + ' BTC @ ' + num(fill.price) +
      ' → mark ' + num(event.mark) + ' · ' + num(event.bps, 1) + ' bp adverse in ' +
      num(event.time - fill.time_ms / 1000, 1) + 's';
  }

  function paintEvents(start, end) {
    const now = Date.now() / 1000;
    const strip = el('event-strip');
    strip.hidden = !Object.keys(eventKinds).some((key) => layers.has(key));
    if (strip.hidden) return [];
    const macro = layers.has('macro');
    el('macro-editor').hidden = !macro;
    const next = macro && calendar.find((e) => e.time >= now - 60);
    const minutes = next && Math.ceil((next.time - now) / 60);
    el('macro-next').classList.toggle('hot', !!next && minutes <= 5);
    text('macro-next', !macro ? '' : !next ? 'No upcoming manual events' :
      next.title + ' · ' + when(next.time) + (minutes <= 0 ? ' · NOW' : minutes <= 60 ? ' · in ' + minutes + ' min' : ''));
    const rows = macro ? calendar.map((e) => ({ ...e, kind: 'macro' })) : [];
    const wire = el('news-wire');
    wire.hidden = !layers.has('news');
    const reaction = el('news-reaction');
    reaction.hidden = true;
    if (!wire.hidden) {
      const feed = state?.news;
      const items = newsEvents(feed, now);
      const latest = items[0];
      const status = offline ? 'offline' : feed?.status === 'live' &&
        (!finite(feed.last_success_ms) || Math.abs(now * 1000 - feed.last_success_ms) > 45000)
        ? 'stale' : feed?.status || 'unavailable';
      const gaps = feed?.gaps ? ' · ' + feed.gaps + ' gaps' : '';
      text('news-headline', 'Oggregator · ' + status + gaps + (latest ?
        ' · Seen ' + when(latest.time) + ' · ' + latest.source + ' — ' + latest.title : ' · ' + newsEmpty(status)));
      const current = reactionRows(latest).at(-1);
      if (current) {
        const [label, row] = current;
        const live = status === 'live' && !failed && sameDesk(state, market) &&
          state.connection?.account === 'live' && state.connection?.activity === 'live' &&
          now >= row.trade_ms / 1000 && now - row.trade_ms / 1000 <= 5;
        reaction.hidden = false;
        const signal = reactionSignal(latest.reaction.arrival, row, live);
        reaction.dataset.tone = signal.tone;
        text('reaction-label', signal.label);
        el('reaction-extreme').hidden = !signal.extreme;
        text('reaction-values', reactionText(label, row, signal.tone === 'historical' || signal.tone === 'neutral'));
      }
      if (wire.open) text('news-items', items.map(eventText).join('\n\n') || newsEmpty(status));
      rows.push(...items);
    }
    if (layers.has('ai')) rows.push(...advisorEvents(state, market, now, offline || failed));
    const enabled = layers.has('adverse');
    const age = now - history.at(-1)?.mark_time_ms / 1000;
    const available = watchAvailable(state, market, now, offline || failed) && age >= 0 && age <= 15;
    if (enabled && sameDesk(state, market)) rows.push(...adverse);
    const latest = enabled && available && adverse.findLast((e) => liveAdverse(e, state, market, now, offline || failed));
    el('adverse-alert').classList.toggle('hot', !!latest);
    text('adverse-alert', !enabled ? '' : latest ? 'ADVERSE · ' + eventText(latest) :
      available ? 'Adverse watch · 10 bp / 60s' : 'Adverse watch · unavailable');
    const visible = rows.filter((e) => e.time >= start && e.time < end).sort((a, b) => b.time - a.time);
    text('event-summary', 'Chart events (' + visible.length + ')');
    if (el('event-review').open) {
      const entries = visible.slice(0, 100).map((e) => [eventKinds[e.kind][1], eventText(e)]);
      if (visible.length > 100) entries.push([C.axis, 'Showing latest 100. Zoom in for more detail.']);
      const key = JSON.stringify(entries);
      if (key !== reviewKey) {
        reviewKey = key;
        el('event-list').replaceChildren(...entries.map(([color, body]) => {
          const row = document.createElement('div');
          row.style.color = color;
          row.textContent = body;
          return row;
        }));
      }
    }
    return visible;
  }
  el('event-review').ontoggle = draw;
  el('news-wire').ontoggle = draw;

  let fullAt = -Infinity;
  async function load() {
    const started = performance.now();
    const tail = market?.timeframe === tf && market.bars.length && started - fullAt < 5000;
    const seq = ++generation;
    clearTimeout(timer);
    request?.abort();
    const ctrl = new AbortController();
    request = ctrl;
    const timeout = setTimeout(() => ctrl.abort(), 12000);
    const since = history.at(-1)?.time || 0;
    try {
      const r = await fetch('/api/live/charts/' + tf + '/' + since, {
        cache: 'no-store',
        signal: ctrl.signal,
        headers: tail ? { 'X-Chart-Tail': '1' } : {},
      });
      if (!r.ok) throw Error('chart unavailable');
      const data = await r.json();
      if (seq !== generation || data.timeframe !== tf) return;
      if (state && state.instance_id !== data.instance_id) throw Error('waiting for desk restart');
      if (market?.instance_id !== data.instance_id || !data.authenticated) {
        history = [];
        decisions = [];
        selected = null;
      }
      decisions = mergeDecisions(decisions, data);
      history = mergeHistory(history, data.history, data.now);
      const next = mergeMarket(market, data);
      if (!next) {
        fullAt = -Infinity;
        return;
      }
      if (!data.tail) fullAt = started;
      market = next;
      venueDeadline = started + 3000;
      adverse = market.authenticated && !market.demo
        ? adverseEvents(visibleFills(market, state, data.now - 172800, data.now + 1), history, data.now)
        : [];
      failed = false;
      paintTotals();
    } catch {
      if (seq === generation) failed = true;
    } finally {
      clearTimeout(timeout);
      if (seq === generation) {
        paintVenues();
        draw();
        timer = setTimeout(
          load,
          document.hidden ? 30000 : failed ? 5000 : Math.max(0, 500 - (performance.now() - started)),
        );
      }
    }
  }

  function paintMarket() {
    const enabled = (key) => layers.has(key);
    const info = el('fill-details');
    info.hidden = true;
    text('fill-count', '');
    el('exit-levels').hidden = true;
    const bars = market?.timeframe === tf ? market.bars : [];
    if (!bars.length) paintEvents(0, 0);
    const panes = ['z', 'basis', 'comparison', 'portfolio'].filter(enabled);
    el('decision-review').hidden = true;
    const strip = enabled('shadow') ? 108 : 0;
    const paneH = 94;
    const mainH = between(Math.round(window.innerHeight * 0.41), 315, 620);
    const height = mainH + strip + paneH * panes.length + 28;
    const graph = surface(canvas, height);
    const { ctx, w, label, line, series } = graph;
    const right = w - (w < 520 ? 68 : 84);
    const bottom = height - 26;
    const last = bars.at(-1);
    const live = market?.[market?.source + '_live'] && !failed;
    const source = market?.source === 'perp' ? 'Perpetual' : 'Spot';
    const watch = targetWatch(market, enabled('spotRange') || market?.source === 'spot', failed || !last);
    const panel = el('two-day');
    panel.hidden = !enabled('twoDay');
    panel.classList.toggle('confluence', watch.signal === 'BOTH LEVELS');
    text('two-day-title', watch.title);
    text('two-day-note', watch.note);
    for (const [i, id] of ['two-day-high', 'two-day-projection'].entries()) {
      const level = watch.lines[i];
      el(id).hidden = !level;
      el(id).classList.toggle('near', !!level?.near);
      if (level) text(id, level.label + '  ' + num(level.value) + '  (' + (level.gap > 0 ? '+' : '') + num(level.gap, 1) + ' bp)');
    }
    text('market-source', last ? (market.demo ? 'Demo · ' : 'Binance · ') + source : 'BTC · Binance');
    text('market-price', last ? num(last.close) : '—');
    el('market-price').style.color = !live ? C.axis : last?.close >= last?.open ? C.up : C.down;
    text(
      'feed-status',
      failed
        ? 'Chart update failed · stale'
        : market?.demo
          ? 'Synthetic candles'
          : ['spot', 'perp']
              .map(
                (k) =>
                  k +
                  (market?.[k + '_stream']
                    ? ' stream'
                    : market?.[k + '_live']
                      ? ' REST · 5s'
                      : ' unavailable / stale'),
              )
              .join(' · '),
    );
    el('feed-status').style.color = live ? C.axis : C.spot;
    el('market-empty').hidden = !!last;
    if (!last || right < 80) {
      range = null;
      text(
        'market-empty',
        failed
          ? 'Charts unavailable · retrying'
          : market?.timeframe === tf
            ? 'Waiting for Binance candles…'
            : 'Loading BTC history…',
      );
      text('market-ohlc', '—');
      text('range-status', '');
      text('market-clock', '');
      return;
    }
    const step = tf * 60;
    const slots = Math.min(count, Math.max(15, Math.ceil((last.time - bars[0].time) / step) + 1));
    const end = between(anchor ?? last.time, Math.min(last.time, bars[0].time + (slots - 1) * step), last.time);
    const start = end - (slots - 1) * step;
    const dx = (right - 12) / (slots + 2);
    const x = (t) => 7 + ((t - start) / step) * dx;
    const center = (t) => x(t) + dx / 2;
    range = { start, end, step, dx, last: last.time, right };
    const visible = bars.filter((b) => b.time >= start && b.time <= end);
    if (!visible.length) {
      text('market-ohlc', 'No candles');
      text('market-clock', '');
      text('range-status', '');
      label('No candles in this interval', 16, 45);
      return;
    }
    const events = paintEvents(start, end + step);
    const account = history.filter((p) => p.time >= start && p.time < end + step);
    const trades = enabled('fills') ? visibleFills(market, state, start, end + step) : [];
    if (enabled('fills')) {
      const note = market.executions?.unavailable
        ? ' · archive unavailable'
        : market.executions?.truncated
          ? ' · latest 2,048'
          : '';
      text('fill-count', trades.length + ' fills' + note);
    }
    const priceValues = [...visible.flatMap((b) => [b.low, b.high]), ...trades.map((t) => t.price)];
    const selection = strip ? selectDecision(mainH, start, end + step, x) : null;
    if (selection?.point) priceValues.push(selection.point.price);
    for (const k of ['spot', 'perp', 'paradex']) if (enabled(k)) for (const b of visible) priceValues.push(b[k]);
    for (const k of ['mark', 'entry', 'index']) if (enabled(k)) for (const p of account) priceValues.push(p[k]);
    if (enabled('sigma')) for (const bar of visible) priceValues.push(bar.upper, bar.lower);
    const ranges = enabled('spotRange') ? market.spot_ranges : market.ranges;
    const latest = ranges.filter((r) => r.start < end + step).at(-1);
    if (enabled('fit') && latest) {
      for (const [name, v] of Object.entries(latest.levels)) {
        if (enabled(name.startsWith('OR') ? 'or' : 'targets')) priceValues.push(v);
      }
    }
    const exits = exitKeys.filter(enabled);
    const following = end === last.time;
    const watched = following && enabled('twoDay') ? watch.lines : [];
    if (enabled('fit')) for (const level of watched) priceValues.push(level.value);
    const active = following ? liveExit(state, market, offline || failed) : null;
    const traces = new Map();
    for (const key of exits) {
      const segments = exitSegments(account, key, Math.min(market.now, end + step));
      traces.set(key, segments);
      if (enabled('fit')) {
        priceValues.push(active?.[key]);
        for (const segment of segments) priceValues.push(segment.value);
      }
    }
    const [low, high] = domain(priceValues, 0.12);
    const y = (v) => mainH - 7 - ((v - low) / (high - low)) * (mainH - 18);
    const stride = Math.ceil(90 / dx);
    for (let i = 0; i < slots; i++) {
      const t = start + i * step;
      if (Math.floor(t / step) % stride) continue;
      line(center(t), 0, center(t), bottom);
      label(stamp(t), center(t), bottom + 14, C.axis, 'center');
    }
    for (let i = 0; i < 7; i++) {
      const price = low + ((high - low) * (i + 0.5)) / 7;
      line(0, y(price), right, y(price));
      label(num(price, 0), right + 8, y(price));
    }
    const focus = selection?.hoverTime ?? hover?.time ?? Math.min(market.now, end + step - 1);
    if (exits.length) {
      const historical = !following || !!hover;
      const chosen = historical ? pastExit(history, focus) : active;
      el('exit-levels').hidden = false;
      text('exit-source', 'THALEX ASK · ' + (historical ? 'HISTORY ' + stamp(focus) + ' TJ' : 'EST. FULL EXIT'));
      let outside = false;
      for (const key of exitKeys) {
        const node = el('exit-' + key);
        node.hidden = !enabled(key);
        if (node.hidden) continue;
        const value = chosen?.[key];
        const arrow = finite(value) ? (value > high ? ' ↑' : value < low ? ' ↓' : '') : '';
        outside ||= !!arrow;
        const target =
          key === 'recovery' && finite(chosen?.target_usd) ? ' (+' + money(chosen.target_usd) + ')' : '';
        node.style.color = C[key];
        text('exit-' + key, (key === 'net_be' ? 'Net BE ' : 'Recovery ') + money(value) + arrow + target);
      }
      let note = '';
      if (!chosen)
        note = historical
          ? 'No valid estimate at cursor'
          : offline || failed
            ? 'Feed unavailable'
            : state?.hedge?.inventory === 0
              ? 'No open short'
              : state?.hedge?.shadow_exit?.reasons?.[0] || 'Waiting for reconciled costs and depth';
      else if (outside) note = 'Off scale · use Fit levels';
      else if (enabled('recovery') && !finite(chosen.recovery))
        note = finite(chosen.target_usd) ? 'No positive recovery price' : 'No observed net loss';
      text('exit-note', note);
    }
    const current = asOf(visible, focus, step - 0.001);
    text(
      'market-ohlc',
      current
        ? 'O ' +
            num(current.open) +
            '   H ' +
            num(current.high) +
            '   L ' +
            num(current.low) +
            '   C ' +
            num(current.close)
        : 'No candle',
    );
    text('market-clock', date(focus) + ' · ' + stamp(Math.floor(focus / step) * step) + ' TJ');
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, right, mainH);
    ctx.clip();
    if (enabled('sessions')) {
      for (const zone of sessions(start, end + step)) {
        ctx.fillStyle = zone.color + '10';
        ctx.fillRect(x(zone.start), 0, x(zone.end) - x(zone.start), mainH);
        label(zone.label, Math.max(6, x(zone.start) + 5), 11, zone.color);
      }
    }

    const L = latest?.levels;
    text(
      'range-status',
      finite(L?.ORH)
        ? (enabled('spotRange') ? 'Spot' : source) +
            ' OR · 20:00 TJ   ·   ORH ' +
            num(L.ORH) +
            '   /   ORL ' +
            num(L.ORL)
        : latest && market.now < latest.end
          ? 'Opening range forming'
          : 'Opening range incomplete',
    );
    const levelLabels = [];
    for (const session of ranges) {
      if (session.next <= start || session.start > end + step || !finite(session.levels.ORH)) continue;
      const left = x(session.end),
        stop = Math.min(right, x(session.next));
      if (enabled('or')) {
        ctx.fillStyle = '#32eb8215';
        ctx.fillRect(
          x(session.start),
          y(session.levels.ORH),
          stop - x(session.start),
          y(session.levels.ORL) - y(session.levels.ORH),
        );
      }
      for (const [name, value] of Object.entries(session.levels)) {
        const isRange = name.startsWith('OR');
        if (!enabled(isRange ? 'or' : 'targets') || value < low || value > high) continue;
        const color = isRange ? C.up : C.spot;
        line(left, y(value), stop, y(value), color + '99', name === 'ORM' ? [2, 5] : [6, 5]);
        if (stop > 80 && (session === latest || (right > 520 && stop < right - 115)))
          levelLabels.push([name, value, stop, color]);
      }
    }
    for (const b of visible) {
      const px = center(b.time),
        color = b.close >= b.open ? C.up : C.down;
      line(px, y(b.high), px, y(b.low), color);
      const width = Math.max(1, dx * 0.67);
      ctx.fillStyle = color;
      ctx.fillRect(
        px - width / 2,
        Math.min(y(b.open), y(b.close)),
        width,
        Math.max(1, Math.abs(y(b.open) - y(b.close))),
      );
    }
    if (enabled('sigma')) for (const key of ['upper', 'lower']) series(visible, key, center, y, '#a596efa0', step);
    for (const key of ['spot', 'perp', 'paradex']) if (enabled(key)) series(visible, key, center, y, C[key], step);
    for (const key of ['index', 'mark', 'entry']) if (enabled(key)) series(account, key, x, y, C[key], 75);
    let labelY = -Infinity;
    for (const [key, segments] of traces) {
      let prior;
      ctx.beginPath();
      ctx.strokeStyle = C[key] + 'ad';
      for (const segment of segments) {
        const px = x(segment.start),
          py = y(segment.value);
        if (prior && prior.episode === segment.episode && prior.end === segment.start) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
        ctx.lineTo(x(segment.end), py);
        prior = segment;
      }
      ctx.stroke();
      if (!finite(active?.[key])) continue;
      const value = active[key];
      if (value < low || value > high) continue;
      const py = y(value);
      line(0, py, right, py, C[key], [7, 4]);
      const title = (key === 'net_be' ? 'NET BE ' : 'REC ') + num(value);
      const width = ctx.measureText(title).width + 10;
      const top = between(Math.max(py, labelY + 17), 8, mainH - 8);
      const left = top - labelY < 16 ? right - width - 4 : 3;
      ctx.fillStyle = C[key];
      ctx.fillRect(left, top - 8, width, 16);
      label(title, left + 5, top, '#000');
      labelY = top;
    }
    const placed = [];
    for (const [i, level] of watched.entries()) {
      const { value, color } = level;
      if (value < low || value > high) continue;
      const py = y(value);
      line(0, py, right, py, color, [4, 3]);
      const title = i ? '2D PROJ' : watched.length === 1 ? '2D HIGH + PROJ' : '2D HIGH';
      const width = ctx.measureText(title).width + 10;
      const left = i ? right - width - 5 : 5;
      ctx.fillStyle = level.near ? '#ffb331' : color;
      ctx.fillRect(left, py - 8, width, 16);
      label(title, left + 5, py, '#000');
      placed.push([left + width, py]);
    }
    for (const [key, v, stop, color] of levelLabels.sort(
      (a, b) => Number(b[0].startsWith('OR')) - Number(a[0].startsWith('OR')),
    )) {
      if (placed.some(([px, py]) => Math.abs(px - stop) < 100 && Math.abs(py - y(v)) < 14)) continue;
      placed.push([stop, y(v)]);
      const title = key + ' ' + num(v);
      const width = ctx.measureText(title).width + 10;
      ctx.fillStyle = '#080808ee';
      ctx.fillRect(stop - width, y(v) - 7, width, 14);
      label(title, stop - 5, y(v), color, 'right');
    }
    const occupied = {};
    const nearby = [];
    for (const event of events) {
      const [symbol, color, row] = eventKinds[event.kind];
      const px = between(x(event.time), 10, right - 10);
      if (hover?.source === 'main' && Math.abs(hover.px - px) <= 10 && Math.abs(hover.y - row) <= 8)
        nearby.push(eventText(event));
      if (occupied[row] - px < 21) continue;
      occupied[row] = px;
      line(px, row, px, mainH, color + '80', [2, 5]);
      ctx.fillStyle = color;
      ctx.fillRect(px - 9, row - 7, 18, 14);
      label(symbol, px, row, '#000', 'center');
    }
    const hits = [];
    for (const t of trades) {
      const px = x(t.time_ms / 1000),
        py = y(t.price);
      const color = t.side === 'buy' ? C.up : C.down;
      ctx.fillStyle = color;
      ctx.fillRect(px - 1, py - 1, 3, 3);
      const cy = py + (t.side === 'buy' ? 12 : -12);
      const cx = between(px, 12, right - 12);
      line(px, py, cx, cy, color);
      ctx.fillStyle = color;
      ctx.fillRect(cx - 10, cy - 7, 20, 14);
      label(fillLabel(t), cx, cy, '#000', 'center');
      if (
        hover?.source === 'main' &&
        Math.abs((hover.px ?? x(hover.time)) - cx) <= 12 &&
        (Math.abs(hover.y - cy) <= 10 || Math.abs(hover.y - py) <= 5)
      )
        hits.push(t);
    }
    if (nearby.length) {
      text('fill-details', nearby.slice(0, 3).map((s) => s.slice(0, 180)).join('\n'));
      info.style.top = '76px';
      info.hidden = false;
    } else if (hits.length) {
      const shown = hits.slice(-4).reverse();
      text(
        'fill-details',
        shown.map(fillText).join('\n') + (hits.length > 4 ? '\n+' + (hits.length - 4) + ' nearby · zoom in' : ''),
      );
      info.style.top = hover.y > mainH / 2 ? '8px' : Math.round(mainH / 2) + 'px';
      info.hidden = false;
    }
    ctx.restore();
    if (end === last.time) {
      const color = live ? (last.close >= last.open ? C.up : C.down) : C.axis;
      line(0, y(last.close), right, y(last.close), color + '99', [2, 3]);
      ctx.fillStyle = color;
      ctx.fillRect(right, y(last.close) - 10, w - right, 20);
      label(num(last.close), right + (w - right) / 2, y(last.close), '#000000', 'center');
    }
    if (strip) paintDecisions(graph, right, x, y, selection);
    panes.forEach((name, i) =>
      paintPane(graph, name, mainH + strip + i * paneH, paneH, right, visible, account, center, x, step, current, focus),
    );
    line(right, 0, right, bottom);
    if (hover && focus >= start && focus < end + step) {
      const px = x(focus);
      line(px, 0, px, bottom, '#9eb3cc99', [3, 3]);
      const t = between(px, 46, right - 46);
      ctx.fillStyle = '#124683';
      ctx.fillRect(t - 45, bottom, 90, 23);
      label(date(focus) + ' ' + stamp(focus), t, bottom + 12, C.text, 'center');
      if (hover.y > 0 && hover.y < mainH) {
        line(0, hover.y, right, hover.y, '#9eb3cc99', [3, 3]);
        ctx.fillStyle = '#124683';
        ctx.fillRect(right, hover.y - 10, w - right, 20);
        label(num(low + ((mainH - 7 - hover.y) * (high - low)) / (mainH - 18)), right + 5, hover.y, C.text);
      }
    }
  }

  function selectDecision(top, start, stop, x) {
    el('decision-review').hidden = false;
    inView = decisions.filter((d) => d.time_ms >= start * 1000 && d.time_ms < stop * 1000);
    const lanes = {
      Cover: [top + 9, C.up], Scalp: [top + 27, C.net_be], Defense: [top + 45, C.mark],
      Review: [top + 63, C.entry], Hold: [top + 81, C.spot], Blocked: [top + 99, C.down],
    };
    let nearest = 13;
    let hoverTime;
    for (const d of inView) {
      const [y] = lanes[decisionKind(d)[0]];
      const px = x(d.time_ms / 1000);
      if (hover?.source === 'main' && Math.abs(hover.y - y) < 9) {
        const distance = Math.abs(hover.px - px);
        if (distance < nearest) {
          nearest = distance;
          selected = d.revision;
          hoverTime = d.time_ms / 1000;
        }
      }
    }
    let i = inView.findIndex((d) => d.revision === selected);
    if (i < 0) {
      selected = null;
      i = inView.length - 1;
    }
    const point = selected === null ? null : decisionPoint(inView[i]);
    return { lanes, i, point, hoverTime };
  }

  function paintDecisions({ ctx, label, line }, right, x, priceY, { lanes, i, point }) {
    for (const [name, [y, color]] of Object.entries(lanes)) {
      line(0, y - 9, right, y - 9);
      label(name, right + 5, y, color);
    }
    for (const d of inView) {
      const [y, color] = lanes[decisionKind(d)[0]];
      const px = x(d.time_ms / 1000);
      ctx.fillStyle = color;
      ctx.fillRect(px - 2, y - 5, 4, 10);
    }
    el('decision-prev').disabled = i <= 0;
    el('decision-next').disabled = i >= inView.length - 1;
    el('decision-last').disabled = selected === null;
    const d = inView[i];
    if (!d) {
      text('decision-detail', market.authenticated ? 'No recorded changes in view' : 'Account unavailable');
      return;
    }
    const kind = decisionKind(d)[0];
    const [y, color] = lanes[kind];
    if (point) {
      const px = x(d.time_ms / 1000);
      const py = priceY(point.price);
      line(px, py, px, y, color, [3, 3]);
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = '#000';
      ctx.stroke();
      const tag = kind + ' ' + num(point.price) + ' ' + point.source.split(' ').pop();
      const width = ctx.measureText(tag).width + 10;
      const left = between(px - width / 2, 0, right - width);
      const cy = py < 30 ? py + 18 : py - 18;
      ctx.fillStyle = color;
      ctx.fillRect(left, cy - 9, width, 18);
      label(tag, left + 5, cy, '#000');
    }
    ctx.strokeStyle = C.text;
    ctx.strokeRect(x(d.time_ms / 1000) - 4, y - 7, 8, 14);
    text('decision-detail', (i + 1) + '/' + inView.length + ' · ' + decisionText(d));
  }

  function reviewDecision(offset) {
    const i = selected === null ? inView.length - 1 : inView.findIndex((d) => d.revision === selected);
    selected = offset ? inView[i + offset]?.revision ?? null : null;
    hover = null;
    draw();
  }
  el('decision-prev').onclick = () => reviewDecision(-1);
  el('decision-next').onclick = () => reviewDecision(1);
  el('decision-last').onclick = () => reviewDecision(0);

  function paintPane(g, name, top, h, right, bars, account, center, x, step, current, focus) {
    const { ctx, label, line, series } = g;
    line(0, top, g.w, top);
    const kind = el('metric-kind').value;
    const z = el('z-kind').value;
    const comparison = name === 'comparison',
      portfolio = name === 'portfolio';
    const key = portfolio ? kind : name === 'z' ? z : 'basis';
    const rows = portfolio ? account : bars;
    const row = portfolio ? asOf(account, focus) : current;
    const color = portfolio ? C[key] : name === 'z' ? C.delta : C.perp;
    const n = row?.[key];
    let title;
    if (comparison) title = 'Spot ' + num(current?.spot) + '   Perp ' + num(current?.perp) + (right > 370 ? '   Paradex ' + num(current?.paradex) : '');
    else if (portfolio) title = el('metric-kind').selectedOptions[0].text + '    ' + num(n);
    else if (name === 'basis')
      title =
        'Basis   ' +
        num(n) +
        ' bp' +
        (finite(n) ? (n > 0 ? '  ·  Contango' : n < 0 ? '  ·  Backwardation' : '  ·  Flat') : '');
    else title = el('z-kind').selectedOptions[0].text + ' Z    ' + num(n) + 'σ';
    label(title, 10, top + 14, comparison ? C.spot : color);
    const values = comparison ? rows.flatMap((p) => [p.spot, p.perp, p.paradex]) : rows.map((p) => p[key]);
    if (!values.some(finite)) {
      label(
        portfolio
          ? 'No account samples in view'
          : name === 'z'
            ? 'Waiting for 30 consecutive samples'
            : 'No paired prices in view',
        10,
        top + 50,
      );
      return;
    }
    if (name === 'z') values.push(-2, 2);
    if (name === 'basis') values.push(0);
    const [lo, hi] = domain(values);
    const y = (v) => top + h - 6 - ((v - lo) / (hi - lo)) * (h - 30);
    label(num(hi), right + 6, top + 28);
    label(num(lo), right + 6, top + h - 10);
    if (comparison) {
      series(bars, 'spot', center, y, C.spot, step);
      series(bars, 'perp', center, y, C.perp, step);
      series(bars, 'paradex', center, y, C.paradex, step);
    } else if (name === 'z') {
      for (const v of [-2, 0, 2]) line(0, y(v), right, y(v), v === 0 ? '#555555' : '#404040', [3, 4]);
      const width = Math.max(1, range.dx * 0.65);
      for (const p of rows)
        if (finite(p[key])) {
          const v = p[key];
          ctx.fillStyle = Math.abs(v) >= 2 ? (v > 0 ? C.up : C.down) : v > 0 ? '#189457' : '#b93944';
          ctx.fillRect(
            center(p.time) - width / 2,
            Math.min(y(0), y(v)),
            width,
            Math.max(1, Math.abs(y(0) - y(v))),
          );
        }
    } else {
      if (lo <= 0 && hi >= 0) line(0, y(0), right, y(0), '#52647b', [4, 3]);
      series(rows, key, portfolio ? x : center, y, color, portfolio ? 75 : step);
    }
  }

  function historyNotice(gaps, focus) {
    const gap =
      gaps.find((g) => focus > g.from && focus < g.to) ??
      gaps.reduce((longest, g) => (!longest || g.to - g.from > longest.to - longest.from ? g : longest), null);
    if (!gap) return '';
    const reason =
      { restart: 'Observer restart', connection: 'Connection interrupted', missing: 'No snapshots' }[gap.reason] ||
      'Observation interrupted';
    const seconds = gap.to - gap.from;
    const duration = seconds >= 60 ? Math.floor(seconds / 60) + 'm ' + (seconds % 60) + 's' : seconds + 's';
    return reason + ' · ' + duration + ' between samples · resumed ' + stamp(gap.to) + ' TJ';
  }

  function paintHistory() {
    const now = market?.now;
    const metric = el('metric-kind').value;
    const focus = hover?.time ?? now;
    const end = hover?.source === 'main' && focus < now - span ? focus : now;
    const start = end - span;
    const points = history.filter((p) => p.time >= start && p.time <= end);
    const gaps = points.filter((p) => p.gap && p.gap.to > start && p.gap.from < end).map((p) => p.gap);
    const notice = historyNotice(gaps, focus);
    text('history-gaps', notice);
    el('history-gaps').hidden = !notice;
    const selected = (failed || offline) && !hover ? null : asOf(points, focus);
    const band = market?.delta_band;
    text('history-clock', failed || offline ? 'Chart stale' : finite(focus) ? stamp(focus) + ' TJ' : '—');
    if (finite(band)) text('band-toggle', 'Defensive band ±' + band);
    for (const [id, key] of [
      ['equity-chart', metric],
      ['delta-chart', 'delta'],
    ]) {
      const g = surface(el(id));
      const { ctx, w, h, label, line, series } = g;
      const v = selected?.[key];
      text(
        id === 'delta-chart' ? 'delta-value' : 'history-value',
        !finite(v) ? '—' : key === 'delta' ? num(v, 5) : key === 'margin' ? num(v) + '%' : money(v),
      );
      const values = points.map((p) => p[key]);
      if (!values.some(finite)) {
        label('No recorded samples in this window', 12, h / 2);
        continue;
      }
      const showBand = key === 'delta' && layers.has('band') && finite(band);
      if (showBand) values.push(-band, band);
      const [lo, hi] = domain(values, 0.12);
      const x = (t) => 12 + ((t - start) / span) * (w - 25);
      const y = (n) => h - 19 - ((n - lo) / (hi - lo)) * (h - 25);
      const color = C[key];
      if (showBand) paintBand(g, y, 12, w - 13, band);
      for (const j of [0, 0.5, 1]) {
        const t = start + j * span;
        line(x(t), 5, x(t), h - 16);
        label(
          span > 86400 ? date(t) + ' ' + stamp(t) : stamp(t),
          x(t),
          h - 7,
          C.axis,
          j === 0 ? 'left' : j === 0.5 ? 'center' : 'right',
        );
      }
      for (const gap of gaps) {
        const left = x(Math.max(start, gap.from));
        ctx.fillStyle = C.spot + '16';
        ctx.fillRect(left, 5, Math.max(1, x(gap.to) - left), h - 21);
      }
      series(points, key, x, y, color, 75);
      if (hover && focus >= start && focus <= end) line(x(focus), 4, x(focus), h - 16, C.axis, [3, 3]);
      if (finite(v)) {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x(selected.time), y(v), 3.3, 0, Math.PI * 2);
        ctx.fill();
      }
      const high = Math.max(...points.map((p) => (finite(p[key]) ? p[key] : -Infinity)));
      label(num(high, key === 'delta' ? 4 : 2), 13, 9, C.axis);
    }
  }

  function zoom(multiplier) {
    count = between(Math.round(count * multiplier), 15, 3000);
    hover = null;
    draw();
  }
  function pan(steps) {
    if (!range) return;
    const target = range.end + steps * range.step;
    anchor = target >= range.last ? null : target;
    hover = null;
    draw();
  }
  function reset() {
    anchor = null;
    hover = null;
    draw();
  }
  el('zoom-in').onclick = () => zoom(0.75);
  el('zoom-out').onclick = () => zoom(1.33);
  el('follow').onclick = reset;
  el('expand-chart').onclick = () => {
    const wide = el('market').classList.toggle('wide');
    el('expand-chart').setAttribute('aria-pressed', String(wide));
    text('expand-chart', wide ? 'Restore' : 'Expand');
  };
  for (const button of document.querySelectorAll('[data-layer],[data-tf],[data-window]')) {
    button.onclick = () => {
      const d = button.dataset;
      if (d.tf && tf !== Number(d.tf)) {
        tf = Number(d.tf);
        anchor = null;
        hover = null;
        load();
      } else if (d.layer) {
        if (!layers.delete(d.layer)) layers.add(d.layer);
      } else if (d.window) span = Number(d.window);
      controls();
      draw();
    };
  }
  el('metric-kind').onchange = () => {
    controls();
    draw();
  };
  el('z-kind').onchange = () => {
    layers.add('z');
    controls();
    draw();
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    zoom(e.deltaY > 0 ? 1.18 : 0.85);
  };
  canvas.ondblclick = reset;
  canvas.onkeydown = (e) => {
    const action = {
      ArrowLeft: () => pan(-5),
      ArrowRight: () => pan(5),
      End: reset,
      '+': () => zoom(0.75),
      '-': () => zoom(1.33),
    }[e.key];
    if (action) {
      e.preventDefault();
      action();
    }
  };
  canvas.onpointerdown = (e) => {
    if (!range) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, end: range.end };
  };
  canvas.onpointermove = (e) => {
    if (!range) return;
    const r = canvas.getBoundingClientRect();
    const px = e.clientX - r.left;
    if (drag) {
      const t = drag.end - Math.round((e.clientX - drag.x) / range.dx) * range.step;
      anchor = t >= range.last ? null : t;
      hover = null;
    } else {
      const time = range.start + ((px - 7) / range.dx) * range.step;
      hover =
        px <= range.right && time <= market.now + (12 * range.step) / range.dx
          ? { time: Math.min(time, market.now), px, y: e.clientY - r.top, source: 'main' }
          : null;
    }
    draw();
  };
  canvas.onpointerup = (e) => {
    const tap = e.pointerType === 'touch' && drag && Math.abs(e.clientX - drag.x) < 5;
    drag = null;
    if (tap) canvas.onpointermove(e);
  };
  canvas.onpointercancel = () => {
    drag = null;
  };
  for (const id of ['market-canvas', 'delta-chart', 'equity-chart']) {
    el(id).onpointerleave = (e) => {
      if (id === 'market-canvas' && e.pointerType === 'touch') return;
      hover = null;
      draw();
    };
    if (id !== 'market-canvas')
      el(id).onpointermove = (e) => {
        if (!market) return;
        const r = el(id).getBoundingClientRect();
        const fraction = between((e.clientX - r.left - 12) / (r.width - 25), 0, 1);
        hover = { source: 'account', time: market.now - (1 - fraction) * span };
        draw();
      };
  }
  const resize = new ResizeObserver(draw);
  resize.observe(el('market'));
  resize.observe(el('risk-rail'));
  window.addEventListener('resize', draw);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) load();
  });

  globalThis.hedgeCharts = {
    update(next, error) {
      if (state && next && state.instance_id !== next.instance_id) {
        market = null;
        history = [];
        anchor = null;
        hover = null;
        load();
      }
      state = next;
      offline = !!error;
      paintTotals();
      draw();
    },
  };
  function paintTotals() {
    const fresh = !offline && state?.connection.account === 'live';
    const summary = fresh ? state.summary : {};
    const greeks = fresh ? state.greeks : {};
    const hedge = fresh ? state.hedge : {};
    text('desk-equity', money(summary.equity));
    text('desk-pnl', money(summary.unrealized_pnl));
    el('desk-pnl').style.color = !finite(summary.unrealized_pnl)
      ? C.axis
      : summary.unrealized_pnl >= 0
        ? C.up
        : C.down;
    text('desk-delta', num(greeks.delta, 4));
    text('desk-gamma', money(greeks.cash_gamma));
    text(
      'desk-margin',
      finite(summary.margin_utilization_pct) ? num(summary.margin_utilization_pct, 1) + '%' : '—',
    );
    text('desk-inventory', num(hedge.inventory, 4));
    const lots = hedge.short_ownership;
    const size = finite(hedge.inventory) ? Math.max(0, -hedge.inventory) : null;
    const cap = market?.short_threshold;
    text('short-total', finite(size) ? num(size, 4) + (finite(cap) ? ' / ' + num(cap) : '') + ' BTC' : '—');
    el('capacity-used').style.width =
      finite(size) && finite(cap) ? between((100 * size) / cap, 0, 100) + '%' : '0';
    el('capacity-used').style.background = finite(cap) && size >= cap ? C.spot : C.up;
    text(
      'short-parts',
      lots
        ? 'Manual ' +
            num(lots.manual_btc, 3) +
            ' · Bot ' +
            num(lots.bot_btc, 3) +
            ' · Unknown ' +
            num(lots.unknown_btc, 3)
        : 'Waiting for reconciliation',
    );
  }
  controls();
  draw();
  load();
})();
