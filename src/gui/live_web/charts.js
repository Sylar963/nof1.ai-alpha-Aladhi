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
    mark: '#ff85dc',
    entry: '#ffec65',
    equity: '#32eb82',
    delta: '#54dbff',
    hedge: '#75aaff',
    margin: '#ffab27',
  };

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
      .slice(-2400);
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
      if (desk && fill.origin === 'bot') {
        rows.delete(fill.id);
        continue;
      }
      rows.set(fill.id, { ...fill, origin: desk ? live.origin : fill.origin, fee: fill.fee ?? live?.fee });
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

  if (typeof document === 'undefined') {
    if (typeof module !== 'undefined')
      module.exports = {
        visibleFills,
        fillLabel,
        fillText,
        historyNotice,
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
    try {
      localStorage.setItem(
        'hedge.layout.v1',
        JSON.stringify({ tf, span, layers: [...layers], z: el('z-kind').value, metric: el('metric-kind').value }),
      );
    } catch {
      /* persistence is optional */
    }
  }

  let state = null,
    market = null,
    history = [],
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
  function draw() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      paintMarket();
      paintHistory();
    });
  }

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
      if (market?.instance_id !== data.instance_id || !data.authenticated) history = [];
      history = mergeHistory(history, data.history, data.now);
      const next = mergeMarket(market, data);
      if (!next) {
        fullAt = -Infinity;
        return;
      }
      if (!data.tail) fullAt = started;
      market = next;
      failed = false;
      paintTotals();
    } catch {
      if (seq === generation) failed = true;
    } finally {
      clearTimeout(timeout);
      if (seq === generation) {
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
    const bars = market?.timeframe === tf ? market.bars : [];
    const panes = ['z', 'basis', 'comparison', 'portfolio'].filter(enabled);
    const paneH = 94;
    const mainH = between(Math.round(window.innerHeight * 0.41), 315, 620);
    const height = mainH + paneH * panes.length + 28;
    const graph = surface(canvas, height);
    const { ctx, w, label, line, series } = graph;
    const right = w - (w < 520 ? 68 : 84);
    const bottom = height - 26;
    const last = bars.at(-1);
    const live = market?.[market?.source + '_live'] && !failed;
    const source = market?.source === 'perp' ? 'Perpetual' : 'Spot';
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
    for (const k of ['spot', 'perp']) if (enabled(k)) for (const b of visible) priceValues.push(b[k]);
    for (const k of ['mark', 'entry', 'index']) if (enabled(k)) for (const p of account) priceValues.push(p[k]);
    if (enabled('sigma')) for (const bar of visible) priceValues.push(bar.upper, bar.lower);
    const ranges = enabled('spotRange') ? market.spot_ranges : market.ranges;
    const latest = ranges.filter((r) => r.start < end + step).at(-1);
    if (enabled('fit') && latest) {
      for (const [name, v] of Object.entries(latest.levels)) {
        if (enabled(name.startsWith('OR') ? 'or' : 'targets')) priceValues.push(v);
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
    const focus = hover?.time ?? Math.min(market.now, end + step - 1);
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
    for (const key of ['spot', 'perp']) if (enabled(key)) series(visible, key, center, y, C[key], step);
    for (const key of ['index', 'mark', 'entry']) if (enabled(key)) series(account, key, x, y, C[key], 75);
    const placed = [];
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
    if (hits.length) {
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
    panes.forEach((name, i) =>
      paintPane(graph, name, mainH + i * paneH, paneH, right, visible, account, center, x, step, current, focus),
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
    if (comparison) title = 'Spot ' + num(current?.spot) + '    Perp ' + num(current?.perp);
    else if (portfolio) title = el('metric-kind').selectedOptions[0].text + '    ' + num(n);
    else if (name === 'basis')
      title =
        'Basis   ' +
        num(n) +
        ' bp' +
        (finite(n) ? (n > 0 ? '  ·  Contango' : n < 0 ? '  ·  Backwardation' : '  ·  Flat') : '');
    else title = el('z-kind').selectedOptions[0].text + ' Z    ' + num(n) + 'σ';
    label(title, 10, top + 14, comparison ? C.spot : color);
    const values = comparison ? rows.flatMap((p) => [p.spot, p.perp]) : rows.map((p) => p[key]);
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
    count = between(Math.round(count * multiplier), 15, 2400);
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
