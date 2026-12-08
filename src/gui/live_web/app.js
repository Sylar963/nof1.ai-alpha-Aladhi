'use strict';

const UNAVAILABLE = 'Unavailable';
const POLL_INTERVAL_MS = 1000;
const REQUEST_TIMEOUT_MS = 4000;
const COMMAND_LOOKUP_ATTEMPTS = 3;
const COMMAND_HISTORY_LIMIT = 8;
const MAX_REVISION = 18446744073709551615n;
const numberFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 6 });
const moneyFormat = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' });
const percentFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 });
const listVersions = new WeakMap();

const feedBadges = {
  connecting: ['Connecting', 'amber'],
  live: ['Live', 'green'],
  stale: ['Stale', 'amber'],
  disconnected: ['Disconnected', 'red'],
  error: ['Error', 'red'],
};
const greekBadges = {
  ready: ['Ready', 'green'], partial: ['Partial', 'amber'], unavailable: [UNAVAILABLE, 'neutral'],
};
const hedgeBadges = {
  flat: ['Flat', 'neutral'],
  awaiting_sync: ['Awaiting sync', 'amber'],
  observing: ['Observing', 'amber'],
  candidate: ['Candidate', 'green'],
  blocked: ['Blocked', 'red'],
};
const shadowBadges = {
  awaiting_episode: ['Awaiting short episode', 'neutral'],
  blocked: ['Blocked', 'red'],
  awaiting_loss: ['Awaiting observed loss', 'amber'],
  below_target: ['Below recovery target', 'amber'],
  awaiting_fresh_crossing: ['Awaiting fresh crossing', 'amber'],
  proposed: ['Clip proposed', 'green'],
  already_proposed: ['Clip already proposed', 'neutral'],
};
const shadowExecutionBlockers = [
  'Fill history is uncertified.',
  'Operator execution limits are unverified.',
  'Post-trade margin is unverified.',
];
const historyBadges = {
  awaiting_flat: ['Awaiting flat', 'amber'],
  flat: ['Flat', 'neutral'],
  pending_reconciliation: ['Pending reconciliation', 'amber'],
  mark_unavailable: ['Mark unavailable', 'amber'],
  observing: ['Observing', 'neutral'],
  incomplete: ['Incomplete', 'amber'],
};
const journalBadges = {
  starting: ['Starting', 'amber'],
  durable: ['Durable', 'green'],
  error: ['Error', 'red'],
  demo: ['Demo', 'neutral'],
};
const readinessBadges = {
  pass: ['Pass', 'green'], waiting: ['Waiting', 'amber'], blocked: ['Blocked', 'red'],
};
const commandBadges = {
  sending: ['Submitting', 'amber'], checking: ['Checking status', 'amber'],
  queued: ['Queued', 'amber'], running: ['Running', 'amber'],
  done: ['Done', 'green'], filled: ['Filled', 'green'], reconciled: ['Reconciled', 'green'],
  not_sent: ['Not sent', 'amber'], not_filled: ['Not filled', 'amber'],
  cancelled_no_fill: ['Cancelled · No fill', 'amber'],
  partially_filled: ['Partially filled', 'amber'], unknown: ['Uncertain', 'amber'],
  rejected: ['Rejected', 'red'], failed: ['Failed', 'red'], unsupported: ['Unsupported', 'red'],
};
const commandSections = new Set(['account-feed', 'positions-title', 'greeks-title', 'activity-title', 'hedge-title']);
const greekSources = {
  linear_perpetual: 'Linear perpetual',
  venue_and_calculated_forward_black76: 'Venue + Black ’76',
  venue: 'Venue',
  portfolio_with_calculated_forward_black76: 'Portfolio + Black ’76',
  portfolio: 'Portfolio',
  unavailable: UNAVAILABLE,
};

function hasNumber(value) {
  return Number.isFinite(value);
}

function formatNumber(value, kind = 'number') {
  if (!hasNumber(value)) return UNAVAILABLE;
  const normalized = value === 0 ? 0 : value;
  const magnitude = Math.abs(normalized);
  if (kind === 'percent') return `${percentFormat.format(normalized)}%`;
  if (kind === 'money') {
    if (magnitude > 0 && magnitude < 0.01) {
      const sign = normalized < 0 ? '−' : '';
      return `${sign}$${magnitude.toExponential(3)}`;
    }
    return moneyFormat.format(normalized);
  }
  const number = magnitude > 0 && magnitude < 0.0001 ? normalized.toExponential(3) : numberFormat.format(normalized);
  return kind === 'bps' ? `${number} bps` : number;
}

function formatAge(value) {
  if (!hasNumber(value) || value < 0) return UNAVAILABLE;
  if (value < 1000) return `${numberFormat.format(value)} ms`;
  const seconds = value / 1000;
  return seconds < 60 ? `${seconds.toFixed(1)} s` : `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
}

function textValue(value) {
  return typeof value === 'string' && value.trim() !== '' ? value : '';
}

function greekSource(value) {
  return Object.hasOwn(greekSources, value) ? greekSources[value] : textValue(value);
}

function setText(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

function setOptionalText(element, text) {
  element.hidden = !text;
  setText(element, text);
}

function setValue(element, value, kind, signed = false) {
  setText(element, formatNumber(value, kind));
  element.classList.toggle('unavailable', !hasNumber(value));
  element.classList.toggle('positive', signed && hasNumber(value) && value > 0);
  element.classList.toggle('negative', signed && hasNumber(value) && value < 0);
}

function setBadge(element, badge) {
  element.hidden = !badge;
  if (badge) {
    setText(element, badge[0]);
    element.dataset.tone = badge[1];
  }
}

function badgeFor(badges, status) {
  return Object.hasOwn(badges, status) ? badges[status] : [UNAVAILABLE, 'neutral'];
}

function freshnessBadge(feed, hasData) {
  if (feed === 'live') return null;
  if (feed === 'stale' || hasData) return feedBadges.stale;
  return [UNAVAILABLE, 'neutral'];
}

function episodeValuationBadge(hedge, transportError) {
  if (hedge?.valuation_fresh === true) return transportError ? feedBadges.stale : ['Fresh', 'green'];
  if (hedge?.valuation_fresh === false && hedge.history_status !== 'flat') return ['Waiting', 'amber'];
  return [UNAVAILABLE, 'neutral'];
}

function feedAfterFailure(hasSnapshot) {
  return hasSnapshot ? 'stale' : 'disconnected';
}

function hasValidControlState(snapshot) {
  const control = snapshot.control;
  if (snapshot.automatic_orders_enabled !== false || !textValue(control?.token) ||
      typeof control.cover_available !== 'boolean' ||
      (control.reason !== null && typeof control.reason !== 'string')) return false;

  if (snapshot.mode === 'read_only') return snapshot.orders_enabled === false && control.cover_available === false;
  return snapshot.mode === 'manual_testnet' && snapshot.demo !== true && snapshot.orders_enabled === true;
}

function parseSnapshot(body) {
  // The parse context preserves server revision integers larger than Number can represent.
  const snapshot = JSON.parse(body, (key, value, context) => {
    if (key !== 'revision' || !Number.isInteger(value) || value < 0) return value;
    if (Number.isSafeInteger(value)) return BigInt(value);
    return /^\d+$/.test(context?.source ?? '') ? BigInt(context.source) : value;
  });
  if (!snapshot || snapshot.schema_version !== 1 || !hasValidControlState(snapshot) ||
      !textValue(snapshot.instance_id) || typeof snapshot.revision !== 'bigint' || snapshot.revision > MAX_REVISION) {
    throw new Error('The dashboard received an unsupported snapshot.');
  }
  if (!snapshot.connection || !snapshot.summary || !snapshot.greeks || !snapshot.hedge ||
      !Array.isArray(snapshot.positions) || !Array.isArray(snapshot.activity) || !Array.isArray(snapshot.readiness)) {
    throw new Error('The dashboard received an incomplete snapshot.');
  }
  return snapshot;
}

function acceptsSnapshot(latest, incoming) {
  return latest === null || incoming.instance_id !== latest.instance_id || incoming.revision >= latest.revision;
}

function makeNode(parent, tag, className = '', content = '') {
  const element = parent.ownerDocument.createElement(tag);
  element.className = className;
  setText(element, content);
  parent.append(element);
  return element;
}

async function readCommandResult(path, id, options) {
  try {
    const response = await fetch(path, {
      ...options,
      cache: 'no-store',
      redirect: 'error',
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    const result = await response.json();
    if (result?.id === id && textValue(result.status) && typeof result.message === 'string' &&
        typeof result.is_order === 'boolean' && (result.section === null || typeof result.section === 'string')) return result;
  } catch {
    // A lost response does not tell us whether the server accepted the command.
  }
  return null;
}

async function runCommand(command, id, token, onProgress, wait = () => new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS))) {
  const path = '/api/live/commands';
  const headers = { 'X-Control-Token': token };
  let result = await readCommandResult(path, id, {
    method: 'POST',
    headers: { ...headers, 'Content-Type': 'application/json' },
    body: JSON.stringify({ command, request_id: id }),
  });
  let failedLookups = 0;
  while (!result || result.status === 'queued' || result.status === 'running') {
    onProgress(result ?? { status: 'checking', message: 'Looking up the original request.' });
    await wait();
    result = await readCommandResult(`${path}/${encodeURIComponent(id)}`, id, { headers });
    if (result) failedLookups = 0;
    else if (++failedLookups === COMMAND_LOOKUP_ATTEMPTS) {
      return { status: 'unknown', message: 'The dashboard could not verify the command outcome.' };
    }
  }
  return result;
}

function startCommandDesk(doc) {
  const byId = (id) => doc.getElementById(id);
  const form = byId('command-form');
  const input = byId('command-input');
  const run = byId('command-run');
  const examples = byId('command-examples');
  const history = byId('command-history-list');
  const resultStatus = byId('command-result-status');
  const resultMessage = byId('command-result-message');
  const canCreateId = typeof globalThis.crypto?.randomUUID === 'function';
  let control = null;
  let busy = false;

  function updateInputs() {
    run.disabled = busy || !control || !canCreateId || !textValue(input.value);
    if (input.readOnly !== busy) input.readOnly = busy;
    for (const chip of examples.querySelectorAll('button')) {
      chip.disabled = busy || (chip.id === 'cover-example' && control?.cover_available !== true);
    }
  }

  function showProgress(result) {
    setBadge(resultStatus, badgeFor(commandBadges, result.status));
    setOptionalText(resultMessage, result.message);
  }

  function showOutcome(command, result) {
    const message = result.status === 'unknown' ? `${result.message} Check the venue before retrying.` : result.message;
    showProgress({ ...result, message });
    const row = doc.createElement('li');
    setBadge(makeNode(row, 'span', 'badge'), badgeFor(commandBadges, result.status));
    makeNode(row, 'strong', '', command);
    makeNode(row, 'p', '', message);
    history.prepend(row);
    if (history.children.length > COMMAND_HISTORY_LIMIT) history.lastElementChild.remove();
    byId('command-history').hidden = false;
    if (result.status === 'done' && result.is_order === false && commandSections.has(result.section)) {
      const section = byId(result.section);
      section.scrollIntoView({ block: 'start' });
      section.focus({ preventScroll: true });
    }
  }

  input.addEventListener('input', updateInputs);
  examples.addEventListener('click', (event) => {
    const command = event.target.dataset?.command;
    if (!command || event.target.disabled) return;
    input.value = command;
    input.focus();
    updateInputs();
  });
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const command = textValue(input.value);
    if (run.disabled || !command) return;
    const id = globalThis.crypto.randomUUID();
    const token = control.token;
    busy = true;
    input.value = '';
    updateInputs();
    showProgress({ status: 'sending', message: 'Submitting command.' });
    try {
      showOutcome(command, await runCommand(command, id, token, showProgress));
    } finally {
      busy = false;
      updateInputs();
    }
  });

  return function updateCommandDesk(snapshot, transportError = '') {
    control = transportError ? null : snapshot?.control ?? null;
    const manual = !transportError && snapshot?.mode === 'manual_testnet';
    const mode = snapshot?.demo === true ? 'Thalex testnet · Demo · Read only' :
      manual ? 'Manual testnet control · Auto off' : 'Thalex testnet · Read only';
    setText(byId('dashboard-mode'), mode);
    const coverAvailable = control?.cover_available === true;
    setBadge(byId('cover-availability'), coverAvailable ? ['Cover available', 'green'] : ['Cover unavailable', 'neutral']);
    const reason = !canCreateId ? 'This browser cannot generate command request IDs.' :
      transportError ? 'Waiting for a fresh dashboard connection.' : textValue(control?.reason);
    setOptionalText(byId('cover-reason'), reason);
    updateInputs();
  };
}

function numberCell(row, fields) {
  const cell = makeNode(row, 'td', 'numeric');
  for (const [value, kind, signed, label] of fields) {
    const item = makeNode(cell, 'span', 'cell-line');
    setValue(item, value, kind, signed);
    if (label) item.setAttribute('aria-label', `${label}: ${item.textContent}`);
  }
  return cell;
}

function positionRow(fragment, position) {
  const row = makeNode(fragment, 'tr', position.stale === true ? 'stale-row' : '');
  const instrument = makeNode(row, 'th', 'instrument');
  instrument.scope = 'row';
  makeNode(instrument, 'span', 'cell-line', textValue(position.instrument) || UNAVAILABLE);
  const metadata = [position.underlying, position.kind].map(textValue).filter(Boolean);
  if (position.stale === true) metadata.push('Stale');
  if (metadata.length) makeNode(instrument, 'span', 'cell-line cell-detail', metadata.join(' · '));

  numberCell(row, [[position.quantity]]);
  numberCell(row, [[position.average_price, 'number', false, 'Average price'], [position.mark_price, 'number', false, 'Mark price']]);
  numberCell(row, [[position.realized_pnl, 'money', true, 'Realized P&L'], [position.unrealized_pnl, 'money', true, 'Open P&L']]);
  numberCell(row, [[position.delta, 'number', false, 'Delta'], [position.gamma, 'number', false, 'Gamma']]);
  numberCell(row, [[position.vega, 'number', false, 'Vega'], [position.theta, 'number', false, 'Theta']]);
  numberCell(row, [[position.cash_delta, 'money', false, 'Cash delta'], [position.cash_gamma, 'money', false, 'Cash gamma']]);
  makeNode(row, 'td', 'source-cell greek-source-cell', greekSource(position.greek_source) || UNAVAILABLE);
}

function tradeRow(fragment, trade) {
  const row = makeNode(fragment, 'tr');
  const timeCell = makeNode(row, 'td', 'time-cell');
  const date = hasNumber(trade.time_ms) ? new Date(trade.time_ms) : null;
  if (date && hasNumber(date.getTime())) {
    const iso = date.toISOString();
    const time = makeNode(timeCell, 'time', '', iso.split('T')[1].slice(0, -1));
    time.dateTime = iso;
    time.title = iso;
  } else {
    makeNode(timeCell, 'span', 'unavailable', UNAVAILABLE);
  }
  makeNode(row, 'td', 'instrument', textValue(trade.instrument) || UNAVAILABLE);
  const side = textValue(trade.side);
  const tone = side.toLowerCase() === 'buy' ? ' positive' : side.toLowerCase() === 'sell' ? ' negative' : '';
  makeNode(row, 'td', `side-cell${tone}`, side || UNAVAILABLE);
  numberCell(row, [[trade.quantity]]);
  numberCell(row, [[trade.price]]);
  numberCell(row, [[trade.fee]]);
  makeNode(row, 'td', 'source-cell', textValue(trade.origin) || UNAVAILABLE);
  makeNode(row, 'td', 'source-cell', textValue(trade.source) || UNAVAILABLE);
}

function paintTable(element, rows, drawRow, emptyMessage) {
  const signature = rows.length ? JSON.stringify(rows) : emptyMessage;
  if (listVersions.get(element) === signature) return;
  const fragment = element.ownerDocument.createDocumentFragment();
  for (const row of rows) drawRow(fragment, row);
  if (!rows.length) {
    const row = makeNode(fragment, 'tr');
    makeNode(row, 'td', 'empty-row', emptyMessage).colSpan = 8;
  }
  element.replaceChildren(fragment);
  listVersions.set(element, signature);
}

function paintReadiness(element, checks) {
  const signature = JSON.stringify(checks);
  if (listVersions.get(element) === signature) return;
  const fragment = element.ownerDocument.createDocumentFragment();
  for (const check of checks) {
    const item = makeNode(fragment, 'li', 'readiness-item');
    const line = makeNode(item, 'div', 'readiness-line');
    makeNode(line, 'strong', '', textValue(check.label) || UNAVAILABLE);
    setBadge(makeNode(line, 'span', 'badge'), badgeFor(readinessBadges, check.status));
    const detail = textValue(check.detail);
    if (detail) makeNode(item, 'p', 'readiness-detail', detail);
  }
  if (!checks.length) makeNode(fragment, 'li', 'readiness-empty', 'Readiness checks unavailable');
  element.replaceChildren(fragment);
  listVersions.set(element, signature);
}

function shadowBadge(badges, status) {
  if (Object.hasOwn(badges, status)) return badges[status];
  const label = textValue(status).replaceAll('_', ' ').trim();
  return [label.charAt(0).toUpperCase() + label.slice(1) || UNAVAILABLE, 'neutral'];
}

function paintShadowReasons(element, reasons) {
  const items = Array.isArray(reasons) ? reasons.map(textValue).filter(Boolean) : [];
  element.hidden = items.length === 0;
  const signature = JSON.stringify(items);
  if (listVersions.get(element) === signature) return;
  const fragment = element.ownerDocument.createDocumentFragment();
  for (const reason of items) makeNode(fragment, 'li', '', reason);
  element.replaceChildren(fragment);
  listVersions.set(element, signature);
}

function paintShadowExit(doc, snapshot, transportFailed = false) {
  const byId = (field) => doc.getElementById(`shadow-${field}`);
  const value = (field, input, kind, signed) => setValue(byId(field), input, kind, signed);
  const hedge = snapshot?.hedge;
  const shadow = hedge?.shadow_exit;
  const stale = shadow && (transportFailed || shadow.stale !== false ||
    snapshot.connection?.account !== 'live' || snapshot.connection?.activity !== 'live' ||
    hedge.journal_status === 'error' || hedge.journal_status === 'starting');
  const evidence = stale ? null : shadow;
  const clip = evidence?.clip;
  const close = evidence?.whole_close;
  const margin = evidence?.margin;
  setBadge(byId('status'), stale ? feedBadges.stale : shadowBadge(shadowBadges, evidence?.status));
  value('net-pnl', evidence?.net_pnl, 'money', true);
  value('liquidation-pnl', evidence?.net_liquidation_pnl, 'money', true);
  value('recovery-target', evidence?.recovery_target, 'money');
  value('provisional-recovery', evidence?.provisional_recovery, 'money');

  const reasons = stale ? ['Waiting for fresh advisor data.'] : evidence ? evidence.reasons : ['Waiting for advisor data.'];
  paintShadowReasons(byId('reasons'), reasons);
  const blockerList = byId('blocker-list');
  const blockers = evidence?.execution_blockers;
  paintShadowReasons(blockerList, Array.isArray(blockers) && blockers.length >= shadowExecutionBlockers.length &&
    blockers.every(textValue) ? blockers : shadowExecutionBlockers);
  byId('blockers').hidden = blockerList.hidden;

  const candidate = evidence?.proposal;
  const proposal = evidence?.shadow_only === true && evidence.orders_enabled === false && evidence.basis === 'observed_only' &&
    (evidence.status === 'proposed' || evidence.status === 'already_proposed') && candidate?.reduce_only === true &&
    textValue(candidate.side).toLowerCase() === 'buy' && hasNumber(candidate.quantity) && candidate.quantity > 0 &&
    candidate.quantity === evidence.clip_quantity ? candidate : null;
  byId('proposal').hidden = !proposal;
  const order = proposal ? `Buy ${formatNumber(proposal.quantity)} BTC · Market · Reduce only` : '';
  setText(byId('proposal-order'), order);
  setOptionalText(byId('proposal-reason'), textValue(proposal?.reason));

  value('clip-quantity', evidence?.clip_quantity);
  value('clip-pnl', clip?.incremental_pnl, 'money', true);
  byId('clip-note').hidden = !hasNumber(clip?.incremental_pnl);
  value('clip-remaining', clip?.remaining_inventory);
  value('clip-delta', clip?.post_net_delta, 'number', true);
  value('clip-cost', clip?.buy_cost, 'money');
  value('clip-fee', clip?.fee, 'money');
  value('clip-price', clip?.average_price, 'money');
  value('clip-impact', clip?.impact_bps, 'bps');
  value('funding', evidence?.funding, 'money', true);
  setOptionalText(byId('funding-source'), textValue(evidence?.funding_source));
  value('fee-rate', evidence?.fee_rate_bps, 'bps');
  setOptionalText(byId('fee-source'), textValue(evidence?.fee_source));
  value('realised-funding', evidence?.realised_funding, 'money', true);
  value('unrealised-funding', evidence?.unrealised_funding, 'money', true);
  value('session-fees', evidence?.session_fees, 'money');
  value('entry-price', evidence?.average_entry_price, 'money');
  value('close-quantity', close?.quantity ?? evidence?.whole_quantity);
  value('close-cost', close?.buy_cost, 'money');
  value('close-fee', close?.fee, 'money');
  value('close-price', close?.average_price, 'money');
  value('close-impact', close?.impact_bps, 'bps');

  setBadge(byId('margin-status'), shadowBadge(readinessBadges, margin?.status));
  value('margin-equity', margin?.equity, 'money');
  value('margin-required', margin?.required, 'money');
  value('margin-available', margin?.available, 'money');
  value('post-equity', margin?.post_equity, 'money');
  value('post-required', margin?.post_required, 'money');
  value('post-available', margin?.post_available, 'money');
}

function startDashboard(doc) {
  const byId = (id) => doc.getElementById(id);
  const value = (id, input, kind, signed) => setValue(byId(id), input, kind, signed);
  const badge = (id, data) => setBadge(byId(id), data);
  const optional = (id, text) => setOptionalText(byId(id), text);
  const updateCommandDesk = startCommandDesk(doc);
  let latest = null;

  function paintHealth(snapshot, transportError = '') {
    updateCommandDesk(snapshot, transportError);
    const connection = snapshot?.connection;
    const accountFeed = transportError ? feedAfterFailure(Boolean(snapshot)) : connection?.account;
    const activityFeed = transportError ? feedAfterFailure(Boolean(snapshot)) : connection?.activity;
    badge('account-feed', badgeFor(feedBadges, accountFeed));
    badge('activity-feed', badgeFor(feedBadges, activityFeed));

    const accountAge = transportError ? UNAVAILABLE : formatAge(connection?.account_age_ms);
    setText(byId('account-age'), accountAge);
    byId('account-age').classList.toggle('unavailable', accountAge === UNAVAILABLE);
    optional('connection-note', transportError || textValue(connection?.last_error));

    const summary = snapshot?.summary;
    const greeks = snapshot?.greeks;
    const hedge = snapshot?.hedge;
    badge('summary-state', freshnessBadge(accountFeed, summary && Object.values(summary).some(hasNumber)));
    const greeksFreshness = freshnessBadge(accountFeed, greeks && Object.values(greeks).some(hasNumber));
    badge('greeks-freshness', greeksFreshness === feedBadges.stale ? greeksFreshness : null);
    badge('positions-state', freshnessBadge(accountFeed, snapshot?.positions.length > 0));
    badge('activity-state', freshnessBadge(activityFeed, snapshot?.activity.length > 0));
    const hasHedgeData = hedge && (hasNumber(hedge.inventory) || hasNumber(hedge.worst_pnl) || hedge.last_episode || hedge.candidate);
    const hedgeFreshness = freshnessBadge(accountFeed, hasHedgeData);
    badge('hedge-freshness', hedgeFreshness === feedBadges.stale ? hedgeFreshness : null);
    badge('hedge-valuation', episodeValuationBadge(hedge, transportError));
    paintShadowExit(doc, snapshot, Boolean(transportError));
    badge('readiness-freshness', transportError ? freshnessBadge(accountFeed, snapshot?.readiness.length > 0) : null);
  }

  function paintSnapshot(snapshot) {
    const { summary, greeks, positions, activity, hedge, connection, readiness } = snapshot;
    paintHealth(snapshot);
    byId('demo-banner').hidden = snapshot.demo !== true;
    optional('account-label', textValue(snapshot.account_label));
    value('equity', summary.equity, 'money');
    value('unrealized-pnl', summary.unrealized_pnl, 'money', true);
    value('realized-pnl', summary.realized_pnl, 'money', true);
    value('margin-utilization', summary.margin_utilization_pct, 'percent');
    value('margin-equity', summary.margin_equity, 'money');
    value('available-margin', summary.available_margin, 'money');
    value('required-margin', summary.required_margin, 'money');
    value('fees', summary.fees, 'money');
    value('funding', summary.funding, 'money');

    badge('greeks-state', badgeFor(greekBadges, greeks.status));
    const source = greekSource(greeks.source);
    optional('greek-source', [textValue(greeks.underlying), source === UNAVAILABLE ? '' : source].filter(Boolean).join(' · '));
    value('delta', greeks.delta);
    value('gamma', greeks.gamma);
    value('vega', greeks.vega);
    value('theta', greeks.theta);
    value('cash-delta', greeks.cash_delta, 'money');
    value('cash-gamma', greeks.cash_gamma, 'money');
    value('index-price', greeks.index, 'money');

    const positionsLive = connection.account === 'live';
    const activityLive = connection.activity === 'live';
    optional('positions-count', positionsLive || positions.length ? String(positions.length) : '');
    optional('activity-count', activityLive || activity.length ? String(activity.length) : '');
    paintTable(byId('positions-body'), positions, positionRow, positionsLive ? 'No open positions' : 'Position data unavailable');
    paintTable(byId('activity-body'), activity, tradeRow, activityLive ? 'No recent trades' : 'Trade activity unavailable');

    badge('hedge-state', badgeFor(hedgeBadges, hedge.state));
    badge('hedge-history', badgeFor(historyBadges, hedge.history_status));
    badge('hedge-journal', badgeFor(journalBadges, hedge.journal_status));
    const reconciliation = hedge.reconciled === true ? ['Matched', 'green'] :
      hedge.reconciled === false ? ['Waiting', 'amber'] : [UNAVAILABLE, 'neutral'];
    badge('hedge-reconciliation', reconciliation);
    value('hedge-inventory', hedge.inventory);
    value('hedge-max-inventory', hedge.max_inventory);
    value('hedge-fees', hedge.fees, 'money');
    value('hedge-realized', hedge.realized_pnl, 'money', true);
    value('hedge-unrealized', hedge.unrealized_pnl, 'money', true);
    value('hedge-worst', hedge.worst_pnl, 'money', true);
    value('hedge-recovery', hedge.observed_recovery_amount, 'money');
    value('hedge-target', hedge.target, 'money');
    optional('hedge-reason', textValue(hedge.reason));

    const lastEpisode = hedge.last_episode;
    byId('last-episode').hidden = !lastEpisode;
    if (lastEpisode) {
      value('last-episode-after-fees', lastEpisode.after_fees_pnl, 'money', true);
      value('last-episode-realized', lastEpisode.realized_pnl, 'money', true);
      value('last-episode-fees', lastEpisode.fees, 'money');
      value('last-episode-worst', lastEpisode.worst_pnl, 'money', true);
      value('last-episode-max-inventory', lastEpisode.max_inventory);
      optional('last-episode-history-note', lastEpisode.history_continuous === false ? 'Fill history is incomplete for this hedge.' : '');
    }
    byId('hedge-candidate').hidden = !hedge.candidate;
    if (hedge.candidate) {
      const side = textValue(hedge.candidate.side) || UNAVAILABLE;
      setText(byId('candidate-order'), `${side} · ${formatNumber(hedge.candidate.quantity)}`);
      optional('candidate-reason', textValue(hedge.candidate.reason));
    }
    const blocked = readiness.filter((check) => check.status === 'blocked').length;
    const waiting = readiness.filter((check) => check.status === 'waiting').length;
    badge('readiness-summary', blocked ? [`${blocked} blocked`, 'red'] : waiting ? [`${waiting} waiting`, 'amber'] : null);
    paintReadiness(byId('readiness-list'), readiness);
  }

  async function poll() {
    const start = performance.now();
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    let failure = '';
    try {
      const response = await fetch('/api/live/state', { cache: 'no-store', signal: controller.signal });
      if (!response.ok) throw new Error(`The dashboard endpoint returned HTTP ${response.status}.`);
      const snapshot = parseSnapshot(await response.text());
      if (!acceptsSnapshot(latest, snapshot)) {
        throw new Error('The dashboard received an older snapshot.');
      }
      paintSnapshot(snapshot);
      latest = snapshot;
    } catch (error) {
      if (controller.signal.aborted) failure = 'The dashboard connection timed out.';
      else if (error instanceof TypeError || error instanceof SyntaxError) failure = 'The dashboard could not load account state.';
      else failure = 'The dashboard could not refresh. ' + textValue(error?.message);
      paintHealth(latest, latest ? `${failure} Showing the last received snapshot.` : failure);
    } finally {
      clearTimeout(timeout);
      setTimeout(poll, Math.max(0, POLL_INTERVAL_MS - (performance.now() - start)));
    }
  }

  paintShadowExit(doc, null);
  poll();
}

if (typeof document !== 'undefined') startDashboard(document);

if (typeof module !== 'undefined' && typeof require !== 'undefined') {
  module.exports = { acceptsSnapshot, feedAfterFailure, formatAge, formatNumber, freshnessBadge, parseSnapshot, setText };

  if (require.main === module && process.argv.includes('--self-test')) {
    const assert = require('node:assert/strict');
    const { test } = require('node:test');

    function shadowTestDocument() {
      const html = require('node:fs').readFileSync(require('node:path').join(__dirname, 'index.html'), 'utf8');
      const elements = new Map();
      const doc = {
        getElementById: (id) => elements.get(id),
        createElement: () => ({
          ownerDocument: doc,
          textContent: '',
          dataset: {},
          classList: { toggle() {} },
          children: [],
          append(child) { this.children.push(child); },
          replaceChildren(fragment) { this.children = fragment.children; },
        }),
        createDocumentFragment: () => doc.createElement(),
      };
      for (const [, id] of html.matchAll(/id="(shadow-[^"]+)"/g)) elements.set(id, doc.createElement());
      return doc;
    }

    const snapshotFixture = {
      schema_version: 1, instance_id: 'test-run', mode: 'read_only', orders_enabled: false,
      automatic_orders_enabled: false, control: { token: 'test-token', cover_available: false, reason: null },
      revision: 0, connection: {}, summary: {}, greeks: {}, hedge: {}, positions: [], activity: [], readiness: [],
    };

    function shadowTestSnapshot(shadow) {
      return {
        connection: { account: 'live', activity: 'live' },
        hedge: { journal_status: 'durable', shadow_exit: shadow },
      };
    }

    test('missing or invalid values stay unavailable and zero remains a measurement', () => {
      for (const value of [null, undefined, NaN, Infinity, '0']) assert.equal(formatNumber(value), UNAVAILABLE);
      assert.equal(formatNumber(0), '0');
      assert.equal(formatNumber(0, 'money'), '$0.00');
      assert.equal(formatNumber(-0, 'money'), '$0.00');
      assert.equal(formatNumber(0, 'percent'), '0%');
      assert.equal(formatAge(0), '0 ms');
      assert.equal(formatAge(null), UNAVAILABLE);
    });

    test('scientific notation preserves small nonzero gamma and dollar amounts', () => {
      assert.equal(formatNumber(-1.25e-9), '-1.250e-9');
      assert.equal(formatNumber(1.25e-9, 'money'), '$1.250e-9');
      assert.equal(formatNumber(-0.00231, 'money'), '−$2.310e-3');
      assert.equal(formatNumber(null, 'money'), UNAVAILABLE);
    });

    test('broker strings stay literal DOM text', () => {
      const payload = `<img src=x onerror=alert(1)> & "quotes"`;
      const stub = { textContent: '', set innerHTML(_) { assert.fail('HTML parsing must never be used'); } };
      setText(stub, payload);
      assert.equal(stub.textContent, payload);
      assert.doesNotMatch(require('node:fs').readFileSync(__filename, 'utf8').split('if (typeof module')[0], /\.innerHTML\b/);
    });

    test('feed failures label retained data stale and absent data unavailable', () => {
      assert.equal(feedAfterFailure(true), 'stale');
      assert.equal(feedAfterFailure(false), 'disconnected');
      assert.deepEqual(freshnessBadge('stale', true), ['Stale', 'amber']);
      assert.deepEqual(freshnessBadge('error', true), ['Stale', 'amber']);
      assert.deepEqual(freshnessBadge('disconnected', false), [UNAVAILABLE, 'neutral']);
      assert.equal(freshnessBadge('live', true), null);
    });

    test('episode valuation reflects server readiness and transport freshness', () => {
      assert.deepEqual(episodeValuationBadge(undefined, ''), [UNAVAILABLE, 'neutral']);
      assert.deepEqual(episodeValuationBadge({ valuation_fresh: false, history_status: 'flat' }, ''), [UNAVAILABLE, 'neutral']);
      assert.deepEqual(episodeValuationBadge({ valuation_fresh: false, history_status: 'pending_reconciliation' }, ''), ['Waiting', 'amber']);
      assert.deepEqual(episodeValuationBadge({ valuation_fresh: true }, ''), ['Fresh', 'green']);
      assert.deepEqual(episodeValuationBadge({ valuation_fresh: true }, 'Timed out'), ['Stale', 'amber']);
    });

    test('shadow exit keeps missing evidence unavailable and execution blockers separate', () => {
      const doc = shadowTestDocument();
      const get = (field) => doc.getElementById(`shadow-${field}`);
      paintShadowExit(doc, shadowTestSnapshot({
        status: 'blocked', stale: false, net_pnl: null, net_liquidation_pnl: null, funding: null, fee_rate_bps: null,
        clip_quantity: 0.01,
        reasons: ['Funding history unavailable', 'Taker fee unavailable'],
        execution_blockers: shadowExecutionBlockers,
      }));
      assert.equal(get('status').textContent, 'Blocked');
      assert.equal(get('clip-quantity').textContent, '0.01');
      assert.equal(get('clip-cost').textContent, UNAVAILABLE);
      assert.equal(get('funding').textContent, UNAVAILABLE);
      assert.equal(get('fee-rate').textContent, UNAVAILABLE);
      assert.equal(get('liquidation-pnl').textContent, UNAVAILABLE);
      assert.deepEqual(get('reasons').children.map((item) => item.textContent), ['Funding history unavailable', 'Taker fee unavailable']);
      assert.deepEqual(get('blocker-list').children.map((item) => item.textContent), shadowExecutionBlockers);
      assert.equal(get('blockers').hidden, false);
      assert.equal(get('proposal').hidden, true);
    });

    test('blocked episode still displays fresh quotes and exchange costs', () => {
      const doc = shadowTestDocument();
      const get = (field) => doc.getElementById(`shadow-${field}`);
      paintShadowExit(doc, shadowTestSnapshot({
        status: 'blocked', stale: false, reasons: ['History discontinuity'],
        execution_blockers: [...shadowExecutionBlockers, 'Account fee schedule unverified'],
        fee_rate_bps: 5, realised_funding: 0.00728605, unrealised_funding: 0.089,
        session_fees: 2.87, average_entry_price: 47470,
        whole_close: { quantity: 0.09, buy_cost: 4270, fee: 2.14, average_price: 47444.44, impact_bps: 3 },
        clip: { average_price: 47444, impact_bps: 1, remaining_inventory: -0.08, post_net_delta: 0.12 },
      }));
      assert.equal(get('close-price').textContent, '$47,444.44');
      assert.equal(get('close-impact').textContent, '3 bps');
      assert.equal(get('close-fee').textContent, '$2.14');
      assert.equal(get('clip-price').textContent, '$47,444.00');
      assert.equal(get('clip-impact').textContent, '1 bps');
      assert.equal(get('session-fees').textContent, '$2.87');
      assert.equal(get('entry-price').textContent, '$47,470.00');
      assert.notEqual(get('realised-funding').textContent, UNAVAILABLE);
      assert.notEqual(get('unrealised-funding').textContent, UNAVAILABLE);
      assert.equal(get('funding').textContent, UNAVAILABLE);
      assert.equal(get('clip-pnl').textContent, UNAVAILABLE);
      assert.equal(get('proposal').hidden, true);
      assert.equal(get('blocker-list').children.length, 4);
    });

    test('shadow exit clears proposal and amounts when its evidence goes stale', () => {
      const doc = shadowTestDocument();
      const get = (field) => doc.getElementById(`shadow-${field}`);
      const shadow = {
        status: 'proposed', stale: false, shadow_only: true, orders_enabled: false, basis: 'observed_only',
        clip_quantity: 0.01, net_pnl: 52, net_liquidation_pnl: 46, recovery_target: 45, provisional_recovery: 49,
        funding: 0, funding_source: 'Observed funding', fee_rate_bps: 3.5, fee_source: 'Operator-configured shadow estimate',
        realised_funding: 0.01, unrealised_funding: 0.02, session_fees: 2, average_entry_price: 93000,
        whole_close: { quantity: 0.1, buy_cost: 9200, fee: 3.22, average_price: 92000, impact_bps: 2 },
        clip: { quantity: 0.01, average_price: 92000, impact_bps: 2, buy_cost: 920, fee: 0.32, incremental_pnl: 5.21, remaining_inventory: -0.09, post_net_delta: 0.025 },
        margin: { required: 1200, available: 1200, equity: 2400, post_required: 1100, post_available: 1200, post_equity: 2300, status: 'blocked' },
        proposal: { quantity: 0.01, side: 'Buy', reduce_only: true, reason: 'Recovery target crossed' },
      };
      const snapshot = shadowTestSnapshot(shadow);
      const withJournalStatus = (journal_status) => ({ ...snapshot, hedge: { ...snapshot.hedge, journal_status } });
      const staleSnapshots = [
        [shadowTestSnapshot({ ...shadow, stale: true })],
        [shadowTestSnapshot({ ...shadow, stale: undefined })],
        [snapshot, true],
        [{ ...snapshot, connection: { ...snapshot.connection, account: 'stale' } }],
        [{ ...snapshot, connection: { ...snapshot.connection, activity: 'disconnected' } }],
        [withJournalStatus('error')],
        [withJournalStatus('starting')],
      ];
      for (const [staleSnapshot, transportFailed] of staleSnapshots) {
        paintShadowExit(doc, snapshot);
        assert.equal(get('status').textContent, 'Clip proposed');
        assert.equal(get('clip-quantity').textContent, '0.01');
        assert.equal(get('clip-pnl').textContent, '$5.21');
        assert.equal(get('clip-remaining').textContent, '-0.09');
        assert.equal(get('clip-delta').textContent, '0.025');
        assert.equal(get('fee-rate').textContent, '3.5 bps');
        assert.equal(get('fee-source').textContent, shadow.fee_source);
        assert.equal(get('funding').textContent, '$0.00');
        assert.equal(get('proposal').hidden, false);
        assert.equal(get('proposal-order').textContent, 'Buy 0.01 BTC · Market · Reduce only');

        paintShadowExit(doc, staleSnapshot, transportFailed);
        assert.equal(get('status').textContent, 'Stale');
        for (const field of ['net-pnl', 'liquidation-pnl', 'recovery-target', 'provisional-recovery', 'clip-quantity', 'clip-pnl',
          'clip-remaining', 'clip-delta', 'clip-cost', 'clip-fee', 'clip-price', 'clip-impact', 'funding', 'fee-rate', 'close-quantity', 'close-cost', 'close-fee',
          'close-price', 'close-impact', 'realised-funding', 'unrealised-funding', 'session-fees', 'entry-price', 'margin-equity', 'margin-required', 'margin-available', 'post-equity', 'post-required', 'post-available']) {
          assert.equal(get(field).textContent, UNAVAILABLE, field);
        }
        assert.equal(get('fee-source').hidden, true);
        assert.equal(get('funding-source').hidden, true);
        assert.equal(get('clip-note').hidden, true);
        assert.deepEqual(get('blocker-list').children.map((item) => item.textContent), shadowExecutionBlockers);
        assert.equal(get('proposal').hidden, true);
        assert.equal(get('proposal-order').textContent, '');
        assert.equal(get('proposal-reason').textContent, '');
      }
    });

    test('state ordering preserves exact u64 revisions and accepts equal revisions for age updates', () => {
      const snapshotAt = (revision) => JSON.stringify(snapshotFixture).replace('"revision":0', `"revision":${revision}`);
      assert.equal(parseSnapshot(snapshotAt(0)).revision, 0n);
      assert.equal(parseSnapshot(snapshotAt(MAX_REVISION)).revision, MAX_REVISION);
      assert.throws(() => parseSnapshot(snapshotAt(MAX_REVISION + 1n)), /unsupported/);
      assert.throws(() => parseSnapshot(snapshotAt(0).replace('test-run', '')), /unsupported/);
      const latest = parseSnapshot(snapshotAt(MAX_REVISION));
      const older = parseSnapshot(snapshotAt(MAX_REVISION - 1n));
      assert.equal(acceptsSnapshot(null, older), true);
      assert.equal(acceptsSnapshot(latest, older), false);
      assert.equal(acceptsSnapshot(latest, latest), true);
      assert.equal(acceptsSnapshot(older, latest), true);
    });

    test('a new service instance can restart revision ordering without a failed request', () => {
      const latest = { instance_id: 'original', revision: 200n };
      const restarted = { instance_id: 'restarted', revision: 0n };
      assert.equal(acceptsSnapshot(latest, restarted), true);
      assert.equal(acceptsSnapshot({ ...restarted, revision: 1n }, restarted), false);
    });

    test('manual and read-only states preserve the automatic-order and demo invariants', () => {
      const manual = {
        ...snapshotFixture,
        mode: 'manual_testnet',
        orders_enabled: true,
        control: { ...snapshotFixture.control, cover_available: true },
        hedge: { shadow_exit: { orders_enabled: false } },
      };
      const parse = (snapshot) => parseSnapshot(JSON.stringify(snapshot));
      assert.equal(parse(manual).hedge.shadow_exit.orders_enabled, false);
      assert.equal(parse({ ...snapshotFixture, demo: true }).control.cover_available, false);
      for (const snapshot of [
        { ...manual, demo: true },
        { ...manual, orders_enabled: false },
        { ...manual, automatic_orders_enabled: true },
        { ...manual, control: { ...manual.control, token: '' } },
        { ...snapshotFixture, orders_enabled: true },
        { ...snapshotFixture, control: manual.control },
      ]) assert.throws(() => parse(snapshot), /unsupported/);
    });

    test('command progress uses a single POST followed by lookups of the same ID', async (context) => {
      const id = 'b3a38dca-ee21-46dc-99b6-b21ee6721a9f';
      const statuses = ['queued', 'running', 'filled'];
      const progress = [];
      const calls = [];
      context.mock.method(globalThis, 'fetch', async (path, options) => {
        calls.push([path, options]);
        return { json: async () => ({ id, status: statuses.shift(), message: 'Receipt', is_order: true, section: null }) };
      });
      const receipt = await runCommand('cover 0.01 BTC', id, 'test-token', (result) => progress.push(result.status), async () => {});
      assert.equal(receipt.status, 'filled');
      assert.deepEqual(progress, ['queued', 'running']);
      assert.deepEqual(calls.map(([path]) => path), ['/api/live/commands', `/api/live/commands/${id}`, `/api/live/commands/${id}`]);
      assert.deepEqual(calls.map(([, options]) => options.method ?? 'GET'), ['POST', 'GET', 'GET']);
      assert.deepEqual(JSON.parse(calls[0][1].body), { command: 'cover 0.01 BTC', request_id: id });
      assert.ok(calls.every(([, options]) => options.headers['X-Control-Token'] === 'test-token'));
    });

    test('an ambiguous submission recovers its receipt without sending another POST', async (context) => {
      const id = '73bfbf25-0cbe-4158-9d3e-bb03d160eab3';
      const progress = [];
      let lookups = 0;
      const fetchMock = context.mock.method(globalThis, 'fetch', async (path, options) => {
        if (options.method === 'POST') throw new DOMException('Timed out', 'TimeoutError');
        assert.equal(path, `/api/live/commands/${id}`);
        lookups++;
        return { json: async () => lookups === 1 ? null : { id, status: 'not_filled', message: 'No fill', is_order: true, section: null } };
      });
      const receipt = await runCommand('cover 0.01 BTC', id, 'test-token', (result) => progress.push(result.status), async () => {});
      assert.equal(receipt.status, 'not_filled');
      assert.deepEqual(progress, ['checking', 'checking']);
      assert.equal(fetchMock.mock.calls.filter((call) => call.arguments[1].method === 'POST').length, 1);
    });

    test('a missing receipt stays uncertain and request lookups stay bounded', async (context) => {
      const id = '18eae5bc-3c33-4ea2-8214-464b2b893260';
      const fetchMock = context.mock.method(globalThis, 'fetch', async () => ({ json: async () => null }));
      const receipt = await runCommand('cover 0.01 BTC', id, 'test-token', () => {}, async () => {});
      assert.equal(receipt.status, 'unknown');
      assert.equal(fetchMock.mock.calls.length, 1 + COMMAND_LOOKUP_ATTEMPTS);
      assert.ok(fetchMock.mock.calls.slice(1).every((call) => call.arguments[0] === `/api/live/commands/${id}`));
    });
  }
}
