'use strict';

const UNAVAILABLE = 'Unavailable';
const POLL_INTERVAL_MS = 500;
const RECEIPT_INTERVAL_MS = 1000;
const REQUEST_TIMEOUT_MS = 4000;
const REQUEST_LOOKUP_ATTEMPTS = 3;
const COMMAND_HISTORY_LIMIT = 8;
const ADVISOR_HISTORY_LIMIT = 50;
const ADVISOR_MESSAGE_MAX_BYTES = 2000;
const ADVISOR_DISCLOSURE = 'When enabled, OpenRouter receives sanitized positions, Greeks, P&L, margin, recent public headlines and chat text. The dashboard excludes credentials and account IDs from its portfolio data.';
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
  pass: ['Pass', 'green'], waiting: ['Awaiting data', 'amber'], blocked: ['Blocked', 'red'],
  needs_config: ['Needs configuration', 'amber'], unavailable: ['Unavailable', 'amber'],
  partial: ['Partial data', 'amber'], not_applicable: ['Not applicable', 'neutral'],
};

function readinessSummary(checks) {
  const incomplete = checks.filter((check) => !['pass', 'not_applicable'].includes(check.status));
  if (!incomplete.length) return null;
  return [`${incomplete.length} incomplete`, incomplete.some((check) => check.status === 'blocked') ? 'red' : 'amber'];
}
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
const advisorBadges = {
  live: ['AI listening', 'green'], waiting: ['AI waiting', 'amber'], starting: ['AI starting', 'amber'],
  disabled: ['AI disabled', 'neutral'], error: ['AI error', 'red'],
};
const advisorRequestNotes = {
  sending: 'Sending message.',
  checking: 'Checking the original chat request.',
  queued: 'Message queued.',
  running: 'Advisor is preparing a reply.',
  done: 'Advisor reply ready.',
  failed: 'Advisor request failed.',
  discarded: 'Advisor request discarded.',
  rejected: 'Advisor request rejected.',
  unknown: 'The dashboard could not verify the chat request.',
};
const advisorJobStatuses = new Set(['queued', 'running', 'done', 'failed', 'discarded', 'rejected', 'unknown']);
const advisorStances = { wait: 'Wait', review_hedge: 'Review hedge', review_risk: 'Review risk' };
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

function shortOwnershipNote(lots) {
  if (!lots || ![lots.manual_btc, lots.bot_btc, lots.unknown_btc].every(n => hasNumber(n) && n >= 0)) return '';
  const parts = [
    'Open shorts (BTC, FIFO)',
    `Manual ${formatNumber(lots.manual_btc)}`,
    `Bot ${formatNumber(lots.bot_btc)}`,
    `Unattributed ${formatNumber(lots.unknown_btc)}`,
  ];
  if (lots.at_add_threshold === true) parts.push('Overwatch threshold reached');
  if (lots.unknown_btc > 0) parts.push('Ownership unverified');
  return parts.join(' · ');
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
  const autoExits = control?.auto_exits;
  if (typeof snapshot.automatic_orders_enabled !== 'boolean' || !textValue(control?.token) ||
      typeof control.cover_available !== 'boolean' ||
      (control.reason !== null && typeof control.reason !== 'string') ||
      !autoExits || typeof autoExits.armed !== 'boolean' || typeof autoExits.available !== 'boolean' ||
      !Number.isInteger(autoExits.attempts) || autoExits.attempts < 0 ||
      !hasNumber(autoExits.filled_btc) || autoExits.filled_btc < 0 ||
      !hasNumber(autoExits.estimated_pnl_usd) || typeof autoExits.last !== 'string' ||
      snapshot.automatic_orders_enabled !== autoExits.armed) return false;

  if (snapshot.mode === 'read_only') return snapshot.orders_enabled === false && control.cover_available === false && !autoExits.armed;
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

async function readDeskReceipt(path, id, options, acceptsResult) {
  try {
    const response = await fetch(path, {
      ...options,
      cache: 'no-store',
      redirect: 'error',
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    const result = await response.json();
    if (result?.id === id && typeof result.message === 'string' && acceptsResult(result)) return result;
  } catch {
    // A lost response leaves acceptance uncertain. Resolve it with the original request ID.
  }
  return null;
}

async function runDeskRequest(request, wait = () => new Promise((resolve) => setTimeout(resolve, RECEIPT_INTERVAL_MS))) {
  const { path, input, id, token, onProgress, acceptsResult, notes } = request;
  const headers = { 'X-Control-Token': token };
  let result = await readDeskReceipt(path, id, {
    method: 'POST',
    headers: { ...headers, 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...input, request_id: id }),
  }, acceptsResult);
  let failedLookups = 0;
  while (!result || result.status === 'queued' || result.status === 'running') {
    onProgress(result ?? { status: 'checking', message: notes.checking });
    await wait();
    result = await readDeskReceipt(`${path}/${encodeURIComponent(id)}`, id, { headers }, acceptsResult);
    if (result) failedLookups = 0;
    else if (++failedLookups === REQUEST_LOOKUP_ATTEMPTS) {
      return { status: 'unknown', message: notes.unknown };
    }
  }
  return result;
}

function runCommand(command, id, token, onProgress, wait) {
  return runDeskRequest({
    path: '/api/live/commands', input: { command }, id, token, onProgress,
    acceptsResult: (result) => textValue(result.status) && typeof result.is_order === 'boolean' &&
      (result.section === null || typeof result.section === 'string'),
    notes: {
      checking: 'Looking up the original request.',
      unknown: 'The dashboard could not verify the command outcome.',
    },
  }, wait);
}

function sendAdvisorMessage(message, id, token, onProgress, wait) {
  return runDeskRequest({
    path: '/api/live/advisor/messages', input: { message }, id, token, onProgress,
    acceptsResult: (result) => advisorJobStatuses.has(result.status),
    notes: advisorRequestNotes,
  }, wait);
}

function confirmAutoExits() {
  return globalThis.confirm('Arm Thalex testnet auto exits?\n\nNew profitable Scalp and Recovery signals can buy back up to 0.01 BTC reduce-only at market. Actual fills can differ. Entries and Defense stay manual. Closing the browser leaves exits armed.');
}

function startAutoExitControls(doc) {
  const byId = (id) => doc.getElementById(id);
  const arm = byId('auto-exits-arm');
  const off = byId('auto-exits-off');
  const status = byId('auto-exits-status');
  let control = null;
  let snapshotFresh = false;
  let pending = '';
  let feedback = '';

  function update(snapshot, transportError = '') {
    control = snapshot?.control ?? null;
    snapshotFresh = !transportError && Boolean(snapshot);
    const state = control?.auto_exits;
    const armed = state?.armed === true;
    setBadge(status, armed ? ['Armed · testnet', 'amber'] : state?.available ? ['Off · available', 'green'] : ['Off · unavailable', 'neutral']);
    setText(byId('auto-exits-attempts'), Number.isInteger(state?.attempts) ? formatNumber(state.attempts) : UNAVAILABLE);
    setText(byId('auto-exits-filled'), hasNumber(state?.filled_btc) ? `${formatNumber(state.filled_btc)} BTC` : UNAVAILABLE);
    setText(byId('auto-exits-pnl'), hasNumber(state?.estimated_pnl_usd) ? `${formatNumber(state.estimated_pnl_usd, 'money')} · estimated, not realized` : UNAVAILABLE);
    const waiting = snapshot?.readiness?.filter((r) =>
      ['fill_sync', 'operator_limits', 'close_cost', 'post_margin'].includes(r.id) &&
      !['pass', 'not_applicable'].includes(r.status)).map((r) => r.label);
    const reason = transportError ? 'Connection is stale. Disarm remains available while armed.' : feedback || textValue(state?.last);
    const note = reason || 'Off by default. Arms Scalp and Recovery buybacks only, up to 0.01 BTC reduce-only.';
    setOptionalText(byId('auto-exits-note'), waiting?.length ? note + ' Waiting for ' + waiting.join(', ') + '.' : note);
    arm.disabled = !!pending || armed || !snapshotFresh || state?.available !== true || !textValue(control?.token) || typeof globalThis.crypto?.randomUUID !== 'function';
    // The kill switch depends on the armed state and control token, never on cover availability.
    off.disabled = pending === 'auto exits off' || !armed || !textValue(control?.token) || typeof globalThis.crypto?.randomUUID !== 'function';
  }

  async function issue(command) {
    if ((pending && command !== 'auto exits off') || !textValue(control?.token) || typeof globalThis.crypto?.randomUUID !== 'function') return;
    pending = command;
    feedback = '';
    arm.disabled = true;
    off.disabled = true;
    setOptionalText(byId('auto-exits-note'), command === 'auto exits off' ? 'Disarming auto exits…' : 'Arming auto exits…');
    try {
      const result = await runCommand(command, globalThis.crypto.randomUUID(), control.token, () => {});
      if (pending !== command) return;
      const failed = result.status !== 'done';
      feedback = failed ? result.message || 'Command outcome uncertain. Check status.' : '';
    } catch {
      if (pending === command) feedback = 'Command outcome uncertain. Check status.';
    } finally {
      if (pending === command) {
        pending = '';
        update({ control }, snapshotFresh ? '' : 'Connection is stale.');
      }
    }
  }

  arm.addEventListener('click', () => {
    if (arm.disabled || !confirmAutoExits()) return;
    void issue('auto exits on');
  });
  off.addEventListener('click', () => {
    if (!off.disabled) void issue('auto exits off');
  });
  update(null);
  return update;
}

function advisorDraftError(draft) {
  if (/[\u0000-\u001f\u007f-\u009f]/u.test(draft)) return 'Remove control characters from the message.';
  if (new TextEncoder().encode(draft.trim()).length > ADVISOR_MESSAGE_MAX_BYTES) return 'Messages are limited to 2,000 UTF-8 bytes.';
  return '';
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
  const panel = byId('command-desk');
  const commandMode = byId('desk-mode-commands');
  const aiMode = byId('desk-mode-ai');
  const commandScope = byId('command-scope').textContent;
  const advisorThread = byId('advisor-thread');
  const advisorList = byId('advisor-messages');
  const advisorPreview = byId('advisor-preview');
  const advisorRequest = byId('advisor-request');
  const drafts = { commands: '', ai: '' };
  let inputMode = 'commands';
  let advisorInstance = null;
  let advisorSeen = new Set();
  let advisorUnread = new Set();
  let advisorAvailable = false;
  let control = null;
  let busy = false;
  const updateAutoExits = startAutoExitControls(doc);

  function canSubmit() {
    return !busy && textValue(control?.token) && canCreateId && textValue(input.value) &&
      (inputMode === 'commands' || (advisorAvailable && !advisorDraftError(input.value)));
  }

  function updateInputs() {
    const ai = inputMode === 'ai';
    panel.dataset.deskMode = inputMode;
    commandMode.setAttribute('aria-pressed', String(!ai));
    aiMode.setAttribute('aria-pressed', String(ai));
    commandMode.disabled = busy;
    aiMode.disabled = busy;
    setText(byId('command-title'), ai ? 'AI hedge advisor' : 'Command desk');
    setText(byId('command-scope'), ai ? 'Discuss your positions, hedge scenarios and proactive risk alerts.' : commandScope);
    setText(byId('command-input-label'), ai ? 'Message the AI hedge advisor' : 'Type a command');
    input.placeholder = ai ? 'Ask about your positions or hedge risk…' : 'Type a command';
    setText(run, ai ? 'Send' : 'Run');
    run.disabled = !canSubmit();
    if (input.readOnly !== busy) input.readOnly = busy;
    examples.hidden = ai;
    byId('advisor-mode-note').hidden = !ai;
    byId('advisor-details').hidden = !ai;
    advisorThread.hidden = !ai;
    byId('advisor-status').hidden = !ai;
    advisorRequest.hidden = !ai || !advisorRequest.textContent;
    setOptionalText(byId('advisor-draft-note'), ai ? advisorDraftError(input.value) : '');
    byId('cover-availability').hidden = ai;
    byId('cover-reason').hidden = ai || !textValue(byId('cover-reason').textContent);
    byId('command-result').hidden = ai;
    byId('command-history').hidden = ai || history.children.length === 0;
    advisorPreview.hidden = ai || !advisorPreview.textContent;
    byId('advisor-unread').hidden = advisorUnread.size === 0;
    setText(byId('advisor-unread'), String(advisorUnread.size));
    for (const chip of examples.querySelectorAll('button')) {
      chip.disabled = busy || (['cover-example', 'take-example'].includes(chip.id) && control?.cover_available !== true);
    }
  }

  function selectMode(mode) {
    if (busy || mode === inputMode) return;
    drafts[inputMode] = input.value;
    inputMode = mode;
    input.value = drafts[mode];
    if (mode === 'ai') {
      advisorUnread.clear();
      setText(advisorPreview, '');
      input.maxLength = ADVISOR_MESSAGE_MAX_BYTES;
      input.setAttribute('aria-describedby', 'command-scope advisor-disclosure advisor-reason advisor-draft-note');
    } else {
      input.removeAttribute('maxlength');
      input.setAttribute('aria-describedby', 'command-scope cover-reason');
    }
    updateInputs();
    if (mode === 'ai') advisorThread.scrollTop = advisorThread.scrollHeight;
    input.focus();
  }

  commandMode.addEventListener('click', () => selectMode('commands'));
  aiMode.addEventListener('click', () => selectMode('ai'));

  function updateAdvisor(snapshot, transportError) {
    const advisor = snapshot?.advisor?.schema_version === 1 ? snapshot.advisor : null;
    if (snapshot?.instance_id !== advisorInstance) {
      advisorInstance = snapshot?.instance_id;
      advisorSeen.clear();
      advisorUnread.clear();
      setText(advisorRequest, '');
    }
    advisorAvailable = !transportError && advisor?.chat_available === true;
    const messages = Array.isArray(advisor?.messages) ? advisor.messages : [];
    const ids = new Set();
    const thread = [];
    const now = Date.now();
    for (let index = messages.length - 1; index >= 0 && thread.length < ADVISOR_HISTORY_LIMIT; index -= 1) {
      const message = messages[index];
      if (!textValue(message?.id) || ids.has(message.id) || !textValue(message.body) ||
          (message.role !== 'user' && message.role !== 'assistant')) continue;
      ids.add(message.id);
      thread.push({
        ...message,
        stale: message.role === 'assistant' && (Boolean(transportError) || message.stale !== false ||
          (hasNumber(message.expires_wall_ms) && message.expires_wall_ms <= now)),
      });
    }
    thread.reverse();
    let newestUnread;
    if (!transportError) {
      const unread = new Set();
      if (inputMode !== 'ai') {
        for (const message of thread) {
          if (message.role === 'assistant' && !message.stale && (!advisorSeen.has(message.id) || advisorUnread.has(message.id))) {
            unread.add(message.id);
            newestUnread = message;
          }
        }
      }
      advisorUnread = unread;
      advisorSeen = ids;
    }
    const signature = JSON.stringify(thread);
    if (listVersions.get(advisorList) !== signature) {
      const followLatest = advisorThread.scrollHeight - advisorThread.clientHeight - advisorThread.scrollTop < 36;
      const fragment = doc.createDocumentFragment();
      for (const message of thread) {
        const row = makeNode(fragment, 'li', 'advisor-message');
        row.dataset.role = message.role;
        row.dataset.severity = ['warning', 'critical'].includes(message.severity) ? message.severity : 'info';
        row.dataset.stale = String(message.stale);
        const heading = makeNode(row, 'div', 'advisor-message-heading');
        const title = textValue(message.title) || 'AI opinion';
        makeNode(heading, 'strong', '', message.role === 'user' ? 'You' : title);
        if (message.stale) setBadge(makeNode(heading, 'span', 'badge'), ['Stale · Historical', 'amber']);
        if (hasNumber(message.created_wall_ms)) {
          const date = new Date(message.created_wall_ms);
          if (hasNumber(date.getTime())) {
            const time = makeNode(heading, 'time', '', date.toLocaleTimeString());
            time.dateTime = date.toISOString();
          }
        }
        makeNode(row, 'p', 'advisor-message-body', message.body);
        if (message.role === 'assistant') {
          const details = [advisorStances[message.stance], textValue(message.trigger), textValue(message.model)];
          if (hasNumber(message.as_of_wall_ms)) {
            const date = new Date(message.as_of_wall_ms);
            if (hasNumber(date.getTime())) details.push(`Account data at ${date.toLocaleTimeString()}`);
          }
          const description = details.filter((detail) => typeof detail === 'string' && detail).join(' · ');
          if (description) makeNode(row, 'p', 'advisor-message-meta', description);
        }
      }
      advisorList.replaceChildren(fragment);
      listVersions.set(advisorList, signature);
      if (followLatest) advisorThread.scrollTop = advisorThread.scrollHeight;
    }
    const status = !transportError && Object.hasOwn(advisorBadges, advisor?.status) ? advisorBadges[advisor.status] : ['AI offline', 'neutral'];
    setBadge(byId('advisor-status'), status);
    byId('advisor-empty').hidden = thread.length > 0;
    setText(byId('advisor-empty'), advisorAvailable ? 'Ask a question or wait for a portfolio risk alert.' : 'Advisor messages will appear here.');
    setText(advisorPreview, newestUnread ? `AI · ${textValue(newestUnread.title) || 'New portfolio opinion'}` : '');
    const provider = textValue(advisor?.provider) || 'OpenRouter';
    setText(byId('advisor-provider'), `${provider} · ${textValue(advisor?.model) || 'Model unknown'}`);
    setText(byId('advisor-disclosure'), textValue(advisor?.disclosure) || ADVISOR_DISCLOSURE);
    const measure = (value, format = formatNumber) => hasNumber(value) && value >= 0 ? format(value) : 'Unknown';
    setText(byId('advisor-requests'), `${measure(advisor?.requests_in_hour)} / ${measure(advisor?.max_calls_per_hour)}`);
    setText(byId('advisor-latency'), measure(advisor?.last_latency_ms, formatAge));
    setText(byId('advisor-tokens'), `${measure(advisor?.prompt_tokens)} / ${measure(advisor?.completion_tokens)}`);
    setText(byId('advisor-cost'), measure(advisor?.cost_usd, (value) => formatNumber(value, 'money')));
    const reason = transportError || textValue(advisor?.reason) ||
      (!canCreateId ? 'This browser cannot generate chat request IDs.' :
        !advisorAvailable ? 'Chat is currently unavailable.' : '');
    setOptionalText(byId('advisor-reason'), reason);
  }

  function showAdvisorRequest(result) {
    const status = result.status;
    advisorRequest.dataset.tone = ['failed', 'discarded', 'rejected', 'unknown'].includes(status) ? 'amber' : 'neutral';
    const detail = advisorRequest.dataset.tone === 'amber' ? textValue(result.message) : '';
    setOptionalText(advisorRequest, detail || advisorRequestNotes[status]);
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
    if (inputMode !== 'commands' || !command || event.target.disabled) return;
    input.value = command;
    input.focus();
    updateInputs();
  });
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (run.disabled || !canSubmit()) return;
    const ai = inputMode === 'ai';
    const text = ai ? input.value.trim() : textValue(input.value);
    if (!ai && /^auto[ \t]+exits[ \t]+on$/i.test(text.trim()) && !confirmAutoExits()) return;
    const id = globalThis.crypto.randomUUID();
    const token = control.token;
    busy = true;
    input.value = '';
    updateInputs();
    try {
      if (ai) {
        showAdvisorRequest({ status: 'sending' });
        showAdvisorRequest(await sendAdvisorMessage(text, id, token, showAdvisorRequest));
      } else {
        showProgress({ status: 'sending', message: 'Submitting command.' });
        showOutcome(text, await runCommand(text, id, token, showProgress));
      }
    } finally {
      busy = false;
      updateInputs();
    }
  });

  function updateCommandDesk(snapshot, transportError = '') {
    control = transportError ? null : snapshot?.control ?? null;
    updateAutoExits(snapshot, transportError);
    updateAdvisor(snapshot, transportError);
    const manual = !transportError && snapshot?.mode === 'manual_testnet';
    const mode = transportError ? 'Connection stale · verify auto exits' : snapshot?.demo === true ? 'Thalex testnet · Demo · Read only' :
      manual ? (snapshot?.automatic_orders_enabled ? 'Manual testnet control · Auto exits armed' : 'Manual testnet control · Auto off') : 'Thalex testnet · Read only';
    setText(byId('dashboard-mode'), mode);
    const coverAvailable = control?.cover_available === true;
    setBadge(byId('cover-availability'), coverAvailable ? ['Orders available', 'green'] : ['Orders unavailable', 'neutral']);
    const reason = !canCreateId ? 'This browser cannot generate command request IDs.' :
      transportError ? 'Waiting for a fresh dashboard connection.' : textValue(control?.reason);
    setOptionalText(byId('cover-reason'), reason);
    updateInputs();
  }

  updateCommandDesk(null);
  return updateCommandDesk;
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
  const market = evidence?.technical;
  const technical = market && hasNumber(market.speed_z) && hasNumber(market.level_price)
    ? 'BTCUSDT perp · ' + market.level + ' ' + formatNumber(market.level_price) +
      ' · Speed Z ' + market.speed_z.toFixed(2) + ' · ' +
      (evidence.net_gamma > 0 ? 'Positive gamma' : 'Waiting for positive gamma')
    : 'Technical exits waiting for fresh Binance speed and opening levels';
  setText(byId('technical'), technical);
  const review = evidence?.rehedge;
  setOptionalText(byId('review'), review && hasNumber(review.level) && hasNumber(review.delta)
    ? 'MANUAL RE-SHORT REVIEW · ' + (review.higher_rejection ? 'Higher target rejected' : 'Failed breakout') +
      ' at ' + formatNumber(review.level) + ' USDT · Net Δ +' + review.delta.toFixed(5) + ' BTC · No order'
    : '');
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

  value('displayed', evidence?.displayed_ask_btc);
  value('outright', evidence?.outright_ask_btc);
  byId('depth-note').hidden = evidence?.insufficient_whole_depth !== true;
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

function manualReview(snapshot, offline) {
  const hedge = snapshot?.hedge;
  const lot = hedge?.short_ownership?.review;
  if (offline || snapshot?.mode !== 'manual_testnet' || snapshot.control?.cover_available !== true ||
      snapshot.connection?.account !== 'live' || snapshot.connection?.activity !== 'live' ||
      !hedge?.reconciled || hedge.journal_status !== 'durable' || !lot?.token ||
      ![lot.time_ms, lot.price, lot.opened_btc, lot.remaining_btc].every(n => hasNumber(n) && n > 0) ||
      lot.remaining_btc > lot.opened_btc) return null;
  const opened = new Date(lot.time_ms).toLocaleString();
  const label = `Sold ${lot.opened_btc} BTC at $${lot.price} on ${opened}. ${lot.remaining_btc} BTC remains open.`;
  return { label, token: lot.token, control: snapshot.control.token };
}

async function recordManualLot(review) {
  const response = await fetch('/api/live/manual-short', {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Control-Token': review.control },
    body: JSON.stringify({ token: review.token }), signal: AbortSignal.timeout(7000),
  });
  if (response.status === 204) return 'Recorded your manual short. No order sent.';
  if (response.status === 409) return 'Hedge evidence changed. Review the current fill before confirming.';
  return 'Confirmation unavailable. Check the ownership breakdown and journal status.';
}

function startDashboard(doc) {
  const byId = (id) => doc.getElementById(id);
  const value = (id, input, kind, signed) => setValue(byId(id), input, kind, signed);
  const badge = (id, data) => setBadge(byId(id), data);
  const optional = (id, text) => setOptionalText(byId(id), text);
  const updateCommandDesk = startCommandDesk(doc);
  let latest = null;
  let review = null;
  let recording = false;
  const markManual = byId('confirm-manual');
  markManual.addEventListener('click', async () => {
    const selected = review;
    if (!selected || recording || !window.confirm(selected.label + '\n\nDid you open this short yourself? This records ownership only. No order will be sent.')) return;
    recording = true;
    markManual.disabled = true;
    optional('manual-result', 'Recording ownership…');
    try {
      optional('manual-result', await recordManualLot(selected));
    } catch {
      optional('manual-result', 'Confirmation response lost. Check the ownership breakdown before trying again.');
    } finally {
      recording = false;
    }
  });

  function paintHealth(snapshot, transportError = '') {
    updateCommandDesk(snapshot, transportError);
    globalThis.hedgeCharts?.update(snapshot, transportError);
    review = manualReview(snapshot, transportError);
    byId('manual-review').hidden = !review;
    markManual.disabled = recording || !review;
    setText(byId('manual-lot'), review?.label || '');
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
    const matched = accountFeed === 'live' && activityFeed === 'live' && hedge?.reconciled === true;
    optional('short-ownership', matched ? shortOwnershipNote(hedge.short_ownership) : '');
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
      optional('last-episode-history-note', lastEpisode.history_continuous === false ? 'Fill history is incomplete for this hedge.' :
        lastEpisode.accounting_basis === 'reconstructed_fills' ? 'Recovered from trade history. Drawdown is unavailable because interim price observations were not recorded.' : '');
    }
    byId('hedge-candidate').hidden = !hedge.candidate;
    if (hedge.candidate) {
      const side = textValue(hedge.candidate.side) || UNAVAILABLE;
      setText(byId('candidate-order'), `${side} · ${formatNumber(hedge.candidate.quantity)}`);
      optional('candidate-reason', textValue(hedge.candidate.reason));
    }
    badge('readiness-summary', readinessSummary(readiness));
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

    test('manual attribution is unavailable on stale, pending or read-only snapshots', () => {
      const snapshot = { mode: 'manual_testnet', control: { cover_available: true, token: 'secret' },
        connection: { account: 'live', activity: 'live' },
        hedge: { reconciled: true, journal_status: 'durable', short_ownership: { review: {
          token: 'lot', time_ms: 1900000000000, remaining_btc: 0.01, opened_btc: 0.02, price: 95000,
        } } } };
      assert.match(manualReview(snapshot, false).label, /0.02 BTC.*95000.*0.01 BTC/);
      assert.equal(manualReview(snapshot, true), null);
      assert.equal(manualReview({ ...snapshot, mode: 'read_only' }, false), null);
      snapshot.hedge.reconciled = false;
      assert.equal(manualReview(snapshot, false), null);
    });

    test('manual confirmation sends only the reviewed token and never retries', async (context) => {
      const calls = [];
      context.mock.method(globalThis, 'fetch', async (url, options) => {
        calls.push([url, options]);
        return { status: 409 };
      });
      assert.match(await recordManualLot({ token: 'lot', control: 'secret' }), /changed/);
      assert.equal(calls.length, 1);
      assert.equal(calls[0][0], '/api/live/manual-short');
      assert.equal(calls[0][1].headers['X-Control-Token'], 'secret');
      assert.deepEqual(JSON.parse(calls[0][1].body), { token: 'lot' });
    });

    test('FIFO inventory shows unknown exposure and clears missing data', () => {
      assert.equal(shortOwnershipNote(null), '');
      assert.equal(shortOwnershipNote({ manual_btc: 0.1 }), '');
      const lots = { manual_btc: 0, bot_btc: 0, unknown_btc: 0.1, at_add_threshold: true };
      assert.match(shortOwnershipNote(lots), /Unattributed 0.1.*Overwatch threshold reached.*Ownership unverified/);
      assert.doesNotMatch(shortOwnershipNote({ ...lots, at_add_threshold: false }), /Overwatch/);
    });

    test('readiness distinguishes configuration, unsupported proofs and partial data', () => {
      assert.deepEqual(readinessBadges.needs_config, ['Needs configuration', 'amber']);
      assert.deepEqual(readinessBadges.unavailable, ['Unavailable', 'amber']);
      assert.deepEqual(readinessBadges.partial, ['Partial data', 'amber']);
      assert.deepEqual(readinessBadges.waiting, ['Awaiting data', 'amber']);
      assert.deepEqual(readinessSummary([
        { status: 'needs_config' }, { status: 'unavailable' }, { status: 'partial' },
        { status: 'pass' }, { status: 'not_applicable' },
      ]), ['3 incomplete', 'amber']);
      assert.deepEqual(readinessSummary([{ status: 'blocked' }, { status: 'waiting' }]), ['2 incomplete', 'red']);
      assert.equal(readinessSummary([{ status: 'pass' }, { status: 'not_applicable' }]), null);
      assert.deepEqual(readinessSummary([{ status: 'future_unknown' }]), ['1 incomplete', 'amber']);
    });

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
      automatic_orders_enabled: false, control: { token: 'test-token', cover_available: false, reason: null,
        auto_exits: { armed: false, available: false, attempts: 0, filled_btc: 0, estimated_pnl_usd: 0, last: '' } },
      revision: 0, connection: {}, summary: {}, greeks: {}, hedge: {}, positions: [], activity: [], readiness: [],
    };
    const advisorFixture = {
      schema_version: 1, status: 'live', chat_available: true, provider: 'OpenRouter', model: 'test/model',
      reason: null, messages: [],
    };

    function shadowTestSnapshot(shadow) {
      return {
        connection: { account: 'live', activity: 'live' },
        hedge: { journal_status: 'durable', shadow_exit: shadow },
      };
    }

    function commandDeskDocument() {
      const html = require('node:fs').readFileSync(require('node:path').join(__dirname, 'index.html'), 'utf8');
      const elements = new Map();
      const doc = {
        getElementById: (id) => elements.get(id),
        createElement: () => {
          const listeners = new Map();
          return {
            ownerDocument: doc, textContent: '', value: '', dataset: {}, children: [], hidden: false,
            classList: { toggle() {} },
            attributes: new Map(),
            setAttribute(name, value) { this.attributes.set(name, value); },
            removeAttribute(name) { this.attributes.delete(name); },
            addEventListener(name, listener) { listeners.set(name, listener); },
            async fire(name, event = {}) { await listeners.get(name)?.({ preventDefault() {}, ...event }); },
            focus() {}, scrollIntoView() {},
            append(child) { this.children = this.children.filter((item) => item !== child); this.children.push(child); },
            prepend(child) { this.children.unshift(child); },
            replaceChildren(fragment) { this.children = [...fragment.children]; },
          };
        },
        createDocumentFragment: () => doc.createElement(),
      };
      for (const [, id] of html.matchAll(/id="([^"]+)"/g)) elements.set(id, doc.createElement());
      const chips = [...html.matchAll(/<button[^>]*data-command="([^"]+)"[^>]*>/g)].map(([tag, command]) => {
        const id = tag.match(/id="([^"]+)"/)?.[1];
        const chip = elements.get(id) || doc.createElement();
        chip.id = id;
        chip.dataset.command = command;
        return chip;
      });
      elements.get('command-examples').querySelectorAll = () => chips;
      elements.get('command-scope').textContent = 'Commands only';
      return doc;
    }

    test('auto exits require confirmation and allow disarming during a manual lock', async (context) => {
      const doc = commandDeskDocument();
      const get = (id) => doc.getElementById(id);
      const update = startCommandDesk(doc);
      const calls = [];
      context.mock.method(globalThis, 'fetch', async (path, options) => {
        const {command, request_id: id} = JSON.parse(options.body);
        calls.push(command);
        return {json: async () => ({id, status: 'done', message: 'Updated', is_order: false, section: null})};
      });
      const prior = globalThis.confirm;
      try {
        const auto = { ...snapshotFixture.control.auto_exits, available: true };
        const control = { ...snapshotFixture.control, auto_exits: auto };
        update({ ...snapshotFixture, control, mode: 'manual_testnet' });
        globalThis.confirm = () => false;
        await get('auto-exits-arm').fire('click');
        assert.deepEqual(calls, []);
        globalThis.confirm = () => true;
        await get('auto-exits-arm').fire('click');
        assert.deepEqual(calls, ['auto exits on']);
        update({ ...snapshotFixture, control: { ...control, cover_available: false,
          auto_exits: { ...auto, armed: true, available: false } }, automatic_orders_enabled: true, mode: 'manual_testnet' });
        globalThis.confirm = () => false;
        assert.equal(get('auto-exits-off').disabled, false);
        await get('auto-exits-off').fire('click');
        assert.deepEqual(calls, ['auto exits on', 'auto exits off']);
      } finally {
        if (prior === undefined) delete globalThis.confirm;
        else globalThis.confirm = prior;
      }
    });

    test('take example fills an editable command and does not submit on click', async (context) => {
      const doc = commandDeskDocument();
      const get = (id) => doc.getElementById(id);
      const update = startCommandDesk(doc);
      const fetchMock = context.mock.method(globalThis, 'fetch', () => { throw new Error('unexpected request'); });
      update(snapshotFixture);
      assert.equal(get('take-example').disabled, true);
      update({ ...snapshotFixture, mode: 'manual_testnet', control: {token:'test-token', cover_available:true} });
      assert.equal(get('take-example').disabled, false);
      await get('command-examples').fire('click', { target: get('take-example') });
      assert.equal(get('command-input').value, 'take 0.01');
      assert.equal(get('command-input').readOnly, false);
      assert.equal(fetchMock.mock.callCount(), 0);
    });

    test('AI toggle isolates drafts and cannot submit order commands from chat', async (context) => {
      const doc = commandDeskDocument();
      const get = (id) => doc.getElementById(id);
      const update = startCommandDesk(doc);
      update({ ...snapshotFixture, advisor: { ...advisorFixture, status: 'disabled', chat_available: false } });
      const fetchMock = context.mock.method(globalThis, 'fetch', async () => assert.fail('AI chat reached command transport'));
      get('command-input').value = 'cover 0.01 BTC';
      await get('desk-mode-ai').fire('click');
      assert.equal(get('command-desk').dataset.deskMode, 'ai');
      assert.equal(get('command-input').value, '');
      assert.equal(get('command-run').textContent, 'Send');
      assert.equal(get('command-run').disabled, true);
      get('command-input').value = 'cover 0.01 BTC';
      get('command-run').disabled = false;
      await get('command-form').fire('submit');
      assert.equal(fetchMock.mock.calls.length, 0);
      get('command-input').value = 'Explain my hedge risk';
      await get('desk-mode-commands').fire('click');
      assert.equal(get('command-input').value, 'cover 0.01 BTC');
      assert.equal(get('command-desk').dataset.deskMode, 'commands');
      await get('desk-mode-ai').fire('click');
      assert.equal(get('command-input').value, 'Explain my hedge risk');
    });

    test('advisor alerts arrive proactively, deduplicate and only count current assistant messages', async () => {
      const doc = commandDeskDocument();
      const get = (id) => doc.getElementById(id);
      const update = startCommandDesk(doc);
      const body = '<img src=x onerror=alert(1)> Risk scenario';
      const snapshot = {
        ...snapshotFixture, connection: { account: 'live' },
        advisor: { ...advisorFixture, messages: [
          { id: 'user-1', role: 'user', body: 'Earlier question' },
          { id: 'old', role: 'assistant', body: 'Earlier answer', stale: true },
          { id: 'expired', role: 'assistant', body: 'Expired advice', stale: false, expires_wall_ms: 0 },
          { id: 'advice-1', role: 'assistant', title: 'Delta exposure changed', body, trigger: 'Backend metric trigger', severity: 'warning', stale: false },
          { id: 'advice-1', role: 'assistant', title: 'Delta exposure changed', body, trigger: 'Backend metric trigger', severity: 'warning', stale: false },
          { id: 'user-2', role: 'user', body: 'Latest question' },
          { id: 'invalid', role: 'broker', body: 'Unsupported role' },
        ] },
      };
      update(snapshot);
      update(snapshot);
      assert.equal(get('advisor-unread').textContent, '1');
      assert.equal(get('advisor-preview').hidden, false);
      assert.equal(get('advisor-preview').textContent, 'AI · Delta exposure changed');
      const rows = get('advisor-messages').children;
      assert.equal(rows.length, 5);
      assert.equal(rows[1].dataset.stale, 'true');
      assert.equal(rows[1].children[0].children[1].textContent, 'Stale · Historical');
      assert.equal(rows[2].dataset.stale, 'true');
      assert.equal(rows[3].dataset.stale, 'false');
      assert.equal(rows[3].children[1].textContent, body);
      await get('desk-mode-ai').fire('click');
      assert.equal(get('advisor-unread').hidden, true);
      assert.equal(get('advisor-thread').hidden, false);
      update(snapshot, 'Connection lost');
      assert.equal(get('advisor-messages').children[3].dataset.stale, 'true');
      assert.equal(get('advisor-status').textContent, 'AI offline');
      assert.equal(get('advisor-messages').children.length, 5);
    });

    test('available chat sends order-like text only to the advisor and shows job status separately', async (context) => {
      const doc = commandDeskDocument();
      const get = (id) => doc.getElementById(id);
      const update = startCommandDesk(doc);
      update({ ...snapshotFixture, advisor: { ...advisorFixture, status: 'waiting' } });
      const { promise, resolve } = Promise.withResolvers();
      const fetchMock = context.mock.method(globalThis, 'fetch', () => promise);
      get('command-input').value = 'show hedge';
      await get('desk-mode-ai').fire('click');
      get('command-input').value = '  cover 0.01 BTC  ';
      await get('command-input').fire('input');
      assert.equal(get('command-run').disabled, false);
      const sending = get('command-form').fire('submit');
      const [[path, options]] = fetchMock.mock.calls.map((call) => call.arguments);
      const request = JSON.parse(options.body);
      assert.equal(path, '/api/live/advisor/messages');
      assert.equal(options.method, 'POST');
      assert.equal(options.headers['X-Control-Token'], 'test-token');
      assert.equal(request.message, 'cover 0.01 BTC');
      assert.match(request.request_id, /^[a-f0-9-]{36}$/);
      assert.equal(get('desk-mode-commands').disabled, true);
      assert.equal(get('desk-mode-ai').disabled, true);
      await get('desk-mode-commands').fire('click');
      await get('command-form').fire('submit');
      resolve({ json: async () => ({ id: request.request_id, status: 'done', message: 'Reply posted.' }) });
      await sending;
      assert.equal(fetchMock.mock.calls.length, 1);
      assert.equal(get('command-desk').dataset.deskMode, 'ai');
      assert.equal(get('advisor-request').textContent, 'Advisor reply ready.');
      assert.equal(get('advisor-messages').children.length, 0);
      assert.equal(get('command-result-message').textContent, '');
      await get('desk-mode-commands').fire('click');
      assert.equal(get('command-input').value, 'show hedge');
      assert.equal(get('advisor-request').hidden, true);
    });

    test('advisor details show provider data and usage alongside the availability reason', async () => {
      const doc = commandDeskDocument();
      const get = (id) => doc.getElementById(id);
      const update = startCommandDesk(doc);
      const disclosure = 'OpenRouter receives sanitized positions, Greeks, P&L, margin and chat. Credentials and account IDs stay private.';
      const advisor = {
        ...advisorFixture, status: 'waiting', chat_available: false, reason: 'Waiting for a fresh account snapshot.',
        disclosure, requests_in_hour: 2, max_calls_per_hour: 8, last_latency_ms: 215, prompt_tokens: 110, completion_tokens: null,
      };
      update({ ...snapshotFixture, advisor });
      await get('desk-mode-ai').fire('click');
      assert.equal(get('advisor-status').textContent, 'AI waiting');
      assert.equal(get('advisor-provider').textContent, 'OpenRouter · test/model');
      assert.equal(get('advisor-disclosure').textContent, disclosure);
      assert.equal(get('advisor-requests').textContent, '2 / 8');
      assert.equal(get('advisor-latency').textContent, '215 ms');
      assert.equal(get('advisor-tokens').textContent, '110 / Unknown');
      assert.equal(get('advisor-cost').textContent, 'Unknown');
      assert.equal(get('advisor-reason').textContent, advisor.reason);
      get('command-input').value = 'Review my risk';
      await get('command-input').fire('input');
      assert.equal(get('command-run').disabled, true);
      update({ ...snapshotFixture, advisor: { ...advisor, status: 'live', cost_usd: 0, chat_available: true } });
      assert.equal(get('advisor-cost').textContent, '$0.00');
      assert.equal(get('command-run').disabled, false);
      get('command-input').value = '€'.repeat(668);
      await get('command-input').fire('input');
      assert.equal(get('command-run').disabled, true);
      assert.match(get('advisor-draft-note').textContent, /2,000 UTF-8 bytes/);
      get('command-input').value = '\u007f';
      await get('command-input').fire('input');
      assert.equal(get('command-run').disabled, true);
      assert.match(get('advisor-draft-note').textContent, /control characters/);
      get('command-input').value = 'Review my risk';
      update({ ...snapshotFixture, advisor: advisorFixture }, 'Lost connection');
      assert.equal(get('command-run').disabled, true);
      assert.equal(get('advisor-reason').textContent, 'Lost connection');
    });

    test('advisor snapshots cap displayed history and ignore unsupported schemas', () => {
      const doc = commandDeskDocument();
      const get = (id) => doc.getElementById(id);
      const update = startCommandDesk(doc);
      const messages = Array.from({ length: 60 }, (_, index) => ({
        id: String(index), role: 'assistant', body: `Opinion ${index}`, stale: false,
      }));
      update({ ...snapshotFixture, advisor: { ...advisorFixture, messages } });
      assert.equal(get('advisor-messages').children.length, 50);
      assert.equal(get('advisor-unread').textContent, '50');
      assert.equal(get('advisor-messages').children[0].children[1].textContent, 'Opinion 10');
      update({ ...snapshotFixture, advisor: { ...advisorFixture, schema_version: 2, messages } });
      assert.equal(get('advisor-messages').children.length, 0);
      assert.equal(get('advisor-unread').hidden, true);
    });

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
        displayed_ask_btc: 3, outright_ask_btc: 0.1, clip_quantity: 0.01, net_pnl: 52, net_liquidation_pnl: 46, recovery_target: 45, provisional_recovery: 49,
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
        assert.equal(get('displayed').textContent, '3');
        assert.equal(get('outright').textContent, '0.1');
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
        for (const field of ['displayed', 'outright', 'net-pnl', 'liquidation-pnl', 'recovery-target', 'provisional-recovery', 'clip-quantity', 'clip-pnl',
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
        control: { ...snapshotFixture.control, cover_available: true,
          auto_exits: { ...snapshotFixture.control.auto_exits, available: true } },
        hedge: { shadow_exit: { orders_enabled: false } },
      };
      const parse = (snapshot) => parseSnapshot(JSON.stringify(snapshot));
      assert.equal(parse(manual).hedge.shadow_exit.orders_enabled, false);
      assert.equal(parse({ ...snapshotFixture, demo: true }).control.cover_available, false);
      const armed = { ...manual, automatic_orders_enabled: true,
        control: { ...manual.control, cover_available: false,
          auto_exits: { ...manual.control.auto_exits, armed: true } } };
      assert.equal(parse(armed).control.auto_exits.armed, true);
      assert.equal(parse(armed).control.cover_available, false);
      for (const snapshot of [
        { ...manual, demo: true },
        { ...manual, orders_enabled: false },
        { ...manual, automatic_orders_enabled: true },
        { ...manual, control: { ...manual.control, token: '' } },
        { ...manual, control: { ...manual.control, auto_exits: { ...manual.control.auto_exits, armed: true } } },
        { ...manual, control: { ...manual.control, auto_exits: { ...manual.control.auto_exits, attempts: -1 } } },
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

    test('auto exit controls use the exact command phrases and never repeat a POST', async (context) => {
      const calls = [];
      context.mock.method(globalThis, 'fetch', async (path, options) => {
        calls.push([path, options]);
        return { json: async () => ({ id: JSON.parse(options.body).request_id, status: 'done', message: 'Updated', is_order: false, section: null }) };
      });
      for (const [index, command] of ['auto exits on', 'auto exits off'].entries()) {
        const receipt = await runCommand(command, `auto-${index}`, 'test-token', () => {}, async () => {});
        assert.equal(receipt.status, 'done');
      }
      assert.deepEqual(calls.map(([, options]) => JSON.parse(options.body).command), ['auto exits on', 'auto exits off']);
      assert.equal(calls.filter(([, options]) => options.method === 'POST').length, 2);
      assert.deepEqual(calls.map(([, options]) => options.method), ['POST', 'POST']);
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
      assert.equal(fetchMock.mock.calls.length, 1 + REQUEST_LOOKUP_ATTEMPTS);
      assert.ok(fetchMock.mock.calls.slice(1).every((call) => call.arguments[0] === `/api/live/commands/${id}`));
    });

    test('a timed-out chat POST looks up the original request through to completion', async (context) => {
      const id = '73bfbf25-0cbe-4158-9d3e-bb03d160eab3';
      const progress = [];
      const statuses = ['queued', 'running', 'done'];
      const fetchMock = context.mock.method(globalThis, 'fetch', async (path, options) => {
        if (options.method === 'POST') throw new DOMException('Timed out', 'TimeoutError');
        return { json: async () => ({ id, status: statuses.shift(), message: 'Job status' }) };
      });
      const receipt = await sendAdvisorMessage('Review my risk', id, 'test-token', (result) => progress.push(result.status), async () => {});
      assert.equal(receipt.status, 'done');
      assert.deepEqual(progress, ['checking', 'queued', 'running']);
      const calls = fetchMock.mock.calls.map((call) => call.arguments);
      const path = '/api/live/advisor/messages';
      assert.deepEqual(calls.map(([url]) => url), [path, ...Array(3).fill(`${path}/${id}`)]);
      assert.deepEqual(calls.map(([, options]) => options.method ?? 'GET'), ['POST', 'GET', 'GET', 'GET']);
      assert.deepEqual(JSON.parse(calls[0][1].body), { message: 'Review my risk', request_id: id });
      assert.ok(calls.every(([, options]) => options.headers['X-Control-Token'] === 'test-token'));
    });

    test('chat receipt validation bounds malformed lookups and preserves terminal failures', async (context) => {
      const id = '18eae5bc-3c33-4ea2-8214-464b2b893260';
      const malformed = [
        { id, status: 'filled', message: 'Invalid chat status' },
        { id: 'other', status: 'done', message: 'Wrong request' },
        { id, status: 'done', message: null },
        null,
      ];
      const fetchMock = context.mock.method(globalThis, 'fetch', async () => ({ json: async () => malformed.shift() }));
      const receipt = await sendAdvisorMessage('Review my risk', id, 'test-token', () => {}, async () => {});
      assert.equal(receipt.status, 'unknown');
      assert.equal(fetchMock.mock.calls.length, 1 + REQUEST_LOOKUP_ATTEMPTS);
      const failure = { id, status: 'failed', message: 'The provider could not generate a reply.' };
      malformed.push(failure);
      assert.equal(await sendAdvisorMessage('Review my risk', id, 'test-token', () => {}, async () => {}), failure);
      assert.equal(fetchMock.mock.calls.length, 2 + REQUEST_LOOKUP_ATTEMPTS);
    });
  }
}
