//! Bounded advisory-only background work. No exchange or order authority is held here.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

use crate::advisor_context::{self, Advice, Context};
use crate::advisor_provider::{Client, Completion, Config};
use crate::episode_journal::Journal;

const HISTORY: usize = 50;
const JOBS: usize = 128;
const QUEUE: usize = 4;
const HOUR_MS: u64 = 3_600_000;
pub(crate) const DISCLOSURE: &str = "OpenRouter receives selected positions, Greeks, P&L, margin, available hedge evidence, recent public headlines, optional SoSoValue ETF flows and your chat. Credentials, account/order IDs and raw fills are excluded. Advisory only; AI cannot submit orders.";

#[derive(Clone)]
pub(crate) struct Advisor(Arc<Inner>);

struct Inner {
    etf: Option<crate::sosovalue::Feed>,
    settings: Settings,
    state: Mutex<State>,
    sender: Option<mpsc::Sender<Work>>,
    audit: Option<Arc<Mutex<Journal>>>,
}

#[derive(Clone)]
struct Settings {
    model: Option<String>,
    max_calls: u32,
    cooldown_ms: u64,
    ttl_ms: u64,
    auto_enabled: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: None,
            max_calls: 12,
            cooldown_ms: 300_000,
            ttl_ms: 120_000,
            auto_enabled: true,
        }
    }
}

#[derive(Default)]
struct State {
    enabled: bool,
    storage_failed: bool,
    provider_blocked: bool,
    reason: Option<String>,
    current: Option<Context>,
    scope: Option<String>,
    auto_baseline: Option<Context>,
    last_auto_ms: Option<u64>,
    attempts: VecDeque<(u64, bool)>,
    issued: BTreeSet<String>,
    jobs: BTreeMap<String, Job>,
    messages: VecDeque<Message>,
    pending: usize,
    last_latency_ms: Option<u64>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    cost_usd: Option<f64>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    id: String,
    role: String,
    title: String,
    body: String,
    severity: String,
    trigger: String,
    created_wall_ms: u64,
    as_of_wall_ms: u64,
    expires_wall_ms: u64,
    model: Option<String>,
    stance: Option<String>,
    evidence_keys: Vec<String>,
    scope: String,
    exposure_key: String,
    #[serde(skip)]
    basis: Option<Context>,
}

#[derive(Clone, Serialize)]
pub(crate) struct Job {
    pub(crate) id: String,
    pub(crate) status: String,
    pub(crate) message: String,
    #[serde(skip)]
    question: Option<String>,
}

impl Job {
    fn new(id: &str, status: &str, message: &str, question: Option<String>) -> Self {
        Self {
            id: id.into(),
            status: status.into(),
            message: message.into(),
            question,
        }
    }
}

#[derive(Clone)]
struct Work {
    id: String,
    scope: String,
    context: Context,
    question: Option<String>,
    trigger: String,
    created_ms: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Record {
    Request {
        id: String,
        scope: String,
        created_ms: u64,
        automatic: bool,
        context_key: String,
        context: Value,
        question: Option<String>,
        trigger: String,
        model: String,
    },
    Reply {
        message: Box<Message>,
        latency_ms: u64,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        cost_usd: Option<f64>,
    },
    End {
        id: String,
        status: String,
        reason: String,
    },
}

pub(crate) fn wall_ms() -> Option<u64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|duration| u64::try_from(duration.as_millis()).ok())
}

impl Advisor {
    pub(crate) fn configured(&self) -> bool {
        self.0.sender.is_some()
    }
    pub(crate) fn disabled(reason: &str) -> Self {
        Self(Arc::new(Inner {
            etf: None,
            settings: Settings::default(),
            state: Mutex::new(State {
                reason: Some(reason.into()),
                ..State::default()
            }),
            sender: None,
            audit: None,
        }))
    }

    pub(crate) async fn start(
        mut config: Config,
        path: PathBuf,
        stopped: watch::Receiver<bool>,
    ) -> (Self, Option<tokio::task::JoinHandle<()>>) {
        let settings = Settings {
            model: Some(config.model.clone()),
            max_calls: config.max_calls_per_hour,
            cooldown_ms: config.cooldown_secs.saturating_mul(1000),
            ttl_ms: config.advice_ttl_secs.saturating_mul(1000),
            auto_enabled: config.auto_enabled,
        };
        let soso_key = config.soso_key.take();
        let client = match Client::new(config) {
            Ok(client) => Arc::new(client),
            Err(reason) => return (Self::disabled(reason), None),
        };
        let opened = tokio::task::spawn_blocking(move || Journal::open(&path)).await;
        let (journal, records) = match opened {
            Ok(Ok(opened)) => opened,
            _ => {
                return (
                    Self::disabled(
                        "AI audit journal unavailable; check its private file, permissions and writer.",
                    ),
                    None,
                );
            }
        };
        let state = match restore(records) {
            Ok(state) => state,
            Err(reason) => return (Self::disabled(reason), None),
        };
        let (sender, receiver) = mpsc::channel(QUEUE);
        let advisor = Self(Arc::new(Inner {
            etf: soso_key.and_then(crate::sosovalue::Feed::start),
            settings,
            state: Mutex::new(state),
            sender: Some(sender),
            audit: Some(Arc::new(Mutex::new(journal))),
        }));
        let worker_advisor = advisor.clone();
        let worker = tokio::spawn(run(
            worker_advisor,
            receiver,
            stopped,
            move |data, question, conversation| {
                let client = client.clone();
                async move {
                    client
                        .complete(&data, question.as_deref(), &conversation)
                        .await
                }
            },
        ));
        (advisor, Some(worker))
    }

    /// Feed a cheap snapshot from the service clock; network/disk work is elsewhere.
    pub(crate) fn observe(&self, source: Option<(Value, String, u64)>, now: u64) {
        let built = source.map(|(view, scope, generation)| {
            advisor_context::build(&view, &scope, generation, now).map(|mut context| {
                if let Some(flows) = self.0.etf.as_ref().and_then(|feed| feed.snapshot(now)) {
                    context.add_etf_flows(flows);
                }
                (scope, context)
            })
        });
        let automatic = {
            let Ok(mut state) = self.0.state.lock() else {
                return;
            };
            if !state.enabled || state.storage_failed || state.provider_blocked {
                return;
            }
            match built {
                Some(Ok((scope, context))) => {
                    if state.current.is_none() {
                        state.reason = None;
                    }
                    if state.scope.as_ref() != Some(&scope) {
                        state.auto_baseline = None;
                    }
                    state.scope = Some(scope);
                    let trigger = match &state.auto_baseline {
                        Some(previous) => advisor_context::changed(previous, &context),
                        None if context.data["positions"]
                            .as_array()
                            .is_some_and(|rows| !rows.is_empty()) =>
                        {
                            Some("portfolio_available")
                        }
                        None => None,
                    };
                    state.current = Some(context);
                    trigger.filter(|_| {
                        self.0.settings.auto_enabled
                            && state.pending == 0
                            && state.last_auto_ms.is_none_or(|at| {
                                now.checked_sub(at)
                                    .is_some_and(|age| age >= self.0.settings.cooldown_ms)
                            })
                    })
                }
                Some(Err(reason)) => {
                    state.current = None;
                    state.reason = Some(reason.into());
                    None
                }
                None => {
                    state.current = None;
                    state.reason =
                        Some("Waiting for fresh, reconciled portfolio and activity data.".into());
                    None
                }
            }
        };
        if let Some(trigger) = automatic {
            let mut bytes = [0_u8; 16];
            if SystemRandom::new().fill(&mut bytes).is_ok() {
                let id: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
                let _ = self.reserve(&id, None, trigger, now);
            }
        }
    }

    pub(crate) fn submit(&self, id: &str, question: &str, now: u64) -> Job {
        if !crate::control_execution::valid_request_id(id) {
            return Job::new(id, "rejected", "Invalid request ID.", None);
        }
        if question.trim().is_empty()
            || question.len() > 2000
            || question
                .chars()
                .any(|c| c.is_control() && !matches!(c, '\n' | '\t'))
        {
            return Job::new(
                id,
                "rejected",
                "Enter a message of at most 2000 UTF-8 bytes.",
                None,
            );
        }
        if ["sk-or-", "-----BEGIN", "PRIVATE KEY", "Bearer "]
            .iter()
            .any(|marker| question.contains(marker))
        {
            return Job::new(
                id,
                "rejected",
                "Do not include credentials, API tokens or private keys in chat.",
                None,
            );
        }
        self.reserve(id, Some(question.to_owned()), "operator_question", now)
    }

    fn reserve(&self, id: &str, question: Option<String>, trigger: &str, now: u64) -> Job {
        let Ok(mut state) = self.0.state.lock() else {
            return Job::new(id, "failed", "AI state unavailable.", question);
        };
        let key = canonical(id);
        if let Some(job) = state.jobs.get(&key) {
            let mut reply = job.clone();
            reply.id = id.to_owned();
            if reply.question != question {
                return Job::new(
                    id,
                    "rejected",
                    "Request ID belongs to a different message.",
                    question,
                );
            }
            return reply;
        }
        if state.issued.contains(&key) {
            return Job::new(
                id,
                "unknown",
                "This request was already recorded; it will not be sent again.",
                question,
            );
        }
        let Some(sender) = &self.0.sender else {
            return Job::new(
                id,
                "rejected",
                state.reason.as_deref().unwrap_or("AI is disabled."),
                question,
            );
        };
        if !state.enabled || state.storage_failed {
            return Job::new(id, "failed", "AI audit storage is unavailable.", question);
        }
        if state.provider_blocked {
            return Job::new(
                id,
                "rejected",
                state
                    .reason
                    .as_deref()
                    .unwrap_or("AI provider unavailable; check configuration and restart."),
                question,
            );
        }
        let Some(context) = state.current.clone().filter(|context| {
            now.checked_sub(context.as_of_wall_ms)
                .is_some_and(|age| age < 5000)
        }) else {
            return Job::new(
                id,
                "rejected",
                "Waiting for fresh portfolio context.",
                question,
            );
        };
        if state.attempts.back().is_some_and(|(at, _)| now < *at) {
            return Job::new(id, "rejected", "AI request clock is unavailable.", question);
        }
        let automatic = question.is_none();
        let count = count_attempts(&state, now, false);
        let auto_count = count_attempts(&state, now, true);
        if count >= self.0.settings.max_calls as usize
            || automatic && auto_count >= (self.0.settings.max_calls / 2).max(1) as usize
        {
            return Job::new(
                id,
                "rejected",
                "AI hourly request budget reached. No provider request sent.",
                question,
            );
        }
        if state.jobs.len() >= JOBS {
            if let Some(removable) = state
                .jobs
                .iter()
                .find(|(_, job)| !matches!(job.status.as_str(), "queued" | "running"))
                .map(|(key, _)| key.clone())
            {
                state.jobs.remove(&removable);
            } else {
                return Job::new(id, "rejected", "AI request queue is busy.", question);
            }
        }
        let work = Work {
            id: key.clone(),
            scope: state.scope.clone().unwrap_or_default(),
            context: context.clone(),
            question: question.clone(),
            trigger: trigger.into(),
            created_ms: now,
        };
        if sender.try_send(work).is_err() {
            return Job::new(id, "rejected", "AI request queue is busy.", question);
        }
        let job = Job::new(
            id,
            "queued",
            "AI analysis queued. Advisory only; no order will be submitted.",
            question,
        );
        state.jobs.insert(key.clone(), job.clone());
        state.issued.insert(key);
        state.pending += 1;
        while state
            .attempts
            .front()
            .is_some_and(|(at, _)| now.saturating_sub(*at) >= HOUR_MS)
        {
            state.attempts.pop_front();
        }
        state.attempts.push_back((now, automatic));
        state.last_auto_ms = Some(now);
        state.auto_baseline = Some(context);
        job
    }

    pub(crate) fn lookup(&self, id: &str) -> Option<Job> {
        let state = self.0.state.lock().ok()?;
        state.jobs.get(&canonical(id)).cloned().map(|mut job| {
            job.id = id.to_owned();
            job
        })
    }

    pub(crate) fn view(&self, now: u64) -> Value {
        let Ok(state) = self.0.state.lock() else {
            return json!({"schema_version":1,"status":"error","chat_available":false,"reason":"AI state unavailable.","messages":[]});
        };
        let fresh = state.current.as_ref().is_some_and(|context| {
            now.checked_sub(context.as_of_wall_ms)
                .is_some_and(|age| age < 5000)
        });
        let budget = count_attempts(&state, now, false) < self.0.settings.max_calls as usize;
        let ready = state.enabled && !state.storage_failed && !state.provider_blocked && fresh;
        let reason = if state.provider_blocked || state.storage_failed {
            state.reason.as_deref()
        } else if !budget {
            Some("AI hourly request budget reached.")
        } else if !fresh && state.enabled {
            Some("Waiting for fresh, reconciled portfolio and activity data.")
        } else {
            state.reason.as_deref()
        };
        let messages: Vec<Value> = state.messages.iter().filter(|message| state.scope.as_ref()==Some(&message.scope)).map(|message| {
            json!({"id":message.id,"role":message.role,"title":message.title,"body":message.body,"severity":message.severity,"trigger":message.trigger,
                "created_wall_ms":message.created_wall_ms,"as_of_wall_ms":message.as_of_wall_ms,"expires_wall_ms":message.expires_wall_ms,
                "model":message.model,"stance":message.stance,"evidence_keys":message.evidence_keys,
                "stale":message.role=="assistant" && (!ready || now>=message.expires_wall_ms || message.basis.as_ref().is_none_or(|basis|state.current.as_ref().is_none_or(|context|!advisor_context::compatible(basis,context))))})
        }).collect();
        json!({"schema_version":1,"status":if !state.enabled {"disabled"} else if state.storage_failed || state.provider_blocked {"error"} else if !fresh {"waiting"} else {"live"},
            "chat_available":ready && budget && self.0.sender.as_ref().is_some_and(|sender|sender.capacity()>0),"reason":reason,"model":self.0.settings.model,
            "provider":"OpenRouter","disclosure":DISCLOSURE,"requests_in_hour":count_attempts(&state,now,false),"max_calls_per_hour":self.0.settings.max_calls,
            "last_latency_ms":state.last_latency_ms,"prompt_tokens":state.prompt_tokens,"completion_tokens":state.completion_tokens,"cost_usd":state.cost_usd,"messages":messages})
    }
}

fn canonical(id: &str) -> String {
    id.replace('-', "").to_ascii_lowercase()
}
fn count_attempts(state: &State, now: u64, automatic: bool) -> usize {
    state
        .attempts
        .iter()
        .filter(|(at, auto)| {
            now.checked_sub(*at).is_none_or(|age| age < HOUR_MS) && (!automatic || *auto)
        })
        .count()
}

fn restore(records: Vec<Value>) -> Result<State, &'static str> {
    let mut state = State {
        enabled: true,
        ..State::default()
    };
    let mut pending_replies = BTreeMap::new();
    for value in records {
        let record: Record =
            serde_json::from_value(value).map_err(|_| "AI audit record schema is invalid.")?;
        match record {
            Record::Request {
                id,
                scope,
                created_ms,
                automatic,
                context_key,
                context,
                question,
                ..
            } => {
                state.issued.insert(id.clone());
                state.attempts.push_back((created_ms, automatic));
                state.last_auto_ms = Some(state.last_auto_ms.unwrap_or_default().max(created_ms));
                if let Some(question) = question {
                    push_message(
                        &mut state,
                        Message {
                            id: format!("{id}-user"),
                            role: "user".into(),
                            title: "You".into(),
                            body: question,
                            severity: "info".into(),
                            trigger: "operator_question".into(),
                            created_wall_ms: created_ms,
                            as_of_wall_ms: context["as_of_wall_ms"].as_u64().unwrap_or(created_ms),
                            expires_wall_ms: created_ms,
                            model: None,
                            stance: None,
                            evidence_keys: vec![],
                            scope,
                            exposure_key: context_key,
                            basis: None,
                        },
                    );
                }
            }
            Record::Reply {
                message,
                latency_ms,
                prompt_tokens,
                completion_tokens,
                cost_usd,
            } => {
                if pending_replies.len() >= JOBS {
                    pending_replies.pop_first();
                }
                pending_replies.insert(message.id.clone(), *message);
                state.last_latency_ms = Some(latency_ms);
                state.prompt_tokens = prompt_tokens;
                state.completion_tokens = completion_tokens;
                state.cost_usd = cost_usd;
            }
            Record::End { id, status, .. } => {
                if let Some(message) = pending_replies.remove(&id)
                    && status == "done"
                {
                    push_message(&mut state, message);
                }
                state.issued.insert(id);
            }
        }
    }
    Ok(state)
}

fn push_message(state: &mut State, message: Message) {
    if state.messages.len() == HISTORY {
        state.messages.pop_front();
    }
    state.messages.push_back(message);
}

async fn append(advisor: &Advisor, record: Record) -> Result<(), &'static str> {
    let audit = advisor
        .0
        .audit
        .clone()
        .ok_or("AI audit journal unavailable.")?;
    let value = serde_json::to_value(record).map_err(|_| "AI audit encoding failed.")?;
    let written = tokio::task::spawn_blocking(move || {
        audit
            .lock()
            .map_err(|_| ())
            .and_then(|mut journal| journal.append(&value).map_err(|_| ()))
    })
    .await;
    if !matches!(written, Ok(Ok(()))) {
        if let Ok(mut state) = advisor.0.state.lock() {
            state.storage_failed = true;
            state.current = None;
            state.reason = Some("AI audit storage failed; provider requests stopped.".into());
        }
        return Err("AI audit storage failed; provider requests stopped.");
    }
    Ok(())
}

async fn finish(advisor: &Advisor, work: &Work, status: &str, reason: &str) {
    let durable = append(
        advisor,
        Record::End {
            id: work.id.clone(),
            status: status.into(),
            reason: reason.into(),
        },
    )
    .await;
    let (status, reason) = if durable.is_err() {
        (
            "failed",
            "AI audit storage failed; provider requests stopped.",
        )
    } else {
        (status, reason)
    };
    if let Ok(mut state) = advisor.0.state.lock() {
        state.pending = state.pending.saturating_sub(1);
        if let Some(job) = state.jobs.get_mut(&work.id) {
            job.status = status.into();
            job.message = reason.into();
        }
        if status == "failed" {
            state.reason = Some(reason.into());
        }
    }
}

fn valid_state(state: &State, work: &Work, now: u64, ttl: u64) -> bool {
    !state.storage_failed
        && !state.provider_blocked
        && state.scope.as_ref() == Some(&work.scope)
        && state.current.as_ref().is_some_and(|current| {
            now.checked_sub(current.as_of_wall_ms)
                .is_some_and(|age| age < 5000)
                && advisor_context::compatible(&work.context, current)
        })
        && now
            .checked_sub(work.created_ms)
            .is_some_and(|age| age < ttl)
}

fn still_current(advisor: &Advisor, work: &Work, now: u64) -> bool {
    advisor
        .0
        .state
        .lock()
        .is_ok_and(|state| valid_state(&state, work, now, advisor.0.settings.ttl_ms))
}

async fn run<P, F>(
    advisor: Advisor,
    mut receiver: mpsc::Receiver<Work>,
    mut stopped: watch::Receiver<bool>,
    mut complete: P,
) where
    P: FnMut(Value, Option<String>, Vec<Value>) -> F + Send,
    F: Future<Output = Result<Completion, &'static str>> + Send,
{
    loop {
        let work = tokio::select! {_ = stopped.wait_for(|stop|*stop)=>return, work=receiver.recv()=>{let Some(work)=work else{return};work}};
        let Some(now) = wall_ms() else {
            finish(&advisor, &work, "discarded", "AI clock unavailable.").await;
            continue;
        };
        if !still_current(&advisor, &work, now) {
            finish(
                &advisor,
                &work,
                "discarded",
                "Portfolio context changed or expired before analysis.",
            )
            .await;
            continue;
        }
        let record = Record::Request {
            id: work.id.clone(),
            scope: work.scope.clone(),
            created_ms: work.created_ms,
            automatic: work.question.is_none(),
            context_key: work.context.exposure_key.clone(),
            context: work.context.data.clone(),
            question: work.question.clone(),
            trigger: work.trigger.clone(),
            model: advisor.0.settings.model.clone().unwrap_or_default(),
        };
        if let Err(reason) = append(&advisor, record).await {
            finish(&advisor, &work, "failed", reason).await;
            continue;
        }
        if !still_current(&advisor, &work, wall_ms().unwrap_or(u64::MAX)) {
            finish(
                &advisor,
                &work,
                "discarded",
                "Portfolio changed before provider request.",
            )
            .await;
            continue;
        }
        let conversation = {
            let Ok(mut state) = advisor.0.state.lock() else {
                return;
            };
            let history=state.messages.iter().rev().filter(|message|message.scope==work.scope && now<message.expires_wall_ms && message.basis.as_ref().is_some_and(|basis|advisor_context::compatible(basis,&work.context))).take(4).map(|message|json!({"role":message.role,"content":message.body.chars().take(500).collect::<String>()})).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>();
            if let Some(job) = state.jobs.get_mut(&work.id) {
                job.status = "running".into();
                job.message = "AI is analyzing the recorded portfolio context.".into();
            }
            if let Some(question) = &work.question {
                push_message(
                    &mut state,
                    Message {
                        id: format!("{}-user", work.id),
                        role: "user".into(),
                        title: "You".into(),
                        body: question.clone(),
                        severity: "info".into(),
                        trigger: "operator_question".into(),
                        created_wall_ms: now,
                        as_of_wall_ms: work.context.as_of_wall_ms,
                        expires_wall_ms: work.created_ms.saturating_add(advisor.0.settings.ttl_ms),
                        model: None,
                        stance: None,
                        evidence_keys: vec![],
                        scope: work.scope.clone(),
                        exposure_key: work.context.exposure_key.clone(),
                        basis: Some(work.context.clone()),
                    },
                );
            }
            history
        };
        let result = tokio::select! {_ = stopped.wait_for(|stop|*stop)=>return, result=complete(work.context.data.clone(),work.question.clone(),conversation)=>result};
        let completion = match result {
            Ok(result) => result,
            Err(reason) => {
                if matches!(
                    reason,
                    "advisor_provider_auth" | "advisor_provider_payment_required"
                ) && let Ok(mut state) = advisor.0.state.lock()
                {
                    state.provider_blocked = true;
                }
                finish(&advisor, &work, "failed", provider_reason(reason)).await;
                continue;
            }
        };
        let advice = match advisor_context::validate_reply(&completion.content, &work.context) {
            Ok(advice) => advice,
            Err(reason) => {
                finish(&advisor, &work, "failed", reason).await;
                continue;
            }
        };
        let Some(now) = wall_ms() else {
            finish(&advisor, &work, "discarded", "AI clock unavailable.").await;
            continue;
        };
        if !still_current(&advisor, &work, now) {
            finish(
                &advisor,
                &work,
                "discarded",
                "Portfolio context changed while AI was thinking; outdated advice was discarded.",
            )
            .await;
            continue;
        }
        let message = message(&work, advice, &completion, now, advisor.0.settings.ttl_ms);
        let record = Record::Reply {
            message: Box::new(message.clone()),
            latency_ms: completion.latency_ms,
            prompt_tokens: completion.prompt_tokens,
            completion_tokens: completion.completion_tokens,
            cost_usd: completion.cost_usd,
        };
        if let Err(reason) = append(&advisor, record).await {
            finish(&advisor, &work, "failed", reason).await;
            continue;
        }
        let published = if let Ok(mut state) = advisor.0.state.lock() {
            if valid_state(
                &state,
                &work,
                wall_ms().unwrap_or(u64::MAX),
                advisor.0.settings.ttl_ms,
            ) {
                push_message(&mut state, message);
                state.last_latency_ms = Some(completion.latency_ms);
                state.prompt_tokens = completion.prompt_tokens;
                state.completion_tokens = completion.completion_tokens;
                state.cost_usd = completion.cost_usd;
                state.reason = None;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !published {
            finish(
                &advisor,
                &work,
                "discarded",
                "Portfolio changed before durable advice publication.",
            )
            .await;
            continue;
        }
        finish(
            &advisor,
            &work,
            "done",
            "AI reply recorded. Advisory only; no order submitted.",
        )
        .await;
    }
}

fn provider_reason(reason: &'static str) -> &'static str {
    match reason {
        "advisor_provider_auth" => {
            "OpenRouter rejected authorization. Update OPENROUTER_API_KEY locally and restart the bot. AI requests are paused."
        }
        "advisor_provider_payment_required" => {
            "OpenRouter requires account credit. Check provider billing and restart the bot. AI requests are paused."
        }
        "advisor_provider_rate_limit" => {
            "OpenRouter rate limit reached. This request was not retried."
        }
        "advisor_provider_timeout" => {
            "OpenRouter response timed out. The request will not be sent again automatically."
        }
        "advisor_provider_transport" => {
            "Could not reach OpenRouter. The request will not be sent again automatically."
        }
        "advisor_response_incomplete" => {
            "OpenRouter did not complete a valid reply within the output budget."
        }
        _ => {
            "OpenRouter did not return acceptable structured advice. No reply was published or retried."
        }
    }
}

fn message(work: &Work, advice: Advice, completion: &Completion, now: u64, ttl: u64) -> Message {
    let mut body = advice.body;
    for scenario in advice.scenarios {
        body.push_str(&format!(
            "\n\nIf {}: {}",
            scenario.condition, scenario.consequence
        ));
    }
    if !advice.uncertainties.is_empty() {
        body.push_str(&format!(
            "\n\nUncertainty: {}",
            advice.uncertainties.join("; ")
        ));
    }
    Message {
        id: work.id.clone(),
        role: "assistant".into(),
        title: advice.title,
        body,
        severity: advice.severity,
        trigger: work.trigger.clone(),
        created_wall_ms: now,
        as_of_wall_ms: work.context.as_of_wall_ms,
        expires_wall_ms: work.created_ms.saturating_add(ttl),
        model: Some(completion.model.clone()),
        stance: Some(advice.stance),
        evidence_keys: advice.evidence_keys,
        scope: work.scope.clone(),
        exposure_key: work.context.exposure_key.clone(),
        basis: Some(work.context.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const ID: &str = "12345678-1234-1234-1234-123456789abc";

    fn context() -> Context {
        Context {
            data: json!({"as_of_wall_ms":wall_ms().unwrap(),"positions":[],"greeks":{"delta":0.1}}),
            exposure_key: "exposure-one".into(),
            as_of_wall_ms: wall_ms().unwrap(),
            delta: Some(0.1),
            margin_pct: Some(10.0),
            pnl: Some(0.0),
            evidence_keys: vec!["positions".into(), "greeks.delta".into()],
        }
    }

    fn completion() -> Completion {
        Completion {
            content: json!({"title":"Review exposure","body":"The observed delta is positive; technical evidence is unavailable.","severity":"info","stance":"review_risk","evidence_keys":["greeks.delta"],"scenarios":[],"uncertainties":["Technical evidence unavailable."]}),
            model: "test/model".into(),
            latency_ms: 7,
            prompt_tokens: Some(10),
            completion_tokens: Some(20),
            cost_usd: None,
        }
    }

    fn harness(max_calls: u32) -> (Advisor, mpsc::Receiver<Work>, PathBuf) {
        let path = std::env::temp_dir().join(format!("advisor-test-{}-{}", std::process::id(), {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            SEQ.fetch_add(1, Ordering::Relaxed)
        }));
        let (journal, _) = Journal::open(&path).unwrap();
        let (sender, receiver) = mpsc::channel(QUEUE);
        let context = context();
        let state = State {
            enabled: true,
            current: Some(context),
            scope: Some("scope-one".into()),
            ..State::default()
        };
        let advisor = Advisor(Arc::new(Inner {
            etf: None,
            settings: Settings {
                model: Some("test/model".into()),
                max_calls,
                auto_enabled: false,
                ..Settings::default()
            },
            state: Mutex::new(state),
            sender: Some(sender),
            audit: Some(Arc::new(Mutex::new(journal))),
        }));
        (advisor, receiver, path)
    }

    async fn terminal(advisor: &Advisor) -> Job {
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                let job = advisor.lookup(ID).unwrap();
                if !matches!(job.status.as_str(), "queued" | "running") {
                    return job;
                }
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            }
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn successful_reply_is_durable_and_restart_preserves_budget_and_id() {
        let (advisor, receiver, path) = harness(1);
        let (stop, stopped) = watch::channel(false);
        let worker = tokio::spawn(run(advisor.clone(), receiver, stopped, |_, _, _| async {
            Ok(completion())
        }));
        assert_eq!(
            advisor
                .submit(ID, "Review my hedge", wall_ms().unwrap())
                .status,
            "queued"
        );
        assert_eq!(terminal(&advisor).await.status, "done");
        let view = advisor.view(wall_ms().unwrap());
        assert_eq!(view["messages"][1]["stale"], false);
        assert!(view["cost_usd"].is_null());
        assert_eq!(
            advisor
                .submit(ID, "Review my hedge", wall_ms().unwrap())
                .status,
            "done"
        );
        assert_eq!(
            advisor
                .submit(ID, "Different question", wall_ms().unwrap())
                .status,
            "rejected"
        );
        stop.send(true).unwrap();
        worker.await.unwrap();
        drop(advisor);
        let (journal, records) = Journal::open(&path).unwrap();
        let restored = restore(records).unwrap();
        assert!(restored.issued.contains(&canonical(ID)));
        assert_eq!(count_attempts(&restored, wall_ms().unwrap(), false), 1);
        assert!(
            restored
                .messages
                .iter()
                .all(|message| message.basis.is_none())
        );
        assert!(restored.last_auto_ms.is_some());
        drop(journal);
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn changed_exposure_while_model_thinks_discards_output() {
        let (advisor, receiver, path) = harness(2);
        let (stop, stopped) = watch::channel(false);
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let mut channels = Some((entered_tx, release_rx));
        let worker = tokio::spawn(run(advisor.clone(), receiver, stopped, move |_, _, _| {
            let (entered, release) = channels.take().unwrap();
            async move {
                entered.send(()).unwrap();
                release.await.unwrap();
                Ok(completion())
            }
        }));
        advisor.submit(ID, "Review", wall_ms().unwrap());
        entered_rx.await.unwrap();
        advisor
            .0
            .state
            .lock()
            .unwrap()
            .current
            .as_mut()
            .unwrap()
            .exposure_key = "new-manual-position".into();
        release_tx.send(()).unwrap();
        assert_eq!(terminal(&advisor).await.status, "discarded");
        assert!(
            advisor.view(wall_ms().unwrap())["messages"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m["role"] != "assistant")
        );
        stop.send(true).unwrap();
        worker.await.unwrap();
        drop(advisor);
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn journal_failure_prevents_any_provider_call() {
        let (advisor, receiver, path) = harness(2);
        // A rejected oversized record poisons the writer, simulating durable-storage failure.
        assert!(
            advisor
                .0
                .audit
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .append(&json!({"oversized":"x".repeat(300_000)}))
                .is_err()
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let (stop, stopped) = watch::channel(false);
        let worker = tokio::spawn(run(advisor.clone(), receiver, stopped, move |_, _, _| {
            observed.fetch_add(1, Ordering::Relaxed);
            async { Ok(completion()) }
        }));
        advisor.submit(ID, "Review", wall_ms().unwrap());
        assert_eq!(terminal(&advisor).await.status, "failed");
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(advisor.view(wall_ms().unwrap())["status"], "error");
        stop.send(true).unwrap();
        worker.await.unwrap();
        drop(advisor);
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn queue_budget_duplicate_and_secret_guards_do_not_resend() {
        let (advisor, mut receiver, path) = harness(1);
        assert_eq!(
            advisor
                .submit(ID, "sk-or-should-never-send", wall_ms().unwrap())
                .status,
            "rejected"
        );
        assert!(receiver.try_recv().is_err());
        assert_eq!(
            advisor.submit(ID, "Review", wall_ms().unwrap()).status,
            "queued"
        );
        assert_eq!(
            advisor.submit(ID, "Review", wall_ms().unwrap()).status,
            "queued"
        );
        assert_eq!(
            advisor
                .submit(
                    "22345678-1234-1234-1234-123456789abc",
                    "Second",
                    wall_ms().unwrap()
                )
                .status,
            "rejected"
        );
        assert!(receiver.try_recv().is_ok());
        assert!(receiver.try_recv().is_err());
        drop(advisor);
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn authorization_failure_pauses_requests_and_explains_recovery() {
        let (advisor, receiver, path) = harness(4);
        let (stop, stopped) = watch::channel(false);
        let worker = tokio::spawn(run(advisor.clone(), receiver, stopped, |_, _, _| async {
            Err("advisor_provider_auth")
        }));
        advisor.submit(ID, "Review", wall_ms().unwrap());
        let job = terminal(&advisor).await;
        assert_eq!(job.status, "failed");
        assert!(job.message.contains("OPENROUTER_API_KEY"));
        let view = advisor.view(wall_ms().unwrap());
        assert_eq!(view["status"], "error");
        assert_eq!(view["chat_available"], false);
        assert_eq!(
            advisor
                .submit(
                    "22345678-1234-1234-1234-123456789abc",
                    "Retry",
                    wall_ms().unwrap()
                )
                .status,
            "rejected"
        );
        assert_eq!(advisor.view(wall_ms().unwrap())["requests_in_hour"], 1);
        stop.send(true).unwrap();
        worker.await.unwrap();
        drop(advisor);
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn in_flight_request_is_durable_but_not_retried_after_stop() {
        let (advisor, receiver, path) = harness(2);
        let (stop, stopped) = watch::channel(false);
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let mut entered_tx = Some(entered_tx);
        let worker = tokio::spawn(run(advisor.clone(), receiver, stopped, move |_, _, _| {
            let entered = entered_tx.take().unwrap();
            async move {
                entered.send(()).unwrap();
                std::future::pending::<Result<Completion, &'static str>>().await
            }
        }));
        advisor.submit(ID, "Review", wall_ms().unwrap());
        entered_rx.await.unwrap();
        stop.send(true).unwrap();
        worker.await.unwrap();
        drop(advisor);
        let (journal, records) = Journal::open(&path).unwrap();
        let state = restore(records).unwrap();
        assert!(state.issued.contains(&canonical(ID)));
        assert_eq!(state.messages.len(), 1);
        drop(journal);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn discarded_durable_reply_is_not_restored_and_other_scopes_are_hidden() {
        let ctx = context();
        let work = Work {
            id: canonical(ID),
            scope: "scope-one".into(),
            context: ctx.clone(),
            question: None,
            trigger: "test".into(),
            created_ms: wall_ms().unwrap(),
        };
        let completed = completion();
        let advice = advisor_context::validate_reply(&completed.content, &ctx).unwrap();
        let msg = message(&work, advice, &completed, wall_ms().unwrap(), 120_000);
        let reply = serde_json::to_value(Record::Reply {
            message: Box::new(msg.clone()),
            latency_ms: 7,
            prompt_tokens: None,
            completion_tokens: None,
            cost_usd: None,
        })
        .unwrap();
        let end = serde_json::to_value(Record::End {
            id: work.id,
            status: "discarded".into(),
            reason: "changed".into(),
        })
        .unwrap();
        assert!(restore(vec![reply.clone()]).unwrap().messages.is_empty());
        assert!(restore(vec![reply, end]).unwrap().messages.is_empty());
        let advisor = Advisor::disabled("test");
        {
            let mut state = advisor.0.state.lock().unwrap();
            state.scope = Some("scope-two".into());
            push_message(&mut state, msg);
        }
        assert_eq!(advisor.view(wall_ms().unwrap())["messages"], json!([]));
    }
}
