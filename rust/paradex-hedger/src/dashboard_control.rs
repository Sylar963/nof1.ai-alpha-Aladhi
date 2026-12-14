//! Operator commands; only explicit manual testnet orders can execute.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::extract::{DefaultBodyLimit, Path as UrlPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::control_commands::{ControlCommand, ManualOrder, SUPPORTED_PHRASES};
use crate::control_execution::{self, ExecutionReply};
use crate::thalex_account::ThalexCredentials;

const MAX_COMMANDS: usize = 128;
type Runner = dyn Fn(&Path, &str, ManualOrder) -> ExecutionReply + Send + Sync;

#[derive(Clone)]
pub(crate) struct Controls(Arc<Inner>);

struct Inner {
    enabled: bool,
    receipts_dir: PathBuf,
    covers: control_execution::DeskCovers,
    token: String,
    jobs: Mutex<Jobs>,
    runner: Arc<Runner>,
}

#[derive(Default)]
struct Jobs {
    entries: BTreeMap<String, Job>,
    active: bool,
    uncertain: bool,
}

struct Job {
    command: ControlCommand,
    reply: Reply,
}

#[derive(Clone, Serialize)]
struct Reply {
    id: String,
    status: String,
    message: String,
    section: Option<&'static str>,
    is_order: bool,
}

impl Reply {
    fn new(
        id: &str,
        command: Option<ControlCommand>,
        status: &str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            id: id.to_owned(),
            status: status.to_owned(),
            message: message.into(),
            section: command.and_then(ControlCommand::section),
            is_order: command.is_some_and(ControlCommand::is_order),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommandRequest {
    command: String,
    request_id: String,
}

impl Controls {
    pub(crate) fn new(
        credentials: Option<Arc<ThalexCredentials>>,
        receipts_dir: PathBuf,
    ) -> crate::Result<Self> {
        let mut bytes = [0_u8; 32];
        SystemRandom::new()
            .fill(&mut bytes)
            .map_err(|_| "Could not initialize dashboard controls")?;
        Ok(Self(Arc::new(Inner {
            enabled: credentials.is_some(),
            covers: control_execution::DeskCovers::default(),
            receipts_dir,
            token: URL_SAFE_NO_PAD.encode(bytes),
            jobs: Mutex::new(Jobs::default()),
            runner: Arc::new(move |directory, id, order| match &credentials {
                Some(credentials) => control_execution::execute(credentials, directory, id, order),
                None => ExecutionReply {
                    status: "not_sent".into(),
                    message: "Testnet orders unavailable.".into(),
                },
            }),
        })))
    }

    pub(crate) fn covers(&self) -> control_execution::DeskCovers {
        self.0.covers.clone()
    }

    pub(crate) fn enabled(&self) -> bool {
        self.0.enabled
    }

    pub(crate) fn view(&self) -> Value {
        let reason = if !self.enabled() {
            Some(
                "Orders unavailable: start with a valid Thalex testnet environment file; demo cannot trade.",
            )
        } else {
            match self.0.jobs.lock() {
                Ok(jobs) if jobs.uncertain => Some(
                    "Earlier order outcome unknown. Check Thalex testnet before restarting controls.",
                ),
                Ok(jobs) if jobs.active => {
                    Some("An order is already running. Wait for its result.")
                }
                Ok(jobs)
                    if jobs.entries.len() >= MAX_COMMANDS
                        && jobs.entries.values().all(|job| job.command.is_order()) =>
                {
                    Some(
                        "Order command history is full. Restart the dashboard before requesting another order.",
                    )
                }
                Ok(_) => None,
                Err(_) => Some("Command state unavailable."),
            }
        };
        json!({"token": self.0.token, "cover_available": reason.is_none(), "reason": reason})
    }

    pub(crate) fn authorized(&self, headers: &HeaderMap) -> bool {
        headers
            .get("x-control-token")
            .and_then(|token| token.to_str().ok())
            == Some(self.0.token.as_str())
    }

    fn submit(&self, request: CommandRequest) -> Response {
        let id = request.request_id;
        if !control_execution::valid_request_id(&id) {
            return (
                StatusCode::BAD_REQUEST,
                Json(Reply::new(&id, None, "rejected", "Invalid request ID.")),
            )
                .into_response();
        }
        let command = match ControlCommand::parse(&request.command) {
            Ok(command) => command,
            Err(message) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(Reply::new(&id, None, "rejected", message)),
                )
                    .into_response();
            }
        };
        let Ok(mut jobs) = self.0.jobs.lock() else {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        };
        let key = key(&id);
        if let Some(job) = jobs.entries.get(&key) {
            if job.command != command {
                return (
                    StatusCode::CONFLICT,
                    Json(Reply::new(
                        &id,
                        Some(command),
                        "rejected",
                        "That request ID belongs to a different command.",
                    )),
                )
                    .into_response();
            }
            let mut reply = job.reply.clone();
            reply.id = id;
            return Json(reply).into_response();
        }
        // Order IDs remain reserved for this process, even if no receipt was created.
        // Only read commands may be evicted from the bounded in-memory history.
        let mut retain = true;
        if jobs.entries.len() >= MAX_COMMANDS {
            let removable = jobs
                .entries
                .iter()
                .find(|(_, job)| !job.command.is_order())
                .map(|(id, _)| id.clone());
            if let Some(id) = removable {
                jobs.entries.remove(&id);
            } else if !command.is_order() {
                // Reads cannot submit orders and remain usable when every reserved
                // history slot belongs to an earlier cover. Never evict those IDs.
                retain = false;
            } else {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(Reply::new(
                        &id,
                        Some(command),
                        "not_sent",
                        "Command history is full. No order sent.",
                    )),
                )
                    .into_response();
            }
        }
        let mut reply = Reply::new(&id, Some(command), "done", command.label());
        let mut execute = None;
        if let ControlCommand::Order(order) = command {
            if !self.enabled() {
                reply.status = "not_sent".into();
                reply.message = "No order sent. Trading is unavailable in demo or without a valid testnet environment file.".into();
            } else if jobs.uncertain {
                reply.status = "not_sent".into();
                reply.message = "No order sent. An earlier outcome is unknown; check Thalex testnet before restarting controls.".into();
            } else if jobs.active {
                reply.status = "not_sent".into();
                reply.message = "No order sent. Another order is still running.".into();
            } else {
                jobs.active = true;
                reply.status = "queued".into();
                reply.message = match order {ManualOrder::Cover=>"Cover queued: buy back up to 0.01 BTC of the existing Thalex testnet short, reduce-only market order. No automatic retry.".into(),
                ManualOrder::Take(_) => format!("Take queued. Sell {} BTC at market on Thalex testnet to open or add to the short. No automatic retry.",order.btc())};
                execute = Some(order);
            }
        } else if command == ControlCommand::Help {
            reply.message = format!(
                "Commands: {}. Take sells the specified BTC amount to open or add to a testnet short. Cover buys back 0.01 BTC reduce-only. Automatic trading stays off.",
                SUPPORTED_PHRASES.join(", ")
            );
        }
        if retain {
            jobs.entries.insert(
                key.clone(),
                Job {
                    command,
                    reply: reply.clone(),
                },
            );
        }
        drop(jobs);
        if let Some(order) = execute {
            let controls = self.clone();
            tokio::spawn(async move {
                controls.execute(key, order).await;
            });
            (StatusCode::ACCEPTED, Json(reply)).into_response()
        } else {
            Json(reply).into_response()
        }
    }

    async fn execute(self, id: String, order: ManualOrder) {
        let controls = self.clone();
        let request_id = id.clone();
        let result = tokio::task::spawn_blocking(move || {
            let result = (controls.0.runner)(&controls.0.receipts_dir, &request_id, order);
            if result.status == "reconciled" {
                controls.0.covers.reload(&controls.0.receipts_dir);
            }
            result
        })
        .await
        .unwrap_or_else(|_| ExecutionReply {
            status: "unknown".into(),
            message: "Order outcome unknown. Check Thalex testnet before placing another order."
                .into(),
        });
        if let Ok(mut jobs) = self.0.jobs.lock() {
            jobs.active = false;
            jobs.uncertain |= result.status == "unknown";
            if let Some(job) = jobs.entries.get_mut(&id) {
                job.reply.status = result.status;
                job.reply.message = result.message;
            }
        }
    }

    fn lookup(&self, id: &str) -> Response {
        if !control_execution::valid_request_id(id) {
            return StatusCode::BAD_REQUEST.into_response();
        }
        let Ok(jobs) = self.0.jobs.lock() else {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        };
        if let Some(job) = jobs.entries.get(&key(id)) {
            let mut reply = job.reply.clone();
            reply.id = id.to_owned();
            Json(reply).into_response()
        } else {
            (StatusCode::NOT_FOUND, Json(Reply::new(id, None, "unknown", "Request not found in this server instance. Check the venue before submitting another order."))).into_response()
        }
    }
}

fn key(id: &str) -> String {
    id.replace('-', "").to_ascii_lowercase()
}

pub(crate) fn routes(controls: Controls) -> Router {
    Router::new()
        .route("/api/live/commands", post(submit))
        .route("/api/live/commands/{id}", get(lookup))
        .layer(DefaultBodyLimit::max(1024))
        .with_state(controls)
}

async fn submit(
    State(controls): State<Controls>,
    headers: HeaderMap,
    Json(request): Json<CommandRequest>,
) -> Response {
    if !controls.authorized(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    controls.submit(request)
}

async fn lookup(
    State(controls): State<Controls>,
    headers: HeaderMap,
    UrlPath(id): UrlPath<String>,
) -> Response {
    if !controls.authorized(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    controls.lookup(&id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const ID: &str = "55aa55aa-1234-5678-abcd-123456789abc";
    const OTHER: &str = "55aa55aa-1234-5678-abcd-123456789abd";

    fn request(command: &str, id: &str) -> CommandRequest {
        CommandRequest {
            command: command.into(),
            request_id: id.into(),
        }
    }

    async fn value(response: Response) -> Value {
        serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), 8192)
                .await
                .unwrap(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn demo_can_navigate_but_cannot_trade() {
        let controls = Controls::new(None, PathBuf::from("unused")).unwrap();
        assert_eq!(
            value(controls.submit(request("show portfolio", ID))).await["section"],
            "positions-title"
        );
        assert_eq!(
            value(controls.submit(request("cover 0.01 btc", OTHER))).await["status"],
            "not_sent"
        );
        assert_eq!(controls.view()["cover_available"], false);
    }

    #[tokio::test]
    async fn take_preserves_custom_size_and_reserves_the_request_id_for_both_sides() {
        let mut controls = Controls::new(None, PathBuf::from("unused")).unwrap();
        assert_eq!(
            value(controls.submit(request("take 0.015", OTHER))).await["status"],
            "not_sent"
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let inner = Arc::get_mut(&mut controls.0).unwrap();
        inner.enabled = true;
        inner.runner = Arc::new(move |_, _, order| {
            assert_eq!(order, ManualOrder::Take(15_000_000));
            count.fetch_add(1, Ordering::SeqCst);
            ExecutionReply {
                status: "reconciled".into(),
                message: "Mock sell".into(),
            }
        });
        assert_eq!(
            controls.submit(request("take 0.015", ID)).status(),
            StatusCode::ACCEPTED
        );
        for conflicting in ["take 0.01", "cover 0.01 BTC"] {
            assert_eq!(
                controls.submit(request(conflicting, ID)).status(),
                StatusCode::CONFLICT
            );
        }
        for _ in 0..100 {
            if value(controls.lookup(ID)).await["status"] == "reconciled" {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        assert_eq!(
            value(controls.submit(request("TAKE .015 BTC", ID))).await["status"],
            "reconciled"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn duplicate_and_concurrent_covers_never_run_twice() {
        let count = Arc::new(AtomicUsize::new(0));
        let calls = count.clone();
        let mut controls = Controls::new(None, PathBuf::from("unused")).unwrap();
        Arc::get_mut(&mut controls.0).unwrap().enabled = true;
        Arc::get_mut(&mut controls.0).unwrap().runner = Arc::new(move |_, _, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            ExecutionReply {
                status: "reconciled".into(),
                message: "Mock fill".into(),
            }
        });
        assert_eq!(
            controls.submit(request("cover 0.01 BTC", ID)).status(),
            StatusCode::ACCEPTED
        );
        assert_eq!(
            value(controls.submit(request("buy back .01 btc", &key(ID).to_ascii_uppercase())))
                .await["status"],
            "queued"
        );
        assert_eq!(
            value(controls.submit(request("cover 0.01 btc", OTHER))).await["status"],
            "not_sent"
        );
        assert_eq!(
            controls.submit(request("show trades", ID)).status(),
            StatusCode::CONFLICT
        );
        for _ in 0..100 {
            if value(controls.lookup(ID)).await["status"] == "reconciled" {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        assert_eq!(value(controls.lookup(ID)).await["status"], "reconciled");
        assert_eq!(
            value(controls.submit(request("cover 0.01 btc", ID))).await["status"],
            "reconciled"
        );
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn unknown_outcome_blocks_further_orders_and_lookup_never_executes() {
        let mut controls = Controls::new(None, PathBuf::from("unused")).unwrap();
        Arc::get_mut(&mut controls.0).unwrap().enabled = true;
        Arc::get_mut(&mut controls.0).unwrap().runner = Arc::new(|_, _, _| ExecutionReply {
            status: "unknown".into(),
            message: "Unknown".into(),
        });
        assert_eq!(controls.lookup(ID).status(), StatusCode::NOT_FOUND);
        controls.submit(request("cover 0.01 btc", ID));
        for _ in 0..100 {
            if value(controls.lookup(ID)).await["status"] == "unknown" {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        assert_eq!(controls.view()["cover_available"], false);
        assert_eq!(
            value(controls.submit(request("cover 0.01 btc", OTHER))).await["status"],
            "not_sent"
        );
    }

    #[test]
    fn commands_require_this_instances_token() {
        let controls = Controls::new(None, PathBuf::from("unused")).unwrap();
        let mut headers = HeaderMap::new();
        assert!(!controls.authorized(&headers));
        headers.insert("x-control-token", controls.0.token.parse().unwrap());
        assert!(controls.authorized(&headers));
    }

    #[tokio::test]
    async fn full_order_history_keeps_read_commands_available_without_evicting_order_ids() {
        let controls = Controls::new(None, PathBuf::from("unused")).unwrap();
        for index in 0..MAX_COMMANDS {
            controls.submit(request("cover .01 btc", &format!("{index:032x}")));
        }
        assert_eq!(
            controls.submit(request("status", ID)).status(),
            StatusCode::OK
        );
        assert_eq!(
            controls.submit(request("cover .01 btc", OTHER)).status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(controls.0.jobs.lock().unwrap().entries.len(), MAX_COMMANDS);
    }
}
