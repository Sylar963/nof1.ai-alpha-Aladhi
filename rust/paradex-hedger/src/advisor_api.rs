//! Same-origin shadow chat API, separate from executable command routes.

use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;

use crate::advisor_runtime::{Advisor, wall_ms};
use crate::dashboard_control::Controls;

#[derive(Clone)]
struct Api {
    advisor: Advisor,
    controls: Controls,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chat {
    message: String,
    request_id: String,
}

pub(crate) fn routes(advisor: Advisor, controls: Controls) -> Router {
    Router::new()
        .route("/api/live/advisor/messages", post(submit))
        .route("/api/live/advisor/messages/{id}", get(lookup))
        .layer(DefaultBodyLimit::max(4096))
        .with_state(Api { advisor, controls })
}

async fn submit(State(api): State<Api>, headers: HeaderMap, Json(chat): Json<Chat>) -> Response {
    if !api.controls.authorized(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Some(now) = wall_ms() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let job = api.advisor.submit(&chat.request_id, &chat.message, now);
    let status = if job.status == "queued" {
        StatusCode::ACCEPTED
    } else if job.status == "rejected" {
        StatusCode::UNPROCESSABLE_ENTITY
    } else {
        StatusCode::OK
    };
    (status, Json(job)).into_response()
}

async fn lookup(State(api): State<Api>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if !api.controls.authorized(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    if !crate::control_execution::valid_request_id(&id) {
        return StatusCode::BAD_REQUEST.into_response();
    }
    match api.advisor.lookup(&id) {
        Some(job)=>Json(job).into_response(),
        None=>(StatusCode::NOT_FOUND,Json(json!({"id":id,"status":"unknown","message":"Request not found in this server instance. It will not be retried automatically."}))).into_response(),
    }
}
