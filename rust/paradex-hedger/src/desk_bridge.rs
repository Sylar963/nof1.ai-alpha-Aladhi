//! Loopback UI gateway. Only the recorder owns venue credentials and journal state.
use axum::{
    Router,
    body::Bytes,
    extract::State,
    http::{HeaderMap, Method, StatusCode, Uri, header},
    response::{IntoResponse, Response},
    routing::get,
};
use std::{
    fs::{self, File},
    os::unix::fs::{FileTypeExt, PermissionsExt},
    path::Path,
    time::Duration,
};
use tokio::net::UnixListener;

pub(crate) fn bind(path: &Path) -> crate::Result<(UnixListener, File)> {
    let dir = path.parent().ok_or("Missing socket directory")?;
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    let lock = crate::episode_journal::open_private_file(Path::new(&name))?;
    if fs::symlink_metadata(dir)?.permissions().mode() & 0o077 != 0 {
        return Err("Choose a private socket directory (0700)".into());
    }
    if let Ok(meta) = fs::symlink_metadata(path) {
        if !meta.file_type().is_socket() || std::os::unix::net::UnixStream::connect(path).is_ok() {
            return Err("Recorder socket path is in use".into());
        }
        fs::remove_file(path)?;
    }
    let listener = UnixListener::bind(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok((listener, lock))
}

pub(crate) fn routes(path: &Path) -> crate::Result<Router> {
    let client = reqwest::Client::builder()
        .unix_socket(path.to_owned())
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(Duration::from_secs(45))
        .build()?;
    Ok(Router::new()
        .route("/api/live/{*path}", get(forward).post(forward))
        .layer(axum::extract::DefaultBodyLimit::max(65536))
        .with_state(client))
}

async fn forward(
    State(client): State<reqwest::Client>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, StatusCode> {
    let mut request = client.request(method, format!("http://localhost{}", uri.path()));
    // Preserve the original authority, origin and desk token. Never synthesize authorization.
    for name in [
        "host",
        "origin",
        "content-type",
        "x-control-token",
        "x-chart-tail",
    ] {
        if let Some(value) = headers.get(name) {
            request = request.header(name, value);
        }
    }
    let response = request
        .body(body)
        .send()
        .await
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let status = response.status();
    let content = response.headers().get(header::CONTENT_TYPE).cloned();
    let mut output = (
        status,
        response
            .bytes()
            .await
            .map_err(|_| StatusCode::BAD_GATEWAY)?,
    )
        .into_response();
    if let Some(content) = content {
        output.headers_mut().insert(header::CONTENT_TYPE, content);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[tokio::test]
    async fn restarting_gateway_keeps_one_recorder_and_forwards_only_supplied_tokens() {
        let dir = std::env::temp_dir().join(format!(
            "desk-socket-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("r.sock");
        let (listener, lock) = bind(&path).unwrap();
        assert!(bind(&path).is_err());
        let count = Arc::new(AtomicUsize::new(0));
        let recorder = Router::new().route(
            "/api/live/state",
            get(move |headers: HeaderMap| {
                let count = count.clone();
                async move {
                    if headers.get("x-control-token").is_none_or(|v| v != "test") {
                        return StatusCode::FORBIDDEN.into_response();
                    }
                    (count.fetch_add(1, Ordering::Relaxed) + 1)
                        .to_string()
                        .into_response()
                }
            }),
        );
        let backend = tokio::spawn(async move { axum::serve(listener, recorder).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for n in 1..=2 {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/api/live/state", listener.local_addr().unwrap());
            let app = routes(&path).unwrap();
            let ui = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            assert_eq!(
                client.get(&url).send().await.unwrap().status(),
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                client
                    .get(&url)
                    .header("x-control-token", "test")
                    .send()
                    .await
                    .unwrap()
                    .text()
                    .await
                    .unwrap(),
                n.to_string()
            );
            ui.abort();
            let _ = ui.await;
        }
        backend.abort();
        let _ = backend.await;
        drop(lock);
        fs::remove_dir_all(dir).unwrap();
    }
}
