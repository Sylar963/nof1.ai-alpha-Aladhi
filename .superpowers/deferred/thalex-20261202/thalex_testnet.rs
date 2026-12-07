//! Testnet connectivity and read-only account snapshots.

use crate::{Result, thalex_auth::ThalexCredentials, thalex_protocol};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::ffi::OsString;
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::time::{timeout, timeout_at};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async_with_config};
use tokio_tungstenite::tungstenite::{Message, protocol::WebSocketConfig};

const TESTNET_URL: &str = "wss://testnet.thalex.com/ws/api/v2";
const RPC_TIMEOUT: Duration = Duration::from_secs(10);

struct RpcClient {
    socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
}

impl RpcClient {
    async fn connect() -> Result<Self> {
        let config = WebSocketConfig::default()
            .max_message_size(Some(2 * 1024 * 1024))
            .max_frame_size(Some(2 * 1024 * 1024));
        let (socket, _) = timeout(RPC_TIMEOUT, connect_async_with_config(TESTNET_URL, Some(config), true)).await??;
        Ok(Self { socket })
    }

    async fn call(&mut self, request: Value) -> Result<Value> {
        let id = request["id"].as_u64().ok_or("RPC requires numeric request id")?;
        let deadline = tokio::time::Instant::now() + RPC_TIMEOUT;
        timeout_at(deadline, self.socket.send(Message::text(request.to_string()))).await??;
        loop {
            let next = timeout_at(deadline, self.socket.next()).await?;
            if tokio::time::Instant::now() >= deadline {
                return Err("Thalex request deadline expired".into());
            }
            match next.ok_or("Thalex testnet disconnected")?? {
                Message::Text(text) => match thalex_protocol::parse_frame(&text)? {
                    thalex_protocol::Response::Result { id: received, result } if received == id => return Ok(result),
                    thalex_protocol::Response::Error { code, .. } => return Err(format!("Thalex testnet rejected RPC, code {code}").into()),
                    thalex_protocol::Response::Notification { .. } => {},
                    _ => return Err("Thalex response id differs from pending request".into()),
                },
                Message::Ping(_) => timeout_at(deadline, self.socket.flush()).await??,
                Message::Pong(_) => {},
                Message::Close(_) => return Err("Thalex testnet closed the connection".into()),
                _ => return Err("Thalex testnet sent an unsupported frame".into()),
            }
        }
    }
}

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let mut private = false;
    let mut env_file = None;
    let mut output = None;
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--private") if !private => private = true,
            Some("--env-file") if env_file.is_none() => env_file = Some(PathBuf::from(args.next().ok_or("--env-file requires a path")?)),
            Some("--output") if output.is_none() => output = Some(PathBuf::from(args.next().ok_or("--output requires a path")?)),
            _ => return Err("thalex-testnet accepts --private, --env-file FILE and --output NEW_FILE".into()),
        }
    }
    let output = output.ok_or("--output is required")?;
    if output.exists() { return Err("testnet snapshot output already exists".into()); }
    let defaults: HashMap<String,String> = match env_file {
        Some(path) => dotenvy::from_path_iter(path)?.collect::<std::result::Result<_,_>>()?,
        None => HashMap::new(),
    };
    let network = std::env::var("THALEX_NETWORK").ok().or_else(|| defaults.get("THALEX_NETWORK").cloned());
    if private && network.is_some_and(|value| !matches!(value.trim(), "" | "test" | "testnet")) {
        return Err("private Thalex testnet requires THALEX_NETWORK=test".into());
    }
    let _ = rustls::crypto::ring::default_provider().install_default();
    let credentials = if private { Some(ThalexCredentials::from_env_with_defaults(&defaults)?) } else { None };
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let snapshot = runtime.block_on(snapshot(credentials))?;
    crate::write_output(&output, |writer| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            writer.get_ref().set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        serde_json::to_writer_pretty(&mut *writer, &snapshot)?;
        writer.write_all(b"\n")?;
        Ok(())
    })?;
    println!("Thalex testnet snapshot saved. Instruments={} private_account={}", snapshot["instrument_count"], private);
    Ok(())
}

async fn snapshot(credentials: Option<ThalexCredentials>) -> Result<Value> {
    let mut client = RpcClient::connect().await?;
    let started = Instant::now();
    let instruments = client.call(thalex_protocol::instruments_request(1)).await?;
    let list = instruments.as_array().ok_or("Thalex instruments result must be an array")?;
    let perpetual = list.iter().find(|instrument| instrument["instrument_name"] == "BTC-PERPETUAL")
        .ok_or("BTC-PERPETUAL is unavailable on Thalex testnet")?;
    let ticker = client.call(thalex_protocol::ticker_request(2,"BTC-PERPETUAL")?).await?;
    let book = client.call(thalex_protocol::book_request(3,"BTC-PERPETUAL")?).await?;
    let mut result = json!({"schema_version":1,"venue":"thalex","network":"test",
        "instrument_count":list.len(),"hedge_instrument":perpetual,"ticker":ticker,"book":book,
        "private_account":null});
    if let Some(credentials) = credentials {
        client.call(credentials.login_request(4)?).await?;
        let summary = client.call(json!({"id":5,"method":"private/account_summary","params":{}})).await?;
        let positions = client.call(json!({"id":6,"method":"private/portfolio","params":{}})).await?;
        let orders = client.call(json!({"id":7,"method":"private/open_orders","params":{}})).await?;
        if !summary.is_object() || !positions.is_array() || !orders.is_array() {
            return Err("Thalex account snapshot has unexpected field types".into());
        }
        result["private_account"] = json!({"summary":summary,"positions":positions,"open_orders":orders});
    }
    result["snapshot_elapsed_ms"] = json!(started.elapsed().as_millis());
    timeout(RPC_TIMEOUT, client.socket.close(None)).await??;
    Ok(result)
}
