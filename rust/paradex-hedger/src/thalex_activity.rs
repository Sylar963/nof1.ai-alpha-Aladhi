//! Authenticated account activity from the read-only Thalex testnet subscriptions.

use crate::binance_public::parse_checked_json;
use crate::thalex_account::{
    ThalexCredentials, ThalexPrivateError, decode_rpc_result, trade_identity, unix_time_ns,
};
use crate::thalex_public;
use futures_util::{SinkExt, StreamExt};
use hedger_core::portfolio::AccountKey;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::ErrorKind;
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use thiserror::Error;
use tokio::net::TcpStream;
use tokio::sync::watch;
use tokio::time::{Instant, sleep, timeout, timeout_at};
use tokio_tungstenite::tungstenite::{
    Error as WebSocketError, Message, Utf8Bytes, error::ProtocolError, protocol::WebSocketConfig,
    protocol::frame::coding::CloseCode,
};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async_with_config};

const LOGIN: &str = "public/login";
const SUBSCRIBE: &str = "private/subscribe";
const TRADE_CHANNEL: &str = "account.trade_history";
const ORDER_CHANNEL: &str = "account.orders";
const CHANNELS: [&str; 2] = [TRADE_CHANNEL, ORDER_CHANNEL];
const CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
const RPC_TIMEOUT: Duration = Duration::from_secs(8);
const IDLE_PING_INTERVAL: Duration = Duration::from_secs(30);
const INITIAL_RETRY_DELAY: Duration = Duration::from_secs(1);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(16);
const MAX_MESSAGE_BYTES: usize = 2 * 1024 * 1024;
const MAX_PRE_ACK_FRAMES: usize = 16;

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// Private activity with a receipt timestamp relative to the dashboard's clock origin.
pub(crate) enum ActivityEvent {
    /// Login and both subscriptions were acknowledged. Fill continuity is unknown.
    Connected {
        account: AccountKey,
        receipt_ns: u64,
    },
    /// A trade recorded by the venue. The ID matches the same row in trade history.
    Trade {
        account: AccountKey,
        id: String,
        row: Value,
        source_ns: Option<u64>,
        receipt_ns: u64,
    },
    /// An order update or the explicitly marked snapshot of current open orders.
    Orders {
        account: AccountKey,
        rows: Vec<Value>,
        snapshot: bool,
        receipt_ns: u64,
    },
    Disconnected {
        account: Option<AccountKey>,
        reason: &'static str,
        receipt_ns: u64,
    },
    Uncertain {
        account: Option<AccountKey>,
        reason: &'static str,
        receipt_ns: u64,
    },
}

/// The activity consumer has shut down.
#[derive(Debug, Error)]
#[error("Thalex activity consumer closed")]
pub(crate) struct EmitError;

/// A private activity failure. Errors deliberately omit raw frames and transport details.
#[derive(Debug, Error)]
pub(crate) enum ActivityError {
    #[error("Thalex testnet activity disconnected")]
    Transport,
    #[error("Thalex testnet requested an activity reconnect")]
    Reconnect,
    #[error("Thalex testnet activity timed out")]
    Timeout,
    #[error("Thalex testnet activity connection was rejected")]
    ConnectRejected,
    #[error("Thalex testnet activity exceeded the WebSocket message limit")]
    Capacity,
    #[error("invalid Thalex testnet activity frame")]
    Protocol,
    #[error("Thalex testnet did not acknowledge both activity channels")]
    Subscribe,
    #[error("Thalex testnet activity login changed accounts after reconnect")]
    AccountChanged,
    #[error(transparent)]
    Rpc(#[from] ThalexPrivateError),
    #[error(transparent)]
    Emit(#[from] EmitError),
}

impl ActivityError {
    fn retryable(&self) -> bool {
        matches!(self, Self::Transport | Self::Reconnect | Self::Timeout)
    }

    fn event(&self, account: Option<AccountKey>, receipt_ns: u64) -> ActivityEvent {
        let reason = match self {
            Self::Transport => "Private activity stream disconnected",
            Self::Reconnect => "Thalex requested a private activity reconnect",
            Self::Timeout => "Private activity stream timed out",
            Self::ConnectRejected => "Thalex rejected the private activity connection",
            Self::Capacity => "Private activity exceeded the message limit",
            Self::Protocol | Self::Rpc(ThalexPrivateError::Protocol(_)) => {
                "Thalex sent an invalid private activity message"
            }
            Self::Subscribe | Self::Rpc(ThalexPrivateError::Rejected(SUBSCRIBE, _)) => {
                "Thalex did not confirm both private activity subscriptions"
            }
            Self::AccountChanged | Self::Rpc(ThalexPrivateError::AccountMismatch) => {
                "Private activity login returned an unexpected account"
            }
            Self::Rpc(_) => "Private activity authentication failed",
            Self::Emit(_) => "The dashboard stopped accepting private activity",
        };
        match self {
            Self::Transport | Self::Reconnect | Self::Timeout => ActivityEvent::Disconnected {
                account,
                reason,
                receipt_ns,
            },
            _ => ActivityEvent::Uncertain {
                account,
                reason,
                receipt_ns,
            },
        }
    }
}

/// Observes testnet trade and order activity until stopped or a permanent failure occurs.
///
/// The synchronous consumer receives each observation before the next message is read.
pub(crate) async fn run(
    credentials: Arc<ThalexCredentials>,
    origin: Instant,
    mut stop: watch::Receiver<bool>,
    mut emit: impl FnMut(ActivityEvent) -> Result<(), EmitError>,
) -> Result<(), ActivityError> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut retry_delay = INITIAL_RETRY_DELAY;
    let mut account = None;
    loop {
        let mut connected_at = None;
        let result = tokio::select! {
            biased;
            _ = stop.wait_for(|stopped| *stopped) => return Ok(()),
            result = session(&credentials, origin, &mut account, &mut connected_at, &mut emit) => result,
        };
        let error = match result {
            Ok(()) | Err(ActivityError::Emit(EmitError)) => return Ok(()),
            Err(error) => error,
        };
        if emit(error.event(account.clone(), elapsed_ns(origin))).is_err() {
            return Ok(());
        }
        if !error.retryable() {
            return Err(error);
        }
        if connected_at.is_some_and(|connected: Instant| connected.elapsed() >= MAX_RETRY_DELAY) {
            retry_delay = INITIAL_RETRY_DELAY;
        }
        tokio::select! {
            biased;
            _ = stop.wait_for(|stopped| *stopped) => return Ok(()),
            () = sleep(retry_delay) => {}
        }
        retry_delay = (retry_delay * 2).min(MAX_RETRY_DELAY);
    }
}

async fn session(
    credentials: &ThalexCredentials,
    origin: Instant,
    known_account: &mut Option<AccountKey>,
    connected_at: &mut Option<Instant>,
    emit: &mut impl FnMut(ActivityEvent) -> Result<(), EmitError>,
) -> Result<(), ActivityError> {
    let config = WebSocketConfig::default()
        .max_message_size(Some(MAX_MESSAGE_BYTES))
        .max_frame_size(Some(MAX_MESSAGE_BYTES));
    let (mut socket, _) = timeout(
        CONNECT_TIMEOUT,
        connect_async_with_config(thalex_public::URL, Some(config), true),
    )
    .await
    .map_err(|_| ActivityError::Timeout)?
    .map_err(socket_error)?;

    let login_deadline = Instant::now() + RPC_TIMEOUT;
    send_rpc(
        &mut socket,
        login_deadline,
        1,
        LOGIN,
        credentials.login_params(SystemTime::now())?,
    )
    .await?;
    let raw = next_text(&mut socket, Some(login_deadline)).await?;
    let login = decode_reply(parse_frame(&raw)?, 1, LOGIN)?;
    let account = credentials.authenticated_account(&login)?;
    if known_account
        .as_ref()
        .is_some_and(|previous| previous != &account)
    {
        return Err(ActivityError::AccountChanged);
    }
    known_account.get_or_insert_with(|| account.clone());

    let subscribe_deadline = Instant::now() + RPC_TIMEOUT;
    send_rpc(
        &mut socket,
        subscribe_deadline,
        2,
        SUBSCRIBE,
        json!({"channels": CHANNELS}),
    )
    .await?;
    let mut pending = Vec::new();
    let mut pending_bytes = 0;
    let connected_receipt = loop {
        let raw = next_text(&mut socket, Some(subscribe_deadline)).await?;
        let receipt_ns = elapsed_ns(origin);
        let frame = parse_frame(&raw)?;
        if frame.get("id").is_some() {
            validate_subscription(frame)?;
            break receipt_ns;
        }
        pending_bytes += raw.len();
        if pending.len() == MAX_PRE_ACK_FRAMES || pending_bytes > MAX_MESSAGE_BYTES {
            return Err(ActivityError::Capacity);
        }
        pending.push((notification(frame)?, receipt_ns));
    };

    emit(ActivityEvent::Connected {
        account: account.clone(),
        receipt_ns: connected_receipt,
    })?;
    *connected_at = Some(Instant::now());
    for (update, receipt_ns) in pending {
        update.emit(&account, receipt_ns, emit)?;
    }
    loop {
        let raw = next_text(&mut socket, None).await?;
        let receipt_ns = elapsed_ns(origin);
        notification(parse_frame(&raw)?)?.emit(&account, receipt_ns, emit)?;
        // Buffered WebSocket messages can already be ready when the loop reads again.
        tokio::task::yield_now().await;
    }
}

async fn send_rpc(
    socket: &mut Socket,
    deadline: Instant,
    id: u64,
    method: &'static str,
    params: Value,
) -> Result<(), ActivityError> {
    let request = json!({"id": id, "method": method, "params": params});
    timeout_at(deadline, socket.send(Message::text(request.to_string())))
        .await
        .map_err(|_| ActivityError::Timeout)?
        .map_err(socket_error)
}

async fn next_text(
    socket: &mut Socket,
    rpc_deadline: Option<Instant>,
) -> Result<Utf8Bytes, ActivityError> {
    let mut ping_pending = false;
    loop {
        let deadline = rpc_deadline.unwrap_or_else(|| {
            Instant::now()
                + if ping_pending {
                    RPC_TIMEOUT
                } else {
                    IDLE_PING_INTERVAL
                }
        });
        let message = match timeout_at(deadline, socket.next()).await {
            Ok(message) => message
                .ok_or(ActivityError::Transport)?
                .map_err(socket_error)?,
            Err(_) if rpc_deadline.is_none() && !ping_pending => {
                timeout(RPC_TIMEOUT, socket.send(Message::Ping(Default::default())))
                    .await
                    .map_err(|_| ActivityError::Timeout)?
                    .map_err(socket_error)?;
                ping_pending = true;
                continue;
            }
            Err(_) => return Err(ActivityError::Timeout),
        };
        ping_pending = false;
        match message {
            Message::Text(text) => return Ok(text),
            Message::Ping(_) => {
                let deadline = rpc_deadline.unwrap_or_else(|| Instant::now() + RPC_TIMEOUT);
                // Tungstenite has already queued the required pong.
                timeout_at(deadline, socket.flush())
                    .await
                    .map_err(|_| ActivityError::Timeout)?
                    .map_err(socket_error)?;
            }
            Message::Pong(_) => {}
            Message::Close(frame) => {
                let deadline = rpc_deadline.unwrap_or_else(|| Instant::now() + RPC_TIMEOUT);
                let _ = timeout_at(deadline, socket.flush()).await;
                return Err(match frame.map(|frame| frame.code) {
                    Some(CloseCode::Size) => ActivityError::Capacity,
                    Some(CloseCode::Policy) => ActivityError::ConnectRejected,
                    Some(
                        CloseCode::Protocol
                        | CloseCode::Unsupported
                        | CloseCode::Invalid
                        | CloseCode::Extension,
                    ) => ActivityError::Protocol,
                    _ => ActivityError::Transport,
                });
            }
            _ => return Err(ActivityError::Protocol),
        }
    }
}

fn socket_error(error: WebSocketError) -> ActivityError {
    match error {
        WebSocketError::Capacity(_) | WebSocketError::WriteBufferFull(_) => ActivityError::Capacity,
        WebSocketError::Http(response)
            if response.status().is_server_error()
                || matches!(response.status().as_u16(), 408 | 429) =>
        {
            ActivityError::Transport
        }
        WebSocketError::Http(_)
        | WebSocketError::HttpFormat(_)
        | WebSocketError::Url(_)
        | WebSocketError::Tls(_) => ActivityError::ConnectRejected,
        WebSocketError::Io(error)
            if matches!(
                error.kind(),
                ErrorKind::InvalidData | ErrorKind::InvalidInput | ErrorKind::PermissionDenied
            ) =>
        {
            ActivityError::ConnectRejected
        }
        WebSocketError::Protocol(
            ProtocolError::ResetWithoutClosingHandshake | ProtocolError::HandshakeIncomplete,
        )
        | WebSocketError::ConnectionClosed
        | WebSocketError::AlreadyClosed
        | WebSocketError::Io(_) => ActivityError::Transport,
        WebSocketError::Protocol(_) | WebSocketError::Utf8(_) | WebSocketError::AttackAttempt => {
            ActivityError::Protocol
        }
    }
}

fn elapsed_ns(origin: Instant) -> u64 {
    u64::try_from(origin.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn parse_frame(raw: &str) -> Result<Value, ActivityError> {
    let frame = parse_checked_json(raw).map_err(|_| ActivityError::Protocol)?;
    if frame["channel_name"] == "system" && frame["notification"]["event"] == "reconnect" {
        return Err(ActivityError::Reconnect);
    }
    frame
        .is_object()
        .then_some(frame)
        .ok_or(ActivityError::Protocol)
}

fn decode_reply(frame: Value, id: u64, method: &'static str) -> Result<Value, ActivityError> {
    if frame.get("channel_name").is_some() || frame.get("notification").is_some() {
        return Err(ActivityError::Protocol);
    }
    Ok(decode_rpc_result(frame, id, method)?)
}

fn validate_subscription(frame: Value) -> Result<(), ActivityError> {
    let result = decode_reply(frame, 2, SUBSCRIBE)?;
    let channels = result.as_array().ok_or(ActivityError::Subscribe)?;
    if channels.len() != CHANNELS.len()
        || !CHANNELS
            .iter()
            .all(|&expected| channels.iter().any(|row| row.as_str() == Some(expected)))
    {
        return Err(ActivityError::Subscribe);
    }
    Ok(())
}

enum Notification {
    Trades(Vec<(String, Value)>),
    Orders { rows: Vec<Value>, snapshot: bool },
}

impl Notification {
    fn emit(
        self,
        account: &AccountKey,
        receipt_ns: u64,
        emit: &mut impl FnMut(ActivityEvent) -> Result<(), EmitError>,
    ) -> Result<(), EmitError> {
        match self {
            Self::Trades(trades) => {
                for (id, row) in trades {
                    emit(ActivityEvent::Trade {
                        account: account.clone(),
                        id,
                        source_ns: unix_time_ns(&row["time"]),
                        row,
                        receipt_ns,
                    })?;
                }
                Ok(())
            }
            Self::Orders { rows, snapshot } => emit(ActivityEvent::Orders {
                account: account.clone(),
                rows,
                snapshot,
                receipt_ns,
            }),
        }
    }
}

fn notification(frame: Value) -> Result<Notification, ActivityError> {
    let Value::Object(mut frame) = frame else {
        return Err(ActivityError::Protocol);
    };
    if ["id", "result", "error", "code"]
        .iter()
        .any(|&key| frame.contains_key(key))
    {
        return Err(ActivityError::Protocol);
    }
    let Some(Value::Array(rows)) = frame.remove("notification") else {
        return Err(ActivityError::Protocol);
    };
    let snapshot = match frame.get("snapshot") {
        None => false,
        Some(Value::Bool(snapshot)) => *snapshot,
        Some(_) => return Err(ActivityError::Protocol),
    };
    match frame.get("channel_name").and_then(Value::as_str) {
        Some(TRADE_CHANNEL) if !snapshot => {
            let mut indexes = BTreeMap::<String, usize>::new();
            let mut trades: Vec<(String, Value)> = Vec::with_capacity(rows.len());
            for row in rows {
                let id = trade_identity(&row).ok_or(ActivityError::Protocol)?;
                if let Some(&index) = indexes.get(&id) {
                    if trades[index].1 != row {
                        return Err(ActivityError::Protocol);
                    }
                    continue;
                }
                indexes.insert(id.clone(), trades.len());
                trades.push((id, row));
            }
            Ok(Notification::Trades(trades))
        }
        Some(ORDER_CHANNEL) => {
            let mut ids = BTreeSet::new();
            for row in &rows {
                let id = row["order_id"]
                    .as_str()
                    .filter(|id| !id.is_empty() && id.len() <= 128)
                    .ok_or(ActivityError::Protocol)?;
                // Incremental batches can contain multiple changes to the same order.
                if snapshot && !ids.insert(id) {
                    return Err(ActivityError::Protocol);
                }
            }
            Ok(Notification::Orders { rows, snapshot })
        }
        _ => Err(ActivityError::Protocol),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subscription_ack_requires_exact_channels_and_rpc_id() {
        assert!(validate_subscription(json!({"id": 2, "result": CHANNELS})).is_ok());
        assert!(
            validate_subscription(json!({"id": 2, "result": [ORDER_CHANNEL, TRADE_CHANNEL]}))
                .is_ok()
        );
        for invalid in [
            json!({"id": 1, "result": CHANNELS}),
            json!({"id": 2, "result": [ORDER_CHANNEL]}),
            json!({"id": 2, "result": [TRADE_CHANNEL, TRADE_CHANNEL]}),
            json!({"id": 2, "result": [TRADE_CHANNEL, "session.orders"]}),
            json!({"id": 2, "result": CHANNELS, "channel_name": ORDER_CHANNEL}),
        ] {
            assert!(validate_subscription(invalid).is_err());
        }
    }

    #[test]
    fn rejected_login_retains_only_numeric_error_code() {
        let invalid = json!({"id": 1, "error": {"code": 100, "message": "private content"}});
        let error = decode_reply(invalid, 1, LOGIN).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Thalex testnet rejected public/login, code 100"
        );
        assert!(!error.retryable());
    }

    #[test]
    fn trade_schema_preserves_native_rows_and_exact_timestamps() {
        let raw = r#"{"channel_name":"account.trade_history","notification":[
            {"trade_id":"TX","order_id":"ORDER1","leg_index":0,"time":1700000000.123456789,"fee":1.25},
            {"trade_id":"TX","order_id":"ORDER2","leg_index":0,"time":1700000000.123456789,"fee":1.25}
        ]}"#;
        let update = notification(parse_frame(raw).unwrap()).unwrap();
        let account = AccountKey {
            venue: "thalex-testnet".into(),
            account: "A123".into(),
        };
        let mut events = Vec::new();
        update
            .emit(&account, 123, &mut |event| {
                events.push(event);
                Ok(())
            })
            .unwrap();
        let [
            ActivityEvent::Trade {
                account: received_account,
                id,
                row,
                source_ns,
                receipt_ns,
            },
            ActivityEvent::Trade { id: second_id, .. },
        ] = events.as_slice()
        else {
            panic!("expected two order-side trades");
        };
        assert_eq!(received_account, &account);
        assert_eq!(id, "TX:ORDER1:0");
        assert_eq!(second_id, "TX:ORDER2:0");
        assert_eq!(row["fee"], json!(1.25));
        assert_eq!(*source_ns, Some(1_700_000_000_123_456_789));
        assert_eq!(*receipt_ns, 123);
    }

    #[test]
    fn conflicting_duplicate_trades_are_uncertain() {
        let rows = json!([{"trade_id": "TX", "fee": 0}, {"trade_id": "TX", "fee": 1}]);
        let frame = json!({"channel_name": TRADE_CHANNEL, "notification": rows});
        assert!(matches!(notification(frame), Err(ActivityError::Protocol)));
    }

    #[test]
    fn snapshots_are_explicit_and_known_order_fills_remain_order_data() {
        let row = json!({"order_id":"ABC","change_reason":"existing","fills":[{"trade_id":"TX"}]});
        let frame = |rows: Vec<Value>| json!({"channel_name":ORDER_CHANNEL,"notification":rows});
        let mut snapshot = frame(vec![row.clone()]);
        snapshot["snapshot"] = true.into();
        assert!(matches!(notification(snapshot), Ok(Notification::Orders {
            rows, snapshot: true,
        }) if rows.as_slice() == std::slice::from_ref(&row)));
        assert!(
            matches!(notification(frame(vec![])), Ok(Notification::Orders {
            rows, snapshot: false,
        }) if rows.is_empty())
        );
        assert!(
            matches!(notification(frame(vec![row.clone(), row])), Ok(Notification::Orders {
            rows, snapshot: false,
        }) if rows.len() == 2)
        );
    }

    #[test]
    fn malformed_notification_envelopes_are_rejected() {
        for frame in [
            json!({"channel_name":TRADE_CHANNEL,"notification":{"trade_id":"TX"}}),
            json!({"channel_name":TRADE_CHANNEL,"notification":[],"snapshot":true}),
            json!({"channel_name":"account.order_history","notification":[]}),
            json!({"channel_name":ORDER_CHANNEL,"notification":[],"id":2}),
            json!({"channel_name":ORDER_CHANNEL,"notification":[{"trade_id":"TX"}]}),
            json!({"channel_name":ORDER_CHANNEL,"notification":[
                {"order_id":"ABC"},{"order_id":"ABC"}
            ],"snapshot":true}),
        ] {
            assert!(matches!(notification(frame), Err(ActivityError::Protocol)));
        }
    }

    #[test]
    fn reconnect_notification_is_retryable() {
        let error =
            parse_frame(r#"{"channel_name":"system","notification":{"event":"reconnect"}}"#)
                .unwrap_err();
        assert!(matches!(error, ActivityError::Reconnect));
        assert!(error.retryable());
    }

    #[test]
    fn websocket_handshake_retries_only_transient_http_failures() {
        for (status, retryable) in [
            (401, false),
            (403, false),
            (404, false),
            (408, true),
            (429, true),
            (503, true),
        ] {
            let response = tokio_tungstenite::tungstenite::http::Response::builder()
                .status(status)
                .body(None)
                .unwrap();
            let error = socket_error(WebSocketError::Http(Box::new(response)));
            assert_eq!(error.retryable(), retryable);
        }
    }
}
