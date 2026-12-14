//! Bounded, unauthenticated WebSocket ingestion for the public market feeds.

use crate::binance_alignment::{DepthAlignment, depth_status_name};
use crate::binance_rest::{
    BinanceRest, RestError, parse_body, retry_after, server_retry_delay, snapshot_times,
};
use crate::binance_shadow::BinanceShadow;
use crate::{binance_public, paradex_public};
use futures_util::{SinkExt, StreamExt};
use hedger_core::Source;
use hedger_core::binance_bridge::SnapshotStatus;
use hedger_core::book::DepthStatus;
use serde_json::{Value, json};
use std::error::Error;
use std::fmt;
use std::future::{Future, pending};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch};
use tokio::task::JoinHandle;
use tokio::time::{timeout, timeout_at};
use tokio_tungstenite::tungstenite::{Error as WebSocketError, Message, protocol::WebSocketConfig};
use tokio_tungstenite::{WebSocketStream, connect_async_with_config};

const MAX_FRAME_BYTES: usize = 2 * 1024 * 1024;
const QUEUE_CAPACITY: usize = 4096;
const QUEUED_WIRE_BYTES: usize = 4 * 1024 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const SUBSCRIPTION_TIMEOUT: Duration = Duration::from_secs(10);
const WRITE_TIMEOUT: Duration = Duration::from_secs(3);
const INITIAL_RETRY: Duration = Duration::from_secs(1);
const MAX_RETRY: Duration = Duration::from_secs(30);
const STABLE_SESSION: Duration = Duration::from_secs(60);
const DEPTH_RETRY: Duration = Duration::from_secs(2);

pub(crate) struct LiveBinanceBook {
    rest: BinanceRest,
    shadow: BinanceShadow,
    // Each entry corresponds to one diff accepted into the bounded bridge buffer.
    pending_ordinals: Vec<u64>,
    // Preserve venue cooldowns across WebSocket reconnects.
    retry_at: Option<tokio::time::Instant>,
}

type SnapshotResponse = Result<Vec<u8>, RestError>;
type SnapshotRequest = Pin<Box<dyn Future<Output = SnapshotResponse> + Send>>;

impl LiveBinanceBook {
    pub(crate) fn new(rest: BinanceRest, shadow: BinanceShadow) -> Self {
        Self {
            rest,
            shadow,
            pending_ordinals: Vec::new(),
            retry_at: Some(tokio::time::Instant::now()),
        }
    }

    fn request_snapshot(&mut self) -> Option<SnapshotRequest> {
        let retry_at = self.retry_at?;
        // Reserve the next request slot before starting work, including when
        // this future is later cancelled by a gap or reconnect.
        self.retry_at = retry_at
            .max(tokio::time::Instant::now())
            .checked_add(DEPTH_RETRY);
        let rest = self.rest.clone();
        Some(Box::pin(async move {
            tokio::time::sleep_until(retry_at).await;
            rest.depth_snapshot().await
        }))
    }

    fn schedule_retry(&mut self, delay: Duration) {
        self.retry_at = tokio::time::Instant::now().checked_add(delay);
    }

    fn reset(&mut self) {
        self.shadow.reset();
        self.pending_ordinals.clear();
    }
}

fn book_projection(shadow: &BinanceShadow) -> Value {
    let best = shadow.book().best_bid_ask().map(|(bid, ask)| {
        json!({
            "bid_ticks":bid.price_ticks,"bid_lots":bid.quantity_lots,
            "ask_ticks":ask.price_ticks,"ask_lots":ask.quantity_lots,
        })
    });
    json!({"sequence":shadow.book().sequence(),"best":best})
}

#[derive(Debug)]
pub(crate) struct TransportError;

impl fmt::Display for TransportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("invalid market symbol for public WebSocket feed")
    }
}

impl Error for TransportError {}

/// A public endpoint and the exact streams selected for one market.
#[derive(Debug)]
pub(crate) struct PublicFeed {
    source: Source,
    market: String,
    url: String,
    channels: Vec<String>,
}

impl PublicFeed {
    /// Build a feed for an exchange symbol. All destinations and channel types
    /// are fixed by the adapter.
    pub(crate) fn new(source: Source, symbol: &str) -> Result<Self, TransportError> {
        let valid_character = |character: u8| {
            character.is_ascii_alphanumeric()
                || (matches!(source, Source::Paradex | Source::ThalexTestnet) && character == b'-')
        };
        if symbol.is_empty()
            || symbol.len() > 64
            || !symbol.bytes().all(valid_character)
            || !symbol.as_bytes()[0].is_ascii_alphanumeric()
        {
            return Err(TransportError);
        }
        let market = symbol.to_ascii_uppercase();
        let (route, suffixes): (&str, &[&str]) = match source {
            Source::BinanceSpot => (
                "wss://stream.binance.com:443/stream",
                &["bookTicker", "aggTrade", "depth@100ms"],
            ),
            Source::BinancePerpBook => (
                "wss://fstream.binance.com/public/stream",
                &["bookTicker", "depth@100ms"],
            ),
            Source::BinancePerpMarket => (
                "wss://fstream.binance.com/market/stream",
                &["aggTrade", "markPrice@1s", "forceOrder"],
            ),
            Source::ThalexTestnet => {
                if market != crate::thalex_public::MARKET {
                    return Err(TransportError);
                }
                return Ok(Self {
                    source,
                    channels: vec![crate::thalex_public::CHANNEL.to_owned()],
                    url: crate::thalex_public::URL.to_owned(),
                    market,
                });
            }
            Source::Paradex => {
                return Ok(Self {
                    source,
                    channels: vec![
                        format!("bbo.{market}"),
                        format!("order_book.{market}.snapshot@15@50ms"),
                        format!("trades.{market}"),
                    ],
                    url: "wss://ws.api.prod.paradex.trade/v1?sbeSchemaId=1&sbeSchemaVersion=1"
                        .to_owned(),
                    market,
                });
            }
        };
        let lower = market.to_ascii_lowercase();
        let channels: Vec<_> = suffixes
            .iter()
            .map(|suffix| format!("{lower}@{suffix}"))
            .collect();
        let url = format!("{route}?streams={}", channels.join("/"));
        Ok(Self {
            source,
            market,
            url,
            channels,
        })
    }

    pub(crate) fn trades(source: Source, symbol: &str) -> Result<Self, TransportError> {
        let mut feed = Self::new(source, symbol)?;
        feed.channels
            .retain(|channel| channel.ends_with("@aggTrade"));
        let [channel] = feed.channels.as_slice() else {
            return Err(TransportError);
        };
        let (route, _) = feed.url.split_once('?').ok_or(TransportError)?;
        feed.url = format!("{route}?streams={channel}");
        Ok(feed)
    }

    pub(crate) fn comparison(source: Source, ticker: &str) -> Result<Self, TransportError> {
        match source {
            Source::Paradex => {
                let mut feed = Self::new(source, &format!("{ticker}-USD-PERP"))?;
                feed.channels = vec![
                    format!("markets_summary.{}", feed.market),
                    format!("trades.{}", feed.market),
                ];
                Ok(feed)
            }
            Source::BinancePerpMarket => {
                let mut feed = Self::new(source, &format!("{ticker}USDT"))?;
                feed.channels.retain(|c| !c.ends_with("@forceOrder"));
                let (route, _) = feed.url.split_once('?').ok_or(TransportError)?;
                feed.url = format!("{route}?streams={}", feed.channels.join("/"));
                Ok(feed)
            }
            Source::ThalexTestnet if matches!(ticker, "BTC" | "ETH") => {
                let market = format!("{ticker}USD");
                Ok(Self {
                    source,
                    channels: vec![format!("price_index.{market}")],
                    url: crate::thalex_public::URL.to_owned(),
                    market,
                })
            }
            _ => Err(TransportError),
        }
    }

    pub(crate) fn new_paradex_deltas(symbol: &str) -> Result<Self, TransportError> {
        let mut feed = Self::new(Source::Paradex, symbol)?;
        feed.channels = vec![format!("order_book.{}.deltas", feed.market)];
        Ok(feed)
    }

    fn idle_timeout(&self) -> Duration {
        match self.source {
            Source::BinanceSpot => Duration::from_secs(65),
            Source::BinancePerpBook | Source::BinancePerpMarket => Duration::from_secs(300),
            Source::Paradex | Source::ThalexTestnet => Duration::from_secs(65),
        }
    }

    fn decode(
        &self,
        message: &Message,
        missing_acknowledgments: &mut usize,
    ) -> Result<Value, GapReason> {
        let mut row = match (self.source, message) {
            (Source::ThalexTestnet, Message::Text(text)) => {
                if self.channels[0].starts_with("price_index.") {
                    return crate::thalex_public::decode_index(
                        text,
                        &self.channels[0],
                        &self.market,
                        missing_acknowledgments,
                    );
                }
                return crate::thalex_public::decode(text, missing_acknowledgments);
            }
            (Source::Paradex, Message::Binary(bytes)) => {
                paradex_public::decode_paradex_frame(bytes.as_ref())
                    .map_err(|_| GapReason::Protocol)?
            }
            (Source::Paradex, Message::Text(text)) => {
                let row = paradex_public::decode_paradex_control(text.as_ref())
                    .map_err(|_| GapReason::Protocol)?;
                if row["payload"].get("error").is_none() {
                    self.acknowledge(&row, missing_acknowledgments)?;
                }
                return Ok(row);
            }
            (source, Message::Text(text)) => {
                binance_public::decode_binance_frame(text.as_ref(), source)
                    .map_err(|_| GapReason::Protocol)?
            }
            _ => return Err(GapReason::Protocol),
        };
        if row["kind"] == "control" {
            return Ok(row);
        }
        if row["market"].as_str() != Some(self.market.as_str()) {
            return Err(GapReason::UnexpectedStream);
        }
        if self.source == Source::Paradex && row["kind"] == "depth" {
            // The socket's sole book subscription disambiguates SBE snapshots.
            let channel = self
                .channels
                .iter()
                .find(|c| c.starts_with("order_book."))
                .ok_or(GapReason::UnexpectedStream)?;
            let delta_socket = channel.ends_with(".deltas");
            if !delta_socket && row["payload"]["pkg_type"] != "SNAPSHOT" {
                return Err(GapReason::UnexpectedStream);
            }
            row["channel"] = json!(channel);
        }
        let subscribed = row["channel"]
            .as_str()
            .is_some_and(|channel| self.channels.iter().any(|item| item == channel));
        if !subscribed {
            return Err(GapReason::UnexpectedStream);
        }
        Ok(row)
    }

    fn acknowledge(&self, row: &Value, missing: &mut usize) -> Result<(), GapReason> {
        let payload = &row["payload"];
        let index = payload["id"]
            .as_u64()
            .and_then(|id| usize::try_from(id).ok())
            .and_then(|id| id.checked_sub(1))
            .filter(|&index| index < self.channels.len())
            .ok_or(GapReason::Protocol)?;
        let bit = 1 << index;
        if *missing & bit == 0 || row["channel"].as_str() != Some(self.channels[index].as_str()) {
            return Err(GapReason::Protocol);
        }
        *missing &= !bit;
        Ok(())
    }
}

/// Local receipt clocks measured before payload decoding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Receipt {
    pub(crate) wall_ns: u64,
    pub(crate) monotonic_ns: u64,
}

impl Receipt {
    fn now(epoch: Instant) -> Self {
        let monotonic_ns = nanos(epoch.elapsed());
        let wall_ns = nanos(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default(),
        );
        Self {
            wall_ns,
            monotonic_ns,
        }
    }
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GapReason {
    ConnectFailed,
    ConnectionClosed,
    SocketError,
    IdleTimeout,
    SubscriptionTimeout,
    SubscriptionRejected,
    OversizedFrame,
    Protocol,
    UnexpectedStream,
    QueueOverflow,
    ServerShutdown,
    DepthSequenceGap,
    DepthCoverageExhausted,
}

impl GapReason {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::ConnectFailed => "connect_failed",
            Self::ConnectionClosed => "connection_closed",
            Self::SocketError => "socket_error",
            Self::IdleTimeout => "idle_timeout",
            Self::SubscriptionTimeout => "subscription_timeout",
            Self::SubscriptionRejected => "subscription_rejected",
            Self::OversizedFrame => "oversized_frame",
            Self::Protocol => "protocol_error",
            Self::UnexpectedStream => "unexpected_stream",
            Self::QueueOverflow => "queue_overflow",
            Self::ServerShutdown => "server_shutdown",
            Self::DepthSequenceGap => "depth_sequence_gap",
            Self::DepthCoverageExhausted => "depth_coverage_exhausted",
        }
    }
}

#[derive(Debug)]
pub(crate) enum WireFormat {
    Text,
    Binary,
}

#[derive(Debug)]
pub(crate) enum TransportEvent {
    SessionStarted {
        source: Source,
        session_id: u64,
        receipt: Receipt,
    },
    Frame {
        source: Source,
        session_id: u64,
        receipt: Receipt,
        row: Value,
        raw: Vec<u8>,
        wire_format: WireFormat,
    },
    Gap {
        source: Source,
        session_id: u64,
        receipt: Receipt,
        reason: GapReason,
    },
}

struct QueuedEvent {
    event: TransportEvent,
    // Keep the budget charged until the journal worker removes the event.
    _wire_bytes: Option<OwnedSemaphorePermit>,
}

/// Events waiting for the journal worker, in receipt order.
pub(crate) struct TransportReceiver(mpsc::Receiver<QueuedEvent>);

impl TransportReceiver {
    pub(crate) async fn recv(&mut self) -> Option<TransportEvent> {
        self.0.recv().await.map(|queued| queued.event)
    }

    pub(crate) fn blocking_recv(&mut self) -> Option<TransportEvent> {
        self.0.blocking_recv().map(|queued| queued.event)
    }

    pub(crate) fn try_recv(&mut self) -> Result<TransportEvent, mpsc::error::TryRecvError> {
        self.0.try_recv().map(|queued| queued.event)
    }
}

#[cfg(test)]
pub(crate) fn test_receiver(events: impl IntoIterator<Item = TransportEvent>) -> TransportReceiver {
    let (sender, receiver) = mpsc::channel(QUEUE_CAPACITY);
    for event in events {
        sender
            .try_send(QueuedEvent {
                event,
                _wire_bytes: None,
            })
            .unwrap();
    }
    TransportReceiver(receiver)
}

/// Spawn an independent reader. Drop the receiver or set stop to release its
/// socket. A gap precedes any subsequent session on the same receiver.
pub(crate) fn subscribe(
    feed: PublicFeed,
    receipt_epoch: Instant,
    stop: watch::Receiver<bool>,
    book: Option<LiveBinanceBook>,
) -> (TransportReceiver, JoinHandle<()>) {
    let (events, receiver) = mpsc::channel(QUEUE_CAPACITY);
    let task = tokio::spawn(run(feed, receipt_epoch, stop, events, book));
    (TransportReceiver(receiver), task)
}

async fn run(
    feed: PublicFeed,
    receipt_epoch: Instant,
    mut stop: watch::Receiver<bool>,
    events: mpsc::Sender<QueuedEvent>,
    book: Option<LiveBinanceBook>,
) {
    tokio::select! {
        biased;
        _ = stop.wait_for(|stopped| *stopped) => {}
        _ = events.closed() => {}
        _ = reconnect(&feed, receipt_epoch, &events, book) => {}
    }
}

async fn reconnect(
    feed: &PublicFeed,
    receipt_epoch: Instant,
    events: &mpsc::Sender<QueuedEvent>,
    mut book: Option<LiveBinanceBook>,
) {
    let wire_budget = Arc::new(Semaphore::new(QUEUED_WIRE_BYTES));
    let mut session_id = 0u64;
    let mut retry = INITIAL_RETRY;
    loop {
        // Keep one slot available for a lifecycle gap when a session overruns
        // its consumer. This task is the sole publisher for the receiver.
        let Ok(permits) = events.reserve_many(2).await else {
            return;
        };
        drop(permits);
        let Some(next_id) = session_id.checked_add(1) else {
            return;
        };
        session_id = next_id;
        let start = Instant::now();
        let session = Session {
            feed,
            epoch: receipt_epoch,
            id: session_id,
            events,
            wire_budget: &wire_budget,
        };
        if let Some(book) = &mut book {
            book.reset();
        }
        let (reason, server_delay) = session.connect(book.as_mut()).await;
        if !session.publish_gap(reason) {
            return;
        }
        if start.elapsed() >= STABLE_SESSION {
            retry = INITIAL_RETRY;
        }
        let delay = retry.max(server_delay);
        let Some(retry_at) = tokio::time::Instant::now().checked_add(delay) else {
            // A cooldown beyond the clock range can only be interrupted by shutdown.
            return pending().await;
        };
        tokio::time::sleep_until(retry_at).await;
        retry = (retry * 2).min(MAX_RETRY);
    }
}

struct Session<'a> {
    feed: &'a PublicFeed,
    epoch: Instant,
    id: u64,
    events: &'a mpsc::Sender<QueuedEvent>,
    wire_budget: &'a Arc<Semaphore>,
}

impl Session<'_> {
    async fn connect(&self, book: Option<&mut LiveBinanceBook>) -> (GapReason, Duration) {
        let config = WebSocketConfig::default()
            .read_buffer_size(16 * 1024)
            .write_buffer_size(0)
            .max_write_buffer_size(16 * 1024)
            .max_message_size(Some(MAX_FRAME_BYTES))
            .max_frame_size(Some(MAX_FRAME_BYTES));
        let connected = timeout(
            CONNECT_TIMEOUT,
            connect_async_with_config(self.feed.url.as_str(), Some(config), true),
        )
        .await;
        let mut socket = match connected {
            Ok(Ok((socket, _))) => socket,
            Ok(Err(error)) => {
                eprintln!("public WebSocket connection failed: {error}");
                return (GapReason::ConnectFailed, handshake_retry_delay(&error));
            }
            Err(_) => return (GapReason::ConnectFailed, Duration::ZERO),
        };
        let reason = match self.read(&mut socket, book).await {
            Err(reason) => reason,
            Ok(()) => GapReason::ConnectionClosed,
        };
        (reason, Duration::ZERO)
    }

    async fn read<S>(
        &self,
        socket: &mut WebSocketStream<S>,
        mut book: Option<&mut LiveBinanceBook>,
    ) -> Result<(), GapReason>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let source = self.feed.source;
        let session_id = self.id;
        self.ensure_queue_slot()?;
        self.publish(
            TransportEvent::SessionStarted {
                source,
                session_id,
                receipt: Receipt::now(self.epoch),
            },
            None,
        )?;
        let mut missing = 0;
        let acknowledgements_due = tokio::time::Instant::now() + SUBSCRIPTION_TIMEOUT;
        if source == Source::ThalexTestnet {
            let request = json!({"id":1,"method":"public/subscribe","params":{"channels":self.feed.channels}});
            write(
                timeout(
                    WRITE_TIMEOUT,
                    socket.send(Message::text(request.to_string())),
                )
                .await,
            )?;
            missing = 1;
        } else if source == Source::Paradex {
            for (index, channel) in self.feed.channels.iter().enumerate() {
                let request = json!({
                    "jsonrpc": "2.0",
                    "method": "subscribe",
                    "params": { "channel": channel },
                    "id": index + 1,
                });
                write(
                    timeout(
                        WRITE_TIMEOUT,
                        socket.send(Message::text(request.to_string())),
                    )
                    .await,
                )?;
                missing |= 1 << index;
            }
        }
        // The future belongs to this connection. A reconnect or book gap drops it.
        let mut snapshot: Option<SnapshotRequest> = None;
        let mut frame_ordinal = 0_u64;
        let mut idle_deadline = tokio::time::Instant::now() + self.feed.idle_timeout();
        loop {
            let (deadline, timeout_reason) = if missing == 0 {
                (idle_deadline, GapReason::IdleTimeout)
            } else {
                (acknowledgements_due, GapReason::SubscriptionTimeout)
            };
            let message = tokio::select! {
                biased;
                response = async { match snapshot.as_mut() {
                    Some(request) => request.await,
                    None => pending().await,
                }} => {
                    snapshot = None;
                    let book = book.as_deref_mut().ok_or(GapReason::Protocol)?;
                    if self.apply_snapshot(book, response)? {
                        snapshot = book.request_snapshot();
                    }
                    continue;
                }
                message = read_frame(socket, deadline, timeout_reason) => message?,
            };
            let receipt = Receipt::now(self.epoch);
            idle_deadline = tokio::time::Instant::now() + self.feed.idle_timeout();
            match message {
                Message::Ping(_) | Message::Close(_) => {
                    // Tungstenite queues the matching pong or close reply while reading.
                    write(timeout(WRITE_TIMEOUT, socket.flush()).await)?;
                    if message.is_close() {
                        return Ok(());
                    }
                }
                Message::Pong(_) => {}
                message => {
                    self.ensure_queue_slot()?;
                    let wire_bytes = self.reserve_wire_bytes(message.len())?;
                    let mut row = self.feed.decode(&message, &mut missing)?;
                    frame_ordinal = frame_ordinal.checked_add(1).ok_or(GapReason::Protocol)?;
                    row["frame_ordinal"] = json!(frame_ordinal);
                    let is_depth = row["kind"] == "depth";
                    let mut depth_gap = false;
                    if let Some(book) = book.as_deref_mut()
                        && is_depth
                    {
                        row["measurement_scope"] = json!("depth");
                        match book.shadow.observe_delta(&row) {
                            Ok(status) => {
                                row["depth_sequence_status"] = json!(depth_status_name(status));
                                if status == DepthStatus::AwaitingSnapshot {
                                    book.pending_ordinals.push(frame_ordinal);
                                    if snapshot.is_none() {
                                        snapshot = book.request_snapshot();
                                    }
                                }
                            }
                            Err(error) => {
                                snapshot = None;
                                book.pending_ordinals.clear();
                                depth_gap = true;
                                row["depth_sequence_status"] = json!("gap");
                                row["depth_error"] = json!(error.to_string());
                            }
                        }
                        row["binance_book"] = book_projection(&book.shadow);
                    }
                    let shutdown = row["channel"] == "!serverShutdown";
                    let rejected = row["kind"] == "control"
                        && (row["payload"].get("error").is_some()
                            || row["payload"].get("code").is_some());
                    let wire_format = if message.is_text() {
                        WireFormat::Text
                    } else {
                        WireFormat::Binary
                    };
                    self.publish(
                        TransportEvent::Frame {
                            source,
                            session_id,
                            receipt,
                            row,
                            raw: message.into_data().into(),
                            wire_format,
                        },
                        Some(wire_bytes),
                    )?;
                    if depth_gap {
                        self.publish_book_gap(GapReason::DepthSequenceGap, receipt)?;
                    }
                    if is_depth
                        && snapshot.is_none()
                        && let Some(book) = book.as_deref_mut()
                        && self.reseed_if_coverage_exhausted(book, receipt)?
                    {
                        snapshot = book.request_snapshot();
                    }
                    if rejected {
                        return Err(GapReason::SubscriptionRejected);
                    }
                    if shutdown {
                        return Err(GapReason::ServerShutdown);
                    }
                }
            }
        }
    }

    fn apply_snapshot(
        &self,
        book: &mut LiveBinanceBook,
        response: SnapshotResponse,
    ) -> Result<bool, GapReason> {
        let receipt = Receipt::now(self.epoch);
        book.schedule_retry(DEPTH_RETRY);
        let (payload, raw) = match response.and_then(|raw| Ok((parse_body(&raw)?, raw))) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                eprintln!("{} depth snapshot failed: {error}", self.feed.source.name());
                if let Some(delay) = error.retry_delay() {
                    book.schedule_retry(delay.max(DEPTH_RETRY));
                } else if error.is_permanent() {
                    book.retry_at = None;
                }
                return Ok(true);
            }
        };
        self.ensure_queue_slot()?;
        let bytes = self.reserve_wire_bytes(raw.len())?;
        let sequence = payload["lastUpdateId"].as_u64();
        let times = snapshot_times(&payload);
        let (event_ns, transaction_ns) = times.as_ref().copied().unwrap_or_default();
        let mut replay = DepthAlignment::default();
        let alignment = match times {
            Ok(_) => book
                .shadow
                .install_snapshot_with_replay(&payload, |status| replay.record(status))
                .map_err(|error| error.to_string()),
            Err(error) => {
                book.shadow.reset();
                Err(error.to_string())
            }
        };
        let (status, reason, retry) = match alignment {
            Ok(SnapshotStatus::Retry { .. }) => ("retry", None, true),
            Ok(SnapshotStatus::AwaitingBridge) => ("awaiting_bridge", None, false),
            Ok(SnapshotStatus::Bridged { .. }) => ("bridged", None, false),
            Err(error) => ("gap", Some(error), false),
        };
        let alignment_row = match (retry, sequence) {
            (false, Some(snapshot_id)) => Some(
                replay
                    .into_row(
                        &self.feed.market,
                        snapshot_id,
                        &book.pending_ordinals,
                        reason.is_none(),
                    )
                    .ok_or(GapReason::Protocol)?,
            ),
            _ => None,
        };
        let gap_without_snapshot_id = reason.is_some() && sequence.is_none();
        if !retry {
            book.pending_ordinals.clear();
        }
        self.ensure_queue_slots(
            1 + usize::from(alignment_row.is_some())
                + usize::from(gap_without_snapshot_id || book.shadow.book().coverage_exhausted()),
        )?;
        let time_basis = (event_ns.is_some() || transaction_ns.is_some()).then_some("unix_ms");
        let row = json!({
            "kind":"depth_snapshot","market":self.feed.market,"encoding":"json",
            "measurement_scope":"depth",
            "source_event_time_ns":event_ns,"source_transaction_time_ns":transaction_ns,
            "source_time_basis":time_basis,"source_sequence":sequence,
            "depth_sequence_status":status,"depth_error":reason,
            "binance_book":book_projection(&book.shadow),"payload":payload,
        });
        self.publish(
            TransportEvent::Frame {
                source: self.feed.source,
                session_id: self.id,
                receipt,
                row,
                raw,
                wire_format: WireFormat::Text,
            },
            Some(bytes),
        )?;
        if let Some(row) = alignment_row {
            self.publish(
                TransportEvent::Frame {
                    source: self.feed.source,
                    session_id: self.id,
                    receipt,
                    row,
                    raw: Vec::new(),
                    wire_format: WireFormat::Text,
                },
                None,
            )?;
        }
        if gap_without_snapshot_id {
            self.publish_book_gap(GapReason::DepthSequenceGap, receipt)?;
        }
        Ok(retry || self.reseed_if_coverage_exhausted(book, receipt)?)
    }

    fn reseed_if_coverage_exhausted(
        &self,
        book: &mut LiveBinanceBook,
        receipt: Receipt,
    ) -> Result<bool, GapReason> {
        if !book.shadow.book().coverage_exhausted() {
            return Ok(false);
        }
        self.publish_book_gap(GapReason::DepthCoverageExhausted, receipt)?;
        // Buffer the next diffs so they can bridge the replacement snapshot.
        book.reset();
        Ok(true)
    }

    fn publish_book_gap(&self, reason: GapReason, receipt: Receipt) -> Result<(), GapReason> {
        self.ensure_queue_slot()?;
        self.publish(
            TransportEvent::Gap {
                source: self.feed.source,
                session_id: self.id,
                receipt,
                reason,
            },
            None,
        )
    }

    fn ensure_queue_slot(&self) -> Result<(), GapReason> {
        self.ensure_queue_slots(1)
    }

    fn ensure_queue_slots(&self, slots: usize) -> Result<(), GapReason> {
        if self.events.is_closed() {
            return Err(GapReason::ConnectionClosed);
        }
        if self.events.capacity() <= slots {
            eprintln!("public queue overflow: event slots exhausted");
            return Err(GapReason::QueueOverflow);
        }
        Ok(())
    }

    fn reserve_wire_bytes(&self, bytes: usize) -> Result<OwnedSemaphorePermit, GapReason> {
        let bytes = u32::try_from(bytes).map_err(|_| GapReason::OversizedFrame)?;
        Arc::clone(self.wire_budget)
            .try_acquire_many_owned(bytes)
            .map_err(|_| {
                eprintln!("public queue overflow: wire-byte budget exhausted");
                GapReason::QueueOverflow
            })
    }

    fn publish(
        &self,
        event: TransportEvent,
        wire_bytes: Option<OwnedSemaphorePermit>,
    ) -> Result<(), GapReason> {
        self.events
            .try_send(QueuedEvent {
                event,
                _wire_bytes: wire_bytes,
            })
            .map_err(|_| GapReason::ConnectionClosed)
    }

    fn publish_gap(&self, reason: GapReason) -> bool {
        self.publish(
            TransportEvent::Gap {
                source: self.feed.source,
                session_id: self.id,
                receipt: Receipt::now(self.epoch),
                reason,
            },
            None,
        )
        .is_ok()
    }
}

async fn read_frame<S>(
    socket: &mut WebSocketStream<S>,
    deadline: tokio::time::Instant,
    timeout_reason: GapReason,
) -> Result<Message, GapReason>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let next = timeout_at(deadline, socket.next())
        .await
        .map_err(|_| timeout_reason)?;
    // Tokio's timeout polls the socket first, so a ready frame can win after expiry.
    if tokio::time::Instant::now() >= deadline {
        return Err(timeout_reason);
    }
    next.ok_or(GapReason::ConnectionClosed)?
        .map_err(socket_error)
}

fn handshake_retry_delay(error: &WebSocketError) -> Duration {
    match error {
        WebSocketError::Http(response) => {
            server_retry_delay(response.status(), retry_after(response.headers()))
                .unwrap_or_default()
        }
        _ => Duration::ZERO,
    }
}

fn socket_error(error: WebSocketError) -> GapReason {
    match error {
        WebSocketError::ConnectionClosed | WebSocketError::AlreadyClosed => {
            GapReason::ConnectionClosed
        }
        WebSocketError::Capacity(_) => GapReason::OversizedFrame,
        WebSocketError::Protocol(_) | WebSocketError::Utf8(_) => GapReason::Protocol,
        _ => GapReason::SocketError,
    }
}

fn write(
    result: Result<Result<(), WebSocketError>, tokio::time::error::Elapsed>,
) -> Result<(), GapReason> {
    result
        .map_err(|_| GapReason::SocketError)?
        .map_err(socket_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_capture::capture_row;
    use crate::normalize::normalize;
    use crate::shared_books::SharedBooks;
    use tokio::io::duplex;
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_async;
    use tokio_tungstenite::tungstenite::protocol::Role;

    const BBO: &str = r#"{"stream":"btcusdt@bookTicker","data":{"u":1,"s":"BTCUSDT","b":"1","B":"2","a":"3","A":"4"}}"#;

    fn paradex_book_frame(sequence: i64, package: u8, bid: i64) -> Message {
        const MARKET: &[u8] = b"BTC-USD-PERP";
        let ask = bid + 100_000_000;
        let size = 1_000_000_i64;
        // SBE 1:1 BookEvent header, fixed fields, and the two level groups.
        let mut bytes = vec![89, 0, 3, 0, 1, 0, 1, 0];
        bytes.extend(1_700_000_000_000_000_i64.to_le_bytes());
        bytes.extend(sequence.to_le_bytes());
        bytes.push(package);
        for field in [bid, size, ask, size, 0, bid, size, ask, size] {
            bytes.extend(field.to_le_bytes());
        }
        for price in [bid, ask] {
            bytes.extend([16, 0, 1, 0]);
            bytes.extend(price.to_le_bytes());
            bytes.extend(size.to_le_bytes());
        }
        bytes.push(u8::try_from(MARKET.len()).unwrap());
        bytes.extend(MARKET);
        Message::binary(bytes)
    }

    #[tokio::test]
    async fn socket_reconnect_requires_a_new_book_snapshot_and_stop_interrupts_backoff() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let source = Source::Paradex;
        let mut feed = PublicFeed::new_paradex_deltas("BTC-USD-PERP").unwrap();
        feed.url = format!("ws://{}", listener.local_addr().unwrap());
        let (stop, stop_rx) = watch::channel(false);
        let (mut receiver, reader) = subscribe(feed, Instant::now(), stop_rx, None);

        let server = tokio::spawn(async move {
            for frames in [
                vec![paradex_book_frame(40, 0, 10_000_000_000)],
                vec![
                    // This delta could advance the old book if its depth survived the gap.
                    paradex_book_frame(41, 1, 10_050_000_000),
                    paradex_book_frame(1, 0, 10_200_000_000),
                ],
            ] {
                let (stream, _) = listener.accept().await.unwrap();
                let mut socket = accept_async(stream).await.unwrap();
                let subscription = socket.next().await.unwrap().unwrap().into_text().unwrap();
                assert_eq!(
                    serde_json::from_str::<Value>(&subscription).unwrap(),
                    json!({"jsonrpc":"2.0","method":"subscribe","id":1,
                           "params":{"channel":"order_book.BTC-USD-PERP.deltas"}})
                );
                socket
                    .send(Message::text(
                        r#"{"jsonrpc":"2.0","id":1,"result":{"channel":"order_book.BTC-USD-PERP.deltas"}}"#,
                    ))
                    .await
                    .unwrap();
                for frame in frames {
                    socket.send(frame).await.unwrap();
                }
                socket.close(None).await.unwrap();
                let _ = socket.next().await;
            }
        });

        let expected = [
            (1, "connection_start", None, None),
            (1, "control", Some(1), None),
            (1, "depth", Some(2), Some((40, 10_000_000_000))),
            (1, "gap", None, None),
            (2, "connection_start", None, None),
            (2, "control", Some(1), None),
            (2, "depth", Some(2), None),
            (2, "depth", Some(3), Some((1, 10_200_000_000))),
            (2, "gap", None, None),
        ];
        let (mut ordinal, mut session) = (0, 0);
        let mut books = SharedBooks::default();
        timeout(Duration::from_secs(5), async {
            for (index, expected) in expected.into_iter().enumerate() {
                let event = receiver.recv().await.expect("public reader stopped early");
                let (observed_source, session_id, Value::Object(mut row)) =
                    capture_row(event, &mut ordinal, &mut session).unwrap()
                else {
                    panic!("expected a capture record");
                };
                assert_eq!(observed_source, source);
                row.insert("source".into(), json!(source.name()));
                let event = normalize(&row, u64::try_from(index).unwrap() + 1).unwrap();
                books.observe(source, &row, &event);
                let kind = row["kind"].as_str().unwrap();
                let book = books
                    .at(source, event.available_ns)
                    .map(|top| (top.sequence, top.top.bid.price_ticks));
                assert_eq!((session_id, kind, event.ordinal, book), expected);
                if kind == "gap" {
                    assert_eq!(row["reason"], "connection_closed");
                }
            }
        })
        .await
        .expect("sessions did not reconnect");

        stop.send(true).unwrap();
        timeout(INITIAL_RETRY, reader)
            .await
            .expect("reader stayed in reconnect backoff")
            .unwrap();
        assert!(receiver.recv().await.is_none());
        timeout(Duration::from_secs(1), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[test]
    fn handshake_honors_server_cooldown_before_reconnect() {
        use tokio_tungstenite::tungstenite::http::Response;

        for (status, retry_seconds) in [(429_u16, 600), (418, 86400), (503, 120), (403, 0)] {
            let response = Response::builder()
                .status(status)
                .header("Retry-After", retry_seconds.to_string())
                .body(None)
                .unwrap();
            let error = WebSocketError::Http(Box::new(response));
            assert_eq!(
                handshake_retry_delay(&error),
                Duration::from_secs(retry_seconds)
            );
        }
    }

    #[tokio::test]
    async fn rejects_ready_ack_after_subscription_deadline() {
        let (client, server) = duplex(4096);
        let mut client = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
        server
            .send(Message::text(
                r#"{"jsonrpc":"2.0","id":1,"result":{"channel":"bbo.BTC-USD-PERP"}}"#,
            ))
            .await
            .unwrap();

        let deadline = tokio::time::Instant::now() - Duration::from_millis(1);
        let reason = read_frame(&mut client, deadline, GapReason::SubscriptionTimeout)
            .await
            .unwrap_err();
        assert_eq!(reason, GapReason::SubscriptionTimeout);
    }

    #[tokio::test]
    async fn captures_snapshot_source_clock_and_marks_invalid_timestamp_as_gap() {
        let (events, receiver) = mpsc::channel(QUEUE_CAPACITY);
        let mut receiver = TransportReceiver(receiver);
        let wire_budget = Arc::new(Semaphore::new(QUEUED_WIRE_BYTES));
        let source = Source::BinancePerpBook;
        let market = "BTCUSDT";
        let feed = PublicFeed::new(source, market).unwrap();
        let session = Session {
            feed: &feed,
            epoch: Instant::now(),
            id: 1,
            events: &events,
            wire_budget: &wire_budget,
        };
        let metadata = json!({"symbols":[{"symbol":market,"filters":[
            {"filterType":"PRICE_FILTER","tickSize":"0.01"},
            {"filterType":"LOT_SIZE","stepSize":"0.001"}
        ]}]});
        let rest = BinanceRest::new(source, market).unwrap();
        let shadow = BinanceShadow::new(source, market, &metadata).unwrap();
        let mut book = LiveBinanceBook::new(rest, shadow);

        for (raw, expected_status) in [
            (
                r#"{"lastUpdateId":1,"E":1700000000123,"T":1700000000122,"bids":[],"asks":[]}"#,
                "awaiting_bridge",
            ),
            (
                r#"{"lastUpdateId":1,"E":"1700000000123","T":1700000000122,"bids":[],"asks":[]}"#,
                "gap",
            ),
        ] {
            session
                .apply_snapshot(&mut book, Ok(raw.as_bytes().to_vec()))
                .unwrap();
            let TransportEvent::Frame { row, raw: wire, .. } = receiver.try_recv().unwrap() else {
                panic!("expected a snapshot frame");
            };
            assert_eq!(wire, raw.as_bytes());
            assert_eq!(row["depth_sequence_status"], expected_status);
            if expected_status == "awaiting_bridge" {
                assert_eq!(row["source_event_time_ns"], 1_700_000_000_123_000_000_u64);
                assert_eq!(
                    row["source_transaction_time_ns"],
                    1_700_000_000_122_000_000_u64
                );
                assert_eq!(row["source_time_basis"], "unix_ms");
            } else {
                assert_eq!(
                    row["depth_error"],
                    "Binance depth snapshot contains invalid E timestamp"
                );
                assert_eq!(row["source_time_basis"], Value::Null);
            }
            let TransportEvent::Frame {
                row: alignment,
                raw,
                ..
            } = receiver.try_recv().unwrap()
            else {
                panic!("expected snapshot alignment");
            };
            assert!(raw.is_empty());
            assert_eq!(alignment["kind"], "depth_alignment");
            assert_eq!(alignment["snapshot_id"], 1);
            assert_eq!(alignment["buffered_update_statuses"], json!([]));
            assert_eq!(
                alignment["state"],
                if expected_status == "gap" {
                    "gap"
                } else {
                    "snapshot_installed"
                }
            );
        }
    }

    #[tokio::test]
    async fn depleted_snapshot_coverage_reserves_one_reseed_and_buffers_later_diffs() {
        let (client, server) = duplex(32 * 1024);
        let mut client = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
        let (events, receiver) = mpsc::channel(QUEUE_CAPACITY);
        let mut receiver = TransportReceiver(receiver);
        let wire_budget = Arc::new(Semaphore::new(QUEUED_WIRE_BYTES));
        let source = Source::BinanceSpot;
        let market = "BTCUSDT";
        let feed = PublicFeed::new(source, market).unwrap();
        let session = Session {
            feed: &feed,
            epoch: Instant::now(),
            id: 7,
            events: &events,
            wire_budget: &wire_budget,
        };
        let metadata = json!({"symbols":[{"symbol":market,"filters":[
            {"filterType":"PRICE_FILTER","tickSize":"1"},
            {"filterType":"LOT_SIZE","stepSize":"1"}
        ]}]});
        let rest = BinanceRest::new(source, market).unwrap();
        let shadow = BinanceShadow::new(source, market, &metadata).unwrap();
        let mut book = LiveBinanceBook::new(rest, shadow);
        let prices = 101..101 + crate::binance_rest::DEPTH_LIMIT;
        let asks: Vec<_> = prices
            .clone()
            .map(|price| [price.to_string(), "1".into()])
            .collect();
        book.shadow
            .install_snapshot(&json!({"lastUpdateId": 10, "bids": [["100", "1"]], "asks": asks}))
            .unwrap();

        let reserved_at = tokio::time::Instant::now() + Duration::from_secs(30);
        book.retry_at = Some(reserved_at);
        let deletions: Vec<_> = prices
            .map(|price| [price.to_string(), "0".into()])
            .collect();
        for (sequence, asks) in [(11, json!(deletions)), (12, json!([])), (13, json!([]))] {
            if sequence == 13 {
                server.send(Message::text(BBO)).await.unwrap();
            }
            let frame = json!({
                "stream": "btcusdt@depth@100ms",
                "data": {"e":"depthUpdate","E":1700000000000_u64,"s":market,
                         "U":sequence,"u":sequence,"b":[],"a":asks}
            });
            server.send(Message::text(frame.to_string())).await.unwrap();
        }
        server.close(None).await.unwrap();
        let result = timeout(
            Duration::from_secs(1),
            session.read(&mut client, Some(&mut book)),
        )
        .await
        .unwrap();
        assert!(matches!(result, Ok(()) | Err(GapReason::ConnectionClosed)));
        assert_eq!(book.retry_at, Some(reserved_at + DEPTH_RETRY));

        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::SessionStarted { .. })
        ));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Frame { row, .. })
                if row["binance_book"]["sequence"] == 11 && row["binance_book"]["best"].is_null()
        ));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Gap {
                session_id: 7,
                reason: GapReason::DepthCoverageExhausted,
                ..
            })
        ));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Frame { row, .. })
                if row["source_sequence"] == 12 && row["frame_ordinal"] == 2
                    && row["depth_sequence_status"] == "awaiting_snapshot"
        ));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Frame { row, .. })
                if row["kind"] == "bbo" && row["frame_ordinal"] == 3
        ));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Frame { row, .. })
                if row["source_sequence"] == 13 && row["frame_ordinal"] == 4
                    && row["depth_sequence_status"] == "awaiting_snapshot"
        ));

        let older = br#"{"lastUpdateId":11,"bids":[["100","1"]],"asks":[["2000","2"]]}"#;
        assert!(
            session
                .apply_snapshot(&mut book, Ok(older.to_vec()))
                .unwrap()
        );
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Frame { row, .. })
                if row["kind"] == "depth_snapshot" && row["depth_sequence_status"] == "retry"
        ));
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));

        let replacement = br#"{"lastUpdateId":12,"bids":[["100","1"]],"asks":[["2000","2"]]}"#;
        assert!(
            !session
                .apply_snapshot(&mut book, Ok(replacement.to_vec()))
                .unwrap()
        );
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Frame { row, .. })
                if row["binance_book"]["sequence"] == 13
                    && row["binance_book"]["best"]["ask_ticks"] == 2000
        ));
        let TransportEvent::Frame { row, .. } = receiver.try_recv().unwrap() else {
            panic!("expected replacement snapshot alignment");
        };
        assert_eq!(
            row,
            json!({
                "kind":"depth_alignment", "state":"snapshot_installed", "market":market,
                "snapshot_id":12, "buffered_update_statuses":[
                    {"frame_ordinal":2, "status":"pre_snapshot"},
                    {"frame_ordinal":4, "status":"bridged"},
                ],
            })
        );
    }

    #[test]
    fn routes_binance_products_to_their_public_streams() {
        let book = PublicFeed::new(Source::BinancePerpBook, "BTCUSDT").unwrap();
        let market = PublicFeed::new(Source::BinancePerpMarket, "BTCUSDT").unwrap();
        assert_eq!(
            book.url,
            "wss://fstream.binance.com/public/stream?streams=btcusdt@bookTicker/btcusdt@depth@100ms"
        );
        assert_eq!(
            market.url,
            "wss://fstream.binance.com/market/stream?streams=btcusdt@aggTrade/btcusdt@markPrice@1s/btcusdt@forceOrder"
        );
    }

    #[test]
    fn rejects_symbol_that_changes_the_endpoint_or_subscription() {
        assert!(PublicFeed::new(Source::BinanceSpot, "BTCUSDT/ethusdt").is_err());
        assert!(PublicFeed::new(Source::Paradex, "BTC-USD-PERP?foo=bar").is_err());
    }

    #[test]
    fn comparison_accepts_early_thalex_index_only_for_requested_market() {
        let feed = PublicFeed::comparison(Source::ThalexTestnet, "ETH").unwrap();
        let mut missing = 1;
        let raw = r#"{"channel_name":"price_index.ETHUSD","notification":{"index_name":"ETHUSD","price":1200,"timestamp":400}}"#;
        let row = feed.decode(&Message::text(raw), &mut missing).unwrap();
        assert_eq!(row["kind"], "index");
        assert_eq!(missing, 1);
        let ack = r#"{"id":1,"result":["price_index.ETHUSD"]}"#;
        feed.decode(&Message::text(ack), &mut missing).unwrap();
        assert_eq!(missing, 0);
        assert!(
            feed.decode(&Message::text(raw.replace("ETH", "BTC")), &mut missing)
                .is_err()
        );
    }

    #[test]
    fn bounds_paradex_acknowledgements_to_requested_channels_and_ids() {
        let feed = PublicFeed::new(Source::Paradex, "BTC-USD-PERP").unwrap();
        let ack = r#"{"jsonrpc":"2.0","id":2,"result":{"channel":"order_book.BTC-USD-PERP.snapshot@15@50ms"}}"#;
        let mut missing = 0b111;
        assert!(feed.decode(&Message::text(ack), &mut missing).is_ok());
        assert_eq!(missing, 0b101);
        assert_eq!(
            feed.decode(&Message::text(ack), &mut missing),
            Err(GapReason::Protocol)
        );
    }

    #[test]
    fn preserves_rejected_subscription_control_for_capture() {
        let feed = PublicFeed::new(Source::Paradex, "BTC-USD-PERP").unwrap();
        let error =
            r#"{"jsonrpc":"2.0","id":4,"error":{"code":-32602,"message":"unsupported channel"}}"#;
        let row = feed.decode(&Message::text(error), &mut 0b1111).unwrap();
        assert_eq!(row["payload"]["error"]["message"], "unsupported channel");
    }

    #[test]
    fn identifies_paradex_book_packages_on_the_public_socket() {
        for (package, suffix) in [(0, "snapshot@15@50ms"), (1, "deltas")] {
            let feed = if package == 0 {
                PublicFeed::new(Source::Paradex, "BTC-USD-PERP").unwrap()
            } else {
                PublicFeed::new_paradex_deltas("BTC-USD-PERP").unwrap()
            };
            let mut bytes = vec![89, 0, 3, 0, 1, 0, 1, 0];
            bytes.extend([0; 16]);
            bytes.push(package);
            bytes.extend([0; 72]);
            bytes.extend([16, 0, 0, 0, 16, 0, 0, 0]);
            bytes.push(12);
            bytes.extend(b"BTC-USD-PERP");
            let frame = Message::binary(bytes);
            let row = feed.decode(&frame, &mut 0).unwrap();
            assert_eq!(row["channel"], format!("order_book.BTC-USD-PERP.{suffix}"));
        }
    }

    #[tokio::test]
    async fn reads_data_and_flushes_the_matching_pong() {
        let (client, server) = duplex(4096);
        let mut client = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
        let (events, receiver) = mpsc::channel(QUEUE_CAPACITY);
        let mut receiver = TransportReceiver(receiver);
        let wire_budget = Arc::new(Semaphore::new(QUEUED_WIRE_BYTES));
        let feed = PublicFeed::new(Source::BinanceSpot, "BTCUSDT").unwrap();
        let session = Session {
            feed: &feed,
            epoch: Instant::now(),
            id: 7,
            events: &events,
            wire_budget: &wire_budget,
        };

        let market = async {
            server
                .send(Message::Ping(vec![1, 2, 3].into()))
                .await
                .unwrap();
            let reply = server.next().await.unwrap().unwrap();
            assert_eq!(reply, Message::Pong(vec![1, 2, 3].into()));
            server.send(Message::text(BBO)).await.unwrap();
            server.close(None).await.unwrap();
            let _ = server.next().await;
        };
        let (result, _) = timeout(Duration::from_secs(1), async {
            tokio::join!(session.read(&mut client, None), market)
        })
        .await
        .unwrap();
        assert!(matches!(result, Ok(()) | Err(GapReason::ConnectionClosed)));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::SessionStarted { session_id: 7, .. })
        ));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Frame { session_id: 7, row, raw, wire_format: WireFormat::Text, .. })
                if row["kind"] == "bbo" && raw == BBO.as_bytes()
        ));
    }

    #[tokio::test]
    async fn reserve_allows_a_gap_after_queue_overflow() {
        let (client, server) = duplex(4096);
        let mut client = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
        let (events, receiver) = mpsc::channel(2);
        let mut receiver = TransportReceiver(receiver);
        let wire_budget = Arc::new(Semaphore::new(QUEUED_WIRE_BYTES));
        let feed = PublicFeed::new(Source::BinanceSpot, "BTCUSDT").unwrap();
        let session = Session {
            feed: &feed,
            epoch: Instant::now(),
            id: 1,
            events: &events,
            wire_budget: &wire_budget,
        };
        server.send(Message::text(BBO)).await.unwrap();
        let reason = session.read(&mut client, None).await.unwrap_err();
        assert_eq!(reason, GapReason::QueueOverflow);
        assert!(session.publish_gap(reason));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::SessionStarted { session_id: 1, .. })
        ));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Gap {
                reason: GapReason::QueueOverflow,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn absorbs_a_burst_larger_than_one_journal_batch() {
        let (client, server) = duplex(16 * 1024);
        let mut client = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
        let (events, receiver) = mpsc::channel(QUEUE_CAPACITY);
        let mut receiver = TransportReceiver(receiver);
        let wire_budget = Arc::new(Semaphore::new(QUEUED_WIRE_BYTES));
        let feed = PublicFeed::new(Source::BinanceSpot, "BTCUSDT").unwrap();
        let session = Session {
            feed: &feed,
            epoch: Instant::now(),
            id: 1,
            events: &events,
            wire_budget: &wire_budget,
        };
        for sequence in 1..=96 {
            let raw = BBO.replace("\"u\":1", &format!("\"u\":{sequence}"));
            server.send(Message::text(raw)).await.unwrap();
        }
        server.close(None).await.unwrap();
        let result = timeout(Duration::from_secs(1), session.read(&mut client, None))
            .await
            .unwrap();
        assert!(matches!(result, Ok(()) | Err(GapReason::ConnectionClosed)));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::SessionStarted { .. })
        ));
        for sequence in 1..=96 {
            assert!(
                matches!(receiver.try_recv(), Ok(TransportEvent::Frame { row, .. })
                if row["source_sequence"] == sequence)
            );
        }
        assert_eq!(wire_budget.available_permits(), QUEUED_WIRE_BYTES);
    }

    #[tokio::test]
    async fn publishes_gap_when_wire_budget_is_full_and_releases_bytes_on_dequeue() {
        let (client, server) = duplex(4096);
        let mut client = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
        let mut server = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
        let (events, receiver) = mpsc::channel(QUEUE_CAPACITY);
        let mut receiver = TransportReceiver(receiver);
        let wire_budget = Arc::new(Semaphore::new(BBO.len()));
        let feed = PublicFeed::new(Source::BinanceSpot, "BTCUSDT").unwrap();
        let session = Session {
            feed: &feed,
            epoch: Instant::now(),
            id: 1,
            events: &events,
            wire_budget: &wire_budget,
        };
        server.send(Message::text(BBO)).await.unwrap();
        server.send(Message::text(BBO)).await.unwrap();
        let reason = session.read(&mut client, None).await.unwrap_err();
        assert_eq!(reason, GapReason::QueueOverflow);
        assert!(session.publish_gap(reason));
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::SessionStarted { .. })
        ));
        assert_eq!(wire_budget.available_permits(), 0);
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Frame { .. })
        ));
        assert_eq!(wire_budget.available_permits(), BBO.len());
        assert!(matches!(
            receiver.try_recv(),
            Ok(TransportEvent::Gap {
                reason: GapReason::QueueOverflow,
                ..
            })
        ));
    }
}
#[tokio::test]
async fn cancelling_snapshot_preserves_the_next_request_cooldown() {
    let metadata = json!({"symbols":[{"symbol":"BTCUSDT","filters":[
        {"filterType":"PRICE_FILTER","tickSize":"0.10"},
        {"filterType":"LOT_SIZE","stepSize":"0.001"}
    ]}]});
    let rest = BinanceRest::new(Source::BinanceSpot, "BTCUSDT").unwrap();
    let shadow = BinanceShadow::new(Source::BinanceSpot, "BTCUSDT", &metadata).unwrap();
    let mut book = LiveBinanceBook::new(rest, shadow);
    let now = tokio::time::Instant::now();
    drop(book.request_snapshot());
    assert!(book.retry_at.unwrap() >= now + DEPTH_RETRY);
    book.shadow.reset();
    let reserved = book.retry_at.unwrap();
    drop(book.request_snapshot());
    assert!(book.retry_at.unwrap() >= reserved + DEPTH_RETRY);
}
