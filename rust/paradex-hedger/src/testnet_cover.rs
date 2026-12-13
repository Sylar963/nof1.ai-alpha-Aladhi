//! One operator-initiated Thalex testnet market cover with a durable receipt.

use crate::binance_public::parse_checked_json;
use crate::thalex_account::{
    ThalexCredentials, ThalexPrivateError, ThalexRpcObservation, decode_rpc_result,
    write_private_output,
};
use crate::thalex_exit_evidence::{
    ExitBook, ExitEvidenceReason, normalize_book, normalize_instrument,
};
use crate::thalex_profit::atoms;
use crate::thalex_public::{MARKET, URL};
use futures_util::{SinkExt, StreamExt};
use hedger_core::portfolio::AccountKey;
use ring::rand::{SecureRandom, SystemRandom};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::future::{Future, poll_fn};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::task::Poll;
use std::time::{Duration, SystemTime};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio::time::{Instant, timeout, timeout_at};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async_with_config,
    tungstenite::{Message, protocol::WebSocketConfig},
};

const AMOUNT_BTC: f64 = 0.01;
const AMOUNT_BASE_NANOS: i64 = 10_000_000;
const BASE_PLACES: i32 = 9;
const QUOTE_PLACES: i32 = 6;
const MAX_IMPACT_BPS: u32 = 22;
const MAX_AGE: Duration = Duration::from_secs(3);
const MAX_AGE_NS: u64 = 3_000_000_000;
const RPC_TIMEOUT: Duration = Duration::from_secs(8);
const FRAME_LIMIT: usize = 2 * 1024 * 1024;
const INSERT: &str = "private/insert";
const BREAKDOWN: &str = "private/account_breakdown";
const OPEN_ORDERS: &str = "private/open_orders";
const CONDITIONAL_ORDERS: &str = "private/open_conditional_orders";
const IOC: &str = "immediate_or_cancel";

/// Only these local, typed reasons may be displayed without a receipt.
#[derive(Debug, thiserror::Error)]
pub(crate) enum Preflight {
    #[error("This cover requires an existing BTC perpetual short of at least 0.01 BTC.")]
    Short,
    #[error("An active or conditional order can change the BTC perpetual position.")]
    Pending,
    #[error("The BTC perpetual instrument parameters are missing or invalid.")]
    Instrument,
    #[error("The venue minimum or lot increment does not allow a 0.01 BTC cover.")]
    Size,
    #[error("The BTC perpetual position does not match the venue lot increment.")]
    Position,
    #[error(
        "The BTC perpetual order book timestamp is missing, invalid or ahead of the local clock."
    )]
    BookTime,
    #[error("The BTC perpetual order book is empty on at least one side.")]
    Empty,
    #[error("The BTC perpetual order book is missing or malformed.")]
    Book,
    #[error("Only {available} BTC of outright ask depth was available for the 0.01 BTC cover.")]
    Depth { available: f64 },
    #[error("The estimated sweep exceeds the {MAX_IMPACT_BPS} bps impact limit.")]
    Impact,
    #[error("The desk could not generate an order identifier.")]
    Identifier,
}

pub(crate) fn run(args: impl Iterator<Item = OsString>) -> crate::Result<()> {
    let (env_file, output) = parse_args(args)?;
    require_new_receipt(&output)?;
    let credentials = ThalexCredentials::load(Some(&env_file))?;
    run_with_credentials(&credentials, &output)
}

/// Reuses the dashboard's loaded identity so editing dotenv cannot switch accounts.
pub(crate) fn run_with_credentials(
    credentials: &ThalexCredentials,
    output: &Path,
) -> crate::Result<()> {
    require_new_receipt(output)?;
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            let (mut session, account) = Session::connect(credentials).await?;
            cover(&mut session, &account, output).await
        })
}

fn parse_args(mut args: impl Iterator<Item = OsString>) -> crate::Result<(PathBuf, PathBuf)> {
    let usage = "expected --env-file FILE --output NEW_PRIVATE_FILE";
    let (mut env_file, mut output) = (None, None);
    while let Some(flag) = args.next() {
        let slot = match flag.to_str() {
            Some("--env-file") => &mut env_file,
            Some("--output") => &mut output,
            _ => return Err(usage.into()),
        };
        if slot.is_some() {
            return Err(usage.into());
        }
        *slot = Some(PathBuf::from(args.next().ok_or(usage)?));
    }
    Ok((env_file.ok_or(usage)?, output.ok_or(usage)?))
}

fn require_new_receipt(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "testnet cover requires a new receipt file",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

trait WebSocketIo: AsyncRead + AsyncWrite + Unpin {}

impl<S: AsyncRead + AsyncWrite + Unpin> WebSocketIo for S {}

struct Session<S> {
    socket: WebSocketStream<S>,
    next_id: u64,
    origin: Instant,
    send_failed: bool,
}

struct Observation {
    rpc: ThalexRpcObservation,
    requested: Instant,
}

impl Session<MaybeTlsStream<TcpStream>> {
    async fn connect(credentials: &ThalexCredentials) -> crate::Result<(Self, AccountKey)> {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let config = WebSocketConfig::default()
            .max_message_size(Some(FRAME_LIMIT))
            .max_frame_size(Some(FRAME_LIMIT));
        let (socket, _) = timeout(
            RPC_TIMEOUT,
            connect_async_with_config(URL, Some(config), true),
        )
        .await
        .map_err(|_| ThalexPrivateError::Timeout("connection"))?
        .map_err(|_| ThalexPrivateError::Transport)?;
        let mut session = Self {
            socket,
            next_id: 1,
            origin: Instant::now(),
            send_failed: false,
        };
        let params = credentials.login_params(SystemTime::now())?;
        let login = session.call("public/login", params, None).await?;
        let account = credentials.authenticated_account(&login.rpc.value)?;
        Ok((session, account))
    }
}

impl<S: WebSocketIo> Session<S> {
    async fn call(
        &mut self,
        method: &'static str,
        params: Value,
        send_deadline: Option<Instant>,
    ) -> Result<Observation, ThalexPrivateError> {
        if self.send_failed {
            return Err(ThalexPrivateError::Transport);
        }
        let id = self.next_id;
        self.next_id += 1;
        let request =
            Message::text(json!({"id": id, "method": method, "params": params}).to_string());
        let requested = Instant::now();
        let deadline = requested + RPC_TIMEOUT;
        let send_deadline = send_deadline.unwrap_or(deadline).min(deadline);
        let sent = timeout_at(send_deadline, async {
            let mut send = std::pin::pin!(self.socket.send(request));
            poll_fn(|context| {
                // The timeout polls its inner future before checking its timer.
                if Instant::now() >= send_deadline {
                    return Poll::Ready(Err(ThalexPrivateError::Timeout(method)));
                }
                send.as_mut()
                    .poll(context)
                    .map_err(|_| ThalexPrivateError::Transport)
            })
            .await
        })
        .await
        .unwrap_or(Err(ThalexPrivateError::Timeout(method)));
        if let Err(error) = sent {
            // Tungstenite may still hold the frame. A later RPC could flush it.
            self.send_failed = true;
            return Err(error);
        }
        for _ in 0..64 {
            match timeout_at(deadline, self.socket.next())
                .await
                .map_err(|_| ThalexPrivateError::Timeout(method))?
                .ok_or(ThalexPrivateError::Transport)?
                .map_err(|_| ThalexPrivateError::Transport)?
            {
                Message::Text(raw) => {
                    let received_wall_ns = wall_ns()?;
                    let received_ns = u64::try_from(self.origin.elapsed().as_nanos())
                        .map_err(|_| ThalexPrivateError::Clock)?;
                    let frame = parse_checked_json(&raw)
                        .map_err(|_| ThalexPrivateError::Protocol(method))?;
                    let value = decode_rpc_result(frame, id, method)?;
                    return Ok(Observation {
                        rpc: ThalexRpcObservation {
                            value,
                            received_ns,
                            received_wall_ns,
                            mark: None,
                        },
                        requested,
                    });
                }
                Message::Ping(_) => timeout_at(deadline, self.socket.flush())
                    .await
                    .map_err(|_| ThalexPrivateError::Timeout(method))?
                    .map_err(|_| ThalexPrivateError::Transport)?,
                Message::Pong(_) => {}
                Message::Close(_) => return Err(ThalexPrivateError::Transport),
                _ => return Err(ThalexPrivateError::Protocol(method)),
            }
        }
        Err(ThalexPrivateError::Protocol(method))
    }

    async fn read(
        &mut self,
        method: &'static str,
        params: Value,
    ) -> Result<Observation, ThalexPrivateError> {
        self.call(method, params, None).await
    }
}

fn wall_ns() -> Result<u64, ThalexPrivateError> {
    let elapsed = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_err(|_| ThalexPrivateError::Clock)?;
    u64::try_from(elapsed.as_nanos()).map_err(|_| ThalexPrivateError::Clock)
}

fn identifier(value: &Value) -> Option<&str> {
    value.as_str().filter(|text| {
        !text.is_empty()
            && text.len() <= 128
            && text
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"-_/+.".contains(&byte))
    })
}

fn verify_scope(value: &Value, account: &AccountKey) -> Result<(), ThalexPrivateError> {
    if value
        .get("account_number")
        .is_some_and(|number| number.as_str() != Some(&account.account))
    {
        return Err(ThalexPrivateError::AccountMismatch);
    }
    Ok(())
}

fn position(value: &Value, account: &AccountKey) -> Result<i64, ThalexPrivateError> {
    if value["account_number"].as_str() != Some(&account.account) {
        return Err(ThalexPrivateError::AccountMismatch);
    }
    let malformed = || ThalexPrivateError::Protocol(BREAKDOWN);
    let mut net = 0;
    let mut seen = BTreeSet::new();
    for row in value["portfolio"].as_array().ok_or_else(malformed)? {
        verify_scope(row, account)?;
        let name = identifier(&row["instrument_name"])
            .filter(|name| seen.insert(*name))
            .ok_or_else(malformed)?;
        let amount = atoms(&row["position"], BASE_PLACES).ok_or_else(malformed)?;
        if name == MARKET {
            net = amount;
        }
    }
    Ok(net)
}

/// Identifies orders that can change the BTC perpetual position, including rolls and legs.
pub(crate) fn order_targets_perpetual(
    row: &Value,
    method: &'static str,
) -> Result<bool, ThalexPrivateError> {
    let invalid = || ThalexPrivateError::Protocol(method);
    let name = row
        .get("instrument_name")
        .map(|value| identifier(value).ok_or_else(invalid))
        .transpose()?;
    let can_change_perp = |name: &str| name.starts_with("BTC-") && name.ends_with("-PERPETUAL");
    let mut btc_perp = name.is_some_and(can_change_perp);
    if let Some(legs) = row.get("legs") {
        let legs = legs
            .as_array()
            .filter(|legs| !legs.is_empty())
            .ok_or_else(invalid)?;
        for leg in legs {
            btc_perp |= can_change_perp(identifier(&leg["instrument_name"]).ok_or_else(invalid)?);
        }
    } else if name.is_none() {
        return Err(invalid());
    }
    Ok(btc_perp)
}

fn check_pending(value: &Value, account: &AccountKey, method: &'static str) -> crate::Result<()> {
    for row in value
        .as_array()
        .ok_or(ThalexPrivateError::Protocol(method))?
    {
        verify_scope(row, account)?;
        if order_targets_perpetual(row, method)? {
            return Err(Preflight::Pending.into());
        }
    }
    Ok(())
}

fn worst_swept_ask(book: &ExitBook) -> crate::Result<i64> {
    let mut remaining = AMOUNT_BASE_NANOS;
    for ask in &book.asks {
        remaining -= remaining.min(ask.quantity_base_nanos);
        if remaining == 0 {
            let reference = i128::from(book.best_ask_quote_micros);
            let worst = i128::from(ask.price_quote_micros);
            if (worst - reference) * 10_000 > reference * i128::from(MAX_IMPACT_BPS) {
                return Err(Preflight::Impact.into());
            }
            return Ok(ask.price_quote_micros);
        }
    }
    Err(Preflight::Depth {
        available: (AMOUNT_BASE_NANOS - remaining) as f64 / 1_000_000_000.0,
    }
    .into())
}

fn order_params(client_order_id: u64, label: &str) -> Value {
    json!({
        "instrument_name": MARKET,
        "direction": "buy",
        "amount": AMOUNT_BTC,
        "order_type": "market",
        "time_in_force": IOC,
        "reduce_only": true,
        "collar": "clamp",
        "client_order_id": client_order_id,
        "label": label,
    })
}

fn new_client_order_id() -> crate::Result<u64> {
    let mut bytes = [0; 8];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| Preflight::Identifier)?;
    Ok(u64::from_ne_bytes(bytes) & ((1 << 53) - 1))
}

fn publish_intent(path: &Path, intent: &Value) -> Result<File, ThalexPrivateError> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let directory = File::open(parent)?;
    let file = write_private_output(path, |writer| {
        serde_json::to_writer(&mut *writer, intent).map_err(|_| ThalexPrivateError::Serialize)?;
        writer.write_all(b"\n")?;
        // Keep a handle to the published inode for appending the result.
        Ok(writer.get_ref().try_clone()?)
    })?;
    directory.sync_all()?;
    Ok(file)
}

fn append_receipt(file: &mut File, record: &Value) -> Result<(), ThalexPrivateError> {
    let mut bytes = serde_json::to_vec(record).map_err(|_| ThalexPrivateError::Serialize)?;
    bytes.push(b'\n');
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(())
}

async fn cover(
    session: &mut Session<impl WebSocketIo>,
    account: &AccountKey,
    path: &Path,
) -> crate::Result<()> {
    let before = session.read(BREAKDOWN, json!({})).await?;
    let before_position = position(&before.rpc.value, account)?;
    if before_position > -AMOUNT_BASE_NANOS {
        return Err(Preflight::Short.into());
    }
    let instrument = session
        .read("public/instrument", json!({"instrument_name": MARKET}))
        .await?;
    let instrument =
        normalize_instrument(Some(&instrument.rpc)).map_err(|_| Preflight::Instrument)?;
    if AMOUNT_BASE_NANOS < instrument.min_base_nanos
        || AMOUNT_BASE_NANOS % instrument.lot_base_nanos != 0
    {
        return Err(Preflight::Size.into());
    }
    let conditional = session.read(CONDITIONAL_ORDERS, json!({})).await?;
    check_pending(&conditional.rpc.value, account, CONDITIONAL_ORDERS)?;
    let pending = session.read(OPEN_ORDERS, json!({})).await?;
    check_pending(&pending.rpc.value, account, OPEN_ORDERS)?;
    if before_position % instrument.lot_base_nanos != 0 {
        return Err(Preflight::Position.into());
    }
    let book = session
        .read("public/book", json!({"instrument_name": MARKET}))
        .await?;
    let book =
        normalize_book(Some(&book.rpc), Some(wall_ns()?), Some(&instrument)).map_err(|reason| {
            match reason {
                ExitEvidenceReason::BookEmpty => Preflight::Empty,
                ExitEvidenceReason::BookTimestampInvalid => Preflight::BookTime,
                _ => Preflight::Book,
            }
        })?;
    let worst_ask = worst_swept_ask(&book)?;

    let client_order_id = new_client_order_id()?;
    let label = format!("hedger-testnet-cover-{client_order_id:014x}");
    let request = order_params(client_order_id, &label);
    let intent_time = wall_ns()?;
    let mut receipt = publish_intent(
        path,
        &json!({
            "schema_version": 1,
            "status": "intent_recorded",
            "purpose": "operator_initiated_testnet_order_submission_test",
            "venue": account.venue,
            "account": account.account,
            "request": request,
            "rpc_id": session.next_id,
            "recorded_wall_ns": intent_time,
            "before_position_base_nanos": before_position,
            "quantity_base_nanos": AMOUNT_BASE_NANOS,
            "book_source_wall_ns": book.source_wall_ns,
            "book_best_ask_quote_micros": book.best_ask_quote_micros,
            "book_worst_swept_ask_quote_micros": worst_ask,
            "preflight_impact_cap_bps": MAX_IMPACT_BPS,
            "execution_price_protection": "venue_market_collar",
            "profit_and_portfolio_margin_assessed": false,
            "missing_outcome": "submission_unknown",
        }),
    )?;

    let now = Instant::now();
    let book_age = wall_ns()?.checked_sub(book.source_wall_ns);
    let book_budget = book_age
        .and_then(|age| MAX_AGE_NS.checked_sub(age))
        .map(Duration::from_nanos)
        .unwrap_or_default();
    let send_deadline = (now + book_budget)
        .min(conditional.requested + MAX_AGE)
        .min(pending.requested + MAX_AGE)
        .min(before.requested + MAX_AGE);
    if send_deadline <= now {
        append_receipt(
            &mut receipt,
            &json!({"status": "not_sent", "reason": "stale_preflight"}),
        )?;
        return Err("testnet cover evidence expired before submission".into());
    }

    let response = session.call(INSERT, request, Some(send_deadline)).await;
    let acknowledgement = match response {
        Ok(observed) => match parse_ack(
            &observed.rpc.value,
            account,
            client_order_id,
            &label,
            instrument.lot_base_nanos,
        ) {
            Some(acknowledgement) => acknowledgement,
            None => {
                return record_unknown(
                    session,
                    account,
                    &mut receipt,
                    "invalid order acknowledgement",
                    intent_time,
                    &label,
                )
                .await;
            }
        },
        Err(error @ ThalexPrivateError::Rejected(_, _)) => {
            append_receipt(
                &mut receipt,
                &json!({"status": "rejected", "reason": error.to_string()}),
            )?;
            let after = read_position(session, account).await;
            append_receipt(
                &mut receipt,
                &json!({
                    "status": "rejected",
                    "reason": error.to_string(),
                    "after_position_base_nanos": after.as_ref().ok(),
                    "position_error": after.err().map(|error| error.to_string()),
                }),
            )?;
            return Err(error.into());
        }
        Err(error) => {
            return record_unknown(
                session,
                account,
                &mut receipt,
                &error.to_string(),
                intent_time,
                &label,
            )
            .await;
        }
    };
    append_receipt(
        &mut receipt,
        &json!({"status": "acknowledged", "acknowledgement": acknowledgement}),
    )?;
    reconcile(
        session,
        account,
        &mut receipt,
        Settlement {
            before: before_position,
            ack: &acknowledgement,
            label: &label,
            intent_time,
            lot: instrument.lot_base_nanos,
        },
    )
    .await
}

#[derive(Debug, PartialEq, Eq, Serialize)]
struct Fill {
    amount_base_nanos: i64,
    price_quote_micros: i64,
}

#[derive(Serialize)]
struct Acknowledgement {
    order_id: String,
    order_status: String,
    order_amount_base_nanos: i64,
    filled_base_nanos: i64,
    remaining_base_nanos: i64,
    fills: Option<BTreeMap<String, Fill>>,
}

fn parse_ack(
    value: &Value,
    account: &AccountKey,
    client_order_id: u64,
    label: &str,
    lot: i64,
) -> Option<Acknowledgement> {
    verify_scope(value, account).ok()?;
    if value.get("legs").is_some()
        || value["instrument_name"] != MARKET
        || value["order_type"] != "market"
        || value["direction"] != "buy"
        || value["time_in_force"] != IOC
        || value["reduce_only"] != true
        || value["label"] != label
        || value["client_order_id"].as_u64() != Some(client_order_id)
    {
        return None;
    }
    let amount = atoms(&value["amount"], BASE_PLACES)?;
    let filled = atoms(&value["filled_amount"], BASE_PLACES)?;
    let remaining = atoms(&value["remaining_amount"], BASE_PLACES)?;
    if !(1..=AMOUNT_BASE_NANOS).contains(&amount)
        || !(0..=amount).contains(&filled)
        || !(0..=amount - filled).contains(&remaining)
        || [amount, filled, remaining]
            .into_iter()
            .any(|value| value % lot != 0)
    {
        return None;
    }
    Some(Acknowledgement {
        order_id: identifier(&value["order_id"])?.to_owned(),
        order_status: value["status"].as_str()?.to_owned(),
        order_amount_base_nanos: amount,
        filled_base_nanos: filled,
        remaining_base_nanos: remaining,
        fills: parse_fills(&value["fills"], lot, filled),
    })
}

fn parse_fill(row: &Value, lot: i64) -> Option<(&str, Fill)> {
    let id = identifier(&row["trade_id"])?;
    let amount = atoms(&row["amount"], BASE_PLACES)
        .filter(|amount| (1..=AMOUNT_BASE_NANOS).contains(amount) && amount % lot == 0)?;
    let price = atoms(&row["price"], QUOTE_PLACES).filter(|price| *price > 0)?;
    if row
        .get("leg_index")
        .is_some_and(|index| index.as_u64() != Some(0))
    {
        return None;
    }
    Some((
        id,
        Fill {
            amount_base_nanos: amount,
            price_quote_micros: price,
        },
    ))
}

fn parse_fills(value: &Value, lot: i64, filled: i64) -> Option<BTreeMap<String, Fill>> {
    let mut fills = BTreeMap::new();
    let mut sum = 0_i64;
    for row in value.as_array()? {
        let (id, fill) = parse_fill(row, lot)?;
        sum = sum.checked_add(fill.amount_base_nanos)?;
        if sum > filled || fills.insert(id.to_owned(), fill).is_some() {
            return None;
        }
    }
    (sum == filled).then_some(fills)
}

async fn read_position(
    session: &mut Session<impl WebSocketIo>,
    account: &AccountKey,
) -> Result<i64, ThalexPrivateError> {
    let post = session.read(BREAKDOWN, json!({})).await?;
    position(&post.rpc.value, account)
}

async fn record_unknown(
    session: &mut Session<impl WebSocketIo>,
    account: &AccountKey,
    file: &mut File,
    reason: &str,
    intent_time: u64,
    label: &str,
) -> crate::Result<()> {
    append_receipt(
        file,
        &json!({"status": "submission_unknown", "reason": reason}),
    )?;
    let after = read_position(session, account).await;
    let candidate = read_history_order(session, account, intent_time, label, None).await;
    let candidate_order = candidate.as_ref().ok().and_then(Option::as_ref);
    append_receipt(
        file,
        &json!({
            "status": "submission_unknown",
            "reason": reason,
            "after_position_base_nanos": after.as_ref().ok(),
            "position_error": after.err().map(|error| error.to_string()),
            "candidate_order_id": candidate_order.map(|order| &order["order_id"]),
            "candidate_order_status": candidate_order.map(|order| &order["status"]),
            "order_history_error": candidate.as_ref().err().map(ToString::to_string),
        }),
    )?;
    Err("testnet cover submission is unknown; inspect the private receipt before any further action".into())
}

async fn read_history_order(
    session: &mut Session<impl WebSocketIo>,
    account: &AccountKey,
    intent_time: u64,
    label: &str,
    order_id: Option<&str>,
) -> Result<Option<Value>, ThalexPrivateError> {
    const METHOD: &str = "private/order_history";
    let result = session
        .read(
            METHOD,
            json!({
                "instrument_names": MARKET,
                "time_low": (intent_time / 1_000_000_000).saturating_sub(60),
                "label": label,
                "limit": 32,
            }),
        )
        .await?;
    let value = result.rpc.value;
    verify_scope(&value, account)?;
    let mut matched = None;
    for row in value["orders"]
        .as_array()
        .ok_or(ThalexPrivateError::Protocol(METHOD))?
    {
        verify_scope(row, account)?;
        let label_matches = row["label"] == label;
        let id_matches = order_id.is_some_and(|id| row["order_id"] == id);
        if !label_matches && !id_matches {
            continue;
        }
        let id = identifier(&row["order_id"]).ok_or(ThalexPrivateError::Protocol(METHOD))?;
        if matched.is_some()
            || !label_matches
            || order_id.is_some_and(|expected| id != expected)
            || row["instrument_name"] != MARKET
            || row["direction"] != "buy"
            || row["order_type"] != "market"
            || row["reduce_only"] != true
        {
            return Err(ThalexPrivateError::Protocol(METHOD));
        }
        matched = Some(row.clone());
    }
    Ok(matched)
}

#[derive(Serialize)]
struct HistoryTrades {
    fees_by_trade_id: BTreeMap<String, Value>,
    fills: BTreeMap<String, Fill>,
}

async fn read_history_trades(
    session: &mut Session<impl WebSocketIo>,
    account: &AccountKey,
    ack: &Acknowledgement,
    lot: i64,
) -> Result<HistoryTrades, ThalexPrivateError> {
    const METHOD: &str = "private/trade_history";
    let result = session
        .read(
            METHOD,
            json!({
                "instrument_names": MARKET,
                "order_ids": ack.order_id,
                "limit": 128,
            }),
        )
        .await?;
    let value = result.rpc.value;
    verify_scope(&value, account)?;
    let mut fees_by_trade_id = BTreeMap::new();
    let mut fills = BTreeMap::new();
    let malformed = || ThalexPrivateError::Protocol(METHOD);
    for row in value["trades"].as_array().ok_or_else(malformed)? {
        verify_scope(row, account)?;
        if row["order_id"] != ack.order_id
            || row["instrument_name"] != MARKET
            || row["direction"] != "buy"
        {
            return Err(malformed());
        }
        let (id, fill) = parse_fill(row, lot).ok_or_else(malformed)?;
        if fills.insert(id.to_owned(), fill).is_some() {
            return Err(malformed());
        }
        if row["fee"].is_number() {
            fees_by_trade_id.insert(id.to_owned(), row["fee"].clone());
        }
    }
    Ok(HistoryTrades {
        fees_by_trade_id,
        fills,
    })
}

struct Settlement<'a> {
    before: i64,
    ack: &'a Acknowledgement,
    label: &'a str,
    intent_time: u64,
    lot: i64,
}

async fn reconcile(
    session: &mut Session<impl WebSocketIo>,
    account: &AccountKey,
    file: &mut File,
    expected: Settlement<'_>,
) -> crate::Result<()> {
    let Settlement {
        before,
        ack,
        label,
        intent_time,
        lot,
    } = expected;
    let after = read_position(session, account).await;
    let order = read_history_order(session, account, intent_time, label, Some(&ack.order_id)).await;
    let trades = read_history_trades(session, account, ack, lot).await;
    let history_order_matches = order.as_ref().is_ok_and(|row| {
        row.as_ref().is_some_and(|row| {
            row["status"] == ack.order_status
                && atoms(&row["filled_amount"], BASE_PLACES) == Some(ack.filled_base_nanos)
                && atoms(&row["amount"], BASE_PLACES) == Some(ack.order_amount_base_nanos)
        })
    });
    let history_fills = trades.as_ref().ok().map(|history| &history.fills);
    let fills = ack.fills.as_ref().or(history_fills);
    let enough_fill_evidence = fills.is_some_and(|fills| {
        let sum = fills
            .values()
            .try_fold(0_i64, |sum, fill| sum.checked_add(fill.amount_base_nanos));
        sum == Some(ack.filled_base_nanos)
            && history_fills
                .is_none_or(|history| history.iter().all(|(id, fill)| fills.get(id) == Some(fill)))
    });
    let terminal_ioc = ack.remaining_base_nanos == 0
        && match ack.order_status.as_str() {
            "filled" => ack.filled_base_nanos == ack.order_amount_base_nanos,
            "cancelled_partially_filled" => {
                (1..ack.order_amount_base_nanos).contains(&ack.filled_base_nanos)
            }
            "cancelled" => ack.filled_base_nanos == 0,
            _ => false,
        };
    let observed_delta_matches = after.as_ref().is_ok_and(|position| {
        *position <= 0 && position.checked_sub(before) == Some(ack.filled_base_nanos)
    });

    // History can lag. A conflicting parsed response blocks reconciliation, while
    // an unavailable history RPC leaves the immediate acknowledgement as evidence.
    let history_agrees = match &order {
        Ok(Some(_)) => history_order_matches,
        Err(ThalexPrivateError::Protocol(_) | ThalexPrivateError::AccountMismatch) => false,
        _ => true,
    } && !matches!(
        &trades,
        Err(ThalexPrivateError::Protocol(_) | ThalexPrivateError::AccountMismatch)
    );
    let status = if terminal_ioc && enough_fill_evidence && observed_delta_matches && history_agrees
    {
        if ack.filled_base_nanos == 0 {
            "cancelled_no_fill"
        } else {
            "reconciled"
        }
    } else {
        "acknowledged_unreconciled"
    };
    append_receipt(
        file,
        &json!({
            "status": status,
            "order_id": ack.order_id,
            "after_position_base_nanos": after.as_ref().ok(),
            "position_error": after.err().map(|error| error.to_string()),
            "filled_base_nanos": ack.filled_base_nanos,
            "fills": fills,
            "history_order_matches": history_order_matches,
            "history_trades": trades.as_ref().ok(),
            "order_history_error": order.err().map(|error| error.to_string()),
            "trade_history_error": trades.as_ref().err().map(ToString::to_string),
        }),
    )?;
    match status {
        "reconciled" => {
            println!(
                "Thalex testnet cover reconciled. See the private receipt for the fill and position."
            );
            Ok(())
        }
        "cancelled_no_fill" => Err("Thalex testnet market IOC closed with no fill".into()),
        _ => Err("Thalex testnet acknowledged the order; reconciliation remains incomplete".into()),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt, duplex};
    use tokio_tungstenite::tungstenite::protocol::Role;

    struct TempReceipt(PathBuf);

    impl TempReceipt {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "thalex-testnet-cover-{}-{}.jsonl",
                std::process::id(),
                new_client_order_id().unwrap()
            ));
            Self(path)
        }

        fn read(&self) -> Vec<Value> {
            read_receipt(&self.0)
        }
    }

    impl Drop for TempReceipt {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn read_receipt(path: &Path) -> Vec<Value> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Scenario {
        Flat,
        PendingRoll,
        ExcessImpact,
        ThinBook,
        StaleBook,
        PartialFill,
        WrongAckId,
        DuplicateAckField,
        Disconnect,
        PositionMismatch,
    }

    fn account_breakdown(quantity: f64) -> Value {
        let portfolio = if quantity == 0.0 {
            json!([])
        } else {
            json!([{"instrument_name": MARKET, "position": quantity}])
        };
        json!({"account_number": "A123", "portfolio": portfolio})
    }

    fn time_json(wall_ns: u64) -> Value {
        let value = format!("{}.{:09}", wall_ns / 1_000_000_000, wall_ns % 1_000_000_000);
        value.parse().unwrap()
    }

    async fn run_mock(
        scenario: Scenario,
        receipt: &TempReceipt,
    ) -> (crate::Result<()>, Vec<String>) {
        let (stream, server) = duplex(64 * 1024);
        let path = receipt.0.clone();
        let venue = tokio::spawn(async move {
            let mut client = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
            let mut methods = Vec::new();
            let mut order = Value::Null;
            let mut fills = Value::Null;
            while let Some(Ok(Message::Text(raw))) = client.next().await {
                let request = parse_checked_json(&raw).unwrap();
                let method = request["method"].as_str().unwrap();
                methods.push(method.to_owned());
                let result = match method {
                    BREAKDOWN => account_breakdown(match (scenario, order.is_null()) {
                        (Scenario::Flat, _) | (Scenario::WrongAckId, false) => 0.0,
                        (Scenario::PositionMismatch, false) => 0.0,
                        (_, true) => -0.01,
                        (_, false) => -0.004,
                    }),
                    "public/instrument" => {
                        assert_eq!(request["params"], json!({"instrument_name": MARKET}));
                        json!({
                            "instrument_name": MARKET,
                            "volume_tick_size": 0.001,
                            "min_order_amount": 0.001,
                            "tick_size": 0.01,
                        })
                    }
                    CONDITIONAL_ORDERS => json!([]),
                    OPEN_ORDERS if scenario == Scenario::PendingRoll => {
                        json!([{"instrument_name": "BTC-28JAN27-PERPETUAL"}])
                    }
                    OPEN_ORDERS => json!([]),
                    "public/book" => {
                        assert_eq!(request["params"], json!({"instrument_name": MARKET}));
                        let source = wall_ns().unwrap()
                            - if scenario == Scenario::StaleBook {
                                MAX_AGE_NS + 1
                            } else {
                                0
                            };
                        // On a $100 reference, $100.22 is exactly 22 bps.
                        let worst = if scenario == Scenario::ExcessImpact {
                            100.23
                        } else {
                            100.22
                        };
                        json!({
                            "time": time_json(source),
                            "bids": [[99.99, 0.02, 0.02]],
                            "asks": if scenario==Scenario::ThinBook {json!([[100.0,0.02,0.005]])} else {json!([[100.0, 0.02, 0.004], [worst, 0.02, 0.006]])},
                        })
                    }
                    INSERT => {
                        assert!(order.is_null(), "the command submitted more than once");
                        let params = &request["params"];
                        let id = params["client_order_id"].as_u64().unwrap();
                        let label = params["label"].as_str().unwrap();
                        assert!(id < 1 << 53);
                        assert_eq!(
                            params,
                            &json!({
                                "instrument_name": "BTC-PERPETUAL",
                                "direction": "buy",
                                "amount": 0.01,
                                "order_type": "market",
                                "time_in_force": "immediate_or_cancel",
                                "reduce_only": true,
                                "collar": "clamp",
                                "client_order_id": id,
                                "label": label,
                            }),
                        );
                        assert_eq!(
                            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                            0o600,
                        );
                        let receipt = read_receipt(&path);
                        assert_eq!(receipt.len(), 1);
                        assert_eq!(receipt[0]["status"], "intent_recorded");
                        assert_eq!(&receipt[0]["request"], params);
                        assert_eq!(receipt[0]["rpc_id"], request["id"]);

                        fills = json!([{
                            "trade_id": "fill-1",
                            "amount": 0.006,
                            "price": 100.22,
                            "leg_index": 0,
                            "maker_taker": "taker",
                        }]);
                        order = json!({
                            "order_id": "order-1",
                            "instrument_name": MARKET,
                            "direction": "buy",
                            "order_type": "market",
                            "time_in_force": IOC,
                            "reduce_only": true,
                            "client_order_id": id,
                            "label": label,
                            "amount": 0.01,
                            "filled_amount": 0.006,
                            "remaining_amount": 0,
                            "status": "cancelled_partially_filled",
                            "fills": fills,
                        });
                        order.clone()
                    }
                    "private/order_history" => {
                        assert_eq!(request["params"]["label"], order["label"]);
                        json!({"orders": [order], "bookmark": null})
                    }
                    "private/trade_history" => {
                        assert_eq!(request["params"]["order_ids"], order["order_id"]);
                        let mut trade = fills[0].clone();
                        trade["order_id"] = order["order_id"].clone();
                        trade["instrument_name"] = json!(MARKET);
                        trade["direction"] = json!("buy");
                        trade["fee"] = json!(0.0012);
                        json!({"trades": [trade], "bookmark": null})
                    }
                    _ => panic!("unexpected method {method}"),
                };
                if method == INSERT && scenario == Scenario::Disconnect {
                    client.close(None).await.unwrap();
                    break;
                }
                let id = request["id"].as_u64().unwrap();
                let response = match (method, scenario) {
                    (INSERT, Scenario::WrongAckId) => {
                        json!({"id":id + 900, "result":result}).to_string()
                    }
                    (INSERT, Scenario::DuplicateAckField) => {
                        format!("{{\"id\":{id},\"id\":{id},\"result\":{result}}}")
                    }
                    _ => json!({"id":id, "result":result}).to_string(),
                };
                client.send(Message::text(response)).await.unwrap();
            }
            methods
        });

        let socket = WebSocketStream::from_raw_socket(stream, Role::Client, None).await;
        let mut session = Session {
            socket,
            next_id: 1,
            origin: Instant::now(),
            send_failed: false,
        };
        let account = AccountKey {
            venue: "thalex-testnet".to_owned(),
            account: "A123".to_owned(),
        };
        let outcome = cover(&mut session, &account, &receipt.0).await;
        let _ = session.socket.close(None).await;
        (outcome, venue.await.unwrap())
    }

    #[tokio::test]
    async fn backpressured_insert_does_not_write_after_the_evidence_deadline() {
        let (mut stream, mut server) = duplex(512);
        let filler = [0; 512];
        stream.write_all(&filler).await.unwrap();
        let socket = WebSocketStream::from_raw_socket(stream, Role::Client, None).await;
        let mut session = Session {
            socket,
            next_id: 1,
            origin: Instant::now(),
            send_failed: false,
        };

        let mut received = [0; 512];
        {
            let deadline = Instant::now() + Duration::from_millis(100);
            let mut insert =
                std::pin::pin!(session.call(INSERT, order_params(1, "cover"), Some(deadline)));
            assert!(futures_util::poll!(&mut insert).is_pending());
            tokio::time::sleep_until(deadline).await;

            // Free capacity after the deadline so both the socket and timeout are ready.
            server.read_exact(&mut received).await.unwrap();
            assert_eq!(received, filler);
            assert!(matches!(
                futures_util::poll!(&mut insert),
                Poll::Ready(Err(ThalexPrivateError::Timeout(INSERT)))
            ));
        }
        let follow_up = futures_util::poll!(std::pin::pin!(session.read(BREAKDOWN, json!({}))));
        assert!(matches!(
            follow_up,
            Poll::Ready(Err(ThalexPrivateError::Transport))
        ));
        let late_write = futures_util::poll!(std::pin::pin!(server.read(&mut received)));
        assert!(matches!(late_write, Poll::Pending), "{late_write:?}");
    }

    #[tokio::test]
    async fn flat_account_has_no_intent_or_order_submission() {
        let receipt = TempReceipt::new();
        let (outcome, methods) = run_mock(Scenario::Flat, &receipt).await;
        assert!(
            outcome
                .unwrap_err()
                .to_string()
                .contains("existing BTC perpetual short")
        );
        assert_eq!(methods, [BREAKDOWN]);
        assert!(!receipt.0.exists());
    }

    #[tokio::test]
    async fn insufficient_depth_identifies_available_outright_quantity_before_intent() {
        let receipt = TempReceipt::new();
        let (outcome, methods) = run_mock(Scenario::ThinBook, &receipt).await;
        let error = outcome.unwrap_err();
        assert!(
            matches!(error.downcast_ref::<Preflight>(),Some(Preflight::Depth{available}) if *available==0.005)
        );
        assert!(!receipt.0.exists());
        assert!(methods.iter().all(|method| method != INSERT));
    }

    #[tokio::test]
    async fn preflight_rejects_roll_orders_excess_impact_and_stale_book() {
        for scenario in [
            Scenario::PendingRoll,
            Scenario::ExcessImpact,
            Scenario::StaleBook,
        ] {
            let receipt = TempReceipt::new();
            let (outcome, methods) = run_mock(scenario, &receipt).await;
            assert!(outcome.is_err());
            assert!(methods.iter().all(|method| method != INSERT));
            // An expired book can fail the final freshness check after an intent is durable.
            if receipt.0.exists() {
                assert_eq!(receipt.read().last().unwrap()["status"], "not_sent");
            }
        }
    }

    #[tokio::test]
    async fn partial_ioc_reconciles_exact_fill_ids_and_account_delta() {
        let receipt = TempReceipt::new();
        let (outcome, methods) = run_mock(Scenario::PartialFill, &receipt).await;
        outcome.unwrap();
        assert_eq!(methods.iter().filter(|method| *method == INSERT).count(), 1);
        let records = receipt.read();
        let result = records.last().unwrap();
        assert_eq!(result["status"], "reconciled");
        assert_eq!(result["filled_base_nanos"], 6_000_000);
        assert_eq!(result["after_position_base_nanos"], -4_000_000);
        assert_eq!(result["fills"]["fill-1"]["amount_base_nanos"], 6_000_000);
        assert_eq!(
            result["history_trades"]["fees_by_trade_id"]["fill-1"],
            0.0012
        );
    }

    #[tokio::test]
    async fn invalid_ack_is_never_retried_even_with_flat_post_position() {
        for scenario in [
            Scenario::WrongAckId,
            Scenario::DuplicateAckField,
            Scenario::Disconnect,
        ] {
            let receipt = TempReceipt::new();
            let (outcome, methods) = run_mock(scenario, &receipt).await;
            assert!(
                outcome
                    .unwrap_err()
                    .to_string()
                    .contains("submission is unknown")
            );
            assert_eq!(methods.iter().filter(|method| *method == INSERT).count(), 1);
            let records = receipt.read();
            assert_eq!(records[1]["status"], "submission_unknown");
            assert!(records.iter().all(|value| value["status"] != "reconciled"));
        }
    }

    #[tokio::test]
    async fn mismatched_post_position_leaves_acknowledged_partial_fill_unreconciled() {
        let receipt = TempReceipt::new();
        let (outcome, _) = run_mock(Scenario::PositionMismatch, &receipt).await;
        assert!(outcome.is_err());
        let records = receipt.read();
        assert_eq!(
            records.last().unwrap()["status"],
            "acknowledged_unreconciled"
        );
    }

    #[test]
    fn receipt_must_be_new_even_if_created_between_preflight_and_publish() {
        let receipt = TempReceipt::new();
        require_new_receipt(&receipt.0).unwrap();
        fs::write(&receipt.0, b"existing").unwrap();
        assert!(publish_intent(&receipt.0, &json!({"status": "intent_recorded"})).is_err());
        assert_eq!(fs::read(&receipt.0).unwrap(), b"existing");
    }

    #[test]
    fn command_has_no_quantity_or_venue_override() {
        let args = [
            "--env-file",
            "config",
            "--output",
            "receipt",
            "--amount",
            "0.02",
        ];
        assert!(parse_args(args.into_iter().map(OsString::from)).is_err());
    }
}
