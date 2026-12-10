//! Authenticated, read-only portfolio observations from the Thalex testnet.

use crate::binance_public::parse_checked_json;
use crate::decimal::{decimal_parts, scaled_integer};
use crate::thalex_public;
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use futures_util::{SinkExt, StreamExt};
use hedger_core::portfolio::{
    AccountKey, AccountMetrics, AccountObservation, AccountPayload, Greeks, OptionRight, Position,
    PositionKind, PositionOrigin, Provenance,
};
use ring::{rand::SystemRandom, signature};
use rustls::pki_types::{PrivateKeyDer, pem::PemObject as _};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::env::{self, VarError};
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tokio::net::TcpStream;
use tokio::time::{Instant, sleep_until, timeout_at};
use tokio_tungstenite::tungstenite::{Message, protocol::WebSocketConfig};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async_with_config};
use zeroize::{Zeroize, Zeroizing};

const VENUE: &str = "thalex-testnet";
pub(crate) const PERP_INSTRUMENT: &str = thalex_public::MARKET;
const NETWORK: &str = "THALEX_NETWORK";
const KEY_ID: &str = "THALEX_KEY_ID";
const KEY_PATH: &str = "THALEX_PRIVATE_KEY_PATH";
const ACCOUNT: &str = "THALEX_ACCOUNT";
const MAX_ENV_BYTES: usize = 64 * 1024;
const MAX_KEY_BYTES: usize = 16 * 1024;
const MAX_FRAME_BYTES: usize = 2 * 1024 * 1024;
const MAX_FRAMES_PER_RPC: usize = 64;
const MAX_OPTION_TICKERS: usize = 128;
const RPC_TIMEOUT: Duration = Duration::from_secs(8);
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(20);
const MIN_POLL_INTERVAL: Duration = Duration::from_secs(1);
const MAX_WATCH_DURATION: Duration = Duration::from_secs(3_600);
const MAX_WATCH_UPDATES: usize = 3_600;
const MAX_RETRY_DELAY: Duration = Duration::from_secs(16);
const MAX_MARK_AGE_NS: u64 = 15_000_000_000;
const NS_PER_SECOND: u64 = 1_000_000_000;
const HISTORY_WINDOW: Duration = Duration::from_secs(7 * 24 * 60 * 60);
const HISTORY_PAGE_SIZE: usize = 64;
const MAX_HISTORY_PAGES: usize = 4;
const MAX_HISTORY_BYTES: usize = 1024 * 1024;
const MAX_BOOKMARK_BYTES: usize = 1_024;

#[derive(Debug, Error)]
pub(crate) enum ThalexPrivateError {
    #[error("THALEX_NETWORK must be test or testnet for authenticated Thalex access")]
    Network,
    #[error("{0} must be set for authenticated Thalex access")]
    MissingEnvironment(&'static str),
    #[error("{0} must contain valid UTF-8")]
    InvalidEnvironment(&'static str),
    #[error("invalid Thalex environment assignment on line {0}")]
    EnvironmentLine(usize),
    #[error("could not read the environment file: {0}")]
    EnvironmentIo(io::ErrorKind),
    #[error("could not read the Thalex private key file: {0}")]
    KeyIo(io::ErrorKind),
    #[error("the Thalex private key must be an unencrypted RSA PKCS#1 or PKCS#8 PEM file")]
    Key,
    #[error("could not sign the Thalex testnet login token")]
    Sign,
    #[error("system clock is outside the supported Unix timestamp range")]
    Clock,
    #[error("Thalex testnet {0} timed out")]
    Timeout(&'static str),
    #[error("Thalex testnet connection failed or disconnected")]
    Transport,
    #[error("invalid Thalex testnet response for {0}")]
    Protocol(&'static str),
    #[error("Thalex testnet history exceeded the configured response limit")]
    HistoryCapacity,
    #[error("Thalex testnet rejected {0}, code {1}")]
    Rejected(&'static str, i64),
    #[error("Thalex testnet login returned a different account than requested")]
    AccountMismatch,
    #[error("invalid Thalex watch duration, polling interval, or update count")]
    WatchOptions,
    #[error("could not write the private Thalex output: {0}")]
    Output(#[from] io::Error),
    #[error("could not serialize the private Thalex output")]
    Serialize,
}

/// Whether settings were supplied, without exposing values or opening the key.
#[derive(Serialize)]
pub(crate) struct CredentialPresence {
    pub(crate) key_id: bool,
    pub(crate) private_key_path: bool,
    pub(crate) account: bool,
}

/// Loads a testnet credential presence report from the process and optional file.
pub(crate) fn credential_presence(
    env_file: Option<&Path>,
) -> Result<CredentialPresence, ThalexPrivateError> {
    let settings = CredentialSettings::load(env_file)?;
    Ok(CredentialPresence {
        key_id: settings.key_id.is_some(),
        private_key_path: settings.key_path.is_some(),
        account: settings.account.is_some(),
    })
}

struct CredentialSettings {
    key_id: Option<String>,
    key_path: Option<String>,
    account: Option<String>,
}

impl CredentialSettings {
    fn load(env_file: Option<&Path>) -> Result<Self, ThalexPrivateError> {
        let bytes = env_file
            .map(|path| read_bounded_file(path, MAX_ENV_BYTES))
            .transpose()
            .map_err(|error| ThalexPrivateError::EnvironmentIo(error.kind()))?;
        let defaults = match &bytes {
            Some(bytes) => {
                let content = std::str::from_utf8(bytes)
                    .map_err(|_| ThalexPrivateError::InvalidEnvironment("environment file"))?;
                environment_defaults(content)?
            }
            None => BTreeMap::new(),
        };
        if environment_value(NETWORK, &defaults)?.is_some_and(|value| {
            !value.eq_ignore_ascii_case("test") && !value.eq_ignore_ascii_case("testnet")
        }) {
            return Err(ThalexPrivateError::Network);
        }
        Ok(Self {
            key_id: environment_value(KEY_ID, &defaults)?,
            key_path: environment_value(KEY_PATH, &defaults)?,
            account: environment_value(ACCOUNT, &defaults)?,
        })
    }
}

fn environment_defaults(content: &str) -> Result<BTreeMap<&str, &str>, ThalexPrivateError> {
    let mut values = BTreeMap::new();
    for (index, line) in content.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = line.trim();
        let assignment = line.strip_prefix("export ").unwrap_or(line).trim_start();
        let Some((name, raw)) = assignment.split_once('=') else {
            continue;
        };
        let name = name.trim();
        if [NETWORK, KEY_ID, KEY_PATH, ACCOUNT].contains(&name) {
            let value = environment_literal(raw.trim())
                .ok_or(ThalexPrivateError::EnvironmentLine(index + 1))?;
            values.insert(name, value);
        }
    }
    Ok(values)
}

fn environment_literal(raw: &str) -> Option<&str> {
    if let Some(quote @ ('"' | '\'')) = raw.chars().next() {
        let (value, tail) = raw[1..].split_once(quote)?;
        let tail = tail.trim();
        return (tail.is_empty() || tail.starts_with('#')).then_some(value);
    }
    let comment = raw.char_indices().find_map(|(index, character)| {
        (character == '#' && (index == 0 || raw[..index].ends_with(char::is_whitespace)))
            .then_some(index)
    });
    Some(raw[..comment.unwrap_or(raw.len())].trim_end())
}

fn environment_value(
    name: &'static str,
    defaults: &BTreeMap<&str, &str>,
) -> Result<Option<String>, ThalexPrivateError> {
    let value = match env::var(name) {
        Ok(value) => Some(value),
        Err(VarError::NotPresent) => defaults.get(name).map(|value| (*value).to_owned()),
        Err(VarError::NotUnicode(_)) => return Err(ThalexPrivateError::InvalidEnvironment(name)),
    };
    Ok(value.and_then(|value| {
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    }))
}

fn read_bounded_file(path: &Path, max_bytes: usize) -> io::Result<Zeroizing<Vec<u8>>> {
    if !fs::metadata(path)?.is_file() {
        return Err(io::Error::from(io::ErrorKind::InvalidInput));
    }
    let mut bytes = Zeroizing::new(Vec::new());
    File::open(path)?
        .take((max_bytes + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    Ok(bytes)
}

/// Testnet RSA key material owned by the read-only adapter.
pub(crate) struct ThalexCredentials {
    key_id: String,
    key_pair: signature::RsaKeyPair,
    account: Option<String>,
}

impl ThalexCredentials {
    /// Loads process settings, falling back to literal values in an explicit dotenv file.
    pub(crate) fn load(env_file: Option<&Path>) -> Result<Self, ThalexPrivateError> {
        let settings = CredentialSettings::load(env_file)?;
        let key_id = settings
            .key_id
            .ok_or(ThalexPrivateError::MissingEnvironment(KEY_ID))?;
        let path = settings
            .key_path
            .ok_or(ThalexPrivateError::MissingEnvironment(KEY_PATH))?;
        let path = if let (Some(relative), Some(home)) = (path.strip_prefix("~/"), env::home_dir())
        {
            home.join(relative)
        } else {
            PathBuf::from(path)
        };
        let pem = read_bounded_file(&path, MAX_KEY_BYTES)
            .map_err(|error| ThalexPrivateError::KeyIo(error.kind()))?;
        let key_pair = parse_private_key(&pem)?;
        Ok(Self {
            key_id,
            key_pair,
            account: settings.account,
        })
    }

    /// Signs the parameters for the read-only adapter's testnet login.
    pub(crate) fn login_params(&self, now: SystemTime) -> Result<Value, ThalexPrivateError> {
        let header = URL_SAFE_NO_PAD
            .encode(json!({"alg": "RS512", "typ": "JWT", "kid": self.key_id}).to_string());
        let claims = URL_SAFE_NO_PAD.encode(login_claims(now)?);
        let signing_input = format!("{header}.{claims}");
        let mut signature = vec![0; self.key_pair.public().modulus_len()];
        self.key_pair
            .sign(
                &signature::RSA_PKCS1_SHA512,
                &SystemRandom::new(),
                signing_input.as_bytes(),
                &mut signature,
            )
            .map_err(|_| ThalexPrivateError::Sign)?;
        let token = format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(signature));
        let mut params = json!({"token": token});
        if let Some(account) = &self.account {
            params["account"] = json!(account);
        }
        Ok(params)
    }

    /// Validates that the login response identifies the account requested.
    pub(crate) fn authenticated_account(
        &self,
        result: &Value,
    ) -> Result<AccountKey, ThalexPrivateError> {
        let account = result["account_number"]
            .as_str()
            .filter(|account| valid_symbol(account))
            .ok_or(ThalexPrivateError::Protocol(Method::Login.name()))?;
        if self
            .account
            .as_deref()
            .is_some_and(|expected| expected != account)
        {
            return Err(ThalexPrivateError::AccountMismatch);
        }
        Ok(AccountKey {
            venue: VENUE.to_owned(),
            account: account.to_owned(),
        })
    }
}

// Match the official SDK's fractional Unix-seconds iat. Whole-second rounding
// gives parallel read connections identical RS512 tokens, which the venue rejects.
fn login_claims(now: SystemTime) -> Result<String, ThalexPrivateError> {
    let issued_at = epoch_ns(now)?;
    Ok(format!(
        "{{\"iat\":{}.{:09}}}",
        issued_at / NS_PER_SECOND,
        issued_at % NS_PER_SECOND
    ))
}

fn parse_private_key(pem: &[u8]) -> Result<signature::RsaKeyPair, ThalexPrivateError> {
    let pem = pem.strip_prefix(b"\xef\xbb\xbf").unwrap_or(pem);
    let mut der = PrivateKeyDer::from_pem_slice(pem).map_err(|_| ThalexPrivateError::Key)?;
    let key_pair = match &der {
        PrivateKeyDer::Pkcs8(key) => signature::RsaKeyPair::from_pkcs8(key.secret_pkcs8_der()),
        PrivateKeyDer::Pkcs1(key) => signature::RsaKeyPair::from_der(key.secret_pkcs1_der()),
        _ => {
            der.zeroize();
            return Err(ThalexPrivateError::Key);
        }
    };
    der.zeroize();
    key_pair.map_err(|_| ThalexPrivateError::Key)
}

fn epoch_ns(now: SystemTime) -> Result<u64, ThalexPrivateError> {
    now.duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| u64::try_from(elapsed.as_nanos()).ok())
        .ok_or(ThalexPrivateError::Clock)
}

fn elapsed_ns(origin: Instant) -> Result<u64, ThalexPrivateError> {
    u64::try_from(origin.elapsed().as_nanos()).map_err(|_| ThalexPrivateError::Clock)
}

#[derive(Clone, Copy)]
enum Method {
    Login,
    AccountBreakdown,
    Portfolio,
    OpenOrders,
    Ticker,
    SubscribeBook,
    Instrument,
    TradeHistory,
    DailyMarkHistory,
    MarginForOrder,
}

impl Method {
    const fn name(self) -> &'static str {
        match self {
            Self::Login => "public/login",
            Self::AccountBreakdown => "private/account_breakdown",
            Self::Portfolio => "private/portfolio",
            Self::OpenOrders => "private/open_orders",
            Self::Ticker => "public/ticker",
            Self::SubscribeBook => "public/subscribe",
            Self::Instrument => "public/instrument",
            Self::TradeHistory => "private/trade_history",
            Self::DailyMarkHistory => "private/daily_mark_history",
            Self::MarginForOrder => "private/required_margin_for_order",
        }
    }
}

/// An exact JSON response and its independent local receipt clocks.
#[derive(Serialize)]
pub(crate) struct ThalexRpcObservation {
    pub(crate) value: Value,
    pub(crate) received_ns: u64,
    pub(crate) received_wall_ns: u64,
    pub(crate) mark: Option<OptionMark>,
}

struct RpcResult {
    observation: ThalexRpcObservation,
    wire_bytes: usize,
}

struct Client {
    socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
    account: AccountKey,
    clock_origin: Instant,
    next_id: u64,
    next_sequence: u64,
    depth: crate::thalex_depth::Depth,
}

impl Client {
    async fn connect(
        credentials: &ThalexCredentials,
        clock_origin: Instant,
        deadline: Instant,
    ) -> Result<Self, ThalexPrivateError> {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let config = WebSocketConfig::default()
            .max_message_size(Some(MAX_FRAME_BYTES))
            .max_frame_size(Some(MAX_FRAME_BYTES));
        let (socket, _) = timeout_at(
            rpc_deadline(deadline),
            connect_async_with_config(thalex_public::URL, Some(config), true),
        )
        .await
        .map_err(|_| ThalexPrivateError::Timeout("connection"))?
        .map_err(|_| ThalexPrivateError::Transport)?;
        let mut client = Self {
            socket,
            account: AccountKey {
                venue: VENUE.to_owned(),
                account: String::new(),
            },
            clock_origin,
            next_id: 1,
            next_sequence: 1,
            depth: crate::thalex_depth::Depth::default(),
        };
        let params = credentials.login_params(SystemTime::now())?;
        let result = client.call(Method::Login, params, deadline).await?;
        client.account = credentials.authenticated_account(&result.observation.value)?;
        let subscription = client
            .call(
                Method::SubscribeBook,
                json!({"channels":[crate::thalex_depth::CHANNEL]}),
                deadline,
            )
            .await?;
        if subscription.observation.value != json!([crate::thalex_depth::CHANNEL]) {
            return Err(ThalexPrivateError::Protocol(Method::SubscribeBook.name()));
        }
        Ok(client)
    }

    async fn call(
        &mut self,
        method: Method,
        params: Value,
        deadline: Instant,
    ) -> Result<RpcResult, ThalexPrivateError> {
        let id = self.next_id;
        self.next_id += 1;
        let name = method.name();
        let request = json!({"id": id, "method": name, "params": params});
        let deadline = rpc_deadline(deadline);
        timeout_at(
            deadline,
            self.socket.send(Message::text(request.to_string())),
        )
        .await
        .map_err(|_| ThalexPrivateError::Timeout(name))?
        .map_err(|_| ThalexPrivateError::Transport)?;
        for _ in 0..MAX_FRAMES_PER_RPC {
            let message = timeout_at(deadline, self.socket.next())
                .await
                .map_err(|_| ThalexPrivateError::Timeout(name))?
                .ok_or(ThalexPrivateError::Transport)?
                .map_err(|_| ThalexPrivateError::Transport)?;
            match message {
                Message::Text(text) => {
                    let received_ns = elapsed_ns(self.clock_origin)?;
                    let received_wall_ns = epoch_ns(SystemTime::now())?;
                    let wire_bytes = text.len();
                    let frame = parse_checked_json(&text)
                        .map_err(|_| ThalexPrivateError::Protocol(name))?;
                    if frame["channel_name"] == crate::thalex_depth::CHANNEL {
                        self.depth
                            .apply(frame, received_ns, received_wall_ns)
                            .map_err(|_| ThalexPrivateError::Protocol("full depth book"))?;
                        continue;
                    }
                    let value = decode_rpc_result(frame, id, name)?;
                    if matches!(method, Method::TradeHistory | Method::DailyMarkHistory)
                        && wire_bytes > MAX_HISTORY_BYTES
                    {
                        return Err(ThalexPrivateError::HistoryCapacity);
                    }
                    return Ok(RpcResult {
                        observation: ThalexRpcObservation {
                            value,
                            received_ns,
                            received_wall_ns,
                            mark: None,
                        },
                        wire_bytes,
                    });
                }
                Message::Ping(_) => timeout_at(deadline, self.socket.flush())
                    .await
                    .map_err(|_| ThalexPrivateError::Timeout(name))?
                    .map_err(|_| ThalexPrivateError::Transport)?,
                Message::Pong(_) => {}
                Message::Close(_) => return Err(ThalexPrivateError::Transport),
                _ => return Err(ThalexPrivateError::Protocol(name)),
            }
        }
        Err(ThalexPrivateError::Protocol(name))
    }

    async fn perp_query(
        &mut self,
        method: Method,
        deadline: Instant,
    ) -> Result<Option<ThalexRpcObservation>, ThalexPrivateError> {
        let result = match self
            .call(
                method,
                json!({"instrument_name": PERP_INSTRUMENT}),
                deadline,
            )
            .await
        {
            Ok(result) => result.observation,
            Err(ThalexPrivateError::Rejected(_, _)) => return Ok(None),
            Err(error) => return Err(error),
        };
        if !result.value.is_object()
            || result
                .value
                .get("instrument_name")
                .is_some_and(|name| name.as_str() != Some(PERP_INSTRUMENT))
            || matches!(method, Method::Instrument)
                && result.value["instrument_name"].as_str() != Some(PERP_INSTRUMENT)
        {
            return Err(ThalexPrivateError::Protocol(method.name()));
        }
        Ok(Some(result))
    }

    async fn history(
        &mut self,
        kind: HistoryKind,
        account_wall_ns: u64,
        deadline: Instant,
        instrument: Option<&'static str>,
    ) -> Result<ThalexHistory, ThalexPrivateError> {
        let mut buffer = HistoryBuffer::new(account_wall_ns);
        buffer.instrument = instrument;
        let mut bookmark = None;
        for _ in 0..MAX_HISTORY_PAGES {
            let mut params = buffer.params();
            if let Some(bookmark) = bookmark.take() {
                params["bookmark"] = Value::String(bookmark);
            }
            let result = match self.call(kind.method(), params, deadline).await {
                Ok(result) => result,
                Err(ThalexPrivateError::Rejected(_, _)) => {
                    return Ok(buffer.finish(ThalexHistoryStatus::Unavailable));
                }
                Err(ThalexPrivateError::HistoryCapacity) => {
                    return Ok(buffer.finish(ThalexHistoryStatus::Truncated));
                }
                Err(error) => return Err(error),
            };
            match buffer.append(kind, result) {
                Ok(Some(next)) => bookmark = Some(next),
                Ok(None) => return Ok(buffer.finish(ThalexHistoryStatus::Exhausted)),
                Err(status) => return Ok(buffer.finish(status)),
            }
        }
        Ok(buffer.finish(ThalexHistoryStatus::Truncated))
    }

    async fn observe(
        &mut self,
        session: u64,
        deadline: Instant,
    ) -> Result<ThalexSnapshot, ThalexPrivateError> {
        let deadline = deadline.min(Instant::now() + SNAPSHOT_TIMEOUT);
        let account_requested_wall_ns = epoch_ns(SystemTime::now()).ok();
        let account = self
            .call(Method::AccountBreakdown, json!({}), deadline)
            .await?
            .observation;
        let account_number =
            account.value["account_number"]
                .as_str()
                .ok_or(ThalexPrivateError::Protocol(
                    Method::AccountBreakdown.name(),
                ))?;
        if account_number != self.account.account {
            return Err(ThalexPrivateError::AccountMismatch);
        }
        let metrics = parse_metrics(&account.value)?;
        let mut positions = parse_positions(&account.value["portfolio"])?;
        let perp_position = account.value["portfolio"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|row| row["instrument_name"] == PERP_INSTRUMENT)
            .cloned();
        let perp_funding = match self.call(Method::Portfolio, json!({}), deadline).await {
            Ok(portfolio) => perpetual_portfolio_row(portfolio.observation),
            Err(ThalexPrivateError::Rejected(_, _)) => None,
            Err(error) => return Err(error),
        };
        let orders = self
            .call(Method::OpenOrders, json!({}), deadline)
            .await?
            .observation;
        let Value::Array(open_orders) = orders.value else {
            return Err(ThalexPrivateError::Protocol(Method::OpenOrders.name()));
        };
        if !open_orders.iter().all(Value::is_object) {
            return Err(ThalexPrivateError::Protocol(Method::OpenOrders.name()));
        }
        let perp_instrument = self.perp_query(Method::Instrument, deadline).await?;
        let mut perp_ticker = self.perp_query(Method::Ticker, deadline).await?;
        let mut option_marks = BTreeMap::new();
        let mut option_greek_evidence = BTreeMap::new();
        for position in positions
            .iter_mut()
            .filter(|position| matches!(position.kind, PositionKind::Option))
            .take(MAX_OPTION_TICKERS)
        {
            let instrument = match self
                .call(
                    Method::Instrument,
                    json!({"instrument_name":position.instrument}),
                    deadline,
                )
                .await
            {
                Ok(instrument) => {
                    if instrument.observation.value["instrument_name"].as_str()
                        != Some(position.instrument.as_str())
                    {
                        return Err(ThalexPrivateError::Protocol(Method::Instrument.name()));
                    }
                    Some(instrument.observation)
                }
                Err(ThalexPrivateError::Rejected(_, _)) => None,
                Err(error) => return Err(error),
            };
            let ticker = self
                .call(
                    Method::Ticker,
                    json!({"instrument_name": position.instrument}),
                    deadline,
                )
                .await;
            let ticker = match ticker {
                Ok(ticker) => ticker,
                Err(ThalexPrivateError::Rejected(_, _)) => continue,
                Err(error) => return Err(error),
            };
            let (mark, value) = option_mark(&ticker.observation)?;
            let (value, calculation) = if mark.fresh {
                crate::thalex_option_greeks::resolve(
                    &ticker.observation.value,
                    instrument.as_ref().map(|value| &value.value),
                    mark.source_ns,
                    value,
                )
            } else {
                (value, json!({"status":"unavailable","reason":"stale_mark"}))
            };
            position.per_unit = value;
            option_marks.insert(position.instrument.clone(), mark);
            option_greek_evidence.insert(
                position.instrument.clone(),
                OptionGreekEvidence {
                    ticker: ticker.observation,
                    instrument,
                    calculation,
                },
            );
        }
        let recent_trades = self
            .history(
                HistoryKind::Trades,
                account.received_wall_ns,
                deadline,
                Some(PERP_INSTRUMENT),
            )
            .await?;
        let account_trades = self
            .history(
                HistoryKind::Trades,
                account.received_wall_ns,
                deadline,
                None,
            )
            .await?;
        let daily_marks = self
            .history(
                HistoryKind::DailyMarks,
                account.received_wall_ns,
                deadline,
                Some(PERP_INSTRUMENT),
            )
            .await?;
        let perp_book = self.depth.observation();
        let mut perp_margin = None;
        if let Some(quantity) = perp_position
            .as_ref()
            .and_then(|row| crate::thalex_profit::atoms(&row["position"], 9))
            .and_then(i64::checked_neg)
            .filter(|quantity| *quantity > 0)
            && let Some(ask) = perp_ticker
                .as_ref()
                .and_then(|ticker| {
                    crate::thalex_exit_evidence::quote_micros(&ticker.value["best_ask_price"], true)
                })
                .filter(|price| *price > 0)
            && let Some(tick) = perp_instrument
                .as_ref()
                .and_then(|instrument| {
                    crate::thalex_profit::atoms(&instrument.value["tick_size"], 6)
                })
                .filter(|tick| *tick > 0)
        {
            let price = i128::from(ask) * 10_022;
            let quantum = i128::from(tick) * 10_000;
            let price = i64::try_from((price + quantum - 1) / quantum * i128::from(tick))
                .map_err(|_| ThalexPrivateError::Protocol("margin candidate price"))?;
            match self.call(Method::MarginForOrder,
                json!({"instrument_name":PERP_INSTRUMENT,"amount":quantity as f64 / 1e9,"price":price as f64 / 1e6}), deadline).await {
                Ok(mut result) => {
                    result.observation.value = json!({"quantity_base":quantity,"limit_price_quote":price,"venue":result.observation.value});
                    perp_margin = Some(result.observation);
                }
                Err(ThalexPrivateError::Rejected(_, _)) => {}
                Err(error) => return Err(error),
            }
        }
        let completed_received_ns = elapsed_ns(self.clock_origin)?;
        if let Some(ticker) = &mut perp_ticker {
            let mut mark = mark_timing(ticker)?;
            mark.age_at_completion(completed_received_ns);
            ticker.mark = Some(mark);
        }
        for position in &mut positions {
            let Some(mark) = option_marks.get_mut(&position.instrument) else {
                continue;
            };
            mark.age_at_completion(completed_received_ns);
            if let Some(evidence) = option_greek_evidence.get_mut(&position.instrument) {
                evidence.calculation["fresh_at_snapshot_completion"] = json!(mark.fresh);
            }
            if !mark.fresh {
                position.per_unit = Greeks::default();
            }
        }
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        Ok(ThalexSnapshot {
            observation: AccountObservation {
                account: self.account.clone(),
                provenance: provenance(session, Some(sequence), account.received_ns),
                payload: AccountPayload::Snapshot { metrics, positions },
            },
            account_received_ns: account.received_ns,
            account_received_wall_ns: account.received_wall_ns,
            account_requested_wall_ns: account_requested_wall_ns
                .filter(|&requested| requested <= account.received_wall_ns),
            orders_received_ns: orders.received_ns,
            completed_received_ns,
            option_marks,
            option_greek_evidence,
            open_orders,
            raw_account: account.value,
            perp_position,
            perp_funding,
            perp_instrument,
            perp_ticker,
            perp_book,
            perp_margin,
            recent_trades,
            account_trades,
            daily_marks,
        })
    }
}

fn perpetual_portfolio_row(mut portfolio: ThalexRpcObservation) -> Option<ThalexRpcObservation> {
    let Value::Array(rows) = portfolio.value else {
        return None;
    };
    let mut perpetual = None;
    for row in rows {
        let instrument = row["instrument_name"]
            .as_str()
            .filter(|name| valid_symbol(name))?;
        if instrument == PERP_INSTRUMENT {
            if perpetual.is_some() {
                return None;
            }
            perpetual = Some(row);
        }
    }
    portfolio.value = perpetual?;
    Some(portfolio)
}

fn rpc_deadline(overall: Instant) -> Instant {
    overall.min(Instant::now() + RPC_TIMEOUT)
}

#[cfg(test)]
fn decode_response(raw: &str, id: u64, method: &'static str) -> Result<Value, ThalexPrivateError> {
    let frame = parse_checked_json(raw).map_err(|_| ThalexPrivateError::Protocol(method))?;
    decode_rpc_result(frame, id, method)
}

/// Extracts the result of a matching read-only RPC, retaining only numeric error codes.
pub(crate) fn decode_rpc_result(
    frame: Value,
    id: u64,
    method: &'static str,
) -> Result<Value, ThalexPrivateError> {
    if frame["channel_name"] == "system" && frame["notification"]["event"] == "reconnect" {
        return Err(ThalexPrivateError::Transport);
    }
    if frame["id"].as_u64() != Some(id) {
        return Err(ThalexPrivateError::Protocol(method));
    }
    let failure = frame
        .get("error")
        .or_else(|| frame.get("code").map(|_| &frame));
    if let Some(failure) = failure {
        if frame.get("result").is_some() {
            return Err(ThalexPrivateError::Protocol(method));
        }
        let code = failure["code"]
            .as_i64()
            .ok_or(ThalexPrivateError::Protocol(method))?;
        return Err(ThalexPrivateError::Rejected(method, code));
    }
    if let Value::Object(mut frame) = frame
        && let Some(result) = frame.remove("result")
    {
        return Ok(result);
    }
    Err(ThalexPrivateError::Protocol(method))
}

#[derive(Clone, Copy)]
enum HistoryKind {
    Trades,
    DailyMarks,
}

impl HistoryKind {
    const fn method(self) -> Method {
        match self {
            Self::Trades => Method::TradeHistory,
            Self::DailyMarks => Method::DailyMarkHistory,
        }
    }

    const fn rows_field(self) -> &'static str {
        match self {
            Self::Trades => "trades",
            Self::DailyMarks => "daily_marks",
        }
    }
}

/// Completeness of the requested history pages. The venue database can lag the
/// live account even after pagination is exhausted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ThalexHistoryStatus {
    Exhausted,
    Truncated,
    Unavailable,
}

/// Exact history rows and the requested time bounds of the read.
#[derive(Serialize)]
pub(crate) struct ThalexHistory {
    pub(crate) rows: Vec<Value>,
    pub(crate) row_received_ns: Vec<u64>,
    pub(crate) status: ThalexHistoryStatus,
    pub(crate) requested_since_wall_ns: u64,
    pub(crate) requested_through_wall_ns: u64,
    pub(crate) oldest_source_wall_ns: Option<u64>,
    pub(crate) received_ns: Option<u64>,
}

struct HistoryBuffer {
    instrument: Option<&'static str>,
    report: ThalexHistory,
    wire_bytes: usize,
    bookmarks: BTreeSet<String>,
    row_indexes: BTreeMap<String, usize>,
}

impl HistoryBuffer {
    fn new(account_wall_ns: u64) -> Self {
        let upper_seconds = account_wall_ns.div_ceil(NS_PER_SECOND);
        let lower_seconds =
            (account_wall_ns / NS_PER_SECOND).saturating_sub(HISTORY_WINDOW.as_secs());
        Self {
            instrument: Some(PERP_INSTRUMENT),
            report: ThalexHistory {
                rows: Vec::new(),
                row_received_ns: Vec::new(),
                status: ThalexHistoryStatus::Unavailable,
                requested_since_wall_ns: lower_seconds * NS_PER_SECOND,
                requested_through_wall_ns: upper_seconds.saturating_mul(NS_PER_SECOND),
                oldest_source_wall_ns: None,
                received_ns: None,
            },
            wire_bytes: 0,
            bookmarks: BTreeSet::new(),
            row_indexes: BTreeMap::new(),
        }
    }

    fn params(&self) -> Value {
        let mut params = json!({
            "limit": HISTORY_PAGE_SIZE,
            "sort": "descending",
            "time_low": self.report.requested_since_wall_ns / NS_PER_SECOND,
            "time_high": self.report.requested_through_wall_ns / NS_PER_SECOND,
        });
        if let Some(instrument) = self.instrument {
            params["instrument_names"] = json!(instrument);
        }
        params
    }

    fn append(
        &mut self,
        kind: HistoryKind,
        result: RpcResult,
    ) -> Result<Option<String>, ThalexHistoryStatus> {
        use ThalexHistoryStatus::{Truncated, Unavailable};

        self.wire_bytes += result.wire_bytes;
        if self.wire_bytes > MAX_HISTORY_BYTES {
            return Err(Truncated);
        }
        let Value::Object(mut payload) = result.observation.value else {
            return Err(Unavailable);
        };
        let Some(Value::Array(rows)) = payload.remove(kind.rows_field()) else {
            return Err(Unavailable);
        };
        if rows.len() > HISTORY_PAGE_SIZE {
            return Err(Truncated);
        }
        let bookmark = match payload.remove("bookmark") {
            None | Some(Value::Null) => None,
            Some(Value::String(bookmark))
                if !rows.is_empty()
                    && !bookmark.is_empty()
                    && bookmark.len() <= MAX_BOOKMARK_BYTES
                    && self.bookmarks.insert(bookmark.clone()) =>
            {
                Some(bookmark)
            }
            Some(_) => return Err(Unavailable),
        };
        for row in rows {
            if !row["instrument_name"].as_str().is_some_and(|name| {
                valid_symbol(name) && self.instrument.is_none_or(|instrument| instrument == name)
            }) {
                return Err(Unavailable);
            }
            let time = unix_time_ns(&row["time"]).ok_or(Unavailable)?;
            if !(self.report.requested_since_wall_ns..=self.report.requested_through_wall_ns)
                .contains(&time)
            {
                return Err(Unavailable);
            }
            let identity = match kind {
                HistoryKind::Trades => trade_identity(&row).ok_or(Unavailable)?,
                HistoryKind::DailyMarks => time.to_string(),
            };
            if let Some(&index) = self.row_indexes.get(&identity) {
                if self.report.rows[index] != row {
                    return Err(Unavailable);
                }
                continue;
            }
            if matches!(kind, HistoryKind::Trades)
                && self
                    .report
                    .oldest_source_wall_ns
                    .is_some_and(|oldest| time > oldest)
            {
                return Err(Unavailable);
            }
            self.report.oldest_source_wall_ns = Some(
                self.report
                    .oldest_source_wall_ns
                    .map_or(time, |oldest| oldest.min(time)),
            );
            self.row_indexes.insert(identity, self.report.rows.len());
            self.report.rows.push(row);
            self.report
                .row_received_ns
                .push(result.observation.received_ns);
        }
        self.report.received_ns = Some(result.observation.received_ns);
        Ok(bookmark)
    }

    fn finish(mut self, status: ThalexHistoryStatus) -> ThalexHistory {
        self.report.status = status;
        self.report
    }
}

/// A stable fill identifier that distinguishes both legs of a self-match.
pub(crate) fn trade_identity(row: &Value) -> Option<String> {
    let trade_id = row["trade_id"].as_str().filter(|id| valid_symbol(id))?;
    let order_id = match row.get("order_id") {
        None | Some(Value::Null) => "",
        Some(value) => value.as_str().filter(|id| valid_symbol(id))?,
    };
    let leg = match row.get("leg_index") {
        None | Some(Value::Null) => String::new(),
        Some(value) => exact_unsigned(value, 0)?.to_string(),
    };
    Some(format!("{trade_id}:{order_id}:{leg}"))
}

/// Parses a venue Unix-seconds value without floating point rounding.
pub(crate) fn unix_time_ns(value: &Value) -> Option<u64> {
    exact_unsigned(value, 9)
}

fn exact_unsigned(value: &Value, places: i32) -> Option<u64> {
    let owned;
    let text = match value {
        Value::String(text) => text,
        Value::Number(number) => {
            owned = number.to_string();
            &owned
        }
        _ => return None,
    };
    let (coefficient, exponent) = match text.split_once(['e', 'E']) {
        Some((coefficient, exponent)) => (coefficient, exponent.parse::<i32>().ok()?),
        None => (text.as_str(), 0),
    };
    let (whole, fraction) = decimal_parts(coefficient)?;
    let places = places.checked_add(exponent)?;
    if let Ok(places) = u32::try_from(places) {
        return u64::try_from(scaled_integer(whole, fraction, places)?).ok();
    }
    let divisor = 10_u128.checked_pow(places.unsigned_abs())?;
    let integer = scaled_integer(whole, fraction, 0)?;
    if !integer.is_multiple_of(divisor) {
        return None;
    }
    u64::try_from(integer / divisor).ok()
}

fn optional_number(
    object: &Value,
    field: &str,
    method: Method,
) -> Result<Option<f64>, ThalexPrivateError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => raw
            .as_f64()
            .or_else(|| raw.as_str().and_then(|number| number.parse().ok()))
            .filter(|number| number.is_finite())
            .map(Some)
            .ok_or(ThalexPrivateError::Protocol(method.name())),
    }
}

fn parse_metrics(value: &Value) -> Result<AccountMetrics, ThalexPrivateError> {
    let method = Method::AccountBreakdown;
    if !value.is_object() {
        return Err(ThalexPrivateError::Protocol(method.name()));
    }
    // Thalex's native account balance is `margin`: collateral plus unsettled P&L.
    // https://thalex.com/trading-information/portfolio-margin
    let margin_balance = optional_number(value, "margin", method)?;
    Ok(AccountMetrics {
        currency: "USD".to_owned(),
        equity: margin_balance,
        margin_equity: margin_balance,
        collateral: optional_number(value, "cash_collateral", method)?,
        available_margin: optional_number(value, "remaining_margin", method)?,
        required_margin: optional_number(value, "required_margin", method)?,
        maintenance_margin: optional_number(value, "maintenance_margin", method)?,
        realized_pnl: optional_number(value, "session_realised_pnl", method)?,
        unrealized_pnl: optional_number(value, "unrealised_pnl", method)?,
        fees: optional_number(value, "session_fees", method)?,
        funding: optional_number(value, "realised_perpetual_funding", method)?,
        ..AccountMetrics::default()
    })
}

fn parse_positions(value: &Value) -> Result<Vec<Position>, ThalexPrivateError> {
    let method = Method::AccountBreakdown;
    let error = || ThalexPrivateError::Protocol(method.name());
    let positions = value.as_array().ok_or_else(error)?;
    let mut instruments = BTreeSet::new();
    positions
        .iter()
        .map(|row| {
            let quantity = optional_number(row, "position", method)?.ok_or_else(error)?;
            let instrument = row["instrument_name"]
                .as_str()
                .filter(|name| valid_symbol(name))
                .ok_or_else(error)?;
            if !instruments.insert(instrument) {
                return Err(error());
            }
            let (underlying, kind, option_right, per_unit) = position_instrument(instrument);
            Ok(Position {
                instrument: instrument.to_owned(),
                underlying,
                kind,
                option_right,
                origin: PositionOrigin::Unknown,
                quantity,
                per_unit,
            })
        })
        .filter(|position| {
            !position
                .as_ref()
                .is_ok_and(|position| position.quantity == 0.0)
        })
        .collect()
}

fn position_instrument(
    instrument: &str,
) -> (Option<String>, PositionKind, Option<OptionRight>, Greeks) {
    let fields = instrument.split('-').collect::<Vec<_>>();
    match fields.as_slice() {
        [asset @ ("BTC" | "ETH" | "XAUT"), "PERPETUAL"] => (
            Some((*asset).to_owned()),
            PositionKind::Perpetual,
            None,
            Greeks {
                delta: Some(1.0),
                gamma: Some(0.0),
                vega: Some(0.0),
                theta: Some(0.0),
            },
        ),
        [
            asset @ ("BTC" | "ETH" | "XAUT"),
            expiry,
            strike,
            right @ ("C" | "P"),
        ] if expiry.len() == 7
            && strike
                .parse::<f64>()
                .is_ok_and(|strike| strike.is_finite() && strike > 0.0) =>
        {
            (
                Some((*asset).to_owned()),
                PositionKind::Option,
                Some(if *right == "C" {
                    OptionRight::Call
                } else {
                    OptionRight::Put
                }),
                Greeks::default(),
            )
        }
        _ => (None, PositionKind::Other, None, Greeks::default()),
    }
}

fn valid_symbol(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_/+.".contains(&byte))
}

/// Timing evidence for a venue mark and any associated Greeks.
#[derive(Serialize)]
pub(crate) struct OptionMark {
    pub(crate) received_ns: u64,
    pub(crate) source_ns: Option<u64>,
    pub(crate) source_age_ns: Option<u64>,
    pub(crate) fresh: bool,
}

impl OptionMark {
    fn age_at_completion(&mut self, completed_ns: u64) {
        self.source_age_ns = self.source_age_ns.and_then(|age| {
            completed_ns
                .checked_sub(self.received_ns)
                .and_then(|delay| age.checked_add(delay))
        });
        self.fresh = self.source_age_ns.is_some_and(|age| age <= MAX_MARK_AGE_NS);
    }
}

fn mark_timing(ticker: &ThalexRpcObservation) -> Result<OptionMark, ThalexPrivateError> {
    let method = Method::Ticker;
    if !ticker.value.is_object() {
        return Err(ThalexPrivateError::Protocol(method.name()));
    }
    let source_ns = match ticker.value.get("mark_timestamp") {
        None | Some(Value::Null) => None,
        Some(value) => {
            Some(unix_time_ns(value).ok_or(ThalexPrivateError::Protocol(method.name()))?)
        }
    };
    let source_age_ns = source_ns.and_then(|source| ticker.received_wall_ns.checked_sub(source));
    Ok(OptionMark {
        received_ns: ticker.received_ns,
        source_ns,
        source_age_ns,
        fresh: source_age_ns.is_some_and(|age| age <= MAX_MARK_AGE_NS),
    })
}

fn option_mark(ticker: &ThalexRpcObservation) -> Result<(OptionMark, Greeks), ThalexPrivateError> {
    let method = Method::Ticker;
    let mark = mark_timing(ticker)?;
    let greeks = if mark.fresh {
        let delta = optional_number(&ticker.value, "delta", method)?;
        if delta.is_some_and(|delta| !(-1.0..=1.0).contains(&delta)) {
            return Err(ThalexPrivateError::Protocol(method.name()));
        }
        Greeks {
            delta,
            gamma: optional_number(&ticker.value, "gamma", method)?,
            vega: optional_number(&ticker.value, "vega", method)?,
            theta: optional_number(&ticker.value, "theta", method)?,
        }
    } else {
        Greeks::default()
    };
    Ok((mark, greeks))
}

fn provenance(session: u64, sequence: Option<u64>, received_ns: u64) -> Provenance {
    Provenance {
        session,
        sequence,
        received_ns,
        source_ns: None,
    }
}

/// One polling observation with the independent receipt times of its components.
#[derive(Serialize)]
pub(crate) struct OptionGreekEvidence {
    pub(crate) ticker: ThalexRpcObservation,
    pub(crate) instrument: Option<ThalexRpcObservation>,
    pub(crate) calculation: Value,
}

#[derive(Serialize)]
pub(crate) struct ThalexSnapshot {
    pub(crate) observation: AccountObservation,
    pub(crate) account_received_ns: u64,
    pub(crate) account_received_wall_ns: u64,
    /// Local wall time before dispatching the account breakdown, if available.
    pub(crate) account_requested_wall_ns: Option<u64>,
    pub(crate) orders_received_ns: u64,
    pub(crate) completed_received_ns: u64,
    pub(crate) option_marks: BTreeMap<String, OptionMark>,
    pub(crate) option_greek_evidence: BTreeMap<String, OptionGreekEvidence>,
    pub(crate) open_orders: Vec<Value>,
    pub(crate) raw_account: Value,
    pub(crate) perp_position: Option<Value>,
    /// The BTC perpetual row from the separate authenticated portfolio read.
    pub(crate) perp_funding: Option<ThalexRpcObservation>,
    pub(crate) perp_instrument: Option<ThalexRpcObservation>,
    pub(crate) perp_ticker: Option<ThalexRpcObservation>,
    pub(crate) perp_book: Option<ThalexRpcObservation>,
    pub(crate) perp_margin: Option<ThalexRpcObservation>,
    pub(crate) recent_trades: ThalexHistory,
    pub(crate) account_trades: ThalexHistory,
    pub(crate) daily_marks: ThalexHistory,
}

/// Fetch a complete account observation over a fresh session.
pub(crate) async fn snapshot(
    credentials: &ThalexCredentials,
) -> Result<ThalexSnapshot, ThalexPrivateError> {
    let clock_origin = Instant::now();
    let deadline = clock_origin + SNAPSHOT_TIMEOUT;
    let mut client = Client::connect(credentials, clock_origin, deadline).await?;
    client.observe(1, deadline).await
}

/// Limits for periodic full account reads over a persistent WebSocket.
pub(crate) struct WatchOptions {
    pub(crate) duration: Duration,
    pub(crate) poll_interval: Duration,
    pub(crate) max_updates: usize,
}

/// Watch observations invalidate the previous session as soon as a gap is detected.
pub(crate) enum ThalexWatchEvent {
    Snapshot(Box<ThalexSnapshot>),
    Break(Box<AccountObservation>),
}

impl ThalexWatchEvent {
    /// Return the normalized event in the account replay archive format.
    pub(crate) fn observation(&self) -> &AccountObservation {
        match self {
            Self::Snapshot(snapshot) => &snapshot.observation,
            Self::Break(observation) => observation,
        }
    }
}

/// Emit bounded full observations and explicit reconnect gaps.
pub(crate) async fn watch(
    credentials: &ThalexCredentials,
    options: WatchOptions,
    mut emit: impl FnMut(ThalexWatchEvent) -> Result<(), ThalexPrivateError>,
) -> Result<usize, ThalexPrivateError> {
    if options.duration.is_zero()
        || options.duration > MAX_WATCH_DURATION
        || !(MIN_POLL_INTERVAL..=options.duration).contains(&options.poll_interval)
        || !(1..=MAX_WATCH_UPDATES).contains(&options.max_updates)
    {
        return Err(ThalexPrivateError::WatchOptions);
    }
    let clock_origin = Instant::now();
    let deadline = clock_origin + options.duration;
    let mut session = 1;
    let mut snapshots = 0;
    let mut next_poll = clock_origin;
    let mut retry_delay = MIN_POLL_INTERVAL;
    let mut client = None;
    let mut last_error = None;
    let mut expected_account = None;
    let mut published_session = None;
    while next_poll < deadline && snapshots < options.max_updates {
        sleep_until(next_poll).await;
        if client.is_none() {
            match Client::connect(credentials, clock_origin, deadline).await {
                Ok(connected) => {
                    if expected_account
                        .as_ref()
                        .is_some_and(|account| account != &connected.account)
                    {
                        return Err(ThalexPrivateError::AccountMismatch);
                    }
                    client = Some(connected);
                }
                Err(error @ (ThalexPrivateError::Transport | ThalexPrivateError::Timeout(_))) => {
                    last_error = Some(error);
                    next_poll = Instant::now() + retry_delay;
                    retry_delay = (2 * retry_delay).min(MAX_RETRY_DELAY);
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        let Some(connected) = &mut client else { break };
        match connected.observe(session, deadline).await {
            Ok(snapshot) => {
                expected_account = Some(connected.account.clone());
                emit(ThalexWatchEvent::Snapshot(Box::new(snapshot)))?;
                published_session = Some(session);
                snapshots += 1;
                retry_delay = MIN_POLL_INTERVAL;
                next_poll = Instant::now() + options.poll_interval;
            }
            Err(error) => {
                if published_session == Some(session) {
                    emit(ThalexWatchEvent::Break(Box::new(AccountObservation {
                        account: connected.account.clone(),
                        provenance: provenance(session, None, elapsed_ns(clock_origin)?),
                        payload: AccountPayload::Break,
                    })))?;
                }
                last_error = Some(error);
                client = None;
                session += 1;
                next_poll = Instant::now() + retry_delay;
                retry_delay = (2 * retry_delay).min(MAX_RETRY_DELAY);
            }
        }
    }
    if snapshots == 0 {
        return Err(last_error.unwrap_or(ThalexPrivateError::Timeout("watch")));
    }
    Ok(snapshots)
}

/// Atomically writes a private observation to a new file with owner-only access.
pub(crate) fn write_private_snapshot(
    path: &Path,
    snapshot: &ThalexSnapshot,
) -> Result<(), ThalexPrivateError> {
    write_private_output(path, |writer| {
        serde_json::to_writer_pretty(&mut *writer, snapshot)
            .map_err(|_| ThalexPrivateError::Serialize)?;
        writer.write_all(b"\n")?;
        Ok(())
    })
}

/// Atomically publishes a new owner-only file after its writer succeeds.
pub(crate) fn write_private_output<T>(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<T, ThalexPrivateError>,
) -> Result<T, ThalexPrivateError> {
    let (staging, file) = PrivateStagingFile::create(path)?;
    let mut writer = BufWriter::new(file);
    let result = write(&mut writer)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    fs::hard_link(&staging.0, path)?;
    Ok(result)
}

struct PrivateStagingFile(PathBuf);

impl PrivateStagingFile {
    #[cfg(unix)]
    fn create(output: &Path) -> io::Result<(Self, File)> {
        use std::fs::OpenOptions;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        if output.file_name().is_none() {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        for attempt in 0..1_000 {
            let path = output.with_file_name(format!(
                ".thalex-private-{}-{attempt}.tmp",
                std::process::id()
            ));
            if path == output {
                continue;
            }
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => {
                    let staging = Self(path);
                    file.set_permissions(fs::Permissions::from_mode(0o600))?;
                    return Ok((staging, file));
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::from(io::ErrorKind::AlreadyExists))
    }

    #[cfg(not(unix))]
    fn create(_output: &Path) -> io::Result<(Self, File)> {
        Err(io::Error::from(io::ErrorKind::Unsupported))
    }
}

impl Drop for PrivateStagingFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_login_claims_preserve_subsecond_uniqueness() {
        let first = SystemTime::UNIX_EPOCH + Duration::from_nanos(1_800_000_000_123_000_000);
        let second = first + Duration::from_millis(1);
        let first = login_claims(first).unwrap();
        let second = login_claims(second).unwrap();
        assert_eq!(first, "{\"iat\":1800000000.123000000}");
        assert_eq!(second, "{\"iat\":1800000000.124000000}");
        assert_ne!(
            URL_SAFE_NO_PAD.encode(first),
            URL_SAFE_NO_PAD.encode(second)
        );
    }

    #[test]
    fn dotenv_settings_read_literals_and_ignore_unrelated_values() {
        let defaults = environment_defaults(
            "export THALEX_NETWORK=TeSt # network\n\
             THALEX_PRIVATE_KEY_PATH=\"a path # with spaces\" # key\n\
             THALEX_ACCOUNT='A123'\n\
             UNRELATED=\"ignored\n",
        )
        .unwrap();
        assert_eq!(defaults[NETWORK], "TeSt");
        assert_eq!(defaults[KEY_PATH], "a path # with spaces");
        assert_eq!(defaults[ACCOUNT], "A123");
        assert!(!defaults.contains_key("UNRELATED"));
    }

    #[test]
    fn malformed_credentials_and_rpc_errors_do_not_expose_wire_values() {
        let error = environment_defaults("THALEX_KEY_ID=\"secret-marker").unwrap_err();
        assert!(!error.to_string().contains("secret-marker"));
        let error = decode_response(
            r#"{"id":1,"error":{"code":100,"message":"secret-marker"}}"#,
            1,
            Method::Login.name(),
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Thalex testnet rejected public/login, code 100"
        );
        assert!(matches!(
            parse_private_key(b"secret-marker"),
            Err(ThalexPrivateError::Key)
        ));
    }

    #[test]
    fn rpc_responses_require_matching_unique_ids() {
        for raw in [
            r#"{"id":2,"result":{}}"#,
            r#"{"id":1,"id":1,"result":{}}"#,
            r#"{"id":"1","result":{}}"#,
            r#"{"id":1e0,"result":{}}"#,
            r#"{"id":1,"result":{},"error":{"code":-1}}"#,
        ] {
            assert!(decode_response(raw, 1, Method::AccountBreakdown.name()).is_err());
        }
        assert_eq!(
            decode_response(r#"{"id":1,"result":[]}"#, 1, Method::OpenOrders.name()).unwrap(),
            json!([])
        );
    }

    #[test]
    fn portfolio_funding_keeps_only_the_unique_btc_perpetual_with_original_receipt() {
        let row = json!({
            "instrument_name": PERP_INSTRUMENT,
            "position": "-0.001",
            "unrealised_perpetual_funding": "-0.000000000000003"
        });
        let observation = |value| ThalexRpcObservation {
            value,
            received_ns: 10,
            received_wall_ns: 100,
            mark: None,
        };
        let response = observation(json!([
            {"instrument_name": "ETH-PERPETUAL", "position": 1},
            &row,
        ]));
        let evidence = perpetual_portfolio_row(response).unwrap();
        assert_eq!(evidence.value, row);
        assert_eq!((evidence.received_ns, evidence.received_wall_ns), (10, 100));
        assert!(perpetual_portfolio_row(observation(json!([&row, &row]))).is_none());
        assert!(perpetual_portfolio_row(observation(json!([]))).is_none());
    }

    #[test]
    fn account_equity_uses_thalex_native_margin_balance() {
        // Thalex has no `equity` field: margin is collateral plus unsettled P&L.
        let metrics = parse_metrics(&json!({
            "margin": "1013.25", "cash_collateral": "1000", "unrealised_pnl": "13.25",
            "remaining_margin": "913.25", "required_margin": "100"
        }))
        .unwrap();
        assert_eq!(metrics.equity, Some(1013.25));
        assert_eq!(metrics.margin_equity, metrics.equity);
        assert_eq!(metrics.adjusted_equity, None);
    }

    #[test]
    fn native_equity_preserves_zero_negative_and_missing_balances() {
        for balance in [0.0, -25.0] {
            assert_eq!(
                parse_metrics(&json!({"margin":balance})).unwrap().equity,
                Some(balance)
            );
        }
        // Collateral or P&L alone must not invent a margin balance.
        assert_eq!(
            parse_metrics(&json!({"cash_collateral":1000,"unrealised_pnl":50}))
                .unwrap()
                .equity,
            None
        );
    }

    #[test]
    fn account_metrics_preserve_missing_values_and_native_margin_balance() {
        let metrics = parse_metrics(&json!({
            "margin": 1_000.0, "cash_collateral": 950.0, "remaining_margin": -20.0,
            "unrealised_pnl": 50.0, "session_fees": 0.0
        }))
        .unwrap();
        assert_eq!(metrics.margin_equity, Some(1_000.0));
        assert_eq!(metrics.available_margin, Some(-20.0));
        assert_eq!(metrics.equity, Some(1_000.0));
        assert_eq!(metrics.adjusted_equity, None);
        assert_eq!(metrics.realized_pnl, None);
        assert_eq!(metrics.unrealized_pnl, Some(50.0));
        assert_eq!(metrics.fees, Some(0.0));
        assert!(parse_metrics(&json!({"margin": "NaN"})).is_err());
    }

    #[test]
    fn signed_positions_keep_option_right_and_unknown_ownership() {
        let positions = parse_positions(&json!([
            {"instrument_name": "BTC-10MAY26-65000-C", "position": "0.25"},
            {"instrument_name": "BTC-PERPETUAL", "position": -0.1},
            {"instrument_name": "ETH-PERPETUAL", "position": 0},
        ]))
        .unwrap();
        assert_eq!(positions.len(), 2);
        assert_eq!(positions[0].option_right, Some(OptionRight::Call));
        assert_eq!(positions[0].origin, PositionOrigin::Unknown);
        assert_eq!(positions[0].per_unit.delta, None);
        assert_eq!(positions[1].quantity, -0.1);
        assert_eq!(positions[1].per_unit.delta, Some(1.0));
        assert!(parse_positions(&json!([{"instrument_name": "BTC-PERPETUAL"}])).is_err());
    }

    #[test]
    fn missing_stale_and_future_marks_do_not_supply_delta() {
        for value in [
            json!({"delta": 0.5}),
            json!({"mark_timestamp": 80, "delta": 0.5}),
            json!({"mark_timestamp": 101, "delta": 0.5}),
        ] {
            let (_, greeks) = option_mark(&rpc_observation(value, 20)).unwrap();
            assert_eq!(greeks.delta, None);
        }
        let (mut mark, greeks) = option_mark(&rpc_observation(
            json!({"mark_timestamp": 99, "delta": 0.5}),
            20,
        ))
        .unwrap();
        assert_eq!(greeks.delta, Some(0.5));
        assert_eq!(greeks.gamma, None);
        assert_eq!(mark.source_age_ns, Some(NS_PER_SECOND));
        mark.age_at_completion(20 + MAX_MARK_AGE_NS);
        assert!(!mark.fresh);
    }

    fn rpc_observation(value: Value, received_ns: u64) -> ThalexRpcObservation {
        ThalexRpcObservation {
            value,
            received_ns,
            received_wall_ns: 100 * NS_PER_SECOND,
            mark: None,
        }
    }

    fn test_rpc_result(value: Value, received_ns: u64) -> RpcResult {
        let wire_bytes = value.to_string().len();
        RpcResult {
            observation: rpc_observation(value, received_ns),
            wire_bytes,
        }
    }

    #[test]
    fn history_preserves_exact_trade_numbers_and_distinguishes_self_matches() {
        let raw = r#"{"id":1,"result":{"trades":[
            {"trade_id":"T","order_id":"O1","leg_index":0,"instrument_name":"BTC-PERPETUAL",
             "time":9.9999999999e1,"direction":"buy","fee":8.250000000000000001e-7},
            {"trade_id":"T","order_id":"O2","leg_index":0,"instrument_name":"BTC-PERPETUAL",
             "time":9.9999999999e1,"direction":"sell"}
        ]}}"#;
        let result = decode_response(raw, 1, Method::TradeHistory.name()).unwrap();
        let mut buffer = HistoryBuffer::new(100 * NS_PER_SECOND);
        assert_eq!(buffer.params()["instrument_names"], PERP_INSTRUMENT);
        assert_eq!(buffer.params()["sort"], "descending");
        assert_eq!(
            buffer.append(HistoryKind::Trades, test_rpc_result(result, 10)),
            Ok(None)
        );
        let report = buffer.finish(ThalexHistoryStatus::Exhausted);
        assert_eq!(report.oldest_source_wall_ns, Some(99_999_999_999));
        assert_eq!(report.row_received_ns, vec![10, 10]);
        assert_eq!(report.rows[0]["fee"].to_string(), "8.250000000000000001e-7");
        assert_eq!(report.rows[1].get("fee"), None);
        assert_ne!(
            trade_identity(&report.rows[0]),
            trade_identity(&report.rows[1])
        );
    }

    #[test]
    fn history_rejects_repeated_bookmarks_mixed_instruments_and_capacity_overflow() {
        let row = json!({"trade_id":"T","instrument_name":PERP_INSTRUMENT,"time":99});
        let page = json!({"trades":[row],"bookmark":"opaque"});
        let mut buffer = HistoryBuffer::new(100 * NS_PER_SECOND);
        assert_eq!(
            buffer.append(HistoryKind::Trades, test_rpc_result(page.clone(), 10)),
            Ok(Some("opaque".to_owned()))
        );
        assert_eq!(
            buffer.append(HistoryKind::Trades, test_rpc_result(page, 20)),
            Err(ThalexHistoryStatus::Unavailable)
        );
        assert_eq!(
            buffer.append(
                HistoryKind::Trades,
                test_rpc_result(
                    json!({"trades":[{"trade_id":"U","instrument_name":"ETH-PERPETUAL","time":99}]}),
                    30,
                )
            ),
            Err(ThalexHistoryStatus::Unavailable)
        );
        assert_eq!(
            buffer.append(
                HistoryKind::Trades,
                RpcResult {
                    wire_bytes: MAX_HISTORY_BYTES,
                    observation: rpc_observation(json!({"trades":[]}), 40),
                },
            ),
            Err(ThalexHistoryStatus::Truncated)
        );
    }

    #[test]
    fn account_trade_history_includes_options_without_relaxing_perp_history_scope() {
        let mut buffer = HistoryBuffer::new(100 * NS_PER_SECOND);
        buffer.instrument = None;
        assert!(buffer.params().get("instrument_names").is_none());
        let page = json!({"trades":[
            {"trade_id":"call-fill","instrument_name":"BTC-26MAR27-75000-C","time":99},
            {"trade_id":"perp-fill","instrument_name":PERP_INSTRUMENT,"time":98}
        ]});
        assert_eq!(
            buffer.append(HistoryKind::Trades, test_rpc_result(page, 10)),
            Ok(None)
        );
        assert_eq!(buffer.finish(ThalexHistoryStatus::Exhausted).rows.len(), 2);
        assert!(
            HistoryBuffer::new(100 * NS_PER_SECOND)
                .params()
                .get("instrument_names")
                .is_some()
        );
    }

    #[test]
    fn daily_marks_keep_funding_separate_from_positional_settlement() {
        let page = json!({"daily_marks":[{
            "instrument_name":PERP_INSTRUMENT, "time":99, "position":-0.1,
            "realized_position_pnl":100, "realized_funding_pnl":-0.0123
        }]});
        let mut buffer = HistoryBuffer::new(100 * NS_PER_SECOND);
        assert_eq!(
            buffer.append(HistoryKind::DailyMarks, test_rpc_result(page, 10)),
            Ok(None)
        );
        let report = buffer.finish(ThalexHistoryStatus::Exhausted);
        assert_eq!(report.rows[0]["realized_funding_pnl"], json!(-0.0123));
        assert_eq!(report.rows[0]["realized_position_pnl"], json!(100));
    }

    #[cfg(unix)]
    #[test]
    fn private_output_publishes_once_with_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let directory = env::temp_dir().join(format!("thalex-private-test-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("observation.json");
        assert!(
            write_private_output(&path, |writer| {
                writer.write_all(b"partial")?;
                Err::<(), _>(ThalexPrivateError::Serialize)
            })
            .is_err()
        );
        assert!(!path.exists());
        write_private_output(&path, |writer| {
            writer.write_all(b"complete")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(write_private_output(&path, |_| Ok(())).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "complete");
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        fs::remove_file(path).unwrap();
        fs::remove_dir(directory).unwrap();
    }
    #[tokio::test]
    async fn full_depth_notifications_interleave_with_rpc_replies_without_losing_levels() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
            let request: Value =
                serde_json::from_str(socket.next().await.unwrap().unwrap().to_text().unwrap())
                    .unwrap();
            assert_eq!(request["method"], "public/subscribe");
            assert_eq!(
                request["params"]["channels"],
                json!([crate::thalex_depth::CHANNEL])
            );
            let asks: Vec<_> = (101..111).map(|price| json!([price, 0.02, 0.01])).collect();
            socket
                .send(Message::text(
                    json!({"channel_name":crate::thalex_depth::CHANNEL,"snapshot":true,
                "notification":{"time":1,"bid_changes":[[100, 0.1, 0.1]],"ask_changes":asks}})
                    .to_string(),
                ))
                .await
                .unwrap();
            socket
                .send(Message::text(
                    json!({"id":1,"result":[crate::thalex_depth::CHANNEL]}).to_string(),
                ))
                .await
                .unwrap();
            let request: Value =
                serde_json::from_str(socket.next().await.unwrap().unwrap().to_text().unwrap())
                    .unwrap();
            assert_eq!(request["method"], "private/account_breakdown");
            socket
                .send(Message::text(
                    json!({"channel_name":crate::thalex_depth::CHANNEL,
                "notification":{"time":2,"bid_changes":[],"ask_changes":[[101, 0, 0]]}})
                    .to_string(),
                ))
                .await
                .unwrap();
            socket
                .send(Message::text(
                    json!({"id":2,"result":{"portfolio":[]}}).to_string(),
                ))
                .await
                .unwrap();
        });
        let (socket, _) = tokio_tungstenite::connect_async(format!("ws://{address}"))
            .await
            .unwrap();
        let mut client = Client {
            socket,
            account: AccountKey {
                venue: VENUE.into(),
                account: "synthetic".into(),
            },
            clock_origin: Instant::now(),
            next_id: 1,
            next_sequence: 1,
            depth: crate::thalex_depth::Depth::default(),
        };
        let deadline = Instant::now() + Duration::from_secs(3);
        client
            .call(
                Method::SubscribeBook,
                json!({"channels":[crate::thalex_depth::CHANNEL]}),
                deadline,
            )
            .await
            .unwrap();
        assert_eq!(
            client.depth.observation().unwrap().value["asks"]
                .as_array()
                .unwrap()
                .len(),
            10
        );
        client
            .call(Method::AccountBreakdown, json!({}), deadline)
            .await
            .unwrap();
        assert_eq!(client.depth.observation().unwrap().value["asks"][0][0], 102);
        server.await.unwrap();
    }
}
