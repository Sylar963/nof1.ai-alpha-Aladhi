//! Loopback dashboard, account observation, and explicit manual testnet controls.

use std::ffi::OsString;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ring::rand::{SecureRandom, SystemRandom};
use serde_json::json;
use tokio::sync::watch;
use tokio::time::Instant;

use crate::advisor_runtime::{Advisor, wall_ms};
use crate::dashboard_control::Controls;
use crate::dashboard_state::{ActivityRow, ActivitySource, ConnectionStatus, DashboardState};
use crate::episode_runtime::{self, EpisodeSink};
use crate::thalex_account::{
    self, ThalexCredentials, ThalexPrivateError, ThalexWatchEvent, WatchOptions,
};
use crate::thalex_activity::{self, ActivityEvent, EmitError};

const HELP: &str = "Usage: paradex-hedger serve|recorder|dashboard [--socket PATH] [--env-file FILE] [--listen 127.0.0.1:8787] [--poll-ms N] [--venue-tickers BTC,ETH,SOL,NVDA,TSLA] [--demo] [--no-open] [--duration N] [--episode-journal FILE] [--shadow-taker-fee-bps N]\nThalex testnet dashboard with explicit manual commands. With a valid --env-file, take <BTC amount> sells at market and cover 0.01 BTC buys reduce-only. Automatic exits start disarmed. Demo cannot trade. Bind address must be loopback.";
const INDEX: &str = include_str!("../../../src/gui/live_web/index.html");
const SCRIPT: &str = include_str!("../../../src/gui/live_web/app.js");
const STYLE: &str = include_str!("../../../src/gui/live_web/style.css");

#[derive(Debug)]
struct Options {
    socket: PathBuf,
    listen: SocketAddr,
    env_file: Option<PathBuf>,
    episode_journal: PathBuf,
    shadow_config: crate::shadow_runtime::ShadowConfig,
    venue_tickers: Option<Vec<String>>,
    poll: Duration,
    demo: bool,
    open: bool,
    duration: Option<Duration>,
}

fn parse(mut args: impl Iterator<Item = OsString>) -> crate::Result<Option<Options>> {
    let mut options = Options {
        socket: "data/hedger/recorder.sock".into(),
        listen: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8787),
        env_file: None,
        shadow_config: crate::shadow_runtime::ShadowConfig::default(),
        episode_journal: PathBuf::from("data/hedger/episode-journal.ndjson"),
        venue_tickers: None,
        poll: Duration::from_secs(2),
        demo: false,
        open: true,
        duration: None,
    };
    let mut seen = std::collections::BTreeSet::new();
    while let Some(flag) = args.next() {
        let flag = flag.to_str().ok_or("invalid serve argument")?;
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        if !seen.insert(flag.to_owned()) {
            return Err(format!("duplicate serve option {flag}").into());
        }
        match flag {
            "--socket" => options.socket = args.next().ok_or("--socket requires a path")?.into(),
            "--demo" => options.demo = true,
            "--no-open" => options.open = false,
            "--listen" => {
                options.listen = args
                    .next()
                    .and_then(|arg| arg.to_str()?.parse().ok())
                    .ok_or("--listen requires an IP:port")?;
                if !options.listen.ip().is_loopback() || options.listen.port() == 0 {
                    return Err("--listen must use a loopback IP and nonzero port".into());
                }
            }
            "--env-file" => {
                options.env_file = Some(args.next().ok_or("--env-file requires a path")?.into());
            }
            "--shadow-taker-fee-bps" => {
                let value = args
                    .next()
                    .ok_or("--shadow-taker-fee-bps requires a rate")?;
                options.shadow_config.taker_fee_ppb = Some(crate::shadow_runtime::parse_fee_bps(
                    value.to_str().ok_or("Invalid fee rate")?,
                )?);
            }
            "--episode-journal" => {
                options.episode_journal = args
                    .next()
                    .ok_or("--episode-journal requires a path")?
                    .into();
            }
            "--venue-tickers" => {
                let list = args.next().ok_or("--venue-tickers requires base symbols")?;
                options.venue_tickers = Some(crate::venue_feed::tickers(
                    list.to_str().ok_or("Invalid ticker")?,
                )?);
            }
            "--poll-ms" => {
                let millis = args
                    .next()
                    .and_then(|arg| arg.to_str()?.parse::<u64>().ok())
                    .filter(|value| (1_000..=60_000).contains(value))
                    .ok_or("--poll-ms must be between 1000 and 60000")?;
                options.poll = Duration::from_millis(millis);
            }
            "--duration" => {
                let seconds = args
                    .next()
                    .and_then(|arg| arg.to_str()?.parse::<u64>().ok())
                    .filter(|value| *value > 0 && *value <= 86_400)
                    .ok_or("--duration must be between 1 and 86400 seconds")?;
                options.duration = Some(Duration::from_secs(seconds));
            }
            _ => return Err(format!("unexpected serve option {flag}").into()),
        }
    }
    Ok(Some(options))
}

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> crate::Result<()> {
    let mode = args.next().ok_or("Missing command")?;
    let Some(options) = parse(args)? else {
        println!("{HELP}");
        return Ok(());
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    if mode == "dashboard" {
        if options.env_file.is_some() || options.demo || options.venue_tickers.is_some() {
            return Err("Use --env-file, --venue-tickers or --demo only on the recorder".into());
        }
        return runtime.block_on(gateway(options));
    }
    runtime.block_on(serve(options, mode == "recorder"))
}

#[derive(Clone)]
struct Service {
    database: PathBuf,
    feed: Arc<Mutex<crate::chart_feed::Feed>>,
    venues: crate::venue_feed::Watchlist,
    history: crate::chart_history::History,
    ownership: Option<EpisodeSink>,
    store: Arc<Mutex<DashboardState>>,
    origin: Instant,
    authority: String,
    instance_id: String,
    demo: bool,
    controls: Controls,
    advisor: Advisor,
    news: crate::news::News,
}

impl Service {
    fn refresh_advisor(&self, store: &DashboardState) {
        if self.advisor.configured()
            && let Some(now) = wall_ms()
        {
            let mut source = store.advisor_source(self.now_ms());
            if let Some((view, _, _)) = &mut source {
                let feed = self.news.view(now, true);
                view["headline_windows"] = self.history.headline_windows(
                    store.chart_account().as_ref(),
                    &feed["unverified_headlines"],
                    now,
                );
                view["public_news"] = feed;
            }
            self.advisor.observe(source, now);
        }
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

async fn gateway(options: Options) -> crate::Result<()> {
    let listener = tokio::net::TcpListener::bind(options.listen).await?;
    let authority = browser_authority(options.listen);
    let app = assets()
        .merge(crate::desk_bridge::routes(&options.socket)?)
        .layer(middleware::from_fn_with_state(authority.clone(), protect));
    let url = format!("http://{authority}/");
    println!("Dashboard {url}");
    if options.open {
        open_browser(&url);
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(options.duration))
        .await?;
    Ok(())
}

async fn shutdown_signal(duration: Option<Duration>) {
    let mut terminate =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    tokio::select! {
        _=tokio::signal::ctrl_c()=>{},
        _=async { if let Some(ref mut sig)=terminate {sig.recv().await;} else {std::future::pending::<()>().await;} }=>{},
        _=tokio::time::sleep(duration.unwrap_or(Duration::from_secs(86400))), if duration.is_some()=>{}
    }
}

async fn serve(options: Options, recorder: bool) -> crate::Result<()> {
    let socket = if recorder {
        Some(crate::desk_bridge::bind(&options.socket)?)
    } else {
        None
    };
    let tcp = if recorder {
        None
    } else {
        Some(tokio::net::TcpListener::bind(options.listen).await?)
    };
    let origin = Instant::now();
    let mut instance_bytes = [0_u8; 16];
    SystemRandom::new()
        .fill(&mut instance_bytes)
        .map_err(|_| "Could not initialize dashboard instance")?;
    let credentials = if options.demo {
        None
    } else {
        Some(ThalexCredentials::load(options.env_file.as_deref()).map(Arc::new))
    };
    if recorder && credentials.as_ref().is_some_and(Result::is_err) {
        return Err("Recorder credentials unavailable".into());
    }
    let control_credentials = options
        .env_file
        .as_ref()
        .and_then(|_| credentials.as_ref()?.as_ref().ok().cloned());
    let receipts_dir = options
        .episode_journal
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("testnet-orders");
    let (stop, stopped) = watch::channel(false);
    let (advisor, advisor_worker) = if options.demo {
        (
            Advisor::disabled("Synthetic demo; no AI provider requests are sent."),
            None,
        )
    } else {
        match crate::advisor_provider::Config::load(options.env_file.as_deref()) {
            Ok(Some(config)) => {
                Advisor::start(
                    config,
                    options.episode_journal.with_extension("advisor.ndjson"),
                    stopped.clone(),
                )
                .await
            }
            Ok(None) => (
                Advisor::disabled("AI disabled or missing OpenRouter key/model configuration."),
                None,
            ),
            Err(reason) => (Advisor::disabled(reason), None),
        }
    };
    let mut initial_state = if options.demo {
        DashboardState::demo(0)
    } else {
        DashboardState::new()
    };
    if !options.demo {
        initial_state.configure_operator_limits(crate::operator_limits::OperatorLimits::load(
            options.env_file.as_deref(),
        ));
    }
    let controls = Controls::new(control_credentials, receipts_dir.clone())?;
    if !options.demo {
        let covers = controls.covers();
        tokio::task::spawn_blocking(move || covers.reload(&receipts_dir)).await?;
        initial_state.desk_covers = controls.covers();
    }
    let mut service = Service {
        database: crate::portfolio_db::database_path(&options.episode_journal),
        feed: Default::default(),
        venues: Default::default(),
        history: Default::default(),
        ownership: None,
        store: Arc::new(Mutex::new(initial_state)),
        origin,
        authority: browser_authority(options.listen),
        instance_id: URL_SAFE_NO_PAD.encode(instance_bytes),
        demo: options.demo,
        controls,
        advisor,
        news: Default::default(),
    };
    let (failure, failed) = tokio::sync::oneshot::channel();
    let mut failure = Some(failure);
    let news_path = options.episode_journal.with_extension("news.sqlite3");
    let (episode_sink, episode_worker) = if options.demo {
        (None, None)
    } else {
        let store = service.store.clone();
        let origin = service.origin;
        let controls = service.controls.clone();
        let runtime = tokio::runtime::Handle::current();
        let live_store = store.clone();
        let source: crate::auto_exit::Source = Arc::new(move || {
            let state = live_store.lock().ok()?;
            let now = origin.elapsed().as_millis().try_into().ok()?;
            Some((state.chart_account()?, state.view(now)))
        });
        // Do not enqueue account reads while a long journal is still replaying.
        let (ready, started) = tokio::sync::oneshot::channel();
        let mut ready = Some(ready);
        let (sink, worker) = episode_runtime::start_with_config(
            options.episode_journal,
            options.shadow_config,
            service.controls.covers(),
            service.history.clone(),
            service.feed.clone(),
            move |account, mut view| {
                if view["journal_status"] == "error"
                    && let Some(sender) = failure.take()
                {
                    let _ = sender.send(());
                }
                if let Some(sender) = ready.take() {
                    let _ = sender.send(view["journal_status"] == "durable");
                }
                if let Some(shadow) = view.get_mut("shadow_exit") {
                    shadow["publication_ms"] =
                        json!(u64::try_from(origin.elapsed().as_millis()).unwrap_or(u64::MAX));
                }
                let proposal = view["receipt_sequence"].is_u64()
                    && view["shadow_exit"]["proposal"].is_object();
                if view["journal_status"] == "error" {
                    controls.shutdown();
                }
                if let Ok(mut store) = store.lock() {
                    store.episode_update(account, view);
                }
                if proposal {
                    controls.on_proposal(source.clone(), &runtime);
                }
            },
        )?;
        if !started.await.unwrap_or(false) && recorder {
            return Err("Recorder journal or SQLite initialization failed".into());
        }
        (Some(sink), Some(worker))
    };
    service.ownership = episode_sink.clone();
    let news_worker = if options.demo {
        None
    } else {
        crate::news::start(news_path, service.news.clone(), stopped.clone())
            .map_err(|_| eprintln!("News worker unavailable"))
            .ok()
    };
    let mut workers = Vec::new();
    if !options.demo {
        let tickers = options
            .venue_tickers
            .unwrap_or(crate::venue_feed::tickers("BTC,ETH,SOL,NVDA,TSLA")?);
        service.venues =
            crate::venue_feed::Watchlist::start(&tickers, stopped.clone(), &mut workers);
        workers.push(tokio::spawn(crate::chart_feed::run(
            service.feed.clone(),
            stopped.clone(),
        )));
    }
    if let Some(worker) = advisor_worker {
        workers.push(worker);
    }
    if service.advisor.configured() {
        let feed_service = service.clone();
        let mut feed_stop = stopped.clone();
        workers.push(tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(1));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = feed_stop.wait_for(|stop| *stop) => return,
                    _ = interval.tick() => {
                        if let Ok(store) = feed_service.store.lock() { feed_service.refresh_advisor(&store); }
                    }
                }
            }
        }));
    }
    if let Some(credentials) = credentials {
        match credentials {
            Ok(credentials) => {
                workers.push(tokio::spawn(account_worker(
                    credentials.clone(),
                    service.clone(),
                    options.poll,
                    stopped.clone(),
                    episode_sink.clone(),
                )));
                workers.push(tokio::spawn(activity_worker(
                    credentials,
                    service.clone(),
                    stopped.clone(),
                    episode_sink.clone(),
                )));
            }
            Err(_) => {
                if let Ok(mut store) = service.store.lock() {
                    store.account_status(ConnectionStatus::Error, Some("Testnet credentials unavailable; check the configured environment file and key path"));
                    store.activity_status(
                        ConnectionStatus::Error,
                        Some("Testnet credentials unavailable"),
                    );
                }
                eprintln!(
                    "Dashboard credentials unavailable. Check --env-file and testnet key settings."
                );
            }
        }
    }
    let url = format!("http://{}/", service.authority);
    if recorder {
        println!(
            "Recorder ready on private socket {}",
            options.socket.display()
        );
    } else {
        println!(
            "{} dashboard: {url}",
            if options.demo {
                "synthetic demo"
            } else {
                "Thalex testnet"
            }
        );
        if service.controls.enabled() {
            println!(
                "Manual testnet orders available in the command bar. Automatic trading off. Ctrl-C stops the dashboard."
            );
        } else {
            println!("Read-only mode; orders disabled. Ctrl-C stops the dashboard.");
        }
        if service.advisor.configured() {
            println!(
                "AI hedge advisor configured: bounded background analysis and chat; advisory only, no order authority."
            );
        }
        if options.open {
            open_browser(&url);
        }
    }
    let (exit, reason) = tokio::sync::oneshot::channel();
    let shutdown_controls = service.controls.clone();
    let shutdown = async move {
        let fatal = tokio::select! {
            _=shutdown_signal(options.duration)=>false,
            _=failed, if recorder && !options.demo =>true,
        };
        shutdown_controls.shutdown();
        let _ = exit.send(fatal);
        let _ = stop.send(true);
    };
    let result = match (socket, tcp) {
        (Some((listener, _lock)), None) => {
            axum::serve(listener, api(service))
                .with_graceful_shutdown(shutdown)
                .await
        }
        (None, Some(listener)) => {
            axum::serve(listener, router(service))
                .with_graceful_shutdown(shutdown)
                .await
        }
        _ => unreachable!(),
    };
    // Cancel read tasks before draining their durable accounting queue.
    for worker in workers {
        worker.abort();
        let _ = worker.await;
    }
    if let Some(thread) = news_worker {
        let _ = tokio::task::spawn_blocking(move || thread.join()).await;
    }
    drop(episode_sink);
    if let Some(worker) = episode_worker {
        tokio::task::spawn_blocking(move || worker.join())
            .await
            .map_err(|_| "Hedge journal shutdown task failed")?
            .map_err(|_| "Hedge journal worker failed")?;
    }
    result?;
    if reason.await.unwrap_or(false) {
        return Err("Recorder lost durable accounting".into());
    }
    Ok(())
}

fn router(service: Service) -> Router {
    let authority = service.authority.clone();
    assets()
        .layer(middleware::from_fn_with_state(authority, protect))
        .merge(api(service))
}

fn assets() -> Router {
    Router::new()
        .route("/", get(|| async { Html(INDEX) }))
        .route(
            "/app.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    SCRIPT,
                )
            }),
        )
        .route(
            "/style.css",
            get(|| async { ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], STYLE) }),
        )
        .route(
            "/charts.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../../../src/gui/live_web/charts.js"),
                )
            }),
        )
}

fn api(service: Service) -> Router {
    Router::new()
        .route("/api/live/charts/{tf}/{since}", get(charts))
        .route("/api/live/state", get(state))
        .route(
            "/api/live/manual-short",
            axum::routing::post(confirm_manual).layer(axum::extract::DefaultBodyLimit::max(256)),
        )
        .with_state(service.clone())
        .merge(crate::dashboard_control::routes(service.controls.clone()))
        .merge(crate::advisor_api::routes(
            service.advisor.clone(),
            service.controls.clone(),
        ))
        .layer(middleware::from_fn_with_state(service.authority, protect))
}

async fn protect(State(authority): State<String>, request: Request, next: Next) -> Response {
    // Exact bound authority prevents DNS rebinding. Browser origins must match it.
    let host = request
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok());
    let expected_origin = format!("http://{authority}");
    let valid_origin = request
        .headers()
        .get(header::ORIGIN)
        .map_or(request.method() != axum::http::Method::POST, |value| {
            value.to_str().ok() == Some(expected_origin.as_str())
        });
    if host != Some(authority.as_str()) || !valid_origin {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static("default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"));
    response
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ManualConfirmation {
    token: String,
}

// This endpoint only enriches an existing execution in the accounting journal.
// It cannot submit exchange orders or take order parameters.
async fn confirm_manual(
    State(service): State<Service>,
    headers: axum::http::HeaderMap,
    Json(request): Json<ManualConfirmation>,
) -> StatusCode {
    if service.demo || !service.controls.enabled() || !service.controls.authorized(&headers) {
        return StatusCode::FORBIDDEN;
    }
    let Some(episode) = &service.ownership else {
        return StatusCode::SERVICE_UNAVAILABLE;
    };
    let receipt = {
        let Ok(mut store) = service.store.lock() else {
            return StatusCode::SERVICE_UNAVAILABLE;
        };
        let view = store.view(service.now_ms());
        if view["hedge"]["short_ownership"]["review"]["token"].as_str()
            != Some(request.token.as_str())
            || service.controls.view()["cover_available"] != true
        {
            return StatusCode::CONFLICT;
        }
        match episode.confirm_manual(request.token) {
            Ok((sequence, result)) => {
                store.episode_pending(sequence);
                result
            }
            Err(reason) => {
                store.episode_error(reason);
                return StatusCode::SERVICE_UNAVAILABLE;
            }
        }
    };
    match tokio::time::timeout(Duration::from_secs(5), receipt).await {
        Ok(Ok(true)) => StatusCode::NO_CONTENT,
        Ok(Ok(false)) => StatusCode::CONFLICT,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    }
}

async fn charts(
    headers: axum::http::HeaderMap,
    State(service): State<Service>,
    axum::extract::Path((tf, since)): axum::extract::Path<(i64, i64)>,
) -> Result<Response, StatusCode> {
    if !matches!(tf, 1 | 3 | 6 | 15 | 60) || since < 0 {
        return Err(StatusCode::BAD_REQUEST);
    }
    let now = wall_ms().ok_or(StatusCode::SERVICE_UNAVAILABLE)? as i64 / 1000;
    let account = service
        .store
        .lock()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?
        .chart_account();
    let tail = headers.get("x-chart-tail").is_some_and(|v| v == "1");
    let mut feed = if service.demo {
        crate::chart_history::demo_feed(now)
    } else {
        service
            .feed
            .lock()
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?
            .clone()
    };
    tokio::task::spawn_blocking(move || {
        let two_day = json!({
            "perp":crate::chart_stats::two_session_targets(&feed.perp, now),
            "spot":crate::chart_stats::two_session_targets(&feed.spot, now),
        });
        if tail {
            // Keep enough complete periods for rolling acceleration plus a partial bar.
            for rows in [&mut feed.spot, &mut feed.perp] {
                rows.drain(
                    ..rows
                        .len()
                        .saturating_sub(crate::chart_stats::tail_minutes(tf)),
                );
            }
        }
        let mut data = service
            .history
            .chart(&feed, account.as_ref(), tf, since, now, service.demo);
        data["two_day"] = two_day;
        if tail {
            data["tail"] = json!(true);
            if let Some(bars) = data["bars"].as_array_mut() {
                bars.drain(..bars.len().saturating_sub(2));
            }
        }
        if !tail
            && let Some(account) = account.as_ref()
            && !service.demo
        {
            data["executions"] = crate::fill_history::recent(&service.database, account, now)
                .unwrap_or_else(|_| json!({"unavailable":true}));
        }
        service.venues.attach(&mut data);
        data["instance_id"] = json!(service.instance_id);
        data["authenticated"] = json!(account.is_some() || service.demo);
        Json(data).into_response()
    })
    .await
    .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)
}

async fn state(State(service): State<Service>) -> Response {
    let Ok(store) = service.store.lock() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error":"Dashboard state unavailable"})),
        )
            .into_response();
    };
    let mut view = store.view(if service.demo { 0 } else { service.now_ms() });
    if service.demo {
        // The synthetic chart ends at the demo margin balance. Live equity always
        // comes from the authenticated account projection.
        view["summary"]["equity"] = view["summary"]["margin_equity"].clone();
    }
    view["instance_id"] = json!(service.instance_id);
    view["demo"] = json!(service.demo);
    view["mode"] = json!(if service.controls.enabled() {
        "manual_testnet"
    } else {
        "read_only"
    });
    view["orders_enabled"] = json!(service.controls.enabled());
    view["control"] = service.controls.view();
    view["automatic_orders_enabled"] = view["control"]["auto_exits"]["armed"].clone();
    let now = wall_ms().unwrap_or(u64::MAX);
    let mut news = service.news.view(now, false);
    if news.is_object() {
        news["windows"] =
            service
                .history
                .headline_windows(store.chart_account().as_ref(), &news["items"], now);
    }
    view["news"] = news;
    view["advisor"] = service.advisor.view(wall_ms().unwrap_or(u64::MAX));
    let cover_available = view["control"]["cover_available"] == true;
    let control_detail = if cover_available {
        "Manual BTC shorts and 0.01 BTC reduce-only covers are available. Check Auto exits for the current arming state."
            .to_owned()
    } else {
        view["control"]["reason"]
            .as_str()
            .unwrap_or("Manual testnet orders unavailable.")
            .to_owned()
    };
    if service.controls.enabled()
        && let Some(checks) = view["readiness"].as_array_mut()
        && let Some(check) = checks.iter_mut().find(|check| check["id"] == "read_only")
    {
        *check = json!({"id":"manual_testnet","label":"Manual testnet controls","status":if cover_available {"pass"} else {"waiting"},"detail":control_detail});
    }
    if service.demo {
        view["hedge"]["journal_status"] = json!("demo");
    }
    Json(view).into_response()
}

async fn account_worker(
    credentials: Arc<ThalexCredentials>,
    service: Service,
    poll: Duration,
    mut stop: watch::Receiver<bool>,
    episode: Option<EpisodeSink>,
) {
    let mut retry = Duration::from_secs(1);
    let mut read_epoch = 0_u64;
    loop {
        if *stop.borrow() {
            return;
        }
        if let Ok(mut store) = service.store.lock() {
            store.account_status(ConnectionStatus::Connecting, None);
            service.refresh_advisor(&store);
        }
        read_epoch = read_epoch.saturating_add(1);
        let options = WatchOptions {
            duration: Duration::from_secs(3600),
            poll_interval: poll,
            max_updates: 3600,
        };
        let result = tokio::select! {
            _ = stop.wait_for(|value| *value) => return,
            result = thalex_account::watch(&credentials, options, |event| {
                let mut store = service.store.lock().map_err(|_| ThalexPrivateError::Protocol("dashboard state unavailable"))?;
                match event {
                    ThalexWatchEvent::Snapshot(snapshot) => {
                        if let Err(detail) = store.on_snapshot(&snapshot, service.now_ms(), read_epoch) {
                            store.account_status(ConnectionStatus::Error, Some(detail));
                        } else if let Some(episode) = &episode {
                            match episode.snapshot(snapshot) { Ok(sequence) => store.episode_pending(sequence), Err(detail) => store.episode_error(detail) }
                        }
                    }
                    ThalexWatchEvent::Break(_) => {
                        store.account_status(ConnectionStatus::Disconnected, Some("Account connection interrupted; waiting for a fresh full snapshot"));
                        if let Some(episode) = &episode { match episode.gap() { Ok(sequence) => store.episode_pending(sequence), Err(detail) => store.episode_error(detail) } }
                    },
                }
                service.refresh_advisor(&store);
                Ok(())
            }) => result,
        };
        if result.is_err() {
            if let Ok(mut store) = service.store.lock() {
                store.account_status(
                    ConnectionStatus::Error,
                    Some("Account read failed; reconnecting to testnet"),
                );
                service.refresh_advisor(&store);
            }
        } else {
            retry = Duration::from_secs(1);
        }
        tokio::select! {
            _ = stop.wait_for(|value| *value) => return,
            _ = tokio::time::sleep(retry) => {},
        }
        retry = (retry * 2).min(Duration::from_secs(30));
    }
}

async fn activity_worker(
    credentials: Arc<ThalexCredentials>,
    service: Service,
    stop: watch::Receiver<bool>,
    episode: Option<EpisodeSink>,
) {
    let result = thalex_activity::run(credentials, service.origin, stop, |event| {
        let mut store = service.store.lock().map_err(|_| EmitError)?;
        let result = match event {
            ActivityEvent::Connected {
                account,
                receipt_ns,
            } => {
                let _ = receipt_ns;
                if let Some(episode) = &episode {
                    match episode.connected(&account) {
                        Ok(sequence) => store.episode_pending(sequence),
                        Err(detail) => store.episode_error(detail),
                    }
                }
                store.bind_scope(&account).map(|()| {
                    store.advisor_stream_started(activity_wall_ns());
                    store.activity_status(ConnectionStatus::Live, None);
                })
            }
            ActivityEvent::Trade {
                account,
                id,
                row,
                source_ns,
                receipt_ns,
            } => {
                let _ = (id, source_ns, receipt_ns);
                match store.on_portfolio_activity(&account, &row, activity_wall_ns()) {
                    Err(detail) => Err(detail),
                    Ok(()) => {
                        if let Some(episode) = &episode {
                            match episode.trade(&account, &row) {
                                Ok(Some(sequence)) => store.episode_pending(sequence),
                                Ok(None) => {}
                                Err(detail) => store.episode_error(detail),
                            }
                        }
                        match ActivityRow::from_thalex(&row, ActivitySource::Stream) {
                            Some(row) => store.on_activity(&account, row),
                            None => Err("Invalid trade activity; continuity unavailable"),
                        }
                    }
                }
            }
            ActivityEvent::Orders {
                account,
                rows,
                snapshot,
                receipt_ns,
            } => {
                // The stream validates native order frames. Portfolio quantities come
                // exclusively from full account reads, never inferred from orders.
                let _ = receipt_ns;
                store.on_order_activity(&account, &rows, snapshot, activity_wall_ns())
            }
            ActivityEvent::Disconnected {
                account,
                reason,
                receipt_ns,
            } => {
                let _ = receipt_ns;
                if let Some(episode) = &episode {
                    match episode.gap() {
                        Ok(sequence) => store.episode_pending(sequence),
                        Err(detail) => store.episode_error(detail),
                    }
                }
                account
                    .as_ref()
                    .map_or(Ok(()), |account| store.bind_scope(account))
                    .map(|()| store.activity_status(ConnectionStatus::Disconnected, Some(reason)))
            }
            ActivityEvent::Uncertain {
                account,
                reason,
                receipt_ns,
            } => {
                let _ = receipt_ns;
                if let Some(episode) = &episode {
                    match episode.gap() {
                        Ok(sequence) => store.episode_pending(sequence),
                        Err(detail) => store.episode_error(detail),
                    }
                }
                account
                    .as_ref()
                    .map_or(Ok(()), |account| store.bind_scope(account))
                    .map(|()| store.activity_status(ConnectionStatus::Error, Some(reason)))
            }
        };
        if let Err(detail) = result {
            store.activity_status(ConnectionStatus::Error, Some(detail));
        }
        service.refresh_advisor(&store);
        Ok(())
    })
    .await;
    if let Err(error) = result {
        // The worker publishes a precise sanitized reason before returning.
        eprintln!("Activity observer stopped: {error}");
    }
}

fn activity_wall_ns() -> Option<u64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| u64::try_from(elapsed.as_nanos()).ok())
}

fn browser_authority(address: SocketAddr) -> String {
    if address.port() == 80 {
        match address.ip() {
            IpAddr::V4(ip) => ip.to_string(),
            IpAddr::V6(ip) => format!("[{ip}]"),
        }
    } else {
        address.to_string()
    }
}

fn open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let program = "open";
    #[cfg(not(target_os = "macos"))]
    let program = "xdg-open";
    let result = tokio::process::Command::new(program)
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    if result.is_err() {
        eprintln!("Could not open a browser automatically; open {url}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn args(values: &[&str]) -> impl Iterator<Item = OsString> {
        values
            .iter()
            .map(OsString::from)
            .collect::<Vec<_>>()
            .into_iter()
    }

    #[test]
    fn reject_non_loopback_duplicate_and_invalid_options() {
        for values in [
            vec!["--listen", "0.0.0.0:8787"],
            vec!["--listen", "127.0.0.1:0"],
            vec!["--demo", "--demo"],
            vec!["--poll-ms", "999"],
            vec!["--duration", "0"],
            vec!["--unknown"],
        ] {
            assert!(parse(args(&values)).is_err(), "{values:?}");
        }
        assert!(parse(args(&["--help"])).unwrap().is_none());
        let options = parse(args(&["--demo", "--no-open", "--poll-ms", "1000"]))
            .unwrap()
            .unwrap();
        assert!(options.demo && !options.open);
    }

    #[test]
    fn browser_authority_matches_default_port_serialization() {
        assert_eq!(
            browser_authority("127.0.0.1:80".parse().unwrap()),
            "127.0.0.1"
        );
        assert_eq!(browser_authority("[::1]:80".parse().unwrap()), "[::1]");
        assert_eq!(
            browser_authority("127.0.0.1:8787".parse().unwrap()),
            "127.0.0.1:8787"
        );
    }

    #[tokio::test]
    async fn http_serves_demo_and_assets_rejects_cross_origin_and_writes() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let authority = listener.local_addr().unwrap().to_string();
        let service = Service {
            database: PathBuf::new(),
            feed: Default::default(),
            venues: Default::default(),
            history: Default::default(),
            ownership: None,
            store: Arc::new(Mutex::new(DashboardState::demo(0))),
            origin: Instant::now(),
            authority: authority.clone(),
            instance_id: "http-test-instance".into(),
            demo: true,
            controls: Controls::new(None, PathBuf::from("unused")).unwrap(),
            advisor: Advisor::disabled("Synthetic demo; no AI provider requests are sent."),
            news: Default::default(),
        };
        let task =
            tokio::spawn(async move { axum::serve(listener, router(service)).await.unwrap() });
        let client = reqwest::Client::new();
        let url = format!("http://{authority}");
        for path in [
            "/",
            "/app.js",
            "/charts.js",
            "/style.css",
            "/api/live/state",
        ] {
            let response = client.get(format!("{url}{path}")).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
        }
        let body: Value = serde_json::from_str(
            &client
                .get(format!("{url}/api/live/state"))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap(),
        )
        .unwrap();
        let chart: Value = serde_json::from_str(
            &client
                .get(format!("{url}/api/live/charts/6/0"))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(chart["timeframe"], 6);
        assert_eq!(chart["demo"], true);
        assert_eq!(chart["instance_id"], body["instance_id"]);
        assert!(!chart["bars"].as_array().unwrap().is_empty());
        assert_eq!(
            chart["history"].as_array().unwrap().last().unwrap()["equity"],
            body["summary"]["equity"]
        );
        assert_eq!(
            client
                .get(format!("{url}/api/live/charts/2/0"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(body["orders_enabled"], false);
        assert_eq!(body["automatic_orders_enabled"], false);
        assert_eq!(body["control"]["cover_available"], false);
        assert_eq!(body["advisor"]["status"], "disabled");
        assert_eq!(body["advisor"]["chat_available"], false);
        assert_eq!(body["advisor"]["messages"], json!([]));
        assert_eq!(body["demo"], true);
        assert!(
            body["positions"]
                .as_array()
                .is_some_and(|rows| !rows.is_empty())
        );
        for (name, value) in [
            ("host", "attacker.invalid"),
            ("origin", "https://attacker.invalid"),
        ] {
            assert_eq!(
                client
                    .get(format!("{url}/api/live/state"))
                    .header(name, value)
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::FORBIDDEN
            );
        }
        assert_eq!(
            client
                .post(format!("{url}/api/live/state"))
                .header("origin", &url)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::METHOD_NOT_ALLOWED
        );
        assert_eq!(
            client
                .get(format!("{url}/.env"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        let token = body["control"]["token"].as_str().unwrap();
        let id = "12345678-1234-1234-1234-123456789abc";
        for origin in [url.as_str(), "http://attacker.invalid"] {
            let response = client
                .post(format!("{url}/api/live/manual-short"))
                .header("content-type", "application/json")
                .header("origin", origin)
                .header("x-control-token", token)
                .body(json!({"token":"fake-lot"}).to_string())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
        }
        let chat_url = format!("{url}/api/live/advisor/messages");
        let chat = json!({"message":"cover 0.01 BTC", "request_id":id}).to_string();
        for (origin, supplied_token) in [
            (None, Some(token)),
            (Some(url.as_str()), None),
            (Some("http://attacker.invalid"), Some(token)),
            (Some(url.as_str()), Some("wrong")),
        ] {
            let mut request = client
                .post(&chat_url)
                .header("content-type", "application/json")
                .body(chat.clone());
            if let Some(origin) = origin {
                request = request.header("origin", origin);
            }
            if let Some(token) = supplied_token {
                request = request.header("x-control-token", token);
            }
            assert_eq!(
                request.send().await.unwrap().status(),
                StatusCode::FORBIDDEN
            );
        }
        let response = client
            .post(&chat_url)
            .header("content-type", "application/json")
            .header("origin", &url)
            .header("x-control-token", token)
            .body(chat)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let chat_reply: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(chat_reply["status"], "rejected");
        assert!(chat_reply.get("is_order").is_none());
        assert_eq!(
            client
                .get(format!("{chat_url}/{id}"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client
                .get(format!("{chat_url}/{id}"))
                .header("x-control-token", token)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            client
                .post(&chat_url)
                .header("content-type", "application/json")
                .header("origin", &url)
                .header("x-control-token", token)
                .body(" ".repeat(4097))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::PAYLOAD_TOO_LARGE
        );
        let command_url = format!("{url}/api/live/commands");
        let command = json!({"command":"show portfolio", "request_id":id}).to_string();
        for (origin, supplied_token) in [
            (None, Some(token)),
            (Some(url.as_str()), None),
            (Some("http://attacker.invalid"), Some(token)),
            (Some(url.as_str()), Some("wrong-token")),
        ] {
            let mut request = client
                .post(&command_url)
                .header("content-type", "application/json")
                .body(command.clone());
            if let Some(origin) = origin {
                request = request.header("origin", origin);
            }
            if let Some(token) = supplied_token {
                request = request.header("x-control-token", token);
            }
            assert_eq!(
                request.send().await.unwrap().status(),
                StatusCode::FORBIDDEN
            );
        }
        let response = client
            .post(&command_url)
            .header("content-type", "application/json")
            .header("origin", &url)
            .header("x-control-token", token)
            .body(command)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let reply: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(reply["section"], "positions-title");
        assert_eq!(
            client
                .get(format!("{command_url}/{id}"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client
                .get(format!("{command_url}/{id}"))
                .header("x-control-token", token)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        let cover = json!({"command":"cover 0.01 BTC", "request_id":"12345678-1234-1234-1234-123456789abd"}).to_string();
        let response = client
            .post(&command_url)
            .header("content-type", "application/json")
            .header("origin", &url)
            .header("x-control-token", token)
            .body(cover)
            .send()
            .await
            .unwrap();
        let reply: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(reply["status"], "not_sent");
        let response = client
            .post(&command_url)
            .header("content-type", "application/json")
            .header("origin", &url)
            .header("x-control-token", token)
            .body(" ".repeat(1025))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        task.abort();
    }
}
