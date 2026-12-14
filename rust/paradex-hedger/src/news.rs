//! Public Oggregator news. The recorder owns the cursor, never the browser.
use crate::advisor_runtime::wall_ms;
use futures_util::{SinkExt, StreamExt};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::watch,
    time::{sleep, timeout},
};
use tokio_tungstenite::{
    connect_async_with_config,
    tungstenite::{Message, protocol::WebSocketConfig},
};

const ORIGIN: &str = "https://api.oggregator.xyz";
const SOCKET: &str = "wss://api.oggregator.xyz/ws/news";
const LIMIT: usize = 4 * 1024 * 1024;
const FRESH: u64 = 45_000;

#[derive(Clone, Default)]
pub(crate) struct News(Arc<Mutex<Snapshot>>);

#[derive(Default)]
struct Snapshot {
    status: &'static str,
    success: Option<u64>,
    rows: Vec<Value>,
    gaps: u64,
    health: Value,
}

fn recent(now: u64, at: u64, max: u64) -> bool {
    now.checked_sub(at).is_some_and(|age| age <= max)
}

impl News {
    fn status(&self, status: &'static str) {
        if let Ok(mut s) = self.0.lock() {
            s.status = status;
        }
    }

    pub(crate) fn view(&self, now: u64, advisor: bool) -> Value {
        let Ok(s) = self.0.lock() else {
            return Value::Null;
        };
        let status = match s.status {
            "" => "disabled",
            "live" if !s.success.is_some_and(|t| recent(now, t, FRESH)) => "stale",
            other => other,
        };
        if advisor {
            if status != "live" {
                return json!("not_connected");
            }
            let items: Vec<_> = s
                .rows
                .iter()
                .filter(|row| {
                    row["backfill"] == false
                        && ["published_ms", "received_ms", "observed_ms"]
                            .iter()
                            .all(|key| row[key].as_u64().is_some_and(|t| recent(now, t, 300_000)))
                })
                .take(3)
                .collect();
            return json!({"provider":"Oggregator","unverified_headlines":items});
        }
        json!({"status":status,"last_success_ms":s.success,"gaps":s.gaps,"health":s.health,"items":s.rows})
    }

    fn update(&self, db: &Connection, health: &Value, caught_up: bool) -> crate::Result<()> {
        let mut query = db.prepare(
            "SELECT raw, observed FROM events WHERE origin=?1 ORDER BY rowid DESC LIMIT 100",
        )?;
        let mut rows = Vec::new();
        for row in query.query_map([ORIGIN], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, u64>(1)?))
        })? {
            let (raw, observed) = row?;
            let event: Value = serde_json::from_str(&raw)?;
            let obs = &event["observation"];
            if rows.iter().any(|r: &Value| r["id"] == obs["id"]) {
                continue;
            }
            rows.push(json!({"id":obs["id"],"cursor":event["cursor"],"revision":event["revision"],
                "published_ms":obs["timestamp"],"received_ms":event["receivedAt"],"observed_ms":observed,
                "source":clean(&obs["source"],80),"text":clean(&obs["text"],320),
                "classification":obs["classification"],"backfill":event["backfill"]}));
            if rows.len() == 20 {
                break;
            }
        }
        let gaps = db.query_row("SELECT count(*) FROM gaps WHERE origin=?1", [ORIGIN], |r| {
            r.get(0)
        })?;
        let status = if !caught_up {
            "recovering"
        } else if health["ready"] == true
            && health["consecutiveErrors"] == 0
            && health["lastSuccessAgeMs"]
                .as_u64()
                .is_some_and(|n| n <= FRESH)
        {
            "live"
        } else {
            "stale"
        };
        *self.0.lock().map_err(|_| "news state unavailable")? = Snapshot {
            status,
            success: health["lastSuccessAt"].as_u64(),
            rows,
            health: json!({"saturated_polls":health["saturatedPolls"],
                "poll_ms":health["pollIntervalMs"],"errors":health["consecutiveErrors"],
                "unclassified_since":health["unclassifiedSince"]}),
            gaps,
        };
        Ok(())
    }
}

fn clean(value: &Value, max: usize) -> String {
    value
        .as_str()
        .unwrap_or_default()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max)
        .collect()
}

fn init(db: &Connection) -> rusqlite::Result<()> {
    db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS checkpoints(origin TEXT PRIMARY KEY, start TEXT, cursor TEXT, started INTEGER, policy TEXT);
        CREATE TABLE IF NOT EXISTS events(origin TEXT, cursor TEXT, observed INTEGER, raw TEXT, PRIMARY KEY(origin,cursor));
        CREATE TABLE IF NOT EXISTS gaps(origin TEXT, observed INTEGER, previous TEXT, oldest TEXT, latest TEXT);")
}

fn cursor(db: &Connection) -> rusqlite::Result<Option<String>> {
    db.query_row(
        "SELECT cursor FROM checkpoints WHERE origin=?1",
        [ORIGIN],
        |r| r.get(0),
    )
    .optional()
}

fn token(value: &Value) -> crate::Result<&str> {
    value
        .as_str()
        .filter(|s| !s.trim().is_empty() && s.len() <= 256)
        .ok_or_else(|| "invalid news identity".into())
}

fn commit(db: &mut Connection, after: &str, page: &Value, now: u64) -> crate::Result<String> {
    let events = page["events"]
        .as_array()
        .filter(|a| a.len() <= 200)
        .ok_or("invalid news page")?;
    let next = token(&page["nextCursor"])?;
    if !page["hasMore"].is_boolean()
        || (events.is_empty() && (next != after || page["hasMore"] == true))
        || events
            .last()
            .is_some_and(|e| e["cursor"] != next || next == after)
    {
        return Err("inconsistent news page".into());
    }
    let tx = db.transaction()?;
    let mut previous = 0;
    for event in events {
        let id = token(&event["cursor"])?;
        let obs = &event["observation"];
        token(&obs["id"])?;
        let seq = event["sequence"].as_u64().ok_or("invalid sequence")?;
        if seq <= previous
            || event["revision"].as_u64().unwrap_or(0) == 0
            || !event["receivedAt"].is_u64()
            || !event["firstReceivedAt"].is_u64()
            || !event["backfill"].is_boolean()
            || !obs["timestamp"]
                .as_u64()
                .is_some_and(|t| t > 0 && t < 253402300800000)
            || !obs["text"].is_string()
            || !obs["source"].is_string()
            || !obs["url"].is_string()
            || !matches!(
                obs["classification"].as_str(),
                Some("GOOD" | "BAD" | "unclassified")
            )
        {
            return Err("invalid news event".into());
        }
        previous = seq;
        let raw = serde_json::to_string(event)?;
        if tx.execute(
            "INSERT OR IGNORE INTO events VALUES(?1,?2,?3,?4)",
            params![ORIGIN, id, now, raw],
        )? == 0
            && tx.query_row(
                "SELECT raw FROM events WHERE origin=?1 AND cursor=?2",
                [ORIGIN, id],
                |r| r.get::<_, String>(0),
            )? != raw
        {
            return Err("conflicting news event".into());
        }
    }
    if tx.execute(
        "UPDATE checkpoints SET cursor=?1 WHERE origin=?2 AND cursor=?3",
        [next, ORIGIN, after],
    )? != 1
    {
        return Err("news checkpoint changed".into());
    }
    tx.commit()?;
    Ok(next.to_owned())
}

fn gap(db: &mut Connection, after: &str, error: &Value) -> crate::Result<()> {
    let oldest = error["oldestCursor"].as_str();
    let boundary = oldest.or_else(|| error["latestCursor"].as_str());
    let tx = db.transaction()?;
    tx.execute(
        "INSERT INTO gaps VALUES(?1,?2,?3,?4,?5)",
        params![
            ORIGIN,
            wall_ms(),
            after,
            oldest,
            error["latestCursor"].as_str()
        ],
    )?;
    if let Some(start) = boundary.filter(|s| !s.is_empty() && *s != after) {
        tx.execute(
            "UPDATE checkpoints SET cursor=?1 WHERE origin=?2 AND cursor=?3",
            [start, ORIGIN, after],
        )?;
    }
    tx.commit()?;
    Err("news gap".into())
}

async fn get(client: &reqwest::Client, url: reqwest::Url) -> crate::Result<Value> {
    let mut response = client.get(url).send().await?;
    if response.status() != 409 {
        response.error_for_status_ref()?;
    }
    let mut buf = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if buf.len() + chunk.len() > LIMIT {
            return Err("oversize news response".into());
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(serde_json::from_slice(&buf)?)
}

fn url(path: &str, after: &str) -> crate::Result<reqwest::Url> {
    let mut url = reqwest::Url::parse(path)?;
    url.query_pairs_mut()
        .append_pair("after", after)
        .append_pair("limit", "200");
    Ok(url)
}

async fn session(db: &mut Connection, client: &reqwest::Client, news: &News) -> crate::Result<()> {
    news.status("recovering");
    let status = get(client, format!("{ORIGIN}/api/bot/status").parse()?).await?;
    let feed = &status["news"];
    if feed["health"]["ready"] != true {
        return Err("news unavailable".into());
    }
    let mut after = match cursor(db)? {
        Some(saved) => saved,
        None => {
            let tail = token(&feed["cursor"])?;
            db.execute(
                "INSERT INTO checkpoints VALUES(?1,?2,?2,?3,'live_only')",
                params![ORIGIN, tail, wall_ms()],
            )?;
            tail.to_owned()
        }
    };
    loop {
        let page = get(client, url(&format!("{ORIGIN}/api/news/events"), &after)?).await?;
        if page["error"] == "news_resync_required" {
            return gap(db, &after, &page);
        }
        after = commit(db, &after, &page, wall_ms().ok_or("clock")?)?;
        if page["hasMore"] == false {
            break;
        }
    }
    let config = WebSocketConfig::default()
        .max_message_size(Some(LIMIT))
        .max_frame_size(Some(LIMIT));
    let (mut ws, _) = timeout(
        Duration::from_secs(10),
        connect_async_with_config(url(SOCKET, &after)?.as_str(), Some(config), true),
    )
    .await??;
    loop {
        let frame = timeout(Duration::from_secs(40), ws.next())
            .await?
            .ok_or("news disconnected")??;
        match frame {
            Message::Ping(payload) => ws.send(Message::Pong(payload)).await?,
            Message::Pong(_) => (),
            Message::Text(text) => {
                let msg: Value = serde_json::from_str(&text)?;
                match msg["type"].as_str() {
                    Some("events") => {
                        let page = &msg["page"];
                        after = commit(db, &after, page, wall_ms().ok_or("clock")?)?;
                        news.update(db, &page["health"], page["hasMore"] == false)?;
                    }
                    Some("heartbeat" | "subscribed") => {
                        news.update(db, &msg["health"], msg["cursor"] == after)?;
                    }
                    Some("error") if msg["code"] == "news_resync_required" => {
                        return gap(db, &after, &msg);
                    }
                    _ => return Err("unknown news frame".into()),
                }
            }
            _ => return Err("news disconnected".into()),
        }
    }
}

// SQLite commits and news traffic run off the single-threaded account loop.
pub(crate) fn start(
    path: PathBuf,
    news: News,
    mut stop: watch::Receiver<bool>,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("oggregator".into())
        .spawn(move || {
            let run = || -> crate::Result<()> {
                let mut db = Connection::open(path)?;
                init(&db)?;
                let _ = rustls::crypto::ring::default_provider().install_default();
                let client = reqwest::Client::builder()
                    .timeout(Duration::from_secs(12))
                    .redirect(reqwest::redirect::Policy::none())
                    .build()?;
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                news.update(&db, &Value::Null, false)?;
                runtime.block_on(async {
                    let mut delay = 1;
                    loop {
                        let started = std::time::Instant::now();
                        tokio::select! {
                            _ = stop.wait_for(|v| *v) => break,
                            result = session(&mut db, &client, &news) => {
                                let storage = result.err().is_some_and(|e| e.is::<rusqlite::Error>());
                                news.status(if storage { "storage unavailable" } else { "disconnected" });
                            }
                        }
                        if started.elapsed().as_secs() > 60 {
                            delay = 1;
                        }
                        let backoff = Duration::from_millis(delay * 1000 + wall_ms().unwrap_or(0) % 1000);
                        tokio::select! {
                            _ = stop.wait_for(|v| *v) => break,
                            _ = sleep(backoff) => ()
                        }
                        delay = (delay * 2).min(60);
                    }
                });
                Ok(())
            };
            if run().is_err() {
                news.status("storage unavailable");
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db() -> Connection {
        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();
        db.execute(
            "INSERT INTO checkpoints VALUES(?1,'start','start',0,'live_only')",
            [ORIGIN],
        )
        .unwrap();
        db
    }

    fn event(n: u64) -> Value {
        json!({"cursor":format!("c{n}"),"sequence":n,"revision":n,"backfill":false,
            "receivedAt":1001,"firstReceivedAt":1001,
            "observation":{"id":"headline","source":"Wire","text":format!("Report {n}"),
                "timestamp":1000,"classification":"unclassified","url":"https://example.org"}})
    }

    #[test]
    fn commits_revisions_together_but_displays_latest_only() {
        let mut db = db();
        let page = json!({"events":[event(1),event(2)],"nextCursor":"c2","hasMore":false});
        assert_eq!(commit(&mut db, "start", &page, 1100).unwrap(), "c2");
        assert!(commit(&mut db, "start", &page, 1200).is_err());
        assert_eq!(
            db.query_row("SELECT COUNT(*) FROM events", [], |r| r.get::<_, u64>(0))
                .unwrap(),
            2
        );
        let news = News::default();
        news.update(
            &db,
            &json!({"ready":true,"lastSuccessAgeMs":2,"lastSuccessAt":1100,"consecutiveErrors":0}),
            true,
        )
        .unwrap();
        let view = news.view(1200, false);
        assert_eq!(view["items"].as_array().unwrap().len(), 1);
        assert_eq!(view["items"][0]["revision"], 2);
        assert_eq!(
            news.view(1200, true)["unverified_headlines"][0]["text"],
            "Report 2"
        );
        assert_eq!(news.view(50000, true), "not_connected");
        assert_eq!(news.view(50000, false)["status"], "stale");
        news.status("disconnected");
        assert_eq!(news.view(1200, true), "not_connected");
    }

    #[test]
    fn invalid_page_rolls_back_and_gap_records_boundary() {
        let mut db = db();
        let mut bad = event(2);
        bad["observation"]["classification"] = json!("bullish");
        let page = json!({"events":[event(1),bad],"nextCursor":"c2","hasMore":false});
        assert!(commit(&mut db, "start", &page, 1100).is_err());
        assert_eq!(cursor(&db).unwrap().unwrap(), "start");
        assert_eq!(
            db.query_row("SELECT COUNT(*) FROM events", [], |r| r.get::<_, u64>(0))
                .unwrap(),
            0
        );
        assert!(
            gap(
                &mut db,
                "start",
                &json!({"oldestCursor":"recover","latestCursor":"end"})
            )
            .is_err()
        );
        assert_eq!(cursor(&db).unwrap().unwrap(), "recover");
        assert_eq!(
            db.query_row("SELECT previous FROM gaps", [], |r| r.get::<_, String>(0))
                .unwrap(),
            "start"
        );
    }

    #[test]
    fn backfill_and_old_publications_never_reach_advisor() {
        let mut db = db();
        let mut past = event(1);
        past["backfill"] = json!(true);
        let page = json!({"events":[past],"nextCursor":"c1","hasMore":false});
        commit(&mut db, "start", &page, 1100).unwrap();
        let news = News::default();
        for time in [1200, 500000] {
            if time == 500000 {
                commit(
                    &mut db,
                    "c1",
                    &json!({"events":[event(2)],"nextCursor":"c2","hasMore":false}),
                    time,
                )
                .unwrap();
            }
            news.update(&db,&json!({"ready":true,"lastSuccessAgeMs":1,"lastSuccessAt":time,"consecutiveErrors":0}),true).unwrap();
            assert_eq!(news.view(time, true)["unverified_headlines"], json!([]));
        }
    }
}
