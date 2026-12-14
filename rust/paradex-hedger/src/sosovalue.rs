//! Read-only US spot ETF aggregates. Only dated numeric observations reach the model.
use chrono::{DateTime, NaiveDate};
use reqwest::{Client, header::HeaderValue, redirect::Policy};
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Duration};
use tokio::sync::watch;
use zeroize::Zeroizing;

const URL: &str = "https://openapi.sosovalue.com/openapi/v1/etfs/summary-history";
const REFRESH: Duration = Duration::from_secs(1800);
const MAX_BYTES: usize = 32768;

pub(crate) struct Feed(watch::Receiver<Option<(u64, Value)>>);

impl Feed {
    pub(crate) fn start(key: Zeroizing<String>) -> Option<Self> {
        let mut header = HeaderValue::from_str(key.trim()).ok()?;
        header.set_sensitive(true);
        let client = Client::builder()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(8))
            .build()
            .ok()?;
        let (tx, rx) = watch::channel(None);
        tokio::spawn(async move {
            loop {
                let mut flows = json!({});
                for symbol in ["BTC", "ETH"] {
                    let result = tokio::select! {
                        _ = tx.closed() => return,
                        result = fetch(&client, &header, symbol) => result,
                    };
                    if let Some(rows) = result {
                        flows[symbol] = rows;
                    } else {
                        eprintln!("SoSoValue {symbol} ETF data unavailable");
                    }
                }
                tx.send_replace(crate::advisor_runtime::wall_ms().map(|now| (now, flows)));
                tokio::select! {
                    _ = tx.closed() => return,
                    _ = tokio::time::sleep(REFRESH) => {}
                }
            }
        });
        Some(Self(rx))
    }

    pub(crate) fn snapshot(&self, now: u64) -> Option<Value> {
        let cached = self.0.borrow();
        let (at, flows) = cached.as_ref()?;
        (now.checked_sub(*at)? < 3_600_000 && !flows.as_object()?.is_empty()).then(|| flows.clone())
    }
}

async fn fetch(client: &Client, key: &HeaderValue, symbol: &str) -> Option<Value> {
    let mut response = client
        .get(URL)
        .query(&[("symbol", symbol), ("country_code", "US"), ("limit", "5")])
        .header("x-soso-api-key", key.clone())
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if body.len() + chunk.len() > MAX_BYTES {
            return None;
        }
        body.extend_from_slice(&chunk);
    }
    let now = i64::try_from(crate::advisor_runtime::wall_ms()?).ok()?;
    history(
        &serde_json::from_slice(&body).ok()?,
        DateTime::from_timestamp_millis(now)?.date_naive(),
    )
}

fn history(payload: &Value, today: NaiveDate) -> Option<Value> {
    if payload["code"] != 0 {
        return None;
    }
    let mut days = BTreeMap::new();
    for row in payload["data"].as_array()? {
        let date = row["date"].as_str()?.parse::<NaiveDate>().ok()?;
        let Some(flow) = row["total_net_inflow"].as_f64().filter(|v| v.is_finite()) else {
            continue;
        };
        if (0..=10).contains(&(today - date).num_days()) {
            days.insert(date, flow);
        }
    }
    // Allow weekends and long weekends, but suppress a stalled series.
    if (today - *days.last_key_value()?.0).num_days() > 4 {
        return None;
    }
    Some(Value::Array(
        days.into_iter()
            .rev()
            .take(5)
            .map(|(date, flow)| json!({"date":date.to_string(),"net_inflow_usd":flow}))
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_only_recent_numeric_flows_in_reverse_date_order() {
        let today = NaiveDate::from_ymd_opt(2026, 12, 13).unwrap();
        let mut payload = json!({"code":0,"data":[
            {"date":"2026-12-10","total_net_inflow":-2.5,"text":"ignored"},
            {"date":"2026-12-11","total_net_inflow":0},
            {"date":"2026-12-12","total_net_inflow":null},
            {"date":"2026-12-14","total_net_inflow":5}
        ]});
        assert_eq!(
            history(&payload, today),
            Some(json!([
                {"date":"2026-12-11","net_inflow_usd":0.0},
                {"date":"2026-12-10","net_inflow_usd":-2.5}
            ]))
        );
        assert!(history(&payload, today + chrono::Days::new(6)).is_none());
        payload["code"] = json!(401);
        assert!(history(&payload, today).is_none());
    }

    #[test]
    fn cache_expires_and_rejects_clock_rollback() {
        let (_, rx) = watch::channel(Some((100, json!({"BTC":[]}))));
        let feed = Feed(rx);
        assert!(feed.snapshot(100).is_some());
        assert!(feed.snapshot(99).is_none());
        assert!(feed.snapshot(3_600_100).is_none());
    }
}
