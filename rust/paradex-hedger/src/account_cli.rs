//! Read-only private-account capture and shared fill-ledger replay.

use crate::account_profit::{AccountLedgerRow, AccountProfit};
use crate::thalex_account::{
    self, ThalexCredentials, ThalexPrivateError, ThalexWatchEvent, WatchOptions,
};
use crate::thalex_profit::ThalexProfit;
use crate::{Result, read_input, write_private_output};
use hedger_core::hedge_profit::ProfitConfig;
use hedger_core::portfolio::Portfolio;
use hedger_core::profit_exit_risk::ExitRiskLimits;
use serde::de::DeserializeOwned;
use serde_json::json;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::time::Duration;

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let command = args.next().ok_or("account command required")?;
    let options = parse_options(args)?;
    if command == "account-profit-replay" {
        return replay(options);
    }
    let allowed = [
        "--venue",
        "--env-file",
        "--output",
        "--seconds",
        "--poll-ms",
        "--max-updates",
        "--profit-config",
        "--risk-limits",
    ];
    if options.keys().any(|flag| !allowed.contains(&flag.as_str())) {
        return Err("unsupported account option".into());
    }
    if options.get("--venue").and_then(|value| value.to_str()) != Some("thalex-testnet") {
        return Err("private account adapter currently supports --venue thalex-testnet".into());
    }
    let env_file = options.get("--env-file").map(PathBuf::from);
    if command == "account-credentials" {
        if options
            .keys()
            .any(|flag| !["--venue", "--env-file"].contains(&flag.as_str()))
        {
            return Err("account-credentials accepts only --venue and --env-file".into());
        }
        serde_json::to_writer(
            std::io::stdout().lock(),
            &thalex_account::credential_presence(env_file.as_deref())?,
        )?;
        println!();
        return Ok(());
    }
    let output = PathBuf::from(options.get("--output").ok_or("--output is required")?);
    let credentials = ThalexCredentials::load(env_file.as_deref())?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    if command == "account-snapshot" {
        if options
            .keys()
            .any(|flag| !["--venue", "--env-file", "--output"].contains(&flag.as_str()))
        {
            return Err("unsupported account-snapshot option".into());
        }
        let snapshot = runtime.block_on(thalex_account::snapshot(&credentials))?;
        thalex_account::write_private_snapshot(&output, &snapshot)?;
        println!("read-only testnet account snapshot saved");
        return Ok(());
    }
    if command != "account-watch" {
        return Err("unknown account command".into());
    }
    let seconds = number(&options, "--seconds", None)?;
    let poll_ms = number(&options, "--poll-ms", Some(1_000))?;
    let max_updates = number(&options, "--max-updates", Some(3_600))?;
    let limits = options
        .get("--risk-limits")
        .map(read_settings)
        .transpose()?;
    let mut profit = match options.get("--profit-config") {
        Some(config) => Some(ThalexProfit::new(read_settings(config)?, limits)?),
        None if limits.is_some() => return Err("--risk-limits requires --profit-config".into()),
        None => None,
    };
    let mut portfolio = Portfolio::default();
    let mut report_bytes = 0_usize;
    let snapshots = thalex_account::write_private_output(&output, |writer| {
        runtime.block_on(thalex_account::watch(
            &credentials,
            WatchOptions {
                duration: Duration::from_secs(seconds),
                poll_interval: Duration::from_millis(poll_ms),
                max_updates: usize::try_from(max_updates)
                    .map_err(|_| ThalexPrivateError::WatchOptions)?,
            },
            |event| {
                let observation = event.observation().clone();
                portfolio
                    .apply(observation.clone())
                    .map_err(|_| ThalexPrivateError::Protocol("account reconciliation"))?;
                let now_ns = match &event {
                    ThalexWatchEvent::Snapshot(snapshot) => snapshot.completed_received_ns,
                    ThalexWatchEvent::Break(_) => observation.provenance.received_ns,
                };
                let view = portfolio.account(&observation.account, now_ns, 15_000_000_000);
                let profit_report = match (&mut profit, &event) {
                    (Some(profit), ThalexWatchEvent::Snapshot(snapshot)) => {
                        Some(profit.observe(snapshot).map_err(|_| {
                            ThalexPrivateError::Protocol("profit shadow normalization")
                        })?)
                    }
                    _ => None,
                };
                let row = match &event {
                    ThalexWatchEvent::Snapshot(snapshot) => json!({
                        "schema_version": 1,
                        "mode": "read_only",
                        "kind": "snapshot",
                        "snapshot": snapshot,
                        "account": view,
                        "btc_greeks": view.as_ref().map(|view| view.greeks("BTC")),
                        "btc_cash_greeks": view.as_ref().and_then(|view| {
                            let index = snapshot.perp_ticker.as_ref()?.value["index"].as_f64().filter(|index| index.is_finite() && *index > 0.0)?;
                            let greeks = view.greeks("BTC");
                            Some(json!({
                                "index": index,
                                "cash_delta_quote":greeks.delta.map(|delta| delta * index),
                                "cash_gamma_quote_per_1pct_move":greeks.gamma.map(|gamma| gamma * index * index * 0.01),
                                "vega_quote_per_vol_point":greeks.vega,
                                "theta_quote_per_day":greeks.theta,
                                "gamma":greeks.gamma,
                                "greek_evidence":"see_snapshot_option_greek_evidence",
                            }))
                        }),
                        "fill_history_is_realtime": false,
                        "profit_shadow": profit_report,
                        "orders_enabled": false,
                    }),
                    ThalexWatchEvent::Break(_) => json!({
                        "schema_version": 1,
                        "mode": "read_only",
                        "kind": "break",
                        "observation": observation,
                        "account": view,
                        "orders_enabled": false,
                    }),
                };
                let bytes = serde_json::to_vec(&row).map_err(|_| ThalexPrivateError::Serialize)?;
                report_bytes = report_bytes
                    .checked_add(bytes.len() + 1)
                    .filter(|bytes| *bytes <= 128 * 1024 * 1024)
                    .ok_or(ThalexPrivateError::Protocol("account report size limit"))?;
                writer.write_all(&bytes)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
                writer.get_ref().sync_all()?;
                Ok(())
            },
        ))
    })?;
    println!("saved {snapshots} read-only testnet account snapshots");
    Ok(())
}

fn parse_options(args: impl Iterator<Item = OsString>) -> Result<BTreeMap<String, OsString>> {
    let mut args = args.peekable();
    let mut options = BTreeMap::new();
    while let Some(flag) = args.next() {
        let flag = flag
            .to_str()
            .filter(|flag| flag.starts_with("--"))
            .ok_or("expected account option")?;
        let value = args.next().ok_or("account option requires a value")?;
        if options.insert(flag.to_owned(), value).is_some() {
            return Err("duplicate account option".into());
        }
    }
    Ok(options)
}

fn number(options: &BTreeMap<String, OsString>, flag: &str, default: Option<u64>) -> Result<u64> {
    options
        .get(flag)
        .map(|value| {
            value
                .to_str()
                .and_then(|value| value.parse::<u64>().ok())
                .filter(|value| *value > 0)
                .ok_or("account timing/count must be a positive integer".into())
        })
        .unwrap_or_else(|| default.ok_or_else(|| format!("{flag} is required").into()))
}

fn read_settings<T: DeserializeOwned>(path: &OsString) -> Result<T> {
    let path = PathBuf::from(path);
    if !path.metadata()?.is_file() {
        return Err("account settings require a regular file".into());
    }
    let bytes = read_input(&path)?;
    serde_json::from_slice(&bytes).map_err(|_| "invalid account replay configuration JSON".into())
}

fn replay(options: BTreeMap<String, OsString>) -> Result<()> {
    if options.keys().any(|flag| {
        !["--profit-config", "--risk-limits", "--input", "--output"].contains(&flag.as_str())
    }) {
        return Err("unsupported account-profit-replay option".into());
    }
    let config: ProfitConfig = read_settings(
        options
            .get("--profit-config")
            .ok_or("--profit-config is required")?,
    )?;
    let limits: Option<ExitRiskLimits> = options
        .get("--risk-limits")
        .map(read_settings)
        .transpose()?;
    let input = PathBuf::from(options.get("--input").ok_or("--input is required")?);
    if !input.metadata()?.is_file() {
        return Err("account replay requires a regular input file".into());
    }
    let file = File::open(input)?;
    if file.metadata()?.len() > 64 * 1024 * 1024 {
        return Err("account replay input exceeds 64 MiB".into());
    }
    let pipeline = AccountProfit::new(config, limits)?;
    let output = PathBuf::from(options.get("--output").ok_or("--output is required")?);
    write_private_output(&output, |writer| {
        replay_rows(BufReader::new(file), pipeline, writer)
    })
}

fn replay_rows(
    mut reader: impl BufRead,
    mut pipeline: AccountProfit,
    writer: &mut impl Write,
) -> Result<()> {
    let mut line = Vec::new();
    let mut bytes = 0_u64;
    let mut count = 0_u64;
    loop {
        line.clear();
        let size = reader
            .by_ref()
            .take(2 * 1024 * 1024 + 1)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            break;
        }
        bytes += size as u64;
        count += 1;
        if size > 2 * 1024 * 1024 || bytes > 64 * 1024 * 1024 || count > 200_000 {
            return Err("account replay input limit exceeded".into());
        }
        let row: AccountLedgerRow =
            serde_json::from_slice(&line).map_err(|_| "invalid account/fill replay observation")?;
        serde_json::to_writer(&mut *writer, &pipeline.observe(&row)?)?;
        writer.write_all(b"\n")?;
    }
    if count == 0 {
        return Err("account replay requires at least one row".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_and_missing_option_values_are_rejected() {
        assert!(
            parse_options(
                ["--venue", "thalex-testnet", "--venue", "other"]
                    .into_iter()
                    .map(OsString::from)
            )
            .is_err()
        );
        assert!(parse_options([OsString::from("--output")].into_iter()).is_err());
    }
}
