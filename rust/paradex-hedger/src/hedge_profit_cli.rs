//! Bounded offline review of the short-hedge profit observer; never submits orders.

use crate::{Result, write_private_output};
use hedger_core::hedge_profit::{ProfitConfig, ProfitError, ProfitObservation, ProfitTracker};
use serde::Deserialize;
use serde_json::json;
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

const MAX_INPUT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_LINE_BYTES: u64 = 128 * 1024;
const MAX_ROWS: u64 = 200_000;
const MAX_CONFIG_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationRow {
    now_ns: u64,
    observation: ProfitObservation,
}

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let mut config = None;
    let mut input = None;
    let mut output = None;
    while let Some(flag) = args.next() {
        let slot = match flag.to_str() {
            Some("--config") => &mut config,
            Some("--input") => &mut input,
            Some("--output") => &mut output,
            _ => return Err("profit-replay accepts only --config, --input and --output".into()),
        };
        if slot.is_some() {
            return Err("duplicate profit-replay option".into());
        }
        *slot = Some(PathBuf::from(
            args.next().ok_or("profit-replay option requires a value")?,
        ));
    }
    let config = config.ok_or("profit-replay requires --config")?;
    let input = input.ok_or("profit-replay requires --input")?;
    let output = output.ok_or("profit-replay requires --output")?;
    let mut config_bytes = Vec::new();
    open_regular(&config)?
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut config_bytes)?;
    if config_bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err("profit-replay configuration exceeds 2 MiB".into());
    }
    let settings = parse_config(&config_bytes)?;
    let tracker = ProfitTracker::new(settings)?;
    let file = open_regular(&input)?;
    if file.metadata()?.len() > MAX_INPUT_BYTES {
        return Err("profit-replay input exceeds 64 MiB".into());
    }
    write_private_output(&output, |writer| {
        replay(BufReader::new(file), tracker, writer)
    })
}

fn open_regular(path: &Path) -> Result<File> {
    if !path.metadata()?.is_file() {
        return Err("profit-replay inputs must be regular files".into());
    }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err("profit-replay inputs must be regular files".into());
    }
    Ok(file)
}

fn parse_config(bytes: &[u8]) -> Result<ProfitConfig> {
    serde_json::from_slice(bytes).map_err(|_| "invalid profit-replay configuration JSON".into())
}

fn replay(
    mut reader: impl BufRead,
    mut tracker: ProfitTracker,
    writer: &mut impl Write,
) -> Result<()> {
    let mut line = Vec::new();
    let mut bytes = 0_u64;
    let mut sequence = 0_u64;
    loop {
        line.clear();
        let size = reader
            .by_ref()
            .take(MAX_LINE_BYTES + 1)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            break;
        }
        bytes += size as u64;
        sequence += 1;
        if size as u64 > MAX_LINE_BYTES || bytes > MAX_INPUT_BYTES || sequence > MAX_ROWS {
            return Err("profit-replay input limit exceeded".into());
        }
        let row: ObservationRow = serde_json::from_slice(&line)
            .map_err(|_| format!("invalid profit observation at row {sequence}"))?;
        let (update, error) = match tracker.observe(&row.observation, row.now_ns) {
            Ok(update) => (Some(update), None),
            Err(error @ (ProfitError::InvalidConfig | ProfitError::ScopeMismatch)) => {
                return Err(error.into());
            }
            Err(error) => (None, Some(error.to_string())),
        };
        let target_quote = update
            .as_ref()
            .and_then(|update| update.active.as_ref())
            .and_then(|episode| episode.target_quote());
        serde_json::to_writer(
            &mut *writer,
            &json!({
                "schema_version": 1,
                "mode": "shadow_only",
                "sequence": sequence,
                "now_ns": row.now_ns,
                "observation": row.observation,
                "update": update,
                "target_quote": target_quote,
                "error": error,
            }),
        )?;
        writer.write_all(b"\n")?;
    }
    if sequence == 0 {
        return Err("profit-replay requires at least one observation".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn tracker() -> ProfitTracker {
        let config: ProfitConfig =
            serde_json::from_str(include_str!("../../fixtures/profit-assist/v1/config.json"))
                .unwrap();
        ProfitTracker::new(config).unwrap()
    }

    #[test]
    fn rejects_empty_and_malformed_input() {
        assert!(replay(Cursor::new(b""), tracker(), &mut Vec::new()).is_err());
        assert!(replay(Cursor::new(b"{}\n"), tracker(), &mut Vec::new()).is_err());
    }

    #[test]
    fn rejects_oversized_observation_line() {
        let bytes = vec![b' '; MAX_LINE_BYTES as usize + 1];
        assert!(replay(Cursor::new(bytes), tracker(), &mut Vec::new()).is_err());
    }

    #[test]
    fn malformed_configuration_does_not_expose_supplied_values() {
        let secret = "private-value-must-not-appear";
        let mut config: serde_json::Value =
            serde_json::from_str(include_str!("../../fixtures/profit-assist/v1/config.json"))
                .unwrap();
        config["clip_base"] = json!(secret);
        let error = parse_config(&serde_json::to_vec(&config).unwrap()).unwrap_err();
        assert!(!error.to_string().contains(secret));
    }

    #[test]
    fn rejects_non_regular_input() {
        assert!(open_regular(&std::env::temp_dir()).is_err());
    }

    #[test]
    fn synthetic_episodes_propose_once_then_reset_after_confirmed_flat() {
        let mut output = Vec::new();
        replay(
            Cursor::new(include_bytes!(
                "../../fixtures/profit-assist/v1/observations.ndjson"
            )),
            tracker(),
            &mut output,
        )
        .unwrap();
        let rows: Vec<serde_json::Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let proposals: Vec<_> = rows
            .iter()
            .filter(|row| !row["update"]["proposal"].is_null())
            .map(|row| row["sequence"].as_u64().unwrap())
            .collect();
        assert_eq!(proposals, [5, 11]);
        assert!(rows[0]["target_quote"].is_null());
        assert_eq!(rows[1]["target_quote"], 45_000_000);
        assert_eq!(rows[4]["update"]["proposal"]["quantity_base"], 10_000_000);
        assert_eq!(rows[4]["update"]["proposal"]["reduce_only"], true);
        assert_eq!(rows[4]["update"]["proposal"]["target_quote"], 45_000_000);
        assert_eq!(rows[6]["observation"]["pnl"]["realized_quote"], 4_600_000);
        assert_eq!(
            rows[6]["observation"]["pnl"]["unrealized_quote"],
            41_400_000
        );
        assert_eq!(rows[6]["observation"]["position_base"], -90_000_000);
        assert!(!rows[8]["update"]["archived"].is_null());
        assert!(rows.iter().all(|row| row["mode"] == "shadow_only"));
    }

    #[test]
    fn reports_source_gap_then_recovers_from_a_verified_flat_baseline() {
        let mut rows: Vec<serde_json::Value> =
            include_str!("../../fixtures/profit-assist/v1/observations.ndjson")
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
        for row in &mut rows[2..] {
            let value = row["observation"]["provenance"]["sequence"]
                .as_u64()
                .unwrap();
            row["observation"]["provenance"]["sequence"] = json!(value + 1);
        }
        let input = rows
            .iter()
            .map(|row| format!("{row}\n"))
            .collect::<String>();
        let mut output = Vec::new();
        replay(Cursor::new(input), tracker(), &mut output).unwrap();
        let report: Vec<serde_json::Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(report[2]["error"].as_str().unwrap().contains("continuity"));
        assert!(report[4]["update"]["proposal"].is_null());
        assert_eq!(report[10]["update"]["proposal"]["target_quote"], 10_000_000);
    }

    #[cfg(unix)]
    #[test]
    fn private_output_is_atomic_owner_only_and_never_overwrites() {
        use std::os::unix::fs::PermissionsExt;
        let directory = std::env::temp_dir().join(format!("hedge-profit-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let output = directory.join("report.ndjson");
        let failed = directory.join("failed.ndjson");
        let result = write_private_output(&failed, |writer| {
            writer.write_all(b"partial account report")?;
            Err("synthetic failure".into())
        });
        assert!(result.is_err());
        assert!(!failed.exists());
        write_private_output(&output, |writer| {
            writer.write_all(b"complete\n")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            std::fs::metadata(&output).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(write_private_output(&output, |_| Ok(())).is_err());
        assert_eq!(std::fs::read(&output).unwrap(), b"complete\n");
        std::fs::remove_dir_all(directory).unwrap();
    }
}
