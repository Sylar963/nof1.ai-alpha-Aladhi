//! Adapts the one-shot testnet cover and its private receipt for the control UI.

use serde::Serialize;
use std::path::Path;

/// The execution result shown in the browser without private receipt contents.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ExecutionReply {
    pub(crate) status: String,
    pub(crate) message: String,
}

impl ExecutionReply {
    fn new(status: &str, message: impl Into<String>) -> Self {
        Self {
            status: status.to_owned(),
            message: message.into(),
        }
    }
}

/// Accepts UUIDs in compact or standard hyphenated hexadecimal form.
pub(crate) fn valid_request_id(id: &str) -> bool {
    match id.len() {
        32 => id.bytes().all(|byte| byte.is_ascii_hexdigit()),
        36 => id.bytes().enumerate().all(|(index, byte)| match index {
            8 | 13 | 18 | 23 => byte == b'-',
            _ => byte.is_ascii_hexdigit(),
        }),
        _ => false,
    }
}

/// Runs the cover on a blocking worker. An existing receipt always prevents submission.
#[cfg(unix)]
pub(crate) fn execute(
    credentials: &crate::thalex_account::ThalexCredentials,
    receipts_dir: &Path,
    request_id: &str,
) -> ExecutionReply {
    unix::execute_with(receipts_dir, request_id, |receipt| {
        crate::testnet_cover::run_with_credentials(credentials, receipt)
    })
}

#[cfg(not(unix))]
pub(crate) fn execute(
    _credentials: &crate::thalex_account::ThalexCredentials,
    _receipts_dir: &Path,
    _request_id: &str,
) -> ExecutionReply {
    ExecutionReply::new(
        "failed",
        "The testnet cover requires private receipt storage.",
    )
}

#[cfg(unix)]
mod unix {
    use super::{ExecutionReply, valid_request_id};
    use crate::binance_public::parse_checked_json;
    use crate::thalex_profit::atoms;
    use crate::thalex_public::MARKET;
    use serde_json::Value;
    use std::fs::{self, DirBuilder, File, Metadata};
    use std::io::{self, Read};
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    use std::path::Path;

    const MAX_RECEIPT_BYTES: u64 = 256 * 1024;
    const COVER_BASE_NANOS: i64 = 10_000_000;
    const NO_SHORT: &str =
        "testnet cover requires an existing BTC perpetual short of at least 0.01 BTC";

    pub(super) fn execute_with(
        receipts_dir: &Path,
        request_id: &str,
        run: impl FnOnce(&Path) -> crate::Result<()>,
    ) -> ExecutionReply {
        if !valid_request_id(request_id) {
            return ExecutionReply::new("failed", "Invalid request ID.");
        }
        if ensure_receipts_directory(receipts_dir).is_err() {
            return unknown();
        }
        let id = request_id.replace('-', "").to_ascii_lowercase();
        let receipt = receipts_dir.join(format!("cover-{id}.ndjson"));
        match read_existing_receipt(&receipt) {
            Ok(None) => (),
            Ok(Some(reply)) => return reply,
            Err(_) => return unknown(),
        }

        let result = run(&receipt);
        // The executor publishes intent atomically before the insert. Any existing or
        // unreadable receipt takes precedence over errors returned by the executor.
        match read_existing_receipt(&receipt) {
            Ok(Some(reply)) => reply,
            Ok(None) => match result {
                Err(error) if error.to_string() == NO_SHORT => ExecutionReply::new(
                    "not_sent",
                    "No order sent. This cover requires a BTC perpetual short of at least 0.01 BTC.",
                ),
                Err(_) => ExecutionReply::new(
                    "failed",
                    "No order sent. The testnet cover could not complete its preflight checks.",
                ),
                Ok(()) => unknown(),
            },
            Err(_) => unknown(),
        }
    }

    fn ensure_receipts_directory(path: &Path) -> io::Result<()> {
        match DirBuilder::new().mode(0o700).create(path) {
            Ok(()) => fs::set_permissions(path, fs::Permissions::from_mode(0o700))?,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
            Err(error) => return Err(error),
        }
        let metadata = fs::symlink_metadata(path)?;
        if !metadata.is_dir() || metadata.mode() & 0o7777 != 0o700 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let directory = File::open(path)?;
        if !same_file(&metadata, &directory.metadata()?) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        // The executor syncs the receipt directory. Its own directory entry must be durable too.
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        File::open(parent)?.sync_all()
    }

    fn read_existing_receipt(path: &Path) -> io::Result<Option<ExecutionReply>> {
        let metadata = match fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        check_receipt_metadata(&metadata)?;
        let file = File::open(path)?;
        let opened = file.metadata()?;
        let named = fs::symlink_metadata(path)?;
        check_receipt_metadata(&opened)?;
        check_receipt_metadata(&named)?;
        if !same_file(&opened, &named) || !same_file(&opened, &metadata) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let mut content = String::new();
        file.take(MAX_RECEIPT_BYTES + 1)
            .read_to_string(&mut content)?;
        if content.len() as u64 > MAX_RECEIPT_BYTES {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(Some(receipt_reply(&content).unwrap_or_else(unknown)))
    }

    fn same_file(left: &Metadata, right: &Metadata) -> bool {
        left.dev() == right.dev() && left.ino() == right.ino()
    }

    fn check_receipt_metadata(metadata: &Metadata) -> io::Result<()> {
        if !metadata.is_file() || metadata.mode() & 0o7777 != 0o600 || metadata.nlink() != 1 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        if metadata.len() > MAX_RECEIPT_BYTES {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(())
    }

    fn unknown() -> ExecutionReply {
        ExecutionReply::new(
            "unknown",
            "Order outcome is unknown. Check the Thalex testnet order history and BTC perpetual position before placing another order.",
        )
    }

    fn receipt_reply(content: &str) -> Option<ExecutionReply> {
        let records = content
            .strip_suffix('\n')?
            .splitn(4, '\n')
            .map(parse_checked_json)
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        let (intent, results) = records.split_first()?;
        let before = intent["before_position_base_nanos"].as_i64()?;
        let request = &intent["request"];
        if intent["schema_version"] != 1
            || intent["status"] != "intent_recorded"
            || intent["purpose"] != "operator_initiated_testnet_order_submission_test"
            || intent["venue"] != "thalex-testnet"
            || intent["quantity_base_nanos"] != COVER_BASE_NANOS
            || before > -COVER_BASE_NANOS
            || request["instrument_name"] != MARKET
            || request["direction"] != "buy"
            || request["order_type"] != "market"
            || request["time_in_force"] != "immediate_or_cancel"
            || request["reduce_only"] != true
            || atoms(&request["amount"], 9) != Some(COVER_BASE_NANOS)
        {
            return None;
        }
        match results {
            [record] if record["status"] == "not_sent" && record["reason"] == "stale_preflight" => {
                Some(ExecutionReply::new(
                    "not_sent",
                    "No order sent. The market or account data expired before submission.",
                ))
            }
            [record] | [record, _]
                if record["status"] == "rejected"
                    && results.iter().all(|result| result["status"] == "rejected") =>
            {
                Some(ExecutionReply::new(
                    "rejected",
                    "Thalex testnet rejected the cover order.",
                ))
            }
            [record, end] if record["status"] == "acknowledged" => {
                reconciled_reply(before, &record["acknowledgement"], end)
            }
            _ => None,
        }
    }

    fn reconciled_reply(before: i64, ack: &Value, end: &Value) -> Option<ExecutionReply> {
        let filled = end["filled_base_nanos"].as_i64()?;
        let after = end["after_position_base_nanos"].as_i64()?;
        let effective_amount = ack["order_amount_base_nanos"].as_i64()?;
        let order_id = ack["order_id"].as_str()?;
        if order_id.is_empty()
            || end["order_id"] != order_id
            || !(1..=COVER_BASE_NANOS).contains(&effective_amount)
            || ack["remaining_base_nanos"] != 0
            || ack["filled_base_nanos"] != filled
            || after > 0
            || after.checked_sub(before) != Some(filled)
        {
            return None;
        }
        // A matching position delta is insufficient without the order and its fills.
        let fill_total = end["fills"]
            .as_object()?
            .values()
            .try_fold(0_i64, |sum, fill| {
                let amount = fill["amount_base_nanos"]
                    .as_i64()
                    .filter(|amount| *amount > 0)?;
                sum.checked_add(amount)
            });
        if fill_total != Some(filled) {
            return None;
        }

        let amount = format_btc(filled.unsigned_abs());
        let remaining = format_btc(after.unsigned_abs());
        match (end["status"].as_str()?, ack["order_status"].as_str()?) {
            ("reconciled", "filled") if filled == effective_amount => Some(ExecutionReply::new(
                "reconciled",
                format!(
                    "Bought {amount} BTC on Thalex testnet. {remaining} BTC of your short remains."
                ),
            )),
            ("reconciled", "cancelled_partially_filled")
                if (1..effective_amount).contains(&filled) =>
            {
                Some(ExecutionReply::new(
                    "reconciled",
                    format!(
                        "Bought {amount} BTC on Thalex testnet. {remaining} BTC of your short remains. The unfilled portion was canceled."
                    ),
                ))
            }
            ("cancelled_no_fill", "cancelled") if filled == 0 => Some(ExecutionReply::new(
                "cancelled_no_fill",
                format!(
                    "The Thalex testnet order was canceled without a fill. {remaining} BTC of your short remains."
                ),
            )),
            _ => None,
        }
    }

    fn format_btc(nanos: u64) -> String {
        let value = format!("{}.{:09}", nanos / 1_000_000_000, nanos % 1_000_000_000);
        value.trim_end_matches('0').trim_end_matches('.').to_owned()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use serde_json::json;
        use std::os::unix::fs::symlink;
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicUsize, Ordering};

        const ID: &str = "abcdefab-1234-5678-9abc-123456789abc";
        const COMPACT_ID: &str = "ABCDEFAB123456789ABC123456789ABC";

        struct TempDirectory(PathBuf);

        impl TempDirectory {
            fn new() -> Self {
                static NEXT: AtomicUsize = AtomicUsize::new(0);
                let directory = std::env::temp_dir().join(format!(
                    "browser-testnet-cover-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                DirBuilder::new().mode(0o700).create(&directory).unwrap();
                Self(directory)
            }

            fn receipts(&self) -> PathBuf {
                self.0.join("receipts")
            }

            fn execute(
                &self,
                id: &str,
                run: impl FnOnce(&Path) -> crate::Result<()>,
            ) -> ExecutionReply {
                execute_with(&self.receipts(), id, run)
            }
        }

        impl Drop for TempDirectory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        fn intent() -> Value {
            json!({
                "schema_version": 1,
                "status": "intent_recorded",
                "purpose": "operator_initiated_testnet_order_submission_test",
                "venue": "thalex-testnet",
                "account": "private-account",
                "before_position_base_nanos": -COVER_BASE_NANOS,
                "quantity_base_nanos": COVER_BASE_NANOS,
                "request": {
                    "instrument_name": MARKET,
                    "direction": "buy",
                    "order_type": "market",
                    "time_in_force": "immediate_or_cancel",
                    "reduce_only": true,
                    "amount": 0.01,
                }
            })
        }

        fn reconciled(status: &str, order_status: &str, filled: i64) -> [Value; 3] {
            let fills = if filled > 0 {
                json!({"private-fill": {"amount_base_nanos": filled}})
            } else {
                json!({})
            };
            [
                intent(),
                json!({
                    "status": "acknowledged",
                    "acknowledgement": {
                        "order_id": "private-order",
                        "order_status": order_status,
                        "order_amount_base_nanos": COVER_BASE_NANOS,
                        "filled_base_nanos": filled,
                        "remaining_base_nanos": 0,
                    }
                }),
                json!({
                    "status": status,
                    "order_id": "private-order",
                    "after_position_base_nanos": -COVER_BASE_NANOS + filled,
                    "filled_base_nanos": filled,
                    "fills": fills,
                }),
            ]
        }

        fn write_receipt(path: &Path, records: &[Value]) {
            use std::io::Write;

            crate::thalex_account::write_private_output(path, |writer| {
                for record in records {
                    writeln!(writer, "{record}")?;
                }
                Ok(())
            })
            .unwrap();
        }

        #[test]
        fn invalid_request_ids_do_not_create_storage_or_run_the_cover() {
            let temp = TempDirectory::new();
            for id in [
                "../receipt",
                "abcdefab/1234-5678-9abc-123456789abc",
                "é",
                "",
            ] {
                let reply = temp.execute(id, |_| panic!("invalid ID reached runner"));
                assert_eq!(reply.status, "failed");
            }
            assert!(!temp.receipts().exists());
        }

        #[test]
        fn existing_partial_fill_replays_across_request_id_spellings() {
            let temp = TempDirectory::new();
            let reply = temp.execute(ID, |receipt| {
                write_receipt(
                    receipt,
                    &reconciled("reconciled", "cancelled_partially_filled", 6_000_000),
                );
                Ok(())
            });
            let replay = temp.execute(COMPACT_ID, |_| panic!("receipt reached runner"));
            assert_eq!(reply.status, "reconciled");
            assert_eq!(replay.message, reply.message);
            assert!(reply.message.contains("Bought 0.006 BTC"));
            assert!(reply.message.contains("0.004 BTC of your short remains"));
            assert!(!reply.message.contains("private-"));
        }

        #[test]
        fn reports_a_reconciled_fill_of_a_venue_reduced_order_amount() {
            let temp = TempDirectory::new();
            let reply = temp.execute(ID, |receipt| {
                let mut records = reconciled("reconciled", "filled", 6_000_000);
                records[1]["acknowledgement"]["order_amount_base_nanos"] = json!(6_000_000);
                write_receipt(receipt, &records);
                Ok(())
            });
            assert_eq!(reply.status, "reconciled");
            assert!(reply.message.contains("Bought 0.006 BTC"));
        }

        #[test]
        fn receipt_collision_cannot_overwrite_evidence_or_report_preflight_failure() {
            let temp = TempDirectory::new();
            let reply = temp.execute(ID, |receipt| {
                write_receipt(receipt, &[intent()]);
                Err("an existing receipt won the publication race".into())
            });
            assert_eq!(reply.status, "unknown");
            let replay = temp.execute(ID, |_| panic!("receipt reached runner"));
            assert_eq!(replay.status, "unknown");
        }

        #[test]
        fn inaccessible_existing_receipt_is_unknown_and_prevents_submission() {
            let temp = TempDirectory::new();
            let reply = temp.execute(ID, |receipt| {
                symlink("missing-target", receipt)?;
                Err("receipt publication failed".into())
            });
            assert_eq!(reply.status, "unknown");
            let replay = temp.execute(ID, |_| panic!("symlink reached runner"));
            assert_eq!(replay.status, "unknown");
        }

        #[test]
        fn missing_receipt_reports_redacted_preflight_errors() {
            let temp = TempDirectory::new();
            let flat = temp.execute(ID, |_| Err(NO_SHORT.into()));
            assert_eq!(flat.status, "not_sent");
            assert!(flat.message.contains("at least 0.01 BTC"));

            let failed = temp.execute(ID, |_| Err("/private/path/private-key.pem".into()));
            assert_eq!(failed.status, "failed");
            assert!(!failed.message.contains("/private"));
        }

        #[test]
        fn verify_terminal_receipt_against_order_and_fill_evidence() {
            let temp = TempDirectory::new();
            let reply = temp.execute(ID, |receipt| {
                let mut records = reconciled("reconciled", "filled", COVER_BASE_NANOS);
                records[2]["fills"] = json!(null);
                write_receipt(receipt, &records);
                Ok(())
            });
            assert_eq!(reply.status, "unknown");
        }

        #[test]
        fn closed_ioc_with_no_fill_reports_remaining_short() {
            let temp = TempDirectory::new();
            let reply = temp.execute(ID, |receipt| {
                write_receipt(receipt, &reconciled("cancelled_no_fill", "cancelled", 0));
                Err("closed with no fill".into())
            });
            assert_eq!(reply.status, "cancelled_no_fill");
            assert!(reply.message.contains("0.01 BTC of your short remains"));
        }
    }
}
