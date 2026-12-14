//! Adapts the one-shot testnet cover and its private receipt for the control UI.

use crate::control_commands::ManualOrder;
use hedger_core::{hedge_ledger::FillAttribution, portfolio::AccountKey};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

// None quarantines duplicate order claims. Only exact native execution terms match.
type Terms = BTreeMap<String, (i64, i64, FillAttribution)>;
type Orders = BTreeMap<String, BTreeMap<String, Option<Terms>>>;

#[derive(Clone, Default)]
pub(crate) struct DeskCovers(Arc<RwLock<Orders>>);

impl DeskCovers {
    #[cfg(test)]
    pub(crate) fn record_fixture(
        &self,
        account: &str,
        order: &str,
        trade: &str,
        quantity: i64,
        price: i64,
    ) {
        self.0
            .write()
            .unwrap()
            .entry(account.into())
            .or_default()
            .insert(
                order.into(),
                Some(Terms::from([(
                    trade.into(),
                    (quantity, price, FillAttribution::Manual),
                )])),
            );
    }

    #[cfg(unix)]
    pub(crate) fn reload(&self, directory: &Path) {
        // Read private files off the feed path. Swap only the finished lookup table.
        let next = unix::read_covers(directory).unwrap_or_default();
        if let Ok(mut index) = self.0.write() {
            let old = std::mem::replace(&mut *index, next);
            drop(index);
            drop(old);
        }
    }

    #[cfg(not(unix))]
    pub(crate) fn reload(&self, _directory: &Path) {}

    #[cfg(test)]
    pub(crate) fn matches(
        &self,
        account: &AccountKey,
        id: &str,
        quantity: i64,
        price: i64,
    ) -> bool {
        self.origin(account, id, quantity, price).is_some()
    }

    pub(crate) fn origin(
        &self,
        account: &AccountKey,
        id: &str,
        quantity: i64,
        price: i64,
    ) -> Option<FillAttribution> {
        if account.venue != "thalex-testnet" {
            return None;
        }
        let mut parts = id.split(':');
        let (Some(trade), Some(order), Some("" | "0"), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return None;
        };
        let index = self.0.read().ok()?;
        let &(q, p, origin) = index
            .get(&account.account)?
            .get(order)?
            .as_ref()?
            .get(trade)?;
        ((q, p) == (quantity, price)).then_some(origin)
    }
}

/// The execution result shown in the browser without private receipt contents.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ExecutionReply {
    pub(crate) status: String,
    #[serde(skip)]
    pub(crate) filled: i64,
    pub(crate) message: String,
}

impl ExecutionReply {
    fn new(status: &str, message: impl Into<String>) -> Self {
        Self {
            status: status.to_owned(),
            filled: 0,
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
    order: ManualOrder,
    guard: Option<&crate::auto_exit::Guard>,
) -> ExecutionReply {
    unix::execute_with(receipts_dir, request_id, order, |receipt| {
        crate::testnet_cover::run_with_credentials(credentials, receipt, order, guard)
    })
}

#[cfg(not(unix))]
pub(crate) fn execute(
    _credentials: &crate::thalex_account::ThalexCredentials,
    _receipts_dir: &Path,
    _request_id: &str,
    _order: ManualOrder,
    _guard: Option<&crate::auto_exit::Guard>,
) -> ExecutionReply {
    ExecutionReply::new(
        "failed",
        "The testnet order requires private receipt storage.",
    )
}

#[cfg(unix)]
pub(crate) use unix::unresolved_auto;
#[cfg(not(unix))]
pub(crate) fn unresolved_auto(_: &Path) -> bool {
    true
}

#[cfg(unix)]
mod unix {
    use super::{ExecutionReply, ManualOrder, valid_request_id};
    use crate::binance_public::parse_checked_json;
    use crate::thalex_profit::atoms;
    use crate::thalex_public::MARKET;
    use serde_json::Value;
    use std::fs::{self, DirBuilder, File, Metadata};
    use std::io::{self, Read};
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    use std::path::Path;

    const MAX_RECEIPT_BYTES: u64 = 256 * 1024;
    #[cfg(test)]
    const COVER_BASE_NANOS: i64 = 10_000_000;
    use crate::testnet_cover::Preflight;
    use crate::thalex_account::ThalexPrivateError;

    fn preflight_reply(error: &(dyn std::error::Error + 'static)) -> ExecutionReply {
        if let Some(reason) = error.downcast_ref::<Preflight>() {
            return ExecutionReply::new("not_sent", format!("No order sent. {reason}"));
        }
        // Private RPC errors carry static method names and numeric codes. Never
        // forward response bodies, credential details or filesystem paths.
        let reason = match error.downcast_ref::<ThalexPrivateError>() {
            Some(
                e @ (ThalexPrivateError::Timeout(_)
                | ThalexPrivateError::Transport
                | ThalexPrivateError::Protocol(_)
                | ThalexPrivateError::Rejected(_, _)
                | ThalexPrivateError::AccountMismatch
                | ThalexPrivateError::Clock),
            ) => format!("{e}."),
            Some(ThalexPrivateError::Output(_) | ThalexPrivateError::Serialize) => {
                "The desk could not save the private order receipt.".into()
            }
            Some(_) => "The desk could not prepare the authenticated testnet connection.".into(),
            None if error.is::<io::Error>() => {
                "The desk could not initialize local order resources.".into()
            }
            None => "The testnet order could not complete its preflight checks.".into(),
        };
        ExecutionReply::new("failed", format!("No order sent. {reason}"))
    }

    pub(super) fn execute_with(
        receipts_dir: &Path,
        request_id: &str,
        order: ManualOrder,
        run: impl FnOnce(&Path) -> crate::Result<()>,
    ) -> ExecutionReply {
        if !valid_request_id(request_id) {
            return ExecutionReply::new("failed", "Invalid request ID.");
        }
        if ensure_receipts_directory(receipts_dir).is_err() {
            return unknown();
        }
        let id = request_id.replace('-', "").to_ascii_lowercase();
        let prefix = if matches!(order, ManualOrder::AutoCover(_)) {
            "auto"
        } else {
            "cover"
        };
        let receipt = receipts_dir.join(format!("{prefix}-{id}.ndjson"));
        match read_existing_receipt(&receipt, order) {
            Ok(None) => (),
            Ok(Some(reply)) => return reply,
            Err(_) => return unknown(),
        }

        let result = run(&receipt);
        // The executor publishes intent atomically before the insert. Any existing or
        // unreadable receipt takes precedence over errors returned by the executor.
        match read_existing_receipt(&receipt, order) {
            Ok(Some(reply)) => reply,
            Ok(None) => match result {
                Err(error) => {
                    let reply = preflight_reply(error.as_ref());
                    eprintln!("Testnet order preflight failed. {}", reply.message);
                    reply
                }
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

    fn read_existing_receipt(
        path: &Path,
        order: ManualOrder,
    ) -> io::Result<Option<ExecutionReply>> {
        Ok(read_content(path)?
            .map(|content| receipt_reply(&content, order).unwrap_or_else(unknown)))
    }

    fn read_content(path: &Path) -> io::Result<Option<String>> {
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
        Ok(Some(content))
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

    fn receipt_reply(content: &str, expected: ManualOrder) -> Option<ExecutionReply> {
        let rows = records(content)?;
        if receipt_order(rows.first()?)? != expected {
            return Some(ExecutionReply::new(
                "rejected",
                "This request ID belongs to a different order. No new order sent.",
            ));
        }
        validated_reply(&rows)
    }

    fn records(content: &str) -> Option<Vec<Value>> {
        content
            .strip_suffix('\n')?
            .splitn(4, '\n')
            .map(parse_checked_json)
            .collect::<Result<Vec<_>, _>>()
            .ok()
    }

    fn receipt_order(intent: &Value) -> Option<ManualOrder> {
        let amount = intent["quantity_base_nanos"].as_i64()?;
        if intent["purpose"] == "automatic_testnet_exit" {
            return (intent["request"]["direction"] == "buy"
                && matches!(
                    intent["auto_exit"]["kind"].as_str(),
                    Some("gamma_scalp" | "recovery")
                ))
            .then_some(ManualOrder::AutoCover(amount));
        }
        match intent["request"]["direction"].as_str()? {
            "buy" if amount == ManualOrder::Cover.amount() => Some(ManualOrder::Cover),
            "sell" if amount > 0 => Some(ManualOrder::Take(amount)),
            _ => None,
        }
    }

    fn validated_reply(records: &[Value]) -> Option<ExecutionReply> {
        let (intent, results) = records.split_first()?;
        let before = intent["before_position_base_nanos"].as_i64()?;
        let request = &intent["request"];
        let order = receipt_order(intent)?;
        if intent["schema_version"] != 1
            || intent["status"] != "intent_recorded"
            || !matches!(
                intent["purpose"].as_str(),
                Some("operator_initiated_testnet_order_submission_test" | "automatic_testnet_exit")
            )
            || intent["venue"] != "thalex-testnet"
            || !order.allowed_at(before)
            || request["instrument_name"] != MARKET
            || request["order_type"] != "market"
            || request["time_in_force"] != "immediate_or_cancel"
            || request["reduce_only"] != order.reduce_only()
            || atoms(&request["amount"], 9) != Some(order.amount())
        {
            return None;
        }
        match results {
            [record]
                if record["status"] == "not_sent"
                    && (record["reason"] == "stale_preflight"
                        || (matches!(order, ManualOrder::AutoCover(_))
                            && record["reason"] == "auto_exit_guard_invalid")) =>
            {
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
                    "Thalex testnet rejected the order.",
                ))
            }
            [record, end] if record["status"] == "acknowledged" => {
                let mut reply = reconciled_reply(order, before, &record["acknowledgement"], end)?;
                reply.filled = end["filled_base_nanos"].as_i64()?;
                Some(reply)
            }
            _ => None,
        }
    }

    fn reconciled_reply(
        order: ManualOrder,
        before: i64,
        ack: &Value,
        end: &Value,
    ) -> Option<ExecutionReply> {
        let filled = end["filled_base_nanos"].as_i64()?;
        let after = end["after_position_base_nanos"].as_i64()?;
        let effective_amount = ack["order_amount_base_nanos"].as_i64()?;
        let order_id = ack["order_id"].as_str()?;
        if order_id.is_empty()
            || end["order_id"] != order_id
            || !(1..=order.amount()).contains(&effective_amount)
            || (!order.reduce_only() && effective_amount != order.amount())
            || !(0..=effective_amount).contains(&filled)
            || ack["remaining_base_nanos"] != 0
            || ack["filled_base_nanos"] != filled
            || after > 0
            || after.checked_sub(before) != Some(order.signed(filled))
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
        let result = if order.reduce_only() {
            format!("Bought {amount} BTC on Thalex testnet. {remaining} BTC of your short remains.")
        } else {
            format!("Sold {amount} BTC on Thalex testnet. Total short is now {remaining} BTC.")
        };
        match (end["status"].as_str()?, ack["order_status"].as_str()?) {
            ("reconciled", "filled") if filled == effective_amount => {
                Some(ExecutionReply::new("reconciled", result))
            }
            ("reconciled", "cancelled_partially_filled")
                if (1..effective_amount).contains(&filled) =>
            {
                Some(ExecutionReply::new(
                    "reconciled",
                    format!("{result} The unfilled portion was canceled."),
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

    pub(crate) fn unresolved_auto(directory: &Path) -> bool {
        let entries = match fs::read_dir(directory) {
            Ok(entries) => entries,
            Err(e) => return e.kind() != io::ErrorKind::NotFound,
        };
        for entry in entries {
            let Ok(entry) = entry else {
                return true;
            };
            if !entry.file_name().as_encoded_bytes().starts_with(b"auto-") {
                continue;
            }
            let Some(rows) = read_content(&entry.path())
                .ok()
                .flatten()
                .and_then(|text| records(&text))
            else {
                return true;
            };
            if rows
                .first()
                .is_none_or(|intent| intent["purpose"] != "automatic_testnet_exit")
                || validated_reply(&rows).is_none()
            {
                return true;
            }
        }
        false
    }

    pub(super) fn read_covers(directory: &Path) -> Option<super::Orders> {
        let meta = fs::symlink_metadata(directory).ok()?;
        if !meta.is_dir() || meta.mode() & 0o7777 != 0o700 {
            return None;
        }
        let mut index = super::Orders::new();
        let mut budget = 16 * 1024 * 1024usize;
        for (i, entry) in fs::read_dir(directory).ok()?.enumerate() {
            if i >= 4096 {
                return None;
            }
            let entry = entry.ok()?;
            let name = entry.file_name();
            let Some(id) = name
                .to_str()
                .and_then(|s| s.strip_prefix("cover-").or_else(|| s.strip_prefix("auto-")))
                .and_then(|s| s.strip_suffix(".ndjson"))
            else {
                continue;
            };
            if id.len() != 32 || !valid_request_id(id) {
                continue;
            }
            let Ok(Some(content)) = read_content(&entry.path()) else {
                continue;
            };
            budget = budget.checked_sub(content.len())?;
            let Some(rows) = records(&content) else {
                continue;
            };
            let [intent, ack, end] = rows.as_slice() else {
                continue;
            };
            if validated_reply(&rows).is_none_or(|reply| reply.status != "reconciled") {
                continue;
            }
            let Some(account) = intent["account"].as_str().filter(|s| !s.is_empty()) else {
                continue;
            };
            let order = end["order_id"].as_str()?;
            let claims = index.entry(account.to_owned()).or_default();
            let terms = cover_terms(&ack["acknowledgement"], end, receipt_order(intent)?);
            claims
                .entry(order.to_owned())
                .and_modify(|claim| *claim = None)
                .or_insert(terms);
        }
        Some(index)
    }

    fn cover_terms(ack: &Value, end: &Value, order: ManualOrder) -> Option<super::Terms> {
        let fills = end["fills"].as_object()?;
        if !ack["fills"].is_null() && ack["fills"] != end["fills"] {
            return None;
        }
        if !end["history_trades"].is_null() {
            for (id, fill) in end["history_trades"]["fills"].as_object()? {
                if fills.get(id) != Some(fill) {
                    return None;
                }
            }
        }
        fills
            .iter()
            .map(|(id, fill)| {
                let quantity = fill["amount_base_nanos"].as_i64()?;
                let price = fill["price_quote_micros"].as_i64().filter(|v| *v > 0)?;
                let origin = if matches!(order, ManualOrder::AutoCover(_)) {
                    super::FillAttribution::Bot
                } else {
                    super::FillAttribution::Manual
                };
                Some((id.clone(), (order.signed(quantity), price, origin)))
            })
            .collect()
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
                execute_with(&self.receipts(), id, ManualOrder::Cover, run)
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

        fn settled_cover() -> [Value; 3] {
            let mut rows = reconciled("reconciled", "filled", COVER_BASE_NANOS);
            rows[2]["fills"]["private-fill"]["price_quote_micros"] = json!(95_000_000_000_i64);
            rows[1]["acknowledgement"]["fills"] = rows[2]["fills"].clone();
            rows
        }

        #[test]
        fn auto_receipt_recovery_locks_incomplete_orders_and_identifies_bot_fills() {
            let tmp = TempDirectory::new();
            let path = tmp
                .0
                .join(format!("auto-{}.ndjson", COMPACT_ID.to_ascii_lowercase()));
            let mut rows = settled_cover();
            rows[0]["purpose"] = json!("automatic_testnet_exit");
            rows[0]["auto_exit"] = json!({"kind":"recovery"});
            write_receipt(&path, &rows);
            assert!(!unresolved_auto(&tmp.0));
            let account = hedger_core::portfolio::AccountKey {
                venue: "thalex-testnet".into(),
                account: "private-account".into(),
            };
            let covers = crate::control_execution::DeskCovers::default();
            covers.reload(&tmp.0);
            assert_eq!(
                covers.origin(
                    &account,
                    "private-fill:private-order:0",
                    COVER_BASE_NANOS,
                    95_000_000_000
                ),
                Some(hedger_core::hedge_ledger::FillAttribution::Bot)
            );
            let reply = execute_with(
                &tmp.0,
                COMPACT_ID,
                ManualOrder::AutoCover(COVER_BASE_NANOS),
                |_| panic!("duplicate insert"),
            );
            assert_eq!(reply.filled, COVER_BASE_NANOS);
            write_receipt(
                &tmp.0.join("auto-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.ndjson"),
                &rows[..1],
            );
            assert!(unresolved_auto(&tmp.0));
        }

        #[test]
        fn only_exact_private_account_execution_matches_after_reload() {
            let tmp = TempDirectory::new();
            let path = tmp.0.join(format!("cover-{COMPACT_ID}.ndjson"));
            let covers = crate::control_execution::DeskCovers::default();
            let mut account = hedger_core::portfolio::AccountKey {
                venue: "thalex-testnet".into(),
                account: "private-account".into(),
            };
            let id = "private-fill:private-order:0";
            let price = 95_000_000_000;
            write_receipt(&path, &settled_cover());
            covers.reload(&tmp.0);
            assert!(covers.matches(&account, id, COVER_BASE_NANOS, price));
            for other in [
                "private-fill:private-order:1",
                "private-fill:other:0",
                "other:private-order:0",
                "private-fill::0",
            ] {
                assert!(!covers.matches(&account, other, COVER_BASE_NANOS, price));
            }
            assert!(!covers.matches(&account, id, COVER_BASE_NANOS - 1, price));
            assert!(!covers.matches(&account, id, COVER_BASE_NANOS, price + 1));
            account.account = "other".into();
            assert!(!covers.matches(&account, id, COVER_BASE_NANOS, price));
            account.account = "private-account".into();
            account.venue = "other".into();
            assert!(!covers.matches(&account, id, COVER_BASE_NANOS, price));
            account.venue = "thalex-testnet".into();
            write_receipt(
                &tmp.0.join("cover-00000000000000000000000000000000.ndjson"),
                &settled_cover(),
            );
            covers.reload(&tmp.0);
            assert!(!covers.matches(&account, id, COVER_BASE_NANOS, price));
        }

        #[test]
        fn late_receipt_enriches_dashboard_stream_fill_without_duplicating_or_claiming_sells() {
            use crate::dashboard_state::{
                ActivityRow, ActivitySource, DashboardState, demo_snapshot,
            };
            let tmp = TempDirectory::new();
            let mut state = DashboardState::new();
            let snapshot = demo_snapshot();
            let account = &snapshot.observation.account;
            let mut rows = settled_cover();
            rows[0]["account"] = json!(account.account);
            let mut native = json!({"time":1900000000,"instrument_name":MARKET,"direction":"buy","order_id":"private-order","trade_id":"private-fill","amount":0.01,"price":95000});
            let observe = |state: &mut DashboardState, row: &Value| {
                state
                    .on_activity(
                        account,
                        ActivityRow::from_thalex(row, ActivitySource::Stream).unwrap(),
                    )
                    .unwrap();
            };
            observe(&mut state, &native);
            assert_eq!(state.view(0)["activity"][0]["origin"], "unknown");
            write_receipt(&tmp.0.join(format!("cover-{COMPACT_ID}.ndjson")), &rows);
            state.desk_covers.reload(&tmp.0);
            state.on_snapshot(&snapshot, 1000, 1).unwrap();
            let view = state.view(1000);
            assert_eq!(view["activity"][0]["origin"], "manual (desk)");
            assert!(view["activity"][0].get("cover_terms").is_none());
            let mut other = DashboardState::new();
            other.desk_covers = state.desk_covers.clone();
            native["direction"] = json!("sell");
            observe(&mut other, &native);
            assert_eq!(other.view(0)["activity"][0]["origin"], "unknown");
        }

        #[test]
        fn incomplete_conflicting_or_public_receipts_never_establish_ownership() {
            let tmp = TempDirectory::new();
            let path = tmp.0.join(format!("cover-{COMPACT_ID}.ndjson"));
            let mut rows = settled_cover();
            write_receipt(&path, &rows[..2]);
            assert!(read_covers(&tmp.0).unwrap().is_empty());
            fs::remove_file(&path).unwrap();
            rows[1]["acknowledgement"]["fills"]["private-fill"]["price_quote_micros"] = json!(1);
            write_receipt(&path, &rows);
            assert!(read_covers(&tmp.0).unwrap()["private-account"]["private-order"].is_none());
            fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(read_covers(&tmp.0).unwrap().is_empty());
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
        fn short_receipt_binds_side_size_account_and_fill_across_restart() {
            let temp = TempDirectory::new();
            let order = ManualOrder::Take(15_000_000);
            let reply = execute_with(&temp.receipts(), ID, order, |receipt| {
                let mut rows = settled_cover();
                rows[0]["before_position_base_nanos"] = json!(0);
                rows[0]["quantity_base_nanos"] = json!(15_000_000);
                rows[0]["request"]["direction"] = json!("sell");
                rows[0]["request"]["amount"] = json!(0.015);
                rows[0]["request"]["reduce_only"] = json!(false);
                rows[1]["acknowledgement"]["order_amount_base_nanos"] = json!(15_000_000);
                rows[1]["acknowledgement"]["order_status"] = json!("cancelled_partially_filled");
                rows[2]["after_position_base_nanos"] = json!(-10_000_000);
                write_receipt(receipt, &rows);
                Ok(())
            });
            assert_eq!(reply.status, "reconciled");
            assert!(reply.message.contains("Sold 0.01 BTC"));
            for conflicting in [ManualOrder::Cover, ManualOrder::Take(10_000_000)] {
                let result =
                    execute_with(&temp.receipts(), ID, conflicting, |_| panic!("duplicate"));
                assert_eq!(result.status, "rejected");
            }
            let orders = crate::control_execution::DeskCovers::default();
            orders.reload(&temp.receipts());
            let key = hedger_core::portfolio::AccountKey {
                venue: "thalex-testnet".into(),
                account: "private-account".into(),
            };
            let id = "private-fill:private-order:0";
            assert!(orders.matches(&key, id, -10_000_000, 95_000_000_000));
            assert!(!orders.matches(&key, id, 10_000_000, 95_000_000_000));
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
            let flat = temp.execute(ID, |_| Err(Preflight::Short.into()));
            assert_eq!(flat.status, "not_sent");
            assert!(flat.message.contains("at least 0.01 BTC"));

            let thin = temp.execute(ID, |_| Err(Preflight::Depth { available: 0.0078 }.into()));
            assert_eq!(thin.status, "not_sent");
            assert!(thin.message.contains("0.0078 BTC"));
            let timeout = temp.execute(ID, |_| {
                Err(ThalexPrivateError::Timeout("public/book").into())
            });
            assert!(timeout.message.contains("public/book timed out"));
            let write = temp.execute(ID, |_| {
                Err(ThalexPrivateError::Output(io::Error::other("/secret")).into())
            });
            assert!(write.message.contains("receipt"));
            assert!(!write.message.contains("/secret"));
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
