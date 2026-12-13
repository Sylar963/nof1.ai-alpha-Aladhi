//! Rebuildable SQLite projection. The hash-chained journal always commits first.
use crate::{episode_journal::open_private_file, shadow_runtime::ShadowRecord};
use hedger_core::{hedge_episode::EpisodeView, portfolio::AccountKey};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use std::{fs::File, path::Path};

const ERROR: &str =
    "Portfolio SQLite history unavailable; check private file, integrity and free space";
pub(crate) struct Archive {
    db: Connection,
    _lock: File,
    backfill: bool,
    checkpoint: Option<(u64, String)>,
}

pub(crate) fn database_path(path: &Path) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".sqlite3");
    name.into()
}

impl Archive {
    pub(crate) fn open(path: &Path) -> Result<Self, &'static str> {
        let path = &database_path(path);
        let lock = open_private_file(path).map_err(|_| ERROR)?;
        let db = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )
        .map_err(|_| ERROR)?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            PRAGMA trusted_schema=OFF;
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS journal_tip (
                id INTEGER PRIMARY KEY CHECK(id=1), seq INTEGER NOT NULL, hash TEXT NOT NULL
            ) STRICT;
            CREATE TABLE IF NOT EXISTS portfolio (
                seq INTEGER PRIMARY KEY, venue TEXT NOT NULL, account TEXT NOT NULL,
                time_ns INTEGER NOT NULL, equity_micros INTEGER, required_margin_micros INTEGER,
                available_margin_micros INTEGER, net_delta REAL, index_micros INTEGER,
                mark_micros INTEGER, entry_micros INTEGER, hedge_pnl_micros INTEGER,
                funding_micros INTEGER, session_fees_micros INTEGER, short_nbtc INTEGER,
                episode_id INTEGER, realized_gross_micros INTEGER, fees_micros INTEGER
            ) STRICT;
            CREATE INDEX IF NOT EXISTS portfolio_time ON portfolio(venue,account,time_ns);
            CREATE TABLE IF NOT EXISTS interruptions (
                seq INTEGER PRIMARY KEY, reason TEXT NOT NULL
            ) STRICT;",
        )
        .map_err(|_| ERROR)?;
        let backfill = crate::fill_history::initialize(&db).map_err(|_| ERROR)?;
        let checkpoint = db
            .query_row("SELECT seq,hash FROM journal_tip WHERE id=1", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()
            .map_err(|_| ERROR)?;
        Ok(Self {
            db,
            _lock: lock,
            checkpoint,
            backfill,
        })
    }

    pub(crate) fn finish_replay(&self) -> Result<(), &'static str> {
        if self.checkpoint.is_some() {
            return Err("Journal ends before SQLite checkpoint");
        }
        self.db.execute_batch("COMMIT").map_err(|_| ERROR)
    }

    pub(crate) fn persist(
        &mut self,
        (seq, hash): (u64, &str),
        account: &AccountKey,
        record: Option<&ShadowRecord>,
        view: Option<&EpisodeView>,
        events: &[hedger_core::hedge_episode::EpisodeEvent],
    ) -> Result<(), &'static str> {
        if let Some((expected, digest)) = &self.checkpoint {
            // Older databases already have a portfolio checkpoint. Rebuild executions
            // in the same replay transaction before trusting that checkpoint.
            if self.backfill {
                crate::fill_history::index(&self.db, events).map_err(|_| ERROR)?;
            }
            if seq < *expected {
                return Ok(());
            }
            if seq != *expected || digest != hash {
                return Err("Journal and SQLite checkpoint disagree");
            }
            self.checkpoint = None;
            return Ok(());
        }
        let live = self.db.is_autocommit();
        if live {
            self.db
                .execute_batch("BEGIN IMMEDIATE")
                .map_err(|_| ERROR)?;
        }
        if let Some(r) = record {
            let active = view
                .filter(|v| v.reconciled)
                .and_then(|v| v.active.as_ref());
            let mut insert = self
                .db
                .prepare_cached(
                    "INSERT INTO portfolio VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                )
                .map_err(|_| ERROR)?;
            insert
                .execute(params![
                    seq,
                    account.venue,
                    account.account,
                    r.account_wall_ns,
                    r.margin_equity_quote,
                    r.required_margin_quote,
                    r.available_margin_quote,
                    r.net_delta,
                    r.evidence.fee_basis_price_quote,
                    r.mark_price_quote,
                    r.average_entry_price_quote,
                    marked_pnl(view),
                    r.episode_funding_quote,
                    r.session_fees_quote,
                    active.map(|a| a.short_base),
                    active.map(|a| a.id),
                    active
                        .filter(|a| a.history_continuous)
                        .and_then(|a| a.realized_gross_quote),
                    active
                        .filter(|a| a.history_continuous)
                        .and_then(|a| a.fees_quote)
                ])
                .map_err(|_| ERROR)?;
        }
        crate::fill_history::index(&self.db, events).map_err(|_| ERROR)?;
        if let Some(reason) = events.iter().find_map(|e| match e {
            hedger_core::hedge_episode::EpisodeEvent::Gap { reason } => Some(reason),
            _ => None,
        }) {
            self.db
                .execute(
                    "INSERT INTO interruptions VALUES (?,?)",
                    params![seq, reason],
                )
                .map_err(|_| ERROR)?;
        }
        self.db
            .execute(
                "INSERT OR REPLACE INTO journal_tip VALUES (1,?,?)",
                params![seq, hash],
            )
            .map_err(|_| ERROR)?;
        if live {
            self.db.execute_batch("COMMIT").map_err(|_| ERROR)?;
        }
        Ok(())
    }
}

pub(crate) fn marked_pnl(view: Option<&EpisodeView>) -> Option<i64> {
    view.filter(|v| v.reconciled && v.valuation_fresh)
        .and_then(|v| v.active.as_ref()?.marked_pnl_quote)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow_runtime::ShadowConfig;

    #[test]
    fn restart_catches_up_exactly_once_and_rejects_shorter_or_replaced_journals() {
        let dir = std::env::temp_dir().join(format!(
            "portfolio-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("test.ndjson");
        let snapshot = crate::thalex_reconcile::tests::native_snapshot();
        let account = &snapshot.observation.account;
        let record = ShadowRecord::from_snapshot(&snapshot, ShadowConfig::default());
        let mut archive = Archive::open(&path).unwrap();
        archive.finish_replay().unwrap();
        archive
            .persist((1, "first"), account, Some(&record), None, &[])
            .unwrap();
        drop(archive);
        let mut wrong = Archive::open(&path).unwrap();
        assert!(wrong.finish_replay().is_err());
        assert!(
            wrong
                .persist((1, "replaced"), account, None, None, &[])
                .is_err()
        );
        drop(wrong);
        let mut restored = Archive::open(&path).unwrap();
        restored
            .persist((1, "first"), account, Some(&record), None, &[])
            .unwrap();
        restored
            .persist(
                (2, "second"),
                account,
                None,
                None,
                &[hedger_core::hedge_episode::EpisodeEvent::Gap {
                    reason: "connection_interrupted".into(),
                }],
            )
            .unwrap();
        restored
            .persist((3, "third"), account, Some(&record), None, &[])
            .unwrap();
        restored.finish_replay().unwrap();
        let counts:(i64,i64,i64,i64)=restored.db.query_row("SELECT count(*),count(hedge_pnl_micros),(SELECT count(*) FROM interruptions),(SELECT seq FROM journal_tip) FROM portfolio",[],|row|Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?))).unwrap();
        assert_eq!(counts, (2, 0, 1, 3));
        drop(restored);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
