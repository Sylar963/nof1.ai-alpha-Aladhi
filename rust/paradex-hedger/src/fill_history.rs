//! Display-only execution index. The journal remains the ownership authority.
use crate::thalex_account::PERP_INSTRUMENT;
use hedger_core::{
    hedge_episode::EpisodeEvent,
    hedge_ledger::FillAttribution,
    hedge_policy::{BASE_ATOMS_PER_UNIT, HedgeSide, QUOTE_ATOMS_PER_UNIT},
    portfolio::AccountKey,
};
use rusqlite::{Connection, OpenFlags, params};
use serde_json::{Value, json};
use std::path::Path;

pub(crate) fn initialize(db: &Connection) -> rusqlite::Result<bool> {
    let exists: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='executions')",
        [],
        |r| r.get(0),
    )?;
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS executions (
        venue TEXT NOT NULL, account TEXT NOT NULL, market TEXT NOT NULL, id TEXT NOT NULL,
        time_ns INTEGER NOT NULL, side TEXT NOT NULL, quantity_nbtc INTEGER NOT NULL,
        price_micros INTEGER NOT NULL, fee_micros INTEGER, origin TEXT NOT NULL,
        conflict INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(venue,account,market,id)
    ) STRICT;
    CREATE INDEX IF NOT EXISTS executions_time ON executions(venue,account,market,time_ns);",
    )?;
    Ok(!exists)
}

pub(crate) fn index(db: &Connection, events: &[EpisodeEvent]) -> rusqlite::Result<()> {
    for event in events {
        let EpisodeEvent::Fill(fill) = event else {
            continue;
        };
        if fill.id.is_empty()
            || fill.id.len() > 512
            || fill.source_ns == 0
            || fill.source_ns > i64::MAX as u64
            || fill.price_quote <= 0
            || fill.quantity_base <= 0
        {
            continue;
        }
        let side = match fill.side {
            HedgeSide::Buy => "buy",
            HedgeSide::Sell => "sell",
        };
        let origin = match fill.origin {
            FillAttribution::Manual => "manual",
            FillAttribution::Bot => "bot",
            FillAttribution::Unknown => "unknown",
        };
        let scope = &fill.scope;
        // Late fee and ownership evidence may enrich a fill. Conflicts stay quarantined.
        db.prepare_cached("INSERT INTO executions
            (venue,account,market,id,time_ns,side,quantity_nbtc,price_micros,fee_micros,origin)
            VALUES (?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(venue,account,market,id) DO UPDATE SET
                conflict=conflict OR time_ns!=excluded.time_ns OR side!=excluded.side
                    OR quantity_nbtc!=excluded.quantity_nbtc OR price_micros!=excluded.price_micros
                    OR (fee_micros IS NOT NULL AND excluded.fee_micros IS NOT NULL AND fee_micros!=excluded.fee_micros)
                    OR (origin!='unknown' AND excluded.origin!='unknown' AND origin!=excluded.origin),
                origin=CASE WHEN origin='unknown' THEN excluded.origin ELSE origin END,
                fee_micros=coalesce(fee_micros,excluded.fee_micros)")?
            .execute(params![scope.account.venue,scope.account.account,scope.market,fill.id,fill.source_ns,side,fill.quantity_base,fill.price_quote,fill.fee_quote,origin])?;
    }
    Ok(())
}

pub(crate) fn recent(path: &Path, account: &AccountKey, now: i64) -> rusqlite::Result<Value> {
    let db = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    let mut stmt = db.prepare(
        "SELECT id,time_ns,side,quantity_nbtc,price_micros,fee_micros,origin,conflict
        FROM executions WHERE venue=? AND account=? AND market=? AND time_ns>=? AND time_ns<?
        ORDER BY time_ns DESC,id LIMIT 2049",
    )?;
    let rows=stmt.query_map(params![account.venue,account.account,PERP_INSTRUMENT,(now-172800)*1_000_000_000,(now+1)*1_000_000_000],|r|{
        let id=r.get::<_,String>(0)?;
        if r.get::<_,bool>(7)? {return Ok(json!({"id":id,"conflict":true}))}
        Ok(json!({"id":id,"time_ms":r.get::<_,i64>(1)?/1_000_000,"instrument":PERP_INSTRUMENT,
            "side":r.get::<_,String>(2)?,"quantity":r.get::<_,i64>(3)? as f64/BASE_ATOMS_PER_UNIT as f64,
            "price":r.get::<_,i64>(4)? as f64/QUOTE_ATOMS_PER_UNIT as f64,
            "fee":r.get::<_,Option<i64>>(5)?.map(|v|v as f64/QUOTE_ATOMS_PER_UNIT as f64),
            "origin":r.get::<_,String>(6)?}))
    })?;
    let mut fills = rows.collect::<rusqlite::Result<Vec<_>>>()?;
    let truncated = fills.len() > 2048;
    fills.truncate(2048);
    Ok(json!({"rows":fills,"truncated":truncated}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::portfolio_db::{Archive, database_path};

    #[test]
    fn preexisting_portfolio_checkpoint_backfills_then_enriches_without_duplicate_markers() {
        let dir = std::env::temp_dir().join(format!(
            "fills-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let journal = dir.join("journal");
        let path = database_path(&journal);
        let snapshot = crate::thalex_reconcile::tests::native_snapshot();
        let account = &snapshot.observation.account;
        let mut fill = crate::thalex_reconcile::reconcile(&snapshot)
            .unwrap()
            .events
            .into_iter()
            .find_map(|event| match event {
                EpisodeEvent::Fill(f) => Some(f),
                _ => None,
            })
            .unwrap();
        let now = (fill.source_ns / 1_000_000_000) as i64;
        fill.origin = FillAttribution::Unknown;
        fill.fee_quote = None;
        let original = EpisodeEvent::Fill(fill.clone());
        let mut archive = Archive::open(&journal).unwrap();
        archive.persist((1, "a"), account, None, None, &[]).unwrap();
        archive.finish_replay().unwrap();
        drop(archive);
        // An existing installation has a journal tip but no executions table.
        Connection::open(&path)
            .unwrap()
            .execute_batch("DROP TABLE executions")
            .unwrap();
        let mut archive = Archive::open(&journal).unwrap();
        archive
            .persist(
                (1, "a"),
                account,
                None,
                None,
                std::slice::from_ref(&original),
            )
            .unwrap();
        archive.finish_replay().unwrap();
        assert_eq!(
            recent(&path, account, now).unwrap()["rows"][0]["origin"],
            "unknown"
        );
        fill.origin = FillAttribution::Manual;
        fill.fee_quote = Some(-250_000);
        archive
            .persist(
                (2, "b"),
                account,
                None,
                None,
                &[EpisodeEvent::Fill(fill.clone()), original],
            )
            .unwrap();
        drop(archive);
        let rows = recent(&path, account, now).unwrap();
        assert_eq!(rows["rows"].as_array().unwrap().len(), 1);
        assert_eq!(rows["rows"][0]["origin"], "manual");
        assert_eq!(rows["rows"][0]["fee"], -0.25);
        assert_eq!(rows["rows"][0]["time_ms"], fill.source_ns / 1_000_000);
        let mut other = account.clone();
        other.account.push('X');
        for (scope, t) in [(&other, now), (account, now - 1), (account, now + 172801)] {
            assert_eq!(recent(&path, scope, t).unwrap()["rows"], json!([]));
        }
        fill.origin = FillAttribution::Bot;
        index(
            &Connection::open(&path).unwrap(),
            &[EpisodeEvent::Fill(fill)],
        )
        .unwrap();
        assert_eq!(
            recent(&path, account, now).unwrap()["rows"][0]["conflict"],
            true
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
