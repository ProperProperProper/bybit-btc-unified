//! Unified SQLite Strategy Library (`strategy_library` table in `bars.sqlite3`).
//!
//! Stores combined LONG + SHORT strategies discovered by the backtester so that
//! `standalone_backtester`, `paper_bot`, and `live_bot` all share a single
//! persistent strategy catalog.

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Maximum number of genuine winning combined LONG+SHORT strategies retained in `strategy_library`.
pub const MAX_STRATEGY_LIBRARY_ENTRIES: usize = 10_000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StrategyLibraryEntry {
    pub id: String,
    pub symbol: String,
    pub interval_minutes: u32,
    pub direction: String,
    pub regime: String,
    pub entry_summary: String,
    pub exit_summary: String,
    pub net_pnl: f64,
    pub profit_factor: f64,
    pub win_rate: f64,
    pub max_drawdown_pct: f64,
    pub trade_count: usize,
    pub score: f64,
    pub params_json: String,
    pub source: String,
    pub created_at: String,
    pub updated_at: String,
}

fn open_connection(db_path: &Path) -> Result<Connection> {
    if let Some(parent) = db_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create parent directory for {}", db_path.display()))?;
    }
    let conn = Connection::open(db_path)
        .with_context(|| format!("open SQLite strategy library at {}", db_path.display()))?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    Ok(conn)
}

fn ensure_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS strategy_library (
            id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            interval_minutes INTEGER NOT NULL,
            direction TEXT NOT NULL,
            regime TEXT NOT NULL,
            entry_summary TEXT NOT NULL,
            exit_summary TEXT NOT NULL,
            net_pnl REAL NOT NULL,
            profit_factor REAL NOT NULL,
            win_rate REAL NOT NULL,
            max_drawdown_pct REAL NOT NULL,
            trade_count INTEGER NOT NULL,
            score REAL NOT NULL,
            params_json TEXT NOT NULL,
            source TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_strategy_library_regime_score
            ON strategy_library (regime, score DESC, updated_at DESC);
        CREATE INDEX IF NOT EXISTS idx_strategy_library_interval_score
            ON strategy_library (interval_minutes, score DESC, updated_at DESC);
        CREATE INDEX IF NOT EXISTS idx_strategy_library_score
            ON strategy_library (score DESC, updated_at DESC);",
    )
    .context("initialize strategy_library table")?;
    Ok(())
}

/// Initializes the `strategy_library` table in the SQLite database at `db_path`.
pub fn init_strategy_library(db_path: &Path) -> Result<()> {
    let conn = open_connection(db_path)?;
    ensure_schema(&conn)
}

/// Inserts or updates a strategy in `strategy_library`.
///
/// Hard Rule: rejects any entry whose `direction` is not `"combined"` (case-insensitive).
pub fn upsert_strategy(db_path: &Path, entry: &StrategyLibraryEntry) -> Result<()> {
    if !entry.direction.eq_ignore_ascii_case("combined") {
        bail!(
            "strategy_library only accepts combined LONG+SHORT strategies (direction='combined'), got '{}'",
            entry.direction
        );
    }

    let conn = open_connection(db_path)?;
    ensure_schema(&conn)?;

    conn.execute(
        "INSERT INTO strategy_library (
            id, symbol, interval_minutes, direction, regime,
            entry_summary, exit_summary, net_pnl, profit_factor, win_rate,
            max_drawdown_pct, trade_count, score, params_json, source,
            created_at, updated_at
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5,
            ?6, ?7, ?8, ?9, ?10,
            ?11, ?12, ?13, ?14, ?15,
            ?16, ?17
        )
        ON CONFLICT(id) DO UPDATE SET
            symbol = excluded.symbol,
            interval_minutes = excluded.interval_minutes,
            direction = excluded.direction,
            regime = excluded.regime,
            entry_summary = excluded.entry_summary,
            exit_summary = excluded.exit_summary,
            net_pnl = excluded.net_pnl,
            profit_factor = excluded.profit_factor,
            win_rate = excluded.win_rate,
            max_drawdown_pct = excluded.max_drawdown_pct,
            trade_count = excluded.trade_count,
            score = excluded.score,
            params_json = excluded.params_json,
            source = excluded.source,
            updated_at = excluded.updated_at",
        params![
            entry.id,
            entry.symbol,
            entry.interval_minutes,
            "combined",
            entry.regime,
            entry.entry_summary,
            entry.exit_summary,
            entry.net_pnl,
            entry.profit_factor,
            entry.win_rate,
            entry.max_drawdown_pct,
            entry.trade_count as i64,
            entry.score,
            entry.params_json,
            entry.source,
            entry.created_at,
            entry.updated_at,
        ],
    )
    .with_context(|| format!("upsert strategy '{}' into strategy_library", entry.id))?;
    prune_strategy_library_conn(&conn, MAX_STRATEGY_LIBRARY_ENTRIES)?;
    Ok(())
}

/// Inserts or updates a batch of strategies in `strategy_library` within a single SQLite
/// transaction, pruning once at the end to `MAX_STRATEGY_LIBRARY_ENTRIES`.
///
/// Hard Rule: rejects the batch if any entry's `direction` is not `"combined"` (case-insensitive).
pub fn upsert_strategies_batch(db_path: &Path, entries: &[StrategyLibraryEntry]) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    for entry in entries {
        if !entry.direction.eq_ignore_ascii_case("combined") {
            bail!(
                "strategy_library only accepts combined LONG+SHORT strategies (direction='combined'), got '{}'",
                entry.direction
            );
        }
    }

    let mut conn = open_connection(db_path)?;
    ensure_schema(&conn)?;
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO strategy_library (
                id, symbol, interval_minutes, direction, regime,
                entry_summary, exit_summary, net_pnl, profit_factor, win_rate,
                max_drawdown_pct, trade_count, score, params_json, source,
                created_at, updated_at
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5,
                ?6, ?7, ?8, ?9, ?10,
                ?11, ?12, ?13, ?14, ?15,
                ?16, ?17
            )
            ON CONFLICT(id) DO UPDATE SET
                symbol = excluded.symbol,
                interval_minutes = excluded.interval_minutes,
                direction = excluded.direction,
                regime = excluded.regime,
                entry_summary = excluded.entry_summary,
                exit_summary = excluded.exit_summary,
                net_pnl = excluded.net_pnl,
                profit_factor = excluded.profit_factor,
                win_rate = excluded.win_rate,
                max_drawdown_pct = excluded.max_drawdown_pct,
                trade_count = excluded.trade_count,
                score = excluded.score,
                params_json = excluded.params_json,
                source = excluded.source,
                updated_at = excluded.updated_at",
        )?;
        for entry in entries {
            stmt.execute(params![
                entry.id,
                entry.symbol,
                entry.interval_minutes,
                "combined",
                entry.regime,
                entry.entry_summary,
                entry.exit_summary,
                entry.net_pnl,
                entry.profit_factor,
                entry.win_rate,
                entry.max_drawdown_pct,
                entry.trade_count as i64,
                entry.score,
                entry.params_json,
                entry.source,
                entry.created_at,
                entry.updated_at,
            ])
            .with_context(|| format!("batch upsert strategy '{}' into strategy_library", entry.id))?;
        }
    }
    prune_strategy_library_conn(&tx, MAX_STRATEGY_LIBRARY_ENTRIES)?;
    tx.commit()?;
    Ok(())
}

fn prune_strategy_library_conn(conn: &Connection, max_entries: usize) -> Result<usize> {
    let total: i64 = conn.query_row("SELECT COUNT(*) FROM strategy_library", [], |row| {
        row.get(0)
    })?;
    if (total.max(0) as usize) <= max_entries {
        return Ok(0);
    }
    let deleted = if max_entries == 0 {
        conn.execute("DELETE FROM strategy_library", [])
            .context("prune all entries from strategy_library")?
    } else {
        conn.execute(
            "DELETE FROM strategy_library
             WHERE id NOT IN (
                 SELECT id FROM strategy_library
                 ORDER BY score DESC, updated_at DESC, id ASC
                 LIMIT ?1
             )",
            params![max_entries as i64],
        )
        .context("prune lowest-scoring entries from strategy_library")?
    };
    Ok(deleted)
}

/// Prunes `strategy_library` to retain at most `max_entries` strategies,
/// keeping the highest-scoring entries and deleting the lowest-scoring ones.
/// Returns the number of deleted rows.
pub fn prune_strategy_library(db_path: &Path, max_entries: usize) -> Result<usize> {
    let conn = open_connection(db_path)?;
    ensure_schema(&conn)?;
    prune_strategy_library_conn(&conn, max_entries)
}

fn row_to_entry(row: &rusqlite::Row<'_>) -> rusqlite::Result<StrategyLibraryEntry> {
    let trade_count_i64: i64 = row.get(11)?;
    Ok(StrategyLibraryEntry {
        id: row.get(0)?,
        symbol: row.get(1)?,
        interval_minutes: row.get(2)?,
        direction: row.get(3)?,
        regime: row.get(4)?,
        entry_summary: row.get(5)?,
        exit_summary: row.get(6)?,
        net_pnl: row.get(7)?,
        profit_factor: row.get(8)?,
        win_rate: row.get(9)?,
        max_drawdown_pct: row.get(10)?,
        trade_count: trade_count_i64.max(0) as usize,
        score: row.get(12)?,
        params_json: row.get(13)?,
        source: row.get(14)?,
        created_at: row.get(15)?,
        updated_at: row.get(16)?,
    })
}

/// Lists strategies ordered by `score DESC, updated_at DESC`, optionally filtered by `regime`.
pub fn list_strategies(
    db_path: &Path,
    regime: Option<&str>,
    limit: usize,
) -> Result<Vec<StrategyLibraryEntry>> {
    let conn = open_connection(db_path)?;
    ensure_schema(&conn)?;

    let limit_i64 = limit.max(1) as i64;
    let mut entries = Vec::new();

    if let Some(regime_filter) = regime.filter(|r| !r.trim().is_empty()) {
        let mut stmt = conn.prepare(
            "SELECT id, symbol, interval_minutes, direction, regime,
                    entry_summary, exit_summary, net_pnl, profit_factor, win_rate,
                    max_drawdown_pct, trade_count, score, params_json, source,
                    created_at, updated_at
             FROM strategy_library
             WHERE LOWER(direction) = 'combined' AND LOWER(regime) = LOWER(?1)
             ORDER BY score DESC, updated_at DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![regime_filter, limit_i64], row_to_entry)?;
        for row in rows {
            entries.push(row?);
        }
    } else {
        let mut stmt = conn.prepare(
            "SELECT id, symbol, interval_minutes, direction, regime,
                    entry_summary, exit_summary, net_pnl, profit_factor, win_rate,
                    max_drawdown_pct, trade_count, score, params_json, source,
                    created_at, updated_at
             FROM strategy_library
             WHERE LOWER(direction) = 'combined'
             ORDER BY score DESC, updated_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit_i64], row_to_entry)?;
        for row in rows {
            entries.push(row?);
        }
    }

    Ok(entries)
}

/// Lists combined strategies for a specific `interval_minutes` ordered by `score DESC, updated_at DESC`.
pub fn list_strategies_for_interval(
    db_path: &Path,
    interval_minutes: u32,
    limit: usize,
) -> Result<Vec<StrategyLibraryEntry>> {
    let conn = open_connection(db_path)?;
    ensure_schema(&conn)?;

    let limit_i64 = limit.max(1) as i64;
    let mut stmt = conn.prepare(
        "SELECT id, symbol, interval_minutes, direction, regime,
                entry_summary, exit_summary, net_pnl, profit_factor, win_rate,
                max_drawdown_pct, trade_count, score, params_json, source,
                created_at, updated_at
         FROM strategy_library
         WHERE LOWER(direction) = 'combined' AND interval_minutes = ?1
         ORDER BY score DESC, updated_at DESC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![interval_minutes, limit_i64], row_to_entry)?;
    let mut entries = Vec::new();
    for row in rows {
        entries.push(row?);
    }
    Ok(entries)
}

/// Returns the highest-scoring strategy for a given `regime` (case-insensitive).
pub fn best_strategy_for_regime(
    db_path: &Path,
    regime: &str,
) -> Result<Option<StrategyLibraryEntry>> {
    let conn = open_connection(db_path)?;
    ensure_schema(&conn)?;

    let mut stmt = conn.prepare(
        "SELECT id, symbol, interval_minutes, direction, regime,
                entry_summary, exit_summary, net_pnl, profit_factor, win_rate,
                max_drawdown_pct, trade_count, score, params_json, source,
                created_at, updated_at
         FROM strategy_library
         WHERE LOWER(direction) = 'combined' AND LOWER(regime) = LOWER(?1)
         ORDER BY score DESC, updated_at DESC
         LIMIT 1",
    )?;
    let entry = stmt
        .query_row(params![regime], row_to_entry)
        .optional()?;
    Ok(entry)
}

/// Returns the total number of entries in `strategy_library` (or `0` on error).
pub fn strategy_library_count(db_path: &Path) -> usize {
    let Ok(conn) = open_connection(db_path) else {
        return 0;
    };
    if ensure_schema(&conn).is_err() {
        return 0;
    }
    conn.query_row("SELECT COUNT(*) FROM strategy_library", [], |row| {
        row.get::<_, i64>(0)
    })
    .map(|c| c.max(0) as usize)
    .unwrap_or(0)
}

/// Resolves which `bars.sqlite3` database to read `strategy_library` from.
///
/// Prefers `local_db` only when it exists AND actually contains at least one
/// `strategy_library` row; otherwise falls back to `shared_db` so an empty
/// local DB (e.g. `live_bot/bars.sqlite3` with 0 strategies) never shadows the
/// populated shared strategy library.
pub fn resolve_strategy_library_db(local_db: &Path, shared_db: &Path) -> std::path::PathBuf {
    if local_db.exists() && strategy_library_count(local_db) > 0 {
        local_db.to_path_buf()
    } else {
        shared_db.to_path_buf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_db_path(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("tr_engine_strategy_library_{name}_{nanos}.sqlite3"))
    }

    fn sample_entry(id: &str, direction: &str, regime: &str, score: f64) -> StrategyLibraryEntry {
        StrategyLibraryEntry {
            id: id.to_string(),
            symbol: "BTCUSDT".to_string(),
            interval_minutes: 30,
            direction: direction.to_string(),
            regime: regime.to_string(),
            entry_summary: "EMA breakout".to_string(),
            exit_summary: "ATR trail".to_string(),
            net_pnl: 125.5,
            profit_factor: 1.85,
            win_rate: 62.5,
            max_drawdown_pct: 4.2,
            trade_count: 16,
            score,
            params_json: r#"{"safety_ema_fast":12,"safety_ema_slow":26}"#.to_string(),
            source: "standalone_backtester".to_string(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            updated_at: "2026-01-01T00:00:00Z".to_string(),
        }
    }

    #[test]
    fn test_upsert_and_count() {
        let db = temp_db_path("upsert_count");
        init_strategy_library(&db).unwrap();
        assert_eq!(strategy_library_count(&db), 0);

        let mut e1 = sample_entry("strat-1", "combined", "Trending Up", 1.5);
        upsert_strategy(&db, &e1).unwrap();
        assert_eq!(strategy_library_count(&db), 1);

        // Upsert with same id updates score without duplicating row
        e1.score = 2.75;
        e1.updated_at = "2026-01-02T00:00:00Z".to_string();
        upsert_strategy(&db, &e1).unwrap();
        assert_eq!(strategy_library_count(&db), 1);

        let rows = list_strategies(&db, None, 10).unwrap();
        assert_eq!(rows.len(), 1);
        assert!((rows[0].score - 2.75).abs() < 1e-9);
        assert_eq!(rows[0].updated_at, "2026-01-02T00:00:00Z");

        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn test_rejects_non_combined_direction() {
        let db = temp_db_path("combined_only");
        init_strategy_library(&db).unwrap();

        for bad_dir in ["long", "short", "LONG", "SHORT", ""] {
            let entry = sample_entry("bad", bad_dir, "Trending Up", 1.0);
            let err = upsert_strategy(&db, &entry).unwrap_err();
            assert!(
                err.to_string().contains("combined"),
                "expected combined-only error for '{bad_dir}', got: {err}"
            );
        }
        assert_eq!(strategy_library_count(&db), 0);

        // Case-insensitive "COMBINED" is accepted
        let ok_entry = sample_entry("ok", "COMBINED", "Trending Up", 1.0);
        upsert_strategy(&db, &ok_entry).unwrap();
        assert_eq!(strategy_library_count(&db), 1);

        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn test_regime_filtering_and_best_for_regime() {
        let db = temp_db_path("regime_filter");
        init_strategy_library(&db).unwrap();

        upsert_strategy(&db, &sample_entry("up-low", "combined", "Trending Up", 1.1)).unwrap();
        upsert_strategy(&db, &sample_entry("up-high", "combined", "Trending Up", 3.4)).unwrap();
        upsert_strategy(&db, &sample_entry("down-best", "combined", "Trending Down", 2.9)).unwrap();

        assert_eq!(strategy_library_count(&db), 3);

        let up_list = list_strategies(&db, Some("Trending Up"), 10).unwrap();
        assert_eq!(up_list.len(), 2);
        assert_eq!(up_list[0].id, "up-high");
        assert_eq!(up_list[1].id, "up-low");

        let best_up = best_strategy_for_regime(&db, "trending up").unwrap().unwrap();
        assert_eq!(best_up.id, "up-high");

        let best_down = best_strategy_for_regime(&db, "Trending Down").unwrap().unwrap();
        assert_eq!(best_down.id, "down-best");

        let best_none = best_strategy_for_regime(&db, "High-Vol Chop").unwrap();
        assert!(best_none.is_none());

        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn test_prune_strategy_library_keeps_highest_scores() {
        assert_eq!(MAX_STRATEGY_LIBRARY_ENTRIES, 10_000);
        let db = temp_db_path("prune_lowest");
        init_strategy_library(&db).unwrap();

        for i in 0..10 {
            let entry = sample_entry(&format!("strat-{i}"), "combined", "Trending Up", i as f64);
            upsert_strategy(&db, &entry).unwrap();
        }
        assert_eq!(strategy_library_count(&db), 10);

        // Pruning when count <= max_entries is a no-op
        let deleted_noop = prune_strategy_library(&db, 10).unwrap();
        assert_eq!(deleted_noop, 0);
        assert_eq!(strategy_library_count(&db), 10);

        // Prune to top 4: should keep scores 9, 8, 7, 6 and delete 0..=5
        let deleted = prune_strategy_library(&db, 4).unwrap();
        assert_eq!(deleted, 6);
        assert_eq!(strategy_library_count(&db), 4);

        let remaining = list_strategies(&db, None, 10).unwrap();
        let remaining_ids: Vec<&str> = remaining.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(
            remaining_ids,
            vec!["strat-9", "strat-8", "strat-7", "strat-6"]
        );

        // Prune to 0 deletes all remaining rows
        let deleted_all = prune_strategy_library(&db, 0).unwrap();
        assert_eq!(deleted_all, 4);
        assert_eq!(strategy_library_count(&db), 0);

        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn test_batch_upsert_and_list_strategies_for_interval() {
        let db = temp_db_path("batch_interval");
        init_strategy_library(&db).unwrap();

        let mut batch = Vec::new();
        for i in 0..25 {
            let mut e = sample_entry(&format!("m30-{i}"), "combined", "Trending Up", 100.0 + i as f64);
            e.interval_minutes = 30;
            batch.push(e);
        }
        let mut m5 = sample_entry("m5-best", "combined", "Trending Up", 2.5);
        m5.interval_minutes = 5;
        batch.push(m5);

        upsert_strategies_batch(&db, &batch).unwrap();
        assert_eq!(strategy_library_count(&db), 26);

        let m5_list = list_strategies_for_interval(&db, 5, 10).unwrap();
        assert_eq!(m5_list.len(), 1);
        assert_eq!(m5_list[0].id, "m5-best");

        let m30_list = list_strategies_for_interval(&db, 30, 3).unwrap();
        assert_eq!(m30_list.len(), 3);
        assert_eq!(m30_list[0].id, "m30-24");

        // Rejects batch containing non-combined direction without partial writes
        let bad = vec![sample_entry("bad-long", "long", "All", 999.0)];
        assert!(upsert_strategies_batch(&db, &bad).is_err());
        assert_eq!(strategy_library_count(&db), 26);

        let _ = std::fs::remove_file(&db);
    }

    #[test]
    fn test_resolve_strategy_library_db_avoids_empty_local_shadow() {
        let local_db = temp_db_path("resolve_local");
        let shared_db = temp_db_path("resolve_shared");
        let _ = std::fs::remove_file(&local_db);
        let _ = std::fs::remove_file(&shared_db);

        // 1. Missing local_db falls back to shared_db
        assert_eq!(resolve_strategy_library_db(&local_db, &shared_db), shared_db);

        // 2. Existing but empty local_db (0 strategies) falls back to shared_db
        init_strategy_library(&local_db).unwrap();
        upsert_strategy(&shared_db, &sample_entry("s1", "combined", "All", 1.0)).unwrap();
        assert_eq!(strategy_library_count(&local_db), 0);
        assert_eq!(resolve_strategy_library_db(&local_db, &shared_db), shared_db);

        // 3. Populated local_db is preferred over shared_db
        upsert_strategy(&local_db, &sample_entry("l1", "combined", "All", 2.0)).unwrap();
        assert_eq!(resolve_strategy_library_db(&local_db, &shared_db), local_db);

        let _ = std::fs::remove_file(&local_db);
        let _ = std::fs::remove_file(&shared_db);
    }
}
