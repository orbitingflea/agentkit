use crate::shapes::{is_no_entry, make_state_folder, path_join, RunnerPaths};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::time::Duration;

const KEYS_FILE: &str = "inbox-keys.sqlite";
const BUSY_WAIT: Duration = Duration::from_secs(5);

pub(crate) fn keys_file(paths: &RunnerPaths) -> String {
    path_join(&paths.state_dir, KEYS_FILE)
}

/// The idempotency keys of recent posts. The inbox lock orders the posts that share a key.
pub(super) struct PostKeys(Connection);

impl PostKeys {
    pub(super) fn open(paths: &RunnerPaths) -> Result<Self, String> {
        let file = keys_file(paths);
        make_state_folder(paths, &paths.state_dir)?;
        match fs::symlink_metadata(&file) {
            Ok(meta) if !meta.is_file() => return Err(format!("{file} is not a regular file")),
            Err(err) if !is_no_entry(&err) => return Err(err.to_string()),
            _ => {}
        }
        let conn = (|| {
            let conn = Connection::open_with_flags(
                &file,
                OpenFlags::SQLITE_OPEN_READ_WRITE
                    | OpenFlags::SQLITE_OPEN_CREATE
                    | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            conn.busy_timeout(BUSY_WAIT)?;
            conn.execute_batch(
                "CREATE TABLE IF NOT EXISTS dedup_keys (
                  key_hash TEXT PRIMARY KEY,
                  path TEXT NOT NULL,
                  expires_at_ms INTEGER NOT NULL
                )",
            )?;
            Ok(conn)
        })()
        .map_err(|e: rusqlite::Error| e.to_string())?;
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
        Ok(Self(conn))
    }

    /// The message path that an unexpired post with this key returned.
    pub(super) fn path_of(&self, key_hash: &str, now_ms: i64) -> Result<Option<String>, String> {
        self.0
            .query_row(
                "SELECT path FROM dedup_keys WHERE key_hash = ?1 AND expires_at_ms > ?2",
                params![key_hash, now_ms],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    pub(super) fn remember(
        &self,
        key_hash: &str,
        path: &str,
        expires_at_ms: i64,
    ) -> Result<(), String> {
        self.0
            .execute(
                "INSERT OR REPLACE INTO dedup_keys (key_hash, path, expires_at_ms) VALUES (?1, ?2, ?3)",
                params![key_hash, path, expires_at_ms],
            )
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

pub(crate) fn prune_expired_keys(paths: &RunnerPaths, now_ms: i64) -> Result<(), String> {
    PostKeys::open(paths)?
        .0
        .execute("DELETE FROM dedup_keys WHERE expires_at_ms <= ?1", [now_ms])
        .map(|_| ())
        .map_err(|e| e.to_string())
}
