use super::remove_quietly;
use crate::shapes::{
    is_no_entry, make_state_folder, open_regular_state_file, path_dirname, path_join, random_hex,
    RunnerPaths,
};
use rusqlite::{Connection, OpenFlags};
use std::cell::Cell;
use std::fs;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::time::Duration;

fn verify_existing_lock_file(file: &str, meta: &fs::Metadata) -> Result<(), String> {
    let ft = meta.file_type();
    if ft.is_symlink() {
        return Err(format!("{file} is a link"));
    }
    if !ft.is_file() {
        return Err(format!("{file} is not a regular file"));
    }
    if (meta.mode() & 0o077) != 0 {
        fs::set_permissions(file, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Ensures a permanent never-unlinked 0600 regular lock file exists without following symlinks or
/// FIFOs, and without opening/closing an existing SQLite lock file outside SQLite.
pub fn ensure_private_lock_file(paths: &RunnerPaths, file: &str) -> Result<(), String> {
    let dir = path_dirname(file);
    make_state_folder(paths, &dir)?;
    match fs::symlink_metadata(file) {
        Ok(meta) => return verify_existing_lock_file(file, &meta),
        Err(err) if is_no_entry(&err) => {}
        Err(err) => return Err(err.to_string()),
    }
    // Create and close a private 0600 temp file BEFORE hard-linking it to `file`, so no
    // non-SQLite descriptor referring to `file`'s inode is ever closed once `file` exists.
    let tmp = path_join(
        &dir,
        &format!(".lock-init.{}.{}.tmp", std::process::id(), random_hex(6)),
    );
    let res = (|| -> Result<(), String> {
        let (fd, st) = open_regular_state_file(&tmp, libc::O_CREAT | libc::O_EXCL | libc::O_RDWR)
            .map_err(|e| e.to_string())?;
        if (st.st_mode & 0o777) != 0o600 {
            let rc = unsafe { libc::fchmod(fd.as_raw_fd(), 0o600) };
            if rc != 0 {
                return Err(io::Error::last_os_error().to_string());
            }
        }
        drop(fd);
        match fs::hard_link(&tmp, file) {
            Ok(()) => Ok(()),
            Err(err) if err.raw_os_error() == Some(libc::EEXIST) => {
                let meta = fs::symlink_metadata(file).map_err(|e| e.to_string())?;
                verify_existing_lock_file(file, &meta)
            }
            Err(err) => Err(err.to_string()),
        }
    })();
    remove_quietly(&tmp);
    res
}

pub fn open_private_lock_connection(paths: &RunnerPaths, file: &str) -> Result<Connection, String> {
    ensure_private_lock_file(paths, file)?;
    Connection::open_with_flags(
        file,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| e.to_string())
}

/// Proof that `inbox.lock` holds an open SQLite `BEGIN IMMEDIATE` transaction.
pub struct InboxLock<'a> {
    paths: &'a RunnerPaths,
    conn: Connection,
    committed: Cell<bool>,
}

impl<'a> InboxLock<'a> {
    pub fn paths(&self) -> &'a RunnerPaths {
        self.paths
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn commit(&self) -> Result<(), String> {
        self.conn
            .execute_batch("COMMIT")
            .map_err(|e| e.to_string())?;
        self.committed.set(true);
        Ok(())
    }
}

impl Drop for InboxLock<'_> {
    fn drop(&mut self) {
        if !self.committed.get() {
            let _ = self.conn.execute_batch("ROLLBACK");
        }
    }
}

/// Serializes all local inbox filesystem and dedup-table mutations under ONE permanent never-unlinked
/// SQLite file (`<stateDir>/inbox.lock`) using `BEGIN IMMEDIATE` + `busy_timeout`.
pub fn with_inbox_lock<T, F>(paths: &RunnerPaths, lock_wait_ms: u64, step: F) -> Result<T, String>
where
    F: FnOnce(&InboxLock<'_>) -> Result<T, String>,
{
    let file = path_join(&paths.state_dir, "inbox.lock");
    let conn = open_private_lock_connection(paths, &file)?;
    conn.busy_timeout(Duration::from_millis(lock_wait_ms))
        .map_err(|e| e.to_string())?;
    conn.execute_batch("BEGIN IMMEDIATE")
        .map_err(|e| e.to_string())?;
    let lock = InboxLock {
        paths,
        conn,
        committed: Cell::new(false),
    };
    step(&lock)
}

pub(super) fn ensure_dedup_table(lock: &InboxLock<'_>) -> Result<(), String> {
    lock.conn()
        .execute_batch(
            "CREATE TABLE IF NOT EXISTS dedup_keys (
              key_hash TEXT PRIMARY KEY,
              path TEXT NOT NULL,
              expires_at_ms INTEGER NOT NULL
            )",
        )
        .map_err(|e| e.to_string())
}

pub fn prune_expired_dedup_keys(lock: &InboxLock<'_>, now_ms: i64) -> Result<(), String> {
    let conn = lock.conn();
    let exists = match conn.query_row(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dedup_keys'",
        [],
        |r| r.get::<_, i64>(0),
    ) {
        Ok(_) => true,
        Err(rusqlite::Error::QueryReturnedNoRows) => false,
        Err(e) => return Err(e.to_string()),
    };
    if !exists {
        return Ok(());
    }
    conn.execute("DELETE FROM dedup_keys WHERE expires_at_ms <= ?1", [now_ms])
        .map_err(|e| e.to_string())?;
    lock.commit()
}
