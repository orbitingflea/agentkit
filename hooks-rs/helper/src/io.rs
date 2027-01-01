use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agentkit_hook_common::files::{open_regular, random_hex};

/// How long a claimed worker slot waits for its worker. `helper/_workers.py` has the same value.
const CLAIM: Duration = Duration::from_secs(30);

fn now_epoch_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

pub(crate) fn read_regular_to_string(path: &Path) -> io::Result<String> {
    let (mut file, _) = open_regular(path, OpenOptions::new().read(true))?;
    let mut out = String::new();
    file.read_to_string(&mut out)?;
    Ok(out)
}

/// Writes `bytes` to a new file beside `path`, then renames it to `path`.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("event.json");
    let tmp = parent.join(format!(
        ".{fname}.{}.{}.tmp",
        std::process::id(),
        random_hex(6)
    ));
    let mut fh = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    let res = fh
        .write_all(bytes)
        .and_then(|()| fh.sync_all())
        .and_then(|()| fs::rename(&tmp, path));
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

fn enqueue_bytes_with<F>(queue_dir: &Path, raw: &[u8], mut before_write: F) -> io::Result<PathBuf>
where
    F: FnMut(usize),
{
    for attempt in 0..2 {
        match fs::create_dir_all(queue_dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound && attempt == 0 => continue,
            Err(e) => return Err(e),
        }
        before_write(attempt);
        let name = format!(
            "{}.{}.{}.json",
            now_epoch_nanos(),
            std::process::id(),
            random_hex(4)
        );
        let dest = queue_dir.join(name);
        match atomic_write_bytes(&dest, raw) {
            Ok(()) => return Ok(dest),
            Err(e) if e.kind() == io::ErrorKind::NotFound && attempt == 0 => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        "enqueue retry exhausted",
    ))
}

/// Adds a session folder to the index of folders that `agentkit helper sweep` visits.
pub(crate) fn mark_active(state_home: &Path, session: &str) -> io::Result<()> {
    let index = state_home.join("active");
    fs::create_dir_all(&index)?;
    open_regular(
        index.join(session),
        OpenOptions::new().append(true).create(true).mode(0o600),
    )
    .map(drop)
}

/// Enqueue raw event JSON into `queue_dir`, retrying once on `ENOENT` against concurrent prune.
pub fn enqueue_bytes(queue_dir: &Path, raw: &[u8]) -> io::Result<PathBuf> {
    enqueue_bytes_with(queue_dir, raw, |_| {})
}

fn try_probe_lock_with<F>(root: &Path, after_flock: F) -> bool
where
    F: FnOnce(),
{
    let lock_path = root.join("lock");
    let Ok((file, locked)) = open_regular(
        &lock_path,
        OpenOptions::new().append(true).create(true).mode(0o600),
    ) else {
        return false;
    };
    // SAFETY: the file is open for the whole call.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return false;
    }
    after_flock();
    fs::symlink_metadata(&lock_path)
        .is_ok_and(|now| now.ino() == locked.ino() && now.dev() == locked.dev())
}

/// Whether no worker holds the lock of this helper folder.
pub fn try_probe_lock(root: &Path) -> bool {
    try_probe_lock_with(root, || {})
}

fn is_claimed(meta: &fs::Metadata) -> bool {
    meta.modified()
        .is_ok_and(|at| at.elapsed().is_ok_and(|age| age < CLAIM))
}

fn claim(path: &Path) -> io::Result<bool> {
    let mut new = OpenOptions::new();
    match open_regular(path, new.write(true).create_new(true).mode(0o600)) {
        Ok(_) => return Ok(true),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
        Err(err) => return Err(err),
    }
    // Do not lock a claimed slot, because its worker can need it at this moment.
    if is_claimed(&fs::symlink_metadata(path)?) {
        return Ok(false);
    }
    let (file, _) = open_regular(path, OpenOptions::new().append(true))?;
    // SAFETY: the file is open for the whole call.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0
        || is_claimed(&file.metadata()?)
    {
        return Ok(false);
    }
    file.set_modified(SystemTime::now())?;
    Ok(true)
}

/// Claims up to `wanted` free worker slots for workers that start now. A limit of 0 means no limit.
///
/// The modification time of a slot file is the time of its claim. A worker clears it.
pub(crate) fn claim_workers(state_home: &Path, cap: usize, wanted: usize) -> usize {
    if cap == 0 || wanted == 0 {
        return wanted;
    }
    let slots = state_home.join("workers");
    let made = fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&slots);
    if made.is_err() {
        return 0;
    }
    (0..cap)
        .filter(|slot| claim(&slots.join(format!("slot-{slot}.lock"))).unwrap_or(false))
        .take(wanted)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            now_epoch_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn enqueue_bytes_retries_once_on_enoent_from_concurrent_rmdir() {
        let tmp = temp_root("agentkit-helper-io-enq-retry");
        let root = tmp.join("sess/light");
        let q = root.join("queue");
        let mut attempts = 0usize;

        let dest = enqueue_bytes_with(&q, br#"{"event":"Stop"}"#, |attempt| {
            attempts += 1;
            if attempt == 0 {
                fs::remove_dir(&q).unwrap();
                fs::remove_dir(&root).unwrap();
            }
        })
        .unwrap();

        assert_eq!(attempts, 2);
        assert_eq!(fs::read_to_string(&dest).unwrap(), r#"{"event":"Stop"}"#);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn try_probe_lock_rejects_unlinked_and_replaced_inode_after_flock() {
        let tmp = temp_root("agentkit-helper-io-lock-ino");
        let lock_path = tmp.join("lock");

        // Unlinked between flock and lstat -> false.
        let got_unlinked = try_probe_lock_with(&tmp, || {
            fs::remove_file(&lock_path).unwrap();
        });
        assert!(!got_unlinked);

        // Replaced with a different inode between flock and lstat -> false.
        let got_replaced = try_probe_lock_with(&tmp, || {
            fs::remove_file(&lock_path).unwrap();
            fs::write(&lock_path, "new-inode").unwrap();
        });
        assert!(!got_replaced);

        // Unchanged inode -> true.
        assert!(try_probe_lock(&tmp));
        let _ = fs::remove_dir_all(&tmp);
    }
}
