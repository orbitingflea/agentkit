use super::inbox_root;
use crate::shapes::{is_no_entry, make_state_folder, state_folder_exists, RunnerPaths};
use std::fs::{self, DirBuilder, File, OpenOptions, TryLockError};
use std::io;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::time::{Duration, Instant};

const LOCK_WAIT: Duration = Duration::from_secs(5);
const RETRY_AFTER: Duration = Duration::from_millis(5);

pub(crate) enum FolderLock {
    /// Locked until the file closes, also when the process dies.
    Held(File),
    Busy,
    Gone,
}

/// Tries once to `flock` a state folder itself, so the lock needs no file of its own.
pub(crate) fn try_lock_folder(paths: &RunnerPaths, dir: &str) -> Result<FolderLock, String> {
    if !state_folder_exists(paths, dir)? {
        return Ok(FolderLock::Gone);
    }
    let opened = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(dir);
    let folder = match opened {
        Ok(folder) => folder,
        Err(err) if is_no_entry(&err) => return Ok(FolderLock::Gone),
        Err(err) => return Err(err.to_string()),
    };
    match folder.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(FolderLock::Busy),
        Err(TryLockError::Error(err)) => return Err(err.to_string()),
    }
    // The last holder may have removed the folder between the open and the lock.
    let locked = folder.metadata().map_err(|e| e.to_string())?;
    match fs::symlink_metadata(dir) {
        Ok(now) if (now.dev(), now.ino()) == (locked.dev(), locked.ino()) => {
            Ok(FolderLock::Held(folder))
        }
        Ok(_) => Ok(FolderLock::Busy),
        Err(err) if is_no_entry(&err) => Ok(FolderLock::Gone),
        Err(err) => Err(err.to_string()),
    }
}

/// The right to change the files of one inbox folder.
pub(crate) struct InboxLock<'a> {
    paths: &'a RunnerPaths,
    dir: &'a str,
    _folder: File,
}

impl<'a> InboxLock<'a> {
    pub fn paths(&self) -> &'a RunnerPaths {
        self.paths
    }

    pub fn dir(&self) -> &'a str {
        self.dir
    }
}

/// Locks an inbox if it exists and no one else holds it.
pub(super) fn try_lock_inbox<'a>(
    paths: &'a RunnerPaths,
    dir: &'a str,
) -> Result<Option<InboxLock<'a>>, String> {
    Ok(match try_lock_folder(paths, dir)? {
        FolderLock::Held(folder) => Some(InboxLock {
            paths,
            dir,
            _folder: folder,
        }),
        FolderLock::Busy | FolderLock::Gone => None,
    })
}

/// Waits for the lock of an inbox. `None` when the inbox does not exist.
pub(crate) fn lock_inbox<'a>(
    paths: &'a RunnerPaths,
    dir: &'a str,
) -> Result<Option<InboxLock<'a>>, String> {
    let deadline = Instant::now() + LOCK_WAIT;
    loop {
        match try_lock_folder(paths, dir)? {
            FolderLock::Held(folder) => {
                return Ok(Some(InboxLock {
                    paths,
                    dir,
                    _folder: folder,
                }))
            }
            FolderLock::Gone => return Ok(None),
            FolderLock::Busy if Instant::now() >= deadline => {
                return Err(format!("{dir} is locked by another process"));
            }
            FolderLock::Busy => std::thread::sleep(RETRY_AFTER),
        }
    }
}

/// Waits for the lock of an inbox and creates the inbox when it does not exist.
pub(super) fn create_and_lock_inbox<'a>(
    paths: &'a RunnerPaths,
    dir: &'a str,
) -> Result<InboxLock<'a>, String> {
    make_state_folder(paths, &inbox_root(paths))?;
    loop {
        match DirBuilder::new().mode(0o700).create(dir) {
            Err(err) if err.kind() != io::ErrorKind::AlreadyExists => return Err(err.to_string()),
            _ => {}
        }
        if let Some(lock) = lock_inbox(paths, dir)? {
            make_state_folder(paths, dir)?;
            return Ok(lock);
        }
    }
}
