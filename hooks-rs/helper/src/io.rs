use std::ffi::CString;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const OPEN_SAFE_FLAGS: libc::c_int = libc::O_NONBLOCK | libc::O_NOFOLLOW | libc::O_CLOEXEC;
const CREATE_EXCL_FLAGS: libc::c_int =
    libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | OPEN_SAFE_FLAGS;

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn random_hex(n_bytes: usize) -> String {
    let mut buf = vec![0u8; n_bytes];
    if let Ok(mut f) = File::open("/dev/urandom") {
        if f.read_exact(&mut buf).is_ok() {
            return hex_encode(&buf);
        }
    }
    let mut state = now_epoch_nanos() ^ u128::from(std::process::id());
    for byte in &mut buf {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        *byte = (state >> 24) as u8;
    }
    hex_encode(&buf)
}

pub(crate) fn now_epoch_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

fn path_to_cstring(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))
}

/// Open `path` with `O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC` and verify `S_ISREG`.
pub fn open_regular(
    path: &Path,
    flags: libc::c_int,
    mode: libc::mode_t,
) -> io::Result<(File, libc::stat)> {
    let cpath = path_to_cstring(path)?;
    // SAFETY: cpath is a valid NUL-terminated path; mode is passed as c_uint per POSIX open(2).
    let fd = unsafe {
        libc::open(
            cpath.as_ptr(),
            flags | OPEN_SAFE_FLAGS,
            mode as libc::c_uint,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd is a freshly opened, exclusively owned file descriptor.
    let file = unsafe { File::from_raw_fd(fd) };
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: fstat on valid open fd writes into initialized MaybeUninit buffer.
    if unsafe { libc::fstat(file.as_raw_fd(), st.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fstat succeeded and initialized st.
    let st = unsafe { st.assume_init() };
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }
    Ok((file, st))
}

pub(crate) fn read_regular_to_string(path: &Path) -> io::Result<String> {
    let (mut file, _) = open_regular(path, libc::O_RDONLY, 0)?;
    let mut out = String::new();
    file.read_to_string(&mut out)?;
    Ok(out)
}

/// Atomically write `bytes` to `path` via a unique `O_EXCL` temp file and `fsync` + `rename`.
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("event.json");
    let pid = std::process::id();

    let mut created: Option<(File, PathBuf)> = None;
    for _ in 0..8 {
        let tmp = parent.join(format!(".{fname}.{pid}.{}.tmp", random_hex(6)));
        let ctmp = path_to_cstring(&tmp)?;
        // SAFETY: ctmp is NUL-terminated and O_CREAT|O_EXCL creates a fresh regular file with 0600.
        let fd = unsafe { libc::open(ctmp.as_ptr(), CREATE_EXCL_FLAGS, 0o600 as libc::c_uint) };
        if fd >= 0 {
            // SAFETY: fd is a freshly opened, exclusively owned descriptor.
            created = Some((unsafe { File::from_raw_fd(fd) }, tmp));
            break;
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::AlreadyExists {
            continue;
        }
        return Err(err);
    }
    let Some((mut fh, tmp)) = created else {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "failed to create unique temp file",
        ));
    };

    let res = (|| -> io::Result<()> {
        fh.write_all(bytes)?;
        fh.sync_all()?;
        drop(fh);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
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

/// Enqueue raw event JSON into `queue_dir`, retrying once on `ENOENT` against concurrent prune.
pub fn enqueue_bytes(queue_dir: &Path, raw: &[u8]) -> io::Result<PathBuf> {
    enqueue_bytes_with(queue_dir, raw, |_| {})
}

fn try_probe_lock_with<F>(root: &Path, after_flock: F) -> bool
where
    F: FnOnce(),
{
    let lock_path = root.join("lock");
    let Ok((file, fd_st)) = open_regular(
        &lock_path,
        libc::O_WRONLY | libc::O_CREAT | libc::O_APPEND,
        0o600,
    ) else {
        return false;
    };
    // SAFETY: flock on a valid open file descriptor with LOCK_EX | LOCK_NB.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        return false;
    }
    after_flock();
    let Ok(cpath) = path_to_cstring(&lock_path) else {
        return false;
    };
    let mut path_st = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: lstat on valid NUL-terminated path writes into path_st without following symlinks.
    if unsafe { libc::lstat(cpath.as_ptr(), path_st.as_mut_ptr()) } != 0 {
        return false;
    }
    // SAFETY: lstat succeeded and initialized path_st.
    let path_st = unsafe { path_st.assume_init() };
    let matches = (path_st.st_mode & libc::S_IFMT) == libc::S_IFREG
        && path_st.st_ino == fd_st.st_ino
        && path_st.st_dev == fd_st.st_dev;
    // Lock releases when `file` drops here (matching Python `with r.lock() as got: pass`).
    drop(file);
    matches
}

pub fn try_probe_lock(root: &Path) -> bool {
    try_probe_lock_with(root, || {})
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
