use super::codec::random_hex;
use super::model::{JsonObject, RunnerPaths};
use super::paths::{
    getuid, is_no_entry, path_basename, path_dirname, path_join, path_relative,
};
use agentkit_hook_common::is_missing_file;
use agentkit_hook_common::t3::js_trim;
use super::time::{epoch_ms, iso_time};
use serde_json::Value;
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;

pub const MAX_ERROR_LOG_BYTES: u64 = 1024 * 1024;

pub fn process_start(pid: i32) -> Option<u64> {
    if pid <= 1 {
        return None;
    }
    if Path::new("/proc/self/stat").exists() {
        let raw = fs::read(format!("/proc/{pid}/stat")).ok()?;
        let stat = String::from_utf8_lossy(&raw);
        let close = stat.rfind(')')?;
        let rest = stat.get(close + 2..)?;
        let fields: Vec<&str> = rest.split(' ').collect();
        let state = *fields.first()?;
        if state == "Z" || state == "X" {
            return None;
        }
        return fields.get(19)?.parse::<u64>().ok();
    }
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        return Some(0);
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EPERM) {
        Some(0)
    } else {
        None
    }
}

fn state_folder_chain(paths: &RunnerPaths, folder: &str) -> Result<Vec<String>, String> {
    let rel = path_relative(&paths.state_dir, folder);
    if rel == ".." || rel.starts_with("../") || rel.starts_with('/') {
        return Err(format!("{folder} is not in {}", paths.state_dir));
    }
    let mut chain = vec![paths.state_dir.clone()];
    let mut at = paths.state_dir.clone();
    for name in rel.split('/').filter(|part| !part.is_empty()) {
        at = path_join(&at, name);
        chain.push(at.clone());
    }
    Ok(chain)
}

pub fn make_state_folder(paths: &RunnerPaths, folder: &str) -> Result<(), String> {
    let chain = state_folder_chain(paths, folder)?;
    let parent = path_dirname(&paths.state_dir);
    fs::create_dir_all(&parent).map_err(|e| e.to_string())?;
    let uid = getuid();
    for at in chain {
        let c_at = CString::new(at.as_bytes()).map_err(|e| e.to_string())?;
        let rc = unsafe { libc::mkdir(c_at.as_ptr(), 0o700) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EEXIST) {
                return Err(err.to_string());
            }
        }
        let meta = fs::symlink_metadata(&at).map_err(|e| e.to_string())?;
        if !meta.is_dir() {
            return Err(format!("{at} is not a folder"));
        }
        if meta.uid() == uid && (meta.mode() & 0o077) != 0 {
            fs::set_permissions(&at, fs::Permissions::from_mode(0o700))
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub fn state_folder_exists(paths: &RunnerPaths, folder: &str) -> Result<bool, String> {
    for at in state_folder_chain(paths, folder)? {
        match fs::symlink_metadata(&at) {
            Ok(meta) => {
                if !meta.is_dir() {
                    let kind = if meta.file_type().is_symlink() {
                        "a link"
                    } else {
                        "not a folder"
                    };
                    return Err(format!("{at} is {kind}"));
                }
            }
            Err(err) if is_no_entry(&err) => return Ok(false),
            Err(err) => return Err(err.to_string()),
        }
    }
    Ok(true)
}

pub fn write_atomic(
    paths: &RunnerPaths,
    file: &str,
    bytes: &[u8],
    mode: u32,
) -> Result<(), String> {
    let dir = path_dirname(file);
    make_state_folder(paths, &dir)?;
    let base = path_basename(file);
    let temporary = path_join(
        &dir,
        &format!(".{base}.{}.{}.tmp", std::process::id(), random_hex(6)),
    );
    let res = (|| -> io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temporary)?;
        f.write_all(bytes)?;
        drop(f);
        fs::rename(&temporary, file)
    })();
    if let Err(err) = res {
        if err.raw_os_error() != Some(libc::EEXIST) {
            let _ = fs::remove_file(&temporary);
        }
        return Err(err.to_string());
    }
    Ok(())
}

pub fn write_state_file(paths: &RunnerPaths, file: &str, content: &str) -> Result<(), String> {
    write_atomic(paths, file, content.as_bytes(), 0o600)
}

pub fn open_regular_state_file(
    file: &str,
    flags: libc::c_int,
) -> Result<(OwnedFd, libc::stat), io::Error> {
    let c_path = CString::new(file.as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))?;
    let fd = unsafe {
        libc::open(
            c_path.as_ptr(),
            flags | libc::O_NOFOLLOW | libc::O_NONBLOCK,
            0o600 as libc::c_uint,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    let rc = unsafe { libc::fstat(owned.as_raw_fd(), st.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let st = unsafe { st.assume_init() };
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Err(io::Error::other(format!("{file} is not a regular file")));
    }
    Ok((owned, st))
}

#[derive(Debug)]
pub enum StateReadError {
    NotRegular(String),
    Other(String),
}

impl StateReadError {
    pub fn into_message(self) -> String {
        match self {
            StateReadError::NotRegular(s) | StateReadError::Other(s) => s,
        }
    }
}

pub fn is_non_regular_io_error(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::ELOOP)
            | Some(libc::EMLINK)
            | Some(libc::EISDIR)
            | Some(libc::ENXIO)
            | Some(libc::EOPNOTSUPP)
    )
}

pub fn read_state_file_typed(
    paths: &RunnerPaths,
    file: &str,
) -> Result<Option<String>, StateReadError> {
    if !state_folder_exists(paths, &path_dirname(file)).map_err(StateReadError::Other)? {
        return Ok(None);
    }
    let (fd, _) = match open_regular_state_file(file, libc::O_RDONLY) {
        Ok(opened) => opened,
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err)
            if is_non_regular_io_error(&err)
                || err.to_string() == format!("{file} is not a regular file") =>
        {
            return Err(StateReadError::NotRegular(err.to_string()));
        }
        Err(err) => return Err(StateReadError::Other(err.to_string())),
    };
    let mut f = File::from(fd);
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)
        .map_err(|e| StateReadError::Other(e.to_string()))?;
    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

pub fn read_state_file(paths: &RunnerPaths, file: &str) -> Result<Option<String>, String> {
    read_state_file_typed(paths, file).map_err(StateReadError::into_message)
}

pub fn error_log_path(paths: &RunnerPaths) -> String {
    path_join(&paths.state_dir, "errors.jsonl")
}

pub fn error_log_lines(paths: &RunnerPaths) -> Vec<String> {
    match read_state_file(paths, &error_log_path(paths)) {
        Ok(Some(text)) => text
            .split('\n')
            .filter(|line| !js_trim(line).is_empty())
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

pub fn log_error(paths: &RunnerPaths, record: JsonObject) {
    let _ = (|| -> Result<(), String> {
        let file = error_log_path(paths);
        make_state_folder(paths, &paths.state_dir)?;
        let uid = getuid();
        if let Ok(meta) = fs::symlink_metadata(&file) {
            if meta.is_file() && meta.len() > MAX_ERROR_LOG_BYTES {
                if meta.uid() == uid && (meta.mode() & 0o077) != 0 {
                    fs::set_permissions(&file, fs::Permissions::from_mode(0o600))
                        .map_err(|e| e.to_string())?;
                }
                fs::rename(&file, format!("{file}.1")).map_err(|e| e.to_string())?;
            }
        }
        let (fd, st) =
            open_regular_state_file(&file, libc::O_WRONLY | libc::O_APPEND | libc::O_CREAT)
                .map_err(|e| e.to_string())?;
        if st.st_uid == uid && (st.st_mode & 0o077) != 0 {
            let rc = unsafe { libc::fchmod(fd.as_raw_fd(), 0o600) };
            if rc != 0 {
                return Err(io::Error::last_os_error().to_string());
            }
        }
        let mut full = JsonObject::new();
        full.insert("time".to_string(), Value::String(iso_time(epoch_ms())));
        for (k, v) in record {
            full.insert(k, v);
        }
        let mut line = serde_json::to_string(&Value::Object(full)).map_err(|e| e.to_string())?;
        line.push('\n');
        let mut f = File::from(fd);
        f.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        Ok(())
    })();
}

pub fn or_logged<T, F>(
    paths: &RunnerPaths,
    record: JsonObject,
    what: &str,
    step: F,
    fallback: T,
) -> T
where
    F: FnOnce() -> Result<T, String>,
{
    match step() {
        Ok(value) => value,
        Err(cause) => {
            let mut full = record;
            full.insert(
                "problem".to_string(),
                Value::String(format!("{what}: {cause}")),
            );
            log_error(paths, full);
            fallback
        }
    }
}
