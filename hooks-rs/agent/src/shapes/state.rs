use super::codec::random_hex;
use super::model::{JsonObject, RunnerPaths};
use super::paths::{getuid, is_no_entry, path_basename, path_dirname, path_join, path_relative};
use super::time::{epoch_ms, iso_time};
use agentkit_hook_common::files::{is_not_regular_file_error, open_regular};
use agentkit_hook_common::is_missing_file;
use agentkit_hook_common::t3::js_trim;
use serde_json::Value;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;

pub(crate) const MAX_ERROR_LOG_BYTES: u64 = 1024 * 1024;

pub(crate) fn process_start(pid: i32) -> Option<u64> {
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

fn require_folder(at: &str, meta: &fs::Metadata) -> Result<(), String> {
    if meta.is_dir() {
        return Ok(());
    }
    let kind = if meta.file_type().is_symlink() {
        "a link"
    } else {
        "not a folder"
    };
    Err(format!("{at} is {kind}"))
}

/// Makes a folder that only its owner can use, or keeps the entry that is there.
pub(crate) fn make_private_folder(path: &str) -> io::Result<()> {
    match DirBuilder::new().mode(0o700).create(path) {
        Err(err) if err.kind() != io::ErrorKind::AlreadyExists => Err(err),
        _ => Ok(()),
    }
}

/// Makes a new file with this content. A failed write leaves no file.
pub(crate) fn write_new_file(path: &str, bytes: &[u8], mode: u32) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(path)?;
    file.write_all(bytes).inspect_err(|_| {
        let _ = fs::remove_file(path);
    })
}

pub(crate) fn make_state_folder(paths: &RunnerPaths, folder: &str) -> Result<(), String> {
    let chain = state_folder_chain(paths, folder)?;
    let parent = path_dirname(&paths.state_dir);
    fs::create_dir_all(&parent).map_err(|e| e.to_string())?;
    let uid = getuid();
    for at in chain {
        make_private_folder(&at).map_err(|e| e.to_string())?;
        let meta = fs::symlink_metadata(&at).map_err(|e| e.to_string())?;
        require_folder(&at, &meta)?;
        if meta.uid() == uid && (meta.mode() & 0o077) != 0 {
            fs::set_permissions(&at, fs::Permissions::from_mode(0o700))
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub(crate) fn state_folder_exists(paths: &RunnerPaths, folder: &str) -> Result<bool, String> {
    for at in state_folder_chain(paths, folder)? {
        match fs::symlink_metadata(&at) {
            Ok(meta) => require_folder(&at, &meta)?,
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
    write_new_file(&temporary, bytes, mode).map_err(|e| e.to_string())?;
    fs::rename(&temporary, file).map_err(|err| {
        let _ = fs::remove_file(&temporary);
        err.to_string()
    })
}

pub fn write_state_file(paths: &RunnerPaths, file: &str, content: &str) -> Result<(), String> {
    write_atomic(paths, file, content.as_bytes(), 0o600)
}

#[derive(Debug)]
pub(crate) enum StateReadError {
    NotRegular(String),
    Other(String),
}

impl StateReadError {
    pub(crate) fn into_message(self) -> String {
        match self {
            StateReadError::NotRegular(s) | StateReadError::Other(s) => s,
        }
    }
}

fn is_non_regular_io_error(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::ELOOP)
            | Some(libc::EMLINK)
            | Some(libc::EISDIR)
            | Some(libc::ENXIO)
            | Some(libc::EOPNOTSUPP)
    )
}

pub(crate) fn read_state_file_typed(
    paths: &RunnerPaths,
    file: &str,
) -> Result<Option<String>, StateReadError> {
    if !state_folder_exists(paths, &path_dirname(file)).map_err(StateReadError::Other)? {
        return Ok(None);
    }
    let (mut f, _) = match open_regular(file, OpenOptions::new().read(true)) {
        Ok(opened) => opened,
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) if is_non_regular_io_error(&err) || is_not_regular_file_error(&err) => {
            return Err(StateReadError::NotRegular(err.to_string()));
        }
        Err(err) => return Err(StateReadError::Other(err.to_string())),
    };
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)
        .map_err(|e| StateReadError::Other(e.to_string()))?;
    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

pub fn read_state_file(paths: &RunnerPaths, file: &str) -> Result<Option<String>, String> {
    read_state_file_typed(paths, file).map_err(StateReadError::into_message)
}

pub(crate) fn error_log_path(paths: &RunnerPaths) -> String {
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

/// A log record with these fields, in this order.
pub(crate) fn log_record<'a>(fields: impl IntoIterator<Item = (&'a str, &'a str)>) -> JsonObject {
    fields
        .into_iter()
        .map(|(key, text)| (key.to_string(), Value::from(text)))
        .collect()
}

pub(crate) fn log_error(paths: &RunnerPaths, record: JsonObject) {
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
        let mut append = OpenOptions::new();
        append.append(true).create(true).mode(0o600);
        let (mut f, meta) = open_regular(&file, &mut append).map_err(|e| e.to_string())?;
        if meta.uid() == uid && (meta.mode() & 0o077) != 0 {
            f.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(|e| e.to_string())?;
        }
        let mut full = JsonObject::new();
        full.insert("time".to_string(), Value::String(iso_time(epoch_ms())));
        for (k, v) in record {
            full.insert(k, v);
        }
        let mut line = serde_json::to_string(&Value::Object(full)).map_err(|e| e.to_string())?;
        line.push('\n');
        f.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        Ok(())
    })();
}

pub(crate) fn or_logged<T, F>(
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
