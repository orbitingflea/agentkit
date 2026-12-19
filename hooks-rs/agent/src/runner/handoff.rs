use crate::adapters::SessionEvent;
use crate::shapes::{
    epoch_ms, getuid, iso_time, log_error, make_state_folder, path_join, path_relative, random_hex,
    slice_utf16_safe, utf16_len, Agent, HookEventName, JsonObject, RunnerPaths,
};
use serde_json::Value;
use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

const HANDOFF_MAX_AGE_MS: i64 = 24 * 60 * 60 * 1000;

pub fn inline_context_limit(agent: Agent) -> usize {
    match agent {
        Agent::Claude => 10_000,
        Agent::Codex | Agent::Agy => 64_000,
    }
}

fn assert_owned_private_dir(dir: &str) -> Result<(), String> {
    let uid = getuid();
    let meta = fs::symlink_metadata(dir).map_err(|e| e.to_string())?;
    if !meta.is_dir() {
        return Err(format!("{dir} is not a folder"));
    }
    if meta.uid() != uid {
        return Err(format!("{dir} is owned by another user"));
    }
    if (meta.mode() & 0o777) != 0o700 {
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn ensure_state_handoff_dir(paths: &RunnerPaths, dir: &str) -> Result<String, String> {
    make_state_folder(paths, dir)?;
    assert_owned_private_dir(&paths.state_dir)?;
    assert_owned_private_dir(dir)?;
    Ok(dir.to_string())
}

fn ensure_tmp_handoff_dir(dir: &str) -> Result<String, String> {
    let c_dir = CString::new(dir.as_bytes()).map_err(|e| e.to_string())?;
    let rc = unsafe { libc::mkdir(c_dir.as_ptr(), 0o700) };
    if rc != 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EEXIST) {
            return Err(err.to_string());
        }
    }
    assert_owned_private_dir(dir)?;
    Ok(dir.to_string())
}

fn prune_old_handoff_files(dir: &str, now_ms: i64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".txt") {
            continue;
        }
        let path = path_join(dir, &name);
        if let Ok(meta) = fs::symlink_metadata(&path) {
            let mtime_ms = meta.mtime() * 1000 + meta.mtime_nsec() / 1_000_000;
            if meta.is_file() && now_ms - mtime_ms > HANDOFF_MAX_AGE_MS {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

fn write_handoff_into(
    dir: &str,
    agent: Agent,
    event: HookEventName,
    content: &str,
) -> Result<String, String> {
    let now_ms = epoch_ms();
    prune_old_handoff_files(dir, now_ms);
    let stamp = iso_time(now_ms).replace([':', '.'], "-");
    let file = path_join(
        dir,
        &format!(
            "{}-{}-{}-{}.txt",
            agent.as_str(),
            event.as_str(),
            stamp,
            random_hex(6)
        ),
    );
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&file)
        .map_err(|e| e.to_string())?;
    if let Err(err) = f.write_all(content.as_bytes()) {
        let _ = fs::remove_file(&file);
        return Err(err.to_string());
    }
    Ok(file)
}

fn write_handoff_file(
    agent: Agent,
    event: HookEventName,
    content: &str,
    paths: &RunnerPaths,
) -> Result<String, String> {
    let dir = &paths.handoff_dir;
    let rel = path_relative(&paths.state_dir, dir);
    let in_state = rel != ".." && !rel.starts_with("../") && !rel.starts_with('/');
    if in_state {
        let ready = ensure_state_handoff_dir(paths, dir)?;
        return write_handoff_into(&ready, agent, event, content);
    }
    match ensure_tmp_handoff_dir(dir).and_then(|d| write_handoff_into(&d, agent, event, content)) {
        Ok(file) => Ok(file),
        Err(_) => {
            let fallback = path_join(&paths.state_dir, "context");
            let ready = ensure_state_handoff_dir(paths, &fallback)?;
            write_handoff_into(&ready, agent, event, content)
        }
    }
}

pub fn fit_whole(event: &SessionEvent, context: &str, paths: &RunnerPaths) -> Option<String> {
    let limit = inline_context_limit(event.agent);
    let len = utf16_len(context);
    if len <= limit {
        return Some(context.to_string());
    }
    match write_handoff_file(event.agent, event.event, context, paths) {
        Ok(file) => {
            let notice = format!(
                "\n[agentkit: hook context ({len} chars) exceeded the {limit}-char {} limit; full context written to {file}. Read that file for the rest.]",
                event.agent.as_str()
            );
            let keep = limit as isize - utf16_len(&notice) as isize;
            Some(format!("{}{notice}", slice_utf16_safe(context, keep)))
        }
        Err(cause) => {
            let mut record = JsonObject::new();
            record.insert(
                "agent".to_string(),
                Value::String(event.agent.as_str().to_string()),
            );
            record.insert(
                "event".to_string(),
                Value::String(event.event.as_str().to_string()),
            );
            record.insert(
                "session_id".to_string(),
                Value::String(event.session_id.clone()),
            );
            record.insert(
                "problem".to_string(),
                Value::String(format!("could not write context handoff file: {cause}")),
            );
            log_error(paths, record);
            None
        }
    }
}

pub fn fit_context(event: &SessionEvent, context: &str, paths: &RunnerPaths) -> String {
    if let Some(whole) = fit_whole(event, context, paths) {
        return whole;
    }
    let limit = inline_context_limit(event.agent);
    let fallback = format!(
        "\n[agentkit: hook context was cut at {limit} characters; could not write handoff file]"
    );
    let keep = limit as isize - utf16_len(&fallback) as isize;
    format!("{}{fallback}", slice_utf16_safe(context, keep))
}
