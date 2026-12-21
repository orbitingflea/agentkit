use crate::shapes::{
    epoch_ms, log_error, or_logged, path_join, path_join3, read_state_file, safe_name,
    sanitize_utf16_name, state_folder_exists, write_state_file, JsonObject, RunnerPaths,
};
use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::is_missing_file;
use serde_json::Value;
use std::fs;
use std::os::unix::fs::MetadataExt;

const AGY_STATE_MAX_AGE_MS: i64 = 14 * 24 * 60 * 60 * 1000;
pub(super) const AGY_STATE_PROBLEM: &str = "the agy state could not be read or written";

fn agy_state_dir(paths: &RunnerPaths, conversation_id: &str) -> String {
    path_join3(&paths.state_dir, "agy", &safe_name(conversation_id))
}

pub(super) fn load_agy_cursor(paths: &RunnerPaths, conversation_id: &str) -> Option<i64> {
    let file = path_join(&agy_state_dir(paths, conversation_id), "cursor.json");
    let text = read_state_file(paths, &file).ok()??;
    let Value::Object(obj) = parse_json_unbounded(&text).ok()? else {
        return None;
    };
    obj.get("step").and_then(|v| {
        v.as_i64()
            .or_else(|| v.as_f64().filter(|f| f.is_finite()).map(|f| f as i64))
    })
}

pub(super) fn save_agy_cursor(
    paths: &RunnerPaths,
    conversation_id: &str,
    step: i64,
) -> Result<(), String> {
    let file = path_join(&agy_state_dir(paths, conversation_id), "cursor.json");
    write_state_file(paths, &file, &format!("{{\"step\":{step}}}"))
}

pub(super) fn put_agy_pending(
    paths: &RunnerPaths,
    conversation_id: &str,
    step_index: i64,
    tool_use_id: &str,
    context: &str,
) -> Result<(), String> {
    let raw_idx = step_index.to_string();
    let padded_idx = if raw_idx.len() >= 8 {
        raw_idx
    } else {
        format!("{}{raw_idx}", "0".repeat(8 - raw_idx.len()))
    };
    let clean_id = sanitize_utf16_name(tool_use_id);
    let name = format!("{padded_idx}-{clean_id}.txt");
    let file = path_join3(&agy_state_dir(paths, conversation_id), "pending", &name);
    write_state_file(paths, &file, context)
}

pub(super) fn take_agy_pending(
    paths: &RunnerPaths,
    conversation_id: &str,
    record: &JsonObject,
) -> Vec<String> {
    let folder = path_join(&agy_state_dir(paths, conversation_id), "pending");
    let exists = or_logged(
        paths,
        record.clone(),
        AGY_STATE_PROBLEM,
        || state_folder_exists(paths, &folder),
        false,
    );
    if !exists {
        return Vec::new();
    }
    let mut names: Vec<String> = or_logged(
        paths,
        record.clone(),
        AGY_STATE_PROBLEM,
        || match fs::read_dir(&folder) {
            Ok(entries) => Ok(entries
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|name| name.ends_with(".txt"))
                .collect()),
            Err(err) if is_missing_file(&err) => Ok(Vec::new()),
            Err(err) => Err(err.to_string()),
        },
        Vec::new(),
    );
    names.sort();
    let mut contexts = Vec::new();
    for name in names {
        let file = path_join(&folder, &name);
        let context = or_logged(
            paths,
            record.clone(),
            AGY_STATE_PROBLEM,
            || read_state_file(paths, &file),
            None,
        );
        let Some(ctx) = context else {
            continue;
        };
        match fs::remove_file(&file) {
            Ok(()) => contexts.push(ctx),
            Err(err) if is_missing_file(&err) => {}
            Err(err) => {
                let mut rec = record.clone();
                rec.insert(
                    "problem".to_string(),
                    Value::String(format!("{AGY_STATE_PROBLEM}: {err}")),
                );
                log_error(paths, rec);
            }
        }
    }
    contexts
}

pub(super) fn drop_old_agy_state(paths: &RunnerPaths) -> Result<(), String> {
    let root = path_join(&paths.state_dir, "agy");
    if !state_folder_exists(paths, &root)? {
        return Ok(());
    }
    let Ok(entries) = fs::read_dir(&root) else {
        return Ok(());
    };
    let oldest = epoch_ms() - AGY_STATE_MAX_AGE_MS;
    for entry in entries.flatten() {
        let folder = path_join(&root, &entry.file_name().to_string_lossy());
        if let Ok(meta) = fs::symlink_metadata(&folder) {
            let mtime_ms = meta.mtime() * 1000 + meta.mtime_nsec() / 1_000_000;
            if meta.is_dir() && mtime_ms < oldest {
                let _ = fs::remove_dir_all(&folder);
            }
        }
    }
    Ok(())
}

pub(super) fn agy_state_record(native_event: &str, conversation_id: &str) -> JsonObject {
    let mut m = JsonObject::new();
    m.insert("agent".to_string(), Value::String("agy".to_string()));
    m.insert(
        "native_event".to_string(),
        Value::String(native_event.to_string()),
    );
    m.insert(
        "session_id".to_string(),
        Value::String(conversation_id.to_string()),
    );
    m
}
