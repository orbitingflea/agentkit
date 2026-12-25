mod io;
mod spawn;
mod state;

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use agentkit_hook_common::home::current_home;
use agentkit_hook_common::is_missing_file;
use agentkit_hook_common::json::{check_json_depth, parse_json_unbounded};
use agentkit_hook_common::modules::load_disabled_modules;
use agentkit_hook_common::t3::{decode_t3_target, js_trim, T3_TOKEN_PREFIX};
use serde_json::{Map, Value};

pub use io::{atomic_write_bytes, enqueue_bytes, open_regular, try_probe_lock};
pub use spawn::{resolve_worker_bin, spawn_workers_with_env};
pub use state::{
    clamp_deadline_ts, due, load_state, normalize_json_nonfinite_numbers, HelperState,
};

/// The worker reads the queued event with Python, whose JSON reader and its callers share a limit of
/// 1,000 levels.
const MAX_QUEUED_JSON_DEPTH: usize = 900;

/// The helper folder in an XDG base folder. The XDG standard says to ignore a relative value.
fn agentkit_helper_home(env_var: &str, default_rel: &str) -> Option<PathBuf> {
    let base = std::env::var_os(env_var)
        .map(PathBuf::from)
        .filter(|base| base.is_absolute())
        .or_else(|| Some(current_home()?.join(default_rel)))?;
    Some(base.join("agentkit-helper"))
}

fn has_queued_json(queue_dir: &Path) -> bool {
    let entries = match fs::read_dir(queue_dir) {
        Ok(it) => it,
        Err(_) => return false,
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if let Some(s) = name.to_str() {
            if !s.starts_with('.') && s.ends_with(".json") {
                return true;
            }
        }
    }
    false
}

fn now_epoch_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn forward_env_names(conf: &toml::Table) -> Vec<String> {
    let mut out = Vec::new();
    let Some(arr) = conf.get("forward_env").and_then(toml::Value::as_array) else {
        return out;
    };
    for item in arr {
        if let Some(name) = item.as_str() {
            if !name.is_empty() && !name.contains('=') && !name.contains('\0') {
                out.push(name.to_string());
            }
        }
    }
    out
}

fn plugin_disabled_by_module(entry: &str, disabled: &HashSet<String>) -> bool {
    let Some(rest) = entry.strip_prefix("agentkit.") else {
        return false;
    };
    let Some((module, _)) = rest.split_once('.') else {
        return false;
    };
    disabled.contains(module)
}

pub fn state_bucket_name(ev_map: &Map<String, Value>, sid: &str) -> Option<String> {
    let launch = ev_map.get("launch").and_then(Value::as_str);
    let is_t3_thread = matches!(launch, Some("t3-thread" | "t3-delegate"))
        && ev_map.get("scheduled_fresh").and_then(Value::as_bool) != Some(true);
    if is_t3_thread {
        if let Some(raw_inbox) = ev_map.get("inbox_target").and_then(Value::as_str) {
            let trimmed = js_trim(raw_inbox);
            if trimmed.starts_with(T3_TOKEN_PREFIX) {
                let (_, _, folder) = decode_t3_target(trimmed).ok()?;
                return Some(folder);
            }
        }
    }
    Some(io::hex_encode(sid.as_bytes()))
}

fn resolve_helper_root(state_home: &Path, bucket: &str, sid: &str, h_name: &str) -> PathBuf {
    let base = state_home.join(bucket);
    let root = base.join(h_name);
    if !bucket.starts_with("t3-") || root.exists() {
        return root;
    }
    let legacy_base = state_home.join(io::hex_encode(sid.as_bytes()));
    let legacy_root = legacy_base.join(h_name);
    if !fs::symlink_metadata(&legacy_root).is_ok_and(|m| m.is_dir()) {
        return root;
    }
    let Some(_guard) = io::try_acquire_lock(&legacy_root) else {
        return legacy_root;
    };
    if fs::create_dir_all(&base).is_ok() && fs::rename(&legacy_root, &root).is_ok() {
        let _ = fs::remove_dir(&legacy_base);
        return root;
    }
    if root.exists() {
        root
    } else {
        legacy_root
    }
}

/// Queue one event for each due helper and wake its worker.
/// Returns an error when the event is unreadable, or naming every queue that could not store it.
pub fn run_hook_stdin(raw: &str) -> Result<(), String> {
    if raw.trim().is_empty() {
        return Ok(());
    }
    let Some(home) = current_home() else {
        return Ok(());
    };
    let Some(disabled) = load_disabled_modules(&home) else {
        return Ok(());
    };
    if disabled.contains("helper") {
        return Ok(());
    }
    let ev = check_json_depth(raw, MAX_QUEUED_JSON_DEPTH)
        .and_then(|()| parse_json_unbounded(raw))
        .map_err(|err| format!("event not queued: {err}"))?;
    let Some(ev_map) = ev.as_object() else {
        return Ok(());
    };
    if ev_map.get("automated").and_then(Value::as_bool) == Some(true)
        || ev_map.get("launch").and_then(Value::as_str) == Some("subagent")
    {
        return Ok(());
    }
    let Some(sid) = ev_map
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return Ok(());
    };

    let Some(cfg_dir) = agentkit_helper_home("XDG_CONFIG_HOME", ".config") else {
        return Ok(());
    };
    let cfg_path = cfg_dir.join("config.toml");
    let cfg_text = match fs::read_to_string(&cfg_path) {
        Ok(t) => t,
        Err(err) if is_missing_file(&err) => return Ok(()),
        Err(err) => return Err(format!("cannot read {}: {err}", cfg_path.display())),
    };
    // The full error text quotes the bad line, which can hold a secret.
    let conf: toml::Table = toml::from_str(&cfg_text).map_err(|err| {
        let before = err.span().and_then(|span| cfg_text.get(..span.start));
        format!(
            "{}:{} is not TOML: {}",
            cfg_path.display(),
            before.unwrap_or_default().matches('\n').count() + 1,
            err.message()
        )
    })?;

    let mut bound: HashSet<&str> = HashSet::new();
    if let Some(plugins) = conf.get("plugin").and_then(toml::Value::as_table) {
        for plugin_val in plugins.values() {
            let Some(tbl) = plugin_val.as_table() else {
                continue;
            };
            if tbl
                .get("entry")
                .and_then(toml::Value::as_str)
                .is_some_and(|e| plugin_disabled_by_module(e, &disabled))
            {
                continue;
            }
            if let Some(helper) = tbl.get("helper").and_then(toml::Value::as_str) {
                bound.insert(helper);
            }
        }
    }
    if bound.is_empty() {
        return Ok(());
    }
    let Some(helpers) = conf.get("helper").and_then(toml::Value::as_table) else {
        return Ok(());
    };

    let transcript_sz: u64 = ev_map
        .get("transcript_path")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
        .and_then(|p| fs::metadata(p).ok())
        .filter(|m| m.is_file())
        .map_or(0, |m| m.len());

    let Some(state_home) = agentkit_helper_home("XDG_STATE_HOME", ".local/state") else {
        return Ok(());
    };
    let Some(bucket) = state_bucket_name(ev_map, sid) else {
        return Ok(());
    };

    let mut to_spawn: Vec<PathBuf> = Vec::new();
    let mut lost: Vec<String> = Vec::new();
    for (h_name, h_val) in helpers {
        if !bound.contains(h_name.as_str()) {
            continue;
        }
        let Some(h_cfg) = h_val.as_table() else {
            continue;
        };
        let root = resolve_helper_root(&state_home, &bucket, sid, h_name);
        let now = now_epoch_secs();
        let st = load_state(&root, now);
        let q = root.join("queue");
        if due(h_cfg, ev_map, &st, transcript_sz, now) {
            if let Err(err) = enqueue_bytes(&q, raw.as_bytes()) {
                lost.push(format!("event not queued in {}: {err}", q.display()));
            }
        }
        if h_cfg.contains_key("work_tokens") {
            continue;
        }
        if has_queued_json(&q) && now_epoch_secs() >= st.retry_at && try_probe_lock(&root) {
            to_spawn.push(root);
        }
    }
    let extra_env = forward_env_names(&conf);
    spawn_workers_with_env(&to_spawn, &extra_env);
    if lost.is_empty() {
        Ok(())
    } else {
        Err(lost.join("\n"))
    }
}
