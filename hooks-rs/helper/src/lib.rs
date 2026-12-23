mod io;
mod spawn;
mod state;

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use agentkit_hook_common::home::current_home;
use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::modules::load_disabled_modules;
use agentkit_hook_common::t3::{
    assert_clean_text, canonicalize_base_dir, decode_t3_target, js_trim, t3_folder_name,
    MAX_T3_BASE_DIR_BYTES, MAX_T3_THREAD_ID_BYTES, T3_TOKEN_PREFIX,
};
use serde_json::{Map, Value};

pub use io::{atomic_write_bytes, enqueue_bytes, open_regular, try_probe_lock};
pub use spawn::{resolve_worker_bin, spawn_workers_with_env};
pub use state::{
    clamp_deadline_ts, clamp_past_ts, due, load_state, normalize_json_nonfinite_numbers,
    HelperState,
};

pub fn agentkit_helper_home(env_var: &str, default_rel: &str) -> Option<PathBuf> {
    if let Some(val) = std::env::var_os(env_var) {
        if !val.is_empty() {
            return Some(PathBuf::from(val).join("agentkit-helper"));
        }
    }
    Some(current_home()?.join(default_rel).join("agentkit-helper"))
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

fn resolve_t3_env_base_dir() -> Result<String, ()> {
    for key in ["T3CODE_BASE_DIR", "T3CODE_HOME"] {
        let Some(raw) = std::env::var_os(key) else {
            continue;
        };
        let text = raw.to_str().ok_or(())?;
        let trimmed = js_trim(text);
        if trimmed.is_empty() {
            continue;
        }
        assert_clean_text(trimmed, "the T3 base directory", MAX_T3_BASE_DIR_BYTES)
            .map_err(|_| ())?;
        return Ok(canonicalize_base_dir(trimmed));
    }
    Ok(String::new())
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
        if let Some(raw_tid) = ev_map.get("t3_thread_id").and_then(Value::as_str) {
            let tid = js_trim(raw_tid);
            if !tid.is_empty() {
                assert_clean_text(tid, "the T3 thread id", MAX_T3_THREAD_ID_BYTES).ok()?;
                let base_dir = resolve_t3_env_base_dir().ok()?;
                return Some(t3_folder_name(&base_dir, tid));
            }
        }
    }
    Some(io::hex_encode(sid.as_bytes()))
}

pub fn run_hook_stdin(raw: &str) {
    if raw.trim().is_empty() {
        return;
    }
    let Some(home) = current_home() else {
        return;
    };
    let Some(disabled) = load_disabled_modules(&home) else {
        return;
    };
    if disabled.contains("helper") {
        return;
    }
    let ev: Value = match parse_json_unbounded(raw) {
        Ok(v) => v,
        Err(_) => return,
    };
    let Some(ev_map) = ev.as_object() else {
        return;
    };
    if ev_map.get("automated").and_then(Value::as_bool) == Some(true)
        || ev_map.get("launch").and_then(Value::as_str) == Some("subagent")
    {
        return;
    }
    let Some(sid) = ev_map
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return;
    };

    let Some(cfg_dir) = agentkit_helper_home("XDG_CONFIG_HOME", ".config") else {
        return;
    };
    let cfg_path = cfg_dir.join("config.toml");
    let cfg_text = match fs::read_to_string(&cfg_path) {
        Ok(t) => t,
        Err(_) => return,
    };
    let conf: toml::Table = match toml::from_str(&cfg_text) {
        Ok(t) => t,
        Err(_) => return,
    };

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
        return;
    }
    let Some(helpers) = conf.get("helper").and_then(toml::Value::as_table) else {
        return;
    };

    let transcript_sz: u64 = ev_map
        .get("transcript_path")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
        .and_then(|p| fs::metadata(p).ok())
        .filter(|m| m.is_file())
        .map_or(0, |m| m.len());

    let Some(state_home) = agentkit_helper_home("XDG_STATE_HOME", ".local/state") else {
        return;
    };
    let Some(bucket) = state_bucket_name(ev_map, sid) else {
        return;
    };
    let base = state_home.join(bucket);

    let mut to_spawn: Vec<PathBuf> = Vec::new();
    for (h_name, h_val) in helpers {
        if !bound.contains(h_name.as_str()) {
            continue;
        }
        let Some(h_cfg) = h_val.as_table() else {
            continue;
        };
        let root = base.join(h_name);
        let now = now_epoch_secs();
        let st = load_state(&root, now);
        let q = root.join("queue");
        if due(h_cfg, ev_map, &st, transcript_sz, now) {
            let _ = enqueue_bytes(&q, raw.as_bytes());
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
}
