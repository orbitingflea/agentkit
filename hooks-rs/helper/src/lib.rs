mod io;
mod spawn;
mod state;

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

pub use io::{atomic_write_bytes, enqueue_bytes, open_regular, try_probe_lock};
pub use spawn::{resolve_worker_bin, spawn_workers_with_env};
pub use state::{
    clamp_deadline_ts, clamp_past_ts, due, load_state, normalize_json_nonfinite_numbers,
    HelperState, MarkCursor,
};

pub(crate) fn current_home() -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("HOME") {
        if !h.is_empty() {
            return Some(PathBuf::from(h));
        }
    }
    let uid = unsafe { libc::getuid() };
    let mut buf_len = 1024usize;
    loop {
        let mut pwd = std::mem::MaybeUninit::<libc::passwd>::uninit();
        let mut buf = vec![0u8; buf_len];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        // SAFETY: getpwuid_r is thread-safe and writes into caller-owned pwd/buf.
        let rc = unsafe {
            libc::getpwuid_r(
                uid,
                pwd.as_mut_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
                &mut result,
            )
        };
        if rc == libc::ERANGE && buf_len < 65_536 {
            buf_len *= 2;
            continue;
        }
        if rc != 0 || result.is_null() {
            return None;
        }
        // SAFETY: result is non-null and points to initialized pwd backed by buf.
        let dir_ptr = unsafe { (*result).pw_dir };
        if dir_ptr.is_null() {
            return None;
        }
        let cstr = unsafe { std::ffi::CStr::from_ptr(dir_ptr) };
        if cstr.to_bytes().is_empty() {
            return None;
        }
        use std::os::unix::ffi::OsStrExt;
        return Some(PathBuf::from(std::ffi::OsStr::from_bytes(cstr.to_bytes())));
    }
}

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

pub fn run_hook_stdin(raw: &str) {
    if raw.trim().is_empty() {
        return;
    }
    let ev: Value = match serde_json::from_str(raw) {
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
            if let Some(helper) = plugin_val
                .as_table()
                .and_then(|t| t.get("helper"))
                .and_then(toml::Value::as_str)
            {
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
    let base = state_home.join(io::hex_encode(sid.as_bytes()));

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
