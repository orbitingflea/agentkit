use std::collections::HashSet;
use std::ffi::{CString, OsStr, OsString};
use std::fs::{self, OpenOptions};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use agentkit_hook_common::files::open_regular;
use agentkit_hook_common::home::current_home;

const ENV_ALLOWLIST: &[&str] = &[
    "HOME",
    "PATH",
    "LANG",
    "PYTHONPATH",
    "AGENTKIT_LAUNCH_HOOK",
    "AGENT_LAUNCH_HOOK",
    "XDG_RUNTIME_DIR",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_DATA_HOME",
];

const SYSTEMD_TIMEOUT: Duration = Duration::from_millis(2500);
const POLL_INTERVAL: Duration = Duration::from_millis(10);

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: access(X_OK) checks actual execute permission for the current user.
    unsafe { libc::access(cpath.as_ptr(), libc::X_OK) == 0 }
}

fn absolutize(path: PathBuf) -> OsString {
    std::path::absolute(&path).unwrap_or(path).into_os_string()
}

fn resolve_worker_bin() -> OsString {
    if let Some(val) = std::env::var_os("AGENTKIT_HELPER_BIN") {
        if !val.is_empty() {
            let p = PathBuf::from(&val);
            return if p.as_os_str().as_bytes().contains(&b'/') {
                absolutize(p)
            } else {
                val
            };
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("agentkit");
            if is_executable_file(&cand) {
                return absolutize(cand);
            }
        }
    }
    if let Some(home) = current_home() {
        let local_bin = home.join(".local/bin/agentkit");
        if is_executable_file(&local_bin) {
            return local_bin.into_os_string();
        }
    }
    OsString::from("agentkit")
}

fn allowlisted_env(extra_env: &[String]) -> Vec<(String, OsString)> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out = Vec::new();
    for &key in ENV_ALLOWLIST {
        seen.insert(key);
        if let Some(val) = std::env::var_os(key) {
            out.push((key.to_string(), val));
        }
    }
    for key in extra_env {
        if !seen.insert(key) {
            continue;
        }
        if let Some(val) = std::env::var_os(key) {
            out.push((key.clone(), val));
        }
    }
    out
}

fn escape_systemd_dollars_os(s: &OsStr) -> OsString {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    for &b in bytes {
        out.push(b);
        if b == b'$' {
            out.push(b'$');
        }
    }
    OsString::from_vec(out)
}

fn start_systemd_run(
    worker_bin: &OsString,
    roots: &[PathBuf],
    env: &[(String, OsString)],
) -> Option<Child> {
    let mut cmd = Command::new("systemd-run");
    cmd.args([
        "--user",
        "--no-block",
        "--collect",
        "--quiet",
        "--working-directory=/",
        "--description=agentkit helper run",
    ]);
    for (k, _) in env {
        cmd.arg(format!("--setenv={k}"));
    }
    cmd.arg("--")
        .arg(worker_bin)
        .args(["helper", "run"])
        .args(
            roots
                .iter()
                .map(|root| escape_systemd_dollars_os(root.as_os_str())),
        )
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k.as_str(), v)))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    cmd.spawn().ok()
}

fn spawn_detached_fallback(worker_bin: &OsString, roots: &[PathBuf], env: &[(String, OsString)]) {
    let log_file = match open_regular(
        roots[0].join("worker.log"),
        OpenOptions::new().append(true).create(true).mode(0o600),
    ) {
        Ok((f, _)) => f,
        Err(_) => return,
    };
    let err_file = match log_file.try_clone() {
        Ok(f) => f,
        Err(_) => return,
    };
    let mut cmd = Command::new(worker_bin);
    cmd.args(["helper", "run"])
        .args(roots)
        .current_dir("/")
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k.as_str(), v)))
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(err_file));
    // SAFETY: setsid is async-signal-safe and detaches the child into a new session.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let _ = cmd.spawn();
}

/// Splits the roots between `workers` new processes.
pub(crate) fn spawn_workers(roots: &[PathBuf], workers: usize, extra_env: &[String]) {
    if roots.is_empty() || workers == 0 {
        return;
    }
    let mut shares = vec![Vec::new(); workers];
    for (i, root) in roots.iter().enumerate() {
        shares[i % workers].push(root.clone());
    }
    let worker_bin = resolve_worker_bin();
    let env = allowlisted_env(extra_env);
    let mut pending: Vec<(&[PathBuf], Child)> = Vec::with_capacity(shares.len());
    for share in &shares {
        match start_systemd_run(&worker_bin, share, &env) {
            Some(child) => pending.push((share, child)),
            None => spawn_detached_fallback(&worker_bin, share, &env),
        }
    }

    let deadline = Instant::now() + SYSTEMD_TIMEOUT;
    while !pending.is_empty() {
        let timed_out = Instant::now() >= deadline;
        let mut still_pending = Vec::with_capacity(pending.len());
        let mut to_kill = Vec::new();
        for (share, mut child) in pending {
            match child.try_wait() {
                Ok(Some(status)) => {
                    if !status.success() {
                        spawn_detached_fallback(&worker_bin, share, &env);
                    }
                }
                Ok(None) => {
                    if timed_out {
                        to_kill.push((share, child));
                    } else {
                        still_pending.push((share, child));
                    }
                }
                Err(_) => to_kill.push((share, child)),
            }
        }
        for (_, child) in &mut to_kill {
            let _ = child.kill();
        }
        for (share, mut child) in to_kill {
            if !child.wait().is_ok_and(|s| s.success()) {
                spawn_detached_fallback(&worker_bin, share, &env);
            }
        }
        pending = still_pending;
        if !pending.is_empty() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            thread::sleep(POLL_INTERVAL.min(remaining));
        }
    }
}
