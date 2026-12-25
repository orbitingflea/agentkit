use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub fn helper_hook() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_agentkit-hooks-runner"));
    cmd.arg("agentkit-helper-hook");
    cmd
}

pub fn make_temp_dir(prefix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "{prefix}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn hex_encode(s: &str) -> String {
    s.as_bytes().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn write_exec_script(path: &Path, body: &str) {
    fs::write(path, body).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

pub fn wait_for_file<F: Fn(&str) -> bool>(path: &Path, pred: F) -> String {
    for _ in 0..50 {
        if let Ok(s) = fs::read_to_string(path) {
            if pred(&s) {
                return s;
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    fs::read_to_string(path).unwrap_or_default()
}

pub fn run_hook(
    xdg_cfg: &Path,
    xdg_state: &Path,
    stdin_text: &str,
    extra_env: &[(&str, &str)],
) -> i32 {
    run_hook_output(xdg_cfg, xdg_state, stdin_text, extra_env)
        .status
        .code()
        .unwrap_or(-1)
}

pub fn run_hook_output(
    xdg_cfg: &Path,
    xdg_state: &Path,
    stdin_text: &str,
    extra_env: &[(&str, &str)],
) -> Output {
    let mut cmd = helper_hook();
    if let Some(home) = xdg_cfg.parent() {
        cmd.env("HOME", home);
    }
    cmd.env("XDG_CONFIG_HOME", xdg_cfg)
        .env("XDG_STATE_HOME", xdg_state)
        .env_remove("AGENTKIT_AUTOMATED");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _ = child.stdin.take().unwrap().write_all(stdin_text.as_bytes());
    let out = child.wait_with_output().unwrap();
    assert!(out.stdout.is_empty(), "hook must print nothing");
    out
}
