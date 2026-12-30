use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::Duration;

use crate::shared::temp_dir;
use agentkit_hook_common::files::hex_encode;

pub fn mkfifo(path: &Path) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes()).unwrap();
    let rc = unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "mkfifo failed for {}", path.display());
}

/// A home folder with a helper config, and a `systemd-run` that fails, so that workers start directly.
pub struct Home {
    pub tmp: PathBuf,
    pub cfg: PathBuf,
    pub state: PathBuf,
    pub bin: PathBuf,
}

impl Home {
    pub fn new(prefix: &str, config: &str) -> Self {
        let tmp = temp_dir(prefix);
        let home = Self {
            cfg: tmp.join("cfg"),
            state: tmp.join("state"),
            bin: tmp.join("bin"),
            tmp,
        };
        fs::create_dir_all(home.cfg.join("agentkit-helper")).unwrap();
        fs::create_dir_all(&home.state).unwrap();
        fs::create_dir_all(&home.bin).unwrap();
        fs::write(home.cfg.join("agentkit-helper/config.toml"), config).unwrap();
        home.script("systemd-run", "exit 1");
        home
    }

    pub fn script(&self, name: &str, body: &str) {
        let path = self.bin.join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// Writes an `agentkit` worker that logs its arguments, and returns the log file.
    pub fn logging_worker(&self) -> PathBuf {
        let log = self.tmp.join("spawned.txt");
        self.script(
            "agentkit",
            &format!("printf '%s\\n' \"$*\" >> \"{}\"", log.display()),
        );
        log
    }

    /// The folder of one helper in the state of a session.
    pub fn root(&self, sid: &str, helper: &str) -> PathBuf {
        self.state
            .join("agentkit-helper")
            .join(hex_encode(sid.as_bytes()))
            .join(helper)
    }

    pub fn spawn(&self, stdin_text: &str, extra_env: &[(&str, &str)]) -> Child {
        let mut child = Command::new(env!("CARGO_BIN_EXE_agentkit-hooks-runner"))
            .arg("agentkit-helper-hook")
            .env("HOME", &self.tmp)
            .env("XDG_CONFIG_HOME", &self.cfg)
            .env("XDG_STATE_HOME", &self.state)
            .env("PATH", format!("{}:/usr/bin:/bin", self.bin.display()))
            .env_remove("AGENTKIT_AUTOMATED")
            .env_remove("AGENTKIT_HELPER_BIN")
            .env_remove("PYTHONPATH")
            .envs(extra_env.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let _ = child.stdin.take().unwrap().write_all(stdin_text.as_bytes());
        child
    }

    pub fn output(&self, stdin_text: &str, extra_env: &[(&str, &str)]) -> Output {
        let out = self
            .spawn(stdin_text, extra_env)
            .wait_with_output()
            .unwrap();
        assert!(out.stdout.is_empty(), "hook must print nothing");
        out
    }

    pub fn run(&self, stdin_text: &str, extra_env: &[(&str, &str)]) {
        let out = self.output(stdin_text, extra_env);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "got: {stderr:?}");
    }

    /// Runs the hook, which must fail, and returns its error text.
    pub fn error(&self, stdin_text: &str) -> String {
        let out = self.output(stdin_text, &[]);
        assert_eq!(out.status.code(), Some(1));
        String::from_utf8(out.stderr).unwrap()
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.tmp);
    }
}

pub fn stop_event(sid: &str) -> String {
    serde_json::json!({"event": "Stop", "launch": "t3-thread", "session_id": sid}).to_string()
}

/// The number of queued events of a helper folder.
pub fn queued(root: &Path) -> usize {
    fs::read_dir(root.join("queue")).map_or(0, |entries| {
        entries
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
            .count()
    })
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
