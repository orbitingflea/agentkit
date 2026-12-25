use agentkit_hooks_runner::shapes::random_hex;
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
const BUILT_IN_PROGRAMS: [&str; 2] = ["agentkit-helper-hook", "agentkit-memory-write-guard"];
const INSPECT_USAGE: &str = "inspect --json [--user] [--project-of <dir>]...";

struct Sandbox {
    root: PathBuf,
    home: PathBuf,
    home_s: String,
}

impl Sandbox {
    fn new(prefix: &str) -> Self {
        let raw = PathBuf::from(format!("/tmp/{prefix}-{}", random_hex(6)));
        fs::create_dir_all(&raw).unwrap();
        let root = fs::canonicalize(&raw).unwrap_or(raw);
        let home = root.join("home");
        fs::create_dir_all(&home).unwrap();
        let home_s = home.to_str().unwrap().to_string();
        Self { root, home, home_s }
    }

    fn run(&self, args: &[&str]) -> CliOut {
        let mut full = Vec::with_capacity(args.len() + 2);
        full.extend_from_slice(&["--home", &self.home_s]);
        full.extend_from_slice(args);
        exec_bin(Path::new(BIN), &full)
    }

    fn write(&self, rel: &Path, content: &str) -> PathBuf {
        let path = if rel.is_absolute() {
            rel.to_path_buf()
        } else {
            self.home.join(rel)
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, content).unwrap();
        path
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct CliOut {
    code: Option<i32>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

impl CliOut {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.stdout).expect("stdout UTF-8")
    }

    fn json(&self) -> Value {
        let s = self.text();
        assert!(s.ends_with('\n'), "expected trailing newline: {s:?}");
        serde_json::from_str(s.trim_end_matches('\n')).expect("valid JSON")
    }

    fn expect_json(&self, code: i32, expected: Value) {
        assert_eq!(self.code, Some(code), "stdout={:?}", self.text());
        assert_eq!(self.json(), expected);
        assert!(self.stderr.is_empty());
    }
}

fn exec_bin(exe: &Path, args: &[&str]) -> CliOut {
    let out = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn runner");
    CliOut {
        code: out.status.code(),
        stdout: out.stdout,
        stderr: out.stderr,
    }
}

#[test]
fn inspect_empty_home_and_usage_errors() {
    let sb = Sandbox::new("agentkit-cli-inspect-empty");
    let cfg_path = sb.home.join(".agentkit/config.json");

    sb.run(&["inspect", "--json"]).expect_json(
        0,
        json!({
            "config": {
                "path": cfg_path.to_str().unwrap(),
                "sources": [],
                "disabledHooks": [],
                "problems": []
            },
            "user": null,
            "projects": [],
            "recentFailures": [],
            "builtInPrograms": BUILT_IN_PROGRAMS
        }),
    );

    sb.run(&["inspect", "--json", "--user"]).expect_json(
        0,
        json!({
            "config": {
                "path": cfg_path.to_str().unwrap(),
                "sources": [],
                "disabledHooks": [],
                "problems": []
            },
            "user": {
                "rules": [],
                "problems": [],
                "conflicts": [],
                "allNames": []
            },
            "projects": [],
            "recentFailures": [],
            "builtInPrograms": BUILT_IN_PROGRAMS
        }),
    );

    for bad in [
        &["inspect"][..],
        &["inspect", "--user"][..],
        &["inspect", "--json", "--bogus"][..],
        &["inspect", "--json", "extra"][..],
        &["inspect", "--json", "--project-of"][..],
        &["inspect", "--json", "--project-of="][..],
        &["inspect", "--json", "--project-of", ""][..],
    ] {
        let out = sb.run(bad);
        assert_eq!(out.code, Some(1), "args={bad:?}");
        assert!(out.stderr.is_empty());
        assert!(
            out.text()
                .starts_with(&format!("error: inspect takes {INSPECT_USAGE}\nUsage:")),
            "args={bad:?}, stdout={:?}",
            out.text()
        );
    }

    let trailing_home = exec_bin(Path::new(BIN), &["inspect", "--json", "--home", &sb.home_s]);
    assert_eq!(trailing_home.code, Some(1));
    assert!(trailing_home
        .text()
        .starts_with(&format!("error: inspect takes {INSPECT_USAGE}\nUsage:")));
}

#[test]
fn inspect_config_user_projects_and_recent_failures_golden() {
    let sb = Sandbox::new("agentkit-cli-inspect-full");
    let src_dir = sb.home.join("shared-source");
    let src_hooks = src_dir.join("hooks");
    let user_hooks = sb.home.join(".agentkit/hooks");
    let cfg_path = sb.home.join(".agentkit/config.json");

    fs::create_dir_all(&src_hooks).unwrap();
    fs::create_dir_all(&user_hooks).unwrap();

    sb.write(
        &cfg_path,
        &json!({
            "sources": ["~/shared-source"],
            "disabledHooks": ["zeta_muted", "alpha_muted"],
            "modelMaxInputTokens": { "claude-opus": "not-validated-here", "nested": [1, 2, 3] },
            "transcriptArchive": { "dir": "/tmp/transcripts", "index": "/tmp/transcripts/index.tsv" }
        })
        .to_string(),
    );

    // Source rules: one valid, one colliding, one disabled.
    sb.write(
        &src_hooks.join("a_src.json"),
        &json!({
            "events": ["PreTool"],
            "toolClasses": ["shell"],
            "agents": ["claude", "codex"],
            "automated": false,
            "timeoutSeconds": 0.5,
            "command": ["~/bin/guard.sh", "--flag"]
        })
        .to_string(),
    );
    let src_clash = sb.write(
        &src_hooks.join("clash.json"),
        &json!({ "events": ["Stop"], "command": ["/bin/sh"] }).to_string(),
    );
    sb.write(
        &src_hooks.join("zeta_muted.json"),
        &json!({ "events": ["Stop"], "command": ["/bin/sh"] }).to_string(),
    );

    // User hooks: one valid with integer timeout, one colliding, one invalid, plus ignored .json & dir.
    sb.write(
        &user_hooks.join("b_user.json"),
        &json!({
            "events": ["Stop"],
            "timeoutSeconds": 30,
            "command": ["/bin/true"]
        })
        .to_string(),
    );
    let user_clash = sb.write(
        &user_hooks.join("clash.json"),
        &json!({ "events": ["Stop"], "command": ["/bin/sh"] }).to_string(),
    );
    let bad_rule = sb.write(
        &user_hooks.join("bad.json"),
        &json!({ "events": [], "command": ["/bin/sh"] }).to_string(),
    );
    sb.write(&user_hooks.join(".json"), "{ignored");
    fs::create_dir_all(user_hooks.join("subdir.json")).unwrap();

    // Two projects: one with rules (queried from a nested subdir), one without rules.
    let proj_a = sb.root.join("proj-a");
    let proj_a_sub = proj_a.join("nested/work");
    let proj_a_hooks = proj_a.join(".agentkit/hooks");
    fs::create_dir_all(&proj_a_sub).unwrap();
    sb.write(
        &proj_a_hooks.join("b_user.json"),
        &json!({ "events": ["PostTool"], "command": ["local.sh"] }).to_string(),
    );
    let proj_empty = sb.root.join("proj-empty");
    fs::create_dir_all(&proj_empty).unwrap();

    // Error log with 7 entries + blank line -> newest 5 oldest-first.
    let lines: Vec<String> = (1..=7)
        .map(|n| format!(r#"{{"hook":"guard","problem":"failure {n}"}}"#))
        .collect();
    sb.write(
        Path::new(".agentkit/state/errors.jsonl"),
        &format!("{}\n\n{}\n", lines[..3].join("\n"), lines[3..].join("\n")),
    );

    let proj_eq = format!("--project-of={}", proj_empty.to_str().unwrap());
    let out = sb.run(&[
        "inspect",
        "--user",
        "--project-of",
        proj_a_sub.to_str().unwrap(),
        &proj_eq,
        "--json",
    ]);

    out.expect_json(
        0,
        json!({
            "config": {
                "path": cfg_path.to_str().unwrap(),
                "sources": [src_dir.to_str().unwrap()],
                "disabledHooks": ["alpha_muted", "zeta_muted"],
                "problems": []
            },
            "user": {
                "rules": [
                    {
                        "name": "a_src",
                        "dir": src_hooks.to_str().unwrap(),
                        "project": null,
                        "rule": {
                            "events": ["PreTool"],
                            "command": [sb.home.join("bin/guard.sh").to_str().unwrap(), "--flag"],
                            "toolClasses": ["shell"],
                            "agents": ["claude", "codex"],
                            "automated": false,
                            "timeoutSeconds": 0.5
                        }
                    },
                    {
                        "name": "b_user",
                        "dir": user_hooks.to_str().unwrap(),
                        "project": null,
                        "rule": {
                            "events": ["Stop"],
                            "command": ["/bin/true"],
                            "timeoutSeconds": 30
                        }
                    }
                ],
                "problems": [
                    format!("{}: \"events\" must be a non-empty list", bad_rule.to_str().unwrap())
                ],
                "conflicts": [
                    {
                        "path": user_clash.to_str().unwrap(),
                        "text": format!("duplicate hook name \"clash\" (also defined at {})", src_clash.to_str().unwrap())
                    }
                ],
                "allNames": ["a_src", "b_user", "bad", "clash", "zeta_muted"]
            },
            "projects": [
                {
                    "rules": [
                        {
                            "name": "b_user",
                            "dir": proj_a_hooks.to_str().unwrap(),
                            "project": proj_a.to_str().unwrap(),
                            "rule": {
                                "events": ["PostTool"],
                                "command": ["local.sh"]
                            }
                        }
                    ],
                    "problems": [],
                    "conflicts": []
                },
                {
                    "rules": [],
                    "problems": [],
                    "conflicts": []
                }
            ],
            "recentFailures": lines[2..],
            "builtInPrograms": BUILT_IN_PROGRAMS
        }),
    );

    // Without --user, user is null while projects still exclude user hook dirs.
    let no_user = sb.run(&[
        "inspect",
        "--json",
        "--project-of",
        sb.home.to_str().unwrap(),
        "--project-of",
        proj_a_sub.to_str().unwrap(),
    ]);
    let v = no_user.json();
    assert_eq!(no_user.code, Some(0));
    assert_eq!(v["user"], Value::Null);
    assert_eq!(v["projects"][0]["rules"], json!([]));
    assert_eq!(v["projects"][1]["rules"][0]["name"], json!("b_user"));
}

#[test]
fn inspect_refuses_fifo_and_symlink_error_log_and_derives_home_from_argv0() {
    let sb = Sandbox::new("agentkit-cli-inspect-state");
    let state_dir = sb.home.join(".agentkit/state");
    fs::create_dir_all(&state_dir).unwrap();
    fs::set_permissions(&state_dir, fs::Permissions::from_mode(0o775)).unwrap();
    let fifo = state_dir.join("errors.jsonl");
    assert!(Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap()
        .success());

    let out = sb.run(&["inspect", "--json"]);
    assert_eq!(out.code, Some(0));
    assert_eq!(out.json()["recentFailures"], json!([]));
    assert_eq!(
        fs::metadata(&state_dir).unwrap().permissions().mode() & 0o777,
        0o775
    );

    // argv[0] under <home>/.agentkit/hooks-runner/<bin> derives <home> lexically.
    let runner_dir = sb.home.join(".agentkit/hooks-runner");
    fs::create_dir_all(&runner_dir).unwrap();
    let link = runner_dir.join("agentkit-hooks-runner");
    symlink(BIN, &link).unwrap();
    let via_argv0 = exec_bin(&link, &["inspect", "--json"]);
    assert_eq!(via_argv0.code, Some(0));
    assert_eq!(
        via_argv0.json()["config"]["path"],
        json!(sb.home.join(".agentkit/config.json").to_str().unwrap())
    );
}
