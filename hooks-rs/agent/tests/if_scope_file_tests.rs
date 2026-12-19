mod common;

use agentkit_hooks_runner::inbox::{session_folder_name, t3_folder_name};
use agentkit_hooks_runner::shapes::encode_t3_inbox_target;
use common::{expected_usage, temp_dir, IF_SCOPE_FILE_USAGE};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

fn run_bin(args: &[&str], stdin: &[u8]) -> (i32, String, String) {
    let mut child = Command::new(BIN)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn hooks runner");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin)
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait hooks runner");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn make_stub(dir: &Path, name: &str, body: &str) -> (PathBuf, PathBuf) {
    let bin = dir.join(name);
    let log = dir.join(format!("{name}.log"));
    let script = format!(
        "#!/usr/bin/env python3\nimport json, sys\nstdin = sys.stdin.read()\nwith open({log:?}, 'a') as f:\n    f.write(json.dumps({{'argv': sys.argv[1:], 'stdin': stdin}}) + '\\n')\n{body}\n",
        log = log.to_str().unwrap(),
    );
    fs::write(&bin, script).unwrap();
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
    (bin, log)
}

fn touch_scope_file(home: &Path, rel_dir: &str, scope_id: &str) -> PathBuf {
    let dir = home.join(".agentkit").join("state").join(rel_dir);
    fs::create_dir_all(&dir).unwrap();
    let file = dir.join(scope_id);
    fs::write(&file, b"").unwrap();
    file
}

#[test]
fn skips_child_when_file_absent_symlink_or_invalid_stdin() {
    let root = temp_dir("scope-file-absent");
    let home = root.join("home");
    fs::create_dir_all(&home).unwrap();
    let (stub, log) = make_stub(&root, "fake-cmd", "sys.exit(99)");

    let ev = json!({
        "event": "PostTool",
        "agent": "claude",
        "launch": "interactive-cli",
        "session_id": "sid-absent",
        "tool_class": "shell",
        "command": "ls",
    })
    .to_string();

    let (code, stdout, stderr) = run_bin(
        &[
            "--home",
            home.to_str().unwrap(),
            "if-scope-file",
            "flags/pending",
            "--",
            stub.to_str().unwrap(),
        ],
        ev.as_bytes(),
    );
    assert_eq!(code, 0);
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
    assert!(
        !log.exists(),
        "child must not run when scope file is absent"
    );

    // Symlink scope file must not be followed.
    let scope_id = session_folder_name("sid-absent").unwrap();
    let pdir = home.join(".agentkit/state/flags/pending");
    fs::create_dir_all(&pdir).unwrap();
    let decoy = root.join("decoy");
    fs::write(&decoy, b"").unwrap();
    symlink(&decoy, pdir.join(&scope_id)).unwrap();
    let (code_sym, stdout_sym, _) = run_bin(
        &[
            "--home",
            home.to_str().unwrap(),
            "if-scope-file",
            "flags/pending",
            "--",
            stub.to_str().unwrap(),
        ],
        ev.as_bytes(),
    );
    assert_eq!(code_sym, 0);
    assert!(stdout_sym.is_empty());
    assert!(!log.exists(), "child must not run on symlink scope file");

    // Symlinked intermediate rel-dir segment must not be followed.
    let real_target = root.join("real-target");
    fs::create_dir_all(&real_target).unwrap();
    fs::write(real_target.join(&scope_id), b"").unwrap();
    let link_dir = home.join(".agentkit/state/linked");
    symlink(&real_target, &link_dir).unwrap();
    let (code_dir_sym, _, _) = run_bin(
        &[
            "--home",
            home.to_str().unwrap(),
            "if-scope-file",
            "linked",
            "--",
            stub.to_str().unwrap(),
        ],
        ev.as_bytes(),
    );
    assert_eq!(code_dir_sym, 0);
    assert!(!log.exists(), "child must not follow symlinked rel-dir");

    // Malformed JSON and missing session_id exit 0 without running child.
    for bad in [b"not-json".as_slice(), b"{}".as_slice()] {
        let (c, out, _) = run_bin(
            &[
                "--home",
                home.to_str().unwrap(),
                "if-scope-file",
                "flags/pending",
                "--",
                stub.to_str().unwrap(),
            ],
            bad,
        );
        assert_eq!(c, 0);
        assert!(out.is_empty());
    }
    assert!(!log.exists());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn forwards_argv_including_home_stdin_stdout_exit_code_and_t3_scope() {
    let root = temp_dir("scope-file-forward");
    let home = root.join("home");
    fs::create_dir_all(&home).unwrap();
    let real_t3 = root.join("real-t3");
    fs::create_dir_all(&real_t3).unwrap();
    let link_t3 = root.join("link-t3");
    symlink(&real_t3, &link_t3).unwrap();

    let tok = encode_t3_inbox_target(link_t3.to_str().unwrap(), "thr-42").unwrap();
    let scope_id = t3_folder_name(real_t3.to_str().unwrap(), "thr-42");
    touch_scope_file(&home, "markers/.pending", &scope_id);

    let (stub_ok, log_ok) = make_stub(
        &root,
        "cmd-ok",
        "print(json.dumps({'context': 'forwarded ok'}))",
    );
    let ev = json!({
        "event": "PostTool",
        "agent": "codex",
        "launch": "t3-thread",
        "session_id": "ignored-sid",
        "inbox_target": tok,
        "tool_class": "shell",
        "command": "git status",
    })
    .to_string();

    let (code, stdout, stderr) = run_bin(
        &[
            "--home",
            home.to_str().unwrap(),
            "if-scope-file",
            "markers/.pending",
            "--",
            stub_ok.to_str().unwrap(),
            "subcmd",
            "--home",
            "/custom/child-home",
            "--flag",
            "2",
        ],
        ev.as_bytes(),
    );
    assert_eq!(code, 0, "stderr={stderr}");
    let out_json: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(out_json, json!({"context": "forwarded ok"}));

    let call: Value = serde_json::from_str(fs::read_to_string(&log_ok).unwrap().trim()).unwrap();
    assert_eq!(
        call["argv"],
        json!(["subcmd", "--home", "/custom/child-home", "--flag", "2"])
    );
    assert_eq!(call["stdin"], Value::String(ev.clone()));

    let (stub_err, _) = make_stub(&root, "cmd-err", "print('partial'); sys.exit(7)");
    let (code_err, stdout_err, _) = run_bin(
        &[
            "--home",
            home.to_str().unwrap(),
            "if-scope-file",
            "markers/.pending",
            "--",
            stub_err.to_str().unwrap(),
        ],
        ev.as_bytes(),
    );
    assert_eq!(code_err, 7);
    assert_eq!(stdout_err, "partial\n");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn rejects_bad_cli_arguments_and_unsafe_rel_dirs_with_usage() {
    let expected = format!(
        "error: if-scope-file takes {IF_SCOPE_FILE_USAGE}\n{}",
        expected_usage()
    );
    for args in [
        &["if-scope-file"][..],
        &["if-scope-file", "dir"][..],
        &["if-scope-file", "dir", "--"][..],
        &["if-scope-file", "dir", "not-dash", "/bin/true"][..],
        &["if-scope-file", "", "--", "/bin/true"][..],
        &["if-scope-file", "/abs/dir", "--", "/bin/true"][..],
        &["if-scope-file", "../escape", "--", "/bin/true"][..],
        &["if-scope-file", "a/../b", "--", "/bin/true"][..],
        &["if-scope-file", "./rel", "--", "/bin/true"][..],
        &["if-scope-file", "a//b", "--", "/bin/true"][..],
        &["if-scope-file", "a\\b", "--", "/bin/true"][..],
        &["if-scope-file", "dir", "--", "   "][..],
    ] {
        let (code, stdout, stderr) = run_bin(args, b"");
        assert_eq!(code, 1, "args={args:?}");
        assert_eq!(stdout, expected, "args={args:?}");
        assert!(stderr.is_empty(), "args={args:?}");
    }
}

#[test]
fn end_to_end_with_python_agentkit_restoration_and_exhaustion_fast_path() {
    let root = temp_dir("scope-file-e2e");
    let home = root.join("home");
    fs::create_dir_all(&home).unwrap();
    let doc = home.join("guide.md");
    fs::write(&doc, "Read this entire guide before editing any files.\n").unwrap();

    let repo_src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("src");
    let wrapper = root.join("agentkit-wrap");
    let counter_log = root.join("calls.log");
    let script = format!(
        "#!/usr/bin/env python3\nimport os, subprocess, sys\nwith open({log:?}, 'a') as f:\n    f.write('1\\n')\nenv = dict(os.environ, PYTHONPATH={src:?})\nproc = subprocess.run([sys.executable, '-m', 'agentkit', *sys.argv[1:]], env=env)\nsys.exit(proc.returncode)\n",
        log = counter_log.to_str().unwrap(),
        src = repo_src.to_str().unwrap(),
    );
    fs::write(&wrapper, script).unwrap();
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).unwrap();

    let start_ev = json!({
        "event": "SessionStart",
        "agent": "claude",
        "launch": "interactive-cli",
        "automated": false,
        "session_id": "e2e-sid-1",
        "cwd": root.to_str().unwrap(),
    })
    .to_string();
    let mut init_child = Command::new(&wrapper)
        .args([
            "restoration",
            "--default",
            "interactive-cli=~/guide.md",
            "--max-nudges",
            "2",
            "--home",
            home.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    init_child
        .stdin
        .take()
        .unwrap()
        .write_all(start_ev.as_bytes())
        .unwrap();
    let init_out = init_child.wait_with_output().unwrap();
    assert!(init_out.status.success());

    let post_ev = json!({
        "event": "PostTool",
        "agent": "claude",
        "launch": "interactive-cli",
        "automated": false,
        "session_id": "e2e-sid-1",
        "tool_class": "shell",
        "command": "git status",
        "cwd": root.to_str().unwrap(),
    })
    .to_string();

    let gate_args = [
        "--home",
        home.to_str().unwrap(),
        "if-scope-file",
        "subscriptions/.pending",
        "--",
        wrapper.to_str().unwrap(),
        "restoration",
        "--max-nudges",
        "2",
        "--home",
        home.to_str().unwrap(),
    ];

    let (cg1, outg1, errg1) = run_bin(&gate_args, post_ev.as_bytes());
    assert_eq!(cg1, 0, "stderr={errg1}");
    assert!(outg1.is_empty(), "grace call 1 out={outg1}");

    let (c1, out1, err1) = run_bin(&gate_args, post_ev.as_bytes());
    assert_eq!(c1, 0, "stderr={err1}");
    assert!(out1.contains("reminder 1/2"), "out1={out1}");

    let (cg2, outg2, errg2) = run_bin(&gate_args, post_ev.as_bytes());
    assert_eq!(cg2, 0, "stderr={errg2}");
    assert!(outg2.is_empty(), "grace call 2 out={outg2}");

    let (c2, out2, err2) = run_bin(&gate_args, post_ev.as_bytes());
    assert_eq!(c2, 0, "stderr={err2}");
    assert!(out2.contains("reminder 2/2"), "out2={out2}");

    let calls_before = fs::read_to_string(&counter_log).unwrap().lines().count();
    let (c3, out3, err3) = run_bin(&gate_args, post_ev.as_bytes());
    assert_eq!(c3, 0, "stderr={err3}");
    assert!(out3.is_empty());
    let calls_after = fs::read_to_string(&counter_log).unwrap().lines().count();
    assert_eq!(
        calls_before, calls_after,
        "fast-path must not spawn Python after exhaustion"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn streams_stdout_incrementally_and_stops_when_sink_closes() {
    use agentkit_hooks_runner::cli::run_cli_with_io;

    let root = temp_dir("scope-file-stream");
    let home = root.join("home");
    fs::create_dir_all(&home).unwrap();
    let scope_id = session_folder_name("sid-stream").unwrap();
    touch_scope_file(&home, "flags/.pending", &scope_id);

    let (stub, _) = make_stub(
        &root,
        "big-out",
        "chunk = b'x' * 65536\nfor _ in range(64):\n    sys.stdout.buffer.write(chunk)\n    sys.stdout.buffer.flush()",
    );
    let ev = json!({
        "event": "PostTool",
        "agent": "claude",
        "launch": "interactive-cli",
        "session_id": "sid-stream",
    })
    .to_string();

    let argv = vec![
        "--home".to_string(),
        home.to_str().unwrap().to_string(),
        "if-scope-file".to_string(),
        "flags/.pending".to_string(),
        "--".to_string(),
        stub.to_str().unwrap().to_string(),
    ];

    let mut chunks = 0usize;
    let mut total = 0usize;
    let code = run_cli_with_io(
        &argv,
        None,
        |_| ev.clone(),
        |bytes| {
            chunks += 1;
            total += bytes.len();
            assert!(bytes.len() <= 8192, "chunk exceeded streaming buffer");
            true
        },
    );
    assert_eq!(code, 0);
    assert_eq!(total, 64 * 65536);
    assert!(chunks >= 512);

    let mut received = 0usize;
    let stop_code = run_cli_with_io(
        &argv,
        None,
        |_| ev.clone(),
        |bytes| {
            received += bytes.len();
            false
        },
    );
    assert!(received > 0 && received <= 8192);
    assert_ne!(stop_code, 0);
    let _ = fs::remove_dir_all(&root);
}
