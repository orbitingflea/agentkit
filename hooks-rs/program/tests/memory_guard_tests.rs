use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn guard() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_agentkit-hooks-runner"));
    cmd.arg("agentkit-memory-write-guard");
    cmd
}

fn make_temp_dir(prefix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "{prefix}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_rust(
    host_cfg: Option<&Path>,
    stdin_text: &str,
    extra_env: &[(&str, &str)],
) -> (i32, String) {
    let mut cmd = guard();
    if let Some(cfg) = host_cfg {
        let config_home = cfg.with_extension("xdg");
        let link = config_home.join("agentkit-memory/host.toml");
        if !link.exists() {
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(cfg, &link).unwrap();
        }
        cmd.env("XDG_CONFIG_HOME", config_home);
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin_text.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
    )
}

#[test]
fn pretool_write_guard_enforces_protected_roots() {
    let tmp = make_temp_dir("agentkit-memory-guard-parity");
    let synced = tmp.join("synced");
    let local = tmp.join("local");
    let other = tmp.join("other");
    let link_parent = tmp.join("nested").join("link-parent");
    fs::create_dir_all(synced.join("v3/items")).unwrap();
    fs::create_dir_all(local.join("v3/items")).unwrap();
    fs::create_dir_all(&other).unwrap();
    fs::create_dir_all(&link_parent).unwrap();
    let link_dir = tmp.join("link-dir");
    symlink(&link_parent, &link_dir).unwrap();
    let sym_to_synced = other.join("alias-item.md");
    symlink(synced.join("v3/items/s-03k9ma10001.md"), &sym_to_synced).unwrap();

    // Config using relative `link-dir/../synced` (lexical abspath before realpath!) + absolute local.
    let cfg = tmp.join("host.toml");
    fs::write(
        &cfg,
        format!(
            "[host]\nid = \"test-host\"\ntag = \"a1\"\n[paths]\nsynced = \"link-dir/../synced\"\nlocal = \"{}\"\n[sources]\nrepo_root = \"other\"\n",
            local.display()
        ),
    )
    .unwrap();

    let s_item = synced.join("v3/items/s-03k9ma10001.md");
    let l_item = local.join("v3/items/l-03k9ma10001.md");
    let other_file = other.join("ok.txt");
    let s_str = s_item.display().to_string();
    let l_str = l_item.display().to_string();
    let other_str = other_file.display().to_string();
    let sym_str = sym_to_synced.display().to_string();
    let synced_str = synced.display().to_string();
    let other_dir_str = other.display().to_string();

    let cases: Vec<(&str, serde_json::Value)> = vec![
        (
            "edit direct synced",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "edit",
                "session_id": "sess-1",
                "cwd": other_dir_str,
                "files": [{"file_path": s_str}]
            }),
        ),
        (
            "edit relative via cwd into synced",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "edit",
                "session_id": "-lead-dash",
                "cwd": synced_str,
                "files": [{"file_path": "v3/items/new.md"}]
            }),
        ),
        (
            "edit symlink into synced with space session",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "edit",
                "session_id": "sess with 'quote'",
                "cwd": other_dir_str,
                "files": [{"file_path": sym_str}]
            }),
        ),
        (
            "edit outside protected stores",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "edit",
                "session_id": "sess-1",
                "cwd": other_dir_str,
                "files": [{"file_path": other_str}]
            }),
        ),
        (
            "shell redirect into local",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "",
                "cwd": other_dir_str,
                "command": format!("echo hi >> {l_str}")
            }),
        ),
        (
            "shell read redirect from synced into other is allowed",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "s1",
                "cwd": other_dir_str,
                "command": format!("tee {other_str} < {s_str} 2>&1")
            }),
        ),
        (
            "shell heredoc mentioning synced path is allowed",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "s1",
                "cwd": other_dir_str,
                "command": format!("cat <<'EOF' > {other_str}\nrm -rf {s_str}\nEOF")
            }),
        ),
        (
            "shell quoted and commented synced path is allowed",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "s1",
                "cwd": other_dir_str,
                "command": format!("echo '{s_str}' \"rm {l_str}\" # > {s_str}")
            }),
        ),
        (
            "shell sed -i blocks destination",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "s1",
                "cwd": other_dir_str,
                "command": format!("sed -i 's/a/b/' {s_str}")
            }),
        ),
        (
            "shell cp from synced to other is allowed",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "s1",
                "cwd": other_dir_str,
                "command": format!("cp {s_str} {other_str}")
            }),
        ),
        (
            "shell cp from other to synced is blocked",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "s1",
                "cwd": other_dir_str,
                "command": format!("cp {other_str} {s_str}")
            }),
        ),
        (
            "shell clobber redirect >| blocks",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "s1",
                "cwd": other_dir_str,
                "command": format!("printf x >| {l_str}")
            }),
        ),
        (
            "non-PreTool event ignored",
            serde_json::json!({
                "event": "PostTool",
                "tool_class": "edit",
                "files": [{"file_path": s_str}]
            }),
        ),
        (
            "shell heredoc after quoted fake opener is allowed",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "shell",
                "session_id": "s1",
                "cwd": other_dir_str,
                "command": format!("echo \"<<FAKE\"; cat <<END > {other_str}\nrm -rf {s_str}\nEND")
            }),
        ),
        (
            "edit with doubled slash after tilde still guards home store",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "edit",
                "session_id": "s1",
                "cwd": other_dir_str,
                "files": [{"file_path": "~//synced/v3/items/s-03k9ma10001.md"}]
            }),
        ),
        (
            "PreTool read tool_class ignored",
            serde_json::json!({
                "event": "PreTool",
                "tool_class": "read",
                "files": [{"file_path": s_str}]
            }),
        ),
    ];

    let expected: [Option<&str>; 16] = [
        Some("--session sess-1"),
        Some("--session=-lead-dash"),
        Some("--session 'sess with '\"'\"'quote'\"'\"''"),
        None,
        Some("--transcript <path>"),
        None,
        None,
        None,
        Some("--session s1"),
        None,
        Some("--session s1"),
        Some("--session s1"),
        None,
        None,
        Some("--session s1"),
        None,
    ];
    let tmp_str = tmp.display().to_string();
    for ((label, payload), expect) in cases.iter().zip(expected) {
        let text = serde_json::to_string(payload).unwrap();
        let (rc_rs, out_rs) = run_rust(Some(&cfg), &text, &[("HOME", &tmp_str)]);
        assert_eq!(rc_rs, 0, "rust rc for {label}");
        match expect {
            Some(snippet) => {
                let v: serde_json::Value = serde_json::from_str(&out_rs).unwrap();
                assert_eq!(v["decision"], "block", "{label}");
                assert!(
                    v["reason"].as_str().unwrap().contains(snippet),
                    "{label}: {v}"
                );
            }
            None => assert_eq!(out_rs, "", "expected allow for {label}"),
        }
    }

    // A `host.toml` that is not TOML gives no roots, so nothing is blocked.
    let broken = tmp.join("broken.toml");
    fs::write(&broken, "[paths\n").unwrap();
    let edit_payload = serde_json::to_string(&cases[0].1).unwrap();
    assert_eq!(
        run_rust(Some(&broken), &edit_payload, &[]),
        (0, String::new())
    );

    // Malformed JSON fails open.
    let (rc_rs, out_rs) = run_rust(Some(&cfg), "{not json", &[("HOME", &tmp_str)]);
    assert_eq!(rc_rs, 0);
    assert_eq!(out_rs, "");

    let nested = format!("{}{}{}", "[".repeat(160), "1", "]".repeat(160));
    let deep_edit = format!(
        r#"{{"event":"PreTool","tool_class":"edit","session_id":"s1","cwd":{:?},"files":[{{"file_path":{:?}}}],"extra":{nested}}}"#,
        other_dir_str, s_str
    );
    let (rc_deep, out_deep) = run_rust(Some(&cfg), &deep_edit, &[("HOME", &tmp_str)]);
    assert_eq!(rc_deep, 0);
    assert!(out_deep.contains("\"decision\": \"block\""));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pretool_write_guard_protects_a_shared_pool_copy() {
    let tmp = make_temp_dir("agentkit-memory-guard-copy");
    let synced = tmp.join("synced");
    fs::create_dir_all(synced.join("v3/items")).unwrap();
    let cfg = tmp.join("host.toml");
    fs::write(
        &cfg,
        "[paths]\nsynced = \"synced\"\nsynced_url = \"http://memory-host:8766\"\n",
    )
    .unwrap();
    let write = |path: PathBuf| {
        let payload = serde_json::json!({
            "event": "PreTool",
            "tool_class": "edit",
            "session_id": "sess-1",
            "cwd": tmp,
            "files": [{"file_path": path}]
        });
        run_rust(Some(&cfg), &payload.to_string(), &[]).1
    };
    let blocked = write(synced.join("v3/items/new.md"));
    let allowed = write(tmp.join("notes.md"));
    fs::remove_dir_all(&tmp).unwrap();
    let answer: serde_json::Value = serde_json::from_str(&blocked).unwrap();
    assert_eq!(answer["decision"], "block");
    assert_eq!(allowed, "");
}

#[test]
fn pretool_write_guard_covers_each_way_to_change_a_pool() {
    let tmp = make_temp_dir("agentkit-memory-guard-ways");
    let items = tmp.join("synced/v3/items");
    let other = tmp.join("other");
    fs::create_dir_all(&items).unwrap();
    fs::create_dir_all(&other).unwrap();
    let cfg = tmp.join("host.toml");
    fs::write(
        &cfg,
        "[paths]\nsynced = \"synced\"\n[extractor]\nchunk_step_tokens = 0\n",
    )
    .unwrap();
    let blocks = |fields: serde_json::Value| {
        let mut payload = serde_json::json!({"event": "PreTool", "session_id": "s1"});
        let target = payload.as_object_mut().unwrap();
        target.extend(fields.as_object().unwrap().clone());
        let (code, out) = run_rust(Some(&cfg), &payload.to_string(), &[]);
        assert_eq!(code, 0);
        out.contains("\"decision\": \"block\"")
    };
    let shell = |cwd: &Path, command: String| {
        blocks(serde_json::json!({"tool_class": "shell", "cwd": cwd, "command": command}))
    };
    let item = items.join("s-03k9ma10001.md");
    let item = item.display();

    assert!(blocks(serde_json::json!({
        "tool_class": "edit",
        "cwd": other,
        "files": [{"file_path": "notes.md"}, {"file_path": item.to_string()}]
    })));
    assert!(shell(&other, format!("mv {item} saved.md")));
    assert!(shell(&other, format!("echo hi | tee -a {item}")));
    assert!(shell(&items, "echo hi > new.md".into()));
    assert!(shell(&items, "rm s-03k9ma10001.md".into()));
    assert!(!shell(&other, "echo hi > new.md".into()));
    assert!(!shell(&items, format!("cat {item}")));

    fs::remove_dir_all(&tmp).unwrap();
}
