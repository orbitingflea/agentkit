use agentkit_hooks_runner::launch::{
    agent_process_with_skip, has_direct_t3_server_ancestor, is_t3_launcher_proxy,
    is_t3_managed_argv, is_t3_server_process, parse_linux_cmdline, parse_linux_stat_ppid,
    parse_macos_procargs2, parse_ps_output, program_name, ProcessEntry,
};
use agentkit_hooks_runner::shapes::Agent;
use std::collections::HashMap;

fn vec_s(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[test]
fn program_name_handles_js_interpreters_and_eval() {
    assert_eq!(
        program_name(&vec_s(&["node", "/opt/codex/bin/codex.js", "exec"])),
        "codex.js"
    );
    assert_eq!(
        program_name(&vec_s(&[
            "node",
            "--import",
            "tsx",
            "/opt/t3code/apps/server/src/bin.ts"
        ])),
        "bin.ts"
    );
    assert_eq!(
        program_name(&vec_s(&[
            "/opt/nodejs/bin/node",
            "--input-type=module",
            "-e",
            "import * as Net from 'node:net'; /* NodeChildProcessProxy */"
        ])),
        ""
    );
    assert_eq!(program_name(&vec_s(&["node", "-p", "1+1"])), "");
}

#[test]
fn t3_server_entrypoint_and_launcher_proxy_strictness() {
    assert!(is_t3_server_process(&vec_s(&[
        "node",
        "/opt/t3code/apps/server/src/bin.ts",
        "start"
    ])));
    assert!(is_t3_server_process(&vec_s(&[
        "node",
        "--enable-source-maps",
        "/opt/t3code/apps/server/dist/bin.mjs"
    ])));
    assert!(is_t3_server_process(&vec_s(&[
        "/usr/local/bin/t3",
        "start",
        "--base-dir",
        "/srv/t3"
    ])));
    assert!(is_t3_server_process(&vec_s(&[
        "/opt/t3code/apps/server/dist/bin.mjs",
        "start"
    ])));

    assert!(!is_t3_server_process(&vec_s(&[
        "node",
        "/tmp/evil.js",
        "/opt/t3code/apps/server/src/bin.ts"
    ])));
    assert!(!is_t3_server_process(&vec_s(&[
        "python3",
        "/opt/t3code/apps/server/src/bin.ts"
    ])));
    assert!(!is_t3_server_process(&vec_s(&[
        "cat",
        "/opt/t3code/apps/server/src/bin.ts"
    ])));
    assert!(!is_t3_server_process(&vec_s(&[
        "node",
        "-e",
        "console.log('apps/server/src/bin.ts')"
    ])));
    assert!(!is_t3_server_process(&vec_s(&[
        "node",
        "/tmp/other.js",
        "--base-dir",
        "/srv/t3"
    ])));
    assert!(!is_t3_server_process(&vec_s(&[
        "/usr/local/bin/t3",
        "__process-launcher"
    ])));

    assert!(is_t3_launcher_proxy(&vec_s(&[
        "/usr/local/bin/t3",
        "__process-launcher"
    ])));
    assert!(is_t3_launcher_proxy(&vec_s(&[
        "node",
        "--input-type=module",
        "-e",
        "const x = 'NodeChildProcessProxy';"
    ])));
    assert!(!is_t3_launcher_proxy(&vec_s(&[
        "node",
        "script.js",
        "NodeChildProcessProxy"
    ])));
}

#[test]
fn strict_pre_double_dash_option_parsing() {
    assert!(is_t3_managed_argv(
        Agent::Claude,
        &vec_s(&["claude", "--input-format", "stream-json"])
    ));
    assert!(is_t3_managed_argv(
        Agent::Claude,
        &vec_s(&["claude", "--input-format=stream-json"])
    ));
    assert!(!is_t3_managed_argv(
        Agent::Claude,
        &vec_s(&["claude", "-p", "--input-format", "stream-json"])
    ));
    assert!(!is_t3_managed_argv(
        Agent::Claude,
        &vec_s(&["claude", "--", "--input-format", "stream-json"])
    ));
    assert!(is_t3_managed_argv(
        Agent::Claude,
        &vec_s(&["claude", "-n", "-p", "--input-format", "stream-json"])
    ));
    assert!(is_t3_managed_argv(
        Agent::Codex,
        &vec_s(&["codex", "-c", "foo=bar", "app-server"])
    ));
    assert!(!is_t3_managed_argv(
        Agent::Codex,
        &vec_s(&["codex", "--", "app-server"])
    ));
    assert!(is_t3_managed_argv(
        Agent::Agy,
        &vec_s(&["agy", "--log-file", "/tmp/a.log", "acp"])
    ));
    assert!(!is_t3_managed_argv(
        Agent::Agy,
        &vec_s(&["agy", "--", "acp"])
    ));
    assert!(!is_t3_managed_argv(
        Agent::Claude,
        &vec_s(&["claude", "--input-format=", "--input-format", "stream-json"])
    ));
    assert!(!is_t3_managed_argv(
        Agent::Codex,
        &vec_s(&["codex", "-c", "app-server", "chat"])
    ));
    assert!(!is_t3_managed_argv(
        Agent::Agy,
        &vec_s(&["agy", "-log-file", "acp", "chat"])
    ));
    assert!(is_t3_managed_argv(
        Agent::Agy,
        &vec_s(&["agy", "-log-file", "/tmp/a.log", "acp"])
    ));
    assert!(is_t3_server_process(&vec_s(&[
        "node",
        "-r",
        "-e",
        "/opt/t3code/apps/server/src/bin.ts"
    ])));
    assert!(is_t3_server_process(&vec_s(&[
        "node",
        "--",
        "/opt/t3code/apps/server/src/bin.ts"
    ])));
    assert!(is_t3_launcher_proxy(&vec_s(&[
        "node",
        "--eval=NodeChildProcessProxy"
    ])));
    assert!(!is_t3_launcher_proxy(&vec_s(&[
        "node",
        "-e=NodeChildProcessProxy"
    ])));
}

#[test]
fn direct_t3_server_ancestor_verification() {
    let make_table = |entries: Vec<ProcessEntry>| {
        let map: HashMap<i32, ProcessEntry> = entries.into_iter().map(|e| (e.pid, e)).collect();
        move |pid: i32| map.get(&pid).cloned()
    };

    let direct = make_table(vec![ProcessEntry {
        pid: 100,
        ppid: 1,
        argv: vec_s(&["node", "/opt/t3code/apps/server/src/bin.ts", "start"]),
    }]);
    assert!(has_direct_t3_server_ancestor(
        100,
        Agent::Claude,
        &vec_s(&["claude", "--input-format", "stream-json"]),
        direct
    ));

    let via_proxy = make_table(vec![
        ProcessEntry {
            pid: 100,
            ppid: 1,
            argv: vec_s(&["node", "/opt/t3code/apps/server/src/bin.ts", "start"]),
        },
        ProcessEntry {
            pid: 200,
            ppid: 100,
            argv: vec_s(&[
                "node",
                "--input-type=module",
                "-e",
                "/* NodeChildProcessProxy */",
            ]),
        },
    ]);
    assert!(has_direct_t3_server_ancestor(
        200,
        Agent::Codex,
        &vec_s(&["codex", "app-server"]),
        via_proxy
    ));

    let via_legacy_agy = make_table(vec![
        ProcessEntry {
            pid: 100,
            ppid: 1,
            argv: vec_s(&["node", "/opt/t3code/apps/server/dist/bin.mjs", "start"]),
        },
        ProcessEntry {
            pid: 200,
            ppid: 100,
            argv: vec_s(&[
                "node",
                "--input-type=module",
                "-e",
                "/* NodeChildProcessProxy */",
            ]),
        },
        ProcessEntry {
            pid: 300,
            ppid: 200,
            argv: vec_s(&["/usr/local/bin/agy", "acp"]),
        },
    ]);
    assert!(has_direct_t3_server_ancestor(
        300,
        Agent::Agy,
        &vec_s(&["/opt/agy_acp_server_linux_x64"]),
        via_legacy_agy
    ));

    // Spoofed via bash shell under T3 outer agent.
    let via_bash = make_table(vec![
        ProcessEntry {
            pid: 100,
            ppid: 1,
            argv: vec_s(&["node", "/opt/t3code/apps/server/src/bin.ts", "start"]),
        },
        ProcessEntry {
            pid: 200,
            ppid: 100,
            argv: vec_s(&["claude", "--input-format", "stream-json"]),
        },
        ProcessEntry {
            pid: 300,
            ppid: 200,
            argv: vec_s(&["/bin/bash", "-c", "codex app-server"]),
        },
    ]);
    assert!(!has_direct_t3_server_ancestor(
        300,
        Agent::Codex,
        &vec_s(&["codex", "app-server"]),
        via_bash
    ));

    // Nested double agy acp (>1 hop) must be rejected.
    let double_agy = make_table(vec![
        ProcessEntry {
            pid: 100,
            ppid: 1,
            argv: vec_s(&["node", "/opt/t3code/apps/server/dist/bin.mjs", "start"]),
        },
        ProcessEntry {
            pid: 200,
            ppid: 100,
            argv: vec_s(&["/usr/local/bin/agy", "acp"]),
        },
        ProcessEntry {
            pid: 300,
            ppid: 200,
            argv: vec_s(&["/usr/local/bin/agy", "acp"]),
        },
    ]);
    assert!(!has_direct_t3_server_ancestor(
        300,
        Agent::Agy,
        &vec_s(&["/opt/agy_acp_server_linux_x64"]),
        double_agy
    ));
}

#[test]
fn step0_skip_parent_preserves_all_8_hops_and_does_not_skip_cli_wrapper() {
    // Build 1 bridge/legacy-wrapper parent (pid 10) + 7 pass-through shells (pids 9..=3)
    // + agent at hop 8 (pid 2) + parent (pid 1).
    let mut table: HashMap<i32, ProcessEntry> = HashMap::new();
    table.insert(
        10,
        ProcessEntry {
            pid: 10,
            ppid: 9,
            argv: vec_s(&[
                "node",
                "/home/user/.agentkit/hooks-runner/cli.mjs",
                "run",
                "claude",
                "PreToolUse",
            ]),
        },
    );
    for p in (3..=9).rev() {
        table.insert(
            p,
            ProcessEntry {
                pid: p,
                ppid: p - 1,
                argv: vec_s(&["/bin/sh", "-c", "exec ..."]),
            },
        );
    }
    table.insert(
        2,
        ProcessEntry {
            pid: 2,
            ppid: 1,
            argv: vec_s(&["/usr/bin/claude", "--input-format", "stream-json"]),
        },
    );

    // Without --skip-parent, a non-pass-through Node parent (including legacy cli.mjs) stops the walk.
    assert!(
        agent_process_with_skip(Agent::Claude, 10, false, |pid| table.get(&pid).cloned()).is_none()
    );

    // With --skip-parent, step-0 skips the direct parent without consuming any of the 8 hops.
    let found = agent_process_with_skip(Agent::Claude, 10, true, |pid| table.get(&pid).cloned());
    assert_eq!(found.map(|(a, _)| a.pid), Some(2));

    // Starting at pid 9 (7 pass-through shells + agent at hop 8) succeeds without skip_parent.
    let found_direct =
        agent_process_with_skip(Agent::Claude, 9, false, |pid| table.get(&pid).cloned());
    assert_eq!(found_direct.map(|(a, _)| a.pid), Some(2));

    // One more pass-through shell pushes the agent to hop 9 (> MAX_ANCESTORS) and stops.
    table.insert(
        11,
        ProcessEntry {
            pid: 11,
            ppid: 9,
            argv: vec_s(&["/bin/sh", "-c", "exec ..."]),
        },
    );
    assert!(
        agent_process_with_skip(Agent::Claude, 11, false, |pid| table.get(&pid).cloned()).is_none()
    );
}

#[test]
fn linux_and_macos_process_parsers() {
    // Linux stat with spaces and ')' inside comm name.
    let stat = b"42 (my (app) name) S 17 42 42 0 -1 4194304 0 0 0 0 0 0 0 0 20 0 1 0 12345 0 0";
    assert_eq!(parse_linux_stat_ppid(stat), Some(17));

    // Linux cmdline with non-UTF-8 bytes decodes lossily.
    let cmd = b"/usr/bin/claude\0--arg\0\xff\xfe\0";
    assert_eq!(
        parse_linux_cmdline(cmd),
        vec![
            "/usr/bin/claude".to_string(),
            "--arg".to_string(),
            "\u{FFFD}\u{FFFD}".to_string()
        ]
    );

    // macOS KERN_PROCARGS2 buffer format: [argc: i32][exec_path\0...][arg0\0arg1\0...]
    let mut buf = Vec::new();
    buf.extend_from_slice(&3i32.to_ne_bytes());
    buf.extend_from_slice(b"/usr/local/bin/codex\0\0\0\0");
    buf.extend_from_slice(b"codex\0-m\0app-server\0PATH=/bin\0");
    assert_eq!(
        parse_macos_procargs2(&buf),
        Some(vec_s(&["codex", "-m", "app-server"]))
    );

    // macOS ps fallback parser.
    assert_eq!(
        parse_ps_output(500, "  123 /usr/bin/claude --input-format stream-json\n"),
        Some(ProcessEntry {
            pid: 500,
            ppid: 123,
            argv: vec_s(&["/usr/bin/claude", "--input-format", "stream-json"]),
        })
    );
}
