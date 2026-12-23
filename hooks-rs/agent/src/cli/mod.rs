mod drain_cmd;
pub mod inspect_cmd;
mod io;
mod post_cmd;
mod resume_cmd;
mod scope_file_cmd;
mod target_args;

pub use io::{ignore_sigpipe, read_stdin, read_stdin_up_to, write_all_fd, write_bytes_to_stdout};

use crate::runner::run_hooks_transaction_with_skip;
use crate::shapes::{path_basename, path_dirname, try_resolve_home, Agent};
use agentkit_hook_common::t3::real_path;
use crate::wake::scan_inbox_wakes;

pub(super) const INBOX_WAKE_SCAN_USAGE: &str = "wake-scan [--json]";

const USAGE: &str = "\
Usage: agentkit-hooks-runner [--home <dir>] <command>
  run <claude|codex|agy> <native event>   answer one hook call (the agents start this)
  resume [--idle-only] [--silent] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <inbox-target>) [text|-]
                                          resume a T3-managed thread (stdin without text)
  inbox post [--deadline-seconds <n> | --deadline-at <iso> | --no-deadline] [--wake-after-seconds <n>] [--key <idempotency-key>] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <target>) [text|-]
                                          post a message to a session or T3 inbox (stdin without text)
  inbox drain [--json | --raw-framed] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <target>)
                                          atomically claim and remove unread messages for a target
  inbox wake-scan [--json]
                                          scan T3 inboxes for due wakes and expired messages
  inspect --json [--user] [--project-of <dir>]...
                                          inspect host config, hook rules, and recent failures as JSON
  if-scope-file <rel-dir> -- <cmd>...
                                          run <cmd>... with stdin if <state-dir>/<rel-dir>/<scope-id> is a file
";

pub(super) fn wrong_use(problem: &str, print_fn: &mut dyn FnMut(&str) -> bool) -> i32 {
    print_fn(&format!("error: {problem}\n{USAGE}"));
    1
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invocation {
    pub home: Option<String>,
    pub words: Vec<String>,
}

fn is_home_flag(word: &str) -> bool {
    word == "--home" || word.starts_with("--home=")
}

pub fn parse_arguments(argv: &[String], default_home: Option<String>) -> Option<Invocation> {
    let at = if argv.first().is_some_and(|w| is_home_flag(w)) {
        Some(0)
    } else if matches!(
        argv.first().map(String::as_str),
        Some("inbox") | Some("resume") | Some("inspect") | Some("if-scope-file")
    ) {
        None
    } else {
        argv.iter().position(|w| is_home_flag(w))
    };
    let Some(at) = at else {
        return Some(Invocation {
            home: default_home,
            words: argv.to_vec(),
        });
    };
    let (home, skip) = if let Some(inline) = argv[at].strip_prefix("--home=") {
        (inline, 1)
    } else {
        (argv.get(at + 1)?.as_str(), 2)
    };
    if home.is_empty() {
        return None;
    }
    let mut words = Vec::with_capacity(argv.len().saturating_sub(skip));
    words.extend_from_slice(&argv[..at]);
    words.extend_from_slice(&argv[at + skip..]);
    Some(Invocation {
        home: Some(home.to_string()),
        words,
    })
}

/// Derives canonical `<home>` from `<home>/.agentkit/hooks-runner/<bin>` via OS `realpath` on its folder.
/// Never joins bare PATH names (without `/`) with `cwd`.
pub fn runner_home_from_argv0(argv0: Option<&str>) -> Option<String> {
    let raw = argv0?;
    if !raw.contains('/') {
        return None;
    }
    let runner_dir = real_path(&path_dirname(raw)).ok()?;
    let agentkit_dir = path_dirname(&runner_dir);
    if path_basename(&runner_dir) == "hooks-runner" && path_basename(&agentkit_dir) == ".agentkit" {
        Some(path_dirname(&agentkit_dir))
    } else {
        None
    }
}

pub fn run_cli_with_io<R, W>(
    argv: &[String],
    default_home: Option<String>,
    mut read_input: R,
    mut print_bytes: W,
) -> i32
where
    R: FnMut(Option<usize>) -> String,
    W: FnMut(&[u8]) -> bool,
{
    let Some(invocation) = parse_arguments(argv, default_home) else {
        let mut print = |s: &str| print_bytes(s.as_bytes());
        return wrong_use("--home needs a folder", &mut print);
    };
    let command = invocation.words.first().map(String::as_str);
    let args = invocation.words.get(1..).unwrap_or(&[]);
    let home = match try_resolve_home(invocation.home.as_deref()) {
        Ok(h) => h,
        Err(err) => {
            if matches!(command, None | Some("help") | Some("--help") | Some("-h")) {
                print_bytes(USAGE.as_bytes());
                return 0;
            }
            if command == Some("run") {
                return 0;
            }
            print_bytes(format!("error: {err}\n").as_bytes());
            return 1;
        }
    };
    let home = Some(home.as_str());

    match command {
        Some("run") => {
            let mut print = |s: &str| print_bytes(s.as_bytes());
            let (skip_parent, run_args) = match args.first().map(String::as_str) {
                Some("--skip-parent") => (true, &args[1..]),
                _ => (false, args),
            };
            if let Some(agent) = run_args.first().and_then(|s| Agent::parse(s)) {
                let native_event = run_args.get(1).map(String::as_str).unwrap_or("");
                let stdin_text = read_input(None);
                let mut run = run_hooks_transaction_with_skip(
                    agent,
                    native_event,
                    &stdin_text,
                    home,
                    skip_parent,
                );
                let written = print(&run.stdout);
                run.settle(written);
            }
            0
        }
        Some("resume") => {
            let mut print = |s: &str| print_bytes(s.as_bytes());
            resume_cmd::run_resume(args, home, &mut read_input, &mut print)
        }
        Some("inbox") => match args.first().map(String::as_str) {
            Some("wake-scan") => {
                let mut print = |s: &str| print_bytes(s.as_bytes());
                let rest = &args[1..];
                let json_flag = rest.len() == 1 && rest[0] == "--json";
                if !rest.is_empty() && !json_flag {
                    return wrong_use(
                        &format!("inbox wake-scan takes {INBOX_WAKE_SCAN_USAGE}"),
                        &mut print,
                    );
                }
                match scan_inbox_wakes(home) {
                    Ok(report) => {
                        if json_flag {
                            let line = format!(
                                "{}\n",
                                serde_json::to_string(&report).unwrap_or_else(|_| "{}".to_string())
                            );
                            print(&line);
                        } else {
                            print(&format!(
                                "scanned={} dispatched={} resumed={} skipped={} failed={} cleaned={}\n",
                                report.scanned,
                                report.wakes_dispatched,
                                report.resumed,
                                report.skipped,
                                report.failed,
                                report.cleaned
                            ));
                        }
                        0
                    }
                    Err(err) => {
                        print(&format!("error: {err}\n"));
                        1
                    }
                }
            }
            Some("drain") => {
                drain_cmd::run_inbox_drain(&args[1..], home, &mut read_input, &mut print_bytes)
            }
            Some("post") => {
                let mut print = |s: &str| print_bytes(s.as_bytes());
                post_cmd::run_inbox_post(&args[1..], home, &mut read_input, &mut print)
            }
            _ => {
                let mut print = |s: &str| print_bytes(s.as_bytes());
                wrong_use(
                    &format!(
                        "inbox takes {} | {INBOX_WAKE_SCAN_USAGE}",
                        post_cmd::INBOX_POST_USAGE
                    ),
                    &mut print,
                )
            }
        },
        Some("inspect") => {
            let mut print = |s: &str| print_bytes(s.as_bytes());
            inspect_cmd::run_inspect_cli(args, home, USAGE, &mut print)
        }
        Some("if-scope-file") => {
            scope_file_cmd::run_if_scope_file(args, home, &mut read_input, &mut print_bytes)
        }
        None | Some("help") | Some("--help") | Some("-h") => {
            print_bytes(USAGE.as_bytes());
            0
        }
        Some(other) => {
            let mut print = |s: &str| print_bytes(s.as_bytes());
            wrong_use(&format!("unknown command {other}"), &mut print)
        }
    }
}

pub fn run_cli<F, R>(
    argv: &[String],
    default_home: Option<String>,
    mut read_input: R,
    print: F,
) -> i32
where
    R: FnMut() -> String,
    F: FnMut(&[u8]) -> bool,
{
    run_cli_with_io(argv, default_home, |_| read_input(), print)
}
