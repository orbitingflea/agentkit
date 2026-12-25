use super::wrong_use;
use crate::inbox::{decode_t3_inbox_target, session_folder_name};
use crate::shapes::{parse_json_lenient_surrogates, path_join, runner_paths};
use agentkit_hook_common::t3::js_trim;
use serde_json::Value;
use std::fs;
use std::io::{self, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Command, Stdio};

pub(super) const IF_SCOPE_FILE_USAGE: &str = "if-scope-file <rel-dir> -- <cmd>...";

fn is_safe_rel_dir(rel: &str) -> bool {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\0') || rel.contains('\\') {
        return false;
    }
    rel.split('/').all(|seg| !matches!(seg, "" | "." | ".."))
}

fn parse_if_scope_file(args: &[String]) -> Option<(&str, &str, &[String])> {
    if args.len() < 3 || args[1] != "--" || !is_safe_rel_dir(&args[0]) {
        return None;
    }
    let prog = args[2].as_str();
    if js_trim(prog).is_empty() || prog.contains('\0') {
        return None;
    }
    Some((args[0].as_str(), prog, &args[3..]))
}

fn scope_id_from_event_json(raw: &str) -> Option<String> {
    let Value::Object(obj) = parse_json_lenient_surrogates(raw).ok()? else {
        return None;
    };
    match obj.get("inbox_target") {
        None | Some(Value::Null) => {}
        Some(Value::String(tok)) => {
            if !js_trim(tok).is_empty() {
                return decode_t3_inbox_target(tok).ok().map(|t| t.folder_name);
            }
        }
        Some(_) => return None,
    }
    let sid = obj.get("session_id").and_then(Value::as_str)?;
    session_folder_name(sid).ok()
}

fn scope_file_exists(state_dir: &str, rel_dir: &str, scope_id: &str) -> bool {
    let mut cur = state_dir.to_string();
    for seg in rel_dir.split('/') {
        cur = path_join(&cur, seg);
        if !fs::symlink_metadata(&cur)
            .map(|meta| meta.is_dir())
            .unwrap_or(false)
        {
            return false;
        }
    }
    let target = path_join(&cur, scope_id);
    fs::symlink_metadata(&target)
        .map(|meta| meta.is_file())
        .unwrap_or(false)
}

fn forward_command(prog: &str, cmd_args: &[String], stdin_text: &str) -> i32 {
    let mut cmd = Command::new(prog);
    cmd.args(cmd_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    unsafe {
        cmd.pre_exec(|| {
            libc::signal(libc::SIGPIPE, libc::SIG_DFL);
            Ok(())
        });
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            let _ = writeln!(io::stderr(), "error: cannot run {prog}: {err}");
            return 1;
        }
    };
    let child_stdin = child.stdin.take();
    let payload = stdin_text.as_bytes();
    let status = std::thread::scope(|scope| {
        if let Some(mut stdin_pipe) = child_stdin {
            scope.spawn(move || {
                let _ = stdin_pipe.write_all(payload);
            });
        }
        child.wait()
    });
    match status {
        Ok(st) => st
            .code()
            .unwrap_or_else(|| 128 + st.signal().unwrap_or_default()),
        Err(err) => {
            let _ = writeln!(io::stderr(), "error: wait {prog} failed: {err}");
            1
        }
    }
}

pub(super) fn run_if_scope_file<R, W>(
    args: &[String],
    home: Option<&str>,
    read_input: &mut R,
    print: &mut W,
) -> i32
where
    R: FnMut(Option<usize>) -> String,
    W: FnMut(&str) -> bool,
{
    let Some((rel_dir, prog, cmd_args)) = parse_if_scope_file(args) else {
        return wrong_use(&format!("if-scope-file takes {IF_SCOPE_FILE_USAGE}"), print);
    };
    let stdin_text = read_input(None);
    let Some(scope_id) = scope_id_from_event_json(&stdin_text) else {
        return 0;
    };
    let paths = runner_paths(home);
    if !scope_file_exists(&paths.state_dir, rel_dir, &scope_id) {
        return 0;
    }
    forward_command(prog, cmd_args, &stdin_text)
}
