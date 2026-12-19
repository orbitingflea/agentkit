use super::target_args::{
    parse_js_number_value, parse_stdin_json, TargetArgs, MAX_STDIN_JSON_BYTES,
};
use super::wrong_use;
use crate::inbox::InboxTargetInput;
use crate::resume::{resume_session, ResumeOptions, ResumeResult, MAX_RESUME_TEXT_CHARS};
use crate::shapes::parse_js_f64;

const RESUME_USAGE: &str = "resume [--idle-only] [--silent] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <inbox-target>) [text|-]";

enum ParsedResume {
    StdinJson {
        json: bool,
    },
    Cli {
        idle_only: bool,
        silent: bool,
        json: bool,
        timeout_seconds: Option<f64>,
        target: TargetArgs,
        words: Vec<String>,
    },
}

fn parse_resume(args: &[String]) -> Option<ParsedResume> {
    let mut idle_only = false;
    let mut silent = false;
    let mut json = false;
    let mut stdin_json = false;
    let mut saw_double_dash = false;
    let mut timeout_seconds: Option<f64> = None;
    let mut target = TargetArgs::default();

    let mut at = 0usize;
    while let Some(word) = args.get(at).map(String::as_str) {
        if !word.starts_with("--") {
            break;
        }
        if word == "--" {
            saw_double_dash = true;
            at += 1;
            break;
        }
        if word == "--idle-only" {
            idle_only = true;
            at += 1;
        } else if word == "--silent" {
            silent = true;
            at += 1;
        } else if word == "--json" {
            json = true;
            at += 1;
        } else if word == "--stdin-json" {
            if stdin_json {
                return None;
            }
            stdin_json = true;
            at += 1;
        } else if let Some(val) = word.strip_prefix("--timeout-seconds=") {
            if timeout_seconds.is_some() {
                return None;
            }
            timeout_seconds = Some(parse_js_f64(val));
            at += 1;
        } else if word == "--timeout-seconds" {
            at += 1;
            let val = args.get(at).map(String::as_str)?;
            if timeout_seconds.is_some() {
                return None;
            }
            timeout_seconds = Some(parse_js_f64(val));
            at += 1;
        } else if target.try_consume(args, &mut at).ok()? {
            // consumed by TargetArgs
        } else {
            return None;
        }
    }

    if stdin_json {
        if idle_only
            || silent
            || timeout_seconds.is_some()
            || !target.is_empty()
            || saw_double_dash
            || at < args.len()
        {
            return None;
        }
        return Some(ParsedResume::StdinJson { json });
    }
    if !target.validate() {
        return None;
    }

    Some(ParsedResume::Cli {
        idle_only,
        silent,
        json,
        timeout_seconds,
        target,
        words: args[at..].to_vec(),
    })
}

fn parse_resume_stdin_json(
    raw: &str,
    home: Option<&str>,
) -> Result<(InboxTargetInput, String, ResumeOptions), String> {
    let payload = parse_stdin_json(raw)?;
    let target = payload.target()?;
    let message = payload.text_field();
    let mut opts = ResumeOptions {
        home_folder: home.map(ToString::to_string),
        ..Default::default()
    };
    if let Some(map) = payload.options_object()? {
        if let Some(v) = map.get("idleOnly") {
            opts.idle_only = v
                .as_bool()
                .ok_or_else(|| "invalid resume options".to_string())?;
        }
        if let Some(v) = map.get("silent") {
            opts.silent = v
                .as_bool()
                .ok_or_else(|| "invalid resume options".to_string())?;
        }
        if let Some(v) = map.get("timeoutSeconds") {
            opts.timeout_seconds = Some(parse_js_number_value(v));
        }
    }
    Ok((target, message, opts))
}

fn emit_resume_result(
    result: &ResumeResult,
    json: bool,
    print: &mut dyn FnMut(&str) -> bool,
) -> i32 {
    if json {
        let line = format!(
            "{}\n",
            serde_json::to_string(result).unwrap_or_else(|_| "{}".to_string())
        );
        print(&line);
    } else {
        match result {
            ResumeResult::Resumed { route, .. } => {
                print(&format!("resumed ({route})\n"));
            }
            ResumeResult::Skipped { reason, .. } => {
                print(&format!("skipped: {reason}\n"));
            }
            ResumeResult::Refused { reason } => {
                print(&format!("refused: {reason}\n"));
            }
            ResumeResult::Failed { reason, .. } => {
                print(&format!("error: {reason}\n"));
            }
        }
    }
    if matches!(
        result,
        ResumeResult::Resumed { .. } | ResumeResult::Skipped { .. }
    ) {
        0
    } else {
        1
    }
}

pub(super) fn run_resume<R>(
    args: &[String],
    home: Option<&str>,
    read_input: &mut R,
    print: &mut dyn FnMut(&str) -> bool,
) -> i32
where
    R: FnMut(Option<usize>) -> String,
{
    let Some(parsed) = parse_resume(args) else {
        return wrong_use(&format!("resume takes {RESUME_USAGE}"), print);
    };
    let (target, message, opts, json) = match parsed {
        ParsedResume::StdinJson { json } => {
            let raw = read_input(Some(MAX_STDIN_JSON_BYTES));
            match parse_resume_stdin_json(&raw, home) {
                Ok((target, message, opts)) => (target, message, opts, json),
                Err(reason) => {
                    return emit_resume_result(&ResumeResult::Refused { reason }, json, print);
                }
            }
        }
        ParsedResume::Cli {
            idle_only,
            silent,
            json,
            timeout_seconds,
            target,
            words,
        } => {
            let Some((target, text_word)) = target.resolve_with_text(&words, true) else {
                return wrong_use(&format!("resume takes {RESUME_USAGE}"), print);
            };
            let message = match text_word {
                None | Some("-") => read_input(Some(MAX_RESUME_TEXT_CHARS * 4)),
                Some(s) => s.to_string(),
            };
            let opts = ResumeOptions {
                idle_only,
                silent,
                home_folder: home.map(ToString::to_string),
                timeout_seconds,
            };
            (target, message, opts, json)
        }
    };
    let result = resume_session(&target, &message, &opts);
    emit_resume_result(&result, json, print)
}
