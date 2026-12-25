use super::target_args::TargetArgs;
use super::wrong_use;
use crate::resume::{resume_session, ResumeOptions, ResumeResult, MAX_RESUME_TEXT_CHARS};

const RESUME_USAGE: &str = "resume [--idle-only] [--silent] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <inbox-target>) [text|-]";

struct ParsedResume {
    idle_only: bool,
    silent: bool,
    json: bool,
    target: TargetArgs,
    words: Vec<String>,
}

fn parse_resume(args: &[String]) -> Option<ParsedResume> {
    let mut idle_only = false;
    let mut silent = false;
    let mut json = false;
    let mut target = TargetArgs::default();

    let mut at = 0usize;
    while let Some(word) = args.get(at).map(String::as_str) {
        if !word.starts_with("--") {
            break;
        }
        let flag = match word {
            "--" => {
                at += 1;
                break;
            }
            "--idle-only" => &mut idle_only,
            "--silent" => &mut silent,
            "--json" => &mut json,
            _ if target.try_consume(args, &mut at).ok()? => continue,
            _ => return None,
        };
        *flag = true;
        at += 1;
    }
    if !target.validate() {
        return None;
    }
    Some(ParsedResume {
        idle_only,
        silent,
        json,
        target,
        words: args[at..].to_vec(),
    })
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
    let Some((target, text_word)) = parsed.target.resolve_with_text(&parsed.words, true) else {
        return wrong_use(&format!("resume takes {RESUME_USAGE}"), print);
    };
    let message = match text_word {
        None | Some("-") => read_input(Some(MAX_RESUME_TEXT_CHARS * 4)),
        Some(s) => s.to_string(),
    };
    let opts = ResumeOptions {
        idle_only: parsed.idle_only,
        silent: parsed.silent,
        home_folder: home.map(ToString::to_string),
        timeout_seconds: None,
    };
    let result = resume_session(&target, &message, &opts);
    emit_resume_result(&result, parsed.json, print)
}
