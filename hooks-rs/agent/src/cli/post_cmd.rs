use super::target_args::{
    consume_opt_str, parse_js_number_value, parse_stdin_json, TargetArgs, MAX_STDIN_JSON_BYTES,
};
use super::{wrong_use, INBOX_WAKE_SCAN_USAGE};
use crate::inbox::{
    inbox_deadline, inbox_wake_at, post_inbox, DeadlineAt, InboxTargetInput, PostInboxOptions,
    MAX_INBOX_TEXT_BYTES,
};
use crate::shapes::{iso_time, parse_iso_date_ms, parse_js_f64};
use serde_json::json;

pub(super) const INBOX_POST_USAGE: &str = "post [--deadline-seconds <n> | --deadline-at <iso> | --no-deadline] [--wake-after-seconds <n>] [--key <idempotency-key>] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <target>) [text|-]";

enum ParsedInboxPost {
    StdinJson {
        json: bool,
    },
    Cli {
        options: PostInboxOptions,
        target: TargetArgs,
        json: bool,
        words: Vec<String>,
    },
}

fn parse_inbox_post(args: &[String]) -> Option<ParsedInboxPost> {
    let mut cli_deadlines: Vec<(Option<DeadlineAt>, Option<f64>)> = Vec::new();
    let mut raw_deadline_at: Option<DeadlineAt> = None;
    let mut raw_deadline_after: Option<f64> = None;
    let mut used_raw_deadline = false;
    let mut has_no_deadline = false;
    let mut wake_after_seconds: Option<f64> = None;
    let mut idempotency_key: Option<String> = None;
    let mut lock_wait_ms: Option<f64> = None;
    let mut target = TargetArgs::default();
    let mut json = false;
    let mut stdin_json = false;
    let mut saw_double_dash = false;
    let mut saw_other = false;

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
        if word == "--json" {
            json = true;
            at += 1;
        } else if word == "--stdin-json" {
            if stdin_json {
                return None;
            }
            stdin_json = true;
            at += 1;
        } else if word == "--no-deadline" {
            saw_other = true;
            has_no_deadline = true;
            cli_deadlines.push((Some(DeadlineAt::NoDeadline), None));
            at += 1;
        } else if word == "--deadline-seconds" || word == "--deadline-at" {
            saw_other = true;
            at += 1;
            let val = args.get(at).map(String::as_str).unwrap_or("");
            if word == "--deadline-at" {
                let ms = parse_iso_date_ms(val)?;
                cli_deadlines.push((Some(DeadlineAt::Ms(ms as f64)), None));
            } else {
                let n = parse_js_f64(val) * 1000.0;
                if !n.is_finite() {
                    return None;
                }
                cli_deadlines.push((None, Some(n)));
            }
            at += 1;
        } else if let Some(val) = word.strip_prefix("--deadline-at-ms=") {
            if raw_deadline_at.is_some() {
                return None;
            }
            saw_other = true;
            used_raw_deadline = true;
            raw_deadline_at = Some(DeadlineAt::Ms(parse_js_f64(val)));
            at += 1;
        } else if word == "--deadline-at-ms" {
            at += 1;
            let val = args.get(at).map(String::as_str)?;
            if raw_deadline_at.is_some() {
                return None;
            }
            saw_other = true;
            used_raw_deadline = true;
            raw_deadline_at = Some(DeadlineAt::Ms(parse_js_f64(val)));
            at += 1;
        } else if let Some(val) = word.strip_prefix("--deadline-after-ms=") {
            if raw_deadline_after.is_some() {
                return None;
            }
            saw_other = true;
            used_raw_deadline = true;
            raw_deadline_after = Some(parse_js_f64(val));
            at += 1;
        } else if word == "--deadline-after-ms" {
            at += 1;
            let val = args.get(at).map(String::as_str)?;
            if raw_deadline_after.is_some() {
                return None;
            }
            saw_other = true;
            used_raw_deadline = true;
            raw_deadline_after = Some(parse_js_f64(val));
            at += 1;
        } else if let Some(val) = word.strip_prefix("--wake-after-seconds=") {
            if wake_after_seconds.is_some() {
                return None;
            }
            saw_other = true;
            wake_after_seconds = Some(parse_js_f64(val));
            at += 1;
        } else if word == "--wake-after-seconds" {
            at += 1;
            let val = args.get(at).map(String::as_str).unwrap_or("");
            let secs = parse_js_f64(val);
            if !secs.is_finite() || wake_after_seconds.is_some() {
                return None;
            }
            saw_other = true;
            wake_after_seconds = Some(secs);
            at += 1;
        } else if let Some(val) = word.strip_prefix("--lock-wait-ms=") {
            if lock_wait_ms.is_some() {
                return None;
            }
            saw_other = true;
            lock_wait_ms = Some(parse_js_f64(val));
            at += 1;
        } else if word == "--lock-wait-ms" {
            at += 1;
            let val = args.get(at).map(String::as_str)?;
            if lock_wait_ms.is_some() {
                return None;
            }
            saw_other = true;
            lock_wait_ms = Some(parse_js_f64(val));
            at += 1;
        } else if consume_opt_str(&mut idempotency_key, "--key", args, &mut at).ok()?
            || target.try_consume(args, &mut at).ok()?
        {
            saw_other = true;
        } else {
            return None;
        }
    }

    if stdin_json {
        if saw_other || saw_double_dash || at < args.len() {
            return None;
        }
        return Some(ParsedInboxPost::StdinJson { json });
    }

    let (deadline_at_ms, deadline_after_ms) = if used_raw_deadline {
        if cli_deadlines.len() > 1
            || cli_deadlines.iter().any(|(at_opt, after_opt)| {
                !matches!(at_opt, Some(DeadlineAt::NoDeadline)) || after_opt.is_some()
            })
        {
            return None;
        }
        let combined_at = match (has_no_deadline, raw_deadline_at) {
            (true, Some(_)) => return None,
            (true, None) => Some(DeadlineAt::NoDeadline),
            (false, at_opt) => at_opt,
        };
        (combined_at, raw_deadline_after)
    } else {
        if cli_deadlines.len() > 1 {
            return None;
        }
        cli_deadlines.into_iter().next().unwrap_or((None, None))
    };

    if !target.validate() {
        return None;
    }

    Some(ParsedInboxPost::Cli {
        options: PostInboxOptions {
            deadline_at_ms,
            deadline_after_ms,
            wake_after_seconds,
            idempotency_key,
            lock_wait_ms,
        },
        target,
        json,
        words: args[at..].to_vec(),
    })
}

fn parse_post_stdin_json(
    raw: &str,
) -> Result<(InboxTargetInput, String, PostInboxOptions), String> {
    let payload = parse_stdin_json(raw)?;
    let target = payload.target()?;
    let message = payload.text_field();
    let mut options = PostInboxOptions::default();
    if let Some(opts) = payload.options_object()? {
        if let Some(v) = opts.get("deadlineAtMs") {
            options.deadline_at_ms = Some(if v.is_null() {
                DeadlineAt::NoDeadline
            } else {
                DeadlineAt::Ms(parse_js_number_value(v))
            });
        }
        if let Some(v) = opts.get("deadlineAfterMs") {
            options.deadline_after_ms = Some(parse_js_number_value(v));
        }
        if let Some(v) = opts.get("wakeAfterSeconds") {
            options.wake_after_seconds = Some(parse_js_number_value(v));
        }
        if let Some(v) = opts.get("lockWaitMs") {
            options.lock_wait_ms = Some(parse_js_number_value(v));
        }
        if let Some(v) = opts.get("idempotencyKey") {
            let Some(key) = v.as_str() else {
                return Err("invalid idempotency key".to_string());
            };
            payload.check_unicode(key, "the idempotency key")?;
            options.idempotency_key = Some(key.to_string());
        }
    }
    Ok((target, message, options))
}

pub(super) fn run_inbox_post<R>(
    args: &[String],
    home: Option<&str>,
    read_input: &mut R,
    print: &mut dyn FnMut(&str) -> bool,
) -> i32
where
    R: FnMut(Option<usize>) -> String,
{
    let Some(post) = parse_inbox_post(args) else {
        return wrong_use(
            &format!("inbox takes {INBOX_POST_USAGE} | {INBOX_WAKE_SCAN_USAGE}"),
            print,
        );
    };
    let (target, message, options, json) = match post {
        ParsedInboxPost::StdinJson { json } => {
            let raw = read_input(Some(MAX_STDIN_JSON_BYTES));
            match parse_post_stdin_json(&raw) {
                Ok((target, message, options)) => (target, message, options, json),
                Err(err) => {
                    print(&format!("error: {err}\n"));
                    return 1;
                }
            }
        }
        ParsedInboxPost::Cli {
            options,
            target,
            json,
            words,
        } => {
            let Some((target, text_word)) = target.resolve_with_text(&words, false) else {
                return wrong_use(&format!("inbox takes {INBOX_POST_USAGE}"), print);
            };
            let message = match text_word {
                None | Some("-") => read_input(Some(MAX_INBOX_TEXT_BYTES)),
                Some(s) => s.to_string(),
            };
            (target, message, options, json)
        }
    };
    match post_inbox(&target, &message, home, &options) {
        Ok(path) => {
            if json {
                let deadline_at = inbox_deadline(&path).map(iso_time);
                let wake_at = inbox_wake_at(&path).map(iso_time);
                let payload = json!({
                    "path": path,
                    "deadlineAt": deadline_at,
                    "wakeAt": wake_at,
                });
                print(&format!("{payload}\n"));
            } else {
                print(&format!("{path}\n"));
            }
            0
        }
        Err(err) => {
            print(&format!("error: {err}\n"));
            1
        }
    }
}
