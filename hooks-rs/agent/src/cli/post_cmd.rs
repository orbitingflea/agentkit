use super::target_args::{consume_opt_str, TargetArgs};
use super::{wrong_use, INBOX_WAKE_SCAN_USAGE};
use crate::inbox::{
    inbox_deadline, inbox_wake_at, post_inbox, Deadline, PostInboxOptions, MAX_INBOX_TEXT_BYTES,
};
use crate::shapes::{iso_time, parse_iso_date_ms, parse_js_f64};
use serde_json::json;

pub(super) const INBOX_POST_USAGE: &str = "post [--deadline-seconds <n> | --deadline-at <iso> | --no-deadline] [--wake-after-seconds <n>] [--key <idempotency-key>] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <target>) [text|-]";

struct ParsedInboxPost {
    options: PostInboxOptions,
    target: TargetArgs,
    json: bool,
    words: Vec<String>,
}

fn parse_inbox_post(args: &[String]) -> Option<ParsedInboxPost> {
    let mut options = PostInboxOptions::default();
    let mut target = TargetArgs::default();
    let mut json = false;

    let mut at = 0usize;
    while let Some(word) = args.get(at).map(String::as_str) {
        if !word.starts_with("--") {
            break;
        }
        if word == "--" {
            at += 1;
            break;
        }
        if word == "--json" {
            json = true;
            at += 1;
            continue;
        }
        if consume_opt_str(&mut options.idempotency_key, "--key", args, &mut at).ok()?
            || target.try_consume(args, &mut at).ok()?
        {
            continue;
        }
        if word == "--no-deadline" {
            if options.deadline.replace(Deadline::Never).is_some() {
                return None;
            }
            at += 1;
            continue;
        }
        let (flag, value) = match word.strip_prefix("--wake-after-seconds=") {
            Some(value) => {
                at += 1;
                ("--wake-after-seconds", value)
            }
            None => {
                at += 2;
                (word, args.get(at - 1).map_or("", String::as_str))
            }
        };
        let deadline = match flag {
            "--wake-after-seconds" => {
                let seconds = Some(parse_js_f64(value)).filter(|n| n.is_finite())?;
                if options.wake_after_seconds.replace(seconds).is_some() {
                    return None;
                }
                continue;
            }
            "--deadline-at" => Deadline::AtMs(parse_iso_date_ms(value)? as f64),
            "--deadline-seconds" => {
                Deadline::AfterMs(Some(parse_js_f64(value) * 1000.0).filter(|n| n.is_finite())?)
            }
            _ => return None,
        };
        if options.deadline.replace(deadline).is_some() {
            return None;
        }
    }

    if !target.validate() {
        return None;
    }
    Some(ParsedInboxPost {
        options,
        target,
        json,
        words: args[at..].to_vec(),
    })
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
    let Some((target, text_word)) = post.target.resolve_with_text(&post.words, false) else {
        return wrong_use(&format!("inbox takes {INBOX_POST_USAGE}"), print);
    };
    let message = match text_word {
        None | Some("-") => read_input(Some(MAX_INBOX_TEXT_BYTES)),
        Some(s) => s.to_string(),
    };
    match post_inbox(&target, &message, home, &post.options) {
        Ok(path) => {
            if post.json {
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
