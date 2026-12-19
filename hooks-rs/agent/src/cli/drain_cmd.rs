use super::target_args::{parse_stdin_json, TargetArgs, MAX_STDIN_JSON_BYTES};
use super::wrong_use;
use crate::inbox::{drain_inbox_with_emit, DrainEmitOutcome};

pub(super) const INBOX_DRAIN_USAGE: &str = "drain [--json | --raw-framed] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <target>)";

enum ParsedInboxDrain {
    StdinJson {
        raw_framed: bool,
    },
    Cli {
        raw_framed: bool,
        target: TargetArgs,
        words: Vec<String>,
    },
}

fn parse_inbox_drain(args: &[String]) -> Option<ParsedInboxDrain> {
    let mut json = false;
    let mut raw_framed = false;
    let mut stdin_json = false;
    let mut saw_double_dash = false;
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
        if word == "--json" {
            json = true;
            at += 1;
        } else if word == "--raw-framed" {
            raw_framed = true;
            at += 1;
        } else if word == "--stdin-json" {
            if stdin_json {
                return None;
            }
            stdin_json = true;
            at += 1;
        } else if target.try_consume(args, &mut at).ok()? {
            // consumed by TargetArgs
        } else {
            return None;
        }
    }

    if json && raw_framed {
        return None;
    }
    if stdin_json {
        if !target.is_empty() || saw_double_dash || at < args.len() {
            return None;
        }
        return Some(ParsedInboxDrain::StdinJson { raw_framed });
    }
    if !target.validate() {
        return None;
    }

    Some(ParsedInboxDrain::Cli {
        raw_framed,
        target,
        words: args[at..].to_vec(),
    })
}

pub(super) fn run_inbox_drain<R, W>(
    args: &[String],
    home: Option<&str>,
    read_input: &mut R,
    print_bytes: &mut W,
) -> i32
where
    R: FnMut(Option<usize>) -> String,
    W: FnMut(&[u8]) -> bool,
{
    let Some(parsed) = parse_inbox_drain(args) else {
        let mut print = |s: &str| print_bytes(s.as_bytes());
        return wrong_use(&format!("inbox takes {INBOX_DRAIN_USAGE}"), &mut print);
    };
    let (target, raw_framed) = match parsed {
        ParsedInboxDrain::StdinJson { raw_framed } => {
            let raw = read_input(Some(MAX_STDIN_JSON_BYTES));
            match parse_stdin_json(&raw).and_then(|p| p.target()) {
                Ok(target) => (target, raw_framed),
                Err(err) => {
                    print_bytes(format!("error: {err}\n").as_bytes());
                    return 1;
                }
            }
        }
        ParsedInboxDrain::Cli {
            raw_framed,
            target,
            words,
        } => {
            let Some(target) = target.resolve_no_text(&words) else {
                let mut print = |s: &str| print_bytes(s.as_bytes());
                return wrong_use(&format!("inbox takes {INBOX_DRAIN_USAGE}"), &mut print);
            };
            (target, raw_framed)
        }
    };
    let mut emit = |messages: &[String]| -> bool {
        if raw_framed {
            let mut buf = Vec::new();
            for msg in messages {
                let Ok(len) = u32::try_from(msg.len()) else {
                    return false;
                };
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(msg.as_bytes());
            }
            buf.is_empty() || print_bytes(&buf)
        } else {
            let Ok(encoded) = serde_json::to_string(messages) else {
                return false;
            };
            let line = format!("{encoded}\n");
            print_bytes(line.as_bytes())
        }
    };
    match drain_inbox_with_emit(&target, home, &mut emit) {
        Ok(DrainEmitOutcome::Emitted) => 0,
        Ok(DrainEmitOutcome::WriteFailed) => 1,
        Err(err) => {
            print_bytes(format!("error: {err}\n").as_bytes());
            1
        }
    }
}
