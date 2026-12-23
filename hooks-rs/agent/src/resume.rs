use crate::inbox::{resolve_inbox_target, InboxTargetInput, ResolvedInboxTarget};
use crate::runner::run_child_with_timeout;
use crate::shapes::{parse_json_lenient_surrogates, slice_utf16_safe, utf16_len};
use agentkit_hook_common::t3::js_trim;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const MAX_RESUME_TEXT_CHARS: usize = 120_000;
pub const DEFAULT_T3_TIMEOUT_SECONDS: f64 = 60.0;
pub const MAX_RESUME_TIMEOUT_SECONDS: f64 = 3600.0;

const RUN_DELIVERIES: [&str; 4] = ["started", "queued", "steered", "restarted"];
const RUN_STATUSES: [&str; 10] = [
    "preparing",
    "queued",
    "starting",
    "running",
    "waiting",
    "completed",
    "interrupted",
    "failed",
    "cancelled",
    "rolled_back",
];
const IDLE_ONLY_SKIP_REASONS: [&str; 11] = [
    "deleted",
    "archived",
    "settled",
    "snoozed",
    "queued_run",
    "live_run",
    "pending_request",
    "worktree_missing",
    "worktree_preparing",
    "provider_disabled",
    "usage_limit",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct T3SessionRef {
    pub thread_id: String,
    pub base_dir: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResumeOptions {
    pub idle_only: bool,
    pub silent: bool,
    pub home_folder: Option<String>,
    pub timeout_seconds: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum ResumeResult {
    Resumed {
        route: &'static str,
        t3: T3SessionRef,
        delivery: String,
        run_id: String,
    },
    Skipped {
        route: &'static str,
        t3: T3SessionRef,
        reason: String,
    },
    Refused {
        reason: String,
    },
    Failed {
        route: &'static str,
        t3: T3SessionRef,
        reason: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        terminal: Option<bool>,
    },
}

fn non_empty_str(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str).filter(|s| !js_trim(s).is_empty())
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Equivalent to `/\bthread_not_found\b|The thread was not found\.|Thread .* was not found\./i`.
pub fn is_thread_not_found(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let needle = b"thread_not_found";
    let mut start = 0usize;
    while let Some(pos) = lower[start..].find("thread_not_found") {
        let abs = start + pos;
        let left_ok = abs == 0 || !is_word_byte(bytes[abs - 1]);
        let right_idx = abs + needle.len();
        let right_ok = right_idx >= bytes.len() || !is_word_byte(bytes[right_idx]);
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    if lower.contains("the thread was not found.") {
        return true;
    }
    for line in lower.split(['\n', '\r', '\u{2028}', '\u{2029}']) {
        if let Some(idx) = line.find("thread ") {
            let after = &line[idx + "thread ".len()..];
            if after.contains(" was not found.") {
                return true;
            }
        }
    }
    false
}

pub fn decode_t3_send_result(
    expected_thread_id: &str,
    t3: T3SessionRef,
    stdout: &str,
) -> ResumeResult {
    let trimmed = js_trim(stdout);
    let parsed = if trimmed.is_empty() {
        None
    } else {
        parse_json_lenient_surrogates(trimmed)
            .ok()
            .and_then(|v| match v {
                Value::Object(obj) => Some(obj),
                _ => None,
            })
    };
    let Some(obj) = parsed else {
        return ResumeResult::Failed {
            route: "t3",
            t3,
            reason: "t3 returned non-JSON output".to_string(),
            terminal: None,
        };
    };
    let valid_link = matches!(obj.get("link"), None | Some(Value::String(_)));
    if obj.get("threadId").and_then(Value::as_str) != Some(expected_thread_id) || !valid_link {
        return ResumeResult::Failed {
            route: "t3",
            t3,
            reason: "unexpected t3 thread send result".to_string(),
            terminal: None,
        };
    }

    let delivery = obj.get("delivery").and_then(Value::as_str);
    if let (Some(del), Some(_msg_id), Some(run_id), Some(status)) = (
        delivery.filter(|d| RUN_DELIVERIES.contains(d)),
        non_empty_str(obj.get("messageId")),
        non_empty_str(obj.get("runId")),
        obj.get("status")
            .and_then(Value::as_str)
            .filter(|s| RUN_STATUSES.contains(s)),
    ) {
        let _ = status;
        return ResumeResult::Resumed {
            route: "t3",
            t3,
            delivery: del.to_string(),
            run_id: run_id.to_string(),
        };
    }

    if delivery == Some("held") && non_empty_str(obj.get("messageId")).is_some() {
        return ResumeResult::Skipped {
            route: "t3",
            t3,
            reason: "held".to_string(),
        };
    }

    if delivery == Some("skipped") {
        if let Some(reason) = obj
            .get("reason")
            .and_then(Value::as_str)
            .filter(|r| IDLE_ONLY_SKIP_REASONS.contains(r))
        {
            return ResumeResult::Skipped {
                route: "t3",
                t3,
                reason: reason.to_string(),
            };
        }
    }

    ResumeResult::Failed {
        route: "t3",
        t3,
        reason: "unexpected t3 thread send result".to_string(),
        terminal: None,
    }
}

pub fn resume_session(
    target: &InboxTargetInput,
    text: &str,
    options: &ResumeOptions,
) -> ResumeResult {
    if js_trim(text).is_empty() {
        return ResumeResult::Refused {
            reason: "the message is empty".to_string(),
        };
    }
    if utf16_len(text) > MAX_RESUME_TEXT_CHARS {
        return ResumeResult::Refused {
            reason: format!("the message is over {MAX_RESUME_TEXT_CHARS} characters"),
        };
    }
    let timeout_seconds = options
        .timeout_seconds
        .unwrap_or(DEFAULT_T3_TIMEOUT_SECONDS);
    if !timeout_seconds.is_finite()
        || timeout_seconds <= 0.0
        || timeout_seconds > MAX_RESUME_TIMEOUT_SECONDS
    {
        return ResumeResult::Refused {
            reason: format!("timeoutSeconds must be > 0 and <= {MAX_RESUME_TIMEOUT_SECONDS}"),
        };
    }
    let resolved = match resolve_inbox_target(target) {
        Ok(r) => r,
        Err(reason) => return ResumeResult::Refused { reason },
    };
    let ResolvedInboxTarget::T3(t3_target) = resolved else {
        return ResumeResult::Refused {
            reason: "only T3-managed threads can be resumed".to_string(),
        };
    };
    let t3 = T3SessionRef {
        thread_id: t3_target.thread_id,
        base_dir: t3_target.base_dir,
    };

    let mut args: Vec<&str> = vec!["thread", "send", "--base-dir", &t3.base_dir];
    if options.idle_only {
        args.push("--idle-only");
    }
    if options.silent {
        args.push("--silent");
    }
    args.push("--json");
    args.push("--");
    args.push(&t3.thread_id);
    args.push("-");

    let outcome = run_child_with_timeout("t3", &args, None, text, timeout_seconds);
    let problem = if let Some(err) = outcome.spawn_error {
        Some(format!("could not start t3: {err}"))
    } else if outcome.timed_out {
        Some(format!("t3 timed out after {timeout_seconds}s"))
    } else if outcome.code.is_none() {
        let sig = outcome.signal.unwrap_or_else(|| "null".to_string());
        Some(format!("t3 ended by signal {sig}"))
    } else {
        None
    };

    if problem.is_some() || outcome.code != Some(0) {
        let reason = if let Some(p) = problem {
            p
        } else {
            let code_str = outcome
                .code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "null".to_string());
            let stderr_t = js_trim(&outcome.stderr);
            let detail = if !stderr_t.is_empty() {
                stderr_t
            } else {
                js_trim(&outcome.stdout)
            };
            if detail.is_empty() {
                format!("t3 exited {code_str}")
            } else {
                format!("t3 exited {code_str}: {}", slice_utf16_safe(detail, 500))
            }
        };
        let combined = format!("{}\n{}", outcome.stderr, outcome.stdout);
        let terminal = is_thread_not_found(&combined).then_some(true);
        return ResumeResult::Failed {
            route: "t3",
            t3,
            reason,
            terminal,
        };
    }

    let expected_tid = t3.thread_id.clone();
    decode_t3_send_result(&expected_tid, t3, &outcome.stdout)
}
