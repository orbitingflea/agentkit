use crate::inbox::InboxTargetInput;
use crate::shapes::{
    parse_js_f64, random_hex, replace_lone_surrogates_in_json, JsonObject,
};
use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::t3::js_trim;
use serde_json::Value;
use std::borrow::Cow;

pub(super) const MAX_STDIN_JSON_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Default)]
pub(super) struct TargetArgs {
    t3_thread_id: Option<String>,
    t3_base_dir: Option<String>,
    opaque_target: Option<String>,
}

pub(super) fn consume_opt_str(
    slot: &mut Option<String>,
    flag: &str,
    args: &[String],
    at: &mut usize,
) -> Result<bool, ()> {
    let word = args[*at].as_str();
    if let Some(rest) = word.strip_prefix(flag) {
        if let Some(val) = rest.strip_prefix('=') {
            if slot.is_some() {
                return Err(());
            }
            *slot = Some(val.to_string());
            *at += 1;
            return Ok(true);
        }
        if rest.is_empty() {
            *at += 1;
            let val = args.get(*at).map(String::as_str).unwrap_or("");
            if js_trim(val).is_empty() || slot.is_some() {
                return Err(());
            }
            *slot = Some(val.to_string());
            *at += 1;
            return Ok(true);
        }
    }
    Ok(false)
}

impl TargetArgs {
    pub(super) fn try_consume(&mut self, args: &[String], at: &mut usize) -> Result<bool, ()> {
        Ok(
            consume_opt_str(&mut self.t3_thread_id, "--t3-thread", args, at)?
                || consume_opt_str(&mut self.t3_base_dir, "--t3-base-dir", args, at)?
                || consume_opt_str(&mut self.opaque_target, "--target", args, at)?,
        )
    }

    pub(super) fn is_empty(&self) -> bool {
        self.t3_thread_id.is_none() && self.t3_base_dir.is_none() && self.opaque_target.is_none()
    }

    pub(super) fn validate(&self) -> bool {
        if self.t3_base_dir.is_some() && self.t3_thread_id.is_none() {
            return false;
        }
        if self.t3_thread_id.is_some() && self.opaque_target.is_some() {
            return false;
        }
        true
    }

    pub(super) fn resolve_no_text(self, words: &[String]) -> Option<InboxTargetInput> {
        if let Some(tid) = self.t3_thread_id {
            if !words.is_empty() {
                return None;
            }
            Some(InboxTargetInput::T3 {
                thread_id: tid,
                base_dir: self.t3_base_dir,
            })
        } else if let Some(tok) = self.opaque_target {
            if !words.is_empty() {
                return None;
            }
            Some(InboxTargetInput::Opaque(tok))
        } else if words.len() == 1 {
            Some(InboxTargetInput::RawOrOpaque(words[0].clone()))
        } else {
            None
        }
    }

    pub(super) fn resolve_with_text(
        self,
        words: &[String],
        positional_is_opaque: bool,
    ) -> Option<(InboxTargetInput, Option<&str>)> {
        if let Some(tid) = self.t3_thread_id {
            if words.len() > 1 {
                return None;
            }
            Some((
                InboxTargetInput::T3 {
                    thread_id: tid,
                    base_dir: self.t3_base_dir,
                },
                words.first().map(String::as_str),
            ))
        } else if let Some(tok) = self.opaque_target {
            if words.len() > 1 {
                return None;
            }
            Some((
                InboxTargetInput::Opaque(tok),
                words.first().map(String::as_str),
            ))
        } else {
            let first = words.first()?;
            if words.len() > 2 {
                return None;
            }
            let target = if positional_is_opaque {
                InboxTargetInput::Opaque(first.clone())
            } else {
                InboxTargetInput::RawOrOpaque(first.clone())
            };
            Some((target, words.get(1).map(String::as_str)))
        }
    }
}

pub(super) struct StdinJson {
    pub(super) obj: JsonObject,
    sentinel: Option<String>,
}

pub(super) fn parse_stdin_json(raw: &str) -> Result<StdinJson, String> {
    if raw.len() > MAX_STDIN_JSON_BYTES {
        return Err("--stdin-json input is too large".to_string());
    }
    match parse_json_unbounded(raw) {
        Ok(Value::Object(obj)) => Ok(StdinJson {
            obj,
            sentinel: None,
        }),
        Ok(_) => Err("--stdin-json input must be a JSON object".to_string()),
        Err(_) => {
            if raw.contains("\\u") {
                let mut sentinel = format!("__agentkit_surr_{}__", random_hex(12));
                while raw.contains(&sentinel) {
                    sentinel.push('x');
                }
                let rewritten = replace_lone_surrogates_in_json(raw, &sentinel);
                if matches!(rewritten, Cow::Owned(_)) {
                    return match parse_json_unbounded(&rewritten) {
                        Ok(Value::Object(obj)) => Ok(StdinJson {
                            obj,
                            sentinel: Some(sentinel),
                        }),
                        Ok(_) => Err("--stdin-json input must be a JSON object".to_string()),
                        Err(_) => Err("invalid --stdin-json payload".to_string()),
                    };
                }
            }
            Err("invalid --stdin-json payload".to_string())
        }
    }
}

impl StdinJson {
    pub(super) fn check_unicode(&self, value: &str, label: &str) -> Result<(), String> {
        if let Some(ref sentinel) = self.sentinel {
            if value.contains(sentinel.as_str()) {
                return Err(format!("{label} is not well-formed Unicode"));
            }
        }
        Ok(())
    }

    pub(super) fn text_field(&self) -> String {
        let raw = self.obj.get("text").and_then(Value::as_str).unwrap_or("");
        match self.sentinel {
            Some(ref sentinel) if raw.contains(sentinel.as_str()) => {
                raw.replace(sentinel.as_str(), "\u{FFFD}")
            }
            _ => raw.to_string(),
        }
    }

    pub(super) fn options_object(&self) -> Result<Option<&JsonObject>, String> {
        match self.obj.get("options") {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Object(obj)) => Ok(Some(obj)),
            Some(_) => Err("invalid --stdin-json options".to_string()),
        }
    }

    pub(super) fn target(&self) -> Result<InboxTargetInput, String> {
        match self.obj.get("target") {
            Some(Value::String(raw)) => {
                if !raw.contains(':') {
                    self.check_unicode(raw, "the session id")?;
                } else if self.sentinel.as_deref().is_some_and(|m| raw.contains(m)) {
                    return Err("invalid opaque inbox target encoding".to_string());
                }
                Ok(InboxTargetInput::RawOrOpaque(raw.clone()))
            }
            Some(Value::Object(obj)) => {
                if let Some(tok_val) = obj.get("inboxTarget") {
                    let Some(tok) = tok_val.as_str() else {
                        return Err("invalid opaque inbox target".to_string());
                    };
                    if self.sentinel.as_deref().is_some_and(|m| tok.contains(m)) {
                        return Err("invalid opaque inbox target encoding".to_string());
                    }
                    return Ok(InboxTargetInput::Opaque(tok.to_string()));
                }
                let Some(tid) = obj.get("t3ThreadId").and_then(Value::as_str) else {
                    return Err("invalid inbox target".to_string());
                };
                let base_dir = match obj.get("t3BaseDir") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(b)) => {
                        self.check_unicode(b, "the T3 base directory")?;
                        Some(b.clone())
                    }
                    Some(_) => return Err("invalid T3 base directory".to_string()),
                };
                self.check_unicode(tid, "the T3 thread id")?;
                Ok(InboxTargetInput::T3 {
                    thread_id: tid.to_string(),
                    base_dir,
                })
            }
            _ => Err("invalid inbox target".to_string()),
        }
    }
}

pub(super) fn parse_js_number_value(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
        Value::String(s) => parse_js_f64(s),
        _ => f64::NAN,
    }
}
