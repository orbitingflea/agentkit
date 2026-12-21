use super::{LOCK_WAIT_MS, MAX_INBOX_SESSION_ID_BYTES, MAX_WAKE_DELAY_SECONDS};
use crate::shapes::{
    assert_clean_text, base64url_decode, canonicalize_base_dir, js_trim, sha256_hex,
    MAX_T3_BASE_DIR_BYTES, MAX_T3_THREAD_ID_BYTES, T3_TOKEN_PREFIX,
};
use agentkit_hook_common::json::parse_json_unbounded;
use serde_json::Value;

const MAX_LOCK_WAIT_MS: f64 = 60_000.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedT3InboxTarget {
    pub base_dir: String,
    pub thread_id: String,
    pub folder_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSessionInboxTarget {
    pub session_id: String,
    pub folder_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedInboxTarget {
    T3(ResolvedT3InboxTarget),
    Session(ResolvedSessionInboxTarget),
}

impl ResolvedInboxTarget {
    pub fn folder_name(&self) -> &str {
        match self {
            ResolvedInboxTarget::T3(t) => &t.folder_name,
            ResolvedInboxTarget::Session(s) => &s.folder_name,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboxTargetInput {
    RawOrOpaque(String),
    T3 {
        thread_id: String,
        base_dir: Option<String>,
    },
    Opaque(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboxCallTarget {
    Standard(InboxTargetInput),
    RawSessionId(String),
}

pub fn validate_session_id(session_id: &str) -> Result<String, String> {
    assert_clean_text(session_id, "the session id", MAX_INBOX_SESSION_ID_BYTES)?;
    if session_id.contains(':') {
        return Err("the session id cannot contain ':'".to_string());
    }
    Ok(session_id.to_string())
}

pub fn validate_t3_parts(base_dir: &str, thread_id: &str) -> Result<(String, String), String> {
    assert_clean_text(base_dir, "the T3 base directory", MAX_T3_BASE_DIR_BYTES)?;
    assert_clean_text(thread_id, "the T3 thread id", MAX_T3_THREAD_ID_BYTES)?;
    Ok((
        canonicalize_base_dir(js_trim(base_dir)),
        js_trim(thread_id).to_string(),
    ))
}

pub fn session_folder_name(session_id: &str) -> Result<String, String> {
    let valid = validate_session_id(session_id)?;
    let input = format!("s\0{valid}");
    Ok(format!("s-{}", sha256_hex(input.as_bytes())))
}

pub fn t3_folder_name(canonical_base_dir: &str, thread_id: &str) -> String {
    let input = format!("t3\0{canonical_base_dir}\0{thread_id}");
    format!("t3-{}", sha256_hex(input.as_bytes()))
}

pub fn decode_t3_inbox_target(token: &str) -> Result<ResolvedT3InboxTarget, String> {
    let Some(encoded) = token.strip_prefix(T3_TOKEN_PREFIX) else {
        return Err(format!(
            "invalid opaque inbox target (expected prefix {T3_TOKEN_PREFIX})"
        ));
    };
    if encoded.is_empty()
        || !encoded
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("invalid opaque inbox target encoding".to_string());
    }
    let Some(raw_bytes) = base64url_decode(encoded) else {
        return Err("invalid opaque inbox target encoding".to_string());
    };
    let text = String::from_utf8_lossy(&raw_bytes);
    let parsed = parse_json_unbounded(&text)
        .map_err(|_| "invalid opaque inbox target payload".to_string())?;
    let Some(obj) = parsed.as_object() else {
        return Err("invalid opaque inbox target payload".to_string());
    };
    if obj.len() != 2 {
        return Err("invalid opaque inbox target fields".to_string());
    }
    let (Some(b), Some(t)) = (
        obj.get("b").and_then(Value::as_str),
        obj.get("t").and_then(Value::as_str),
    ) else {
        return Err("invalid opaque inbox target fields".to_string());
    };
    let (base_dir, thread_id) = validate_t3_parts(b, t)?;
    let folder_name = t3_folder_name(&base_dir, &thread_id);
    Ok(ResolvedT3InboxTarget {
        base_dir,
        thread_id,
        folder_name,
    })
}

pub fn resolve_inbox_target(input: &InboxTargetInput) -> Result<ResolvedInboxTarget, String> {
    match input {
        InboxTargetInput::RawOrOpaque(raw) => {
            if raw.contains(':') {
                Ok(ResolvedInboxTarget::T3(decode_t3_inbox_target(raw)?))
            } else {
                let session_id = validate_session_id(raw)?;
                let folder_name = session_folder_name(&session_id)?;
                Ok(ResolvedInboxTarget::Session(ResolvedSessionInboxTarget {
                    session_id,
                    folder_name,
                }))
            }
        }
        InboxTargetInput::Opaque(token) => {
            Ok(ResolvedInboxTarget::T3(decode_t3_inbox_target(token)?))
        }
        InboxTargetInput::T3 {
            thread_id,
            base_dir,
        } => {
            let explicit = base_dir.as_deref().map(js_trim).filter(|s| !s.is_empty());
            let env_base = if explicit.is_none() {
                std::env::var("T3CODE_BASE_DIR").ok()
            } else {
                None
            };
            let raw_base = explicit
                .or_else(|| env_base.as_deref().map(js_trim).filter(|s| !s.is_empty()))
                .unwrap_or("");
            if raw_base.is_empty() {
                return Err(
                    "T3 base directory is required (pass t3BaseDir or set T3CODE_BASE_DIR)"
                        .to_string(),
                );
            }
            let (canon_base, clean_thread) = validate_t3_parts(raw_base, thread_id)?;
            let folder_name = t3_folder_name(&canon_base, &clean_thread);
            Ok(ResolvedInboxTarget::T3(ResolvedT3InboxTarget {
                base_dir: canon_base,
                thread_id: clean_thread,
                folder_name,
            }))
        }
    }
}

pub(super) fn resolve_call_target(input: &InboxCallTarget) -> Result<ResolvedInboxTarget, String> {
    match input {
        InboxCallTarget::RawSessionId(id) => {
            let session_id = validate_session_id(id)?;
            let folder_name = session_folder_name(&session_id)?;
            Ok(ResolvedInboxTarget::Session(ResolvedSessionInboxTarget {
                session_id,
                folder_name,
            }))
        }
        InboxCallTarget::Standard(std_input) => resolve_inbox_target(std_input),
    }
}

pub fn validate_wake_delay(delay_seconds: f64) -> Result<(), String> {
    if !delay_seconds.is_finite() || delay_seconds < 0.0 || delay_seconds > MAX_WAKE_DELAY_SECONDS {
        return Err(format!(
            "wake delay must be between 0 and {} seconds",
            MAX_WAKE_DELAY_SECONDS as u64
        ));
    }
    Ok(())
}

pub(super) fn validate_lock_wait_ms(lock_wait_ms: Option<f64>) -> Result<u64, String> {
    let Some(val) = lock_wait_ms else {
        return Ok(LOCK_WAIT_MS);
    };
    if !val.is_finite() || val < 1.0 || val > MAX_LOCK_WAIT_MS {
        return Err(format!(
            "lockWaitMs must be between 1 and {}",
            MAX_LOCK_WAIT_MS as u64
        ));
    }
    Ok(val.floor() as u64)
}
