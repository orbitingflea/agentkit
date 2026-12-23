use super::{LOCK_WAIT_MS, MAX_INBOX_SESSION_ID_BYTES, MAX_WAKE_DELAY_SECONDS};
use agentkit_hook_common::t3::{
    assert_clean_text, decode_t3_target, js_trim, sha256_hex, t3_folder_name, validate_t3_parts,
};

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

pub fn session_folder_name(session_id: &str) -> Result<String, String> {
    let valid = validate_session_id(session_id)?;
    let input = format!("s\0{valid}");
    Ok(format!("s-{}", sha256_hex(input.as_bytes())))
}

pub fn decode_t3_inbox_target(token: &str) -> Result<ResolvedT3InboxTarget, String> {
    let (base_dir, thread_id, folder_name) = decode_t3_target(token)?;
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
