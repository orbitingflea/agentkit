use super::lock::{ensure_dedup_table, with_inbox_lock, InboxLock};
use super::names::{parse_draining_file, parse_message_name, stamp};
use super::target::{
    resolve_inbox_target, validate_lock_wait_ms, validate_wake_delay, InboxTargetInput,
    ResolvedInboxTarget,
};
use super::{
    inbox_folder_for, remove_quietly, write_json_atomic, DEDUP_TTL_MS, DEFAULT_INBOX_DEADLINE_MS,
    MAX_IDEMPOTENCY_KEY_BYTES, MAX_INBOX_TEXT_BYTES, TARGET_FILE,
};
use crate::shapes::{
    epoch_ms, make_state_folder, path_join, random_hex, runner_paths, state_folder_exists,
};
use agentkit_hook_common::t3::{assert_clean_text, js_trim, sha256_hex};
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;

const MAX_SEQUENCE: u32 = 999_999;

struct SigtermMaskGuard {
    unblock_on_drop: bool,
}

impl SigtermMaskGuard {
    fn block() -> Self {
        let unblock_on_drop = unsafe {
            let mut set = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
            let mut old = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
            if libc::sigemptyset(set.as_mut_ptr()) != 0
                || libc::sigaddset(set.as_mut_ptr(), libc::SIGTERM) != 0
                || libc::pthread_sigmask(libc::SIG_BLOCK, set.as_ptr(), old.as_mut_ptr()) != 0
            {
                false
            } else {
                libc::sigismember(old.as_ptr(), libc::SIGTERM) == 0
            }
        };
        Self { unblock_on_drop }
    }
}

impl Drop for SigtermMaskGuard {
    fn drop(&mut self) {
        if !self.unblock_on_drop {
            return;
        }
        unsafe {
            let mut set = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
            if libc::sigemptyset(set.as_mut_ptr()) == 0
                && libc::sigaddset(set.as_mut_ptr(), libc::SIGTERM) == 0
            {
                let _ =
                    libc::pthread_sigmask(libc::SIG_UNBLOCK, set.as_ptr(), std::ptr::null_mut());
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeadlineAt {
    NoDeadline,
    Ms(f64),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PostInboxOptions {
    pub deadline_at_ms: Option<DeadlineAt>,
    pub deadline_after_ms: Option<f64>,
    pub wake_after_seconds: Option<f64>,
    pub idempotency_key: Option<String>,
    pub lock_wait_ms: Option<f64>,
}

fn deadline_field(options: &PostInboxOptions, now_ms: i64) -> Result<String, String> {
    if options.deadline_at_ms.is_some() && options.deadline_after_ms.is_some() {
        return Err("the deadline is given twice".to_string());
    }
    if matches!(options.deadline_at_ms, Some(DeadlineAt::NoDeadline)) {
        return Ok("none".to_string());
    }
    let after = options
        .deadline_after_ms
        .unwrap_or(DEFAULT_INBOX_DEADLINE_MS as f64);
    let at = match options.deadline_at_ms {
        Some(DeadlineAt::Ms(v)) => v,
        _ => (now_ms as f64) + after,
    };
    if !(after.is_finite() && after >= 0.0 && at.is_finite() && (0.0..1e15).contains(&at)) {
        return Err("the deadline is not a time".to_string());
    }
    Ok(stamp(at.floor() as i64))
}

fn next_stem(dir: &str, now_ms: i64) -> Result<String, String> {
    let mut ms = now_ms;
    let mut sequence: u32 = 0;
    let entries = fs::read_dir(dir).map_err(|e| e.to_string())?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(parsed) = parse_message_name(&name)
            .or_else(|| parse_draining_file(&name).and_then(parse_message_name))
        else {
            continue;
        };
        if parsed.posted_ms > ms || (parsed.posted_ms == ms && parsed.sequence >= sequence) {
            ms = parsed.posted_ms;
            sequence = parsed.sequence + 1;
        }
    }
    if sequence > MAX_SEQUENCE {
        ms += 1;
        sequence = 0;
    }
    Ok(format!("{}-{sequence:06}", stamp(ms)))
}

#[derive(Serialize)]
struct T3TargetFile<'a> {
    kind: &'static str,
    base_dir: &'a str,
    thread_id: &'a str,
}

fn ensure_t3_target_file(
    lock: &InboxLock<'_>,
    dir: &str,
    base_dir: &str,
    thread_id: &str,
) -> Result<(), String> {
    let target_file = path_join(dir, TARGET_FILE);
    if fs::symlink_metadata(&target_file).is_ok() {
        return Ok(());
    }
    write_json_atomic(
        lock.paths(),
        dir,
        TARGET_FILE,
        &T3TargetFile {
            kind: "t3",
            base_dir,
            thread_id,
        },
    )
}

pub fn post_inbox(
    target: &InboxTargetInput,
    text: &str,
    home_folder: Option<&str>,
    options: &PostInboxOptions,
) -> Result<String, String> {
    let resolved = resolve_inbox_target(target)?;
    if js_trim(text).is_empty() {
        return Err("the message is empty".to_string());
    }
    if text.len() > MAX_INBOX_TEXT_BYTES {
        return Err(format!("the message is over {MAX_INBOX_TEXT_BYTES} bytes"));
    }
    deadline_field(options, epoch_ms())?;
    if let Some(delay) = options.wake_after_seconds {
        validate_wake_delay(delay)?;
    }
    let lock_wait_ms = validate_lock_wait_ms(options.lock_wait_ms)?;
    if let Some(ref key) = options.idempotency_key {
        assert_clean_text(key, "the idempotency key", MAX_IDEMPOTENCY_KEY_BYTES)?;
    }
    let paths = runner_paths(home_folder);
    let dir = inbox_folder_for(&paths, resolved.folder_name());
    // Refuse symlinked inbox or target folders before acquiring lock.
    let _ = state_folder_exists(&paths, &dir)?;

    with_inbox_lock(&paths, lock_wait_ms, |lock| {
        let now_ms = epoch_ms();
        let mut key_hash: Option<String> = None;
        if let Some(ref key) = options.idempotency_key {
            let kh = sha256_hex(format!("{}\0{key}", resolved.folder_name()).as_bytes());
            ensure_dedup_table(lock)?;
            let existing: Option<String> = match lock.conn().query_row(
                "SELECT path FROM dedup_keys WHERE key_hash = ?1 AND expires_at_ms > ?2",
                rusqlite::params![&kh, now_ms],
                |r| r.get::<_, rusqlite::types::Value>(0),
            ) {
                Ok(rusqlite::types::Value::Text(s)) => Some(s),
                Ok(_) | Err(rusqlite::Error::QueryReturnedNoRows) => None,
                Err(e) => return Err(e.to_string()),
            };
            if let Some(existing_path) = existing {
                if !existing_path.is_empty() {
                    return Ok(existing_path);
                }
            }
            key_hash = Some(kh);
        }
        make_state_folder(lock.paths(), &dir)?;
        if let ResolvedInboxTarget::T3(ref t3) = resolved {
            ensure_t3_target_file(lock, &dir, &t3.base_dir, &t3.thread_id)?;
        }
        let deadline = deadline_field(options, now_ms)?;
        let wake_at = match (&resolved, options.wake_after_seconds) {
            (ResolvedInboxTarget::T3(_), Some(secs)) => {
                stamp(now_ms + (secs * 1000.0).round() as i64)
            }
            _ => "none".to_string(),
        };
        let stem = next_stem(&dir, now_ms)?;
        let name = format!("{stem}-{}-{deadline}-{wake_at}.msg", random_hex(6));
        let temporary = path_join(&dir, &format!(".posting.{name}.{}", std::process::id()));
        let final_path = path_join(&dir, &name);

        let write_temp = (|| -> io::Result<()> {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&temporary)?;
            f.write_all(text.as_bytes())
        })();
        if let Err(err) = write_temp {
            if err.raw_os_error() != Some(libc::EEXIST) {
                remove_quietly(&temporary);
            }
            return Err(err.to_string());
        }

        // Publish via rename FIRST while holding inbox.lock, then commit dedup_keys.
        // Mask SIGTERM across rename + dedup commit/unlink so polite shutdown finishes both steps.
        let _sigterm_guard = SigtermMaskGuard::block();
        if let Err(err) = fs::rename(&temporary, &final_path) {
            remove_quietly(&temporary);
            return Err(err.to_string());
        }

        // If dedup insert/commit fails (e.g. SQLITE_FULL), unlink finalPath under the same lock.
        if let Some(kh) = key_hash {
            let dedup_res: Result<(), String> = (|| {
                lock.conn()
                    .execute(
                        "INSERT OR REPLACE INTO dedup_keys (key_hash, path, expires_at_ms) VALUES (?1, ?2, ?3)",
                        rusqlite::params![kh, &final_path, now_ms + DEDUP_TTL_MS],
                    )
                    .map_err(|e| e.to_string())?;
                lock.commit()
            })();
            if let Err(err) = dedup_res {
                remove_quietly(&final_path);
                let _ = lock.conn().execute_batch("ROLLBACK");
                return Err(err);
            }
        }
        Ok(final_path)
    })
}
