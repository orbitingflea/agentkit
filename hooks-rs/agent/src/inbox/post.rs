use super::keys::PostKeys;
use super::lock::{create_and_lock_inbox, InboxLock};
use super::names::{parse_message_name, stamp};
use super::sweep::cleanup_if_empty;
use super::target::{
    resolve_inbox_target, validate_wake_delay, InboxTargetInput, ResolvedInboxTarget,
};
use super::{
    inbox_folder_for, remove_quietly, write_json_atomic, DEDUP_TTL_MS, DEFAULT_INBOX_DEADLINE_MS,
    MAX_IDEMPOTENCY_KEY_BYTES, MAX_INBOX_TEXT_BYTES, TARGET_FILE,
};
use crate::shapes::{epoch_ms, path_join, random_hex, runner_paths};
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
pub enum Deadline {
    Never,
    AtMs(f64),
    AfterMs(f64),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PostInboxOptions {
    pub deadline: Option<Deadline>,
    pub wake_after_seconds: Option<f64>,
    pub idempotency_key: Option<String>,
}

fn deadline_field(deadline: Option<Deadline>, now_ms: i64) -> Result<String, String> {
    let after = |ms: f64| (ms >= 0.0).then_some(now_ms as f64 + ms);
    let at = match deadline {
        Some(Deadline::Never) => return Ok("none".to_string()),
        Some(Deadline::AtMs(ms)) => Some(ms),
        Some(Deadline::AfterMs(ms)) => after(ms),
        None => after(DEFAULT_INBOX_DEADLINE_MS as f64),
    };
    match at {
        Some(ms) if (0.0..1e15).contains(&ms) => Ok(stamp(ms.floor() as i64)),
        _ => Err("the deadline is not a time".to_string()),
    }
}

fn next_stem(dir: &str, now_ms: i64) -> Result<String, String> {
    let mut ms = now_ms;
    let mut sequence: u32 = 0;
    let entries = fs::read_dir(dir).map_err(|e| e.to_string())?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(parsed) = parse_message_name(&name) else {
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
    base_dir: &str,
    thread_id: &str,
) -> Result<(), String> {
    let target_file = path_join(lock.dir(), TARGET_FILE);
    if fs::symlink_metadata(&target_file).is_ok() {
        return Ok(());
    }
    write_json_atomic(
        lock,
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
    deadline_field(options.deadline, epoch_ms())?;
    if let Some(delay) = options.wake_after_seconds {
        validate_wake_delay(delay)?;
    }
    if let Some(ref key) = options.idempotency_key {
        assert_clean_text(key, "the idempotency key", MAX_IDEMPOTENCY_KEY_BYTES)?;
    }
    let paths = runner_paths(home_folder);
    let dir = inbox_folder_for(&paths, resolved.folder_name());
    let lock = &create_and_lock_inbox(&paths, &dir)?;
    let now_ms = epoch_ms();
    let mut key: Option<(PostKeys, String)> = None;
    if let Some(ref text) = options.idempotency_key {
        let key_hash = sha256_hex(format!("{}\0{text}", resolved.folder_name()).as_bytes());
        let keys = PostKeys::open(&paths)?;
        if let Some(posted) = keys.path_of(&key_hash, now_ms)? {
            cleanup_if_empty(lock);
            return Ok(posted);
        }
        key = Some((keys, key_hash));
    }
    if let ResolvedInboxTarget::T3(ref t3) = resolved {
        ensure_t3_target_file(lock, &t3.base_dir, &t3.thread_id)?;
    }
    let deadline = deadline_field(options.deadline, now_ms)?;
    let wake_at = match (&resolved, options.wake_after_seconds) {
        (ResolvedInboxTarget::T3(_), Some(secs)) => stamp(now_ms + (secs * 1000.0).round() as i64),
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

    // A key is stored after its message, so a crash can repeat a message but not lose one.
    // SIGTERM waits until both are stored or neither is.
    let _sigterm_guard = SigtermMaskGuard::block();
    if let Err(err) = fs::rename(&temporary, &final_path) {
        remove_quietly(&temporary);
        return Err(err.to_string());
    }

    if let Some((keys, key_hash)) = key {
        if let Err(err) = keys.remember(&key_hash, &final_path, now_ms + DEDUP_TTL_MS) {
            remove_quietly(&final_path);
            return Err(err);
        }
    }
    Ok(final_path)
}
