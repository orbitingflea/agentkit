use super::flight::{read_flight, read_ledger, write_ledger, Flight, FlightItem, FlightRead};
use super::lock::with_inbox_lock;
use super::names::{is_overdue, parse_draining_file, stamp, unread_names};
use super::reconcile::{finish, reconcile_inbox_folder, FinishOutcome};
use super::sweep::{cleanup_if_empty, sweep_inbox_folder};
use super::target::{resolve_call_target, InboxCallTarget};
use super::{
    inbox_folder_for, inbox_root, list_folder, remove_quietly, write_json_atomic, FLIGHT, LEDGER,
    LOCK_WAIT_MS, MAX_INBOX_RETRIES,
};
use crate::shapes::{
    epoch_ms, is_no_entry, open_regular_state_file, path_join, process_start, random_hex,
    runner_paths, state_folder_exists, utf16_len, Agent, RunnerPaths,
};
use crate::transcript::{transcript_size, InboxSlot};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;

const INLINE_ITEM_OVERHEAD: isize = 64;
const FILE_POINTER_OVERHEAD: isize = 80;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboxItem {
    Inline { text: String },
    File { path: String, bytes: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InboxFacts {
    pub agent: Agent,
    pub session_start: bool,
    pub starts_turn: bool,
    pub turn_key: Option<String>,
    pub transcript_path: Option<String>,
}

pub type InboxRenderFn<'a> = Box<dyn FnMut(&[InboxItem], &str) -> Option<String> + 'a>;

pub struct InboxClaim<'a> {
    pub slot: InboxSlot,
    pub inline_budget_chars: isize,
    pub render: InboxRenderFn<'a>,
}

#[derive(Debug)]
pub struct InboxDelivery {
    pub text: String,
    paths: RunnerPaths,
    dir: String,
    batch_id: String,
    has_transcript: bool,
    settled: bool,
}

impl InboxDelivery {
    pub fn settle(&mut self, written: bool) -> Result<(), String> {
        if self.settled {
            return Ok(());
        }
        self.settled = true;
        settle_flight(
            &self.paths,
            &self.dir,
            &self.batch_id,
            self.has_transcript,
            written,
        )
    }
}

pub(super) struct Taken {
    pub(super) name: String,
    pub(super) delivered: Option<String>,
    pub(super) item: InboxItem,
}

fn write_exclusive_copy(dest_path: &str, bytes: &[u8]) -> io::Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(dest_path)?;
    if let Err(err) = f.write_all(bytes) {
        drop(f);
        remove_quietly(dest_path);
        return Err(err);
    }
    Ok(())
}

/// Reads messages oldest first. `inline_budget_chars: None` means unlimited inline (for `drain_inbox`).
/// Messages exceeding remaining UTF-16 budget get a same-folder `link(2)` (or exclusive copy of
/// already-read bytes) as a delivered `.txt` file while keeping the `.msg` guard.
pub(super) fn take(
    dir: &str,
    names: &[String],
    inline_budget_chars: Option<isize>,
    now_ms: i64,
    on_problem: &mut dyn FnMut(&str),
) -> Vec<Taken> {
    let mut taken = Vec::new();
    let mut budget = inline_budget_chars;
    for name in names {
        let source = path_join(dir, name);
        let (fd, st) = match open_regular_state_file(&source, libc::O_RDONLY) {
            Ok(opened) => opened,
            Err(err) => {
                if matches!(err.raw_os_error(), Some(libc::ELOOP) | Some(libc::EMLINK))
                    || err.to_string() == format!("{source} is not a regular file")
                {
                    remove_quietly(&source);
                } else if !is_no_entry(&err) {
                    on_problem(&err.to_string());
                }
                continue;
            }
        };
        let mut f = File::from(fd);
        let mut raw_bytes = Vec::new();
        if let Err(err) = f.read_to_end(&mut raw_bytes) {
            on_problem(&err.to_string());
            continue;
        }
        drop(f);
        let text = String::from_utf8_lossy(&raw_bytes).into_owned();
        let text_units = utf16_len(&text) as isize;
        match budget {
            None => {
                taken.push(Taken {
                    name: name.clone(),
                    delivered: None,
                    item: InboxItem::Inline { text },
                });
            }
            Some(rem) if text_units <= rem => {
                budget = Some(rem.saturating_sub(text_units.saturating_add(INLINE_ITEM_OVERHEAD)));
                taken.push(Taken {
                    name: name.clone(),
                    delivered: None,
                    item: InboxItem::Inline { text },
                });
            }
            Some(rem) => {
                let stem = name.strip_suffix(".msg").unwrap_or(name);
                let delivered = format!("delivered-{}-{stem}.txt", stamp(now_ms));
                let dest_path = path_join(dir, &delivered);
                if let Err(link_err) = fs::hard_link(&source, &dest_path) {
                    if link_err.raw_os_error() != Some(libc::EEXIST) {
                        if let Err(copy_err) = write_exclusive_copy(&dest_path, &raw_bytes) {
                            on_problem(&copy_err.to_string());
                            continue;
                        }
                    }
                }
                budget = Some(rem.saturating_sub(
                    (utf16_len(&dest_path) as isize).saturating_add(FILE_POINTER_OVERHEAD),
                ));
                taken.push(Taken {
                    name: name.clone(),
                    delivered: Some(delivered),
                    item: InboxItem::File {
                        path: dest_path,
                        bytes: st.st_size.max(0) as u64,
                    },
                });
            }
        }
    }
    taken
}

fn settle_flight(
    paths: &RunnerPaths,
    dir: &str,
    batch_id: &str,
    has_transcript: bool,
    written: bool,
) -> Result<(), String> {
    if written && has_transcript {
        return Ok(());
    }
    with_inbox_lock(paths, LOCK_WAIT_MS, |lock| {
        if !state_folder_exists(lock.paths(), dir)? {
            return Ok(());
        }
        let FlightRead::Active(flight) = read_flight(lock.paths(), dir)? else {
            return Ok(());
        };
        if flight.batch_id != batch_id {
            return Ok(());
        }
        if !written {
            finish(lock, dir, &flight, FinishOutcome::Failed)?;
        } else if flight.transcript_path.is_none() {
            finish(lock, dir, &flight, FinishOutcome::Confirmed)?;
            let current = read_ledger(lock.paths(), dir);
            if !current.failures.is_empty() || current.stop_guard.is_some() {
                let present = list_folder(dir)?.unwrap_or_default();
                write_ledger(lock, dir, &current, &present)?;
            }
        }
        cleanup_if_empty(lock, dir);
        Ok(())
    })
}

fn folder_has_sync_work(
    files: &[String],
    facts: &InboxFacts,
    slot: Option<InboxSlot>,
    now_ms: i64,
) -> bool {
    let first_unread = unread_names(files);
    let holds_stop = first_unread.iter().any(|n| is_overdue(n, now_ms));
    let may_claim =
        slot.is_some_and(|s| !first_unread.is_empty() && (s != InboxSlot::Stop || holds_stop));
    let has_stop_reset_work = files.iter().any(|f| f == LEDGER)
        && (facts.session_start || facts.starts_turn || facts.turn_key.is_some());
    files
        .iter()
        .any(|f| f == FLIGHT || parse_draining_file(f).is_some())
        || may_claim
        || has_stop_reset_work
}

/// Lock-free pre-check: whether `target`'s inbox folder exists and has reconcilable or claimable work.
pub fn inbox_target_has_work(
    target: &InboxCallTarget,
    facts: &InboxFacts,
    slot: Option<InboxSlot>,
    home_folder: Option<&str>,
) -> Result<bool, String> {
    let resolved = resolve_call_target(target)?;
    let paths = runner_paths(home_folder);
    let dir = inbox_folder_for(&paths, resolved.folder_name());
    if !state_folder_exists(&paths, &dir)? {
        return Ok(false);
    }
    let first = list_folder(&dir)?.unwrap_or_default();
    Ok(folder_has_sync_work(&first, facts, slot, epoch_ms()))
}

/// Lock-free pre-check: whether any `t3-*` inbox directory exists under `<stateDir>/inbox`.
pub fn has_any_t3_inbox_folder(paths: &RunnerPaths) -> Result<bool, String> {
    let root = inbox_root(paths);
    if !state_folder_exists(paths, &root)? {
        return Ok(false);
    }
    let entries = list_folder(&root)?.unwrap_or_default();
    Ok(entries.iter().any(|name| name.starts_with("t3-")))
}

/// Reconciles any active inbox flight for a target and, when `claim` is provided and no batch is
/// in flight, claims all eligible unread messages oldest first.
pub fn sync_inbox<P, E>(
    target: &InboxCallTarget,
    facts: &InboxFacts,
    mut claim: Option<InboxClaim<'_>>,
    home_folder: Option<&str>,
    mut permitted: P,
    mut on_problem: E,
) -> Result<Option<InboxDelivery>, String>
where
    P: FnMut() -> bool,
    E: FnMut(&str),
{
    let resolved = resolve_call_target(target)?;
    let paths = runner_paths(home_folder);
    let dir = inbox_folder_for(&paths, resolved.folder_name());
    if !state_folder_exists(&paths, &dir)? {
        return Ok(None);
    }
    let now_ms = epoch_ms();
    let first = list_folder(&dir)?.unwrap_or_default();
    let slot = claim.as_ref().map(|c| c.slot);
    if !folder_has_sync_work(&first, facts, slot, now_ms) {
        return Ok(None);
    }
    if !permitted() {
        return Ok(None);
    }

    with_inbox_lock(&paths, LOCK_WAIT_MS, |lock| {
        if !state_folder_exists(lock.paths(), &dir)? {
            return Ok(None);
        }
        let in_flight = reconcile_inbox_folder(lock, &dir, Some(facts), now_ms, &mut on_problem)?;
        sweep_inbox_folder(lock, &dir, now_ms);
        let Some(ref mut claim_spec) = claim else {
            cleanup_if_empty(lock, &dir);
            return Ok(None);
        };
        if in_flight {
            cleanup_if_empty(lock, &dir);
            return Ok(None);
        }
        let entries = list_folder(&dir)?.unwrap_or_default();
        let all_names = unread_names(&entries);
        let ledger = read_ledger(lock.paths(), &dir);
        let eligible: Vec<String> = all_names
            .into_iter()
            .filter(|name| ledger.failures.get(name).copied().unwrap_or(0) < MAX_INBOX_RETRIES)
            .collect();
        if eligible.is_empty() {
            cleanup_if_empty(lock, &dir);
            return Ok(None);
        }
        if claim_spec.slot == InboxSlot::Stop {
            let suppressed: HashSet<&str> = ledger
                .stop_guard
                .as_ref()
                .map(|sg| sg.names.iter().map(String::as_str).collect())
                .unwrap_or_default();
            if !eligible
                .iter()
                .any(|name| is_overdue(name, now_ms) && !suppressed.contains(name.as_str()))
            {
                return Ok(None);
            }
        }
        let taken = take(
            &dir,
            &eligible,
            Some(claim_spec.inline_budget_chars),
            now_ms,
            &mut on_problem,
        );
        if taken.is_empty() {
            cleanup_if_empty(lock, &dir);
            return Ok(None);
        }
        let drop_links = |items: &[Taken]| {
            for t in items {
                if let Some(ref delivered) = t.delivered {
                    remove_quietly(&path_join(&dir, delivered));
                }
            }
        };
        let batch_id = random_hex(6);
        let items: Vec<InboxItem> = taken.iter().map(|t| t.item.clone()).collect();
        let Some(text) = (claim_spec.render)(&items, &batch_id) else {
            drop_links(&taken);
            return Ok(None);
        };
        let offset = facts.transcript_path.as_deref().and_then(transcript_size);
        let pid = std::process::id() as i32;
        let flight = Flight {
            batch_id: batch_id.clone(),
            agent: facts.agent,
            slot: claim_spec.slot,
            claimed_at_ms: now_ms,
            pid,
            pid_start: process_start(pid),
            turn_key: facts.turn_key.clone(),
            transcript_path: offset.and_then(|_| facts.transcript_path.clone()),
            transcript_offset: offset.unwrap_or(0),
            expected_text: text.clone(),
            items: taken
                .iter()
                .map(|t| FlightItem {
                    name: t.name.clone(),
                    delivered: t.delivered.clone(),
                })
                .collect(),
        };
        if let Err(err) = write_json_atomic(lock.paths(), &dir, FLIGHT, &flight) {
            drop_links(&taken);
            return Err(err);
        }
        let has_transcript = flight.transcript_path.is_some();
        Ok(Some(InboxDelivery {
            text,
            paths: paths.clone(),
            dir: dir.clone(),
            batch_id,
            has_transcript,
            settled: false,
        }))
    })
}
