use super::deliver::{take, InboxItem};
use super::flight::{read_flight, read_ledger, write_ledger, FlightRead};
use super::lock::{with_inbox_lock, InboxLock};
use super::names::unread_names;
use super::reconcile::reconcile_inbox_folder;
use super::sweep::{cleanup_if_empty, sweep_inbox_folder};
use super::target::{resolve_inbox_target, InboxTargetInput};
use super::{inbox_folder_for, list_folder, remove_quietly, LOCK_WAIT_MS};
use crate::shapes::{epoch_ms, is_no_entry, path_join, runner_paths, state_folder_exists};
use std::collections::HashSet;
use std::fs;
use std::io;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainEmitOutcome {
    Emitted,
    WriteFailed,
}

fn collect_drainable_inline(
    lock: &InboxLock<'_>,
    dir: &str,
    now_ms: i64,
) -> Result<Vec<(String, String)>, String> {
    let _ = reconcile_inbox_folder(lock, dir, None, now_ms, &mut |_| {})?;
    sweep_inbox_folder(lock, dir, now_ms);
    let on_its_way: HashSet<String> = match read_flight(lock.paths(), dir)? {
        FlightRead::Active(f) => f.items.into_iter().map(|i| i.name).collect(),
        _ => HashSet::new(),
    };
    let entries = list_folder(dir)?.unwrap_or_default();
    let names: Vec<String> = unread_names(&entries)
        .into_iter()
        .filter(|name| !on_its_way.contains(name))
        .collect();
    let taken = take(dir, &names, None, now_ms, &mut |_| {});
    let mut out = Vec::with_capacity(taken.len());
    for t in taken {
        if let InboxItem::Inline { text } = t.item {
            out.push((t.name, text));
        }
    }
    Ok(out)
}

fn finalize_drain_folder(lock: &InboxLock<'_>, dir: &str) {
    let _ = (|| -> Result<(), String> {
        let current = read_ledger(lock.paths(), dir);
        if !current.failures.is_empty() || current.stop_guard.is_some() {
            let present = list_folder(dir)?.unwrap_or_default();
            write_ledger(lock, dir, &current, &present)?;
        }
        cleanup_if_empty(lock, dir);
        Ok(())
    })();
}

/// Atomically claims a strict FIFO prefix of unread messages not currently in flight by staging
/// each file out of `.msg` namespace via `stage` (stopping at the first error), emits only the
/// staged prefix under `inbox.lock`, restores staged files if `emit` fails, and unlinks them on
/// success. Returns `Err` only when zero messages could be staged.
pub fn drain_inbox_with_emit_and_stage<E, S>(
    target: &InboxTargetInput,
    home_folder: Option<&str>,
    mut emit: E,
    mut stage: S,
) -> Result<DrainEmitOutcome, String>
where
    E: FnMut(&[String]) -> bool,
    S: FnMut(&str, &str) -> io::Result<()>,
{
    let resolved = resolve_inbox_target(target)?;
    let paths = runner_paths(home_folder);
    let dir = inbox_folder_for(&paths, resolved.folder_name());
    if !state_folder_exists(&paths, &dir)? {
        return Ok(if emit(&[]) {
            DrainEmitOutcome::Emitted
        } else {
            DrainEmitOutcome::WriteFailed
        });
    }
    let now_ms = epoch_ms();
    with_inbox_lock(&paths, LOCK_WAIT_MS, |lock| {
        if !state_folder_exists(lock.paths(), &dir)? {
            return Ok(if emit(&[]) {
                DrainEmitOutcome::Emitted
            } else {
                DrainEmitOutcome::WriteFailed
            });
        }
        let items = collect_drainable_inline(lock, &dir, now_ms)?;
        if items.is_empty() {
            finalize_drain_folder(lock, &dir);
            return Ok(if emit(&[]) {
                DrainEmitOutcome::Emitted
            } else {
                DrainEmitOutcome::WriteFailed
            });
        }
        let pid = std::process::id();
        let mut staged: Vec<(String, Option<String>, String)> = Vec::with_capacity(items.len());
        let mut first_stage_error: Option<String> = None;
        for (name, text) in items {
            let orig = path_join(&dir, &name);
            let temp = path_join(&dir, &format!(".draining.{name}.{pid}"));
            match stage(&orig, &temp) {
                Ok(()) => staged.push((orig, Some(temp), text)),
                Err(err) if is_no_entry(&err) => staged.push((orig, None, text)),
                Err(err) => {
                    if first_stage_error.is_none() {
                        first_stage_error = Some(err.to_string());
                    }
                    break;
                }
            }
        }
        if staged.is_empty() {
            finalize_drain_folder(lock, &dir);
            return Err(
                first_stage_error.unwrap_or_else(|| "could not stage inbox messages".to_string())
            );
        }
        let messages: Vec<String> = staged.iter().map(|(_, _, text)| text.clone()).collect();
        if !emit(&messages) {
            for (orig, temp, _) in &staged {
                if let Some(temp_path) = temp {
                    let _ = fs::rename(temp_path, orig);
                }
            }
            return Ok(DrainEmitOutcome::WriteFailed);
        }
        for (_, temp, _) in &staged {
            if let Some(temp_path) = temp {
                remove_quietly(temp_path);
            }
        }
        finalize_drain_folder(lock, &dir);
        Ok(DrainEmitOutcome::Emitted)
    })
}

/// Atomically claims unread messages not currently in flight, invokes `emit` while holding
/// `inbox.lock`, and removes them only after `emit` reports success.
pub fn drain_inbox_with_emit<E>(
    target: &InboxTargetInput,
    home_folder: Option<&str>,
    emit: E,
) -> Result<DrainEmitOutcome, String>
where
    E: FnMut(&[String]) -> bool,
{
    drain_inbox_with_emit_and_stage(target, home_folder, emit, |from, to| fs::rename(from, to))
}

pub fn drain_inbox(
    target: &InboxTargetInput,
    home_folder: Option<&str>,
) -> Result<Vec<String>, String> {
    let mut drained = Vec::new();
    drain_inbox_with_emit(target, home_folder, |msgs| {
        drained = msgs.to_vec();
        true
    })?;
    Ok(drained)
}
