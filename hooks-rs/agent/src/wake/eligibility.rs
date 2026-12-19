use super::state::{read_wake_state, WakeState};
use crate::inbox::{
    classify_entries, list_folder, read_ledger, sweep_plan, Entry, Ledger, MAX_INBOX_RETRIES,
};
use crate::shapes::{path_join, RunnerPaths};
use std::collections::HashSet;
use std::fs;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DueWake {
    pub due_eligible: Vec<String>,
    pub priority_ms: i64,
    pub prior_attempts: usize,
}

/// Evaluates wake eligibility from classified inbox entries, optional retry ledger, and optional
/// wake backoff state. Shared by the lock-free pre-scan and locked Phase A dispatch.
pub fn due_wake(
    entries: &[Entry<'_>],
    ledger: Option<&Ledger>,
    wake: Option<&WakeState>,
    now_ms: i64,
) -> Option<DueWake> {
    let mut due_eligible: Vec<(&str, i64)> = entries
        .iter()
        .filter_map(|entry| match entry {
            Entry::Message { name, parsed } => {
                let wake_at = parsed.wake_at_ms?;
                if now_ms < wake_at {
                    return None;
                }
                if ledger.is_some_and(|l| {
                    l.failures.get(*name).copied().unwrap_or(0) >= MAX_INBOX_RETRIES
                }) {
                    return None;
                }
                Some((*name, wake_at))
            }
            _ => None,
        })
        .collect();
    if due_eligible.is_empty() {
        return None;
    }
    due_eligible.sort_by_key(|(name, _)| *name);

    let covered_set: HashSet<&str> = wake
        .map(|w| w.covered_due.iter().map(String::as_str).collect())
        .unwrap_or_default();
    let uncovered_min = due_eligible
        .iter()
        .filter(|(name, _)| !covered_set.contains(*name))
        .map(|(_, wake_at)| *wake_at)
        .min();

    let (priority_ms, prior_attempts) = if let Some(min_due) = uncovered_min {
        (min_due, 0)
    } else {
        let w = wake?;
        let next_at = w.next_attempt_at_ms?;
        if now_ms < next_at {
            return None;
        }
        (next_at, w.attempts)
    };

    Some(DueWake {
        due_eligible: due_eligible
            .into_iter()
            .map(|(name, _)| name.to_string())
            .collect(),
        priority_ms,
        prior_attempts,
    })
}

pub(super) struct PreScanCandidate {
    pub(super) folder_name: String,
    pub(super) folder: String,
    pub(super) priority_ms: Option<i64>,
}

pub(super) fn pre_scan_candidates(
    paths: &RunnerPaths,
    root: &str,
    now_ms: i64,
) -> (usize, Vec<PreScanCandidate>) {
    let entries = list_folder(root).ok().flatten().unwrap_or_default();
    let mut candidates = Vec::new();
    let mut scanned = 0usize;
    for folder_name in entries {
        if folder_name.starts_with('.') {
            continue;
        }
        let folder = path_join(root, &folder_name);
        let Ok(meta) = fs::symlink_metadata(&folder) else {
            continue;
        };
        if !meta.is_dir() {
            continue;
        }
        let Ok(Some(files)) = list_folder(&folder) else {
            continue;
        };
        scanned += 1;

        let classified = classify_entries(&files);
        let has_housekeeping = !sweep_plan(&classified, now_ms).is_empty();

        let mut priority_ms = None;
        let has_due_msg = folder_name.starts_with("t3-")
            && classified.iter().any(|e| {
                matches!(
                    e,
                    Entry::Message { parsed, .. } if parsed.wake_at_ms.is_some_and(|t| now_ms >= t)
                )
            });
        if has_due_msg {
            let ledger = classified
                .iter()
                .any(|e| matches!(e, Entry::Ledger))
                .then(|| read_ledger(paths, &folder));
            let wake = classified
                .iter()
                .any(|e| matches!(e, Entry::Wake))
                .then(|| read_wake_state(paths, &folder))
                .flatten();
            if let Some(due) = due_wake(&classified, ledger.as_ref(), wake.as_ref(), now_ms) {
                priority_ms = Some(due.priority_ms);
            }
        }

        if has_housekeeping || priority_ms.is_some() {
            candidates.push(PreScanCandidate {
                folder_name,
                folder,
                priority_ms,
            });
        }
    }
    (scanned, candidates)
}
