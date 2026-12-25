use super::deliver::InboxFacts;
use super::flight::{
    read_flight, read_ledger, write_ledger, Flight, FlightRead, Ledger, StopGuard,
};
use super::lock::InboxLock;
use super::{
    list_folder, remove_file_force, remove_path_recursive, EXTERNAL_WRITER_MAX_MS, FLIGHT,
    MAX_INBOX_RETRIES,
};
use crate::shapes::{path_join, process_start};
use crate::transcript::{read_delivery, DeliveryProbe, InboxSlot};

const WRITE_GRACE_MS: i64 = 10_000;

fn is_proven_new_turn(recorded_turn_key: Option<&str>, facts: &InboxFacts) -> bool {
    if facts.session_start {
        return true;
    }
    if let (Some(rec), Some(cur)) = (recorded_turn_key, facts.turn_key.as_deref()) {
        return cur != rec;
    }
    facts.starts_turn
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FinishOutcome {
    Confirmed,
    Failed,
}

pub(super) fn finish(
    lock: &InboxLock<'_>,
    flight: &Flight,
    outcome: FinishOutcome,
) -> Result<(), String> {
    for item in &flight.items {
        let gone = match outcome {
            FinishOutcome::Confirmed => Some(item.name.as_str()),
            FinishOutcome::Failed => item.delivered.as_deref(),
        };
        if let Some(name) = gone {
            remove_file_force(&path_join(lock.dir(), name)).map_err(|e| e.to_string())?;
        }
    }
    remove_file_force(&path_join(lock.dir(), FLIGHT)).map_err(|e| e.to_string())
}

fn is_external_writer_live(flight: &Flight, now_ms: i64) -> bool {
    flight.pid != (std::process::id() as i32)
        && flight.pid_start.is_some()
        && now_ms - flight.claimed_at_ms < EXTERNAL_WRITER_MAX_MS
        && process_start(flight.pid) == flight.pid_start
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlightOutcome {
    Confirmed,
    Failed,
    OnItsWay,
}

fn outcome_of(
    flight: &Flight,
    facts: Option<&InboxFacts>,
    now_ms: i64,
    on_problem: &mut dyn FnMut(&str),
) -> FlightOutcome {
    let Some(ref tp) = flight.transcript_path else {
        let live = flight.pid_start.is_some()
            && now_ms - flight.claimed_at_ms < EXTERNAL_WRITER_MAX_MS
            && process_start(flight.pid) == flight.pid_start;
        return if live {
            FlightOutcome::OnItsWay
        } else {
            FlightOutcome::Failed
        };
    };
    let probe = DeliveryProbe {
        slot: flight.slot,
        expected_text: flight.expected_text.clone(),
        claimed_at_ms: flight.claimed_at_ms,
        turn_key: flight.turn_key.clone(),
        transcript_offset: flight.transcript_offset,
    };
    let evidence = match read_delivery(flight.agent, tp, &probe) {
        Ok(ev) => ev,
        Err(cause) => {
            on_problem(&cause);
            None
        }
    };
    if evidence.is_some_and(|e| e.confirmed) {
        return FlightOutcome::Confirmed;
    }
    if is_external_writer_live(flight, now_ms) {
        return FlightOutcome::OnItsWay;
    }
    if evidence.is_some_and(|e| e.advanced) {
        return FlightOutcome::Failed;
    }
    if facts.is_some_and(|f| is_proven_new_turn(flight.turn_key.as_deref(), f)) {
        return FlightOutcome::Failed;
    }
    if now_ms - flight.claimed_at_ms >= WRITE_GRACE_MS {
        FlightOutcome::Failed
    } else {
        FlightOutcome::OnItsWay
    }
}

/// Settles an existing flight when its outcome is known, and resets turn-scoped Stop suppression
/// on a proven new turn. Returns `Ok(true)` while a batch remains in flight.
pub fn reconcile_inbox_folder(
    lock: &InboxLock<'_>,
    facts: Option<&InboxFacts>,
    now_ms: i64,
    on_problem: &mut dyn FnMut(&str),
) -> Result<bool, String> {
    let (paths, dir) = (lock.paths(), lock.dir());
    match read_flight(paths, dir)? {
        FlightRead::Broken => {
            remove_path_recursive(&path_join(dir, FLIGHT)).map_err(|e| e.to_string())?;
        }
        FlightRead::Active(flight) => {
            let outcome = outcome_of(&flight, facts, now_ms, on_problem);
            if outcome == FlightOutcome::OnItsWay {
                return Ok(true);
            }
            let names: Vec<String> = flight.items.iter().map(|i| i.name.clone()).collect();
            if outcome == FlightOutcome::Failed {
                let current = read_ledger(paths, dir);
                if current.last_failed_batch.as_deref() != Some(flight.batch_id.as_str()) {
                    let mut failures = current.failures.clone();
                    for name in &names {
                        let entry = failures.entry(name.clone()).or_insert(0);
                        *entry += 1;
                    }
                    let mut stop_guard = current.stop_guard.clone();
                    if flight.slot == InboxSlot::Stop {
                        let mut combined = match &stop_guard {
                            Some(sg) if sg.turn_key == flight.turn_key => sg.names.clone(),
                            _ => Vec::new(),
                        };
                        combined.extend(names.iter().cloned());
                        stop_guard = Some(StopGuard {
                            turn_key: flight.turn_key.clone(),
                            names: combined,
                        });
                    }
                    let present = list_folder(dir)?.unwrap_or_default();
                    let next_ledger = Ledger {
                        last_failed_batch: Some(flight.batch_id.clone()),
                        failures,
                        stop_guard,
                    };
                    for name in &names {
                        if next_ledger.failures[name] >= MAX_INBOX_RETRIES {
                            on_problem(&format!(
                                "undelivered: the agent did not take {} in {MAX_INBOX_RETRIES} tries",
                                path_join(dir, name)
                            ));
                        }
                    }
                    write_ledger(lock, &next_ledger, &present)?;
                }
                finish(lock, &flight, FinishOutcome::Failed)?;
                on_problem(&format!(
                    "the agent did not take {} inbox message(s); they stay unread",
                    names.len()
                ));
            } else {
                finish(lock, &flight, FinishOutcome::Confirmed)?;
                let current = read_ledger(paths, dir);
                if !current.failures.is_empty() || current.stop_guard.is_some() {
                    let present = list_folder(dir)?.unwrap_or_default();
                    write_ledger(lock, &current, &present)?;
                }
            }
        }
        FlightRead::Absent => {}
    }

    if let Some(f) = facts {
        let current = read_ledger(paths, dir);
        if let Some(ref sg) = current.stop_guard {
            if is_proven_new_turn(sg.turn_key.as_deref(), f) {
                let present = list_folder(dir)?.unwrap_or_default();
                let next = Ledger {
                    last_failed_batch: current.last_failed_batch,
                    failures: current.failures,
                    stop_guard: None,
                };
                write_ledger(lock, &next, &present)?;
            }
        }
    }
    Ok(false)
}
