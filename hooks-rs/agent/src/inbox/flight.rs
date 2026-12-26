use super::lock::InboxLock;
use super::names::{parse_delivered_name, parse_message_name};
use super::{remove_quietly, write_json_atomic, FLIGHT, LEDGER};
use crate::shapes::{
    parse_json_lenient_surrogates, path_join, read_state_file, read_state_file_typed, Agent,
    RunnerPaths, StateReadError,
};
use crate::transcript::InboxSlot;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct FlightItem {
    pub(super) name: String,
    pub(super) delivered: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Flight {
    pub(super) batch_id: String,
    pub(super) agent: Agent,
    pub(super) slot: InboxSlot,
    pub(super) claimed_at_ms: i64,
    pub(super) pid: i32,
    pub(super) pid_start: Option<u64>,
    pub(super) turn_key: Option<String>,
    pub(super) transcript_path: Option<String>,
    pub(super) transcript_offset: u64,
    pub(super) expected_text: String,
    pub(super) items: Vec<FlightItem>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StopGuard {
    pub turn_key: Option<String>,
    pub names: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ledger {
    pub last_failed_batch: Option<String>,
    pub failures: BTreeMap<String, u64>,
    pub stop_guard: Option<StopGuard>,
}

/// The flight in a state file, or `None` when a field or an item name is not valid.
fn parse_flight(text: &str) -> Option<Flight> {
    let flight: Flight = serde_json::from_value(parse_json_lenient_surrogates(text).ok()?).ok()?;
    let names_are_valid = flight.items.iter().all(|item| {
        parse_message_name(&item.name).is_some()
            && item
                .delivered
                .as_deref()
                .is_none_or(|name| parse_delivered_name(name).is_some())
    });
    names_are_valid.then_some(flight)
}

pub(super) enum FlightRead {
    Absent,
    Broken,
    Active(Flight),
}

pub(super) fn read_flight(paths: &RunnerPaths, dir: &str) -> Result<FlightRead, String> {
    let file = path_join(dir, FLIGHT);
    let text = match read_state_file_typed(paths, &file) {
        Ok(Some(t)) => t,
        Ok(None) => return Ok(FlightRead::Absent),
        Err(StateReadError::NotRegular(_)) => return Ok(FlightRead::Broken),
        Err(StateReadError::Other(msg)) => return Err(msg),
    };
    Ok(parse_flight(&text).map_or(FlightRead::Broken, FlightRead::Active))
}

pub(crate) fn read_ledger(paths: &RunnerPaths, dir: &str) -> Ledger {
    let text = read_state_file(paths, &path_join(dir, LEDGER))
        .ok()
        .flatten();
    text.and_then(|text| parse_json_lenient_surrogates(&text).ok())
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

pub(crate) fn write_ledger(
    lock: &InboxLock<'_>,
    ledger: &Ledger,
    present: &[String],
) -> Result<Ledger, String> {
    let present_set: HashSet<&str> = present.iter().map(String::as_str).collect();
    let mut failures = BTreeMap::new();
    for (name, &count) in &ledger.failures {
        if present_set.contains(name.as_str()) && count > 0 {
            failures.insert(name.clone(), count);
        }
    }
    let stop_guard = ledger.stop_guard.as_ref().and_then(|sg| {
        let mut seen = HashSet::new();
        let names: Vec<String> = sg
            .names
            .iter()
            .filter(|n| present_set.contains(n.as_str()) && seen.insert(n.as_str()))
            .cloned()
            .collect();
        if names.is_empty() {
            None
        } else {
            Some(StopGuard {
                turn_key: sg.turn_key.clone(),
                names,
            })
        }
    });
    let pruned = Ledger {
        last_failed_batch: if !failures.is_empty() || stop_guard.is_some() {
            ledger.last_failed_batch.clone()
        } else {
            None
        },
        failures,
        stop_guard,
    };
    let file = path_join(lock.dir(), LEDGER);
    if pruned.failures.is_empty() && pruned.stop_guard.is_none() {
        remove_quietly(&file);
    } else {
        write_json_atomic(lock, LEDGER, &pruned)?;
    }
    Ok(pruned)
}
