use super::lock::InboxLock;
use super::names::{parse_delivered_name, parse_draining_file, parse_message_name};
use super::{remove_quietly, write_json_atomic, FLIGHT, LEDGER};
use crate::shapes::{
    parse_json_lenient_surrogates, path_join, read_state_file, read_state_file_typed, Agent,
    RunnerPaths, StateReadError,
};
use crate::transcript::InboxSlot;
use serde::{Deserialize, Serialize};
use serde_json::Value;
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

fn value_as_finite_i64(v: Option<&Value>) -> Option<i64> {
    let n = v?.as_number()?;
    n.as_i64()
        .or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f as i64))
}

fn value_as_finite_u64(v: Option<&Value>) -> Option<u64> {
    let n = v?.as_number()?;
    n.as_u64().or_else(|| {
        n.as_f64()
            .filter(|f| f.is_finite() && *f >= 0.0)
            .map(|f| f as u64)
    })
}

fn parse_flight_value(value: &Value) -> Option<Flight> {
    let obj = value.as_object()?;
    let batch_id = obj.get("batchId")?.as_str()?.to_string();
    let expected_text = obj.get("expectedText")?.as_str()?.to_string();
    let pid = i32::try_from(value_as_finite_i64(obj.get("pid"))?).ok()?;
    let pid_start = match obj.get("pidStart")? {
        Value::Null => None,
        v => Some(value_as_finite_u64(Some(v))?),
    };
    let claimed_at_ms = value_as_finite_i64(obj.get("claimedAtMs"))?;
    let transcript_offset = value_as_finite_u64(obj.get("transcriptOffset"))?;
    let slot = InboxSlot::parse(obj.get("slot")?.as_str()?)?;
    let agent = Agent::parse(obj.get("agent")?.as_str()?)?;
    let turn_key = match obj.get("turnKey")? {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        _ => return None,
    };
    let transcript_path = match obj.get("transcriptPath")? {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        _ => return None,
    };
    let raw_items = obj.get("items")?.as_array()?;
    let mut items = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        let item_obj = item.as_object()?;
        let name = item_obj.get("name")?.as_str()?;
        parse_message_name(name)?;
        let delivered = match item_obj.get("delivered")? {
            Value::Null => None,
            Value::String(s) if parse_delivered_name(s).is_some() => Some(s.clone()),
            _ => return None,
        };
        items.push(FlightItem {
            name: name.to_string(),
            delivered,
        });
    }
    Some(Flight {
        batch_id,
        agent,
        slot,
        claimed_at_ms,
        pid,
        pid_start,
        turn_key,
        transcript_path,
        transcript_offset,
        expected_text,
        items,
    })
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
    match parse_json_lenient_surrogates(&text)
        .ok()
        .and_then(|v| parse_flight_value(&v))
    {
        Some(f) => Ok(FlightRead::Active(f)),
        None => Ok(FlightRead::Broken),
    }
}

pub fn read_ledger(paths: &RunnerPaths, dir: &str) -> Ledger {
    let Ok(Some(text)) = read_state_file(paths, &path_join(dir, LEDGER)) else {
        return Ledger::default();
    };
    let Ok(Value::Object(parsed)) = parse_json_lenient_surrogates(&text) else {
        return Ledger::default();
    };
    let mut failures = BTreeMap::new();
    if let Some(Value::Object(raw_failures)) = parsed.get("failures") {
        for (name, count) in raw_failures {
            if let Some(c) = value_as_finite_u64(Some(count)) {
                if c > 0 {
                    failures.insert(name.clone(), c);
                }
            }
        }
    }
    let mut stop_guard = None;
    if let Some(Value::Object(sg)) = parsed.get("stopGuard") {
        let turn_key_valid = match sg.get("turnKey") {
            Some(Value::Null) => Some(None),
            Some(Value::String(s)) => Some(Some(s.clone())),
            _ => None,
        };
        if let (Some(turn_key), Some(Value::Array(raw_names))) = (turn_key_valid, sg.get("names")) {
            let names: Vec<String> = raw_names
                .iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect();
            if !names.is_empty() {
                stop_guard = Some(StopGuard { turn_key, names });
            }
        }
    }
    let last_failed_batch = parsed
        .get("lastFailedBatch")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    Ledger {
        last_failed_batch,
        failures,
        stop_guard,
    }
}

pub fn write_ledger(
    lock: &InboxLock<'_>,
    dir: &str,
    ledger: &Ledger,
    present: &[String],
) -> Result<Ledger, String> {
    let mut present_set: HashSet<&str> = HashSet::with_capacity(present.len());
    for entry in present {
        present_set.insert(entry.as_str());
        if let Some(orig) = parse_draining_file(entry) {
            present_set.insert(orig);
        }
    }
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
    let file = path_join(dir, LEDGER);
    if pruned.failures.is_empty() && pruned.stop_guard.is_none() {
        remove_quietly(&file);
    } else {
        write_json_atomic(lock.paths(), dir, LEDGER, &pruned)?;
    }
    Ok(pruned)
}
