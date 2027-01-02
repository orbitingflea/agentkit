use std::path::Path;

use agentkit_hook_common::json::parse_json_unbounded;
use serde_json::{Map, Value};

use crate::io::read_regular_to_string;

const RETRY_S: f64 = 60.0;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HelperState {
    pub ran_at: f64,
    pub size_bytes: i128,
    pub size_session: Option<String>,
    pub retry_at: f64,
}

fn finite_nonneg_ts(val: Option<&Value>) -> Option<f64> {
    let Value::Number(n) = val? else {
        return None;
    };
    let ts = n.as_f64()?;
    if !ts.is_finite() || ts < 0.0 {
        return None;
    }
    Some(ts)
}

fn clamp_deadline_ts(val: Option<&Value>, now: f64, max_horizon: f64) -> f64 {
    match finite_nonneg_ts(val) {
        Some(ts) if ts <= now + max_horizon => ts,
        _ => 0.0,
    }
}

fn as_exact_int(val: &Value) -> Option<i128> {
    val.as_number()?.as_i128()
}

pub fn load_state(root: &Path, now: f64) -> HelperState {
    let text = match read_regular_to_string(&root.join("state.json")) {
        Ok(t) => t,
        Err(_) => return HelperState::default(),
    };
    let parsed: Value = match parse_json_unbounded(&text) {
        Ok(v) => v,
        Err(_) => return HelperState::default(),
    };
    let Some(raw) = parsed.as_object() else {
        return HelperState::default();
    };
    let (ran_at, size_bytes, size_session) = match raw.get("mark").and_then(Value::as_object) {
        Some(mark) => (
            clamp_deadline_ts(mark.get("ran_at"), now, 0.0),
            mark.get("size_bytes").and_then(as_exact_int).unwrap_or(0),
            mark.get("size_session")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        ),
        None => (0.0, 0, None),
    };
    let retry_at = clamp_deadline_ts(raw.get("retry_at"), now, RETRY_S);
    HelperState {
        ran_at,
        size_bytes,
        size_session,
        retry_at,
    }
}

fn toml_as_f64(val: Option<&toml::Value>) -> f64 {
    match val {
        Some(toml::Value::Integer(i)) => *i as f64,
        Some(toml::Value::Float(f)) => *f,
        _ => 0.0,
    }
}

pub fn due(
    helper_cfg: &toml::Table,
    ev: &Map<String, Value>,
    state: &HelperState,
    transcript_size: u64,
    now: f64,
) -> bool {
    let Some(launch) = ev.get("launch").and_then(Value::as_str) else {
        return false;
    };
    let launches_ok = helper_cfg
        .get("launches")
        .and_then(toml::Value::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(launch)));
    if !launches_ok {
        return false;
    }

    let skips_scheduled = helper_cfg
        .get("scheduled_turns")
        .and_then(toml::Value::as_bool)
        == Some(false);
    if skips_scheduled && ev.get("scheduled_turn").and_then(Value::as_bool) == Some(true) {
        return false;
    }

    let Some(ev_name) = ev.get("event").and_then(Value::as_str) else {
        return false;
    };
    let elapsed = now - state.ran_at;
    let baseline = match (
        &state.size_session,
        ev.get("session_id").and_then(Value::as_str),
    ) {
        (Some(saved), Some(cur)) if saved != cur => 0,
        _ => state.size_bytes,
    };
    let growth = i128::from(transcript_size) - baseline;

    let Some(when_arr) = helper_cfg.get("when").and_then(toml::Value::as_array) else {
        return false;
    };
    for rule_val in when_arr {
        let Some(rule) = rule_val.as_table() else {
            continue;
        };
        let event_matches = rule
            .get("events")
            .and_then(toml::Value::as_array)
            .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(ev_name)));
        if !event_matches {
            continue;
        }
        let every_s = toml_as_f64(rule.get("every_s"));
        let min_growth = toml_as_f64(rule.get("growth_bytes"));
        if elapsed >= every_s && (min_growth <= 0.0 || growth as f64 >= min_growth) {
            return true;
        }
    }
    false
}
