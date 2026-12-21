use std::path::Path;

use agentkit_hook_common::json::parse_json_unbounded;
use serde_json::{Map, Value};

use crate::io::read_regular_to_string;

pub const RETRY_S: f64 = 60.0;

#[derive(Debug, Clone, PartialEq)]
pub struct HelperState {
    pub ran_at: f64,
    pub size_bytes: i128,
    pub retry_at: f64,
}

impl Default for HelperState {
    fn default() -> Self {
        Self {
            ran_at: 0.0,
            size_bytes: 0,
            retry_at: 0.0,
        }
    }
}

/// Replace overflowing or non-finite numeric literals outside JSON strings with `null`
/// so one invalid float (e.g. `1e400`, `NaN`, `Infinity`) never discards sibling fields.
pub fn normalize_json_nonfinite_numbers(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                let ch = input[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                if ch == '\\' && i < bytes.len() {
                    let esc = input[i..].chars().next().unwrap();
                    out.push(esc);
                    i += esc.len_utf8();
                } else if ch == '"' {
                    break;
                }
            }
            continue;
        }
        if input[i..].starts_with("NaN")
            && !is_ident_char(bytes, i + 3)
            && (i == 0 || !is_ident_char(bytes, i - 1))
        {
            out.push_str("null");
            i += 3;
            continue;
        }
        if input[i..].starts_with("-Infinity") && !is_ident_char(bytes, i + 9) {
            out.push_str("null");
            i += 9;
            continue;
        }
        if input[i..].starts_with("Infinity")
            && !is_ident_char(bytes, i + 8)
            && (i == 0 || !is_ident_char(bytes, i - 1))
        {
            out.push_str("null");
            i += 8;
            continue;
        }
        if b == b'-' || b.is_ascii_digit() {
            let start = i;
            let mut j = i;
            if bytes[j] == b'-' {
                j += 1;
            }
            let digits_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > digits_start {
                let mut valid_syntax = !(j - digits_start > 1 && bytes[digits_start] == b'0');
                if j < bytes.len() && bytes[j] == b'.' {
                    j += 1;
                    let frac_start = j;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j == frac_start {
                        valid_syntax = false;
                    }
                }
                if j < bytes.len() && (bytes[j] == b'e' || bytes[j] == b'E') {
                    j += 1;
                    if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                        j += 1;
                    }
                    let exp_start = j;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j == exp_start {
                        valid_syntax = false;
                    }
                }
                let token = &input[start..j];
                let ok_num = token.parse::<i128>().is_ok()
                    || token.parse::<f64>().is_ok_and(|f| f.is_finite());
                if !valid_syntax || ok_num {
                    out.push_str(token);
                } else {
                    out.push_str("null");
                }
                i = j;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_ident_char(bytes: &[u8], idx: usize) -> bool {
    bytes
        .get(idx)
        .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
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

pub fn clamp_past_ts(val: Option<&Value>, now: f64) -> f64 {
    match finite_nonneg_ts(val) {
        Some(ts) => ts.min(now),
        None => 0.0,
    }
}

pub fn clamp_deadline_ts(val: Option<&Value>, now: f64, max_horizon: f64) -> f64 {
    match finite_nonneg_ts(val) {
        Some(ts) if ts <= now + max_horizon => ts,
        _ => 0.0,
    }
}

fn extract_exact_int(val: Option<&Value>) -> i128 {
    let Some(Value::Number(n)) = val else {
        return 0;
    };
    if let Some(i) = n.as_i64() {
        return i128::from(i);
    }
    if let Some(u) = n.as_u64() {
        return i128::from(u);
    }
    0
}

pub fn load_state(root: &Path, now: f64) -> HelperState {
    let text = match read_regular_to_string(&root.join("state.json")) {
        Ok(t) => t,
        Err(_) => return HelperState::default(),
    };
    let normalized = normalize_json_nonfinite_numbers(&text);
    let parsed: Value = match parse_json_unbounded(&normalized) {
        Ok(v) => v,
        Err(_) => return HelperState::default(),
    };
    let Some(raw) = parsed.as_object() else {
        return HelperState::default();
    };
    let (ran_at, size_bytes) = match raw.get("mark").and_then(Value::as_object) {
        Some(mark) => (
            clamp_deadline_ts(mark.get("ran_at"), now, 0.0),
            extract_exact_int(mark.get("size_bytes")),
        ),
        None => (0.0, 0),
    };
    let retry_at = clamp_deadline_ts(raw.get("retry_at"), now, RETRY_S);
    HelperState {
        ran_at,
        size_bytes,
        retry_at,
    }
}

fn toml_as_f64(val: Option<&toml::Value>) -> Option<f64> {
    match val {
        None => Some(0.0),
        Some(toml::Value::Integer(i)) => Some(*i as f64),
        Some(toml::Value::Float(f)) => Some(*f),
        Some(toml::Value::Boolean(true)) => Some(1.0),
        Some(toml::Value::Boolean(false)) => Some(0.0),
        Some(_) => None,
    }
}

fn growth_satisfied(growth: i128, min_growth: Option<&toml::Value>) -> Option<bool> {
    match min_growth {
        None => Some(true),
        Some(toml::Value::Boolean(true)) => Some(growth >= 1),
        Some(toml::Value::Boolean(false)) => Some(true),
        Some(toml::Value::Integer(i)) => Some(*i <= 0 || growth >= i128::from(*i)),
        Some(toml::Value::Float(f)) => {
            if f.is_nan() {
                Some(false)
            } else {
                Some(*f <= 0.0 || (growth as f64) >= *f)
            }
        }
        Some(_) => None,
    }
}

fn require_array<'a>(
    tbl: &'a toml::Table,
    key: &str,
) -> std::io::Result<Option<&'a [toml::Value]>> {
    match tbl.get(key) {
        None => Ok(None),
        Some(toml::Value::Array(arr)) => Ok(Some(arr)),
        Some(_) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid {key} in helper config: expected array"),
        )),
    }
}

pub fn due(
    helper_cfg: &toml::Table,
    ev: &Map<String, Value>,
    state: &HelperState,
    transcript_size: u64,
    now: f64,
) -> std::io::Result<bool> {
    let Some(launch) = ev.get("launch").and_then(Value::as_str) else {
        return Ok(false);
    };
    let Some(launches) = require_array(helper_cfg, "launches")? else {
        return Ok(false);
    };
    if !launches.iter().any(|v| v.as_str() == Some(launch)) {
        return Ok(false);
    }

    let Some(ev_name) = ev.get("event").and_then(Value::as_str) else {
        return Ok(false);
    };
    let elapsed = now - state.ran_at;
    let growth = i128::from(transcript_size) - state.size_bytes;

    let Some(when_arr) = require_array(helper_cfg, "when")? else {
        return Ok(false);
    };
    for rule_val in when_arr {
        let Some(rule) = rule_val.as_table() else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid rule in helper when config: expected table",
            ));
        };
        let Some(events) = require_array(rule, "events")? else {
            continue;
        };
        if !events.iter().any(|v| v.as_str() == Some(ev_name)) {
            continue;
        }
        let every_s = toml_as_f64(rule.get("every_s")).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid every_s in helper when rule",
            )
        })?;
        let growth_ok = growth_satisfied(growth, rule.get("growth_bytes")).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid growth_bytes in helper when rule",
            )
        })?;
        if elapsed >= every_s && growth_ok {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn clamp_past_ts_bounds_future_to_now_and_zeroes_invalid() {
        let now = 1000.0;
        assert_eq!(clamp_past_ts(Some(&json!(950.0)), now), 950.0);
        assert_eq!(clamp_past_ts(Some(&json!(1000.0)), now), 1000.0);
        assert_eq!(clamp_past_ts(Some(&json!(1030.0)), now), 1000.0);
        assert_eq!(clamp_past_ts(Some(&json!(1e12)), now), 1000.0);
        assert_eq!(clamp_past_ts(Some(&json!(-1.0)), now), 0.0);
        assert_eq!(clamp_past_ts(Some(&json!(true)), now), 0.0);
        assert_eq!(clamp_past_ts(Some(&json!("100")), now), 0.0);
        assert_eq!(clamp_past_ts(None, now), 0.0);
    }

    #[test]
    fn clamp_deadline_ts_resets_past_horizon_and_preserves_within_window() {
        let now = 1000.0;
        assert_eq!(clamp_deadline_ts(Some(&json!(950.0)), now, RETRY_S), 950.0);
        assert_eq!(
            clamp_deadline_ts(Some(&json!(1060.0)), now, RETRY_S),
            1060.0
        );
        assert_eq!(clamp_deadline_ts(Some(&json!(1060.1)), now, RETRY_S), 0.0);
        assert_eq!(clamp_deadline_ts(Some(&json!(1e12)), now, RETRY_S), 0.0);
        assert_eq!(clamp_deadline_ts(Some(&json!(-1.0)), now, RETRY_S), 0.0);
        assert_eq!(clamp_deadline_ts(Some(&json!(false)), now, RETRY_S), 0.0);
        assert_eq!(clamp_deadline_ts(None, now, RETRY_S), 0.0);
    }

    #[test]
    fn due_rejects_non_numeric_cadence_limits() {
        let st = HelperState {
            ran_at: 100.0,
            size_bytes: 0,
            retry_at: 0.0,
        };
        let ev = json!({"event": "Stop", "launch": "t3-thread"})
            .as_object()
            .unwrap()
            .clone();
        for bad in [
            r#"launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = "300" }]"#,
            r#"launches = ["t3-thread"]
when = [{ events = ["Stop"], growth_bytes = "400000" }]"#,
            r#"launches = "t3-thread"
when = [{ events = ["Stop"] }]"#,
            r#"launches = ["t3-thread"]
when = [{ events = "Stop" }]"#,
        ] {
            let cfg: toml::Table = toml::from_str(bad).unwrap();
            let err = due(&cfg, &ev, &st, 1000, 200.0).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        }
    }
}
