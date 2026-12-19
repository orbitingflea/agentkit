use super::model::JsonObject;
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;

pub const MAX_JSON_DEPTH: usize = 1024;

fn check_json_depth(text: &str, max_depth: usize) -> Result<(), String> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'{' | b'[' => {
                    depth += 1;
                    if depth > max_depth {
                        return Err(format!("JSON nesting depth exceeded {max_depth}"));
                    }
                }
                b'}' | b']' => {
                    depth = depth.saturating_sub(1);
                }
                _ => {}
            }
        }
        i += 1;
    }
    Ok(())
}

fn is_json_token_before_delimiter(b: Option<u8>) -> bool {
    matches!(
        b,
        None | Some(b' ' | b'\t' | b'\r' | b'\n' | b'[' | b'{' | b',' | b':')
    )
}

fn is_json_token_after_delimiter(b: Option<u8>) -> bool {
    matches!(
        b,
        None | Some(b' ' | b'\t' | b'\r' | b'\n' | b']' | b'}' | b',')
    )
}

/// Parses one valid RFC 8259 number token starting at `start`, returning its exclusive end byte index.
fn match_rfc8259_number(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    if i < bytes.len() && bytes[i] == b'-' {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    if bytes[i] == b'0' {
        i += 1;
        if i < bytes.len() && bytes[i].is_ascii_digit() {
            return None;
        }
    } else if (b'1'..=b'9').contains(&bytes[i]) {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return None;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return None;
        }
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return None;
        }
    }
    if !is_json_token_after_delimiter(bytes.get(i).copied()) {
        return None;
    }
    Some(i)
}

fn replace_overflow_numbers_with_null(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut changed = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    let next_len = text[i + 1..].chars().next().map_or(0, char::len_utf8);
                    i += 1 + next_len;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push_str(&text[start..i]);
            continue;
        }
        let prev = if i > 0 { Some(bytes[i - 1]) } else { None };
        if (b == b'-' || b.is_ascii_digit()) && is_json_token_before_delimiter(prev) {
            if let Some(end) = match_rfc8259_number(bytes, i) {
                let tok = &text[i..end];
                if let Ok(f) = tok.parse::<f64>() {
                    if !f.is_finite() {
                        out.push_str("null");
                        changed = true;
                        i = end;
                        continue;
                    }
                }
                out.push_str(tok);
                i = end;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    if changed {
        Some(out)
    } else {
        None
    }
}

fn parse_hex4(bytes: &[u8]) -> Option<u16> {
    if bytes.len() < 4 {
        return None;
    }
    let mut val = 0u16;
    for &b in &bytes[..4] {
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return None,
        };
        val = (val << 4) | d;
    }
    Some(val)
}

/// Replaces escaped lone UTF-16 surrogates (`\uD800`..`\uDFFF`) inside JSON strings with
/// `replacement`, preserving valid high+low surrogate pairs, backslash parity, and string boundaries.
pub fn replace_lone_surrogates_in_json<'a>(text: &'a str, replacement: &str) -> Cow<'a, str> {
    if !text.contains("\\u") {
        return Cow::Borrowed(text);
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut in_string = false;
    let mut changed = false;
    while i < bytes.len() {
        let b = bytes[i];
        if !in_string {
            if b == b'"' {
                in_string = true;
                out.push('"');
                i += 1;
            } else {
                let ch = text[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
            continue;
        }
        if b == b'"' {
            in_string = false;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'\\' {
            if i + 6 <= bytes.len() && bytes[i + 1] == b'u' {
                if let Some(code) = parse_hex4(&bytes[i + 2..i + 6]) {
                    if (0xD800..=0xDBFF).contains(&code) {
                        if i + 12 <= bytes.len()
                            && bytes[i + 6] == b'\\'
                            && bytes[i + 7] == b'u'
                            && parse_hex4(&bytes[i + 8..i + 12])
                                .is_some_and(|low| (0xDC00..=0xDFFF).contains(&low))
                        {
                            out.push_str(&text[i..i + 12]);
                            i += 12;
                            continue;
                        }
                        out.push_str(replacement);
                        changed = true;
                        i += 6;
                        continue;
                    }
                    if (0xDC00..=0xDFFF).contains(&code) {
                        out.push_str(replacement);
                        changed = true;
                        i += 6;
                        continue;
                    }
                    out.push_str(&text[i..i + 6]);
                    i += 6;
                    continue;
                }
            }
            let next_len = text[i + 1..].chars().next().map_or(0, char::len_utf8);
            out.push_str(&text[i..i + 1 + next_len]);
            i += 1 + next_len;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(text)
    }
}

/// Normalizes escaped lone UTF-16 surrogates (`\uD800`..`\uDFFF` -> `\uFFFD`) inside JSON strings,
/// preserving valid high+low surrogate pairs and respecting backslash parity and string boundaries.
pub fn normalize_lone_surrogates_in_json(text: &str) -> Cow<'_, str> {
    replace_lone_surrogates_in_json(text, "\\uFFFD")
}

fn parse_json_value_once(src: &str) -> Result<Value, serde_json::Error> {
    let mut de = serde_json::Deserializer::from_str(src);
    de.disable_recursion_limit();
    let value = Value::deserialize(&mut de)?;
    de.end()?;
    Ok(value)
}

/// Strict RFC 8259 JSON parse with unbounded recursion depth (bounded by `MAX_JSON_DEPTH`).
/// Does NOT rewrite overflowing numbers to `null` or lone surrogates to `\uFFFD`.
pub fn parse_json_unbounded(text: &str) -> Result<Value, String> {
    check_json_depth(text, MAX_JSON_DEPTH)?;
    parse_json_value_once(text).map_err(|e| e.to_string())
}

/// Parses `run` stdin JSON and Agy MCP JSON argument strings: normalizes escaped lone UTF-16
/// surrogates (`\uD800`..`\uDFFF` -> `\uFFFD`) and rewrites valid RFC 8259 IEEE-754 overflow
/// number tokens (e.g. `1e400`) to `null` to match V8's `JSON.parse` round-trip behavior.
pub fn parse_json_unbounded_allow_overflow_null(text: &str) -> Result<Value, String> {
    let normalized = normalize_lone_surrogates_in_json(text);
    check_json_depth(&normalized, MAX_JSON_DEPTH)?;
    match parse_json_value_once(&normalized) {
        Ok(v) => Ok(v),
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("number out of range") {
                if let Some(rewritten) = replace_overflow_numbers_with_null(&normalized) {
                    return parse_json_value_once(&rewritten).map_err(|e| e.to_string());
                }
            }
            Err(msg)
        }
    }
}

/// Parses external JSON (hook stdout replies, transcript JSONL lines, `t3` stdout) after normalizing
/// escaped lone UTF-16 surrogates (`\uD800`..`\uDFFF` -> `\uFFFD`). Does NOT rewrite overflow numbers to `null`.
pub fn parse_json_lenient_surrogates(text: &str) -> Result<Value, String> {
    let normalized = normalize_lone_surrogates_in_json(text);
    parse_json_unbounded(&normalized)
}

const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0; // 2^64 (exact in IEEE-754 f64)
const NEG_TWO_POW_63: f64 = -9_223_372_036_854_775_808.0; // -2^63 = i64::MIN as f64 (exact)

fn js_array_index(key: &str) -> Option<u32> {
    if key == "0" {
        return Some(0);
    }
    if key.is_empty() || key.starts_with('0') || !key.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: u64 = key.parse().ok()?;
    if idx < u32::MAX as u64 {
        Some(idx as u32)
    } else {
        None
    }
}

fn normalize_js_number(n: &serde_json::Number) -> Value {
    let Some(f) = n.as_f64() else {
        return Value::Null;
    };
    if !f.is_finite() {
        return Value::Null;
    }
    if f == 0.0 {
        return Value::Number(serde_json::Number::from(0));
    }
    if f.fract() == 0.0 {
        if (0.0..TWO_POW_64).contains(&f) {
            return Value::Number(serde_json::Number::from(f as u64));
        }
        if (NEG_TWO_POW_63..0.0).contains(&f) {
            return Value::Number(serde_json::Number::from(f as i64));
        }
    }
    serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number)
}

pub fn normalize_js_json_value(value: &Value) -> Value {
    match value {
        Value::Null | Value::Bool(_) | Value::String(_) => value.clone(),
        Value::Number(n) => normalize_js_number(n),
        Value::Array(items) => Value::Array(items.iter().map(normalize_js_json_value).collect()),
        Value::Object(obj) => Value::Object(normalize_js_json_object(obj)),
    }
}

pub fn normalize_js_json_object(obj: &JsonObject) -> JsonObject {
    let mut indices: Vec<(u32, &str, &Value)> = Vec::new();
    let mut others: Vec<(&str, &Value)> = Vec::new();
    for (k, v) in obj {
        if let Some(idx) = js_array_index(k) {
            indices.push((idx, k.as_str(), v));
        } else {
            others.push((k.as_str(), v));
        }
    }
    indices.sort_by_key(|(idx, _, _)| *idx);
    let mut out = JsonObject::with_capacity(obj.len());
    for (_, k, v) in indices {
        out.insert(k.to_string(), normalize_js_json_value(v));
    }
    for (k, v) in others {
        out.insert(k.to_string(), normalize_js_json_value(v));
    }
    out
}

pub fn string_or<'a>(value: Option<&'a Value>, fallback: &'a str) -> &'a str {
    value.and_then(Value::as_str).unwrap_or(fallback)
}

pub fn string_opt(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str)
}
