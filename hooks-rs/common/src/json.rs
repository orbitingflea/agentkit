use serde::Deserialize;
use serde_json::Value;

/// Python hooks and workers read the same events. On Python 3.11 their JSON reader and its callers
/// share a limit of 1,000 levels.
pub const MAX_JSON_DEPTH: usize = 900;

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

pub fn parse_json_unbounded(text: &str) -> Result<Value, String> {
    check_json_depth(text, MAX_JSON_DEPTH)?;
    let mut de = serde_json::Deserializer::from_str(text);
    de.disable_recursion_limit();
    let value = Value::deserialize(&mut de).map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    Ok(value)
}
