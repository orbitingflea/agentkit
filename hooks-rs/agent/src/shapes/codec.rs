use super::model::JsonObject;
use agentkit_hook_common::t3::{validate_t3_parts, T3_TOKEN_PREFIX};
use serde_json::Value;

pub use agentkit_hook_common::files::random_hex;

pub fn base64url_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    match bytes.len() - i {
        1 => {
            let n = (bytes[i] as u32) << 16;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
        }
        2 => {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        }
        _ => {}
    }
    out
}

pub fn encode_t3_inbox_target(base_dir: &str, thread_id: &str) -> Result<String, String> {
    let (b, t) = validate_t3_parts(base_dir, thread_id)?;
    let mut payload = JsonObject::new();
    payload.insert("b".to_string(), Value::String(b));
    payload.insert("t".to_string(), Value::String(t));
    let json = serde_json::to_string(&Value::Object(payload)).map_err(|e| e.to_string())?;
    Ok(format!(
        "{T3_TOKEN_PREFIX}{}",
        base64url_encode(json.as_bytes())
    ))
}
