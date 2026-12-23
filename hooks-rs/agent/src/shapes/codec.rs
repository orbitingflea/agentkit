use super::model::JsonObject;
use super::time::epoch_ms;
use agentkit_hook_common::t3::{
    assert_clean_text, canonicalize_base_dir, js_trim, MAX_T3_BASE_DIR_BYTES,
    MAX_T3_THREAD_ID_BYTES, T3_TOKEN_PREFIX,
};
use serde_json::Value;
use std::fs::File;
use std::io::Read;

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

pub fn random_hex(num_bytes: usize) -> String {
    let mut buf = vec![0u8; num_bytes];
    let ok = File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_ok();
    if !ok {
        let mut seed = (epoch_ms() as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(std::process::id() as u64);
        for b in &mut buf {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (seed >> 33) as u8;
        }
    }
    let mut out = String::with_capacity(num_bytes * 2);
    for b in buf {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn encode_t3_inbox_target(base_dir: &str, thread_id: &str) -> Result<String, String> {
    assert_clean_text(base_dir, "the T3 base directory", MAX_T3_BASE_DIR_BYTES)?;
    assert_clean_text(thread_id, "the T3 thread id", MAX_T3_THREAD_ID_BYTES)?;
    let b = canonicalize_base_dir(js_trim(base_dir));
    let t = js_trim(thread_id);
    let mut payload = JsonObject::new();
    payload.insert("b".to_string(), Value::String(b));
    payload.insert("t".to_string(), Value::String(t.to_string()));
    let json = serde_json::to_string(&Value::Object(payload)).map_err(|e| e.to_string())?;
    Ok(format!(
        "{T3_TOKEN_PREFIX}{}",
        base64url_encode(json.as_bytes())
    ))
}
