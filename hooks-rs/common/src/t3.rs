use crate::json::parse_json_unbounded;
use serde_json::Value;
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;

pub const MAX_T3_BASE_DIR_BYTES: usize = 4096;
pub const MAX_T3_THREAD_ID_BYTES: usize = 512;
pub const T3_TOKEN_PREFIX: &str = "agentkit:t3:v1:";

pub fn js_is_whitespace(ch: char) -> bool {
    matches!(
        ch,
        '\u{0009}'
            | '\u{000A}'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{000D}'
            | '\u{0020}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'
            ..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{FEFF}'
    )
}

pub fn js_trim(s: &str) -> &str {
    s.trim_matches(js_is_whitespace)
}

pub fn assert_clean_text(value: &str, label: &str, max_bytes: usize) -> Result<(), String> {
    if js_trim(value).is_empty() {
        return Err(format!("{label} is empty"));
    }
    if value.contains('\0') {
        return Err(format!("{label} contains a NUL byte"));
    }
    if value.len() > max_bytes {
        return Err(format!("{label} is over {max_bytes} bytes"));
    }
    Ok(())
}

pub fn normalize_posix_abs(raw: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", parts.join("/"))
    }
}

pub fn try_current_dir_string() -> io::Result<String> {
    let p = std::env::current_dir()?;
    Ok(String::from_utf8_lossy(p.as_os_str().as_bytes()).into_owned())
}

fn try_resolve_single(path: &str) -> io::Result<String> {
    if path.starts_with('/') {
        Ok(normalize_posix_abs(path))
    } else {
        let cwd = try_current_dir_string()?;
        if path.is_empty() {
            Ok(normalize_posix_abs(&cwd))
        } else {
            Ok(normalize_posix_abs(&format!("{cwd}/{path}")))
        }
    }
}

pub fn resolve_single(path: &str) -> String {
    try_resolve_single(path).unwrap_or_else(|_| {
        if path.is_empty() {
            "/".to_string()
        } else {
            normalize_posix_abs(&format!("/{path}"))
        }
    })
}

pub fn real_path(path: &str) -> io::Result<String> {
    let canon = fs::canonicalize(path)?;
    Ok(String::from_utf8_lossy(canon.as_os_str().as_bytes()).into_owned())
}

pub fn canonicalize_base_dir(raw_path: &str) -> String {
    let resolved = resolve_single(raw_path);
    real_path(&resolved).unwrap_or(resolved)
}

fn base64url_decode(encoded: &str) -> Option<Vec<u8>> {
    if encoded.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(encoded.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in encoded.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'-' => 62,
            b'_' => 63,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

pub fn sha256_hex(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((input.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(input);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

pub fn validate_t3_parts(base_dir: &str, thread_id: &str) -> Result<(String, String), String> {
    assert_clean_text(base_dir, "the T3 base directory", MAX_T3_BASE_DIR_BYTES)?;
    assert_clean_text(thread_id, "the T3 thread id", MAX_T3_THREAD_ID_BYTES)?;
    Ok((
        canonicalize_base_dir(js_trim(base_dir)),
        js_trim(thread_id).to_string(),
    ))
}

pub fn t3_folder_name(canonical_base_dir: &str, thread_id: &str) -> String {
    let input = format!("t3\0{canonical_base_dir}\0{thread_id}");
    format!("t3-{}", sha256_hex(input.as_bytes()))
}

pub fn decode_t3_target(token: &str) -> Result<(String, String, String), String> {
    let Some(encoded) = token.strip_prefix(T3_TOKEN_PREFIX) else {
        return Err(format!(
            "invalid opaque inbox target (expected prefix {T3_TOKEN_PREFIX})"
        ));
    };
    if encoded.is_empty()
        || !encoded
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("invalid opaque inbox target encoding".to_string());
    }
    let Some(raw_bytes) = base64url_decode(encoded) else {
        return Err("invalid opaque inbox target encoding".to_string());
    };
    let text = String::from_utf8_lossy(&raw_bytes);
    let parsed = parse_json_unbounded(&text)
        .map_err(|_| "invalid opaque inbox target payload".to_string())?;
    let Some(obj) = parsed.as_object() else {
        return Err("invalid opaque inbox target payload".to_string());
    };
    if obj.len() != 2 {
        return Err("invalid opaque inbox target fields".to_string());
    }
    let (Some(b), Some(t)) = (
        obj.get("b").and_then(Value::as_str),
        obj.get("t").and_then(Value::as_str),
    ) else {
        return Err("invalid opaque inbox target fields".to_string());
    };
    let (base_dir, thread_id) = validate_t3_parts(b, t)?;
    let folder_name = t3_folder_name(&base_dir, &thread_id);
    Ok((base_dir, thread_id, folder_name))
}
