use agentkit_hook_common::t3::js_trim;

pub fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

pub fn slice_utf16_safe(s: &str, max_units: isize) -> &str {
    if max_units <= 0 {
        return "";
    }
    let limit = max_units as usize;
    let mut units = 0usize;
    for (idx, ch) in s.char_indices() {
        let len = ch.len_utf16();
        if units + len > limit {
            return &s[..idx];
        }
        units += len;
    }
    s
}

pub(crate) fn slice_utf16_tail(s: &str, max_units: usize) -> &str {
    let total = utf16_len(s);
    if total <= max_units {
        return s;
    }
    let skip = total - max_units;
    let mut seen = 0usize;
    for (idx, ch) in s.char_indices() {
        if seen >= skip {
            return &s[idx..];
        }
        seen += ch.len_utf16();
    }
    ""
}

pub(crate) fn sanitize_utf16_name(text: &str) -> String {
    text.encode_utf16()
        .map(|unit| {
            if unit <= 0x7f
                && ((unit as u8).is_ascii_alphanumeric()
                    || matches!(unit as u8, b'.' | b'_' | b'-'))
            {
                unit as u8 as char
            } else {
                '_'
            }
        })
        .collect()
}

pub fn safe_name(text: &str) -> String {
    let name = sanitize_utf16_name(text);
    if name.is_empty() || name == "." || name == ".." {
        "_".to_string()
    } else {
        name
    }
}

pub(crate) fn parse_js_f64(raw: &str) -> f64 {
    let t = js_trim(raw);
    if t.is_empty() {
        return f64::NAN;
    }
    match t {
        "NaN" => f64::NAN,
        "Infinity" | "+Infinity" => f64::INFINITY,
        "-Infinity" => f64::NEG_INFINITY,
        _ => t.parse::<f64>().unwrap_or(f64::NAN),
    }
}
