use std::path::{Path, PathBuf};

use crate::path_util::safe_realpath;

const WRITE_CMDS: &[&str] = &["tee", "rm", "mv", "unlink", "shred", "rmdir"];
const DEST_CMDS: &[&str] = &["cp", "ln", "install", "mkdir", "touch", "truncate"];

fn is_shlex_safe(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(c, '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-')
}

/// POSIX shell quoting matching Python's `shlex.quote`.
pub fn shlex_quote(s: &str) -> String {
    if s.is_empty() {
        return "''".to_string();
    }
    if s.chars().all(is_shlex_safe) {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\"'\"'");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

pub fn write_deny_reason(session: Option<&str>) -> String {
    let nudge_target = match session {
        Some(s) if !s.trim().is_empty() => {
            let quoted = shlex_quote(s);
            if s.starts_with('-') {
                format!("--session={quoted}")
            } else {
                format!("--session {quoted}")
            }
        }
        _ => "--transcript <path>".to_string(),
    };
    format!(
        "Memory items are read-only; do not write directly to live memory stores. \
Use `agentkit memory nudge {nudge_target} --reason \"...\"` instead."
    )
}

/// Format `{"decision": "block", "reason": ...}\n` matching Python `json.dumps(..., ensure_ascii=False)`.
pub fn format_block_reply(reason: &str) -> String {
    let encoded = serde_json::to_string(reason).expect("string JSON serialization");
    format!("{{\"decision\": \"block\", \"reason\": {encoded}}}\n")
}

fn is_word_or_hyphen(c: char) -> bool {
    c == '-' || c == '_' || c.is_alphanumeric()
}

/// Equivalent to Python `_HEREDOC_RE.sub(r"\1", cmd)`.
fn strip_heredocs(cmd: &str) -> String {
    let lines: Vec<&str> = cmd.split('\n').collect();
    let mut out = String::with_capacity(cmd.len());
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        if i > 0 {
            out.push('\n');
        }
        let mut found_term = None;
        for delim in find_heredoc_delims(line) {
            for (j, cand) in lines.iter().enumerate().skip(i + 2) {
                let no_cr = cand.strip_suffix('\r').unwrap_or(cand);
                let after_tabs = no_cr.trim_start_matches('\t');
                if after_tabs == delim {
                    found_term = Some(j);
                    break;
                }
            }
            if found_term.is_some() {
                break;
            }
        }
        if let Some(term_idx) = found_term {
            out.push_str(line);
            i = term_idx + 1;
            continue;
        }
        out.push_str(line);
        i += 1;
    }
    out
}

fn find_heredoc_delims(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut delims = Vec::new();
    let mut pos = 0usize;
    while pos + 1 < bytes.len() {
        if bytes[pos] == b'<' && bytes[pos + 1] == b'<' && (pos == 0 || bytes[pos - 1] != b'<') {
            let mut cur = pos + 2;
            if cur < bytes.len() && bytes[cur] == b'-' {
                cur += 1;
            }
            while cur < bytes.len() && bytes[cur] == b' ' {
                cur += 1;
            }
            let quote = if cur < bytes.len() && (bytes[cur] == b'\'' || bytes[cur] == b'"') {
                let q = bytes[cur];
                cur += 1;
                Some(q)
            } else {
                None
            };
            let delim_start = cur;
            for (offset, ch) in line[delim_start..].char_indices() {
                if is_word_or_hyphen(ch) {
                    cur = delim_start + offset + ch.len_utf8();
                } else {
                    break;
                }
            }
            if cur > delim_start {
                if let Some(q) = quote {
                    if cur < bytes.len() && bytes[cur] == q {
                        delims.push(&line[delim_start..cur]);
                    }
                } else {
                    delims.push(&line[delim_start..cur]);
                }
            }
        }
        pos += 1;
    }
    delims
}

/// Equivalent to Python `_QUOTE_RE.sub("\x00", text)`.
fn strip_quotes_and_comments(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' {
            if let Some(rel_end) = text[i + 1..].find('\'') {
                out.push('\0');
                i = i + 1 + rel_end + 1;
                continue;
            }
            out.push('\'');
            i += 1;
        } else if b == b'"' {
            let mut j = i + 1;
            let mut closed = false;
            while j < bytes.len() {
                if bytes[j] == b'"' {
                    closed = true;
                    j += 1;
                    break;
                }
                if bytes[j] == b'\\' {
                    if j + 1 < bytes.len() && bytes[j + 1] != b'\n' {
                        let ch_len = text[j + 1..].chars().next().map_or(1, char::len_utf8);
                        j += 1 + ch_len;
                        continue;
                    }
                    // Backslash before newline or EOF cannot match `\\.` or `[^"\\]`.
                    break;
                }
                let ch_len = text[j..].chars().next().map_or(1, char::len_utf8);
                j += ch_len;
            }
            if closed {
                out.push('\0');
                i = j;
            } else {
                out.push('"');
                i += 1;
            }
        } else if b == b'#' && (i == 0 || bytes[i - 1] == b'\n') {
            out.push('\0');
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if (b == b' ' || b == b'\t') && i + 1 < bytes.len() && bytes[i + 1] == b'#' {
            out.push('\0');
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else {
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Equivalent to `re.split(r"[;\n]+|&&|\|\||\|&|(?<!>)\||(?<![<>])&(?![>&])", cleaned)`.
fn split_segments(cleaned: &str) -> Vec<&str> {
    let bytes = cleaned.as_bytes();
    let mut segments = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let sep_len = if bytes[i] == b';' || bytes[i] == b'\n' {
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j] == b';' || bytes[j] == b'\n') {
                j += 1;
            }
            Some(j - i)
        } else if i + 1 < bytes.len()
            && ((bytes[i] == b'&' && bytes[i + 1] == b'&')
                || (bytes[i] == b'|' && (bytes[i + 1] == b'|' || bytes[i + 1] == b'&')))
        {
            Some(2)
        } else if (bytes[i] == b'|' && (i == 0 || bytes[i - 1] != b'>'))
            || (bytes[i] == b'&'
                && (i == 0 || (bytes[i - 1] != b'<' && bytes[i - 1] != b'>'))
                && (i + 1 >= bytes.len() || (bytes[i + 1] != b'>' && bytes[i + 1] != b'&')))
        {
            Some(1)
        } else {
            None
        };

        if let Some(len) = sep_len {
            segments.push(&cleaned[start..i]);
            i += len;
            start = i;
        } else {
            let ch = cleaned[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    segments.push(&cleaned[start..]);
    segments
}

fn match_non_ws(s: &str, start: usize) -> Option<usize> {
    let mut cur = start;
    for (off, ch) in s[start..].char_indices() {
        if ch.is_whitespace() {
            break;
        }
        cur = start + off + ch.len_utf8();
    }
    (cur > start).then_some(cur)
}

fn skip_ws(s: &str, start: usize) -> usize {
    for (off, ch) in s[start..].char_indices() {
        if !ch.is_whitespace() {
            return start + off;
        }
    }
    s.len()
}

fn is_decimal_digit(c: char) -> bool {
    c.is_ascii_digit()
}

/// Match `_REDIR_RE` at byte offset `start`, returning `(end_offset, optional_output_target)`.
fn match_redir_at(seg: &str, start: usize) -> Option<(usize, Option<&str>)> {
    let bytes = seg.as_bytes();
    let mut digits_end = start;
    while digits_end < bytes.len() {
        let ch = seg[digits_end..].chars().next().unwrap();
        if is_decimal_digit(ch) {
            digits_end += ch.len_utf8();
        } else {
            break;
        }
    }

    // Branch 1: \d*(?:>>|>\||&>>?|<>|(?<![<>])>(?![&|]))\s*(\S+)
    if let Some(op_end) = match_output_op(seg, digits_end) {
        let tok_start = skip_ws(seg, op_end);
        if let Some(tok_end) = match_non_ws(seg, tok_start) {
            return Some((tok_end, Some(&seg[tok_start..tok_end])));
        }
    }

    // Branch 2: \d*(?:[<>]&[\d-]+|<{1,3}-?\s*\S+)
    if digits_end < bytes.len() {
        // 2a: [<>]&[\d-]+
        if (bytes[digits_end] == b'<' || bytes[digits_end] == b'>')
            && digits_end + 1 < bytes.len()
            && bytes[digits_end + 1] == b'&'
        {
            let mut cur = digits_end + 2;
            while cur < bytes.len() {
                let ch = seg[cur..].chars().next().unwrap();
                if ch == '-' || is_decimal_digit(ch) {
                    cur += ch.len_utf8();
                } else {
                    break;
                }
            }
            if cur > digits_end + 2 {
                return Some((cur, None));
            }
        }
        // 2b: <{1,3}-?\s*\S+ (greedy 3 -> 2 -> 1 to match Python backtracking)
        let mut lt_count = 0usize;
        while lt_count < 3
            && digits_end + lt_count < bytes.len()
            && bytes[digits_end + lt_count] == b'<'
        {
            lt_count += 1;
        }
        for n in (1..=lt_count).rev() {
            let cur = digits_end + n;
            // Try with optional '-' first, then without '-' (greedy -? backtracking).
            if cur < bytes.len() && bytes[cur] == b'-' {
                let tok_start = skip_ws(seg, cur + 1);
                if let Some(tok_end) = match_non_ws(seg, tok_start) {
                    return Some((tok_end, None));
                }
            }
            let tok_start = skip_ws(seg, cur);
            if let Some(tok_end) = match_non_ws(seg, tok_start) {
                return Some((tok_end, None));
            }
        }
    }
    None
}

fn match_output_op(seg: &str, pos: usize) -> Option<usize> {
    let bytes = seg.as_bytes();
    if pos >= bytes.len() {
        return None;
    }
    if bytes[pos..].starts_with(b">>")
        || bytes[pos..].starts_with(b">|")
        || bytes[pos..].starts_with(b"<>")
    {
        return Some(pos + 2);
    }
    if bytes[pos..].starts_with(b"&>>") {
        return Some(pos + 3);
    }
    if bytes[pos..].starts_with(b"&>") {
        return Some(pos + 2);
    }
    if bytes[pos] == b'>' {
        let prev_bad = pos > 0 && (bytes[pos - 1] == b'<' || bytes[pos - 1] == b'>');
        let next_bad = pos + 1 < bytes.len() && (bytes[pos + 1] == b'&' || bytes[pos + 1] == b'|');
        if !prev_bad && !next_bad {
            return Some(pos + 1);
        }
    }
    None
}

/// Extract output redirection targets and replace ALL `_REDIR_RE` matches with `" "`.
fn extract_and_strip_redirs(seg: &str) -> (Vec<&str>, String) {
    let mut targets = Vec::new();
    let mut stripped = String::with_capacity(seg.len());
    let mut i = 0usize;
    while i < seg.len() {
        if let Some((end, opt_target)) = match_redir_at(seg, i) {
            if let Some(t) = opt_target {
                if !t.is_empty() && !t.starts_with('$') {
                    targets.push(t);
                }
            }
            stripped.push(' ');
            i = end;
        } else {
            let ch = seg[i..].chars().next().unwrap();
            stripped.push(ch);
            i += ch.len_utf8();
        }
    }
    (targets, stripped)
}

fn has_protected_path(raw_paths: &[&str], cwd_path: Option<&Path>, roots: &[PathBuf]) -> bool {
    for raw_target in raw_paths {
        let trimmed = raw_target.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(target) = safe_realpath(trimmed, cwd_path) {
            if roots.iter().any(|r| target == *r || target.starts_with(r)) {
                return true;
            }
        }
    }
    false
}

pub fn is_protected_shell_write(cmd: &str, cwd_path: Option<&Path>, roots: &[PathBuf]) -> bool {
    let cleaned = strip_quotes_and_comments(&strip_heredocs(cmd));
    for seg in split_segments(&cleaned) {
        let (mut targets, stripped) = extract_and_strip_redirs(seg);
        let parts: Vec<&str> = stripped.split_whitespace().collect();
        let head = parts
            .first()
            .and_then(|p| Path::new(p).file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let args: Vec<&str> = parts
            .iter()
            .skip(1)
            .copied()
            .filter(|p| !p.starts_with('-') && !p.starts_with('$'))
            .collect();
        if WRITE_CMDS.contains(&head) {
            targets.extend(args);
        } else if DEST_CMDS.contains(&head)
            || ((head == "sed" || head == "perl") && seg.contains(" -i"))
        {
            if let Some(last) = args.last() {
                targets.push(*last);
            }
        }
        if has_protected_path(&targets, cwd_path, roots) {
            return true;
        }
    }
    false
}

pub fn blocked_write_reason(
    raw_paths: &[&str],
    cmd: Option<&str>,
    cwd: Option<&str>,
    session: Option<&str>,
    roots: &[PathBuf],
) -> Option<String> {
    if roots.is_empty() {
        return None;
    }
    let cwd_path = cwd
        .filter(|c| !c.trim().is_empty())
        .and_then(|c| safe_realpath(c, None));
    if has_protected_path(raw_paths, cwd_path.as_deref(), roots)
        || cmd.is_some_and(|c| is_protected_shell_write(c, cwd_path.as_deref(), roots))
    {
        return Some(write_deny_reason(session));
    }
    None
}
