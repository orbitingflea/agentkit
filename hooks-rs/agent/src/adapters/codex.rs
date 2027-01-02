//! Codex writes a `compacted` record for two different edits of its history. A compaction drops
//! the replies and tool calls of the model. An audio eviction only deletes old recordings to stay
//! below the audio size limit, but Codex starts the `compact` hooks for it all the same
//! (<https://github.com/openai/codex/issues/71658>).

use crate::shapes::normalize_lone_surrogates_in_json;
use crate::transcript::open_transcript;
use serde::Deserialize;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

const CHUNK_BYTES: usize = 64 * 1024;
const COMPACTED_TYPE: &[u8] = b"compacted";

#[derive(Deserialize)]
struct RolloutRecord {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    payload: HistoryCheckpoint,
}

#[derive(Default, Deserialize)]
struct HistoryCheckpoint {
    /// The model request that made the summary. An audio eviction has none.
    compaction_response_id: Option<String>,
    #[serde(default)]
    replacement_history: Vec<HistoryItem>,
}

#[derive(Deserialize)]
struct HistoryItem {
    #[serde(rename = "type", default)]
    kind: String,
    role: Option<String>,
}

impl HistoryItem {
    fn is_summary(&self) -> bool {
        matches!(self.kind.as_str(), "compaction" | "context_compaction")
    }

    fn is_from_model(&self) -> bool {
        self.role.as_deref() == Some("assistant")
            || self.kind == "reasoning"
            || self.kind.ends_with("_call")
    }
}

impl HistoryCheckpoint {
    /// Model output after the last summary shows that the conversation was kept. Codex normally
    /// runs the hooks for a summary before it asks the model again, so they are not due any more.
    /// Without such output, they can still be due, or the record can be a new context window,
    /// which has no response ID either.
    fn is_audio_eviction(&self) -> bool {
        self.compaction_response_id.is_none()
            && self
                .replacement_history
                .iter()
                .rev()
                .take_while(|item| !item.is_summary())
                .any(HistoryItem::is_from_model)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TypeScan {
    Compacted,
    Other,
    MaybeCompacted,
}

enum PlainString<'a> {
    Closed(&'a [u8]),
    Truncated(&'a [u8]),
    Escaped,
}

fn skip_ws(bytes: &[u8], i: &mut usize) {
    while *i < bytes.len() && matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

fn scan_plain_string<'a>(bytes: &'a [u8], i: &mut usize) -> PlainString<'a> {
    *i += 1;
    let start = *i;
    while *i < bytes.len() {
        match bytes[*i] {
            b'\\' => return PlainString::Escaped,
            b'"' => {
                let slice = &bytes[start..*i];
                *i += 1;
                return PlainString::Closed(slice);
            }
            _ => *i += 1,
        }
    }
    PlainString::Truncated(&bytes[start..])
}

fn skip_json_string(bytes: &[u8], i: &mut usize) -> bool {
    *i += 1;
    while *i < bytes.len() {
        match bytes[*i] {
            b'\\' => {
                *i += 2;
                if *i > bytes.len() {
                    return false;
                }
            }
            b'"' => {
                *i += 1;
                return true;
            }
            _ => *i += 1,
        }
    }
    false
}

fn skip_json_value(bytes: &[u8], i: &mut usize) -> bool {
    let Some(&first) = bytes.get(*i) else {
        return false;
    };
    match first {
        b'"' => skip_json_string(bytes, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            while *i < bytes.len() {
                match bytes[*i] {
                    b'"' => {
                        if !skip_json_string(bytes, i) {
                            return false;
                        }
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *i += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        *i += 1;
                        if depth == 0 {
                            return true;
                        }
                    }
                    _ => *i += 1,
                }
            }
            false
        }
        b'-' | b'0'..=b'9' | b't' | b'f' | b'n' => {
            while *i < bytes.len()
                && !matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}')
            {
                *i += 1;
            }
            *i < bytes.len()
        }
        _ => false,
    }
}

fn scan_top_level_type(bytes: &[u8]) -> TypeScan {
    let mut i = 0;
    skip_ws(bytes, &mut i);
    if bytes.get(i) != Some(&b'{') {
        return TypeScan::MaybeCompacted;
    }
    i += 1;
    loop {
        skip_ws(bytes, &mut i);
        match bytes.get(i) {
            None => return TypeScan::MaybeCompacted,
            Some(&b'}') => return TypeScan::Other,
            Some(&b'"') => {}
            _ => return TypeScan::MaybeCompacted,
        }
        let PlainString::Closed(key) = scan_plain_string(bytes, &mut i) else {
            return TypeScan::MaybeCompacted;
        };
        skip_ws(bytes, &mut i);
        if bytes.get(i) != Some(&b':') {
            return TypeScan::MaybeCompacted;
        }
        i += 1;
        skip_ws(bytes, &mut i);
        if key == b"type" {
            if bytes.get(i) != Some(&b'"') {
                return TypeScan::MaybeCompacted;
            }
            return match scan_plain_string(bytes, &mut i) {
                PlainString::Closed(val) if val == COMPACTED_TYPE => TypeScan::Compacted,
                PlainString::Closed(_) => TypeScan::Other,
                PlainString::Truncated(prefix) if COMPACTED_TYPE.starts_with(prefix) => {
                    TypeScan::MaybeCompacted
                }
                PlainString::Truncated(_) => TypeScan::Other,
                PlainString::Escaped => TypeScan::MaybeCompacted,
            };
        }
        if !skip_json_value(bytes, &mut i) {
            return TypeScan::MaybeCompacted;
        }
        skip_ws(bytes, &mut i);
        match bytes.get(i) {
            Some(&b',') => i += 1,
            Some(&b'}') => return TypeScan::Other,
            _ => return TypeScan::MaybeCompacted,
        }
    }
}

struct ReverseLines {
    file: File,
    pos: u64,
    buf: Vec<u8>,
    end: usize,
    tail: Vec<Vec<u8>>,
    assembled: Vec<u8>,
}

impl ReverseLines {
    fn open(file: File, size: u64, chunk_bytes: usize) -> io::Result<(Self, bool)> {
        let mut buf = vec![0u8; chunk_bytes];
        let first_len = usize::try_from(size).map_or(chunk_bytes, |s| chunk_bytes.min(s));
        let pos = size - first_len as u64;
        file.read_exact_at(&mut buf[..first_len], pos)?;
        let has_partial_tail = buf[first_len - 1] != b'\n';
        let end = if has_partial_tail {
            first_len
        } else {
            first_len - 1
        };
        Ok((
            Self {
                file,
                pos,
                buf,
                end,
                tail: Vec::new(),
                assembled: Vec::new(),
            },
            has_partial_tail,
        ))
    }

    fn assemble(&mut self, left: usize, right: usize) {
        let total = (right - left) + self.tail.iter().map(Vec::len).sum::<usize>();
        self.assembled.clear();
        self.assembled.reserve(total);
        self.assembled.extend_from_slice(&self.buf[left..right]);
        for piece in self.tail.iter().rev() {
            self.assembled.extend_from_slice(piece);
        }
    }

    fn next_line(&mut self) -> io::Result<Option<&[u8]>> {
        if self.end == 0 && self.pos == 0 {
            return Ok(None);
        }
        self.tail.clear();
        let single_range = loop {
            if let Some(nl) = self.buf[..self.end].iter().rposition(|&b| b == b'\n') {
                let left = nl + 1;
                let right = self.end;
                self.end = nl;
                if self.tail.is_empty() {
                    break Some((left, right));
                }
                self.assemble(left, right);
                break None;
            }
            if self.pos == 0 {
                let right = self.end;
                self.end = 0;
                if self.tail.is_empty() {
                    break Some((0, right));
                }
                self.assemble(0, right);
                break None;
            }
            if self.end > 0 {
                self.tail.push(self.buf[..self.end].to_vec());
            }
            let read_len =
                usize::try_from(self.pos).map_or(self.buf.len(), |p| self.buf.len().min(p));
            self.pos -= read_len as u64;
            self.file
                .read_exact_at(&mut self.buf[..read_len], self.pos)?;
            self.end = read_len;
        };
        Ok(Some(match single_range {
            Some((left, right)) => &self.buf[left..right],
            None => &self.assembled,
        }))
    }
}

fn parse_rollout_record(line: &[u8]) -> Result<RolloutRecord, String> {
    match serde_json::from_slice(line) {
        Ok(record) => Ok(record),
        Err(_) => {
            let text = String::from_utf8_lossy(line);
            let normalized = normalize_lone_surrogates_in_json(&text);
            serde_json::from_str(&normalized).map_err(|e| e.to_string())
        }
    }
}

/// Whether the newest `compacted` record of a rollout is an audio eviction.
pub(super) fn newest_compaction_is_audio_eviction(path: Option<&str>) -> Result<bool, String> {
    let Some(path) = path else {
        return Ok(false);
    };
    let Some((file, size)) = open_transcript(path).map_err(|e| e.to_string())? else {
        return Ok(false);
    };
    if size == 0 {
        return Ok(false);
    }
    let (mut lines, has_partial_tail) =
        ReverseLines::open(file, size, CHUNK_BYTES).map_err(|e| e.to_string())?;
    if has_partial_tail {
        if let Some(tail) = lines.next_line().map_err(|e| e.to_string())? {
            if !tail.iter().all(u8::is_ascii_whitespace)
                && scan_top_level_type(tail) != TypeScan::Other
            {
                return Ok(false);
            }
        }
    }
    while let Some(raw_line) = lines.next_line().map_err(|e| e.to_string())? {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        if scan_top_level_type(line) == TypeScan::Other {
            continue;
        }
        let record = parse_rollout_record(line)?;
        if record.kind == "compacted" {
            return Ok(record.payload.is_audio_eviction());
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn collect_reverse(content: &[u8], chunk_bytes: usize) -> (bool, Vec<Vec<u8>>) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "agentkit-codex-rev-{}-{nanos}.jsonl",
            std::process::id()
        ));
        fs::write(&path, content).unwrap();
        let file = File::open(&path).unwrap();
        let (mut reader, has_partial) =
            ReverseLines::open(file, content.len() as u64, chunk_bytes).unwrap();
        let mut out = Vec::new();
        while let Some(line) = reader.next_line().unwrap() {
            out.push(line.to_vec());
        }
        let _ = fs::remove_file(&path);
        (has_partial, out)
    }

    #[test]
    fn reverse_lines_matches_across_chunk_sizes() {
        let cases: &[(&[u8], bool, &[&[u8]])] = &[
            (b"a\nb\nc\n", false, &[b"c", b"b", b"a"]),
            (b"abcd\nefgh\n", false, &[b"efgh", b"abcd"]),
            (b"abcd\n\nfg\n", false, &[b"fg", b"", b"abcd"]),
            (b"a\nb", true, &[b"b", b"a"]),
            (b"only_partial", true, &[b"only_partial"]),
            (b"\nabcd", true, &[b"abcd"]),
            (b"x\nabcd", true, &[b"abcd", b"x"]),
            (b"\n", false, &[]),
        ];
        for &(content, expected_partial, expected_lines) in cases {
            for chunk in [1, 2, 3, 4, 5, 7, 64] {
                let (partial, got) = collect_reverse(content, chunk);
                assert_eq!(partial, expected_partial, "chunk={chunk} content={content:?}");
                let expected: Vec<Vec<u8>> = expected_lines.iter().map(|l| l.to_vec()).collect();
                assert_eq!(got, expected, "chunk={chunk} content={content:?}");
            }
        }
    }

    #[test]
    fn scan_top_level_type_handles_nested_partial_and_escaped_records() {
        assert_eq!(
            scan_top_level_type(br#"{"timestamp":"t","type":"compacted","payload":{}}"#),
            TypeScan::Compacted
        );
        assert_eq!(
            scan_top_level_type(br#"{"timestamp":"t","type":"compacted","payload":{"#),
            TypeScan::Compacted
        );
        assert_eq!(
            scan_top_level_type(br#"{"timestamp":"t","type":"comp"#),
            TypeScan::MaybeCompacted
        );
        assert_eq!(
            scan_top_level_type(br#"{"timestamp":"t""#),
            TypeScan::MaybeCompacted
        );
        assert_eq!(
            scan_top_level_type(br#"{"type":"response_i"#),
            TypeScan::Other
        );
        assert_eq!(
            scan_top_level_type(br#"{"payload":{"type":"compacted"},"type":"response_item"}"#),
            TypeScan::Other
        );
        assert_eq!(
            scan_top_level_type(br#"{"type":"\u0063ompacted"}"#),
            TypeScan::MaybeCompacted
        );
        assert_eq!(
            scan_top_level_type(br#"{"timestamp":"t"}"#),
            TypeScan::Other
        );
        assert_eq!(
            scan_top_level_type(br#"not json"#),
            TypeScan::MaybeCompacted
        );
    }
}
