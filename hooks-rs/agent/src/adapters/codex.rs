//! Codex writes a `compacted` record for two different edits of its history. A compaction drops
//! the replies and tool calls of the model. An audio eviction only deletes old recordings to stay
//! below the audio size limit, but Codex starts the `compact` hooks for it all the same
//! (<https://github.com/openai/codex/issues/71658>).

use crate::transcript::open_transcript;
use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
use serde::Deserialize;
use std::fmt;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

const CHUNK_BYTES: usize = 64 * 1024;
const COMPACTED_TYPE: &str = "compacted";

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
    #[serde(rename = "type")]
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

#[derive(Default)]
struct PartialTypeState {
    kind: Option<String>,
    duplicate_type: bool,
    awaiting_type_value: bool,
}

struct PartialTypeProbe<'a>(&'a mut PartialTypeState);

impl<'de> Visitor<'de> for PartialTypeProbe<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            if key == "type" {
                if self.0.kind.is_some() {
                    self.0.duplicate_type = true;
                }
                self.0.awaiting_type_value = true;
                let value = map.next_value::<String>()?;
                self.0.awaiting_type_value = false;
                self.0.kind = Some(value);
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(())
    }
}

fn truncated_type_value_is_other(bytes: &[u8]) -> bool {
    let Some(quote) = bytes.iter().rposition(|&b| b == b'"') else {
        return false;
    };
    let before = bytes[..quote].trim_ascii_end();
    if !before.ends_with(b":") {
        return false;
    }
    let prefix = &bytes[quote + 1..];
    !prefix.contains(&b'\\') && !COMPACTED_TYPE.as_bytes().starts_with(prefix)
}

/// Whether an unterminated trailing line is already known not to be a `compacted` record.
fn partial_tail_is_other_type(bytes: &[u8]) -> bool {
    let mut state = PartialTypeState::default();
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let outcome = de
        .deserialize_map(PartialTypeProbe(&mut state))
        .and_then(|()| de.end());
    let eof = match outcome {
        Ok(()) => false,
        Err(err) if err.is_eof() => true,
        Err(_) => return false,
    };
    if state.duplicate_type {
        return false;
    }
    if let Some(kind) = state.kind {
        return kind != COMPACTED_TYPE;
    }
    eof && state.awaiting_type_value && truncated_type_value_is_other(bytes)
}

struct ReverseLines {
    file: File,
    pos: u64,
    buf: Vec<u8>,
    end: usize,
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
                assembled: Vec::new(),
            },
            has_partial_tail,
        ))
    }

    fn take_partial_tail_prefix(&mut self, size: u64) -> io::Result<(&[u8], bool)> {
        let mut crossed = false;
        loop {
            if let Some(nl) = self.buf[..self.end].iter().rposition(|&b| b == b'\n') {
                let left = nl + 1;
                let right = self.end;
                self.end = nl;
                if !crossed {
                    return Ok((&self.buf[left..right], false));
                }
                return self.read_prefix(self.pos + left as u64, size);
            }
            if self.pos == 0 {
                let right = self.end;
                self.end = 0;
                if !crossed {
                    return Ok((&self.buf[..right], false));
                }
                return self.read_prefix(0, size);
            }
            crossed = true;
            let read_len =
                usize::try_from(self.pos).map_or(self.buf.len(), |p| self.buf.len().min(p));
            self.pos -= read_len as u64;
            self.file
                .read_exact_at(&mut self.buf[..read_len], self.pos)?;
            self.end = read_len;
        }
    }

    fn read_prefix(&mut self, offset: u64, size: u64) -> io::Result<(&[u8], bool)> {
        let remaining = size - offset;
        let prefix_len =
            usize::try_from(remaining).map_or(self.buf.len(), |n| self.buf.len().min(n));
        self.assembled.resize(prefix_len, 0);
        self.file.read_exact_at(&mut self.assembled, offset)?;
        Ok((&self.assembled, (prefix_len as u64) < remaining))
    }

    fn next_line(&mut self) -> io::Result<Option<&[u8]>> {
        if self.end == 0 && self.pos == 0 {
            return Ok(None);
        }
        if self.assembled.capacity() > self.buf.len() {
            self.assembled = Vec::new();
        } else {
            self.assembled.clear();
        }
        let mut multi_chunk = false;
        let single_range = loop {
            if let Some(nl) = self.buf[..self.end].iter().rposition(|&b| b == b'\n') {
                let left = nl + 1;
                let right = self.end;
                self.end = nl;
                if !multi_chunk {
                    break Some((left, right));
                }
                self.assembled
                    .extend(self.buf[left..right].iter().rev().copied());
                self.assembled.reverse();
                break None;
            }
            if self.pos == 0 {
                let right = self.end;
                self.end = 0;
                if !multi_chunk {
                    break Some((0, right));
                }
                self.assembled
                    .extend(self.buf[..right].iter().rev().copied());
                self.assembled.reverse();
                break None;
            }
            if self.end > 0 {
                multi_chunk = true;
                self.assembled
                    .extend(self.buf[..self.end].iter().rev().copied());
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
        let (tail, truncated) = lines
            .take_partial_tail_prefix(size)
            .map_err(|e| e.to_string())?;
        if (truncated || !tail.iter().all(u8::is_ascii_whitespace))
            && !partial_tail_is_other_type(tail)
        {
            return Ok(false);
        }
    }
    while let Some(raw_line) = lines.next_line().map_err(|e| e.to_string())? {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let record: RolloutRecord = serde_json::from_slice(line).map_err(|e| e.to_string())?;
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
    fn take_partial_tail_prefix_bounds_prefix_and_preserves_prior_lines() {
        let content = b"first\nsecond\n0123456789";
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "agentkit-codex-tail-{}-{nanos}.jsonl",
            std::process::id()
        ));
        fs::write(&path, content).unwrap();
        for chunk in [1, 2, 3, 4, 5, 7, 10, 16, 64] {
            let file = File::open(&path).unwrap();
            let (mut reader, has_partial) =
                ReverseLines::open(file, content.len() as u64, chunk).unwrap();
            assert!(has_partial);
            let (prefix, truncated) = reader
                .take_partial_tail_prefix(content.len() as u64)
                .unwrap();
            let expected_len = chunk.min(10);
            assert_eq!(prefix, &b"0123456789"[..expected_len], "chunk={chunk}");
            assert_eq!(truncated, expected_len < 10, "chunk={chunk}");
            let mut rest = Vec::new();
            while let Some(line) = reader.next_line().unwrap() {
                rest.push(line.to_vec());
            }
            assert_eq!(rest, vec![b"second".to_vec(), b"first".to_vec()], "chunk={chunk}");
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn partial_tail_is_other_type_handles_nested_partial_and_escaped_records() {
        assert!(!partial_tail_is_other_type(
            br#"{"timestamp":"t","type":"compacted","payload":{}}"#
        ));
        assert!(!partial_tail_is_other_type(
            br#"{"timestamp":"t","type":"compacted","payload":{"#
        ));
        assert!(!partial_tail_is_other_type(
            br#"{"timestamp":"t","type":"comp"#
        ));
        assert!(!partial_tail_is_other_type(br#"{"timestamp":"t""#));
        assert!(partial_tail_is_other_type(br#"{"type":"response_i"#));
        assert!(partial_tail_is_other_type(
            br#"{"payload":{"type":"compacted"},"type":"response_item"}"#
        ));
        assert!(!partial_tail_is_other_type(
            br#"{"timestamp":nonsense,"type":"response_item"}"#
        ));
        assert!(!partial_tail_is_other_type(
            br#"{"type":"response_item","type":"compacted"#
        ));
        assert!(!partial_tail_is_other_type(
            br#"{"type":"response_item","payload":nonsense"#
        ));
        assert!(!partial_tail_is_other_type(br#"{"type":"#));
        assert!(!partial_tail_is_other_type(br#"{"type":""#));
        assert!(!partial_tail_is_other_type(
            br#"{"type":"\u0063ompacted"}"#
        ));
        assert!(!partial_tail_is_other_type(br#"{"timestamp":"t"}"#));
        assert!(!partial_tail_is_other_type(br#"{}"#));
        assert!(!partial_tail_is_other_type(br#"not json"#));
    }
}
