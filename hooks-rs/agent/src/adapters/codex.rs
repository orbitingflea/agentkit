//! Codex writes a `compacted` record for two different edits of its history. A compaction drops
//! the replies and tool calls of the model. An audio eviction only deletes old recordings to stay
//! below the audio size limit, but Codex starts the `compact` hooks for it all the same
//! (<https://github.com/openai/codex/issues/71658>).

use crate::transcript::open_transcript;
use serde::Deserialize;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

const CHUNK_BYTES: u64 = 64 * 1024;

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

/// Where the line that ends at byte `end` starts.
fn line_start(file: &File, end: u64) -> io::Result<u64> {
    let mut chunk = [0; CHUNK_BYTES as usize];
    let mut position = end;
    while position > 0 {
        let size = CHUNK_BYTES.min(position);
        position -= size;
        let bytes = &mut chunk[..size as usize];
        file.read_exact_at(bytes, position)?;
        if let Some(newline) = bytes.iter().rposition(|&byte| byte == b'\n') {
            return Ok(position + newline as u64 + 1);
        }
    }
    Ok(0)
}

/// Whether the newest `compacted` record of a rollout is an audio eviction.
pub(super) fn newest_compaction_is_audio_eviction(path: Option<&str>) -> Result<bool, String> {
    let Some(path) = path else {
        return Ok(false);
    };
    let Some((file, mut end)) = open_transcript(path).map_err(|e| e.to_string())? else {
        return Ok(false);
    };
    while end > 0 {
        let start = line_start(&file, end).map_err(|e| e.to_string())?;
        let mut line = vec![0; (end - start) as usize];
        file.read_exact_at(&mut line, start)
            .map_err(|e| e.to_string())?;
        end = start.saturating_sub(1);
        if line.is_empty() {
            continue;
        }
        let record: RolloutRecord = serde_json::from_slice(&line).map_err(|e| e.to_string())?;
        if record.kind == "compacted" {
            return Ok(record.payload.is_audio_eviction());
        }
    }
    Ok(false)
}
