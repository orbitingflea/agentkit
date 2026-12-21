use crate::shapes::{
    or_logged, parse_json_lenient_surrogates, string_or, JsonObject, RunnerPaths,
};
use agentkit_hook_common::is_missing_file;
use serde_json::Value;
use std::ffi::CString;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

const AGY_STOP_CONTINUED_MARK: &str = "Stop hook blocked termination";
const TRANSCRIPT_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub(super) struct AgyStep {
    pub(super) index: i64,
    pub(super) step_type: String,
    source: String,
    content: String,
    has_tool_calls: bool,
}

struct LinesFromEnd {
    fd: OwnedFd,
    position: u64,
    rest: Vec<u8>,
    buffered: Vec<String>,
    done: bool,
}

impl LinesFromEnd {
    fn new(fd: OwnedFd, size: u64) -> Self {
        Self {
            fd,
            position: size,
            rest: Vec::new(),
            buffered: Vec::new(),
            done: false,
        }
    }

    fn read_chunk(&mut self) -> io::Result<()> {
        if self.position == 0 {
            self.done = true;
            if !self.rest.is_empty() {
                let line = String::from_utf8_lossy(&self.rest).into_owned();
                self.rest.clear();
                self.buffered.push(line);
            }
            return Ok(());
        }
        let size = (TRANSCRIPT_CHUNK_BYTES as u64).min(self.position) as usize;
        self.position -= size as u64;
        let mut chunk = vec![0u8; size];
        let mut read_total = 0usize;
        while read_total < size {
            let n = unsafe {
                libc::pread(
                    self.fd.as_raw_fd(),
                    chunk[read_total..].as_mut_ptr().cast::<libc::c_void>(),
                    size - read_total,
                    (self.position + read_total as u64) as libc::off_t,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                chunk.truncate(read_total);
                break;
            }
            read_total += n as usize;
        }
        let mut data = chunk;
        data.extend_from_slice(&self.rest);
        let mut line_end = data.len();
        let mut lines = Vec::new();
        let mut scan = data.len();
        while scan > 0 {
            if let Some(rel) = data[..scan].iter().rposition(|&b| b == b'\n') {
                if line_end > rel + 1 {
                    lines.push(String::from_utf8_lossy(&data[rel + 1..line_end]).into_owned());
                }
                line_end = rel;
                scan = rel;
            } else {
                break;
            }
        }
        self.rest = data[..line_end].to_vec();
        // Store reversed so `pop()` yields newest line first.
        lines.reverse();
        self.buffered = lines;
        Ok(())
    }
}

impl Iterator for LinesFromEnd {
    type Item = io::Result<String>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(line) = self.buffered.pop() {
                return Some(Ok(line));
            }
            if self.done {
                return None;
            }
            if let Err(err) = self.read_chunk() {
                self.done = true;
                return Some(Err(err));
            }
        }
    }
}

pub(super) struct AgyStepsFromEnd {
    lines: LinesFromEnd,
    error: Option<io::Error>,
}

impl Iterator for AgyStepsFromEnd {
    type Item = AgyStep;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            match self.lines.next()? {
                Ok(line) => {
                    let Ok(Value::Object(step)) = parse_json_lenient_surrogates(&line) else {
                        continue;
                    };
                    let Some(index) = step.get("step_index").and_then(|v| {
                        v.as_i64()
                            .or_else(|| v.as_f64().filter(|f| f.is_finite()).map(|f| f as i64))
                    }) else {
                        continue;
                    };
                    let has_tool_calls = step
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .is_some_and(|a| !a.is_empty());
                    return Some(AgyStep {
                        index,
                        step_type: string_or(step.get("type"), "").to_string(),
                        source: string_or(step.get("source"), "").to_string(),
                        content: string_or(step.get("content"), "").to_string(),
                        has_tool_calls,
                    });
                }
                Err(err) => {
                    self.error = Some(err);
                    return None;
                }
            }
        }
    }
}

fn try_from_agy_transcript<T, F>(
    transcript_path: Option<&str>,
    read: F,
) -> Result<Option<T>, String>
where
    F: FnOnce(&mut AgyStepsFromEnd) -> T,
{
    let Some(path) = transcript_path else {
        return Ok(None);
    };
    let c_path = CString::new(path.as_bytes()).map_err(|e| e.to_string())?;
    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK) };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if is_missing_file(&err) {
            return Ok(None);
        }
        return Err(err.to_string());
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    if unsafe { libc::fstat(owned.as_raw_fd(), st.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error().to_string());
    }
    let st = unsafe { st.assume_init() };
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Ok(None);
    }
    let size = st.st_size.max(0) as u64;
    let mut iter = AgyStepsFromEnd {
        lines: LinesFromEnd::new(owned, size),
        error: None,
    };
    let result = read(&mut iter);
    if let Some(err) = iter.error {
        return Err(err.to_string());
    }
    Ok(Some(result))
}

pub(super) fn from_agy_transcript<T, F>(
    transcript_path: Option<&str>,
    paths: &RunnerPaths,
    record: JsonObject,
    read: F,
) -> Option<T>
where
    F: FnOnce(&mut AgyStepsFromEnd) -> T,
{
    or_logged(
        paths,
        record,
        "the agy transcript could not be read",
        || try_from_agy_transcript(transcript_path, read),
        None,
    )
}

pub(super) fn agy_steps_after(from_end: &mut AgyStepsFromEnd, cursor: Option<i64>) -> Vec<AgyStep> {
    let mut steps = Vec::new();
    for step in from_end {
        if let Some(c) = cursor {
            if step.index <= c {
                break;
            }
        }
        let is_user_input = step.step_type == "USER_INPUT";
        steps.push(step);
        if cursor.is_none() && is_user_input {
            break;
        }
    }
    steps
}

pub(super) fn agy_turn_end(from_end: &mut AgyStepsFromEnd) -> (String, bool) {
    let mut message: Option<String> = None;
    for step in from_end {
        if step.step_type == "USER_INPUT" {
            break;
        }
        if step.step_type == "SYSTEM_MESSAGE" && step.content.contains(AGY_STOP_CONTINUED_MARK) {
            return (message.unwrap_or_default(), true);
        }
        if message.is_none() && step.source == "MODEL" && step.step_type == "PLANNER_RESPONSE" {
            message = Some(if step.has_tool_calls {
                String::new()
            } else {
                step.content
            });
        }
    }
    (message.unwrap_or_default(), false)
}
