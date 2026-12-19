use super::{
    DEFAULT_INBOX_DEADLINE_MS, FLIGHT, LEDGER, TARGET_FILE, UNREAD_TTL_MS, WAKE_FILE,
    WAKE_GRACE_TTL_MS,
};
use crate::shapes::path_basename;

pub fn stamp(ms: i64) -> String {
    format!("{ms:015}")
}

fn is_ascii_digits(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedMessageName {
    pub posted_ms: i64,
    pub sequence: u32,
    pub deadline_ms: Option<i64>,
    pub wake_at_ms: Option<i64>,
}

/// Parses `<posted15>-<seq6>-<rand12>[-<deadline15|none>[-<wakeAt15|none>]].msg`.
pub fn parse_message_name(name: &str) -> Option<ParsedMessageName> {
    let stem = name.strip_suffix(".msg")?;
    let parts: Vec<&str> = stem.split('-').collect();
    if !(3..=5).contains(&parts.len()) {
        return None;
    }
    if !is_ascii_digits(parts[0], 15)
        || !is_ascii_digits(parts[1], 6)
        || !is_lower_hex(parts[2], 12)
    {
        return None;
    }
    let posted_ms = parts[0].parse::<i64>().ok()?;
    let sequence = parts[1].parse::<u32>().ok()?;

    let deadline_ms = match parts.get(3).copied() {
        None => Some(posted_ms + DEFAULT_INBOX_DEADLINE_MS),
        Some("none") => None,
        Some(d) if is_ascii_digits(d, 15) => Some(d.parse::<i64>().ok()?),
        Some(_) => return None,
    };

    let wake_at_ms = match parts.get(4).copied() {
        None | Some("none") => None,
        Some(w) if is_ascii_digits(w, 15) => Some(w.parse::<i64>().ok()?),
        Some(_) => return None,
    };

    Some(ParsedMessageName {
        posted_ms,
        sequence,
        deadline_ms,
        wake_at_ms,
    })
}

/// Matches `^delivered-(\d{15})-[^/]*\.txt$` and returns the timestamp in ms.
pub fn parse_delivered_name(name: &str) -> Option<i64> {
    if name.contains('/') {
        return None;
    }
    let rest = name.strip_prefix("delivered-")?.strip_suffix(".txt")?;
    if rest.len() < 16 || rest.as_bytes()[15] != b'-' {
        return None;
    }
    let ts = &rest[..15];
    if !is_ascii_digits(ts, 15) {
        return None;
    }
    ts.parse::<i64>().ok()
}

/// Matches `^\.claiming\.(\d{15})-(\d{15}-\d{6}-[0-9a-f]{12}\.msg)\.`.
pub(super) fn parse_legacy_claim(name: &str) -> Option<(i64, &str)> {
    let rest = name.strip_prefix(".claiming.")?;
    if rest.len() < 16 || rest.as_bytes()[15] != b'-' {
        return None;
    }
    let claim_ts_str = &rest[..15];
    if !is_ascii_digits(claim_ts_str, 15) {
        return None;
    }
    let claim_ms = claim_ts_str.parse::<i64>().ok()?;
    let after = &rest[16..];
    // 15 + 1 + 6 + 1 + 12 + 4 = 39 bytes for `<15>-<6>-<12>.msg` followed by `.`
    if after.len() < 40 || after.as_bytes()[39] != b'.' {
        return None;
    }
    let msg_name = &after[..39];
    let stem = msg_name.strip_suffix(".msg")?;
    let parts: Vec<&str> = stem.split('-').collect();
    if parts.len() != 3
        || !is_ascii_digits(parts[0], 15)
        || !is_ascii_digits(parts[1], 6)
        || !is_lower_hex(parts[2], 12)
    {
        return None;
    }
    Some((claim_ms, msg_name))
}

/// Matches `^\.lock\.(\d+)\.(\d+)\.[0-9a-f]{12}$`.
pub(super) fn parse_legacy_lock(name: &str) -> Option<(i32, u64)> {
    let rest = name.strip_prefix(".lock.")?;
    let parts: Vec<&str> = rest.split('.').collect();
    if parts.len() != 3 {
        return None;
    }
    if parts[0].is_empty()
        || !parts[0].bytes().all(|b| b.is_ascii_digit())
        || parts[1].is_empty()
        || !parts[1].bytes().all(|b| b.is_ascii_digit())
        || !is_lower_hex(parts[2], 12)
    {
        return None;
    }
    let pid = parts[0].parse::<i32>().ok()?;
    let start = parts[1].parse::<u64>().ok()?;
    Some((pid, start))
}

/// Matches `^\.draining\.(.+\.msg)\.(\d+)$` where the middle capture is a valid message name.
pub(super) fn parse_draining_file(name: &str) -> Option<&str> {
    let rest = name.strip_prefix(".draining.")?;
    let (msg_name, pid_str) = rest.rsplit_once('.')?;
    if pid_str.is_empty() || !pid_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    parse_message_name(msg_name)?;
    Some(msg_name)
}

pub fn is_temp_file(name: &str) -> bool {
    name.starts_with(".posting.")
        || name.starts_with(".flight.")
        || name.starts_with(".ledger.")
        || name.starts_with(".target.")
        || name.starts_with(".wake.")
}

pub fn inbox_deadline(message_path: &str) -> Option<i64> {
    parse_message_name(path_basename(message_path))?.deadline_ms
}

pub fn inbox_wake_at(message_path: &str) -> Option<i64> {
    parse_message_name(path_basename(message_path))?.wake_at_ms
}

pub fn parsed_message_expire_at(parsed: ParsedMessageName) -> i64 {
    match parsed.wake_at_ms {
        None => parsed.posted_ms + UNREAD_TTL_MS,
        Some(wake_at) => (parsed.posted_ms + UNREAD_TTL_MS).max(wake_at + WAKE_GRACE_TTL_MS),
    }
}

pub fn message_expire_at(name: &str) -> Option<i64> {
    parse_message_name(name).map(parsed_message_expire_at)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyKind<'a> {
    Claim { claim_ms: i64, original: &'a str },
    Lock { pid: i32, start: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entry<'a> {
    Message {
        name: &'a str,
        parsed: ParsedMessageName,
    },
    Delivered {
        name: &'a str,
        at_ms: i64,
    },
    Flight,
    Ledger,
    Wake,
    Target,
    Temp(&'a str),
    Draining {
        name: &'a str,
        original: &'a str,
    },
    Legacy {
        name: &'a str,
        kind: LegacyKind<'a>,
    },
    Stray(&'a str),
}

impl Entry<'_> {
    pub fn metadata_file_name(&self) -> Option<&'static str> {
        match self {
            Entry::Ledger => Some(LEDGER),
            Entry::Wake => Some(WAKE_FILE),
            Entry::Target => Some(TARGET_FILE),
            _ => None,
        }
    }
}

pub fn classify_entry(name: &str) -> Entry<'_> {
    if name == FLIGHT {
        return Entry::Flight;
    }
    if name == LEDGER {
        return Entry::Ledger;
    }
    if name == WAKE_FILE {
        return Entry::Wake;
    }
    if name == TARGET_FILE {
        return Entry::Target;
    }
    if let Some(parsed) = parse_message_name(name) {
        return Entry::Message { name, parsed };
    }
    if let Some(at_ms) = parse_delivered_name(name) {
        return Entry::Delivered { name, at_ms };
    }
    if let Some(original) = parse_draining_file(name) {
        return Entry::Draining { name, original };
    }
    if let Some((claim_ms, original)) = parse_legacy_claim(name) {
        return Entry::Legacy {
            name,
            kind: LegacyKind::Claim { claim_ms, original },
        };
    }
    if let Some((pid, start)) = parse_legacy_lock(name) {
        return Entry::Legacy {
            name,
            kind: LegacyKind::Lock { pid, start },
        };
    }
    if is_temp_file(name) {
        return Entry::Temp(name);
    }
    Entry::Stray(name)
}

pub fn classify_entries(names: &[String]) -> Vec<Entry<'_>> {
    names.iter().map(|name| classify_entry(name)).collect()
}

pub(super) fn is_overdue(name: &str, now_ms: i64) -> bool {
    parse_message_name(name)
        .and_then(|p| p.deadline_ms)
        .is_some_and(|d| now_ms >= d)
}

pub fn unread_names(names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = names
        .iter()
        .filter(|name| parse_message_name(name).is_some())
        .cloned()
        .collect();
    out.sort();
    out
}
