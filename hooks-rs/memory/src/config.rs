use std::fs::OpenOptions;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use agentkit_hook_common::home::current_home;

use crate::path_util::{abspath_lexical, expanduser, safe_realpath, safe_realpath_checked};

pub const MAX_CONFIG_BYTES: usize = 1_048_576;

const TOP_KEYS: &[&str] = &[
    "host",
    "paths",
    "runners",
    "profiles",
    "extractor",
    "write_lint",
    "compactor",
    "sources",
];
const HOST_KEYS: &[&str] = &["id", "tag"];
const PATHS_KEYS: &[&str] = &["synced", "synced_url", "local", "state_dir"];
const EXTRACTOR_KEYS: &[&str] = &[
    "profile",
    "launches",
    "delta_tokens_threshold",
    "idle_fallback_seconds",
    "chunk_step_tokens",
    "chunk_overlap_tokens",
    "timeout_seconds",
    "max_concurrency",
    "nudge_on_stop",
];
const SOURCES_KEYS: &[&str] = &["transcript_roots", "repo_root"];

#[derive(Debug)]
pub struct HostConfigError(pub String);

fn default_host_config_path() -> Result<PathBuf, HostConfigError> {
    let xdg = std::env::var("XDG_CONFIG_HOME").unwrap_or_default();
    let trimmed = xdg.trim();
    let base = if !trimmed.is_empty() {
        expanduser(trimmed).ok_or_else(|| HostConfigError("invalid XDG_CONFIG_HOME".into()))?
    } else {
        current_home()
            .ok_or_else(|| HostConfigError("cannot resolve home directory".into()))?
            .join(".config")
    };
    Ok(base.join("agentkit-memory").join("host.toml"))
}

fn read_regular_file_capped(path: &Path) -> Result<Vec<u8>, HostConfigError> {
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .map_err(|e| HostConfigError(format!("cannot open host config: {e}")))?;
    let meta = file
        .metadata()
        .map_err(|e| HostConfigError(format!("cannot stat host config: {e}")))?;
    if !meta.is_file() {
        return Err(HostConfigError("host config is not a regular file".into()));
    }
    let mut buf = Vec::new();
    let limit = (MAX_CONFIG_BYTES as u64) + 1;
    file.by_ref()
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| HostConfigError(format!("cannot read host config: {e}")))?;
    if buf.len() > MAX_CONFIG_BYTES {
        return Err(HostConfigError("host config exceeds size limit".into()));
    }
    Ok(buf)
}

fn reject_unknown_keys(
    table: &toml::Table,
    allowed: &[&str],
    section: &str,
) -> Result<(), HostConfigError> {
    for key in table.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(HostConfigError(format!("unknown key in {section}: {key}")));
        }
    }
    Ok(())
}

fn resolve_config_path(
    val: &toml::Value,
    base_dir: &Path,
    field: &str,
    preserve_leaf_symlink: bool,
) -> Result<PathBuf, HostConfigError> {
    let raw = val
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| HostConfigError(format!("{field} must be a non-empty path string")))?;
    let expanded =
        expanduser(raw).ok_or_else(|| HostConfigError(format!("invalid path in {field}")))?;
    if expanded.is_absolute() {
        return Ok(expanded);
    }
    if preserve_leaf_symlink {
        abspath_lexical(&base_dir.join(expanded))
            .ok_or_else(|| HostConfigError(format!("cannot resolve {field}")))
    } else {
        let (resolved, ok) = safe_realpath_checked(raw, Some(base_dir))
            .ok_or_else(|| HostConfigError(format!("cannot resolve {field}")))?;
        if !ok {
            return Err(HostConfigError(format!("symlink loop in {field}")));
        }
        Ok(resolved)
    }
}

fn is_valid_name(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn is_crockford_letter(c: char) -> bool {
    matches!(
        c,
        'a'..='h' | 'j' | 'k' | 'm' | 'n' | 'p'..='t' | 'v'..='z'
    )
}

fn is_valid_host_tag(tag: &str) -> bool {
    let chars: Vec<char> = tag.chars().collect();
    chars.len() == 2
        && chars
            .iter()
            .all(|&c| c.is_ascii_digit() || is_crockford_letter(c))
        && chars.iter().any(|&c| is_crockford_letter(c))
}

fn validate_host(table: &toml::Table) -> Result<(), HostConfigError> {
    reject_unknown_keys(table, HOST_KEYS, "[host]")?;
    let host_id = table
        .get("id")
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| HostConfigError("host.id must be a non-empty string".into()))?;
    if !is_valid_name(host_id) {
        return Err(HostConfigError(format!("invalid host.id: {host_id}")));
    }
    let tag = table
        .get("tag")
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| HostConfigError("host.tag must be a non-empty string".into()))?;
    if !is_valid_host_tag(tag) {
        return Err(HostConfigError(format!("invalid host.tag: {tag}")));
    }
    Ok(())
}

fn validate_extractor(table: &toml::Table) -> Result<(), HostConfigError> {
    reject_unknown_keys(table, EXTRACTOR_KEYS, "[extractor]")?;
    if let Some(val) = table.get("nudge_on_stop") {
        if !val.is_bool() {
            return Err(HostConfigError(
                "extractor.nudge_on_stop must be a boolean".into(),
            ));
        }
    }
    if let Some(val) = table.get("launches") {
        let arr = val.as_array().ok_or_else(|| {
            HostConfigError("extractor.launches must be a list of strings".into())
        })?;
        for entry in arr {
            if entry.as_str().is_none_or(|s| s.trim().is_empty()) {
                return Err(HostConfigError(
                    "extractor.launches entries must be non-empty strings".into(),
                ));
            }
        }
    }
    if let Some(val) = table.get("idle_fallback_seconds") {
        let ok = match val {
            toml::Value::Integer(i) => *i >= 0,
            toml::Value::Float(f) => f.is_finite() && *f >= 0.0,
            _ => false,
        };
        if !ok {
            return Err(HostConfigError(
                "extractor.idle_fallback_seconds must be a non-negative finite number".into(),
            ));
        }
    }
    if let Some(val) = table.get("delta_tokens_threshold") {
        if !val.as_integer().is_some_and(|i| i >= 1) {
            return Err(HostConfigError(
                "extractor.delta_tokens_threshold must be a positive integer".into(),
            ));
        }
    }
    Ok(())
}

fn validate_sources(table: &toml::Table, base_dir: &Path) -> Result<(), HostConfigError> {
    reject_unknown_keys(table, SOURCES_KEYS, "[sources]")?;
    if let Some(val) = table.get("transcript_roots") {
        let arr = val.as_array().ok_or_else(|| {
            HostConfigError("sources.transcript_roots must be a list of path strings".into())
        })?;
        for entry in arr {
            let _ = resolve_config_path(entry, base_dir, "sources.transcript_roots", false)?;
        }
    }
    if let Some(val) = table.get("repo_root") {
        let _ = resolve_config_path(val, base_dir, "sources.repo_root", false)?;
    }
    Ok(())
}

/// Load and validate v3 `host.toml` matching `agentkit.memory._config.load_host_paths`,
/// returning deduplicated resolved protected roots (`synced`, `local`).
pub fn load_protected_roots(host_config: Option<&Path>) -> Result<Vec<PathBuf>, HostConfigError> {
    let cfg_path = match host_config {
        Some(p) => {
            let s = p
                .to_str()
                .ok_or_else(|| HostConfigError("non-UTF-8 host config path".into()))?;
            expanduser(s).ok_or_else(|| HostConfigError("invalid host config path".into()))?
        }
        None => default_host_config_path()?,
    };
    let raw_bytes = read_regular_file_capped(&cfg_path)?;
    let text = std::str::from_utf8(&raw_bytes)
        .map_err(|e| HostConfigError(format!("invalid UTF-8 in host config: {e}")))?;
    let data: toml::Table = toml::from_str(text)
        .map_err(|e| HostConfigError(format!("invalid TOML in host config: {e}")))?;
    reject_unknown_keys(&data, TOP_KEYS, "host.toml")?;

    let cfg_str = cfg_path
        .to_str()
        .ok_or_else(|| HostConfigError("non-UTF-8 host config path".into()))?;
    let resolved_cfg = safe_realpath(cfg_str, None)
        .ok_or_else(|| HostConfigError("cannot resolve host config path".into()))?;
    let base_dir = resolved_cfg
        .parent()
        .ok_or_else(|| HostConfigError("host config has no parent dir".into()))?;

    if let Some(host_val) = data.get("host") {
        let host_tbl = host_val
            .as_table()
            .ok_or_else(|| HostConfigError("[host] must be a TOML table".into()))?;
        validate_host(host_tbl)?;
    }

    let mut synced: Option<PathBuf> = None;
    let mut local: Option<PathBuf> = None;
    if let Some(paths_val) = data.get("paths") {
        let paths_tbl = paths_val
            .as_table()
            .ok_or_else(|| HostConfigError("[paths] must be a TOML table".into()))?;
        reject_unknown_keys(paths_tbl, PATHS_KEYS, "[paths]")?;
        if let Some(v) = paths_tbl.get("synced") {
            synced = Some(resolve_config_path(v, base_dir, "paths.synced", true)?);
        }
        if let Some(v) = paths_tbl.get("local") {
            local = Some(resolve_config_path(v, base_dir, "paths.local", true)?);
        }
        if let Some(v) = paths_tbl.get("state_dir") {
            let _ = resolve_config_path(v, base_dir, "paths.state_dir", false)?;
        }
    }

    let real_synced = match &synced {
        Some(p) => p.to_str().and_then(|s| safe_realpath(s, None)),
        None => None,
    };
    let real_local = match &local {
        Some(p) => p.to_str().and_then(|s| safe_realpath(s, None)),
        None => None,
    };
    if let (Some(rs), Some(rl)) = (&real_synced, &real_local) {
        if rs == rl {
            return Err(HostConfigError(
                "paths.synced and paths.local must be distinct directories".into(),
            ));
        }
    }

    if let Some(ext_val) = data.get("extractor") {
        let ext_tbl = ext_val
            .as_table()
            .ok_or_else(|| HostConfigError("[extractor] must be a TOML table".into()))?;
        validate_extractor(ext_tbl)?;
    }

    if let Some(src_val) = data.get("sources") {
        let src_tbl = src_val
            .as_table()
            .ok_or_else(|| HostConfigError("[sources] must be a TOML table".into()))?;
        validate_sources(src_tbl, base_dir)?;
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    for root in [real_synced, real_local].into_iter().flatten() {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    Ok(roots)
}
