use std::fs;
use std::path::{Path, PathBuf};

use agentkit_hook_common::home::current_home;

use crate::path_util::{abspath_lexical, expanduser, safe_realpath};

fn default_host_config_path() -> Option<PathBuf> {
    let xdg = std::env::var("XDG_CONFIG_HOME").unwrap_or_default();
    let trimmed = xdg.trim();
    let base = if trimmed.is_empty() {
        current_home()?.join(".config")
    } else {
        expanduser(trimmed)?
    };
    Some(base.join("agentkit-memory").join("host.toml"))
}

fn resolve_root(raw: &str, base_dir: &Path) -> Option<PathBuf> {
    if raw.trim().is_empty() {
        return None;
    }
    let expanded = expanduser(raw)?;
    let absolute = if expanded.is_absolute() {
        expanded
    } else {
        abspath_lexical(&base_dir.join(expanded))?
    };
    safe_realpath(absolute.to_str()?, None)
}

/// Return the resolved `paths.synced` and `paths.local` folders of `host.toml`.
/// The memory CLI validates the rest of the file; the guard protects every folder it can resolve.
pub fn load_protected_roots(host_config: Option<&Path>) -> Option<Vec<PathBuf>> {
    let cfg_path = match host_config {
        Some(path) => expanduser(path.to_str()?)?,
        None => default_host_config_path()?,
    };
    let data: toml::Table = toml::from_str(&fs::read_to_string(&cfg_path).ok()?).ok()?;
    let paths = data.get("paths")?.as_table()?;
    let resolved_cfg = safe_realpath(cfg_path.to_str()?, None)?;
    let base_dir = resolved_cfg.parent()?;
    let roots = ["synced", "local"]
        .into_iter()
        .filter_map(|key| resolve_root(paths.get(key)?.as_str()?, base_dir))
        .collect();
    Some(roots)
}
