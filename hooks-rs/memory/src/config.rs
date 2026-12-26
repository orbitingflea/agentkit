use std::fs;
use std::path::{Path, PathBuf};

use agentkit_hook_common::home::current_home;
use agentkit_hook_common::t3::normalize_posix_abs;

use crate::path_util::{expanduser, real_path};

fn host_config_path() -> Option<PathBuf> {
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
    let absolute = base_dir.join(expanduser(raw)?);
    Some(real_path(Path::new(&normalize_posix_abs(
        absolute.to_str()?,
    ))))
}

/// Return the resolved `paths.synced` and `paths.local` folders of `host.toml`.
/// The memory CLI validates the rest of the file; the guard protects every folder it can resolve.
pub(crate) fn load_protected_roots() -> Option<Vec<PathBuf>> {
    let cfg_path = host_config_path()?;
    let data: toml::Table = toml::from_str(&fs::read_to_string(&cfg_path).ok()?).ok()?;
    let paths = data.get("paths")?.as_table()?;
    let real_config = real_path(&cfg_path);
    let base_dir = real_config.parent()?;
    let roots = ["synced", "local"]
        .into_iter()
        .filter_map(|key| resolve_root(paths.get(key)?.as_str()?, base_dir))
        .collect();
    Some(roots)
}
