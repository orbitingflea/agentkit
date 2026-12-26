use std::fs;
use std::path::{Path, PathBuf};

use agentkit_hook_common::home::current_home;

/// Expand a leading `~`. Another user's home (`~name`) stays as it is written.
pub(crate) fn expanduser(raw: &str) -> Option<PathBuf> {
    if raw == "~" {
        return current_home();
    }
    match raw.strip_prefix("~/") {
        Some(rest) => Some(current_home()?.join(rest.trim_start_matches('/'))),
        None => Some(PathBuf::from(raw)),
    }
}

/// Follow the links of the part of an absolute path that exists, and add the rest as it is written.
pub(crate) fn real_path(path: &Path) -> PathBuf {
    path.ancestors()
        .find_map(|found| {
            let real = fs::canonicalize(found).ok()?;
            Some(real.join(path.strip_prefix(found).ok()?))
        })
        .unwrap_or_else(|| path.to_path_buf())
}
