use std::collections::HashMap;
use std::ffi::{CString, OsStr, OsString};
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};

fn passwd_home_for_uid() -> Option<PathBuf> {
    let uid = unsafe { libc::getuid() };
    let mut buf_len = 1024usize;
    loop {
        let mut pwd = std::mem::MaybeUninit::<libc::passwd>::uninit();
        let mut buf = vec![0u8; buf_len];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        // SAFETY: getpwuid_r is thread-safe and writes into caller-owned pwd/buf.
        let rc = unsafe {
            libc::getpwuid_r(
                uid,
                pwd.as_mut_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
                &mut result,
            )
        };
        if rc == libc::ERANGE && buf_len < 65_536 {
            buf_len *= 2;
            continue;
        }
        if rc != 0 || result.is_null() {
            return None;
        }
        // SAFETY: result is non-null and points to initialized pwd backed by buf.
        let dir_ptr = unsafe { (*result).pw_dir };
        if dir_ptr.is_null() {
            return None;
        }
        let cstr = unsafe { std::ffi::CStr::from_ptr(dir_ptr) };
        if cstr.to_bytes().is_empty() {
            return None;
        }
        return Some(PathBuf::from(OsStr::from_bytes(cstr.to_bytes())));
    }
}

fn passwd_home_for_user(user: &str) -> Option<PathBuf> {
    let cname = CString::new(user).ok()?;
    let mut buf_len = 1024usize;
    loop {
        let mut pwd = std::mem::MaybeUninit::<libc::passwd>::uninit();
        let mut buf = vec![0u8; buf_len];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        // SAFETY: getpwnam_r is thread-safe and writes into caller-owned pwd/buf.
        let rc = unsafe {
            libc::getpwnam_r(
                cname.as_ptr(),
                pwd.as_mut_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
                &mut result,
            )
        };
        if rc == libc::ERANGE && buf_len < 65_536 {
            buf_len *= 2;
            continue;
        }
        if rc != 0 || result.is_null() {
            return None;
        }
        // SAFETY: result is non-null and points to initialized pwd backed by buf.
        let dir_ptr = unsafe { (*result).pw_dir };
        if dir_ptr.is_null() {
            return None;
        }
        let cstr = unsafe { std::ffi::CStr::from_ptr(dir_ptr) };
        if cstr.to_bytes().is_empty() {
            return None;
        }
        return Some(PathBuf::from(OsStr::from_bytes(cstr.to_bytes())));
    }
}

pub fn current_home() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home));
        }
    }
    passwd_home_for_uid()
}

/// Expand leading `~` or `~user`, matching Python's `Path(raw).expanduser()`.
pub fn expanduser(raw: &str) -> Option<PathBuf> {
    if raw.contains('\0') {
        return None;
    }
    if raw == "~" {
        return current_home();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        let home = current_home()?;
        let rest = rest.trim_start_matches('/');
        return Some(if rest.is_empty() {
            home
        } else {
            home.join(rest)
        });
    }
    if let Some(after_tilde) = raw.strip_prefix('~') {
        let (user, rest) = match after_tilde.find('/') {
            Some(idx) => (&after_tilde[..idx], Some(&after_tilde[idx + 1..])),
            None => (after_tilde, None),
        };
        if user.is_empty() {
            return current_home();
        }
        let home = passwd_home_for_user(user)?;
        return Some(match rest.map(|r| r.trim_start_matches('/')) {
            Some(r) if !r.is_empty() => home.join(r),
            _ => home,
        });
    }
    Some(PathBuf::from(raw))
}

/// Lexical normalization matching Python's `os.path.abspath` (does not follow symlinks).
pub fn abspath_lexical(path: &Path) -> Option<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut parts: Vec<OsString> = Vec::new();
    for comp in abs.components() {
        match comp {
            Component::RootDir => parts.clear(),
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop();
            }
            Component::Normal(c) => parts.push(c.to_os_string()),
            Component::Prefix(_) => {}
        }
    }
    let mut out = PathBuf::from("/");
    for part in parts {
        out.push(part);
    }
    Some(out)
}

fn join_realpath(
    mut path: PathBuf,
    rest: &Path,
    seen: &mut HashMap<PathBuf, Option<PathBuf>>,
) -> (PathBuf, bool) {
    let mut components: Vec<OsString> = Vec::new();
    for comp in rest.components() {
        match comp {
            Component::RootDir => {
                path = PathBuf::from("/");
            }
            Component::CurDir => {}
            Component::ParentDir => components.push(OsString::from("..")),
            Component::Normal(c) => components.push(c.to_os_string()),
            Component::Prefix(_) => {}
        }
    }

    let mut idx = 0usize;
    while idx < components.len() {
        let name = &components[idx];
        idx += 1;
        if name == ".." {
            path.pop();
            continue;
        }
        let newpath = path.join(name);
        let is_symlink = match fs::symlink_metadata(&newpath) {
            Ok(meta) => meta.file_type().is_symlink(),
            Err(_) => {
                path = newpath;
                continue;
            }
        };
        if !is_symlink {
            path = newpath;
            continue;
        }
        if let Some(cached) = seen.get(&newpath) {
            match cached {
                Some(resolved) => {
                    path = resolved.clone();
                    continue;
                }
                None => {
                    // Symlink loop: match Python os.path.realpath(strict=False).
                    let mut tail = newpath;
                    for rem in &components[idx..] {
                        if rem == ".." {
                            tail.pop();
                        } else {
                            tail.push(rem);
                        }
                    }
                    return (tail, false);
                }
            }
        }
        seen.insert(newpath.clone(), None);
        let target = match fs::read_link(&newpath) {
            Ok(t) => t,
            Err(_) => {
                path = newpath;
                continue;
            }
        };
        let start = if target.is_absolute() {
            PathBuf::from("/")
        } else {
            path.clone()
        };
        let (resolved, ok) = join_realpath(start, &target, seen);
        if !ok {
            let mut tail = resolved;
            for rem in &components[idx..] {
                if rem == ".." {
                    tail.pop();
                } else {
                    tail.push(rem);
                }
            }
            return (tail, false);
        }
        seen.insert(newpath, Some(resolved.clone()));
        path = resolved;
    }

    (path, true)
}

/// Resolve a user-supplied path fail-safely, matching Python's `safe_realpath`.
pub fn safe_realpath(raw: &str, base_dir: Option<&Path>) -> Option<PathBuf> {
    let (resolved, _) = safe_realpath_checked(raw, base_dir)?;
    Some(resolved)
}

/// Resolve a path and report whether symlink resolution completed without a cycle.
pub fn safe_realpath_checked(raw: &str, base_dir: Option<&Path>) -> Option<(PathBuf, bool)> {
    let expanded = expanduser(raw)?;
    let target = if expanded.is_absolute() {
        expanded
    } else if let Some(base) = base_dir {
        base.join(expanded)
    } else {
        std::env::current_dir().ok()?.join(expanded)
    };
    let mut seen: HashMap<PathBuf, Option<PathBuf>> = HashMap::new();
    Some(join_realpath(PathBuf::from("/"), &target, &mut seen))
}
