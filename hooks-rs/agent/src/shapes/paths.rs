use super::model::RunnerPaths;
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;

pub fn is_missing_file(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(libc::ENOENT) | Some(libc::ENOTDIR))
}

pub fn is_no_entry(err: &io::Error) -> bool {
    err.raw_os_error() == Some(libc::ENOENT)
}

pub fn is_directory(path: &str) -> bool {
    fs::metadata(path).map(|m| m.is_dir()).unwrap_or(false)
}

pub fn is_file(path: &str) -> bool {
    fs::metadata(path).map(|m| m.is_file()).unwrap_or(false)
}

pub fn try_current_dir_string() -> io::Result<String> {
    let p = std::env::current_dir()?;
    Ok(String::from_utf8_lossy(p.as_os_str().as_bytes()).into_owned())
}

pub fn normalize_posix_abs(raw: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", parts.join("/"))
    }
}

pub fn try_resolve_single(path: &str) -> io::Result<String> {
    if path.starts_with('/') {
        Ok(normalize_posix_abs(path))
    } else {
        let cwd = try_current_dir_string()?;
        if path.is_empty() {
            Ok(normalize_posix_abs(&cwd))
        } else {
            Ok(normalize_posix_abs(&format!("{cwd}/{path}")))
        }
    }
}

pub fn resolve_single(path: &str) -> String {
    try_resolve_single(path).unwrap_or_else(|_| {
        if path.is_empty() {
            "/".to_string()
        } else {
            normalize_posix_abs(&format!("/{path}"))
        }
    })
}

pub fn try_resolve_from(base: &str, target: &str) -> io::Result<String> {
    if target.starts_with('/') {
        Ok(normalize_posix_abs(target))
    } else if base.starts_with('/') {
        if target.is_empty() {
            Ok(normalize_posix_abs(base))
        } else {
            Ok(normalize_posix_abs(&format!("{base}/{target}")))
        }
    } else {
        let mut combined = try_current_dir_string()?;
        if !base.is_empty() {
            combined.push('/');
            combined.push_str(base);
        }
        if !target.is_empty() {
            combined.push('/');
            combined.push_str(target);
        }
        Ok(normalize_posix_abs(&combined))
    }
}

pub fn resolve_from(base: &str, target: &str) -> String {
    try_resolve_from(base, target).unwrap_or_else(|_| {
        let mut combined = String::new();
        if !base.is_empty() {
            combined.push('/');
            combined.push_str(base);
        }
        if !target.is_empty() {
            combined.push('/');
            combined.push_str(target);
        }
        normalize_posix_abs(&combined)
    })
}

pub fn path_join(base: &str, extra: &str) -> String {
    let raw = match (base.is_empty(), extra.is_empty()) {
        (true, true) => return ".".to_string(),
        (true, false) => extra.to_string(),
        (false, true) => base.to_string(),
        (false, false) => format!("{base}/{extra}"),
    };
    if raw.starts_with('/') {
        normalize_posix_abs(&raw)
    } else {
        let mut parts: Vec<&str> = Vec::new();
        for seg in raw.split('/') {
            match seg {
                "" | "." => {}
                ".." => {
                    if let Some(&last) = parts.last() {
                        if last != ".." {
                            parts.pop();
                            continue;
                        }
                    }
                    parts.push("..");
                }
                other => parts.push(other),
            }
        }
        if parts.is_empty() {
            ".".to_string()
        } else {
            parts.join("/")
        }
    }
}

pub fn path_join3(a: &str, b: &str, c: &str) -> String {
    path_join(&path_join(a, b), c)
}

pub fn path_dirname(path: &str) -> String {
    if path.is_empty() {
        return ".".to_string();
    }
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() {
        return "/".to_string();
    }
    match trimmed.rfind('/') {
        None => ".".to_string(),
        Some(0) => "/".to_string(),
        Some(idx) => {
            let prefix = trimmed[..idx].trim_end_matches('/');
            if prefix.is_empty() {
                "/".to_string()
            } else {
                prefix.to_string()
            }
        }
    }
}

pub fn path_basename(path: &str) -> &str {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() {
        return "";
    }
    match trimmed.rfind('/') {
        None => trimmed,
        Some(idx) => &trimmed[idx + 1..],
    }
}

pub fn path_relative(from: &str, to: &str) -> String {
    let from_abs = resolve_single(from);
    let to_abs = resolve_single(to);
    if from_abs == to_abs {
        return String::new();
    }
    let from_parts: Vec<&str> = from_abs.split('/').filter(|s| !s.is_empty()).collect();
    let to_parts: Vec<&str> = to_abs.split('/').filter(|s| !s.is_empty()).collect();
    let mut common = 0usize;
    while common < from_parts.len()
        && common < to_parts.len()
        && from_parts[common] == to_parts[common]
    {
        common += 1;
    }
    let mut out: Vec<&str> = vec![".."; from_parts.len() - common];
    for part in &to_parts[common..] {
        out.push(part);
    }
    out.join("/")
}

pub fn real_path(path: &str) -> io::Result<String> {
    let canon = fs::canonicalize(path)?;
    Ok(String::from_utf8_lossy(canon.as_os_str().as_bytes()).into_owned())
}

pub fn canonicalize_base_dir(raw_path: &str) -> String {
    let resolved = resolve_single(raw_path);
    real_path(&resolved).unwrap_or(resolved)
}

pub fn getuid() -> u32 {
    unsafe { libc::getuid() }
}

fn passwd_home_dir() -> Option<String> {
    let uid = unsafe { libc::geteuid() };
    let mut buf_len = 1024usize;
    loop {
        let mut pwd = std::mem::MaybeUninit::<libc::passwd>::uninit();
        let mut buf = vec![0u8; buf_len];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        let rc = unsafe {
            libc::getpwuid_r(
                uid,
                pwd.as_mut_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
                &mut result,
            )
        };
        if rc == libc::ERANGE && buf_len < 1024 * 1024 {
            buf_len *= 2;
            continue;
        }
        if rc != 0 || result.is_null() {
            return None;
        }
        let pwd = unsafe { pwd.assume_init() };
        if pwd.pw_dir.is_null() {
            return None;
        }
        let cstr = unsafe { std::ffi::CStr::from_ptr(pwd.pw_dir) };
        let home = String::from_utf8_lossy(cstr.to_bytes()).into_owned();
        return if home.is_empty() { None } else { Some(home) };
    }
}

fn raw_default_home_dir() -> String {
    match std::env::var("HOME") {
        Ok(val) if !val.is_empty() => val,
        _ => passwd_home_dir().unwrap_or_else(|| "/".to_string()),
    }
}

fn expand_home_prefix(raw: &str) -> String {
    if raw == "~" {
        raw_default_home_dir()
    } else if let Some(rest) = raw.strip_prefix("~/") {
        format!("{}/{rest}", raw_default_home_dir())
    } else {
        raw.to_string()
    }
}

pub fn try_resolve_home(home_folder: Option<&str>) -> Result<String, String> {
    let raw = home_folder.filter(|h| !h.is_empty());
    let target = match raw {
        Some(h) => expand_home_prefix(h),
        None => raw_default_home_dir(),
    };
    real_path(&target).map_err(|err| format!("{}: {err}", raw.unwrap_or(&target)))
}

pub fn default_home_dir() -> String {
    try_resolve_home(None).unwrap_or_else(|_| resolve_single(&raw_default_home_dir()))
}

pub fn runner_paths(home_folder: Option<&str>) -> RunnerPaths {
    let home = try_resolve_home(home_folder).unwrap_or_else(|_| match home_folder.filter(|h| !h.is_empty()) {
        Some(h) => resolve_single(&expand_home_prefix(h)),
        None => resolve_single(&raw_default_home_dir()),
    });
    let custom = try_resolve_home(None).map(|d| home != d).unwrap_or(true);
    let state_dir = path_join3(&home, ".agentkit", "state");
    let uid = getuid();
    let default_handoff = format!("/tmp/agentkit-hook-context-{uid}");
    RunnerPaths {
        hooks_dir: path_join3(&home, ".agentkit", "hooks"),
        handoff_dir: if custom {
            path_join(&state_dir, "context")
        } else {
            default_handoff
        },
        state_dir,
        home,
    }
}
