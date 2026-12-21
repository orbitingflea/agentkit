use std::ffi::CStr;
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

fn passwd_home_for_uid(uid: libc::uid_t) -> Option<PathBuf> {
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
        let dir_ptr = unsafe { (*result).pw_dir };
        if dir_ptr.is_null() {
            return None;
        }
        let bytes = unsafe { CStr::from_ptr(dir_ptr) }.to_bytes();
        if bytes.is_empty() {
            return None;
        }
        return Some(PathBuf::from(std::ffi::OsStr::from_bytes(bytes)));
    }
}

/// Resolve the current user's home directory from `HOME` or the passwd database.
pub fn current_home() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home));
        }
    }
    let uid = unsafe { libc::geteuid() };
    passwd_home_for_uid(uid)
}
