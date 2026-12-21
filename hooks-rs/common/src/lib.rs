pub mod home;
pub mod json;
pub mod modules;

use std::io;

pub fn is_missing_file(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(libc::ENOENT) | Some(libc::ENOTDIR))
}
