use std::io::{self, Read};
use std::time::Duration;

const STDOUT_RETRY_MS: u64 = 5;
const STDOUT_WAIT_MS: u64 = 30_000;

/// Reads stdin to its end, or one byte more than `limit`, so that the caller can see an oversize input.
pub fn read_stdin(limit: Option<usize>) -> String {
    let max_read = limit.map_or(u64::MAX, |limit| limit as u64 + 1);
    let mut bytes = Vec::new();
    // A failed read keeps the bytes before it.
    let _ = io::stdin().lock().take(max_read).read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).into_owned()
}

pub fn write_bytes_to_stdout(data: &[u8]) -> bool {
    let mut offset = 0usize;
    let mut waited_ms = 0u64;
    while offset < data.len() {
        let n = unsafe {
            libc::write(
                1,
                data[offset..].as_ptr().cast::<libc::c_void>(),
                data.len() - offset,
            )
        };
        if n > 0 {
            offset += n as usize;
        } else if n == 0 {
            return false;
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            if err.kind() == io::ErrorKind::WouldBlock {
                if waited_ms >= STDOUT_WAIT_MS {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(STDOUT_RETRY_MS));
                waited_ms += STDOUT_RETRY_MS;
            } else {
                return false;
            }
        }
    }
    true
}

pub fn ignore_sigpipe() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
}
