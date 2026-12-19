use std::io;
use std::time::Duration;

const STDOUT_RETRY_MS: u64 = 5;
const STDOUT_WAIT_MS: u64 = 30_000;

pub fn read_stdin() -> String {
    let mut bytes = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = unsafe { libc::read(0, buf.as_mut_ptr().cast::<libc::c_void>(), buf.len()) };
        if n > 0 {
            bytes.extend_from_slice(&buf[..n as usize]);
        } else if n == 0 {
            break;
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break;
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Reads stdin up to `limit + 1` bytes so downstream validation detects oversize input without unbounded reads.
pub fn read_stdin_up_to(limit: usize) -> String {
    let max_read = limit.saturating_add(1);
    let mut bytes = Vec::new();
    let mut buf = [0u8; 8192];
    while bytes.len() < max_read {
        let want = (max_read - bytes.len()).min(buf.len());
        let n = unsafe { libc::read(0, buf.as_mut_ptr().cast::<libc::c_void>(), want) };
        if n > 0 {
            bytes.extend_from_slice(&buf[..n as usize]);
        } else if n == 0 {
            break;
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break;
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub fn write_bytes_to_stdout(data: &[u8]) -> bool {
    write_all_fd(1, data)
}

pub fn write_all_fd(fd: libc::c_int, data: &[u8]) -> bool {
    let mut offset = 0usize;
    let mut waited_ms = 0u64;
    while offset < data.len() {
        let n = unsafe {
            libc::write(
                fd,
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
