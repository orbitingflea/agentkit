use agentkit_hook_common::is_missing_file;
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

pub(super) const MAX_HOOK_OUTPUT_BYTES: usize = 1024 * 1024;
const PIPE_GRACE_AFTER_EXIT_MS: u64 = 1000;
const MAX_PIPE_BYTES_PER_POLL: usize = 64 * 1024;

pub(super) fn is_gone(folder: &str) -> bool {
    match fs::metadata(folder) {
        Ok(meta) => !meta.is_dir(),
        Err(err) => is_missing_file(&err),
    }
}

pub(super) fn remove_empty_folder(folder: &str) {
    let _ = fs::remove_dir(folder);
}

pub(super) fn make_empty_folder() -> io::Result<String> {
    // Not TMPDIR, which can name a folder inside a repository.
    let mut template = b"/tmp/agentkit-empty-XXXXXX\0".to_vec();
    let ptr = unsafe { libc::mkdtemp(template.as_mut_ptr().cast::<libc::c_char>()) };
    if ptr.is_null() {
        return Err(io::Error::last_os_error());
    }
    template.pop(); // remove NUL
    let folder = String::from_utf8_lossy(&template).into_owned();
    if let Err(err) = fs::set_permissions(&folder, fs::Permissions::from_mode(0o500)) {
        remove_empty_folder(&folder);
        return Err(err);
    }
    Ok(folder)
}

fn signal_name(sig: i32) -> String {
    match sig {
        libc::SIGHUP => "SIGHUP".to_string(),
        libc::SIGINT => "SIGINT".to_string(),
        libc::SIGQUIT => "SIGQUIT".to_string(),
        libc::SIGILL => "SIGILL".to_string(),
        libc::SIGTRAP => "SIGTRAP".to_string(),
        libc::SIGABRT => "SIGABRT".to_string(),
        libc::SIGBUS => "SIGBUS".to_string(),
        libc::SIGFPE => "SIGFPE".to_string(),
        libc::SIGKILL => "SIGKILL".to_string(),
        libc::SIGUSR1 => "SIGUSR1".to_string(),
        libc::SIGSEGV => "SIGSEGV".to_string(),
        libc::SIGUSR2 => "SIGUSR2".to_string(),
        libc::SIGPIPE => "SIGPIPE".to_string(),
        libc::SIGALRM => "SIGALRM".to_string(),
        libc::SIGTERM => "SIGTERM".to_string(),
        other => other.to_string(),
    }
}

fn set_nonblocking(fd: &OwnedFd) -> io::Result<()> {
    let raw = fd.as_raw_fd();
    let flags = unsafe { libc::fcntl(raw, libc::F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    let rc = unsafe { libc::fcntl(raw, libc::F_SETFL, flags | libc::O_NONBLOCK) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn drain_pipe(
    fd_slot: &mut Option<OwnedFd>,
    buf: &mut Vec<u8>,
    total: &mut usize,
    revents: libc::c_short,
) {
    if (revents & libc::POLLNVAL) != 0 {
        *fd_slot = None;
        return;
    }
    let Some(fd) = fd_slot.as_ref() else {
        return;
    };
    let raw = fd.as_raw_fd();
    let mut tmp = [0u8; 8192];
    let mut drained = 0usize;
    while drained < MAX_PIPE_BYTES_PER_POLL {
        let n = unsafe { libc::read(raw, tmp.as_mut_ptr().cast::<libc::c_void>(), tmp.len()) };
        if n > 0 {
            let n = n as usize;
            if buf.len() < MAX_HOOK_OUTPUT_BYTES {
                let take = (MAX_HOOK_OUTPUT_BYTES - buf.len()).min(n);
                buf.extend_from_slice(&tmp[..take]);
            }
            *total = total.saturating_add(n);
            drained = drained.saturating_add(n);
        } else if n == 0 {
            *fd_slot = None;
            break;
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            if err.kind() == io::ErrorKind::WouldBlock {
                if (revents & libc::POLLERR) != 0 && (revents & libc::POLLIN) == 0 {
                    *fd_slot = None;
                }
                break;
            }
            *fd_slot = None;
            break;
        }
    }
}

pub struct ChildOutcome {
    pub code: Option<i32>,
    pub signal: Option<String>,
    pub stdout: String,
    pub stdout_total: usize,
    pub stderr: String,
    pub spawn_error: Option<String>,
    pub timed_out: bool,
}

pub fn run_child_with_timeout(
    program: &str,
    args: &[&str],
    cwd: Option<&str>,
    stdin: &str,
    timeout_seconds: f64,
) -> ChildOutcome {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(io::Error::last_os_error());
            }
            libc::signal(libc::SIGPIPE, libc::SIG_DFL);
            Ok(())
        });
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return ChildOutcome {
                code: None,
                signal: None,
                stdout: String::new(),
                stdout_total: 0,
                stderr: String::new(),
                spawn_error: Some(err.to_string()),
                timed_out: false,
            };
        }
    };

    let pid = child.id() as libc::pid_t;
    let stdin_bytes = stdin.as_bytes();
    let mut stdin_fd: Option<OwnedFd> = if stdin_bytes.is_empty() {
        drop(child.stdin.take());
        None
    } else {
        child.stdin.take().map(OwnedFd::from)
    };
    let mut stdout_fd: Option<OwnedFd> = child.stdout.take().map(OwnedFd::from);
    let mut stderr_fd: Option<OwnedFd> = child.stderr.take().map(OwnedFd::from);

    if let Some(fd) = &stdin_fd {
        let _ = set_nonblocking(fd);
    }
    if let Some(fd) = &stdout_fd {
        let _ = set_nonblocking(fd);
    }
    if let Some(fd) = &stderr_fd {
        let _ = set_nonblocking(fd);
    }

    let mut stdin_off = 0usize;
    let mut stdout_buf = Vec::new();
    let mut stdout_total = 0usize;
    let mut stderr_buf = Vec::new();
    let mut stderr_total = 0usize;

    let outer_deadline = Instant::now() + Duration::from_secs_f64(timeout_seconds);
    let mut reaped: Option<ExitStatus> = None;
    let mut grace_deadline: Option<Instant> = None;
    let mut timed_out = false;

    while reaped.is_none() || stdout_fd.is_some() || stderr_fd.is_some() {
        let now = Instant::now();
        if reaped.is_none() && now >= outer_deadline {
            timed_out = true;
            // Send SIGKILL to the child's process group strictly before reaping.
            let kill_rc = unsafe { libc::kill(-pid, libc::SIGKILL) };
            if kill_rc != 0 {
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                }
            }
            drop(stdin_fd.take());
            drop(stdout_fd.take());
            drop(stderr_fd.take());
            let _ = child.wait();
            break;
        }
        if let Some(gd) = grace_deadline {
            if now >= gd {
                drop(stdin_fd.take());
                drop(stdout_fd.take());
                drop(stderr_fd.take());
                break;
            }
        }

        let active_deadline = grace_deadline.unwrap_or(outer_deadline);
        let remaining_ms = active_deadline
            .saturating_duration_since(now)
            .as_millis()
            .min(i32::MAX as u128) as i32;
        let poll_timeout = if reaped.is_none() {
            remaining_ms.min(20)
        } else {
            remaining_ms
        };

        let mut pollfds: [libc::pollfd; 3] = unsafe { std::mem::zeroed() };
        let mut nfds = 0usize;
        let mut idx_in: Option<usize> = None;
        let mut idx_out: Option<usize> = None;
        let mut idx_err: Option<usize> = None;

        if let Some(fd) = &stdin_fd {
            idx_in = Some(nfds);
            pollfds[nfds] = libc::pollfd {
                fd: fd.as_raw_fd(),
                events: libc::POLLOUT,
                revents: 0,
            };
            nfds += 1;
        }
        if let Some(fd) = &stdout_fd {
            idx_out = Some(nfds);
            pollfds[nfds] = libc::pollfd {
                fd: fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            nfds += 1;
        }
        if let Some(fd) = &stderr_fd {
            idx_err = Some(nfds);
            pollfds[nfds] = libc::pollfd {
                fd: fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            nfds += 1;
        }

        if nfds > 0 {
            let rc =
                unsafe { libc::poll(pollfds.as_mut_ptr(), nfds as libc::nfds_t, poll_timeout) };
            if rc > 0 {
                if let Some(i) = idx_in {
                    let rev = pollfds[i].revents;
                    if (rev & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                        stdin_fd = None;
                    } else if (rev & libc::POLLOUT) != 0 {
                        if let Some(fd) = &stdin_fd {
                            let raw = fd.as_raw_fd();
                            let mut written = 0usize;
                            while written < MAX_PIPE_BYTES_PER_POLL {
                                if stdin_off >= stdin_bytes.len() {
                                    stdin_fd = None;
                                    break;
                                }
                                let rem = MAX_PIPE_BYTES_PER_POLL - written;
                                let slice = &stdin_bytes[stdin_off..];
                                let slice = &slice[..slice.len().min(rem)];
                                let n = unsafe {
                                    libc::write(
                                        raw,
                                        slice.as_ptr().cast::<libc::c_void>(),
                                        slice.len(),
                                    )
                                };
                                if n > 0 {
                                    let n = n as usize;
                                    stdin_off += n;
                                    written += n;
                                    if stdin_off >= stdin_bytes.len() {
                                        stdin_fd = None;
                                        break;
                                    }
                                } else if n == 0 {
                                    stdin_fd = None;
                                    break;
                                } else {
                                    let err = io::Error::last_os_error();
                                    if err.raw_os_error() == Some(libc::EINTR) {
                                        continue;
                                    }
                                    if err.kind() == io::ErrorKind::WouldBlock {
                                        break;
                                    }
                                    stdin_fd = None;
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some(i) = idx_out {
                    let rev = pollfds[i].revents;
                    if rev != 0 {
                        drain_pipe(&mut stdout_fd, &mut stdout_buf, &mut stdout_total, rev);
                    }
                }
                if let Some(i) = idx_err {
                    let rev = pollfds[i].revents;
                    if rev != 0 {
                        drain_pipe(&mut stderr_fd, &mut stderr_buf, &mut stderr_total, rev);
                    }
                }
            }
        } else if reaped.is_none() && poll_timeout > 0 {
            std::thread::sleep(Duration::from_millis(poll_timeout as u64));
        }

        if reaped.is_none() {
            if let Ok(Some(status)) = child.try_wait() {
                reaped = Some(status);
                stdin_fd = None;
                grace_deadline =
                    Some(Instant::now() + Duration::from_millis(PIPE_GRACE_AFTER_EXIT_MS));
            }
        }
    }

    ChildOutcome {
        code: reaped.and_then(|s| s.code()),
        signal: reaped.and_then(|s| s.signal()).map(signal_name),
        stdout: String::from_utf8_lossy(&stdout_buf).into_owned(),
        stdout_total,
        stderr: String::from_utf8_lossy(&stderr_buf).into_owned(),
        spawn_error: None,
        timed_out,
    }
}
