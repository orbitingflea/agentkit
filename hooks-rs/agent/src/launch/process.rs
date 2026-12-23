use super::argv::{
    is_agent_process, is_t3_launcher_proxy, is_t3_server_process, program_name, runs_agy_acp,
};
use crate::shapes::Agent;
use agentkit_hook_common::t3::js_trim;
#[cfg(target_os = "linux")]
use std::fs;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessEntry {
    pub pid: i32,
    pub ppid: i32,
    pub argv: Vec<String>,
}

const PASS_THROUGH: [&str; 10] = [
    "sh", "bash", "dash", "zsh", "ksh", "fish", "env", "timeout", "nice", "nohup",
];
pub const MAX_ANCESTORS: usize = 8;

/// Pure parser for macOS `KERN_PROCARGS2` buffer (unit-tested on all platforms).
pub fn parse_macos_procargs2(buf: &[u8]) -> Option<Vec<String>> {
    if buf.len() < 4 {
        return None;
    }
    let argc = i32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if argc <= 0 {
        return None;
    }
    let mut pos = 4usize;
    // Skip exec_path.
    while pos < buf.len() && buf[pos] != 0 {
        pos += 1;
    }
    // Skip trailing NUL padding after exec_path.
    while pos < buf.len() && buf[pos] == 0 {
        pos += 1;
    }
    let mut argv = Vec::with_capacity(argc as usize);
    for _ in 0..argc {
        if pos >= buf.len() {
            break;
        }
        let end = buf[pos..]
            .iter()
            .position(|&b| b == 0)
            .map(|rel| pos + rel)
            .unwrap_or(buf.len());
        argv.push(String::from_utf8_lossy(&buf[pos..end]).into_owned());
        pos = end.saturating_add(1);
    }
    if argv.is_empty() {
        None
    } else {
        Some(argv)
    }
}

pub fn parse_linux_cmdline(raw: &[u8]) -> Vec<String> {
    let mut parts: Vec<String> = raw
        .split(|&b| b == 0)
        .map(|slice| String::from_utf8_lossy(slice).into_owned())
        .collect();
    if parts.last().is_some_and(String::is_empty) {
        parts.pop();
    }
    parts
}

pub fn parse_linux_stat_ppid(raw: &[u8]) -> Option<i32> {
    let text = String::from_utf8_lossy(raw);
    let close = text.rfind(')')?;
    let rest = text.get(close + 2..)?;
    rest.split(' ').nth(1)?.parse::<i32>().ok()
}

pub fn parse_ps_output(pid: i32, stdout: &str) -> Option<ProcessEntry> {
    let mut words = js_trim(stdout).split_whitespace();
    let ppid = words.next()?.parse::<i32>().ok()?;
    let argv: Vec<String> = words.map(ToString::to_string).collect();
    if argv.is_empty() {
        None
    } else {
        Some(ProcessEntry { pid, ppid, argv })
    }
}

#[cfg(not(target_os = "linux"))]
fn read_process_via_ps(pid: i32) -> Option<ProcessEntry> {
    let out = std::process::Command::new("/bin/ps")
        .args(["-o", "ppid=,args=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_ps_output(pid, &stdout)
}

#[cfg(target_os = "macos")]
fn read_process_macos(pid: i32) -> Option<ProcessEntry> {
    let mut bsd: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let bsd_size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    let rc = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTBSDINFO,
            0,
            (&mut bsd as *mut libc::proc_bsdinfo).cast::<libc::c_void>(),
            bsd_size,
        )
    };
    if rc < bsd_size {
        return read_process_via_ps(pid);
    }
    let ppid = bsd.pbi_ppid as i32;

    let mut argmax: libc::c_int = 0;
    let mut argmax_len = std::mem::size_of::<libc::c_int>();
    let mut argmax_mib = [libc::CTL_KERN, libc::KERN_ARGMAX];
    let rc_max = unsafe {
        libc::sysctl(
            argmax_mib.as_mut_ptr(),
            argmax_mib.len() as libc::c_uint,
            (&mut argmax as *mut libc::c_int).cast::<libc::c_void>(),
            &mut argmax_len,
            std::ptr::null_mut(),
            0,
        )
    };
    let buf_len = if rc_max == 0 && argmax > 0 {
        (argmax as usize).min(1024 * 1024)
    } else {
        65536
    };
    let mut buf = vec![0u8; buf_len];
    let mut len = buf.len();
    let mut args_mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
    let rc_args = unsafe {
        libc::sysctl(
            args_mib.as_mut_ptr(),
            args_mib.len() as libc::c_uint,
            buf.as_mut_ptr().cast::<libc::c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc_args != 0 {
        return read_process_via_ps(pid);
    }
    buf.truncate(len);
    match parse_macos_procargs2(&buf) {
        Some(argv) => Some(ProcessEntry { pid, ppid, argv }),
        None => read_process_via_ps(pid),
    }
}

pub fn read_process(pid: i32) -> Option<ProcessEntry> {
    if pid <= 1 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        let stat = fs::read(format!("/proc/{pid}/stat")).ok()?;
        let ppid = parse_linux_stat_ppid(&stat)?;
        let cmdline = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        let argv = parse_linux_cmdline(&cmdline);
        Some(ProcessEntry { pid, ppid, argv })
    }
    #[cfg(target_os = "macos")]
    {
        read_process_macos(pid)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        read_process_via_ps(pid)
    }
}

pub fn has_direct_t3_server_ancestor<F>(
    agent_ppid: i32,
    agent: Agent,
    agent_argv: &[String],
    mut read_proc: F,
) -> bool
where
    F: FnMut(i32) -> Option<ProcessEntry>,
{
    let mut pid = agent_ppid;
    for step in 0..4 {
        let Some(entry) = read_proc(pid) else {
            return false;
        };
        if is_t3_server_process(&entry.argv) {
            return true;
        }
        if is_t3_launcher_proxy(&entry.argv) {
            pid = entry.ppid;
            continue;
        }
        if step == 0
            && agent == Agent::Agy
            && program_name(agent_argv).starts_with("agy_acp_server")
            && program_name(&entry.argv) == "agy"
            && runs_agy_acp(&entry.argv)
        {
            pid = entry.ppid;
            continue;
        }
        return false;
    }
    false
}

pub fn agent_process_with_skip<F>(
    agent: Agent,
    start_ppid: i32,
    skip_parent: bool,
    mut read_proc: F,
) -> Option<(ProcessEntry, Option<ProcessEntry>)>
where
    F: FnMut(i32) -> Option<ProcessEntry>,
{
    let mut pid = start_ppid;

    // One step-0 direct-parent pass-through for programmatic bridge callers (--skip-parent)
    // without consuming any of the 8 MAX_ANCESTORS hops.
    if skip_parent {
        let first = read_proc(pid)?;
        pid = first.ppid;
    }

    for _step in 0..MAX_ANCESTORS {
        let entry = read_proc(pid)?;
        if is_agent_process(agent, &entry.argv) {
            let parent = read_proc(entry.ppid);
            return Some((entry, parent));
        }
        let prog = program_name(&entry.argv);
        let stripped = prog.strip_prefix('-').unwrap_or(prog);
        if !PASS_THROUGH.contains(&stripped) {
            return None;
        }
        pid = entry.ppid;
    }
    None
}

pub(super) fn agent_process(
    agent: Agent,
    skip_parent: bool,
) -> Option<(ProcessEntry, Option<ProcessEntry>)> {
    let ppid = unsafe { libc::getppid() };
    agent_process_with_skip(agent, ppid, skip_parent, read_process)
}
