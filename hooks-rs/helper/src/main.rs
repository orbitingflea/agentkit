use std::io::Read;

fn main() {
    // SAFETY: umask is always safe to call and restricts new queue/state files to 0700/0600.
    unsafe {
        libc::umask(0o077);
    }
    if std::env::var("AGENTKIT_AUTOMATED").ok().as_deref() == Some("1") {
        return;
    }
    let mut raw = String::new();
    if std::io::stdin().read_to_string(&mut raw).is_err() {
        return;
    }
    if let Err(err) = agentkit_helper_hook::run_hook_stdin(&raw) {
        eprintln!("agentkit-helper-hook: {err}");
        std::process::exit(1);
    }
}
