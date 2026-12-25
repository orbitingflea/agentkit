use std::io::Read;
use std::process::ExitCode;

fn main() -> ExitCode {
    // SAFETY: umask is always safe to call and restricts new queue/state files to 0700/0600.
    unsafe {
        libc::umask(0o077);
    }
    if std::env::var("AGENTKIT_AUTOMATED").ok().as_deref() == Some("1") {
        return ExitCode::SUCCESS;
    }
    let mut raw = String::new();
    if std::io::stdin().read_to_string(&mut raw).is_err() {
        return ExitCode::SUCCESS;
    }
    match agentkit_helper_hook::run_hook_stdin(&raw) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
