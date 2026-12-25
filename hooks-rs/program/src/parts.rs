use agentkit_hooks_runner::runner::Part;
use std::io::Read;
use std::process::ExitCode;

/// The hook programs of the other modules, which run inside this executable.
pub static PARTS: [Part; 2] = [
    ("agentkit-helper-hook", helper_hook),
    ("agentkit-memory-write-guard", memory_write_guard),
];

fn answer(run: impl FnOnce(&str) -> Result<Option<String>, String>) -> ExitCode {
    let mut raw = String::new();
    let answered = std::io::stdin()
        .read_to_string(&mut raw)
        .map_err(|err| format!("could not read the event: {err}"))
        .and_then(|_| run(&raw));
    match answered {
        Ok(output) => {
            print!("{}", output.unwrap_or_default());
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn helper_hook() -> ExitCode {
    // SAFETY: umask is always safe to call and restricts new queue/state files to 0700/0600.
    unsafe {
        libc::umask(0o077);
    }
    if std::env::var("AGENTKIT_AUTOMATED").as_deref() == Ok("1") {
        return ExitCode::SUCCESS;
    }
    answer(|raw| agentkit_helper_hook::run_hook_stdin(raw).map(|()| None))
}

fn memory_write_guard() -> ExitCode {
    answer(|raw| Ok(agentkit_memory_write_guard::handle_stdin(raw)))
}
