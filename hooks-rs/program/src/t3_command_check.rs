mod parts;

use agentkit_hooks_runner::cli::{runner_home_from_argv0, write_bytes_to_stdout};
use agentkit_hooks_runner::runner::{check_t3_command, run_part};
use std::process::ExitCode;

fn main() -> ExitCode {
    if let Some(code) = run_part(&parts::PARTS) {
        return code;
    }
    let mut args = std::env::args_os();
    let argv0 = args.next();
    if args.next().is_some() {
        return ExitCode::FAILURE;
    }
    let home = runner_home_from_argv0(argv0.as_deref().and_then(|s| s.to_str()));
    match check_t3_command(std::io::stdin().lock(), home.as_deref()) {
        Some(response) if write_bytes_to_stdout(response.to_string().as_bytes()) => {
            ExitCode::SUCCESS
        }
        _ => ExitCode::FAILURE,
    }
}
