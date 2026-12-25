mod parts;

use agentkit_hooks_runner::cli::{
    ignore_sigpipe, read_stdin, read_stdin_up_to, run_cli_with_io, runner_home_from_argv0,
    write_bytes_to_stdout,
};
use agentkit_hooks_runner::runner::run_part;
use std::process::ExitCode;

fn main() -> ExitCode {
    if let Some(code) = run_part(&parts::PARTS) {
        return code;
    }
    ignore_sigpipe();
    let mut raw_args = std::env::args_os().map(|s| s.to_string_lossy().into_owned());
    let argv0 = raw_args.next();
    let argv: Vec<String> = raw_args.collect();
    let default_home = runner_home_from_argv0(argv0.as_deref());
    let code = run_cli_with_io(
        &argv,
        default_home,
        |limit| match limit {
            None => read_stdin(),
            Some(max_bytes) => read_stdin_up_to(max_bytes),
        },
        write_bytes_to_stdout,
    );
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}
