use std::io::Read;
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args_os().skip(1);
    let mut host_config: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        if let Some(s) = arg.to_str() {
            if s == "--host-config" || s == "--host" {
                match args.next() {
                    Some(val) => host_config = Some(PathBuf::from(val)),
                    None => return,
                }
            } else if let Some(rest) = s
                .strip_prefix("--host-config=")
                .or_else(|| s.strip_prefix("--host="))
            {
                host_config = Some(PathBuf::from(rest));
            } else {
                return;
            }
        } else {
            return;
        }
    }

    let mut raw = String::new();
    if std::io::stdin().read_to_string(&mut raw).is_err() {
        return;
    }
    if let Some(output) = agentkit_memory_write_guard::handle_stdin(&raw, host_config.as_deref()) {
        print!("{output}");
    }
}
