use std::process::ExitCode;
use std::sync::OnceLock;

/// The program name that hook rules use, and its `main`.
pub type Part = (&'static str, fn() -> ExitCode);

static PARTS: OnceLock<&'static [Part]> = OnceLock::new();

/// Makes `parts` the hook programs that this executable contains. Hook rules that name one start this
/// executable again with that name as the first argument.
///
/// Returns the exit code of the part when this process was started as one, else `None`.
pub fn run_part(parts: &'static [Part]) -> Option<ExitCode> {
    let _ = PARTS.set(parts);
    let asked = std::env::args_os().nth(1)?;
    let (_, main) = parts.iter().find(|(name, _)| asked == *name)?;
    Some(main())
}

pub(crate) fn part_names() -> Vec<&'static str> {
    let parts = PARTS.get().copied().unwrap_or_default();
    parts.iter().map(|(name, _)| *name).collect()
}

/// The running executable. On Linux this works also after an update has replaced the file.
pub(super) fn own_executable() -> String {
    if cfg!(target_os = "linux") {
        return "/proc/self/exe".to_string();
    }
    std::env::current_exe()
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_default()
}
