use std::path::{Path, PathBuf};

use crate::path_util::{expanduser, real_path};

fn is_shlex_safe(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(c, '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-')
}

/// POSIX shell quoting matching Python's `shlex.quote`.
fn shlex_quote(s: &str) -> String {
    if s.is_empty() {
        return "''".to_string();
    }
    if s.chars().all(is_shlex_safe) {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\"'\"'");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn write_deny_reason(session: Option<&str>) -> String {
    let nudge_target = match session {
        Some(s) if !s.trim().is_empty() => {
            let quoted = shlex_quote(s);
            if s.starts_with('-') {
                format!("--session={quoted}")
            } else {
                format!("--session {quoted}")
            }
        }
        _ => "--transcript <path>".to_string(),
    };
    include_str!("../read_only.md")
        .trim_end_matches(['\r', '\n'])
        .replace("${target}", &nudge_target)
}

/// Format `{"decision": "block", "reason": ...}\n` matching Python `json.dumps(..., ensure_ascii=False)`.
pub fn format_block_reply(reason: &str) -> String {
    let encoded = serde_json::to_string(reason).expect("string JSON serialization");
    format!("{{\"decision\": \"block\", \"reason\": {encoded}}}\n")
}

fn names_protected(path: &str, cwd: &Path, roots: &[PathBuf]) -> bool {
    let in_variable = path.starts_with('$');
    !in_variable
        && expanduser(path.trim()).is_some_and(|path| {
            let real = real_path(&cwd.join(path));
            roots.iter().any(|root| real.starts_with(root))
        })
}

/// The commands of a shell text without heredoc bodies and comments. A quoted path stays, without its quotes;
/// other quoted text becomes `$`, which `names_protected` reads as an unknown path.
fn plain_commands(text: &str) -> String {
    let mut lines = String::new();
    let mut heredoc_end: Option<&str> = None;
    for line in text.lines() {
        if let Some(end) = heredoc_end {
            heredoc_end = (line.trim() != end).then_some(end);
            continue;
        }
        heredoc_end = line
            .rsplit_once("<<")
            .and_then(|(_, rest)| rest.trim_start_matches('-').split_whitespace().next())
            .map(|word| word.trim_matches(['\'', '"']));
        lines.push_str(line);
        lines.push('\n');
    }
    let mut plain = String::new();
    let mut chars = lines.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => plain.push(chars.next().filter(|c| *c != '\n').map_or(' ', |_| '$')),
            '#' if plain.is_empty() || plain.ends_with(char::is_whitespace) => {
                chars.find(|c| *c == '\n');
                plain.push('\n');
            }
            '"' | '\'' => {
                let mut quoted = String::new();
                while let Some(inner) = chars.next().filter(|inner| *inner != c) {
                    quoted.push(inner);
                    if c == '"' && inner == '\\' {
                        quoted.extend(chars.next());
                    }
                }
                let is_path = quoted.starts_with(['/', '~'])
                    && !quoted.contains(|c: char| c.is_whitespace() || "<>|;&".contains(c));
                plain.push_str(if is_path { &quoted } else { "$" });
            }
            _ => plain.push(c),
        }
    }
    plain
}

/// Whether a shell text changes a protected folder in one of the plain, common forms.
/// This is a guard against mistakes, not a shell parser: any other form goes through.
fn is_protected_shell_write(text: &str, cwd: &Path, roots: &[PathBuf]) -> bool {
    let plain = [(">|", ">"), ("&>", ">"), (" 1>", " >"), (" 2>", " >")]
        .iter()
        .fold(plain_commands(text), |text, (from, to)| {
            text.replace(from, to)
        });
    let mut cwd = cwd.to_path_buf();
    plain.split(['\n', ';', '|', '&']).any(|command| {
        let mut redirects = command.split('>');
        let words = redirects.next().and_then(|part| part.split('<').next());
        let mut words = words.unwrap_or_default().split_whitespace();
        let program = words.next().and_then(|word| word.rsplit('/').next());
        let args: Vec<&str> = words.filter(|word| !word.starts_with('-')).collect();
        let mut changed: Vec<&str> = redirects
            .filter_map(|target| target.split_whitespace().next())
            .collect();
        match program.unwrap_or_default() {
            "rm" | "mv" | "tee" | "rmdir" | "unlink" | "shred" => changed.extend(args),
            "cp" | "ln" | "install" | "touch" | "mkdir" | "truncate" => changed.extend(args.last()),
            "sed" | "perl" if command.contains(" -i") => changed.extend(args.last()),
            "cd" => {
                let folder = args.first().filter(|folder| !folder.starts_with('$'));
                let folder = folder.and_then(|folder| expanduser(folder));
                cwd = cwd.join(folder.unwrap_or_else(|| "/".into()));
            }
            _ => {}
        }
        changed
            .iter()
            .any(|path| names_protected(path, &cwd, roots))
    })
}

pub fn blocked_write_reason(
    raw_paths: &[&str],
    cmd: Option<&str>,
    cwd: Option<&str>,
    session: Option<&str>,
    roots: &[PathBuf],
) -> Option<String> {
    let cwd = match cwd {
        Some(cwd) if !cwd.trim().is_empty() => expanduser(cwd)?,
        _ => std::env::current_dir().ok()?,
    };
    let blocked = raw_paths
        .iter()
        .any(|path| names_protected(path, &cwd, roots))
        || cmd.is_some_and(|cmd| is_protected_shell_write(cmd, &cwd, roots));
    blocked.then(|| write_deny_reason(session))
}
