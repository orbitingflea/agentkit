use crate::shapes::{path_basename, Agent};

const ACP_PROGRAMS: [&str; 3] = ["claude-agent-acp", "claude-code-acp", "codex-acp"];
const INTERPRETERS: [&str; 4] = ["node", "nodejs", "bun", "deno"];
const JS_EVAL_FLAGS: [&str; 4] = ["-e", "--eval", "-p", "--print"];
const JS_VALUE_OPTIONS: [&str; 14] = [
    "-r",
    "--require",
    "--import",
    "--loader",
    "--experimental-loader",
    "--conditions",
    "-C",
    "--input-type",
    "--env-file",
    "--env-file-if-exists",
    "--title",
    "--max-old-space-size",
    "--diagnostic-dir",
    "--redirect-warnings",
];

const CLAUDE_VALUE_OPTIONS: [&str; 31] = [
    "-n",
    "--name",
    "--model",
    "--effort",
    "--fallback-model",
    "--agent",
    "--agents",
    "--append-system-prompt",
    "--system-prompt",
    "--input-format",
    "--output-format",
    "--permission-mode",
    "--permission-prompt-tool",
    "--allowedTools",
    "--allowed-tools",
    "--disallowedTools",
    "--disallowed-tools",
    "--tools",
    "--add-dir",
    "--plugin-dir",
    "--session-id",
    "--resume",
    "-r",
    "--settings",
    "--setting-sources",
    "--mcp-config",
    "--json-schema",
    "--max-budget-usd",
    "--max-turns",
    "--debug-file",
    "--betas",
];

const CODEX_ONE_SHOT: [&str; 3] = ["exec", "e", "review"];

const CODEX_VALUE_OPTIONS: [&str; 27] = [
    "-c",
    "--config",
    "--enable",
    "--disable",
    "--remote",
    "--remote-auth-token-env",
    "-i",
    "--image",
    "-m",
    "--model",
    "--local-provider",
    "-p",
    "--profile",
    "-s",
    "--sandbox",
    "-C",
    "--cd",
    "--add-dir",
    "-a",
    "--ask-for-approval",
    "--env",
    "--thread-source",
    "--cyber-access-program",
    "--output-schema",
    "--color",
    "-o",
    "--output-last-message",
];

const AGY_VALUE_OPTIONS: [&str; 20] = [
    "add-dir",
    "agent",
    "conversation",
    "effort",
    "i",
    "input-format",
    "json-schema",
    "log-file",
    "mode",
    "model",
    "output-format",
    "p",
    "print",
    "print-timeout",
    "project",
    "prompt",
    "prompt-interactive",
    "r",
    "resume",
    "settings",
];

enum ArgToken<'a> {
    Option {
        opt: &'a str,
        inline_val: Option<&'a str>,
        next_word: Option<&'a str>,
    },
    Positional {
        index: usize,
        word: &'a str,
    },
    DoubleDash {
        next_index: usize,
    },
}

struct ArgvScanner<'a, 'b> {
    argv: &'a [String],
    at: usize,
    value_options: &'b [&'b str],
    go_style: bool,
}

impl<'a> Iterator for ArgvScanner<'a, '_> {
    type Item = ArgToken<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.at;
        let word = self.argv.get(idx)?.as_str();
        if word == "--" {
            self.at = self.argv.len();
            return Some(ArgToken::DoubleDash {
                next_index: idx + 1,
            });
        }
        if !word.starts_with('-') {
            self.at += 1;
            return Some(ArgToken::Positional { index: idx, word });
        }
        let (opt, inline_val) = match word.find('=') {
            Some(i) => (&word[..i], Some(&word[i + 1..])),
            None => (word, None),
        };
        let lookup = if self.go_style {
            strip_go_dashes(opt)
        } else {
            opt
        };
        let takes_next = inline_val.is_none() && self.value_options.contains(&lookup);
        let next_word = self.argv.get(idx + 1).map(String::as_str);
        self.at += if takes_next { 2 } else { 1 };
        Some(ArgToken::Option {
            opt,
            inline_val,
            next_word,
        })
    }
}

fn scan_argv<'a, 'b>(
    argv: &'a [String],
    start: usize,
    value_options: &'b [&'b str],
    go_style: bool,
) -> ArgvScanner<'a, 'b> {
    ArgvScanner {
        argv,
        at: start,
        value_options,
        go_style,
    }
}

fn interpreter_script_index(argv: &[String]) -> Option<usize> {
    for tok in scan_argv(argv, 1, &JS_VALUE_OPTIONS, false) {
        match tok {
            ArgToken::DoubleDash { next_index } => {
                return (next_index < argv.len()).then_some(next_index);
            }
            ArgToken::Positional { index, .. } => return Some(index),
            ArgToken::Option { opt, .. } if JS_EVAL_FLAGS.contains(&opt) => return None,
            ArgToken::Option { .. } => {}
        }
    }
    None
}

pub fn program_name(argv: &[String]) -> &str {
    let first = path_basename(argv.first().map(String::as_str).unwrap_or(""));
    if !INTERPRETERS.contains(&first) {
        return first;
    }
    match interpreter_script_index(argv) {
        None => "",
        Some(idx) => path_basename(argv.get(idx).map(String::as_str).unwrap_or("")),
    }
}

fn own_words_start(argv: &[String]) -> usize {
    let first = path_basename(argv.first().map(String::as_str).unwrap_or(""));
    if !INTERPRETERS.contains(&first) {
        return 1;
    }
    match interpreter_script_index(argv) {
        None => 0,
        Some(idx) => idx + 1,
    }
}

pub fn is_agent_process(agent: Agent, argv: &[String]) -> bool {
    let name = program_name(argv);
    match agent {
        Agent::Claude => {
            name == "claude"
                || name == "claude.exe"
                || argv
                    .iter()
                    .any(|w| w.contains("/@anthropic-ai/claude-code/"))
        }
        Agent::Codex => name == "codex" || name.starts_with("codex-"),
        Agent::Agy => {
            name == "agy" || name.starts_with("agy_acp_server") || name.starts_with("antigravity")
        }
    }
}

fn strip_go_dashes(opt: &str) -> &str {
    if let Some(rest) = opt.strip_prefix("--") {
        rest
    } else if let Some(rest) = opt.strip_prefix('-') {
        rest
    } else {
        opt
    }
}

fn has_flag_strict(
    argv: &[String],
    flags: &[&str],
    value_options: &[&str],
    go_style: bool,
) -> bool {
    let start = own_words_start(argv);
    if start == 0 {
        return false;
    }
    scan_argv(argv, start, value_options, go_style)
        .any(|tok| matches!(tok, ArgToken::Option { opt, .. } if flags.contains(&opt)))
}

fn flag_value_strict<'a>(
    argv: &'a [String],
    flags: &[&str],
    value_options: &[&str],
) -> Option<&'a str> {
    let start = own_words_start(argv);
    if start == 0 {
        return None;
    }
    for tok in scan_argv(argv, start, value_options, false) {
        if let ArgToken::Option {
            opt,
            inline_val,
            next_word,
        } = tok
        {
            if flags.contains(&opt) {
                return inline_val.or(next_word).filter(|s| !s.is_empty());
            }
        }
    }
    None
}

fn first_positional<'a>(
    argv: &'a [String],
    value_options: &[&str],
    go_style: bool,
) -> Option<&'a str> {
    let start = own_words_start(argv);
    if start == 0 {
        return None;
    }
    scan_argv(argv, start, value_options, go_style).find_map(|tok| match tok {
        ArgToken::Positional { word, .. } => Some(word),
        _ => None,
    })
}

fn codex_subcommand(argv: &[String]) -> Option<&str> {
    first_positional(argv, &CODEX_VALUE_OPTIONS, false)
        .filter(|w| CODEX_ONE_SHOT.contains(w) || *w == "app-server")
}

pub(super) fn runs_agy_acp(argv: &[String]) -> bool {
    first_positional(argv, &AGY_VALUE_OPTIONS, true) == Some("acp")
}

fn is_one_shot(agent: Agent, argv: &[String]) -> bool {
    match agent {
        Agent::Claude => has_flag_strict(argv, &["-p", "--print"], &CLAUDE_VALUE_OPTIONS, false),
        Agent::Codex => codex_subcommand(argv).is_some_and(|s| CODEX_ONE_SHOT.contains(&s)),
        Agent::Agy => {
            has_flag_strict(
                argv,
                &[
                    "-p",
                    "--prompt",
                    "-prompt",
                    "--print",
                    "-print",
                    "--input-format",
                    "-input-format",
                ],
                &AGY_VALUE_OPTIONS,
                true,
            ) && !has_flag_strict(
                argv,
                &["-i", "--prompt-interactive", "-prompt-interactive"],
                &AGY_VALUE_OPTIONS,
                true,
            )
        }
    }
}

pub(super) fn is_headless(agent: Agent, argv: &[String]) -> bool {
    is_one_shot(agent, argv)
        || (agent == Agent::Claude
            && has_flag_strict(argv, &["--input-format"], &CLAUDE_VALUE_OPTIONS, false))
        || (agent == Agent::Codex && codex_subcommand(argv) == Some("app-server"))
}

pub fn is_t3_managed_argv(agent: Agent, argv: &[String]) -> bool {
    match agent {
        Agent::Claude => {
            !has_flag_strict(argv, &["-p", "--print"], &CLAUDE_VALUE_OPTIONS, false)
                && flag_value_strict(argv, &["--input-format"], &CLAUDE_VALUE_OPTIONS)
                    == Some("stream-json")
        }
        Agent::Codex => codex_subcommand(argv) == Some("app-server"),
        Agent::Agy => runs_agy_acp(argv) || program_name(argv).starts_with("agy_acp_server"),
    }
}

pub(super) fn is_acp(agent: Agent, argv: &[String], parent: &[String]) -> bool {
    if agent == Agent::Agy {
        return runs_agy_acp(argv) || program_name(argv).starts_with("agy_acp_server");
    }
    std::iter::once(program_name(argv))
        .chain(parent.iter().map(String::as_str))
        .any(|word| word == "--acp" || ACP_PROGRAMS.iter().any(|prog| word.contains(prog)))
}

fn matches_t3_server_entry(path: &str) -> bool {
    const SUFFIXES: [&str; 4] = [
        "apps/server/src/bin.ts",
        "apps/server/dist/bin.mjs",
        "apps/server/dist/bin.js",
        "t3/dist/bin.mjs",
    ];
    for suffix in SUFFIXES {
        if let Some(prefix) = path.strip_suffix(suffix) {
            if prefix.is_empty() || prefix.ends_with('/') {
                return true;
            }
        }
    }
    false
}

fn t3_server_entrypoint(argv: &[String]) -> bool {
    let first_raw = argv.first().map(String::as_str).unwrap_or("");
    let first = path_basename(first_raw);
    if first == "t3" || matches_t3_server_entry(first_raw) {
        return true;
    }
    if !INTERPRETERS.contains(&first) {
        return false;
    }
    let Some(script_idx) = interpreter_script_index(argv) else {
        return false;
    };
    matches_t3_server_entry(argv[script_idx].as_str())
}

pub fn is_t3_server_process(argv: &[String]) -> bool {
    t3_server_entrypoint(argv) && !argv.iter().any(|w| w == "__process-launcher")
}

fn is_js_eval_proxy(argv: &[String]) -> bool {
    let first = path_basename(argv.first().map(String::as_str).unwrap_or(""));
    if !INTERPRETERS.contains(&first) {
        return false;
    }
    for tok in scan_argv(argv, 1, &JS_VALUE_OPTIONS, false) {
        match tok {
            ArgToken::DoubleDash { .. } | ArgToken::Positional { .. } => return false,
            ArgToken::Option {
                opt: "-e" | "--eval",
                inline_val: None,
                next_word,
            } => {
                let code = next_word.unwrap_or("");
                return code.contains("NodeChildProcessProxy")
                    || code.contains("NodeChildProcessSpawner.layerProxyProcess");
            }
            ArgToken::Option {
                opt: "--eval",
                inline_val: Some(code),
                ..
            } => {
                return code.contains("NodeChildProcessProxy")
                    || code.contains("NodeChildProcessSpawner.layerProxyProcess");
            }
            ArgToken::Option { .. } => {}
        }
    }
    false
}

pub fn is_t3_launcher_proxy(argv: &[String]) -> bool {
    (t3_server_entrypoint(argv) && argv.iter().any(|w| w == "__process-launcher"))
        || is_js_eval_proxy(argv)
}
