use crate::shapes::{
    is_missing_file, is_no_entry, parse_json_unbounded, path_join, path_join3, real_path,
    resolve_single,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

const MODULES: &[&str] = &["chat", "helper", "memory", "review", "store", "task"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigProblem {
    pub path: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HostConfig {
    pub sources: Vec<String>,
    pub disabled_hooks: HashSet<String>,
    pub disabled_modules: Option<HashSet<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedHostConfig {
    pub path: String,
    pub config: HostConfig,
    pub problems: Vec<ConfigProblem>,
}

pub fn config_path(home: &str) -> String {
    path_join3(home, ".agentkit", "config.json")
}

fn real_path_or_none(path: &str) -> Option<String> {
    real_path(path).ok()
}

fn expand_absolute(value: &str, home: &str) -> Option<String> {
    if value == "~" {
        return Some(resolve_single(home));
    }
    if let Some(rest) = value.strip_prefix("~/") {
        if rest.starts_with('/') {
            return None;
        }
        return Some(format!("{}/{rest}", resolve_single(home)));
    }
    if value.starts_with('/') {
        Some(value.to_string())
    } else {
        None
    }
}

fn is_hook_name(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && !value.contains('/')
        && !value.contains('\\')
        && !value.ends_with(".json")
}

fn parse_sources(
    raw: Option<&Value>,
    file: &str,
    home: &str,
    problems: &mut Vec<ConfigProblem>,
) -> Vec<String> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    let Some(items) = raw.as_array() else {
        problems.push(ConfigProblem {
            path: file.to_string(),
            text: "\"sources\" must be a list of folder paths".to_string(),
        });
        return Vec::new();
    };
    let agents_dir = real_path_or_none(&path_join(home, ".agents"));
    let agents_skills = real_path_or_none(&path_join3(home, ".agents", "skills"));
    let agents_file = real_path_or_none(&path_join3(home, ".agents", "AGENTS.md"));
    let agentkit_dir = real_path_or_none(&path_join(home, ".agentkit"));
    let agentkit_hooks = real_path_or_none(&path_join3(home, ".agentkit", "hooks"));
    let mut sources = Vec::new();
    let mut seen: HashMap<String, String> = HashMap::new();
    for item in items {
        let Some(text) = item.as_str().filter(|s| !s.is_empty()) else {
            problems.push(ConfigProblem {
                path: file.to_string(),
                text: "each entry of \"sources\" must be an absolute path or ~/...".to_string(),
            });
            continue;
        };
        let Some(resolved) = expand_absolute(text, home) else {
            let quoted = serde_json::to_string(text).unwrap_or_else(|_| format!("\"{text}\""));
            problems.push(ConfigProblem {
                path: file.to_string(),
                text: format!("source {quoted} must be an absolute path or ~/..."),
            });
            continue;
        };
        let real = match real_path(&resolved) {
            Ok(real) => match fs::metadata(&real) {
                Ok(meta) if meta.is_dir() => real,
                Ok(_) => {
                    problems.push(ConfigProblem {
                        path: resolved,
                        text: "source is not a folder".to_string(),
                    });
                    continue;
                }
                Err(err) => {
                    let why = if is_no_entry(&err) {
                        "source folder does not exist".to_string()
                    } else {
                        format!("cannot read it: {err}")
                    };
                    problems.push(ConfigProblem {
                        path: resolved,
                        text: why,
                    });
                    continue;
                }
            },
            Err(err) => {
                let why = if is_no_entry(&err) {
                    "source folder does not exist".to_string()
                } else {
                    format!("cannot read it: {err}")
                };
                problems.push(ConfigProblem {
                    path: resolved,
                    text: why,
                });
                continue;
            }
        };
        let points_into_managed = agents_dir.as_deref() == Some(real.as_str())
            || agentkit_dir.as_deref() == Some(real.as_str())
            || (agents_skills.is_some()
                && real_path_or_none(&path_join(&resolved, "skills")) == agents_skills)
            || (agents_file.is_some()
                && real_path_or_none(&path_join(&resolved, "AGENTS.md")) == agents_file)
            || (agentkit_hooks.is_some()
                && real_path_or_none(&path_join(&resolved, "hooks")) == agentkit_hooks);
        if points_into_managed {
            problems.push(ConfigProblem {
                path: resolved,
                text: "source must not be or point into ~/.agents or ~/.agentkit".to_string(),
            });
            continue;
        }
        if let Some(first) = seen.get(&real) {
            problems.push(ConfigProblem {
                path: resolved,
                text: format!("duplicate source (same folder as {first})"),
            });
            continue;
        }
        seen.insert(real.clone(), resolved);
        sources.push(real);
    }
    sources
}

fn parse_disabled_hooks(
    raw: Option<&Value>,
    file: &str,
    problems: &mut Vec<ConfigProblem>,
) -> HashSet<String> {
    let Some(raw) = raw else {
        return HashSet::new();
    };
    let Some(items) = raw.as_array() else {
        problems.push(ConfigProblem {
            path: file.to_string(),
            text: "\"disabledHooks\" must be a list of hook names".to_string(),
        });
        return HashSet::new();
    };
    let mut disabled = HashSet::new();
    for item in items {
        if let Some(name) = item.as_str() {
            if is_hook_name(name) {
                disabled.insert(name.to_string());
                continue;
            }
        }
        let hint = if item.as_str().is_some_and(|s| s.ends_with(".json")) {
            " (omit .json)"
        } else {
            ""
        };
        let repr = serde_json::to_string(item).unwrap_or_else(|_| item.to_string());
        problems.push(ConfigProblem {
            path: file.to_string(),
            text: format!("invalid disabled hook name {repr}{hint}"),
        });
    }
    disabled
}

fn parse_modules(
    raw: Option<&Value>,
    file: &str,
    problems: &mut Vec<ConfigProblem>,
) -> Option<HashSet<String>> {
    let Some(raw) = raw else {
        return Some(HashSet::new());
    };
    let Some(obj) = raw.as_object() else {
        problems.push(ConfigProblem {
            path: file.to_string(),
            text: "\"modules\" must be an object with module switches".to_string(),
        });
        return None;
    };
    let mut disabled = HashSet::new();
    let mut ok = true;
    let mut keys: Vec<&String> = obj.keys().collect();
    keys.sort();
    for key in keys {
        match obj[key].as_bool() {
            Some(flag) if MODULES.contains(&key.as_str()) => {
                if !flag {
                    disabled.insert(key.clone());
                }
            }
            _ => {
                ok = false;
                problems.push(ConfigProblem {
                    path: file.to_string(),
                    text: format!("invalid module switch \"{key}\""),
                });
            }
        }
    }
    ok.then_some(disabled)
}

fn module_sources_from_assets(assets_dir: &str, disabled: &HashSet<String>) -> Vec<String> {
    let mut dirs = Vec::new();
    for name in std::iter::once("agent").chain(MODULES.iter().copied()) {
        if disabled.contains(name) {
            continue;
        }
        let candidate = path_join(assets_dir, name);
        if Path::new(&candidate).is_dir() {
            dirs.push(real_path_or_none(&candidate).unwrap_or(candidate));
        }
    }
    dirs
}

pub fn load_host_config(home: &str) -> LoadedHostConfig {
    let file = config_path(home);
    let empty = |problems: Vec<ConfigProblem>| LoadedHostConfig {
        path: file.clone(),
        config: HostConfig {
            disabled_modules: problems.is_empty().then(HashSet::new),
            ..HostConfig::default()
        },
        problems,
    };

    let entry = match fs::symlink_metadata(&file) {
        Ok(meta) => meta,
        Err(err) if is_missing_file(&err) => return empty(Vec::new()),
        Err(err) => {
            return empty(vec![ConfigProblem {
                path: file.clone(),
                text: format!("cannot read it: {err}"),
            }]);
        }
    };
    if entry.file_type().is_symlink() && real_path_or_none(&file).is_none() {
        return empty(vec![ConfigProblem {
            path: file.clone(),
            text: "a link to nothing".to_string(),
        }]);
    }
    match fs::metadata(&file) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => {
            return empty(vec![ConfigProblem {
                path: file.clone(),
                text: "not a file".to_string(),
            }]);
        }
        Err(err) if is_missing_file(&err) => return empty(Vec::new()),
        Err(err) => {
            return empty(vec![ConfigProblem {
                path: file.clone(),
                text: format!("cannot read it: {err}"),
            }]);
        }
    }
    let text = match fs::read(&file) {
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => {
                return empty(vec![ConfigProblem {
                    path: file.clone(),
                    text: "not valid UTF-8".to_string(),
                }]);
            }
        },
        Err(err) if is_missing_file(&err) => return empty(Vec::new()),
        Err(err) => {
            return empty(vec![ConfigProblem {
                path: file.clone(),
                text: format!("cannot read it: {err}"),
            }]);
        }
    };

    let parsed = match parse_json_unbounded(&text) {
        Ok(val) => val,
        Err(err) => {
            return empty(vec![ConfigProblem {
                path: file.clone(),
                text: format!("not JSON: {err}"),
            }]);
        }
    };
    let Some(obj) = parsed.as_object() else {
        return empty(vec![ConfigProblem {
            path: file.clone(),
            text: "the file does not hold a JSON object".to_string(),
        }]);
    };

    let mut problems = Vec::new();
    for key in obj.keys() {
        if key != "sources"
            && key != "modules"
            && key != "disabledHooks"
            && key != "modelMaxInputTokens"
            && key != "transcriptArchive"
            && key != "store"
        {
            problems.push(ConfigProblem {
                path: file.clone(),
                text: format!("unknown key \"{key}\""),
            });
        }
    }
    let sources = parse_sources(obj.get("sources"), &file, home, &mut problems);
    let disabled_hooks = parse_disabled_hooks(obj.get("disabledHooks"), &file, &mut problems);
    let disabled_modules = parse_modules(obj.get("modules"), &file, &mut problems);
    LoadedHostConfig {
        path: file,
        config: HostConfig {
            sources,
            disabled_hooks,
            disabled_modules,
        },
        problems,
    }
}

pub(crate) fn module_config(
    paths: &crate::shapes::RunnerPaths,
    assets_dir: Option<String>,
) -> (LoadedHostConfig, Option<Vec<String>>) {
    let mut loaded = load_host_config(&paths.home);
    if let Some(assets) = assets_dir.filter(|s| !s.is_empty()) {
        let dirs = loaded
            .config
            .disabled_modules
            .as_ref()
            .map(|disabled| module_sources_from_assets(&assets, disabled));
        if let Some(ref extra) = dirs {
            loaded.config.sources.extend(extra.iter().cloned());
        }
        return (loaded, dirs);
    }
    let path = path_join(&paths.state_dir, "module-sources.json");
    let result = if !fs::symlink_metadata(&paths.state_dir).is_ok_and(|meta| meta.is_dir()) {
        Ok(None)
    } else {
        crate::shapes::read_state_file(paths, &path)
    };
    match result.and_then(|raw| {
        raw.map(|json| serde_json::from_str::<Vec<String>>(&json).map_err(|e| e.to_string()))
            .transpose()
    }) {
        Ok(Some(dirs)) => loaded.config.sources.extend(dirs),
        Ok(None) => (),
        Err(text) => loaded.problems.push(ConfigProblem { path, text }),
    }
    (loaded, None)
}
