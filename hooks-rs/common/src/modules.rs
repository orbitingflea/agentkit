use crate::is_missing_file;
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub const MODULES: &[&str] = &["chat", "helper", "memory", "review", "store", "task"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigProblem {
    pub path: String,
    pub text: String,
}

/// Read and parse `~/.agentkit/config.json` into a JSON object, or `Ok(None)` when absent.
pub fn read_config_object(file: &str) -> Result<Option<Map<String, Value>>, ConfigProblem> {
    let entry = match fs::symlink_metadata(file) {
        Ok(meta) => meta,
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => {
            return Err(ConfigProblem {
                path: file.to_string(),
                text: format!("cannot read it: {err}"),
            });
        }
    };
    if entry.file_type().is_symlink() && fs::canonicalize(file).is_err() {
        return Err(ConfigProblem {
            path: file.to_string(),
            text: "a link to nothing".to_string(),
        });
    }
    match fs::metadata(file) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => {
            return Err(ConfigProblem {
                path: file.to_string(),
                text: "not a file".to_string(),
            });
        }
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => {
            return Err(ConfigProblem {
                path: file.to_string(),
                text: format!("cannot read it: {err}"),
            });
        }
    }
    let text = match fs::read(file) {
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => {
                return Err(ConfigProblem {
                    path: file.to_string(),
                    text: "not valid UTF-8".to_string(),
                });
            }
        },
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => {
            return Err(ConfigProblem {
                path: file.to_string(),
                text: format!("cannot read it: {err}"),
            });
        }
    };

    let parsed: Value = serde_json::from_str(&text).map_err(|err| ConfigProblem {
        path: file.to_string(),
        text: format!("not JSON: {err}"),
    })?;
    match parsed {
        Value::Object(obj) => Ok(Some(obj)),
        _ => Err(ConfigProblem {
            path: file.to_string(),
            text: "the file does not hold a JSON object".to_string(),
        }),
    }
}

/// Validate the `"modules"` object and return the disabled module set, or `None` on invalid entries.
pub fn parse_modules(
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

/// Load disabled module names from `<home>/.agentkit/config.json`, returning `None` if invalid.
pub fn load_disabled_modules(home: &Path) -> Option<HashSet<String>> {
    let path = home.join(".agentkit").join("config.json");
    let file = path.to_string_lossy();
    let obj = match read_config_object(&file) {
        Ok(Some(obj)) => obj,
        Ok(None) => return Some(HashSet::new()),
        Err(_) => return None,
    };
    let mut problems = Vec::new();
    parse_modules(obj.get("modules"), &file, &mut problems)
}
