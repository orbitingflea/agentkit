use crate::home::is_missing_file;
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

pub fn read_config_json(path: &Path) -> Result<Option<Map<String, Value>>, ConfigProblem> {
    let file = path.display().to_string();
    let problem = |text: String| ConfigProblem {
        path: file.clone(),
        text,
    };

    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => return Err(problem(format!("cannot read it: {err}"))),
    };
    if meta.file_type().is_symlink() && fs::canonicalize(path).is_err() {
        return Err(problem("a link to nothing".to_string()));
    }
    match fs::metadata(path) {
        Ok(m) if m.is_file() => {}
        Ok(_) => return Err(problem("not a file".to_string())),
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => return Err(problem(format!("cannot read it: {err}"))),
    }

    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => return Err(problem(format!("cannot read it: {err}"))),
    };
    let text = String::from_utf8(bytes).map_err(|_| problem("not valid UTF-8".to_string()))?;
    let parsed: Value =
        serde_json::from_str(&text).map_err(|err| problem(format!("not JSON: {err}")))?;
    match parsed {
        Value::Object(obj) => Ok(Some(obj)),
        _ => Err(problem("the file does not hold a JSON object".to_string())),
    }
}

pub fn parse_modules(
    raw: Option<&Value>,
    file: &str,
) -> Result<HashSet<String>, Vec<ConfigProblem>> {
    let Some(raw) = raw else {
        return Ok(HashSet::new());
    };
    let Some(obj) = raw.as_object() else {
        return Err(vec![ConfigProblem {
            path: file.to_string(),
            text: "\"modules\" must be an object with module switches".to_string(),
        }]);
    };
    let mut disabled = HashSet::new();
    let mut problems = Vec::new();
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
                problems.push(ConfigProblem {
                    path: file.to_string(),
                    text: format!("invalid module switch \"{key}\""),
                });
            }
        }
    }
    if problems.is_empty() {
        Ok(disabled)
    } else {
        Err(problems)
    }
}

pub fn load_disabled_modules(home: &Path) -> Result<HashSet<String>, Vec<ConfigProblem>> {
    let path = home.join(".agentkit").join("config.json");
    let Some(obj) = read_config_json(&path).map_err(|problem| vec![problem])? else {
        return Ok(HashSet::new());
    };
    parse_modules(obj.get("modules"), &path.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_home(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(dir.join(".agentkit")).unwrap();
        dir
    }

    #[test]
    fn missing_and_valid_module_switches() {
        let home = temp_home("common-modules-ok");
        assert_eq!(load_disabled_modules(&home).unwrap(), HashSet::new());

        fs::write(
            home.join(".agentkit/config.json"),
            r#"{"modules":{"memory":false,"helper":true}}"#,
        )
        .unwrap();
        assert_eq!(
            load_disabled_modules(&home).unwrap(),
            HashSet::from(["memory".to_string()])
        );
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn enotdir_parent_counts_as_missing() {
        let home = temp_home("common-modules-enotdir");
        fs::remove_dir_all(home.join(".agentkit")).unwrap();
        fs::write(home.join(".agentkit"), "not a dir").unwrap();
        assert_eq!(load_disabled_modules(&home).unwrap(), HashSet::new());
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn invalid_module_switches_and_json_report_problem() {
        let home = temp_home("common-modules-bad");
        for raw in [
            r#"{"modules":{"typo":false}}"#,
            r#"{"modules":{"memory":"no"}}"#,
            r#"{"modules":[]}"#,
            r#"not json"#,
            r#"[]"#,
        ] {
            fs::write(home.join(".agentkit/config.json"), raw).unwrap();
            assert!(
                load_disabled_modules(&home).is_err(),
                "expected err for {raw}"
            );
        }
        let _ = fs::remove_dir_all(&home);
    }
}
