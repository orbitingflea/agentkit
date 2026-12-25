use crate::is_missing_file;
use crate::json::parse_json_unbounded;
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub const MODULES: &[&str] = &["chat", "doc", "helper", "memory", "review", "store", "task"];

pub fn read_config_object(file: &Path) -> Result<Option<Map<String, Value>>, String> {
    let entry = match fs::symlink_metadata(file) {
        Ok(meta) => meta,
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => return Err(format!("cannot read it: {err}")),
    };
    if entry.file_type().is_symlink() && fs::canonicalize(file).is_err() {
        return Err("a link to nothing".to_string());
    }
    match fs::metadata(file) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => return Err("not a file".to_string()),
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => return Err(format!("cannot read it: {err}")),
    }
    let text = match fs::read(file) {
        Ok(bytes) => String::from_utf8(bytes).map_err(|_| "not valid UTF-8".to_string())?,
        Err(err) if is_missing_file(&err) => return Ok(None),
        Err(err) => return Err(format!("cannot read it: {err}")),
    };
    let parsed = parse_json_unbounded(&text).map_err(|err| format!("not JSON: {err}"))?;
    match parsed {
        Value::Object(obj) => Ok(Some(obj)),
        _ => Err("the file does not hold a JSON object".to_string()),
    }
}

pub fn parse_modules(raw: Option<&Value>) -> Result<HashSet<String>, Vec<String>> {
    let Some(raw) = raw else {
        return Ok(HashSet::new());
    };
    let Some(obj) = raw.as_object() else {
        return Err(vec![
            "\"modules\" must be an object with module switches".to_string()
        ]);
    };
    let mut disabled = HashSet::new();
    let mut errs = Vec::new();
    let mut keys: Vec<&String> = obj.keys().collect();
    keys.sort();
    for key in keys {
        match obj[key].as_bool() {
            Some(flag) if MODULES.contains(&key.as_str()) => {
                if !flag {
                    disabled.insert(key.clone());
                }
            }
            _ => errs.push(format!("invalid module switch \"{key}\"")),
        }
    }
    if errs.is_empty() {
        Ok(disabled)
    } else {
        Err(errs)
    }
}

pub fn load_disabled_modules(home: &Path) -> Option<HashSet<String>> {
    let path = home.join(".agentkit").join("config.json");
    let obj = match read_config_object(&path) {
        Ok(Some(obj)) => obj,
        Ok(None) => return Some(HashSet::new()),
        Err(_) => return None,
    };
    parse_modules(obj.get("modules")).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_modules_accepts_doc_switch() {
        assert!(MODULES.contains(&"doc"));
        let enabled = parse_modules(Some(&json!({"doc": true}))).unwrap();
        assert!(!enabled.contains("doc"));
        let disabled = parse_modules(Some(&json!({"doc": false}))).unwrap();
        assert!(disabled.contains("doc"));
        let bad = parse_modules(Some(&json!({"doc": "false"}))).unwrap_err();
        assert_eq!(bad, vec!["invalid module switch \"doc\"".to_string()]);
    }
}
