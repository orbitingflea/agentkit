use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use agentkit_helper_hook::{due, load_state, HelperState, MarkCursor};
use serde_json::Value;

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("{prefix}-{}-{nanos}-{seq}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn parity_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("helper")
        .join("parity")
}

fn load_vectors(filename: &str) -> Vec<Value> {
    let path = parity_dir().join(filename);
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let payload: Value = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
    assert_eq!(
        payload.get("schema_version").and_then(Value::as_u64),
        Some(1),
        "unexpected schema_version in {}",
        path.display()
    );
    let vectors = payload
        .get("vectors")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("missing vectors array in {}", path.display()));
    assert!(!vectors.is_empty(), "empty vectors in {}", path.display());
    vectors.clone()
}

fn json_as_i128(val: &Value, context: &str) -> i128 {
    if let Some(i) = val.as_i64() {
        i128::from(i)
    } else if let Some(u) = val.as_u64() {
        i128::from(u)
    } else {
        panic!("expected exact integer for {context}, got {val}");
    }
}

fn json_to_toml(value: &Value) -> toml::Value {
    match value {
        Value::Bool(b) => toml::Value::Boolean(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                toml::Value::Integer(i)
            } else if let Some(f) = n.as_f64() {
                toml::Value::Float(f)
            } else {
                panic!("unsupported JSON number in parity vector: {n}");
            }
        }
        Value::String(s) => toml::Value::String(s.clone()),
        Value::Array(arr) => toml::Value::Array(arr.iter().map(json_to_toml).collect()),
        Value::Object(map) => {
            let mut tbl = toml::Table::new();
            for (k, v) in map {
                if !v.is_null() {
                    tbl.insert(k.clone(), json_to_toml(v));
                }
            }
            toml::Value::Table(tbl)
        }
        Value::Null => panic!("unexpected JSON null inside helper_cfg"),
    }
}

#[test]
fn all_shared_parity_json_files_are_executed() {
    let dir = parity_dir();
    let mut files: Vec<String> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to list {}: {e}", dir.display()))
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".json"))
        .collect();
    files.sort();
    assert_eq!(
        files,
        vec!["due.json".to_string(), "load_state.json".to_string()],
        "add a Rust runner for any new tests/parity/*.json vector file"
    );
}

#[test]
fn load_state_matches_shared_parity_vectors() {
    let tmp = TempDirGuard::new("agentkit-helper-shared-load-state");
    for (idx, vec) in load_vectors("load_state.json").iter().enumerate() {
        let id = vec["id"].as_str().expect("vector id");
        let now = vec["now"].as_f64().expect("vector now");
        let root = tmp.path().join(format!("{idx}-{id}"));
        fs::create_dir_all(&root).unwrap();

        match &vec["raw_json"] {
            Value::Null => {}
            Value::String(raw) => fs::write(root.join("state.json"), raw).unwrap(),
            other => panic!("unexpected raw_json in vector `{id}`: {other}"),
        }

        let expected_obj = vec["expected"].as_object().expect("expected object");
        let expected = HelperState {
            ran_at: expected_obj["ran_at"].as_f64().expect("expected ran_at"),
            cursor: MarkCursor::FileBytes(json_as_i128(&expected_obj["size_bytes"], id)),
            retry_at: expected_obj["retry_at"]
                .as_f64()
                .expect("expected retry_at"),
        };

        let actual = load_state(&root, now);
        assert_eq!(actual, expected, "load_state parity vector `{id}`");
    }
}

#[test]
fn due_matches_shared_parity_vectors() {
    for vec in load_vectors("due.json") {
        let id = vec["id"].as_str().expect("vector id");
        let now = vec["now"].as_f64().expect("vector now");
        let helper_cfg = match json_to_toml(&vec["helper_cfg"]) {
            toml::Value::Table(tbl) => tbl,
            other => panic!("helper_cfg must be an object in `{id}`, got {other:?}"),
        };
        let event = vec["event"].as_object().expect("event object");
        let mark = vec["mark"].as_object().expect("mark object");
        let cursor = match mark.get("cursor").and_then(Value::as_object) {
            Some(c) if c.get("kind").and_then(Value::as_str) == Some("t3") => MarkCursor::T3,
            Some(c) => MarkCursor::FileBytes(
                c.get("byte_offset").map_or(0, |v| json_as_i128(v, id)),
            ),
            None => MarkCursor::FileBytes(0),
        };
        let state = HelperState {
            ran_at: mark.get("ran_at").and_then(Value::as_f64).unwrap_or(0.0),
            cursor,
            retry_at: 0.0,
        };
        let transcript_size = vec["transcript_size"]
            .as_u64()
            .expect("transcript_size u64");
        let expected = vec["expected"].as_bool().expect("expected bool");

        let actual = due(&helper_cfg, event, &state, transcript_size, now);
        assert_eq!(actual, expected, "due parity vector `{id}`");
    }
}
