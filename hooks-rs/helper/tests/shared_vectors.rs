use std::fs;
use std::path::{Path, PathBuf};

use agentkit_helper_hook::{due, load_state, HelperState};
use agentkit_hook_common::files::random_hex;
use serde_json::Value;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", random_hex(6)));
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
    val.as_number()
        .and_then(serde_json::Number::as_i128)
        .unwrap_or_else(|| panic!("expected exact integer for {context}, got {val}"))
}

fn json_to_toml(value: &Value) -> toml::Value {
    match value {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                toml::Value::Integer(i)
            } else if let Some(f) = n.as_f64() {
                toml::Value::Float(f)
            } else {
                panic!("unsupported JSON number in parity vector: {n}");
            }
        }
        Value::Bool(b) => toml::Value::Boolean(*b),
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
        other => panic!("unexpected JSON value inside helper_cfg: {other}"),
    }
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
            size_bytes: json_as_i128(&expected_obj["size_bytes"], id),
            size_session: None,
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
        let state = HelperState {
            ran_at: mark.get("ran_at").and_then(Value::as_f64).unwrap_or(0.0),
            size_bytes: mark.get("size_bytes").map_or(0, |v| json_as_i128(v, id)),
            size_session: None,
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

#[test]
fn future_timestamp_clamp_does_not_slide_with_clock_and_preserves_ran_at_cadence() {
    let guard = TempDirGuard::new("agentkit-helper-clamp");
    let tmp = guard.path();

    // Corrupt far-future retry_at resets to 0.0 across clock advances instead of sliding forward.
    fs::write(tmp.join("state.json"), r#"{"retry_at": 1560.0}"#).unwrap();
    assert_eq!(load_state(tmp, 1000.0).retry_at, 0.0);
    assert_eq!(load_state(tmp, 1030.0).retry_at, 0.0);

    let cfg: toml::Table = toml::from_str(
        r#"
launches = ["t3-thread"]
when = [{ events = ["PostTool"], every_s = 30 }]
"#,
    )
    .unwrap();
    let ev = serde_json::json!({"event": "PostTool", "launch": "t3-thread"})
        .as_object()
        .unwrap()
        .clone();

    // Future ran_at (> now) resets to 0.0 on reload so read-only hooks never starve every_s rules (#198/#199).
    fs::write(
        tmp.join("state.json"),
        r#"{"mark":{"ran_at":1060.0,"size_bytes":100},"retry_at":1030.0}"#,
    )
    .unwrap();
    let st_1000 = load_state(tmp, 1000.0);
    assert_eq!(st_1000.ran_at, 0.0);
    assert_eq!(st_1000.retry_at, 1030.0);
    assert!(due(&cfg, &ev, &st_1000, 200, 1000.0));

    let st_1030 = load_state(tmp, 1030.0);
    assert_eq!(st_1030.ran_at, 0.0);
    assert_eq!(st_1030.retry_at, 1030.0);
    assert!(due(&cfg, &ev, &st_1030, 200, 1030.0));

    // Normal persisted ran_at <= now preserves every_s cadence across disk reloads (#199).
    fs::write(
        tmp.join("state.json"),
        r#"{"mark":{"ran_at":1000.0,"size_bytes":100},"retry_at":0.0}"#,
    )
    .unwrap();
    let st_now = load_state(tmp, 1000.0);
    assert_eq!(st_now.ran_at, 1000.0);
    assert!(!due(&cfg, &ev, &st_now, 200, 1000.0));
    let st_later = load_state(tmp, 1030.0);
    assert_eq!(st_later.ran_at, 1000.0);
    assert!(due(&cfg, &ev, &st_later, 200, 1030.0));
}
