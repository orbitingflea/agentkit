use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use agentkit_helper_hook::{due, load_state, normalize_json_nonfinite_numbers, MarkCursor};

fn make_temp_dir(prefix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "{prefix}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn state_loader_handles_overflow_floats_and_negative_growth() {
    let tmp = make_temp_dir("agentkit-helper-state-test");
    let raw = r#"{"mark":{"ran_at":1e400,"cursor":{"byte_offset":5000}},"retry_at":100.5,"extra":NaN}"#;
    let normalized = normalize_json_nonfinite_numbers(raw);
    assert!(serde_json::from_str::<serde_json::Value>(&normalized).is_ok());

    fs::write(tmp.join("state.json"), raw).unwrap();
    let st = load_state(&tmp, 200.0);
    assert_eq!(st.ran_at, 0.0);
    assert_eq!(st.cursor, MarkCursor::FileBytes(5000));
    assert_eq!(st.retry_at, 100.5);

    // Future retry_at beyond now+60 clamps to 0.0; valid within now+60 preserved.
    fs::write(
        tmp.join("state.json"),
        r#"{"mark":{"ran_at":150.0,"cursor":{"byte_offset":2000}},"retry_at":250.0}"#,
    )
    .unwrap();
    let st2 = load_state(&tmp, 200.0);
    assert_eq!(st2.ran_at, 150.0);
    assert_eq!(st2.cursor, MarkCursor::FileBytes(2000));
    assert_eq!(st2.retry_at, 250.0);

    fs::write(
        tmp.join("state.json"),
        r#"{"mark":{"ran_at":150.0,"cursor":{"byte_offset":2000}},"retry_at":300.0}"#,
    )
    .unwrap();
    let st3 = load_state(&tmp, 200.0);
    assert_eq!(st3.retry_at, 0.0);

    // Negative growth (shrunk transcript) must not satisfy growth_bytes > 0 and must not panic.
    let helper_cfg: toml::Table = toml::from_str(
        r#"
launches = ["t3-thread"]
when = [{ events = ["PostTool"], growth_bytes = 500.5, every_s = 10 }]
"#,
    )
    .unwrap();
    let ev = serde_json::json!({"event": "PostTool", "launch": "t3-thread"})
        .as_object()
        .unwrap()
        .clone();
    assert!(!due(&helper_cfg, &ev, &st2, 100, 200.0));
    assert!(!due(&helper_cfg, &ev, &st2, 2500, 200.0));
    assert!(due(&helper_cfg, &ev, &st2, 2501, 200.0));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn state_loader_rejects_leading_zero_overflowing_numbers() {
    let tmp = make_temp_dir("agentkit-helper-leading-zero-test");

    for bad in [
        r#"{"mark":{"ran_at":01e400,"cursor":{"byte_offset":5000}},"retry_at":100.5}"#,
        r#"{"mark":{"ran_at":-01e400,"cursor":{"byte_offset":5000}},"retry_at":100.5}"#,
        r#"{"mark":{"ran_at":00.5e400,"cursor":{"byte_offset":5000}},"retry_at":100.5}"#,
    ] {
        let normalized = normalize_json_nonfinite_numbers(bad);
        assert!(
            serde_json::from_str::<serde_json::Value>(&normalized).is_err(),
            "leading-zero overflowing token must remain invalid JSON: {bad} -> {normalized}"
        );
        fs::write(tmp.join("state.json"), bad).unwrap();
        let st = load_state(&tmp, 200.0);
        assert_eq!(st.ran_at, 0.0);
        assert_eq!(st.cursor, MarkCursor::FileBytes(0));
        assert_eq!(st.retry_at, 0.0);
    }

    // Valid single-zero fractional overflowing numbers still normalize to null and keep sibling fields.
    for valid_overflow in [
        r#"{"mark":{"ran_at":0.5e400,"cursor":{"byte_offset":5000}},"retry_at":100.5}"#,
        r#"{"mark":{"ran_at":-0.5e400,"cursor":{"byte_offset":5000}},"retry_at":100.5}"#,
    ] {
        let normalized = normalize_json_nonfinite_numbers(valid_overflow);
        assert!(
            serde_json::from_str::<serde_json::Value>(&normalized).is_ok(),
            "valid overflowing JSON float should normalize: {valid_overflow} -> {normalized}"
        );
        fs::write(tmp.join("state.json"), valid_overflow).unwrap();
        let st = load_state(&tmp, 200.0);
        assert_eq!(st.ran_at, 0.0);
        assert_eq!(st.cursor, MarkCursor::FileBytes(5000));
        assert_eq!(st.retry_at, 100.5);
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn due_matches_python_boolean_growth_bytes_and_every_s() {
    let st = agentkit_helper_hook::HelperState {
        ran_at: 100.0,
        cursor: MarkCursor::FileBytes(500),
        retry_at: 0.0,
    };
    let ev = serde_json::json!({"event": "PostTool", "launch": "t3-thread"})
        .as_object()
        .unwrap()
        .clone();

    let cfg_growth_true: toml::Table = toml::from_str(
        r#"
launches = ["t3-thread"]
when = [{ events = ["PostTool"], growth_bytes = true, every_s = 0 }]
"#,
    )
    .unwrap();
    assert!(!due(&cfg_growth_true, &ev, &st, 499, 200.0));
    assert!(!due(&cfg_growth_true, &ev, &st, 500, 200.0));
    assert!(due(&cfg_growth_true, &ev, &st, 501, 200.0));

    let cfg_growth_false: toml::Table = toml::from_str(
        r#"
launches = ["t3-thread"]
when = [{ events = ["PostTool"], growth_bytes = false, every_s = 0 }]
"#,
    )
    .unwrap();
    assert!(due(&cfg_growth_false, &ev, &st, 400, 200.0));
    assert!(due(&cfg_growth_false, &ev, &st, 500, 200.0));

    let cfg_every_true: toml::Table = toml::from_str(
        r#"
launches = ["t3-thread"]
when = [{ events = ["PostTool"], every_s = true }]
"#,
    )
    .unwrap();
    assert!(!due(&cfg_every_true, &ev, &st, 500, 100.5));
    assert!(due(&cfg_every_true, &ev, &st, 500, 101.0));
}

#[test]
fn future_timestamp_clamp_does_not_slide_with_clock_and_preserves_ran_at_cadence() {
    let tmp = make_temp_dir("agentkit-helper-d3-clamp-test");

    // Corrupt far-future retry_at resets to 0.0 across clock advances instead of sliding forward.
    fs::write(tmp.join("state.json"), r#"{"retry_at": 1560.0}"#).unwrap();
    assert_eq!(load_state(&tmp, 1000.0).retry_at, 0.0);
    assert_eq!(load_state(&tmp, 1030.0).retry_at, 0.0);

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
        r#"{"mark":{"ran_at":1060.0,"cursor":{"byte_offset":100}},"retry_at":1030.0}"#,
    )
    .unwrap();
    let st_1000 = load_state(&tmp, 1000.0);
    assert_eq!(st_1000.ran_at, 0.0);
    assert_eq!(st_1000.retry_at, 1030.0);
    assert!(due(&cfg, &ev, &st_1000, 200, 1000.0));

    let st_1030 = load_state(&tmp, 1030.0);
    assert_eq!(st_1030.ran_at, 0.0);
    assert_eq!(st_1030.retry_at, 1030.0);
    assert!(due(&cfg, &ev, &st_1030, 200, 1030.0));

    // Normal persisted ran_at <= now preserves every_s cadence across disk reloads (#199).
    fs::write(
        tmp.join("state.json"),
        r#"{"mark":{"ran_at":1000.0,"cursor":{"byte_offset":100}},"retry_at":0.0}"#,
    )
    .unwrap();
    let st_now = load_state(&tmp, 1000.0);
    assert_eq!(st_now.ran_at, 1000.0);
    assert!(!due(&cfg, &ev, &st_now, 200, 1000.0));
    let st_later = load_state(&tmp, 1030.0);
    assert_eq!(st_later.ran_at, 1000.0);
    assert!(due(&cfg, &ev, &st_later, 200, 1030.0));

    let _ = fs::remove_dir_all(&tmp);
}
