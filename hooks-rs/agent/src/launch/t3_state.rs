use crate::shapes::{canonicalize_base_dir, is_file, is_missing_file, js_trim, path_join3};
use rusqlite::{Connection, OpenFlags};
use std::fs;
use std::time::Duration;

const SQLITE_BUSY_TIMEOUT_MS: u64 = 250;

pub fn t3_state_files(base_dir: &str) -> Vec<String> {
    let canonical = canonicalize_base_dir(base_dir);
    [
        path_join3(&canonical, "userdata", "statev2.sqlite"),
        path_join3(&canonical, "dev", "statev2.sqlite"),
    ]
    .into_iter()
    .filter(|p| is_file(p))
    .collect()
}

pub fn t3_state_file(base_dir: &str) -> Option<String> {
    t3_state_files(base_dir).into_iter().next()
}

pub fn read_codex_t3_thread(base_dir: &str, session_id: &str) -> Option<String> {
    if js_trim(session_id).is_empty() {
        return None;
    }
    for file in t3_state_files(base_dir) {
        let Ok(conn) = Connection::open_with_flags(
            &file,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        ) else {
            continue;
        };
        let _ = conn.busy_timeout(Duration::from_millis(SQLITE_BUSY_TIMEOUT_MS));
        let row: Result<Option<String>, _> = conn.query_row(
            "SELECT pt.thread_id AS thread_id \
             FROM orchestration_v2_projection_provider_threads pt \
             WHERE pt.driver = 'codex' \
               AND json_extract(pt.payload_json, '$.nativeThreadRef.nativeId') = ?1 \
             ORDER BY pt.updated_at DESC \
             LIMIT 1",
            [session_id],
            |r| r.get(0),
        );
        if let Ok(Some(tid)) = row {
            if !tid.is_empty() {
                return Some(tid);
            }
        }
    }
    None
}

const SCHEDULED_FRESH_RUN_SQL: &str = "\
  SELECT EXISTS(\
    SELECT 1 \
    FROM (\
      SELECT provider_thread_id, thread_id \
      FROM orchestration_v2_projection_runs \
      WHERE thread_id = ?1 \
        AND status IN ('preparing', 'starting', 'running', 'waiting') \
      ORDER BY ordinal DESC \
      LIMIT 1\
    ) ar \
    JOIN orchestration_v2_projection_provider_threads pt \
      ON pt.provider_thread_id = ar.provider_thread_id \
     AND pt.thread_id = ar.thread_id \
    JOIN orchestration_v2_projection_runs fr \
      ON fr.thread_id = pt.thread_id \
     AND fr.ordinal = pt.first_run_ordinal \
    WHERE json_extract(fr.payload_json, '$.freshContext') = 1 \
      AND (\
        SELECT json_extract(ti.payload_json, '$.scheduledTaskId') \
        FROM orchestration_v2_projection_turn_items ti \
        WHERE ti.thread_id = fr.thread_id \
          AND ti.type = 'user_message' \
          AND (\
            ti.run_id = fr.run_id \
            OR json_extract(ti.payload_json, '$.messageId') = json_extract(fr.payload_json, '$.userMessageId')\
          ) \
        ORDER BY CASE WHEN ti.run_id = fr.run_id THEN 0 ELSE 1 END, ti.ordinal ASC \
        LIMIT 1\
      ) IS NOT NULL\
  ) AS scheduled_fresh";

pub fn started_by_scheduled_fresh_run(base_dir: &str, thread_id: &str) -> bool {
    if js_trim(thread_id).is_empty() {
        return false;
    }
    let canonical = canonicalize_base_dir(base_dir);
    let candidates = [
        path_join3(&canonical, "userdata", "statev2.sqlite"),
        path_join3(&canonical, "dev", "statev2.sqlite"),
    ];
    let mut checked = 0usize;
    for file in candidates {
        match fs::metadata(&file) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => return true,
            Err(err) if is_missing_file(&err) => continue,
            Err(_) => return true,
        }
        checked += 1;
        let Ok(conn) = Connection::open_with_flags(
            &file,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        ) else {
            return true;
        };
        let _ = conn.busy_timeout(Duration::from_millis(SQLITE_BUSY_TIMEOUT_MS));
        match conn.query_row(SCHEDULED_FRESH_RUN_SQL, [thread_id], |r| r.get::<_, i64>(0)) {
            Ok(1) => return true,
            Ok(_) => {}
            Err(_) => return true,
        }
    }
    checked == 0
}
