mod codec;
mod json;
mod model;
mod paths;
mod state;
mod text;
mod time;

pub use codec::{base64url_encode, encode_t3_inbox_target, random_hex};
pub(crate) use json::{normalize_js_json_object, string_or};
pub use json::{
    normalize_lone_surrogates_in_json, parse_json_lenient_surrogates,
    parse_json_unbounded_allow_overflow_null,
};
pub use model::{
    Agent, AgentLaunch, FileEdit, HookEventName, JsonObject, RunnerPaths, ToolCall, ToolClass,
    MAX_SESSION_ID_BYTES,
};
pub(crate) use model::{
    Decision, HookReply, HookRule, LoadedRule, RuleConflict, RuleSet, MAX_HOOK_TIMEOUT_SECONDS,
};
pub(crate) use paths::{
    getuid, is_directory, is_file, is_no_entry, path_basename, path_dirname, path_join3,
    path_relative, try_resolve_from,
};
pub use paths::{path_join, runner_paths, try_resolve_home};
pub use state::{error_log_lines, read_state_file, write_atomic, write_state_file};
pub(crate) use state::{
    log_error, log_record, make_private_folder, make_state_folder, or_logged, process_start,
    read_state_file_typed, state_folder_exists, write_new_file, StateReadError,
};
pub(crate) use text::{parse_js_f64, sanitize_utf16_name, slice_utf16_tail};
pub use text::{safe_name, slice_utf16_safe, utf16_len};
pub use time::{epoch_ms, iso_time, parse_iso_date_ms};
