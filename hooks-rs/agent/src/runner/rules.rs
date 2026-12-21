use crate::adapters::EventWithoutLaunch;
use crate::config::{module_config, LoadedHostConfig};
use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::modules::ConfigProblem;
use crate::shapes::{
    is_no_entry, path_dirname, path_join, path_join3, real_path,
    resolve_from, resolve_single, Agent, HookEventName, HookRule, LoadedRule, RuleConflict,
    RuleSet, RunnerPaths, ToolClass, MAX_HOOK_TIMEOUT_SECONDS,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

const RULE_SUFFIX: &str = ".json";

fn is_tool_event(event: HookEventName) -> bool {
    matches!(
        event,
        HookEventName::PreTool | HookEventName::PermissionRequest | HookEventName::PostTool
    )
}

fn expand_home(value: &str, home: &str) -> String {
    if value == "~" {
        home.to_string()
    } else if let Some(rest) = value.strip_prefix("~/") {
        let joined = path_join(home, rest);
        if rest.ends_with('/') && joined != "/" {
            format!("{joined}/")
        } else {
            joined
        }
    } else {
        value.to_string()
    }
}

fn parse_members<T, F>(value: Option<&Value>, parse: F, label: &str) -> Result<Vec<T>, String>
where
    F: Fn(&str) -> Option<T>,
{
    let Some(items) = value.and_then(Value::as_array) else {
        return Err(format!("\"{label}\" must be a non-empty list"));
    };
    if items.is_empty() {
        return Err(format!("\"{label}\" must be a non-empty list"));
    }
    let mut members = Vec::with_capacity(items.len());
    for item in items {
        match item.as_str().and_then(&parse) {
            Some(m) => members.push(m),
            None => {
                let repr = serde_json::to_string(item).unwrap_or_else(|_| item.to_string());
                return Err(format!("\"{label}\" has the unknown value {repr}"));
            }
        }
    }
    Ok(members)
}

pub fn parse_rule(entry: &Value, home: &str) -> Result<HookRule, String> {
    let Some(obj) = entry.as_object() else {
        return Err("the file does not hold a JSON object".to_string());
    };
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "events" | "command" | "toolClasses" | "agents" | "automated" | "timeoutSeconds"
        ) {
            return Err(format!("unknown key \"{key}\""));
        }
    }
    let events = parse_members(obj.get("events"), HookEventName::parse, "events")?;
    let command = match obj.get("command").and_then(Value::as_array) {
        Some(items)
            if items.iter().all(|v| v.is_string())
                && items
                    .first()
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty()) =>
        {
            items
                .iter()
                .map(|v| expand_home(v.as_str().unwrap_or(""), home))
                .collect::<Vec<_>>()
        }
        _ => {
            return Err(
                "\"command\" must be a list of strings that starts with a program".to_string(),
            );
        }
    };
    if obj.contains_key("toolClasses") && events.iter().any(|&ev| !is_tool_event(ev)) {
        return Err(
            "\"toolClasses\" is only for rules whose events are all PreTool, PermissionRequest or PostTool"
                .to_string(),
        );
    }
    let tool_classes = if obj.contains_key("toolClasses") {
        Some(parse_members(
            obj.get("toolClasses"),
            ToolClass::parse,
            "toolClasses",
        )?)
    } else {
        None
    };
    let agents = if obj.contains_key("agents") {
        Some(parse_members(obj.get("agents"), Agent::parse, "agents")?)
    } else {
        None
    };
    let automated = match obj.get("automated") {
        None => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => return Err("\"automated\" must be a boolean".to_string()),
    };
    let timeout_seconds = match obj.get("timeoutSeconds") {
        None => None,
        Some(Value::Number(n)) => match n.as_f64() {
            Some(v) if v.is_finite() && v > 0.0 && v <= MAX_HOOK_TIMEOUT_SECONDS => Some(v),
            _ => {
                return Err(format!(
                    "\"timeoutSeconds\" must be a number from above 0 to {MAX_HOOK_TIMEOUT_SECONDS}"
                ));
            }
        },
        Some(_) => {
            return Err(format!(
                "\"timeoutSeconds\" must be a number from above 0 to {MAX_HOOK_TIMEOUT_SECONDS}"
            ));
        }
    };
    Ok(HookRule {
        events,
        command,
        tool_classes,
        agents,
        automated,
        timeout_seconds,
    })
}

pub fn rule_file(dir: &str, name: &str) -> String {
    path_join(dir, &format!("{name}{RULE_SUFFIX}"))
}

pub(super) fn hook_label(rule: &LoadedRule) -> String {
    match &rule.project {
        None => rule.name.clone(),
        Some(_) => format!("project:{}", rule.name),
    }
}

struct FolderRules {
    rules: Vec<LoadedRule>,
    problems: Vec<String>,
    entries: Vec<(String, String)>,
}

fn read_rule_folder(hooks_dir: &str, home: &str, project: Option<&str>) -> FolderRules {
    let dir_entries = match fs::read_dir(hooks_dir) {
        Ok(entries) => entries,
        Err(err) => {
            if is_no_entry(&err) && fs::symlink_metadata(hooks_dir).is_err() {
                return FolderRules {
                    rules: Vec::new(),
                    problems: Vec::new(),
                    entries: Vec::new(),
                };
            }
            return FolderRules {
                rules: Vec::new(),
                problems: vec![format!("{hooks_dir}: {err}")],
                entries: Vec::new(),
            };
        }
    };

    let mut problems = Vec::new();
    let mut names: Vec<String> = dir_entries
        .filter_map(|e| {
            e.map_err(|err| problems.push(format!("{hooks_dir}: {err}")))
                .ok()
        })
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|file| file.ends_with(RULE_SUFFIX) && file.len() > RULE_SUFFIX.len())
        .map(|file| file[..file.len() - RULE_SUFFIX.len()].to_string())
        .collect();
    // UTF-8 byte order equals Unicode code point order.
    names.sort();

    let mut rules = Vec::new();
    let mut entries = Vec::new();
    for name in names {
        let file = rule_file(hooks_dir, &name);
        let mut counted = false;
        let parsed: Result<Option<HookRule>, String> = (|| {
            let meta = fs::metadata(&file).map_err(|e| e.to_string())?;
            if !meta.is_file() {
                return Ok(None);
            }
            entries.push((name.clone(), file.clone()));
            counted = true;
            let bytes = fs::read(&file).map_err(|e| e.to_string())?;
            let text = String::from_utf8_lossy(&bytes);
            let json = parse_json_unbounded(&text).map_err(|e| e.to_string())?;
            parse_rule(&json, home).map(Some)
        })();
        match parsed {
            Ok(None) => continue,
            Ok(Some(rule)) => rules.push(LoadedRule {
                name,
                dir: hooks_dir.to_string(),
                project: project.map(ToString::to_string),
                rule,
            }),
            Err(problem) => {
                if !counted {
                    entries.push((name, file.clone()));
                }
                problems.push(format!("{file}: {problem}"));
            }
        }
    }
    FolderRules {
        rules,
        problems,
        entries,
    }
}

pub struct UserRuleSet {
    pub rules: Vec<LoadedRule>,
    pub problems: Vec<String>,
    pub conflicts: Vec<RuleConflict>,
    pub all_names: HashSet<String>,
    pub disabled_hooks: HashSet<String>,
    pub config_problems: Vec<ConfigProblem>,
    pub config_path: String,
    pub hook_dirs: HashSet<String>,
}

pub fn load_user_rules(paths: &RunnerPaths) -> UserRuleSet {
    configured_rules(paths, module_config(paths, None).0)
}

pub(crate) fn configured_rules(paths: &RunnerPaths, host_config: LoadedHostConfig) -> UserRuleSet {
    let mut dirs: Vec<String> = host_config
        .config
        .sources
        .iter()
        .map(|dir| path_join(dir, "hooks"))
        .collect();
    dirs.push(paths.hooks_dir.clone());
    let hook_dirs: HashSet<String> = dirs.iter().filter_map(|d| real_path(d).ok()).collect();

    let mut problems = Vec::new();
    let mut all_rules = Vec::new();
    let mut files_by_name_order: Vec<String> = Vec::new();
    let mut files_by_name: HashMap<String, Vec<String>> = HashMap::new();
    for dir in &dirs {
        let folder = read_rule_folder(dir, &paths.home, None);
        problems.extend(folder.problems);
        all_rules.extend(folder.rules);
        for (name, file) in folder.entries {
            match files_by_name.get_mut(&name) {
                Some(list) => list.push(file),
                None => {
                    files_by_name_order.push(name.clone());
                    files_by_name.insert(name, vec![file]);
                }
            }
        }
    }

    let mut conflicts = Vec::new();
    let mut colliding = HashSet::new();
    for name in &files_by_name_order {
        if let Some(files) = files_by_name.get(name) {
            if files.len() < 2 {
                continue;
            }
            colliding.insert(name.clone());
            let first = &files[0];
            for duplicate in &files[1..] {
                conflicts.push(RuleConflict {
                    path: duplicate.clone(),
                    text: format!("duplicate hook name \"{name}\" (also defined at {first})"),
                });
            }
        }
    }

    let mut rules: Vec<LoadedRule> = all_rules
        .into_iter()
        .filter(|loaded| {
            !colliding.contains(&loaded.name)
                && !host_config.config.disabled_hooks.contains(&loaded.name)
        })
        .collect();
    rules.sort_by(|a, b| a.name.cmp(&b.name));

    let all_names = files_by_name.into_keys().collect();
    UserRuleSet {
        rules,
        problems,
        conflicts,
        all_names,
        disabled_hooks: host_config.config.disabled_hooks,
        config_problems: host_config.problems,
        config_path: host_config.path,
        hook_dirs,
    }
}

fn project_hooks_dir(
    cwd: &str,
    excluded_dirs: &HashSet<String>,
    problems: &mut Vec<String>,
) -> Option<String> {
    let mut folder = resolve_single(cwd);
    loop {
        let candidate = path_join3(&folder, ".agentkit", "hooks");
        match fs::symlink_metadata(&candidate) {
            Err(err) if is_no_entry(&err) => {}
            Err(err) => problems.push(format!("{candidate}: {err}")),
            Ok(_) => match real_path(&candidate) {
                Ok(real) if excluded_dirs.contains(&real) => {}
                Ok(real) if Path::new(&real).is_dir() => return Some(candidate),
                Ok(_) => problems.push(format!(
                    "{candidate}: {}",
                    std::io::ErrorKind::NotADirectory
                )),
                Err(err) => problems.push(format!("{candidate}: {err}")),
            },
        }
        let parent = path_dirname(&folder);
        if parent == folder {
            return None;
        }
        folder = parent;
    }
}

pub struct HookRules {
    pub user: UserRuleSet,
    pub project: RuleSet,
}

pub fn load_hook_rules(cwd: &str, paths: &RunnerPaths) -> HookRules {
    let user = load_user_rules(paths);
    let mut project = RuleSet {
        rules: Vec::new(),
        problems: Vec::new(),
        conflicts: Vec::new(),
    };
    if let Some(dir) = project_hooks_dir(cwd, &user.hook_dirs, &mut project.problems) {
        let root = path_dirname(&path_dirname(&dir));
        let folder = read_rule_folder(&dir, &paths.home, Some(&root));
        project.rules = folder.rules;
        project.problems.extend(folder.problems);
    }
    HookRules { user, project }
}

pub(super) fn select_rules<'a>(
    rules: &'a [LoadedRule],
    event: &EventWithoutLaunch,
    automated: bool,
) -> Vec<&'a LoadedRule> {
    let event_name = event.event_name();
    let tool_class = event.tool_class();
    rules
        .iter()
        .filter(|loaded| {
            let r = &loaded.rule;
            r.events.contains(&event_name)
                && r.agents
                    .as_deref()
                    .unwrap_or(&Agent::ALL)
                    .contains(&event.agent)
                && r.automated.is_none_or(|a| a == automated)
                && r.tool_classes
                    .as_deref()
                    .is_none_or(|classes| tool_class.is_some_and(|tc| classes.contains(&tc)))
        })
        .collect()
}

pub fn resolve_program(program: &str, hooks_dir: &str) -> String {
    if program.starts_with('/') {
        return program.to_string();
    }
    let local = resolve_from(hooks_dir, program);
    if Path::new(&local).exists() || program.contains('/') {
        local
    } else {
        program.to_string()
    }
}
