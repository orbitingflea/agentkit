use crate::config::{module_config, ConfigProblem};
use crate::runner::{configured_rules, load_hook_rules, part_names, UserRuleSet};
use crate::shapes::{
    error_log_lines, runner_paths, LoadedRule, RuleConflict, RuleSet, RunnerPaths,
};
use serde::Serialize;

pub const INSPECT_USAGE: &str = "inspect --json [--user] [--project-of <dir>]...";

const RECENT_FAILURES: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectArgs {
    pub user: bool,
    pub projects_of: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectConfig {
    pub path: String,
    pub sources: Vec<String>,
    pub disabled_hooks: Vec<String>,
    pub problems: Vec<ConfigProblem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub module_sources: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectUserRuleSet {
    pub rules: Vec<LoadedRule>,
    pub problems: Vec<String>,
    pub conflicts: Vec<RuleConflict>,
    pub all_names: Vec<String>,
}

impl From<UserRuleSet> for InspectUserRuleSet {
    fn from(set: UserRuleSet) -> Self {
        let mut all_names: Vec<String> = set.all_names.into_iter().collect();
        all_names.sort();
        Self {
            rules: set.rules,
            problems: set.problems,
            conflicts: set.conflicts,
            all_names,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectReport {
    pub config: InspectConfig,
    pub user: Option<InspectUserRuleSet>,
    pub projects: Vec<RuleSet>,
    pub recent_failures: Vec<String>,
    pub built_in_programs: Vec<&'static str>,
}

pub fn parse_inspect_args(args: &[String]) -> Option<InspectArgs> {
    let mut json = false;
    let mut user = false;
    let mut projects_of = Vec::new();
    let mut at = 0usize;
    while let Some(word) = args.get(at).map(String::as_str) {
        if word == "--json" {
            json = true;
            at += 1;
        } else if word == "--user" {
            user = true;
            at += 1;
        } else if let Some(val) = word.strip_prefix("--project-of=") {
            if val.is_empty() {
                return None;
            }
            projects_of.push(val.to_string());
            at += 1;
        } else if word == "--project-of" {
            at += 1;
            let val = args.get(at)?;
            if val.is_empty() {
                return None;
            }
            projects_of.push(val.clone());
            at += 1;
        } else {
            return None;
        }
    }
    if !json {
        return None;
    }
    Some(InspectArgs { user, projects_of })
}

fn recent_failures(paths: &RunnerPaths) -> Vec<String> {
    let lines = error_log_lines(paths);
    let start = lines.len().saturating_sub(RECENT_FAILURES);
    lines.into_iter().skip(start).collect()
}

pub fn inspect_hooks(home: Option<&str>, args: &InspectArgs) -> InspectReport {
    let paths = runner_paths(home);
    let (loaded_config, module_sources) =
        module_config(&paths, std::env::var("AGENTKIT_ASSETS_DIR").ok());
    let user = args
        .user
        .then(|| InspectUserRuleSet::from(configured_rules(&paths, loaded_config.clone())));
    let mut disabled_hooks: Vec<String> = loaded_config.config.disabled_hooks.into_iter().collect();
    disabled_hooks.sort();
    let config = InspectConfig {
        path: loaded_config.path,
        sources: loaded_config.config.sources,
        disabled_hooks,
        problems: loaded_config.problems,
        module_sources,
    };

    let projects = args
        .projects_of
        .iter()
        .map(|dir| load_hook_rules(dir, &paths).project)
        .collect();

    InspectReport {
        config,
        user,
        projects,
        recent_failures: recent_failures(&paths),
        built_in_programs: part_names(),
    }
}

pub fn run_inspect_cli<F>(args: &[String], home: Option<&str>, usage: &str, print: &mut F) -> i32
where
    F: FnMut(&str) -> bool,
{
    let Some(parsed) = parse_inspect_args(args) else {
        print(&format!("error: inspect takes {INSPECT_USAGE}\n{usage}"));
        return 1;
    };
    let report = inspect_hooks(home, &parsed);
    let line = format!(
        "{}\n",
        serde_json::to_string(&report).unwrap_or_else(|_| "{}".to_string())
    );
    if print(&line) {
        0
    } else {
        1
    }
}
