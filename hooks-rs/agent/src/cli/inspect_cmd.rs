use crate::config::{load_host_config, ConfigProblem};
use crate::runner::{load_hook_rules, load_user_rules, UserRuleSet};
use crate::shapes::{
    error_log_lines, runner_paths, Agent, HookEventName, HookRule, LoadedRule, RuleConflict,
    RuleSet, RunnerPaths, ToolClass,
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
pub struct InspectProblem {
    pub path: String,
    pub text: String,
}

impl From<ConfigProblem> for InspectProblem {
    fn from(problem: ConfigProblem) -> Self {
        Self {
            path: problem.path,
            text: problem.text,
        }
    }
}

impl From<RuleConflict> for InspectProblem {
    fn from(conflict: RuleConflict) -> Self {
        Self {
            path: conflict.path,
            text: conflict.text,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectConfig {
    pub path: String,
    pub sources: Vec<String>,
    pub disabled_hooks: Vec<String>,
    pub problems: Vec<InspectProblem>,
}

fn serialize_opt_timeout<S>(value: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        Some(v) => {
            if v.is_finite() && *v >= 0.0 && v.fract() == 0.0 && *v <= (u64::MAX as f64) {
                serializer.serialize_u64(*v as u64)
            } else {
                serializer.serialize_f64(*v)
            }
        }
        None => serializer.serialize_none(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectHookRule {
    pub events: Vec<HookEventName>,
    pub command: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_classes: Option<Vec<ToolClass>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agents: Option<Vec<Agent>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub automated: Option<bool>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_timeout"
    )]
    pub timeout_seconds: Option<f64>,
}

impl From<HookRule> for InspectHookRule {
    fn from(rule: HookRule) -> Self {
        Self {
            events: rule.events,
            command: rule.command,
            tool_classes: rule.tool_classes,
            agents: rule.agents,
            automated: rule.automated,
            timeout_seconds: rule.timeout_seconds,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectLoadedRule {
    pub name: String,
    pub dir: String,
    pub project: Option<String>,
    pub rule: InspectHookRule,
}

impl From<LoadedRule> for InspectLoadedRule {
    fn from(loaded: LoadedRule) -> Self {
        Self {
            name: loaded.name,
            dir: loaded.dir,
            project: loaded.project,
            rule: InspectHookRule::from(loaded.rule),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectRuleSet {
    pub rules: Vec<InspectLoadedRule>,
    pub problems: Vec<String>,
    pub conflicts: Vec<InspectProblem>,
}

impl From<RuleSet> for InspectRuleSet {
    fn from(set: RuleSet) -> Self {
        Self {
            rules: set.rules.into_iter().map(InspectLoadedRule::from).collect(),
            problems: set.problems,
            conflicts: set
                .conflicts
                .into_iter()
                .map(InspectProblem::from)
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectUserRuleSet {
    pub rules: Vec<InspectLoadedRule>,
    pub problems: Vec<String>,
    pub conflicts: Vec<InspectProblem>,
    pub all_names: Vec<String>,
}

impl From<UserRuleSet> for InspectUserRuleSet {
    fn from(set: UserRuleSet) -> Self {
        let mut all_names: Vec<String> = set.all_names.into_iter().collect();
        all_names.sort();
        Self {
            rules: set.rules.into_iter().map(InspectLoadedRule::from).collect(),
            problems: set.problems,
            conflicts: set
                .conflicts
                .into_iter()
                .map(InspectProblem::from)
                .collect(),
            all_names,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InspectReport {
    pub config: InspectConfig,
    pub user: Option<InspectUserRuleSet>,
    pub projects: Vec<InspectRuleSet>,
    pub recent_failures: Vec<String>,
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
    let loaded_config = load_host_config(&paths.home);
    let mut disabled_hooks: Vec<String> = loaded_config.config.disabled_hooks.into_iter().collect();
    disabled_hooks.sort();
    let config = InspectConfig {
        path: loaded_config.path,
        sources: loaded_config.config.sources,
        disabled_hooks,
        problems: loaded_config
            .problems
            .into_iter()
            .map(InspectProblem::from)
            .collect(),
    };

    let mut loaded_user: Option<UserRuleSet> = None;
    let mut projects = Vec::with_capacity(args.projects_of.len());
    for dir in &args.projects_of {
        let hook_rules = load_hook_rules(dir, &paths);
        if args.user && loaded_user.is_none() {
            loaded_user = Some(hook_rules.user);
        }
        projects.push(InspectRuleSet::from(hook_rules.project));
    }
    let user = if args.user {
        Some(InspectUserRuleSet::from(
            loaded_user.unwrap_or_else(|| load_user_rules(&paths)),
        ))
    } else {
        None
    };

    InspectReport {
        config,
        user,
        projects,
        recent_failures: recent_failures(&paths),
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
