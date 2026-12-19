mod common;

use agentkit_hooks_runner::cli::{parse_arguments, runner_home_from_argv0};
use agentkit_hooks_runner::shapes::{runner_paths, try_resolve_home};
use common::temp_dir;
use std::fs;
use std::os::unix::fs::symlink;

#[test]
fn cli_arguments_and_canonical_argv0_home_derivation() {
    let args: Vec<String> = ["run", "claude", "PreToolUse", "--home", "/tmp/h"]
        .into_iter()
        .map(String::from)
        .collect();
    let inv = parse_arguments(&args, Some("/default".to_string())).unwrap();
    assert_eq!(inv.home.as_deref(), Some("/tmp/h"));
    assert_eq!(inv.words, vec!["run", "claude", "PreToolUse"]);

    let eq_args: Vec<String> = ["--home=/tmp/h", "inspect", "--json"]
        .into_iter()
        .map(String::from)
        .collect();
    let inv = parse_arguments(&eq_args, Some("/default".to_string())).unwrap();
    assert_eq!(inv.home.as_deref(), Some("/tmp/h"));
    assert_eq!(inv.words, vec!["inspect", "--json"]);

    let empty_eq: Vec<String> = ["--home=", "inspect"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(parse_arguments(&empty_eq, Some("/default".to_string())).is_none());

    let link_root = temp_dir("agentkit-runner-paths-link");
    let phys_target = link_root.join("homes").join("target");
    let work_dir = link_root.join("homes").join("work");
    let lex_target = link_root.join("target");
    fs::create_dir_all(&phys_target).unwrap();
    fs::create_dir_all(&work_dir).unwrap();
    fs::create_dir_all(&lex_target).unwrap();
    symlink(&work_dir, link_root.join("alias")).unwrap();
    let dotted = format!("{}/alias/../target", link_root.display());
    assert_eq!(
        runner_paths(Some(&dotted)).home,
        fs::canonicalize(&phys_target).unwrap().to_string_lossy()
    );
    let nested_missing = format!("{}/alias/../new/subhome", link_root.display());
    assert!(try_resolve_home(Some(&nested_missing)).is_err());
    let missing_before_up = format!("{}/missing/../target", link_root.display());
    assert!(try_resolve_home(Some(&missing_before_up)).is_err());

    let inbox_args: Vec<String> = ["inbox", "post", "s1", "--home"]
        .into_iter()
        .map(String::from)
        .collect();
    let inv = parse_arguments(&inbox_args, Some("/default".to_string())).unwrap();
    assert_eq!(inv.home.as_deref(), Some("/default"));
    assert_eq!(inv.words, inbox_args);

    assert_eq!(runner_home_from_argv0(Some("agentkit-hooks-runner")), None);
    let installed_bin = phys_target
        .join(".agentkit")
        .join("hooks-runner")
        .join("agentkit-hooks-runner");
    fs::create_dir_all(installed_bin.parent().unwrap()).unwrap();
    fs::write(&installed_bin, b"").unwrap();
    let dotted_bin = format!(
        "{}/alias/../target/.agentkit/hooks-runner/agentkit-hooks-runner",
        link_root.display()
    );
    assert_eq!(
        runner_home_from_argv0(Some(&dotted_bin)),
        Some(
            fs::canonicalize(&phys_target)
                .unwrap()
                .to_string_lossy()
                .into_owned()
        )
    );
    let other_bin = phys_target.join("other").join("agentkit-hooks-runner");
    fs::create_dir_all(other_bin.parent().unwrap()).unwrap();
    fs::write(&other_bin, b"").unwrap();
    assert_eq!(
        runner_home_from_argv0(Some(&other_bin.to_string_lossy())),
        None
    );
    let _ = fs::remove_dir_all(&link_root);

    let root = temp_dir("agentkit-argv0");
    let real_home = root.join("real");
    let link_home = root.join("link");
    let real_bin = real_home
        .join(".agentkit")
        .join("hooks-runner")
        .join("agentkit-hooks-runner");
    fs::create_dir_all(real_bin.parent().unwrap()).unwrap();
    fs::write(&real_bin, b"").unwrap();
    symlink(&real_home, &link_home).unwrap();
    let argv0 = format!(
        "{}/.agentkit/hooks-runner/agentkit-hooks-runner",
        link_home.display()
    );
    assert_eq!(
        runner_home_from_argv0(Some(&argv0)),
        Some(
            fs::canonicalize(&real_home)
                .unwrap()
                .to_string_lossy()
                .into_owned()
        )
    );
    let _ = fs::remove_dir_all(&root);
}
