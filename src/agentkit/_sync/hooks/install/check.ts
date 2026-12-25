import type { HookCheckup } from "../../abstract/hooks.ts";
import { inspectHooks, type InspectReport } from "../inspect.ts";
import { type LoadedRule, type RuleSet, runnerPaths } from "../shapes.ts";
import { wiringFor } from "./apply.ts";
import type { HookProblem } from "./targets.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const isExecutableFile = (path: string): boolean => {
  try {
    NodeFS.accessSync(path, NodeFS.constants.X_OK);
    return NodeFS.statSync(path).isFile();
  } catch {
    return false;
  }
};

const ruleFile = (rule: Pick<LoadedRule, "dir" | "name">): string =>
  NodePath.join(rule.dir, `${rule.name}.json`);

const resolveProgram = (program: string, hooksDir: string): string => {
  if (NodePath.isAbsolute(program)) return program;
  const local = NodePath.resolve(hooksDir, program);
  // A program with a folder part is never left to the system, which would take it from the working folder.
  return NodeFS.existsSync(local) || program.includes(NodePath.sep) ? local : program;
};

const programProblem = (program: string, pathFolders: ReadonlyArray<string>): string | null => {
  if (NodePath.isAbsolute(program)) {
    return isExecutableFile(program) ? null : `${program} is missing or not executable`;
  }
  return pathFolders.some((folder) => isExecutableFile(NodePath.join(folder, program)))
    ? null
    : `${program} is not in the hooks folder and not on PATH`;
};

const problemLine = (problem: HookProblem): string =>
  problem.path === null ? problem.text : `${problem.path}: ${problem.text}`;

/** A rule problem of the runner, `<file>.json: <text>`, split at the file. */
const ruleProblem = (line: string): HookProblem => {
  const [, path, text] = /^(.*?\.json): (.*)$/s.exec(line) ?? [];
  return path === undefined || text === undefined ? { path: null, text: line } : { path, text };
};

/** The invalid rule files of the rule sets, then the rules whose program cannot run. */
const ruleProblems = (
  sets: ReadonlyArray<RuleSet>,
  builtInPrograms: ReadonlyArray<string> = [],
): ReadonlyArray<HookProblem> => {
  const pathFolders = (process.env.PATH ?? "")
    .split(NodePath.delimiter)
    .filter((folder) => folder !== "");
  return [
    ...sets.flatMap((set) => set.problems.map(ruleProblem)),
    ...sets
      .flatMap((set) => set.rules)
      .flatMap((loaded) => {
        const program = resolveProgram(loaded.rule.command[0] ?? "", loaded.dir);
        const problem = builtInPrograms.includes(program)
          ? null
          : programProblem(program, pathFolders);
        return problem === null ? [] : [{ path: ruleFile(loaded), text: problem }];
      }),
  ];
};

/**
 * What stops hook rules from running, apart from the wiring: duplicate user hook names,
 * then the rule files and programs of the folders, unused disabledHooks notes, and recent failed runs.
 */
export const hookRuleCheckup = (
  report: InspectReport,
): {
  readonly conflicts: ReadonlyArray<HookProblem>;
  readonly problems: ReadonlyArray<HookProblem>;
  readonly notes: ReadonlyArray<HookProblem>;
  readonly recentFailures: ReadonlyArray<string>;
} => {
  const userSet = report.user;
  const sets: ReadonlyArray<RuleSet> = [
    ...(userSet === null ? [] : [userSet]),
    ...report.projects,
  ];
  // Several folders can share their nearest hooks folder. The rule sets of two hooks folders never read the
  // same, since every rule and problem names its file, so equal sets are one folder read twice.
  const once = [...new Map(sets.map((set) => [JSON.stringify(set), set])).values()];
  const conflicts: ReadonlyArray<HookProblem> = userSet === null ? [] : userSet.conflicts;
  const allNames = userSet === null ? null : new Set(userSet.allNames);
  const notes: ReadonlyArray<HookProblem> =
    allNames === null
      ? []
      : [...report.config.disabledHooks]
          .filter((name) => !allNames.has(name))
          .sort()
          .map((name) => ({
            path: report.config.path,
            text: `disabled hook "${name}" matches no user hook rule`,
          }));
  return {
    conflicts,
    problems: ruleProblems(once, report.builtInPrograms),
    notes,
    recentFailures: report.recentFailures,
  };
};

export const checkHooks = (cwd: string, homeFolder?: string): HookCheckup => {
  const home = runnerPaths(homeFolder).home;
  const inspected = inspectHooks(home, { user: true, projectsOf: [cwd] });
  if (!inspected.ok) {
    const line =
      inspected.path === null ? inspected.reason : `${inspected.path}: ${inspected.reason}`;
    return { problems: [line], recentFailures: [] };
  }
  const { report } = inspected;
  const { targets, plan } = wiringFor(homeFolder, false);
  const problems: Array<string> = [];
  problems.push(...plan.problems.map((problem) => problem.line));
  for (const change of plan.changes) problems.push(`not set up: ${change.path} (${change.why})`);
  if (targets.length === 0) {
    problems.push(
      `none of .claude, .codex and .gemini exists under ${home}, so no agent runs the hooks`,
    );
  }
  const user = report.user;
  const project = report.projects[0];
  problems.push(...report.config.problems.map(problemLine));
  if (user !== null) problems.push(...user.conflicts.map(problemLine));
  problems.push(
    ...ruleProblems(
      [...(user === null ? [] : [user]), ...(project === undefined ? [] : [project])],
      report.builtInPrograms,
    ).map(problemLine),
  );
  return { problems, recentFailures: report.recentFailures };
};
