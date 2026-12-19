import type { Agent } from "../abstract/hooks.ts";
import type { TargetHomes } from "../abstract/sync.ts";
import { inspectHooks, type InspectReport } from "../hooks/inspect.ts";
import {
  type ChangePlan,
  codexHooksOff,
  createSnapshots,
  DANGLING_LINK_PROBLEM,
  DEFAULT_FOLDERS,
  defaultHookTargets,
  type FileChange,
  hookFilesOf,
  type HookTarget,
  hookRuleCheckup,
  planHookWiring,
  planRunner,
  type Snapshots,
  snapshotText,
} from "../hooks/installer.ts";
import {
  AGENTS,
  errorText,
  isNoEntry,
  isObject,
  realPath,
} from "../hooks/shapes.ts";
import {
  AGENT_NAMES,
  findingAt,
  kernelPath,
  type Planned,
  realPathOrNull,
} from "./findings.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

/** The target folders of a run, and the findings about them. */
export const resolveTargets = (
  home: string,
  given: TargetHomes | undefined,
  level: "conflict" | "problem",
  codexTrustDir?: string,
): { readonly targets: ReadonlyArray<HookTarget>; readonly planned: ReadonlyArray<Planned> } => {
  const defaults = defaultHookTargets(home);
  const codexHome = NodePath.join(home, DEFAULT_FOLDERS.codex);
  const listed = AGENTS.flatMap((agent): ReadonlyArray<{ readonly agent: Agent; readonly dir: string }> => {
    const dirs = given?.[agent];
    return dirs === undefined
      ? defaults.filter((target) => target.agent === agent)
      : dirs.map((dir) => ({ agent, dir }));
  });
  const planned: Array<Planned> = [];
  let resolvedCodexTrustDir: string | undefined;
  let badCodexTrustDir = false;
  if (codexTrustDir !== undefined) {
    try {
      resolvedCodexTrustDir = kernelPath(codexTrustDir);
    } catch (cause) {
      badCodexTrustDir = true;
      planned.push(
        findingAt(
          level,
          { kind: null, agent: "codex", path: codexTrustDir },
          `cannot resolve it from the working folder: ${errorText(cause)}`,
        ),
      );
    }
  }
  const targets: Array<HookTarget> = [];
  const byReal = new Map<string, HookTarget>();
  for (const { agent, dir: givenDir } of listed) {
    if (agent === "codex" && badCodexTrustDir) continue;
    let dir = givenDir;
    const finding = (text: string) => findingAt(level, { kind: null, agent, path: dir }, text);
    try {
      dir = kernelPath(givenDir);
    } catch (cause) {
      planned.push(finding(`cannot resolve it from the working folder: ${errorText(cause)}`));
      continue;
    }
    let real: string;
    try {
      real = realPath(dir);
      if (!NodeFS.statSync(real).isDirectory()) {
        planned.push(finding("the target is not a folder"));
        continue;
      }
    } catch (cause) {
      const why = isNoEntry(cause) ? "the target folder does not exist" : `cannot read it: ${errorText(cause)}`;
      planned.push(finding(why));
      continue;
    }
    const other = byReal.get(real);
    if (other !== undefined) {
      planned.push(finding(`the same folder as ${other.dir}, a target of ${AGENT_NAMES[other.agent]}`));
      continue;
    }
    // A Codex started without CODEX_HOME keys trust by ~/.codex as written, whatever path names that folder
    // here. CODEX_HOME names any other home, and Codex keys its trust by the real path. An explicit
    // codexTrustDir overrides that trust path for template folders later mounted onto another path.
    const target: HookTarget =
      agent !== "codex"
        ? { agent, dir }
        : resolvedCodexTrustDir !== undefined
          ? { agent, dir, viaCodexHome: false, trustDir: resolvedCodexTrustDir }
          : dir === codexHome || real === realPathOrNull(codexHome)
            ? { agent, dir: codexHome, viaCodexHome: false }
            : { agent, dir, viaCodexHome: true };
    byReal.set(real, target);
    targets.push(target);
  }
  if (listed.length === 0) {
    const text = "no target folder: none of .claude, .codex and .gemini is here, and none was named";
    planned.push(findingAt(level, { kind: null, agent: null, path: home }, text));
  }
  return { targets, planned };
};

/** The first hook file of the run at each physical landing, and the agent that reads it. */
type HookReaders = Map<string, { readonly agent: Agent; readonly path: string }>;

/**
 * The setting of a target by which its agent runs no hook, whatever the hook files hold, or null. A file that
 * cannot be read or parsed is null here, since the installer reports it.
 */
const hooksOffSetting = (
  target: HookTarget,
  files: Snapshots,
): { readonly path: string; readonly text: string } | null => {
  try {
    if (target.agent === "claude") {
      const path = NodePath.join(target.dir, "settings.json");
      const snap = files.read(path);
      if (snap.state !== "file") return null;
      const settings: unknown = JSON.parse(snapshotText(snap));
      if (!isObject(settings) || settings.disableAllHooks !== true) return null;
      return { path, text: "disableAllHooks is true here, so Claude Code runs no hook; sync leaves it" };
    }
    if (target.agent === "codex") {
      const path = NodePath.join(target.dir, "config.toml");
      const snap = files.read(path);
      if (snap.state !== "file") return null;
      if (!codexHooksOff(snapshotText(snap))) return null;
      return { path, text: "the hooks feature is off here, so Codex runs no hook; sync leaves it" };
    }
  } catch {
    return null;
  }
  return null;
};

interface HookPart {
  readonly agent: Agent | null;
  readonly changes: ReadonlyArray<FileChange>;
  readonly found: ReadonlyArray<Planned>;
}

export const hookFindings = (
  home: string,
  targets: ReadonlyArray<HookTarget>,
  scope: "global" | "project",
): ReadonlyArray<Planned> => {
  const level = scope === "global" ? "conflict" : "problem";
  const at = (agent: Agent | null, path: string | null) => ({ kind: "hooks", agent, path }) as const;
  const files = createSnapshots();
  const readers: HookReaders = new Map();
  const checked = targets.map((target) => ({
    target,
    found: hookFilesOf(target).flatMap((file) => {
      const snap = files.read(file);
      if (snap.state === "blocked") {
        const text =
          snap.problem === DANGLING_LINK_PROBLEM
            ? "a link to nothing; sync does not write through it"
            : snap.problem;
        return [findingAt(level, at(target.agent, file), text)];
      }
      const other = readers.get(snap.landing);
      if (other === undefined) {
        readers.set(snap.landing, { agent: target.agent, path: file });
        return [];
      }
      if (other.agent === target.agent) return [];
      const reader = AGENT_NAMES[other.agent];
      return [
        findingAt(
          level,
          at(target.agent, file),
          `the same file as ${other.path}, where ${reader} reads its hooks; sync wires a hook file for one agent`,
        ),
      ];
    }),
  }));
  const switchedOff = checked.flatMap(({ target, found }) => {
    const setting = found.length === 0 ? hooksOffSetting(target, files) : null;
    return setting === null ? [] : [findingAt("problem", at(target.agent, setting.path), setting.text)];
  });
  // Each part is planned apart, so that every problem names its agent and hides no finding of the other parts.
  const part = (agent: Agent | null, plan: ChangePlan): HookPart => ({
    agent,
    changes: plan.changes,
    found: plan.problems.map((problem) => findingAt(level, at(agent, problem.path), problem.text)),
  });
  const runner = part(null, planRunner(home, false, files));
  const wiring = AGENTS.map((agent) => {
    const ready = checked.filter((item) => item.target.agent === agent && item.found.length === 0);
    return part(agent, planHookWiring(home, ready.map((item) => item.target), false, files));
  });
  const fixOf = ({ agent }: HookPart, change: FileChange): Planned => {
    if (scope === "project") {
      return findingAt("problem", at(agent, change.path), `not wired (${change.why}); run sync global`);
    }
    if (change.kind === "remove") {
      const snap = files.read(change.path);
      if (snap.state !== "file") {
        const why = snap.state === "blocked" ? snap.problem : "cannot read it: file disappeared";
        return findingAt(level, at(agent, change.path), why);
      }
      return {
        ...findingAt("fix", at(agent, change.path), change.why),
        op: { op: "delete-file", path: change.path, before: snapshotText(snap) },
      };
    }
    return { ...findingAt("fix", at(agent, change.path), change.why), op: { op: "file", change } };
  };
  const runnerWrites = runner.changes.filter((change) => change.kind === "write");
  const runnerRemovals = runner.changes.filter((change) => change.kind === "remove");
  return [
    ...checked.flatMap((item) => item.found),
    ...switchedOff,
    ...[...wiring, runner].flatMap((item) => item.found),
    // Write the runner binary before wiring names it; remove stale .mjs modules after wiring updates.
    ...runnerWrites.map((change) => fixOf(runner, change)),
    ...wiring.flatMap((item) => item.changes.map((change) => fixOf(item, change))),
    ...runnerRemovals.map((change) => fixOf(runner, change)),
  ];
};

const ruleFindings = (report: InspectReport) => {
  const checkup = hookRuleCheckup(report);
  const at = (path: string | null) => ({ kind: "hooks", agent: null, path }) as const;
  return {
    planned: [
      ...checkup.conflicts.map((conflict) => findingAt("conflict", at(conflict.path), conflict.text)),
      ...checkup.problems.map((problem) => findingAt("problem", at(problem.path), problem.text)),
      ...checkup.notes.map((note) => findingAt("note", at(note.path), note.text)),
    ],
    recentFailures: checkup.recentFailures,
  };
};

export const inspectSyncHooks = (
  home: string,
  options: { readonly user?: boolean; readonly projectsOf?: ReadonlyArray<string> },
) => {
  const inspected = inspectHooks(home, options);
  if (!inspected.ok) {
    return {
      ok: false as const,
      plan: {
        planned: [findingAt("conflict", { kind: "hooks", agent: null, path: inspected.path }, inspected.reason)],
        recentFailures: [] as ReadonlyArray<string>,
      },
    };
  }
  return { ok: true as const, config: inspected.report.config, rules: ruleFindings(inspected.report) };
};
