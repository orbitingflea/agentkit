import type { HookRefusal } from "../../abstract/hooks.ts";
import { realPath, runnerPaths, writeFileAtomic } from "../shapes.ts";
import { planRunner, planRunnerRemoval } from "./runnerPlan.ts";
import { type ChangePlan, defaultHookTargets, type FileChange } from "./targets.ts";
import { planHookWiring } from "./wiring.ts";

const NodeFS = process.getBuiltinModule("node:fs");

// Unlike a rename, a link fails if any entry stands at the path.
const placeNew = (temporary: string, path: string): void => {
  NodeFS.linkSync(temporary, path);
  NodeFS.unlinkSync(temporary);
};

export const applyChanges = (changes: ReadonlyArray<FileChange>): void => {
  for (const change of changes) {
    if (change.kind === "remove") {
      NodeFS.rmSync(change.path, { recursive: true, force: true });
      continue;
    }
    if (change.before === null) {
      writeFileAtomic(change.path, change.content, change.mode, placeNew);
      continue;
    }
    const target = realPath(change.path);
    writeFileAtomic(target, change.content, change.mode ?? NodeFS.statSync(target).mode & 0o777);
  }
};

export const wiringFor = (homeFolder: string | undefined, remove: boolean) => {
  const home = runnerPaths(homeFolder).home;
  const targets = defaultHookTargets(home);
  const wiring = planHookWiring(home, targets, remove);
  const runner = remove ? planRunnerRemoval(home) : planRunner(home);
  // An entry must never name a missing binary.
  const plan: ChangePlan<FileChange> = {
    changes: remove
      ? [...wiring.changes, ...runner.changes]
      : [...runner.changes, ...wiring.changes],
    problems: [...wiring.problems, ...runner.problems],
  };
  return { home, targets, plan };
};

export const refusal = (plan: ChangePlan<FileChange>): HookRefusal | null =>
  plan.problems.length > 0
    ? { refusedBecause: plan.problems.map((problem) => problem.line).join("; ") }
    : null;
