import type { HookRefusal } from "../../abstract/hooks.ts";
import { isMissingFile, isObject, runnerPaths, writeFileAtomic } from "../shapes.ts";
import { planRunner, planRunnerRemoval } from "./runnerPlan.ts";
import { type ChangePlan, defaultHookTargets, type FileChange } from "./targets.ts";
import { planHookWiring } from "./wiring.ts";

const NodeCrypto = process.getBuiltinModule("node:crypto");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const isExist = (cause: unknown): boolean => isObject(cause) && cause.code === "EEXIST";

// A new file is written whole to a file of its own, then linked to its name, which fails if any entry stands there.
const createFile = (path: string, content: string | Uint8Array, mode?: number): void => {
  const folder = NodePath.dirname(path);
  NodeFS.mkdirSync(folder, { recursive: true });
  const temporary = NodePath.join(
    folder,
    `.${NodePath.basename(path)}.${process.pid}.${NodeCrypto.randomUUID()}.tmp`,
  );
  let written = false;
  try {
    NodeFS.writeFileSync(
      temporary,
      content,
      mode === undefined ? { flag: "wx" } : { flag: "wx", mode },
    );
    written = true;
    if (mode !== undefined) NodeFS.chmodSync(temporary, mode);
    NodeFS.linkSync(temporary, path);
  } catch (cause) {
    if (written || !isExist(cause)) {
      NodeFS.rmSync(temporary, { force: true });
    }
    throw cause;
  }
  NodeFS.rmSync(temporary, { force: true });
};

export const applyChanges = (changes: ReadonlyArray<FileChange>): void => {
  for (const change of changes) {
    if (change.kind === "remove") {
      NodeFS.rmSync(change.path, { recursive: true, force: true });
      continue;
    }
    if (change.before === null) {
      createFile(change.path, change.content, change.mode);
      continue;
    }
    let target = change.path;
    let mode = change.mode;
    try {
      target = NodeFS.realpathSync(change.path);
      mode ??= NodeFS.statSync(target).mode & 0o777;
    } catch (cause) {
      if (!isMissingFile(cause)) throw cause;
    }
    writeFileAtomic(target, change.content, mode);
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
