import type { HookRefusal, HookSetupReport, HookTeardownReport } from "../abstract/hooks.ts";
import { applyChanges, refusal, wiringFor } from "./install/apply.ts";

export { applyChanges } from "./install/apply.ts";
export { checkHooks, hookRuleCheckup } from "./install/check.ts";
export { codexHooksOff } from "./install/codexToml.ts";
export { jsonTextLike } from "./install/jsonText.ts";
export { planRunner } from "./install/runnerPlan.ts";
export {
  createSnapshots,
  DANGLING_LINK_PROBLEM,
  type Snapshot,
  type Snapshots,
  snapshotText,
} from "./install/snapshot.ts";
export {
  type ChangePlan,
  DEFAULT_FOLDERS,
  defaultHookTargets,
  type FileChange,
  hookFilesOf,
  type HookProblem,
  type HookTarget,
  type WiringProblem,
} from "./install/targets.ts";
export { planHookWiring } from "./install/wiring.ts";

export const setupHooks = (homeFolder?: string): HookSetupReport | HookRefusal => {
  const { targets, plan } = wiringFor(homeFolder, false);
  const refused = refusal(plan);
  if (refused !== null) return refused;
  applyChanges(plan.changes);
  return {
    changedFiles: plan.changes.map((change) => change.path),
    wiredAgents: new Set(targets.map((target) => target.agent)),
  };
};

export const teardownHooks = (homeFolder?: string): HookTeardownReport | HookRefusal => {
  const { plan } = wiringFor(homeFolder, true);
  const refused = refusal(plan);
  if (refused !== null) return refused;
  applyChanges(plan.changes);
  return { changedFiles: plan.changes.map((change) => change.path) };
};
