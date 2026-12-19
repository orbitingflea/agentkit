import type {
  CheckConfig as CheckConfigFn,
  Finding,
  SyncConfig as SyncConfigFn,
} from "../abstract/sync.ts";
import { applyPlan, findingOf } from "./apply.ts";
import { planConfig } from "./plan.ts";

export const SyncConfig: SyncConfigFn = (scope, homeFolder) => {
  // Project sync writes only under the project root, so it takes no targets.
  const { planned } = planConfig(
    scope.scope === "global" ? scope : { scope: "project", folder: scope.folder },
    homeFolder,
  );
  const conflicts = planned.filter(
    (item): item is Finding<"conflict"> => item.level === "conflict",
  );
  return conflicts.length > 0 ? { conflicts } : applyPlan(planned);
};

export const CheckConfig: CheckConfigFn = (scope, homeFolder) => {
  const { planned, recentFailures } = planConfig(scope, homeFolder);
  return { findings: planned.map(findingOf), recentFailures };
};
