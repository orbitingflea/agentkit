import type {
  CheckConfig as CheckConfigFn,
  Finding,
  SyncConfig as SyncConfigFn,
} from "../abstract/sync.ts";
import { applyPlan, findingOf } from "./apply.ts";
import { planConfig, type PlanOptions } from "./plan.ts";

export const SyncConfig = ((scope, homeFolder?: string, options?: PlanOptions) => {
  // Project sync writes only under the project root, so it takes no targets.
  const { planned } = planConfig(
    scope.scope === "global" ? scope : { scope: "project", folder: scope.folder },
    homeFolder,
    options,
  );
  const conflicts = planned.filter(
    (item): item is Finding<"conflict"> => item.level === "conflict",
  );
  return conflicts.length > 0 ? { conflicts } : applyPlan(planned);
}) satisfies SyncConfigFn;

export const CheckConfig = ((scope, homeFolder?: string, options?: PlanOptions) => {
  const { planned, recentFailures } = planConfig(scope, homeFolder, options);
  return { findings: planned.map(findingOf), recentFailures };
}) satisfies CheckConfigFn;
