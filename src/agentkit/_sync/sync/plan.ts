import type { CheckScope, TargetHomes } from "../abstract/sync.ts";
import {
  errorText,
  isFile,
  onWindows,
  physicalPath,
  readStateFile,
  realPathOrNull,
  runnerPaths,
} from "../hooks/shapes.ts";
import { claimFindings } from "./claims.ts";
import { findingAt, isAtOrInside, kernelPath, type Planned } from "./findings.ts";
import { configuredSourcePaths, type GuardedItem, guardWrites, skillPaths, sourcePaths } from "./guard.ts";
import { hookFindings, inspectSyncHooks, resolveTargets } from "./hooks.ts";
import { goneImports } from "./judge.ts";
import { placesFor, type Sources } from "./layout.ts";
import { readProject } from "./project.ts";
import type { PlannedCanonicalTarget } from "./relate.ts";
import { isGeneratedRegularFile, planSourceInstructions, unreadable } from "./sourceInstructions.ts";
import { planSourceSkills, readCanonicalSkills, readSyncedSkills, type SyncedSkills } from "./sourceSkills.ts";
import { symlinkConflicts } from "./windows.ts";

const NodePath = process.getBuiltinModule("node:path");

interface Plan {
  readonly planned: ReadonlyArray<Planned>;
  readonly recentFailures: ReadonlyArray<string>;
}

export interface PlanOptions {
  readonly codexTrustDir?: string;
}

interface GlobalInputs {
  readonly skillNames: ReadonlyArray<string> | null;
  readonly skillEntries: ReadonlySet<string>;
  readonly instructions: ReadonlyArray<string>;
  readonly plannedCanonical: ReadonlyMap<string, PlannedCanonicalTarget>;
  readonly materialized: ReadonlyArray<Planned>;
  readonly materializeSources: ReadonlyArray<string>;
  readonly extraAgentSources: ReadonlyArray<string>;
}

const canonicalGlobalInputs = (skills: string, agentsFile: string): GlobalInputs => {
  const canonical = readCanonicalSkills(skills, true);
  const instructions = isFile(agentsFile) ? [agentsFile] : [];
  const instructionProblems =
    instructions.length > 0
      ? unreadable(instructions)
      : [findingAt("problem", { kind: "instructions", agent: null, path: agentsFile }, "it is missing, so no instruction file is linked")];
  return {
    skillNames: canonical.names,
    skillEntries: canonical.entries,
    instructions,
    plannedCanonical: new Map(),
    materialized: [...canonical.planned, ...instructionProblems],
    materializeSources: [],
    extraAgentSources: [],
  };
};

const materializedGlobalInputs = (
  sourceDirs: ReadonlyArray<string>,
  skills: string,
  agentsFile: string,
  home: string,
  syncedSkills: SyncedSkills,
): GlobalInputs => {
  const matSkills = planSourceSkills(sourceDirs, skills, home, syncedSkills);
  const matInstructions = planSourceInstructions(sourceDirs, agentsFile);
  const plannedCanonical = new Map<string, PlannedCanonicalTarget>();
  for (const [linkPath, target] of matSkills.plannedLinks) {
    plannedCanonical.set(linkPath, { kind: "link", target });
  }
  if (matInstructions.plannedContent !== null) {
    plannedCanonical.set(agentsFile, { kind: "content", content: matInstructions.plannedContent });
  }
  const extraAgentSources = [skills, agentsFile].flatMap((path) => {
    try {
      return [physicalPath(path, false)];
    } catch {
      return [];
    }
  });
  return {
    skillNames: matSkills.names,
    skillEntries: matSkills.entries,
    instructions: matInstructions.instructions,
    plannedCanonical,
    materialized: [...matSkills.planned, ...matInstructions.planned],
    materializeSources: configuredSourcePaths(sourceDirs, home),
    extraAgentSources,
  };
};

const moduleSources = (home: string, proposed: ReadonlyArray<string> | undefined): Planned[] => {
  if (proposed === undefined) return [];
  const content = JSON.stringify(proposed);
  const paths = runnerPaths(home);
  const path = NodePath.join(paths.stateDir, "module-sources.json");
  const at = { kind: null, agent: null, path };
  try {
    const before = readStateFile(paths, path);
    if (before === content) return [];
    return [{
      ...findingAt("fix", at, "record enabled module sources"),
      op: { op: "state", home, path, before, content },
    }];
  } catch (cause) {
    return [findingAt("conflict", at, errorText(cause))];
  }
};

const planGlobal = (
  home: string,
  userHome: boolean,
  given: TargetHomes | undefined,
  codexTrustDir?: string,
): Plan => {
  const inspected = inspectSyncHooks(home, { user: true });
  if (!inspected.ok) return inspected.plan;
  const { config: hostConfig, rules } = inspected;
  const { targets, planned: targetFindings } = resolveTargets(home, given, "conflict", codexTrustDir);
  const skills = NodePath.join(home, ".agents", "skills");
  const agentsFile = NodePath.join(home, ".agents", "AGENTS.md");
  const hooks = hookFindings(home, targets, "global");
  const syncedSkills = readSyncedSkills(home);
  const head: ReadonlyArray<Planned> = [
    ...hostConfig.problems.map((problem) =>
      findingAt("conflict", { kind: null, agent: null, path: problem.path }, problem.text),
    ),
    ...(syncedSkills.ok
      ? []
      : [findingAt("conflict", { kind: "skills", agent: null, path: syncedSkills.path }, syncedSkills.problem)]),
    ...targetFindings,
  ];
  const hasManagedState =
    (syncedSkills.ok && syncedSkills.links.size > 0) || isGeneratedRegularFile(agentsFile);
  const inputs =
    hostConfig.sources.length === 0 && !hasManagedState
      ? canonicalGlobalInputs(skills, agentsFile)
      : materializedGlobalInputs(hostConfig.sources, skills, agentsFile, home, syncedSkills);
  const sources: Sources = {
    scope: "global",
    home,
    userHome,
    skills,
    skillNames: inputs.skillNames,
    skillEntries: inputs.skillEntries,
    instructions: inputs.instructions,
    targets,
  };
  const claims = claimFindings(sources, {
    home,
    root: null,
    plannedCanonical: inputs.plannedCanonical,
  });
  const agentSources = [
    ...new Set([
      ...inputs.materializeSources,
      ...sourcePaths(sources, [home]),
      ...inputs.extraAgentSources,
    ]),
  ];
  const guarded = guardWrites(
    [
      ...[...inputs.materialized, ...moduleSources(home, hostConfig.moduleSources)].map((item): GuardedItem => ({ zone: "materialize", item })),
      ...[...claims.planned, ...hooks].map((item): GuardedItem => ({ zone: "agents", item })),
    ],
    {
      materialize: { sources: inputs.materializeSources, readOnly: claims.readOnly, root: null },
      agents: { sources: agentSources, readOnly: claims.readOnly, root: null },
    },
  );
  return {
    planned: [...head, ...guarded, ...rules.planned],
    recentFailures: rules.recentFailures,
  };
};

const planProject = (
  home: string,
  userHome: boolean,
  folder: string,
  given: TargetHomes | undefined,
  codexTrustDir?: string,
): Plan => {
  const project = readProject(folder);
  const inspected = inspectSyncHooks(home, {
    projectsOf: typeof project === "string" ? [folder] : [folder, ...project.hookFolders],
  });
  if (!inspected.ok) return inspected.plan;
  const { rules } = inspected;
  // A project uses the target folders only for hooks.
  const { targets, planned: targetFindings } = onWindows()
    ? { targets: [], planned: [] }
    : resolveTargets(home, given, "problem", codexTrustDir);
  const hooks = hookFindings(home, targets, "project");
  if (typeof project === "string") {
    return {
      planned: [
        findingAt("conflict", { kind: null, agent: null, path: folder }, project),
        ...targetFindings,
        ...hooks,
        ...rules.planned,
      ],
      recentFailures: rules.recentFailures,
    };
  }
  const skills = NodePath.join(project.root, ".agents", "skills");
  const canonical = readCanonicalSkills(skills, false);
  // An AGENTS.md or CLAUDE.md in a canonical skill belongs to the skill, and sync writes nothing beside it.
  const inSkills = skillPaths(skills, canonical.names);
  const outsideSkills = (file: string): boolean => {
    const folder = realPathOrNull(NodePath.dirname(file));
    return folder === null || !inSkills.some((path) => isAtOrInside(folder, path));
  };
  const instructions = project.instructions.filter(outsideSkills);
  const sources: Sources = {
    scope: "project",
    home,
    userHome,
    skills,
    skillNames: canonical.names,
    skillEntries: canonical.entries,
    instructions,
    root: project.root,
  };
  const claims = claimFindings(sources, { home, root: project.root, plannedCanonical: new Map() });
  const judged = new Set(placesFor(sources).flatMap((place) => (place.is === "claim" ? [place.claim.path] : [])));
  const unjudged = project.claudeFiles.filter((file) => outsideSkills(file) && !judged.has(file));
  const typeUnknown = project.unreadable.map(({ path, error }) =>
    findingAt("problem", { kind: "instructions", agent: null, path }, `cannot read it: ${error}, so no agent reads it`),
  );
  const planned = [
    ...targetFindings,
    ...canonical.planned,
    ...unreadable(instructions),
    ...typeUnknown,
    ...claims.planned,
    ...goneImports(unjudged, home),
    ...hooks,
    ...rules.planned,
  ];
  const bounds = {
    sources: sourcePaths(sources, [home, folder, project.root, ...project.hookFolders]),
    readOnly: claims.readOnly,
    root: project.root,
  };
  return {
    planned: guardWrites(
      planned.map((item): GuardedItem => ({ zone: "agents", item })),
      { materialize: bounds, agents: bounds },
    ),
    recentFailures: rules.recentFailures,
  };
};

/** Every finding of a scope in the order that sync applies its fixes. Changes no config. */
export const planConfig = (scope: CheckScope, homeFolder?: string, options?: PlanOptions): Plan => {
  const withLinkCheck = (plan: Plan): Plan => ({
    ...plan,
    planned: [...symlinkConflicts(plan.planned), ...plan.planned],
  });
  // A relative path needs the working folder, which can be gone, so the paths resolve inside the try too.
  let at = scope.scope === "global" ? (homeFolder ?? null) : scope.folder;
  try {
    const home = runnerPaths(homeFolder).home;
    let userHome = false;
    try {
      userHome = home === runnerPaths().home;
    } catch {
      // $HOME can be missing when homeFolder is given.
    }
    if (scope.scope === "global") {
      at = home;
      return withLinkCheck(planGlobal(home, userHome, scope.targets, options?.codexTrustDir));
    }
    at = kernelPath(scope.folder);
    return withLinkCheck(planProject(home, userHome, at, scope.targets, options?.codexTrustDir));
  } catch (cause) {
    // Each step turns what it reads into findings. This keeps a case that none foresaw from throwing.
    const text = `cannot plan it: ${errorText(cause)}`;
    const planned = [findingAt("conflict", { kind: null, agent: null, path: at }, text)];
    return { planned, recentFailures: [] };
  }
};
