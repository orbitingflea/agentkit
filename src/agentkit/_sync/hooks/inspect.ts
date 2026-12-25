import { resolveRunnerBinaryLookup, RUNNER_BINARY_NAME } from "./bridge.ts";
import { errorText, isObject, type LoadedRule, type RuleSet } from "./shapes.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodePath = process.getBuiltinModule("node:path");

export interface InspectProblem {
  readonly path: string;
  readonly text: string;
}

export interface InspectConfig {
  readonly path: string;
  readonly sources: ReadonlyArray<string>;
  readonly disabledHooks: ReadonlyArray<string>;
  readonly problems: ReadonlyArray<InspectProblem>;
  readonly moduleSources?: ReadonlyArray<string>;
}

export interface InspectUserRuleSet extends RuleSet {
  readonly allNames: ReadonlyArray<string>;
}

export interface InspectReport {
  readonly config: InspectConfig;
  readonly user: InspectUserRuleSet | null;
  readonly projects: ReadonlyArray<RuleSet>;
  readonly recentFailures: ReadonlyArray<string>;
  /** The hook programs inside the runner. A runner without such programs leaves this out. */
  readonly builtInPrograms?: ReadonlyArray<string>;
}

export interface InspectOptions {
  readonly user?: boolean;
  readonly projectsOf?: ReadonlyArray<string>;
  readonly moduleDir?: string;
}

export interface InspectFailure {
  readonly ok: false;
  readonly path: string | null;
  readonly reason: string;
}

export type InspectOutcome =
  | { readonly ok: true; readonly report: InspectReport }
  | InspectFailure;

export const configPath = (home: string): string => NodePath.join(home, ".agentkit", "config.json");

const isStringArray = (value: unknown): value is ReadonlyArray<string> =>
  Array.isArray(value) && value.every((item) => typeof item === "string");

const isInspectProblem = (value: unknown): value is InspectProblem =>
  isObject(value) && typeof value.path === "string" && typeof value.text === "string";

const isLoadedRule = (value: unknown): value is LoadedRule =>
  isObject(value) &&
  typeof value.name === "string" &&
  typeof value.dir === "string" &&
  (value.project === null || typeof value.project === "string") &&
  isObject(value.rule) &&
  isStringArray(value.rule.events) &&
  isStringArray(value.rule.command);

const isRuleSet = (value: unknown): value is RuleSet =>
  isObject(value) &&
  Array.isArray(value.rules) &&
  value.rules.every(isLoadedRule) &&
  isStringArray(value.problems) &&
  Array.isArray(value.conflicts) &&
  value.conflicts.every(isInspectProblem);

const isUserRuleSet = (value: unknown): value is InspectUserRuleSet =>
  isObject(value) && isRuleSet(value) && isStringArray(value.allNames);

const isInspectConfig = (value: unknown): value is InspectConfig =>
  isObject(value) &&
  typeof value.path === "string" &&
  isStringArray(value.sources) &&
  isStringArray(value.disabledHooks) &&
  Array.isArray(value.problems) &&
  value.problems.every(isInspectProblem) &&
  (value.moduleSources === undefined || isStringArray(value.moduleSources));

const isInspectReport = (
  value: unknown,
  wantUser: boolean,
  projectCount: number,
): value is InspectReport =>
  isObject(value) &&
  isInspectConfig(value.config) &&
  (wantUser ? isUserRuleSet(value.user) : value.user === null) &&
  Array.isArray(value.projects) &&
  value.projects.length === projectCount &&
  value.projects.every(isRuleSet) &&
  isStringArray(value.recentFailures) &&
  (value.builtInPrograms === undefined || isStringArray(value.builtInPrograms));

const extractInspectError = (
  stdout: string,
  stderr: string,
  status: number | null,
  signal: NodeJS.Signals | null,
): string => {
  const raw = stdout.trim() || stderr.trim();
  if (raw.startsWith("error: ")) return raw.slice("error: ".length);
  return raw || `${RUNNER_BINARY_NAME} exited ${status ?? signal}`;
};

/** Inspects host config, hook rules, and recent failures via the Rust runner binary. */
export const inspectHooks = (home: string, options: InspectOptions = {}): InspectOutcome => {
  if (home === "" || home.includes("\0")) {
    return { ok: false, path: home || null, reason: "invalid home folder" };
  }
  const wantUser = options.user === true;
  const projectsOf: Array<string> = [];
  for (const dir of options.projectsOf ?? []) {
    if (dir.includes("\0")) {
      return { ok: false, path: dir, reason: "project folder contains a NUL byte" };
    }
    try {
      projectsOf.push(dir === "" || !NodePath.isAbsolute(dir) ? NodePath.resolve(dir) : dir);
    } catch (cause) {
      return { ok: false, path: dir || null, reason: errorText(cause) };
    }
  }

  const found = resolveRunnerBinaryLookup(options.moduleDir);
  if (!found.ok) return found;

  const args: Array<string> = ["--home", home, "inspect", "--json"];
  if (wantUser) args.push("--user");
  for (const dir of projectsOf) args.push("--project-of", dir);

  const res = NodeChildProcess.spawnSync(found.path, args, {
    encoding: "utf8",
    maxBuffer: Number.POSITIVE_INFINITY,
    stdio: ["ignore", "pipe", "pipe"],
  });
  if (res.error !== undefined) {
    return {
      ok: false,
      path: found.path,
      reason: `could not run ${RUNNER_BINARY_NAME}: ${errorText(res.error)}`,
    };
  }
  if (res.status !== 0) {
    return {
      ok: false,
      path: found.path,
      reason: extractInspectError(res.stdout, res.stderr, res.status, res.signal),
    };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(res.stdout);
  } catch (cause) {
    return {
      ok: false,
      path: found.path,
      reason: `invalid inspect JSON from ${RUNNER_BINARY_NAME}: ${errorText(cause)}`,
    };
  }
  if (!isInspectReport(parsed, wantUser, projectsOf.length)) {
    return {
      ok: false,
      path: found.path,
      reason: `invalid inspect output from ${RUNNER_BINARY_NAME}`,
    };
  }
  return { ok: true, report: parsed };
};
