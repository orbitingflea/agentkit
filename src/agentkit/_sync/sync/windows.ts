import type { InspectReport } from "../hooks/inspect.ts";
import { errorText, isNoEntry, isObject, onWindows, realPath, realPathOrNull } from "../hooks/shapes.ts";
import { findingAt, lstatOrNull, type Planned } from "./findings.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodeOS = process.getBuiltinModule("node:os");
const NodePath = process.getBuiltinModule("node:path");

type HostSources = Pick<InspectReport["config"], "sources" | "problems" | "moduleSources">;

const configuredSources = (file: string): ReadonlyArray<unknown> => {
  if (lstatOrNull(file) === null) return [];
  const config: unknown = JSON.parse(NodeFS.readFileSync(file, "utf8"));
  if (!isObject(config)) throw new Error("the file does not hold a JSON object");
  const { sources = [] } = config;
  if (!Array.isArray(sources)) throw new Error('"sources" must be a list of folder paths');
  return sources;
};

const isFullAbsolute = (path: string, pathApi: typeof NodePath): boolean =>
  pathApi.isAbsolute(path) && (pathApi.sep !== "\\" || pathApi.parse(path).root.length > 1);

/** Expands a configured source path against `home`, rejecting relative, drive-relative, and `~//...` spellings. */
export const expandSourcePath = (
  source: unknown,
  home: string,
  pathApi: typeof NodePath = NodePath,
): string => {
  const invalid = () => new Error(`source ${JSON.stringify(source)} must be an absolute path or ~/...`);
  if (typeof source !== "string" || source === "") throw invalid();
  let expanded: string;
  if (source === "~") {
    expanded = home;
  } else if (source.startsWith("~/") || source.startsWith("~\\")) {
    const rest = source.slice(2);
    if (rest.startsWith("/") || rest.startsWith("\\")) throw invalid();
    expanded = rest === "" ? home : pathApi.join(home, rest);
  } else {
    expanded = source;
  }
  if (!isFullAbsolute(expanded, pathApi)) throw invalid();
  return expanded;
};

interface ManagedTargets {
  readonly agentsDir: string | null;
  readonly agentkitDir: string | null;
  readonly agentsSkills: string | null;
  readonly agentsFile: string | null;
  readonly agentkitHooks: string | null;
}

const managedTargets = (home: string): ManagedTargets => ({
  agentsDir: realPathOrNull(NodePath.join(home, ".agents")),
  agentkitDir: realPathOrNull(NodePath.join(home, ".agentkit")),
  agentsSkills: realPathOrNull(NodePath.join(home, ".agents", "skills")),
  agentsFile: realPathOrNull(NodePath.join(home, ".agents", "AGENTS.md")),
  agentkitHooks: realPathOrNull(NodePath.join(home, ".agentkit", "hooks")),
});

const isManagedAlias = (resolved: string, real: string, managed: ManagedTargets): boolean => {
  const pairs: ReadonlyArray<readonly [string | null, string | null]> = [
    [real, managed.agentsDir],
    [real, managed.agentkitDir],
    [realPathOrNull(NodePath.join(resolved, "skills")), managed.agentsSkills],
    [realPathOrNull(NodePath.join(resolved, "AGENTS.md")), managed.agentsFile],
    [realPathOrNull(NodePath.join(resolved, "hooks")), managed.agentkitHooks],
  ];
  return pairs.some(([candidate, target]) => target !== null && candidate === target);
};

/** Reads the sources of a host without the hook runner, which Windows does not have. */
export const readHostSources = (home: string, file: string): HostSources => {
  const sources: Array<string> = [];
  const seen = new Map<string, string>();
  const problems: Array<{ readonly path: string; readonly text: string }> = [];
  let rawSources: ReadonlyArray<unknown> = [];
  try {
    rawSources = configuredSources(file);
  } catch (cause) {
    problems.push({ path: file, text: errorText(cause) });
  }
  if (rawSources.length > 0) {
    const managed = managedTargets(home);
    for (const source of rawSources) {
      if (typeof source !== "string" || source === "") {
        problems.push({
          path: file,
          text: 'each entry of "sources" must be an absolute path or ~/...',
        });
        continue;
      }
      let resolved: string;
      try {
        resolved = expandSourcePath(source, home);
      } catch (cause) {
        problems.push({ path: file, text: errorText(cause) });
        continue;
      }
      let real: string;
      try {
        real = realPath(resolved);
        if (!NodeFS.statSync(real).isDirectory()) {
          problems.push({ path: resolved, text: "source is not a folder" });
          continue;
        }
      } catch (cause) {
        const text = isNoEntry(cause)
          ? "source folder does not exist"
          : `cannot read it: ${errorText(cause)}`;
        problems.push({ path: resolved, text });
        continue;
      }
      if (isManagedAlias(resolved, real, managed)) {
        problems.push({
          path: resolved,
          text: "source must not be or point into ~/.agents or ~/.agentkit",
        });
        continue;
      }
      const first = seen.get(real);
      if (first !== undefined) {
        problems.push({
          path: resolved,
          text: `duplicate source (same folder as ${first})`,
        });
        continue;
      }
      seen.set(real, resolved);
      sources.push(real);
    }
  }
  const assets = process.env.AGENTKIT_ASSETS_DIR;
  if (assets) {
    const agentAssets = NodePath.join(assets, "agent");
    try {
      const real = realPath(agentAssets);
      if (!seen.has(real)) {
        seen.set(real, agentAssets);
        sources.push(real);
      }
    } catch (cause) {
      problems.push({ path: agentAssets, text: errorText(cause) });
    }
  }
  return { sources, problems };
};

/** A conflict when the plan makes links and Windows refuses a trial link in the temporary folder. */
export const symlinkConflicts = (planned: ReadonlyArray<Planned>): ReadonlyArray<Planned> => {
  const makesLinks = planned.some(
    (item) => item.level === "fix" && (item.op.op === "link" || item.op.op === "relink"),
  );
  if (!onWindows() || !makesLinks) return [];
  const tempDir = NodeOS.tmpdir();
  let folder: string;
  try {
    folder = NodeFS.mkdtempSync(NodePath.join(tempDir, "agentkit-link-"));
  } catch (cause) {
    const text = `cannot check symbolic link support in the temporary folder: ${errorText(cause)}`;
    return [findingAt("conflict", { kind: null, agent: null, path: tempDir }, text)];
  }
  const conflicts: Array<Planned> = [];
  try {
    NodeFS.symlinkSync("target", NodePath.join(folder, "link"), "file");
  } catch (cause) {
    const text =
      "Windows refuses to create symbolic links; turn on Developer Mode " +
      `(run: start ms-settings:developers) and try again: ${errorText(cause)}`;
    conflicts.push(findingAt("conflict", { kind: null, agent: null, path: null }, text));
  }
  try {
    NodeFS.rmSync(folder, { recursive: true, force: true });
  } catch (cause) {
    const text = `cannot remove temporary link-check folder: ${errorText(cause)}`;
    conflicts.push(findingAt("conflict", { kind: null, agent: null, path: folder }, text));
  }
  return conflicts;
};
