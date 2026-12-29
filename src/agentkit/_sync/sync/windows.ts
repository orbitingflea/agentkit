import type { InspectReport } from "../hooks/inspect.ts";
import { errorText, isObject, onWindows, realPath, realPathOrNull } from "../hooks/shapes.ts";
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

const isManagedAlias = (resolved: string, real: string, home: string): boolean => {
  const pairs: ReadonlyArray<readonly [string | null, string | null]> = [
    [real, realPathOrNull(NodePath.join(home, ".agents"))],
    [real, realPathOrNull(NodePath.join(home, ".agentkit"))],
    [realPathOrNull(NodePath.join(resolved, "skills")), realPathOrNull(NodePath.join(home, ".agents", "skills"))],
    [realPathOrNull(NodePath.join(resolved, "AGENTS.md")), realPathOrNull(NodePath.join(home, ".agents", "AGENTS.md"))],
    [realPathOrNull(NodePath.join(resolved, "hooks")), realPathOrNull(NodePath.join(home, ".agentkit", "hooks"))],
  ];
  return pairs.some(([candidate, target]) => target !== null && candidate === target);
};

const sourceFolder = (source: unknown, home: string): string => {
  const path = expandSourcePath(source, home);
  const real = realPath(path);
  if (!NodeFS.statSync(real).isDirectory()) throw new Error(`source ${path} is not a folder`);
  if (isManagedAlias(path, real, home)) {
    throw new Error("source must not be or point into ~/.agents or ~/.agentkit");
  }
  return real;
};

/** Reads the sources of a host without the hook runner, which Windows does not have. */
export const readHostSources = (home: string, path: string): HostSources => {
  const sources = new Set<string>();
  const problems: Array<{ readonly path: string; readonly text: string }> = [];
  const attempt = (step: () => void): void => {
    try {
      step();
    } catch (cause) {
      problems.push({ path, text: errorText(cause) });
    }
  };
  attempt(() => {
    for (const source of configuredSources(path)) {
      attempt(() => {
        const folder = sourceFolder(source, home);
        if (sources.has(folder)) throw new Error(`duplicate source ${folder}`);
        sources.add(folder);
      });
    }
  });
  const assets = process.env.AGENTKIT_ASSETS_DIR;
  if (assets) attempt(() => sources.add(realPath(NodePath.join(assets, "agent"))));
  return { sources: [...sources], problems };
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
  try {
    NodeFS.symlinkSync("target", NodePath.join(folder, "link"), "file");
    return [];
  } catch (cause) {
    const text =
      "Windows refuses to create symbolic links; turn on Developer Mode " +
      `(run: start ms-settings:developers) and try again: ${errorText(cause)}`;
    return [findingAt("conflict", { kind: null, agent: null, path: null }, text)];
  } finally {
    try {
      NodeFS.rmSync(folder, { recursive: true, force: true });
    } catch {
    }
  }
};
