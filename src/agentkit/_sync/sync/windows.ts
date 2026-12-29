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

const sourceFolder = (source: unknown, home: string): string => {
  const path = typeof source === "string" ? source.replace(/^~(?=$|[\\/])/, () => home) : "";
  if (!NodePath.isAbsolute(path)) {
    throw new Error(`source ${JSON.stringify(source)} must be an absolute path or ~/...`);
  }
  const real = realPath(path);
  if (!NodeFS.statSync(real).isDirectory()) throw new Error(`source ${path} is not a folder`);
  if ([".agents", ".agentkit"].some((name) => realPathOrNull(NodePath.join(home, name)) === real)) {
    throw new Error("source must not be ~/.agents or ~/.agentkit");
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
  const folder = NodeFS.mkdtempSync(NodePath.join(NodeOS.tmpdir(), "agentkit-link-"));
  try {
    NodeFS.symlinkSync("target", NodePath.join(folder, "link"), "file");
    return [];
  } catch (cause) {
    const text =
      "Windows refuses to create symbolic links; turn on Developer Mode " +
      `(run: start ms-settings:developers) and try again: ${errorText(cause)}`;
    return [findingAt("conflict", { kind: null, agent: null, path: null }, text)];
  } finally {
    NodeFS.rmSync(folder, { recursive: true, force: true });
  }
};
