import type { Agent } from "../abstract/hooks.ts";
import { configPath } from "../hooks/inspect.ts";
import { errorText, physicalPath } from "../hooks/shapes.ts";
import {
  AGENT_NAMES,
  findingAt,
  isAtOrInside,
  type Op,
  opPath,
  type Planned,
  realPathOrNull,
} from "./findings.ts";
import { isStrictlyInside, type Sources } from "./layout.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

/** The real paths of the canonical skills folder and of each skill. */
export const skillPaths = (skills: string, names: ReadonlyArray<string> | null): ReadonlyArray<string> =>
  [skills, ...(names ?? []).map((name) => NodePath.join(skills, name))].flatMap(
    (path) => realPathOrNull(path) ?? [],
  );

const entriesOf = (folder: string): ReadonlyArray<string> => {
  try {
    return NodeFS.readdirSync(folder).map((name) => NodePath.join(folder, name));
  } catch {
    return [];
  }
};

/**
 * The real paths of the canonical sources: the skills, the instruction files, and the hook rules folder of
 * each of ruleHomes with each entry in it, which can be a link to a rule elsewhere.
 */
export const sourcePaths = (sources: Sources, ruleHomes: ReadonlyArray<string>): ReadonlyArray<string> => {
  const rules = ruleHomes.map((folder) => NodePath.join(folder, ".agentkit", "hooks"));
  const paths = [...sources.instructions, configPath(sources.home), ...rules, ...rules.flatMap(entriesOf)];
  return [
    ...new Set([
      ...skillPaths(sources.skills, sources.skillNames),
      ...paths.flatMap((path) => realPathOrNull(path) ?? []),
    ]),
  ];
};

/** The real paths of configured source inputs (instructions, skills, hooks) and user hooks. */
export const configuredSourcePaths = (
  sourceDirs: ReadonlyArray<string>,
  home: string,
): ReadonlyArray<string> => {
  const paths: Array<string> = [
    ...sourceDirs.flatMap((dir) => {
      const skillsDir = NodePath.join(dir, "skills");
      const hooksDir = NodePath.join(dir, "hooks");
      return [
        NodePath.join(dir, "AGENTS.md"),
        skillsDir,
        ...entriesOf(skillsDir),
        hooksDir,
        ...entriesOf(hooksDir),
      ];
    }),
    configPath(home),
    NodePath.join(home, ".agentkit", "hooks"),
    ...entriesOf(NodePath.join(home, ".agentkit", "hooks")),
  ];
  return [...new Set(paths.flatMap((path) => realPathOrNull(path) ?? []))];
};

/** What the writes of a plan keep clear of. */
export interface WriteBounds {
  /** The real paths of the canonical sources: no write lands at or below one. */
  readonly sources: ReadonlyArray<string>;
  /** The physical skills folders where an agent only reads: no write lands at or below one. */
  readonly readOnly: ReadonlyMap<string, Agent>;
  /** The real project root, which every project write stays in, or null in global scope. */
  readonly root: string | null;
}

/** Which write bounds apply to a guarded item. */
export type Zone = "materialize" | "agents";

/** One planned item paired with the write-bounds zone that governs it. */
export interface GuardedItem {
  readonly zone: Zone;
  readonly item: Planned;
}

/**
 * The plan with a conflict in place of each fix whose write lands, through links, outside the project, in a
 * canonical source, in a skills folder where another agent only reads, or at or below where an earlier fix
 * writes, or that makes an entry above an earlier write. File and state writes are judged through their last
 * link, and each file change is pinned to its landing, so that it writes where it was judged.
 */
export const guardWrites = (
  items: ReadonlyArray<GuardedItem>,
  boundsByZone: Readonly<Record<Zone, WriteBounds>>,
): ReadonlyArray<Planned> => {
  const writes: Array<{ readonly landing: string; readonly item: Planned & { readonly level: "fix" } }> = [];
  // After such an op, a write below its path goes through what it made.
  const makesEntry = (op: Op): boolean => op.op !== "unlink" && op.op !== "delete-file";
  return items.map(({ zone, item }): Planned => {
    if (item.level !== "fix") return item;
    const bounds = boundsByZone[zone];
    const conflict = (text: string): Planned => findingAt("conflict", item, text);
    const throughLast = item.op.op === "file" || item.op.op === "state";
    let landing: string;
    try {
      landing = physicalPath(opPath(item.op), throughLast);
    } catch (cause) {
      return conflict(`cannot reach its folder: ${errorText(cause)}`);
    }
    if (bounds.root !== null && !isAtOrInside(NodePath.dirname(landing), bounds.root)) {
      const text = `its folder leads out of the project ${bounds.root} through a link; sync writes only inside it`;
      return conflict(text);
    }
    const source = bounds.sources.find((path) => isAtOrInside(landing, path));
    if (source !== undefined) {
      const how = landing === opPath(item.op) ? "it is in" : "it leads through a link into";
      return conflict(`${how} the canonical ${source}; sync never writes there`);
    }
    for (const [folder, reader] of bounds.readOnly) {
      if (isAtOrInside(landing, folder)) {
        return conflict(`${AGENT_NAMES[reader]} also reads skills in ${folder}, where sync writes nothing`);
      }
    }
    for (const earlier of writes) {
      if (earlier.landing === landing) {
        return conflict(`the same file as ${earlier.item.path}, which sync also writes`);
      }
      if (makesEntry(earlier.item.op) && isStrictlyInside(landing, earlier.landing)) {
        return conflict(`it is below ${earlier.item.path}, which sync makes in this run`);
      }
      if (makesEntry(item.op) && isStrictlyInside(earlier.landing, landing)) {
        return conflict(`${earlier.item.path}, which sync also writes, is below it`);
      }
    }
    writes.push({ landing, item });
    const { op } = item;
    return op.op === "file" ? { ...item, op: { op: "file", change: { ...op.change, path: landing } } } : item;
  });
};
