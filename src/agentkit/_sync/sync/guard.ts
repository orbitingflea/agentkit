import type { Agent } from "../abstract/hooks.ts";
import { configPath } from "../hooks/inspect.ts";
import { errorText, physicalPath, realPathOrNull } from "../hooks/shapes.ts";
import {
  AGENT_NAMES,
  findingAt,
  isAtOrInside,
  type Op,
  opPath,
  type Planned,
} from "./findings.ts";
import type { Sources } from "./layout.ts";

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

interface IndexedEntry<T> {
  readonly index: number;
  readonly value: T;
}

interface IndexedBounds {
  readonly sources: ReadonlyMap<string, IndexedEntry<string>>;
  readonly readOnly: ReadonlyMap<string, IndexedEntry<{ readonly folder: string; readonly reader: Agent }>>;
}

interface AcceptedWrite {
  readonly index: number;
  readonly path: string | null;
  readonly makes: boolean;
}

const strictPrefixes = (path: string): Array<string> => {
  const prefixes: Array<string> = [];
  const sep = NodePath.sep;
  if (path === sep) return prefixes;
  let at = path.indexOf(sep);
  while (at !== -1) {
    prefixes.push(at === 0 ? sep : path.slice(0, at));
    at = path.indexOf(sep, at + sep.length);
  }
  return prefixes;
};

const indexBounds = (bounds: WriteBounds): IndexedBounds => {
  const sources = new Map<string, IndexedEntry<string>>();
  for (let index = 0; index < bounds.sources.length; index++) {
    const path = bounds.sources[index];
    if (path !== undefined && !sources.has(path)) sources.set(path, { index, value: path });
  }
  const readOnly = new Map<string, IndexedEntry<{ readonly folder: string; readonly reader: Agent }>>();
  let index = 0;
  for (const [folder, reader] of bounds.readOnly) {
    readOnly.set(folder, { index, value: { folder, reader } });
    index += 1;
  }
  return { sources, readOnly };
};

const earliestMatch = <T>(
  landing: string,
  prefixes: ReadonlyArray<string>,
  map: ReadonlyMap<string, IndexedEntry<T>>,
): T | undefined => {
  if (map.size === 0) return undefined;
  let best = map.get(landing);
  for (const prefix of prefixes) {
    const hit = map.get(prefix);
    if (hit !== undefined && (best === undefined || hit.index < best.index)) best = hit;
  }
  return best?.value;
};

const earliestWriteConflict = (
  landing: string,
  prefixes: ReadonlyArray<string>,
  itemMakes: boolean,
  exactWrites: ReadonlyMap<string, AcceptedWrite>,
  earliestDescendant: ReadonlyMap<string, AcceptedWrite>,
): string | null => {
  let bestIndex = Number.POSITIVE_INFINITY;
  let bestText: string | null = null;
  const exact = exactWrites.get(landing);
  if (exact !== undefined) {
    bestIndex = exact.index;
    bestText = `the same file as ${exact.path}, which sync also writes`;
  }
  for (const prefix of prefixes) {
    const ancestor = exactWrites.get(prefix);
    if (ancestor !== undefined && ancestor.makes && ancestor.index < bestIndex) {
      bestIndex = ancestor.index;
      bestText = `it is below ${ancestor.path}, which sync makes in this run`;
    }
  }
  if (itemMakes) {
    const descendant = earliestDescendant.get(landing);
    if (descendant !== undefined && descendant.index < bestIndex) {
      bestIndex = descendant.index;
      bestText = `${descendant.path}, which sync also writes, is below it`;
    }
  }
  return bestText;
};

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
  const exactWrites = new Map<string, AcceptedWrite>();
  const earliestDescendant = new Map<string, AcceptedWrite>();
  const indexedByBounds = new Map<WriteBounds, IndexedBounds>();
  const boundsIndexFor = (bounds: WriteBounds): IndexedBounds => {
    let indexed = indexedByBounds.get(bounds);
    if (indexed === undefined) {
      indexed = indexBounds(bounds);
      indexedByBounds.set(bounds, indexed);
    }
    return indexed;
  };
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
    const prefixes = strictPrefixes(landing);
    const indexed = boundsIndexFor(bounds);
    const source = earliestMatch(landing, prefixes, indexed.sources);
    if (source !== undefined) {
      const how = landing === opPath(item.op) ? "it is in" : "it leads through a link into";
      return conflict(`${how} the canonical ${source}; sync never writes there`);
    }
    const readOnly = earliestMatch(landing, prefixes, indexed.readOnly);
    if (readOnly !== undefined) {
      return conflict(`${AGENT_NAMES[readOnly.reader]} also reads skills in ${readOnly.folder}, where sync writes nothing`);
    }
    const itemMakes = makesEntry(item.op);
    const writeConflict = earliestWriteConflict(landing, prefixes, itemMakes, exactWrites, earliestDescendant);
    if (writeConflict !== null) return conflict(writeConflict);
    const accepted: AcceptedWrite = { index: exactWrites.size, path: item.path, makes: itemMakes };
    exactWrites.set(landing, accepted);
    for (const prefix of prefixes) {
      if (!earliestDescendant.has(prefix)) earliestDescendant.set(prefix, accepted);
    }
    const { op } = item;
    return op.op === "file" ? { ...item, op: { op: "file", change: { ...op.change, path: landing } } } : item;
  });
};
