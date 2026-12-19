import type { Stats } from "node:fs";

import type { Agent } from "../abstract/hooks.ts";
import { errorText, physicalPath, realPath } from "../hooks/shapes.ts";
import {
  AGENT_NAMES,
  describe,
  findingAt,
  linkTextOf,
  lstatOrNull,
  type Planned,
  realPathOrNull,
} from "./findings.ts";
import { judge } from "./judge.ts";
import {
  type Claim,
  entryClaims,
  type Place,
  placesFor,
  type SkillsPlace,
  type Sources,
} from "./layout.ts";
import type { Context } from "./relate.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

interface Expanded {
  readonly claims: ReadonlyArray<Claim>;
  readonly planned: ReadonlyArray<Planned>;
}

/** Whether the entry at path is a link to nothing whose text names target, which is gone too. */
const isGoneLinkTo = (path: string, entry: Stats, target: string): boolean => {
  if (!entry.isSymbolicLink() || realPathOrNull(path) !== null) return false;
  try {
    const text = NodeFS.readlinkSync(path);
    const end = NodePath.isAbsolute(text) ? text : `${realPath(NodePath.dirname(path))}/${text}`;
    return physicalPath(end, false) === physicalPath(target, false);
  } catch {
    return false;
  }
};

const expandSkills = (place: SkillsPlace, sources: Sources): Expanded => {
  const at = { kind: "skills", agent: place.agent, path: place.folder } as const;
  const none: Expanded = { claims: [], planned: [] };
  const conflict = (text: string): Expanded => ({
    claims: [],
    planned: [findingAt("conflict", at, text)],
  });
  try {
    const entry = lstatOrNull(place.folder);
    if (sources.skillNames === null) {
      if (!place.wholeLink || entry === null || !isGoneLinkTo(place.folder, entry, place.canonical)) return none;
      const text = `a link to ${place.canonical}, which is gone; sync keeps it`;
      return { claims: [], planned: [findingAt("problem", at, text)] };
    }
    if (entry === null) {
      const claims: ReadonlyArray<Claim> = place.wholeLink
        ? [{ ...at, want: { is: "reach", canonical: place.canonical } }]
        : place.named === "reach"
          ? entryClaims(place, [], sources)
          : [];
      return { claims, planned: [] };
    }
    const real = realPathOrNull(place.folder);
    const canonical = realPathOrNull(place.canonical);
    const what = describe(entry, linkTextOf(place.folder, entry));
    if (place.wholeLink && !entry.isDirectory()) {
      // Only the end counts for the whole folder: a link to a copy would stop following the canonical skills.
      if (real !== null && real === canonical) return none;
      return conflict(`${what}, not a link to ${place.canonical}`);
    }
    if (real === null || !NodeFS.statSync(real).isDirectory()) return conflict(`${what}, not a folder`);
    if (place.named === "reach" && real === canonical) return none;
    return { claims: entryClaims(place, NodeFS.readdirSync(place.folder), sources), planned: [] };
  } catch (cause) {
    return conflict(`cannot read it: ${errorText(cause)}`);
  }
};

const overrideProblems = (agent: Agent, path: string, sources: Sources): ReadonlyArray<Planned> => {
  const at = { kind: "instructions", agent, path } as const;
  try {
    if (!(NodeFS.statSync(path, { throwIfNoEntry: false })?.isFile() ?? false)) return [];
    if (NodeFS.readFileSync(path, "utf8").trim() === "") return [];
  } catch (cause) {
    return [findingAt("problem", at, `cannot read it: ${errorText(cause)}`)];
  }
  const canonical = sources.instructions[0] ?? "AGENTS.md";
  const text = `${AGENT_NAMES[agent]} reads this file in place of AGENTS.md, so it does not read ${canonical}`;
  return [findingAt("problem", at, text)];
};

const expand = (place: Place, sources: Sources): Expanded => {
  switch (place.is) {
    case "claim":
      return { claims: [place.claim], planned: [] };
    case "skills":
      return expandSkills(place, sources);
    case "override":
      return { claims: [], planned: overrideProblems(place.agent, place.path, sources) };
  }
};

export interface ClaimPlan {
  readonly planned: ReadonlyArray<Planned>;
  /** The physical skills folders where an agent only reads, with that agent. Sync writes nothing in them. */
  readonly readOnly: ReadonlyMap<string, Agent>;
}

// A claim below a folder that cannot be resolved stands for itself; its judge or the write guard refuses it.
const entryKey = (path: string): string => {
  try {
    return physicalPath(path, false);
  } catch {
    return path;
  }
};

const physicalFolderOrNull = (folder: string): string | null => {
  try {
    return physicalPath(folder, true);
  } catch {
    return null;
  }
};

/** The findings of every claim of the sources; a claim that lands where an earlier one did is planned once. */
export const claimFindings = (sources: Sources, context: Context): ClaimPlan => {
  const planned: Array<Planned> = [];
  const firstAt = new Map<string, Claim>();
  const readOnly = new Map<string, Agent>();
  for (const place of placesFor(sources)) {
    if (place.is === "skills" && place.named === "shadow") {
      const folder = physicalFolderOrNull(place.folder);
      if (folder !== null && !readOnly.has(folder)) readOnly.set(folder, place.agent);
    }
    const expanded = expand(place, sources);
    planned.push(...expanded.planned);
    for (const claim of expanded.claims) {
      const key = entryKey(claim.path);
      const first = firstAt.get(key);
      if (first === undefined) {
        firstAt.set(key, claim);
        planned.push(...judge(claim, context));
      } else if (JSON.stringify(first.want) !== JSON.stringify(claim.want)) {
        const text = `the same entry as ${first.path}, where ${AGENT_NAMES[first.agent]} needs another thing`;
        planned.push(findingAt("conflict", claim, text));
      }
    }
  }
  return { planned, readOnly };
};
