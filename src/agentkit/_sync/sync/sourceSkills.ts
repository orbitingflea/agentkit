import type { Stats } from "node:fs";

import {
  errorText,
  isMissingFile,
  isNoEntry,
  isObject,
  physicalPath,
  readStateFile,
  runnerPaths,
} from "../hooks/shapes.ts";
import {
  describe,
  findingAt,
  linkTextOf,
  lstatOrNull,
  type Planned,
  realPathOrNull,
} from "./findings.ts";
import { isReadableFile, linkEnd, plannedEnd } from "./relate.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

export interface CanonicalSkills {
  readonly names: ReadonlyArray<string> | null;
  readonly entries: ReadonlySet<string>;
  readonly planned: ReadonlyArray<Planned>;
}

/** The canonical skills: the non-dot entries that are folders, links to folders, or links to nothing. */
export const readCanonicalSkills = (folder: string, missingIsProblem: boolean): CanonicalSkills => {
  const problem = (path: string, text: string): Planned =>
    findingAt("problem", { kind: "skills", agent: null, path }, text);
  let entries: ReadonlyArray<string>;
  try {
    entries = NodeFS.readdirSync(folder).sort();
  } catch (cause) {
    if (isNoEntry(cause) && !missingIsProblem) return { names: null, entries: new Set(), planned: [] };
    const why = isNoEntry(cause) ? "it is missing" : `cannot read it: ${errorText(cause)}`;
    return {
      names: null,
      entries: new Set(),
      planned: [problem(folder, `${why}, so no skill is linked or listed`)],
    };
  }
  const names: Array<string> = [];
  const planned: Array<Planned> = [];
  for (const name of entries.filter((entry) => !entry.startsWith("."))) {
    const path = NodePath.join(folder, name);
    try {
      const entry = NodeFS.lstatSync(path);
      const target = entry.isSymbolicLink() ? NodeFS.statSync(path, { throwIfNoEntry: false }) : entry;
      if (target === undefined) {
        names.push(name);
        planned.push(problem(path, `a link to nothing: ${NodeFS.readlinkSync(path)}`));
      } else if (target.isDirectory()) {
        names.push(name);
        if (!isReadableFile(NodePath.join(path, "SKILL.md"))) {
          planned.push(problem(path, "it has no readable SKILL.md, so no agent loads it"));
        }
      }
    } catch (cause) {
      planned.push(problem(path, `cannot read it: ${errorText(cause)}`));
    }
  }
  return { names, entries: new Set(entries), planned };
};

export type SyncedSkills =
  | { readonly ok: true; readonly path: string; readonly raw: string | null; readonly links: ReadonlyMap<string, string> }
  | { readonly ok: false; readonly path: string; readonly problem: string };

export const readSyncedSkills = (home: string): SyncedSkills => {
  const paths = runnerPaths(home);
  const path = NodePath.join(paths.stateDir, "synced-skills.json");
  const fail = (problem: string): SyncedSkills => ({ ok: false, path, problem });
  let raw: string | null;
  try {
    raw = readStateFile(paths, path);
  } catch (cause) {
    if (!isMissingFile(cause)) return fail(`cannot read it: ${errorText(cause)}`);
    raw = null;
  }
  if (raw === null) return { ok: true, path, raw: null, links: new Map() };
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (cause) {
    return fail(`not JSON: ${errorText(cause)}`);
  }
  if (!isObject(parsed)) return fail("it does not hold a JSON object");
  if (!isObject(parsed.links)) return fail('its "links" is not an object');
  const links = new Map<string, string>();
  for (const [name, target] of Object.entries(parsed.links)) {
    if (typeof target !== "string") return fail('an entry of its "links" is not a string');
    links.set(name, target);
  }
  return { ok: true, path, raw, links };
};

const formatSyncedSkills = (links: ReadonlyMap<string, string>): string => {
  const ordered = Object.fromEntries([...links.entries()].sort(([left], [right]) => (left < right ? -1 : 1)));
  return `${JSON.stringify({ links: ordered }, null, 2)}\n`;
};

export interface MaterializedSkills {
  readonly planned: ReadonlyArray<Planned>;
  readonly names: ReadonlyArray<string> | null;
  readonly entries: ReadonlySet<string>;
  readonly plannedLinks: ReadonlyMap<string, string>;
}

export const planSourceSkills = (
  sourceDirs: ReadonlyArray<string>,
  canonicalSkillsDir: string,
  home: string,
  state: SyncedSkills,
): MaterializedSkills => {
  const at = (path: string) => ({ kind: "skills", agent: null, path }) as const;
  const planned: Array<Planned> = [];
  const byName = new Map<string, Array<{ readonly path: string; readonly valid: boolean }>>();
  const knownSourceSkillDirs = new Set<string>();
  const unreadableSourceSkillDirs = new Set<string>();
  for (const dir of sourceDirs) {
    const skillsDir = NodePath.join(dir, "skills");
    try {
      knownSourceSkillDirs.add(physicalPath(skillsDir, true));
    } catch {
      // Unresolvable symlinked skills/ is reported below.
    }
    let entry: Stats | null;
    try {
      entry = lstatOrNull(skillsDir);
    } catch (cause) {
      planned.push(findingAt("conflict", at(skillsDir), `cannot read it: ${errorText(cause)}`));
      continue;
    }
    if (entry === null) continue;
    const real = realPathOrNull(skillsDir);
    if (real === null || !NodeFS.statSync(real).isDirectory()) {
      const what = describe(entry, linkTextOf(skillsDir, entry));
      planned.push(findingAt("conflict", at(skillsDir), `${what}, not a folder`));
      continue;
    }
    knownSourceSkillDirs.add(real);
    const scanned = readCanonicalSkills(skillsDir, false);
    planned.push(...scanned.planned);
    if (scanned.names === null) {
      unreadableSourceSkillDirs.add(real);
      continue;
    }
    for (const name of scanned.names) {
      const path = NodePath.join(skillsDir, name);
      const item = { path, valid: realPathOrNull(path) !== null };
      const list = byName.get(name);
      if (list === undefined) byName.set(name, [item]);
      else list.push(item);
    }
  }
  const colliding = new Set<string>();
  for (const [name, matches] of byName) {
    if (matches.length < 2) continue;
    colliding.add(name);
    const [first, ...rest] = matches;
    for (const duplicate of rest) {
      planned.push(
        findingAt(
          "conflict",
          at(duplicate.path),
          `the same skill name as ${first?.path ?? name}; rename or remove one`,
        ),
      );
    }
  }
  const failDir = (text: string): MaterializedSkills => {
    planned.push(findingAt("conflict", at(canonicalSkillsDir), text));
    return { planned, names: null, entries: new Set(), plannedLinks: new Map() };
  };
  let dirEntry: Stats | null;
  try {
    dirEntry = lstatOrNull(canonicalSkillsDir);
  } catch (cause) {
    return failDir(`cannot read it: ${errorText(cause)}`);
  }
  if (dirEntry !== null) {
    const real = realPathOrNull(canonicalSkillsDir);
    if (real === null || !NodeFS.statSync(real).isDirectory()) {
      return failDir(`${describe(dirEntry, linkTextOf(canonicalSkillsDir, dirEntry))}, not a folder`);
    }
  }
  const existing =
    dirEntry === null
      ? { names: null, entries: new Set<string>(), planned: [] as ReadonlyArray<Planned> }
      : readCanonicalSkills(canonicalSkillsDir, false);
  const realCanonicalSkillsDir = realPathOrNull(canonicalSkillsDir);
  const managedLinkOf = (
    name: string,
  ): { readonly linkText: string; readonly end: string; readonly fromState: boolean } | null => {
    if (realCanonicalSkillsDir === null) return null;
    const linkPath = NodePath.join(canonicalSkillsDir, name);
    const entry = lstatOrNull(linkPath);
    if (entry === null || !entry.isSymbolicLink()) return null;
    const linkText = NodeFS.readlinkSync(linkPath);
    const end = linkEnd(realCanonicalSkillsDir, linkText) ?? plannedEnd(realCanonicalSkillsDir, linkText);
    if (state.ok && state.links.get(name) === linkText) {
      return { linkText, end: end ?? linkText, fromState: true };
    }
    if (end === null || NodePath.basename(end) !== name) return null;
    return knownSourceSkillDirs.has(NodePath.dirname(end)) ? { linkText, end, fromState: false } : null;
  };
  const effectiveNames = new Set(existing.names ?? []);
  const effectiveEntries = new Set(existing.entries);
  const plannedLinks = new Map<string, string>();
  const nextLinks = new Map<string, string>();
  const unlinkedPaths = new Set<string>();
  const recordLink = (name: string, linkPath: string, target: string): void => {
    effectiveNames.add(name);
    effectiveEntries.add(name);
    plannedLinks.set(linkPath, target);
    nextLinks.set(name, target);
  };
  const sortedNames = [...byName.keys()].filter((name) => !colliding.has(name)).sort();
  for (const name of sortedNames) {
    const match = byName.get(name)?.[0];
    if (match === undefined) continue;
    const linkPath = NodePath.join(canonicalSkillsDir, name);
    const targetPhysical = physicalPath(match.path, false);
    let entry: Stats | null;
    try {
      entry = lstatOrNull(linkPath);
    } catch (cause) {
      planned.push(findingAt("conflict", at(linkPath), `cannot read it: ${errorText(cause)}`));
      continue;
    }
    if (entry === null) {
      if (!match.valid) continue;
      planned.push({
        ...findingAt("fix", at(linkPath), `link to ${match.path}`),
        op: { op: "link", path: linkPath, text: match.path },
      });
      recordLink(name, linkPath, match.path);
      continue;
    }
    const managed = managedLinkOf(name);
    if (managed !== null) {
      if (managed.end === targetPhysical) {
        nextLinks.set(name, managed.linkText);
        continue;
      }
      if (!match.valid) continue;
      planned.push({
        ...findingAt("fix", at(linkPath), `relink to ${match.path}`),
        op: { op: "relink", path: linkPath, before: managed.linkText, text: match.path },
      });
      recordLink(name, linkPath, match.path);
      continue;
    }
    const what = describe(entry, linkTextOf(linkPath, entry));
    planned.push(
      findingAt("conflict", at(linkPath), `${what} stands where the link to ${match.path} goes`),
    );
  }
  for (const name of [...existing.entries].sort()) {
    if (byName.has(name)) continue;
    const managed = managedLinkOf(name);
    if (managed === null) continue;
    if (unreadableSourceSkillDirs.has(NodePath.dirname(managed.end))) {
      if (managed.fromState) nextLinks.set(name, managed.linkText);
      continue;
    }
    if (!managed.fromState && lstatOrNull(managed.end) !== null) continue;
    const linkPath = NodePath.join(canonicalSkillsDir, name);
    planned.push({
      ...findingAt("fix", at(linkPath), `remove this link of ours, since ${managed.end} is gone`),
      op: { op: "unlink", path: linkPath, text: managed.linkText },
    });
    effectiveNames.delete(name);
    effectiveEntries.delete(name);
    unlinkedPaths.add(linkPath);
  }
  if (state.ok && (nextLinks.size > 0 || state.raw !== null)) {
    const nextContent = formatSyncedSkills(nextLinks);
    if (state.raw !== nextContent) {
      const why = nextLinks.size > 0 ? "record managed skill links" : "clear managed skill links";
      planned.push({
        ...findingAt("fix", at(state.path), why),
        op: { op: "state", home, path: state.path, before: state.raw, content: nextContent },
      });
    }
  }
  // Keep problems on existing unmanaged entries, but drop broken-link problems for stale links we are removing.
  for (const item of existing.planned) {
    if (item.path !== null && unlinkedPaths.has(item.path)) continue;
    // Also skip duplicate missing-SKILL.md problems already reported on the source skill itself.
    if (item.path !== null && byName.has(NodePath.basename(item.path)) && managedLinkOf(NodePath.basename(item.path)) !== null) {
      continue;
    }
    planned.push(item);
  }
  const unreadableExisting = dirEntry !== null && existing.names === null;
  const hasSkillsFolder = !unreadableExisting && (dirEntry !== null || plannedLinks.size > 0);
  if (dirEntry === null && plannedLinks.size === 0) {
    planned.push(findingAt("problem", at(canonicalSkillsDir), "it is missing, so no skill is linked or listed"));
  }
  return {
    planned,
    names: hasSkillsFolder ? [...effectiveNames].sort() : null,
    entries: effectiveEntries,
    plannedLinks,
  };
};
