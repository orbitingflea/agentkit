import type { Stats } from "node:fs";

import { physicalPath, realPath } from "../hooks/shapes.ts";
import { describe, linkTextOf, lstatOrNull, realPathOrNull } from "./findings.ts";
import { type Claim, OWNED } from "./layout.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

/** How the entry at a claimed path stands to the claim's canonical path. */
export type Relation =
  | "absent"
  // A link whose text, resolved from the real folder that holds it, names the canonical entry.
  | "ours"
  // Not ours, but the same real path or the same content as the canonical entry.
  | "same"
  // The agent keeps it there itself (OWNED).
  | "owned"
  | "other";

export interface Look {
  readonly relation: Relation;
  readonly linkText: string | null;
  readonly what: string;
}

export type PlannedCanonicalTarget =
  | { readonly kind: "link"; readonly target: string }
  | { readonly kind: "content"; readonly content: string };

/** What judging a claim needs to know about the run. */
export interface Context {
  readonly home: string;
  readonly realHome: string;
  /** The real project root, or null in global scope. */
  readonly root: string | null;
  /** Canonical paths under home/.agents/ that this run creates or updates before wiring agents. */
  readonly plannedCanonical: ReadonlyMap<string, PlannedCanonicalTarget>;
}

const MAX_COMPARE_ENTRIES = 4000;
const MAX_COMPARE_BYTES = 64 * 1024 * 1024;

export const samePlace = (left: string, right: string): boolean => {
  try {
    return physicalPath(left, false) === physicalPath(right, false);
  } catch {
    return left === right;
  }
};

export const isReadableFile = (path: string): boolean => {
  try {
    NodeFS.accessSync(path, NodeFS.constants.R_OK);
    return NodeFS.statSync(path).isFile();
  } catch {
    return false;
  }
};

/**
 * Whether two trees hold the same names, file bytes, executable bits and link endpoints. A special file, a
 * read error, or a tree above the size caps counts as different.
 */
const sameContent = (left: string, right: string): boolean => {
  let entries = 0;
  let bytes = 0;
  const same = (one: string, two: string, look: (path: string) => Stats): boolean => {
    entries += 1;
    if (entries > MAX_COMPARE_ENTRIES) return false;
    const first = look(one);
    const second = look(two);
    if (first.isSymbolicLink() || second.isSymbolicLink()) {
      const end = realPathOrNull(one);
      const bothLinks = first.isSymbolicLink() && second.isSymbolicLink();
      return bothLinks && end !== null && end === realPathOrNull(two);
    }
    if (first.isDirectory() && second.isDirectory()) {
      const names = NodeFS.readdirSync(one).sort();
      const others = NodeFS.readdirSync(two).sort();
      return (
        names.length === others.length &&
        names.every(
          (name, index) =>
            name === others[index] &&
            same(NodePath.join(one, name), NodePath.join(two, name), NodeFS.lstatSync),
        )
      );
    }
    if (!first.isFile() || !second.isFile()) return false;
    if (first.size !== second.size || (first.mode & 0o111) !== (second.mode & 0o111)) return false;
    bytes += first.size;
    return bytes <= MAX_COMPARE_BYTES && NodeFS.readFileSync(one).equals(NodeFS.readFileSync(two));
  };
  try {
    return same(left, right, NodeFS.statSync);
  } catch {
    return false;
  }
};

/**
 * Where the text of a link in a real folder leads: its folders resolved in the order that the kernel follows
 * them, and its last name kept. Null when a folder of it cannot be resolved, so that a link whose end is
 * unknown is never ours.
 */
export const linkEnd = (realFolderOfLink: string, linkText: string): string | null => {
  const text = linkText.replace(/\/+$/, "");
  const name = NodePath.basename(text);
  if (name === "" || name === "." || name === "..") return null;
  const folderText = text.slice(0, text.length - name.length);
  const folder = NodePath.isAbsolute(text) ? folderText : `${realFolderOfLink}/${folderText}`;
  const real = realPathOrNull(folder);
  return real === null ? null : NodePath.join(real, name);
};

export const plannedEnd = (realParent: string, linkText: string): string | null => {
  try {
    const text = linkText.replace(/\/+$/, "");
    const base = NodePath.basename(text);
    if (base === "" || base === "." || base === "..") return null;
    return physicalPath(NodePath.isAbsolute(text) ? text : `${realParent}/${text}`, false);
  } catch {
    return null;
  }
};

export const relate = (claim: Claim, canonical: string, context: Context): Look => {
  const entry = lstatOrNull(claim.path);
  const linkText = entry === null ? null : linkTextOf(claim.path, entry);
  const look = (relation: Relation): Look => ({
    relation,
    linkText,
    what: entry === null ? "nothing" : describe(entry, linkText),
  });
  const folder = NodePath.dirname(claim.path);
  const realParent = linkText === null ? null : realPath(folder);
  const end = realParent === null || linkText === null ? null : linkEnd(realParent, linkText);
  const folders = realParent === null ? [folder] : [folder, realParent];
  const name = NodePath.basename(claim.path);
  // A name that the agent fills itself counts before presence, so sync never makes an entry it then refuses.
  if (claim.kind === "skills" && OWNED[claim.agent]({ name, linkTarget: end, folders })) return look("owned");
  if (entry === null) return look("absent");
  const canonicalPhysical = physicalPath(canonical, false);
  const planned = context.plannedCanonical.get(canonical);
  const effectiveEnd =
    end ?? (planned !== undefined && realParent !== null && linkText !== null ? plannedEnd(realParent, linkText) : null);
  if (effectiveEnd !== null && effectiveEnd === canonicalPhysical) return look("ours");
  const real = realPathOrNull(claim.path);
  if (planned !== undefined) {
    if (planned.kind === "link") {
      if ((real !== null && real === realPathOrNull(planned.target)) || sameContent(claim.path, planned.target)) {
        return look("same");
      }
    } else if (
      real !== null &&
      NodeFS.statSync(real).isFile() &&
      NodeFS.readFileSync(real, "utf8") === planned.content
    ) {
      return look("same");
    }
    return look("other");
  }
  if ((real !== null && real === realPathOrNull(canonical)) || sameContent(claim.path, canonical)) {
    return look("same");
  }
  return look("other");
};
