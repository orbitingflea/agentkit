import { type FileWrite, jsonTextLike } from "../hooks/installer.ts";
import {
  errorText,
  isMissingFile,
  isObject,
  physicalPath,
  realPath,
  realPathOrNull,
} from "../hooks/shapes.ts";
import {
  AGENT_NAMES,
  describe,
  findingAt,
  importSpec,
  isAtOrInside,
  linkTextOf,
  lstatOrNull,
  type Op,
  type Planned,
} from "./findings.ts";
import type { Claim, Want } from "./layout.ts";
import { type Context, type Look, plannedEnd, relate, type Relation, samePlace } from "./relate.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

type Verdict = "ok" | "link" | "unlink" | "keptNote" | "twiceNote" | "onlyHereNote" | "conflict";

const VERDICTS = {
  reach: { absent: "link", ours: "ok", same: "keptNote", owned: "conflict", other: "conflict" },
  shadow: {
    absent: "ok",
    ours: "twiceNote",
    same: "twiceNote",
    owned: "conflict",
    other: "conflict",
  },
  stray: { absent: "ok", ours: "unlink", same: "ok", owned: "ok", other: "onlyHereNote" },
} as const satisfies Record<"reach" | "shadow" | "stray", Record<Relation, Verdict>>;

const fix = (claim: Claim, op: Op, text: string): Planned => ({ ...findingAt("fix", claim, text), op });

// The kernel resolves a relative link from the real folder that holds it, so the text is made from there.
const linkTextFor = (path: string, canonical: string, context: Context): string => {
  const folder = physicalPath(NodePath.dirname(path), true);
  if (context.root !== null) return NodePath.relative(folder, canonical);
  if (!isAtOrInside(folder, context.home) || !isAtOrInside(canonical, context.home)) return canonical;
  return NodePath.relative(folder, canonical);
};

const conflictText = (claim: Claim, want: Want, look: Look): string => {
  const agent = AGENT_NAMES[claim.agent];
  const name = NodePath.basename(claim.path);
  if (look.relation === "owned" && look.what === "nothing") {
    return `${agent} keeps the name ${name} for itself here; rename the canonical skill ${want.canonical}`;
  }
  if (look.relation === "owned") {
    return `${agent} keeps its own ${name} here, beside ${want.canonical} of the same name`;
  }
  if (want.is === "reach") return `${look.what} that differs from ${want.canonical} stands where the link goes`;
  const what = look.what.replace(/^an? /, "");
  return `${agent} also reads ${want.canonical}, and this ${what} of the same name differs from it`;
};

const judgeEntry = (
  claim: Claim,
  want: Want & { readonly is: "reach" | "shadow" | "stray" },
  context: Context,
): ReadonlyArray<Planned> => {
  const look = relate(claim, want.canonical, context);
  const agent = AGENT_NAMES[claim.agent];
  const name = NodePath.basename(claim.path);
  const from = NodePath.dirname(want.canonical);
  switch (VERDICTS[want.is][look.relation]) {
    case "ok":
      return [];
    case "link": {
      // A canonical entry that is a link to nothing has its problem; a link to it could close a loop with it.
      if (realPathOrNull(want.canonical) === null && !context.plannedCanonical.has(want.canonical)) return [];
      const text = linkTextFor(claim.path, want.canonical, context);
      return [fix(claim, { op: "link", path: claim.path, text }, `link to ${text}`)];
    }
    case "unlink":
      return [
        fix(
          claim,
          { op: "unlink", path: claim.path, text: look.linkText ?? "" },
          `remove this link of ours, since ${want.canonical} is gone`,
        ),
      ];
    case "keptNote":
      return [findingAt("note", claim, `kept: the same content as ${want.canonical}`)];
    case "twiceNote":
      return [findingAt("note", claim, `${agent} lists ${name} twice: from here and from ${from}`)];
    case "onlyHereNote":
      return [findingAt("note", claim, `only ${agent} sees this skill; it is not in ${from}`)];
    case "conflict":
      return [findingAt("conflict", claim, conflictText(claim, want, look))];
  }
};

/** Claude Code ends an import at a backslash. */
const IMPORT_LINE = /^@([^\s\\]+)[ \t]*$/;

const firstLine = (file: string): string =>
  (NodeFS.readFileSync(file, "utf8").split("\n", 1)[0] ?? "").replace(/\r$/, "");

/** A path as an import or an agy entry names it: `~/` from the home folder, a relative path from folder. */
const specTarget = (spec: string, folder: string, home: string): string =>
  spec.startsWith("~/") ? NodePath.join(home, spec.slice(2)) : NodePath.resolve(folder, spec);

const importsCanonical = (
  file: string,
  canonical: string,
  context: Context,
  relativeAllowed: boolean,
): boolean => {
  const spec = IMPORT_LINE.exec(firstLine(file))?.[1];
  if (spec === undefined) return false;
  if (!relativeAllowed && !spec.startsWith("~/") && !NodePath.isAbsolute(spec)) return false;
  const target = specTarget(spec, NodePath.dirname(file), context.home);
  const canonicalReal = realPathOrNull(canonical);
  if (canonicalReal === null && context.plannedCanonical.has(canonical)) return samePlace(target, canonical);
  const reached = realPathOrNull(target);
  return reached !== null && reached === canonicalReal;
};

const judgeImport = (
  claim: Claim,
  want: Want & { readonly is: "import" },
  context: Context,
): ReadonlyArray<Planned> => {
  const conflict = (text: string) => [findingAt("conflict", claim, text)];
  // The line that sync writes, so that a fix by hand names no path of one checkout.
  const line = want.line ?? `@${importSpec(NodePath.relative(NodePath.dirname(claim.path), want.canonical))}`;
  const wanted =
    want.line === null
      ? `its first line must be ${line}, or the unify-agent-config skill can move its text into ${want.canonical}`
      : `its first line must be ${line}`;
  const entry = lstatOrNull(claim.path);
  if (entry === null) {
    if (want.line === null) return [];
    if (want.instead !== null && lstatOrNull(want.instead) !== null) return [];
    if (/\s/.test(want.line)) {
      return conflict(`the line ${want.line} would hold white space, where Claude Code ends an import`);
    }
    if (want.line.includes("\\")) {
      return conflict(`the line ${want.line} would hold a backslash, where Claude Code ends an import`);
    }
    return [
      fix(
        claim,
        { op: "create", path: claim.path, content: `${want.line}\n` },
        `create it with the line ${want.line}`,
      ),
    ];
  }
  const real = realPathOrNull(claim.path);
  if (real !== null && real === realPathOrNull(want.canonical)) {
    // Claude Code reads the canonical text here already. An import line in it would import the file itself.
    if (entry.isSymbolicLink()) return [];
    const text = `kept: ${want.canonical} is a link to this file, so Claude Code reads its text as it is`;
    return [findingAt("note", claim, text)];
  }
  if (entry.isSymbolicLink()) {
    if (real === null) {
      if (context.plannedCanonical.has(want.canonical)) {
        const linkText = linkTextOf(claim.path, entry);
        const end = linkText === null ? null : plannedEnd(realPath(NodePath.dirname(claim.path)), linkText);
        if (end !== null && end === physicalPath(want.canonical, false)) return [];
      }
      return conflict("a link to nothing");
    }
    // Claude Code reads a relative import from the folder of the link, not of the file it reaches.
    if (NodeFS.statSync(real).isFile() && importsCanonical(real, want.canonical, context, false)) {
      return [];
    }
    const how =
      context.root === null ? `its first line there must be ${line}` : `make it a file whose first line is ${line}`;
    return conflict(`a link to ${real}; ${how}`);
  }
  if (!entry.isFile()) return conflict(`${describe(entry, null)}, not a file`);
  return importsCanonical(claim.path, want.canonical, context, true) ? [] : conflict(wanted);
};

const isGone = (path: string): boolean => {
  try {
    NodeFS.statSync(path);
    return false;
  } catch (cause) {
    return isMissingFile(cause);
  }
};

/**
 * A problem at each CLAUDE.md whose first line imports, or whose link names, an AGENTS.md that is gone, such
 * as one left behind when its AGENTS.md moved. Sync keeps the file, since it never edits or removes one.
 */
export const goneImports = (files: ReadonlyArray<string>, home: string): ReadonlyArray<Planned> =>
  files.flatMap((path) => {
    const problem = (text: string) => [findingAt("problem", { kind: "instructions", agent: "claude", path }, text)];
    try {
      const entry = lstatOrNull(path);
      if (entry?.isSymbolicLink() === true) {
        const text = NodeFS.readlinkSync(path);
        const named = NodePath.basename(text) === "AGENTS.md" && isGone(path);
        return named ? problem(`a link to ${text}, which is gone; sync keeps it`) : [];
      }
      const spec = entry?.isFile() === true ? IMPORT_LINE.exec(firstLine(path))?.[1] : undefined;
      if (spec === undefined || NodePath.basename(spec) !== "AGENTS.md") return [];
      const target = specTarget(spec, NodePath.dirname(path), home);
      return isGone(target) ? problem(`it imports ${target}, which is gone; sync keeps it`) : [];
    } catch {
      return [];
    }
  });

const judgeListed = (
  claim: Claim,
  want: Want & { readonly is: "listed" },
  context: Context,
): ReadonlyArray<Planned> => {
  const conflict = (text: string) => [findingAt("conflict", claim, text)];
  const added = { path: want.canonical };
  const entry = lstatOrNull(claim.path);
  if (entry === null) {
    return [
      fix(
        claim,
        { op: "create", path: claim.path, content: `${JSON.stringify({ entries: [added] })}\n` },
        `create it with the entry ${want.canonical}`,
      ),
    ];
  }
  if (entry.isSymbolicLink() && realPathOrNull(claim.path) === null) {
    return conflict("a link to nothing");
  }
  if (!NodeFS.statSync(claim.path).isFile()) return conflict("not a file");
  const text = NodeFS.readFileSync(claim.path, "utf8");
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch (cause) {
    return conflict(`not JSON: ${errorText(cause)}`);
  }
  if (!isObject(value)) return conflict("it does not hold a JSON object");
  const entries: unknown = "entries" in value ? value.entries : [];
  if (!Array.isArray(entries)) return conflict('its "entries" is not a list');
  const items = entries.filter(isObject);
  if (items.length < entries.length) return conflict('an item of its "entries" is not an object');
  const real = realPathOrNull(want.canonical);
  const loaded = items.filter(
    (item) =>
      typeof item.path === "string" &&
      NodePath.isAbsolute(item.path) &&
      (real !== null ? realPathOrNull(item.path) === real : samePlace(item.path, want.canonical)),
  );
  const planned: Array<Planned> = items.flatMap((item) =>
    typeof item.path === "string" &&
    !NodePath.isAbsolute(item.path) &&
    samePlace(specTarget(item.path, NodePath.dirname(claim.path), context.home), want.canonical)
      ? [findingAt("note", claim, `agy does not load the entry ${item.path}; it loads only an absolute path`)]
      : [],
  );
  if (loaded.some((item) => "include_only" in item || "exclude" in item) || "exclude" in value) {
    const text = `a filter (include_only or exclude) hides skills of ${want.canonical} from agy`;
    planned.push(findingAt("problem", claim, text));
  }
  if (loaded.length === 0) {
    const why = `add the entry ${want.canonical}`;
    const content = jsonTextLike({ ...value, entries: [...entries, added] }, text);
    const change: FileWrite = { kind: "write", path: claim.path, before: text, content, why };
    planned.push(fix(claim, { op: "file", change }, why));
  }
  return planned;
};

/** What the claim needs. A read error is a conflict, so a check never throws for one. */
export const judge = (claim: Claim, context: Context): ReadonlyArray<Planned> => {
  const { want } = claim;
  try {
    switch (want.is) {
      case "reach":
      case "shadow":
      case "stray":
        return judgeEntry(claim, want, context);
      case "import":
        return judgeImport(claim, want, context);
      case "listed":
        return judgeListed(claim, want, context);
    }
  } catch (cause) {
    return [findingAt("conflict", claim, `cannot read it: ${errorText(cause)}`)];
  }
};
