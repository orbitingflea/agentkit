import type { Stats } from "node:fs";

import type { Agent } from "../abstract/hooks.ts";
import type { Finding, FindingLevel } from "../abstract/sync.ts";
import type { FileChange } from "../hooks/installer.ts";
import { isNoEntry, realPath } from "../hooks/shapes.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

export type Op =
  // Fails when anything stands at path.
  | { readonly op: "link"; readonly path: string; readonly text: string }
  // Fails unless path is still a link that reads before, then replaces it atomically with text.
  | { readonly op: "relink"; readonly path: string; readonly before: string; readonly text: string }
  // Fails unless path is still a link that reads text.
  | { readonly op: "unlink"; readonly path: string; readonly text: string }
  // Fails when anything stands at path.
  | { readonly op: "create"; readonly path: string; readonly content: string }
  // Fails unless path is still a regular file holding before, then removes it.
  | { readonly op: "delete-file"; readonly path: string; readonly before: string }
  // Fails when the file's text is no longer the text the plan read.
  | { readonly op: "file"; readonly change: FileChange & { readonly kind: "write" } }
  // Writes a private state file under home/.agentkit/state/.
  | { readonly op: "state"; readonly home: string; readonly path: string; readonly before: string | null; readonly content: string };

export type Planned =
  | (Finding<"fix"> & { readonly op: Op })
  | Finding<"conflict" | "problem" | "note">;

export const opPath = (op: Op): string => (op.op === "file" ? op.change.path : op.path);

export const AGENT_NAMES: Readonly<Record<Agent, string>> = {
  claude: "Claude Code",
  codex: "Codex",
  agy: "agy",
};

export const findingAt = <L extends FindingLevel>(
  level: L,
  at: Pick<Finding, "kind" | "agent" | "path">,
  text: string,
): Finding<L> => ({
  level,
  kind: at.kind,
  agent: at.agent,
  path: at.path,
  text,
});

/** The entry at path, without following a last link, or null when nothing is there. */
export const lstatOrNull = (path: string): Stats | null => {
  try {
    return NodeFS.lstatSync(path);
  } catch (cause) {
    if (isNoEntry(cause)) return null;
    throw cause;
  }
};

export const realPathOrNull = (path: string): string | null => {
  try {
    return realPath(path);
  } catch {
    return null;
  }
};

/**
 * The absolute path that path names from the working folder, as the kernel follows it. Normalizing takes a
 * `..` back over the link before it, which the kernel follows first, so the normalized path is kept only when
 * it reaches the same place; else the real path. A path that reaches nothing is only made absolute.
 */
export const kernelPath = (path: string): string => {
  const absolute = NodePath.isAbsolute(path) ? path : `${process.cwd()}/${path}`;
  const real = realPathOrNull(absolute);
  if (real === null) return absolute;
  const normal = NodePath.resolve(absolute);
  return realPathOrNull(normal) === real ? normal : real;
};

export const isAtOrInside = (path: string, folder: string): boolean =>
  path === folder || path.startsWith(`${folder}${NodePath.sep}`);

export const describe = (entry: Stats, linkText: string | null): string => {
  if (linkText !== null) return `a link to ${linkText}`;
  if (entry.isDirectory()) return "a folder";
  return entry.isFile() ? "a file" : "a special file";
};

export const linkTextOf = (path: string, entry: Stats): string | null =>
  entry.isSymbolicLink() ? NodeFS.readlinkSync(path) : null;
