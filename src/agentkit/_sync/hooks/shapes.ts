import type { Stats } from "node:fs";

import type { Agent, HookRule } from "../abstract/hooks.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodeOS = process.getBuiltinModule("node:os");
const NodePath = process.getBuiltinModule("node:path");

export type JsonObject = Record<string, unknown>;

export const isObject = (value: unknown): value is JsonObject =>
  typeof value === "object" && value !== null && !Array.isArray(value);

export const stringOr = <T>(value: unknown, fallback: T): string | T =>
  typeof value === "string" ? value : fallback;

export const errorText = (cause: unknown): string =>
  cause instanceof Error ? cause.message : String(cause);

const isCode = (cause: unknown, code: string): boolean => isObject(cause) && cause.code === code;

export const isMissingFile = (cause: unknown): boolean =>
  isObject(cause) && (cause.code === "ENOENT" || cause.code === "ENOTDIR");

export const isFile = (path: string): boolean => {
  try {
    return NodeFS.statSync(path).isFile();
  } catch {
    return false;
  }
};

export const readTextIfPresent = (path: string): string | null => {
  try {
    return NodeFS.readFileSync(path, "utf8");
  } catch (cause) {
    if (isMissingFile(cause)) return null;
    throw cause;
  }
};

export const readBytesIfPresent = (path: string): Buffer | null => {
  try {
    return NodeFS.readFileSync(path);
  } catch (cause) {
    if (isMissingFile(cause)) return null;
    throw cause;
  }
};

export const writeFileAtomic = (
  path: string,
  content: string | Uint8Array,
  mode?: number,
): void => {
  const folder = NodePath.dirname(path);
  NodeFS.mkdirSync(folder, { recursive: true });
  const NodeCrypto = process.getBuiltinModule("node:crypto");
  const temporary = NodePath.join(
    folder,
    `.${NodePath.basename(path)}.${process.pid}.${NodeCrypto.randomUUID()}.tmp`,
  );
  let written = false;
  try {
    NodeFS.writeFileSync(
      temporary,
      content,
      mode === undefined ? { flag: "wx" } : { flag: "wx", mode },
    );
    written = true;
    if (mode !== undefined) NodeFS.chmodSync(temporary, mode);
    NodeFS.renameSync(temporary, path);
  } catch (cause) {
    if (written || !isCode(cause, "EEXIST")) {
      try {
        NodeFS.unlinkSync(temporary);
      } catch {
        // Best-effort cleanup of our temporary file.
      }
    }
    throw cause;
  }
};

export const AGENTS: ReadonlyArray<Agent> = ["claude", "codex", "agy"];

export interface RunnerPaths {
  readonly home: string;
  readonly hooksDir: string;
  readonly stateDir: string;
}

export const MAX_HOOK_TIMEOUT_SECONDS = 590;
export const MAX_SESSION_ID_BYTES = 120;

/** ENOENT only: ENOTDIR, a path through a file, is an error that the caller reports. */
export const isNoEntry = (cause: unknown): boolean => isCode(cause, "ENOENT");

// realpathSync without .native takes a `..` out of a link's text before it follows the link, and so can name
// another place than the one that the kernel reaches.
export const realPath = (path: string): string => NodeFS.realpathSync.native(path);

export const realPathOrNull = (path: string): string | null => {
  try {
    return realPath(path);
  } catch {
    return null;
  }
};

const expandHome = (raw: string): string => {
  if (raw === "~") return process.env.HOME || NodeOS.homedir();
  if (raw.startsWith("~/")) return `${process.env.HOME || NodeOS.homedir()}/${raw.slice(2)}`;
  return raw;
};

export const runnerPaths = (homeFolder?: string): RunnerPaths => {
  // An empty value counts as not given, so that no path is taken relative to the working folder.
  const raw = homeFolder ? expandHome(homeFolder) : process.env.HOME || NodeOS.homedir();
  const home = realPath(raw);
  return {
    home,
    hooksDir: NodePath.join(home, ".agentkit", "hooks"),
    stateDir: NodePath.join(home, ".agentkit", "state"),
  };
};

/**
 * Where a write to path lands: the real path of its folder and its own name, through a last link too when
 * `throughLast`. A missing folder keeps its name below the real path of the nearest one above. A link to
 * nothing on the way is an error, since nothing can be made through it.
 */
export const physicalPath = (path: string, throughLast: boolean): string => {
  if (throughLast) {
    try {
      return realPath(path);
    } catch (cause) {
      if (!isNoEntry(cause)) throw cause;
    }
    if (NodeFS.lstatSync(path, { throwIfNoEntry: false })?.isSymbolicLink() === true) {
      throw new Error(`${path} is a link to nothing`);
    }
  }
  const folder = NodePath.dirname(path);
  return folder === path ? path : NodePath.join(physicalPath(folder, true), NodePath.basename(path));
};

const stateFolderChain = (paths: RunnerPaths, folder: string): ReadonlyArray<string> => {
  const relative = NodePath.relative(paths.stateDir, folder);
  if (relative === ".." || relative.startsWith(`..${NodePath.sep}`) || NodePath.isAbsolute(relative)) {
    throw new Error(`${folder} is not in ${paths.stateDir}`);
  }
  const chain = [paths.stateDir];
  let at = paths.stateDir;
  for (const name of relative.split(NodePath.sep).filter((part) => part !== "")) {
    at = NodePath.join(at, name);
    chain.push(at);
  }
  return chain;
};

/**
 * Makes `folder`, which is the state folder or a folder in it, and leaves each folder from the state folder
 * down to it open only to this user. A link or a file on that path is an error, so a state write never
 * leaves the state folder.
 */
const makeStateFolder = (paths: RunnerPaths, folder: string): void => {
  const chain = stateFolderChain(paths, folder);
  NodeFS.mkdirSync(NodePath.dirname(paths.stateDir), { recursive: true });
  const uid = process.getuid?.();
  for (const at of chain) {
    try {
      NodeFS.mkdirSync(at, { mode: 0o700 });
    } catch (cause) {
      if (!isCode(cause, "EEXIST")) throw cause;
    }
    const stat = NodeFS.lstatSync(at);
    if (!stat.isDirectory()) throw new Error(`${at} is not a folder`);
    if (stat.uid === uid && (stat.mode & 0o077) !== 0) NodeFS.chmodSync(at, 0o700);
  }
};

/** Writes a file in the state folder through a new temporary file. The file is open only to this user. */
export const writeStateFile = (paths: RunnerPaths, file: string, content: string): void => {
  makeStateFolder(paths, NodePath.dirname(file));
  const temporary = `${file}.${process.pid}.tmp`;
  NodeFS.rmSync(temporary, { force: true });
  NodeFS.writeFileSync(temporary, content, { mode: 0o600, flag: "wx" });
  NodeFS.renameSync(temporary, file);
};

const stateFolderExists = (paths: RunnerPaths, folder: string): boolean => {
  for (const at of stateFolderChain(paths, folder)) {
    const stat = NodeFS.lstatSync(at, { throwIfNoEntry: false });
    if (stat === undefined) return false;
    if (!stat.isDirectory()) throw new Error(`${at} is ${stat.isSymbolicLink() ? "a link" : "not a folder"}`);
  }
  return true;
};

const openRegularStateFile = (file: string, flags: number): { readonly fd: number; readonly stat: Stats } => {
  const { O_NOFOLLOW, O_NONBLOCK } = NodeFS.constants;
  // Without O_NONBLOCK, the open of a FIFO waits until another process opens its other end.
  const fd = NodeFS.openSync(file, flags | O_NOFOLLOW | O_NONBLOCK, 0o600);
  try {
    const stat = NodeFS.fstatSync(fd);
    if (!stat.isFile()) throw new Error(`${file} is not a regular file`);
    return { fd, stat };
  } catch (cause) {
    NodeFS.closeSync(fd);
    throw cause;
  }
};

export const readStateFile = (paths: RunnerPaths, file: string): string | null => {
  if (!stateFolderExists(paths, NodePath.dirname(file))) return null;
  let fd: number;
  try {
    fd = openRegularStateFile(file, NodeFS.constants.O_RDONLY).fd;
  } catch (cause) {
    if (isMissingFile(cause)) return null;
    throw cause;
  }
  try {
    return NodeFS.readFileSync(fd, "utf8");
  } finally {
    NodeFS.closeSync(fd);
  }
};

/** One valid `<name>.json` file of a hooks folder. */
export interface LoadedRule {
  readonly name: string;
  /** The hooks folder of the file, where a program without an absolute path is looked up. */
  readonly dir: string;
  /** The project folder of a project hook, and null for a user hook. */
  readonly project: string | null;
  readonly rule: HookRule;
}

export interface RuleConflict {
  readonly path: string;
  readonly text: string;
}

export interface RuleSet {
  readonly rules: ReadonlyArray<LoadedRule>;
  readonly problems: ReadonlyArray<string>;
  readonly conflicts: ReadonlyArray<RuleConflict>;
}
