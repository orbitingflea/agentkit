import type { Agent, HookRule } from "../abstract/hooks.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodeOS = process.getBuiltinModule("node:os");
const NodePath = process.getBuiltinModule("node:path");

export type JsonObject = Record<string, unknown>;

export const isObject = (value: unknown): value is JsonObject =>
  typeof value === "object" && value !== null && !Array.isArray(value);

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

export const readBytesIfPresent = (path: string): Buffer | null => {
  try {
    return NodeFS.readFileSync(path);
  } catch (cause) {
    if (isMissingFile(cause)) return null;
    throw cause;
  }
};

/** Writes a temporary file beside `path`; `place` then puts it there, by default over what stands there. */
export const writeFileAtomic = (
  path: string,
  content: string | Uint8Array,
  mode?: number,
  place: (temporary: string, path: string) => void = NodeFS.renameSync,
): void => {
  const folder = NodePath.dirname(path);
  NodeFS.mkdirSync(folder, { recursive: true });
  const NodeCrypto = process.getBuiltinModule("node:crypto");
  const temporary = NodePath.join(
    folder,
    `.${NodePath.basename(path)}.${process.pid}.${NodeCrypto.randomUUID()}.tmp`,
  );
  try {
    NodeFS.writeFileSync(
      temporary,
      content,
      mode === undefined ? { flag: "wx" } : { flag: "wx", mode },
    );
    if (mode !== undefined) NodeFS.chmodSync(temporary, mode);
    place(temporary, path);
  } catch (cause) {
    try {
      NodeFS.unlinkSync(temporary);
    } catch {
      // Best-effort cleanup of our temporary file.
    }
    throw cause;
  }
};

export const AGENTS: ReadonlyArray<Agent> = ["claude", "codex", "agy"];

interface RunnerPaths {
  readonly home: string;
  readonly hooksDir: string;
  readonly stateDir: string;
}

export const MAX_HOOK_TIMEOUT_SECONDS = 590;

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

export const onWindows = (): boolean => process.platform === "win32";

const userHomeFolder = (): string => (!onWindows() && process.env.HOME) || NodeOS.homedir();

const expandHome = (raw: string): string => {
  if (raw === "~") return userHomeFolder();
  if (raw.startsWith("~/")) return `${userHomeFolder()}/${raw.slice(2)}`;
  return raw;
};

export const runnerPaths = (homeFolder?: string): RunnerPaths => {
  // An empty value counts as not given, so that no path is taken relative to the working folder.
  const raw = homeFolder ? expandHome(homeFolder) : userHomeFolder();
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
  writeFileAtomic(file, content, 0o600);
};

const stateFolderExists = (paths: RunnerPaths, folder: string): boolean => {
  for (const at of stateFolderChain(paths, folder)) {
    const stat = NodeFS.lstatSync(at, { throwIfNoEntry: false });
    if (stat === undefined) return false;
    if (!stat.isDirectory()) throw new Error(`${at} is ${stat.isSymbolicLink() ? "a link" : "not a folder"}`);
  }
  return true;
};

export const readStateFile = (paths: RunnerPaths, file: string): string | null => {
  if (!stateFolderExists(paths, NodePath.dirname(file))) return null;
  const stat = NodeFS.lstatSync(file, { throwIfNoEntry: false });
  if (stat === undefined) return null;
  if (stat.isSymbolicLink()) throw new Error(`${file} is a link`);
  if (!stat.isFile()) throw new Error(`${file} is not a regular file`);
  const { O_NOFOLLOW = 0, O_NONBLOCK = 0, O_RDONLY } = NodeFS.constants;
  let fd: number;
  try {
    // Without O_NONBLOCK, the open of a FIFO waits until another process opens its other end.
    fd = NodeFS.openSync(file, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  } catch (cause) {
    if (isMissingFile(cause)) return null;
    throw cause;
  }
  try {
    if (!NodeFS.fstatSync(fd).isFile()) throw new Error(`${file} is not a regular file`);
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
