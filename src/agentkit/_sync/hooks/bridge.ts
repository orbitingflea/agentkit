import { errorText } from "./shapes.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

export const RUNNER_BINARY_NAME = "agentkit-hooks-runner";

export type BinarySourceLookup =
  | { readonly ok: true; readonly path: string }
  | { readonly ok: false; readonly path: string; readonly reason: string };

const inspectBinaryCandidate = (candidate: string): BinarySourceLookup | null => {
  let entry: ReturnType<typeof NodeFS.lstatSync>;
  try {
    entry = NodeFS.lstatSync(candidate, { throwIfNoEntry: false });
  } catch (cause) {
    return { ok: false, path: candidate, reason: errorText(cause) };
  }
  if (entry === undefined) return null;
  let target: ReturnType<typeof NodeFS.statSync>;
  try {
    target = entry.isSymbolicLink()
      ? NodeFS.statSync(candidate, { throwIfNoEntry: false })
      : entry;
  } catch (cause) {
    return { ok: false, path: candidate, reason: errorText(cause) };
  }
  if (target === undefined) return { ok: false, path: candidate, reason: "a link to nothing" };
  if (!target.isFile()) return { ok: false, path: candidate, reason: "not a regular file" };
  return { ok: true, path: candidate };
};

/** Resolves a sibling binary when present, else the checkout release binary. */
export const findRunnerBinarySource = (moduleDir = import.meta.dirname): BinarySourceLookup => {
  const sibling = NodePath.join(moduleDir, RUNNER_BINARY_NAME);
  const siblingFound = inspectBinaryCandidate(sibling);
  if (siblingFound !== null) return siblingFound;

  const checkout = NodePath.join(
    moduleDir,
    "..", "..", "..", "..",
    "hooks-rs",
    "target",
    "release",
    RUNNER_BINARY_NAME,
  );
  const checkoutFound = inspectBinaryCandidate(checkout);
  if (checkoutFound !== null) return checkoutFound;
  return {
    ok: false,
    path: checkout,
    reason: `${RUNNER_BINARY_NAME} binary is missing; build hooks-rs first`,
  };
};

export const resolveRunnerBinaryLookup = (moduleDir = import.meta.dirname): BinarySourceLookup => {
  const envOverride = process.env.AGENTKIT_HOOKS_RUNNER_BIN?.trim();
  if (envOverride) {
    const checked = inspectBinaryCandidate(envOverride);
    if (checked !== null && checked.ok) return checked;
    return {
      ok: false,
      path: envOverride,
      reason: checked === null ? "missing file" : checked.reason,
    };
  }
  return findRunnerBinarySource(moduleDir);
};

export const resolveRunnerBinary = (moduleDir = import.meta.dirname): string => {
  const found = resolveRunnerBinaryLookup(moduleDir);
  if (found.ok) return found.path;
  const err = new Error(`${found.path}: ${found.reason}`) as Error & { path?: string };
  err.path = found.path;
  throw err;
};

/** Reads a regular binary file without blocking on a FIFO. */
export const readBinaryFileSafe = (path: string): Buffer => {
  const checked = inspectBinaryCandidate(path);
  if (checked === null) throw new Error(`${path}: missing file`);
  if (!checked.ok) throw new Error(`${checked.path}: ${checked.reason}`);
  const { O_NONBLOCK, O_RDONLY } = NodeFS.constants;
  const fd = NodeFS.openSync(path, O_RDONLY | O_NONBLOCK);
  try {
    if (!NodeFS.fstatSync(fd).isFile()) {
      throw new Error(`${path}: not a regular file`);
    }
    return NodeFS.readFileSync(fd);
  } finally {
    NodeFS.closeSync(fd);
  }
};
