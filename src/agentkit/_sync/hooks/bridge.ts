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

/** The release binary of this checkout. */
export const findRunnerBinarySource = (moduleDir = import.meta.dirname): BinarySourceLookup => {
  const checkout = NodePath.join(
    moduleDir,
    "..", "..", "..", "..",
    "hooks-rs",
    "target",
    "release",
    RUNNER_BINARY_NAME,
  );
  return (
    inspectBinaryCandidate(checkout) ?? {
      ok: false,
      path: checkout,
      reason: `${RUNNER_BINARY_NAME} binary is missing; build hooks-rs first`,
    }
  );
};

export const resolveRunnerBinaryLookup = (): BinarySourceLookup => {
  const envOverride = process.env.AGENTKIT_HOOKS_RUNNER_BIN?.trim();
  if (!envOverride) return findRunnerBinarySource();
  return (
    inspectBinaryCandidate(envOverride) ?? { ok: false, path: envOverride, reason: "missing file" }
  );
};

export const resolveRunnerBinary = (): string => {
  const found = resolveRunnerBinaryLookup();
  if (!found.ok) throw new Error(`${found.path}: ${found.reason}`);
  return found.path;
};
