import type {
  Agent,
  InboxTargetInput,
  PostInboxOptions,
  ResumeOptions,
  ResumeResult,
  ResumeTarget,
} from "../abstract/hooks.ts";
import { errorText, isObject, runnerPaths } from "./shapes.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

export const RUNNER_BINARY_NAME = "agentkit-hooks-runner";

const AGY_NEUTRAL_PRETOOL = '{"decision":"allow"}';

const neutralOutput = (agent: Agent, nativeEvent: string): string =>
  agent === "agy" ? (nativeEvent === "PreToolUse" ? AGY_NEUTRAL_PRETOOL : "{}") : "";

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

const encodeOptNum = (value: number | undefined): number | string | undefined =>
  value === undefined ? undefined : Number.isFinite(value) ? value : String(value);

const encodePostOptions = (options: PostInboxOptions | undefined) =>
  options === undefined
    ? undefined
    : {
        deadlineAtMs: options.deadlineAtMs === null ? null : encodeOptNum(options.deadlineAtMs),
        deadlineAfterMs: encodeOptNum(options.deadlineAfterMs),
        wakeAfterSeconds: encodeOptNum(options.wakeAfterSeconds),
        idempotencyKey: options.idempotencyKey,
        lockWaitMs: encodeOptNum(options.lockWaitMs),
      };

const encodeResumeOptions = (options: ResumeOptions | undefined) =>
  options === undefined
    ? undefined
    : {
        idleOnly: options.idleOnly,
        silent: options.silent,
        timeoutSeconds: encodeOptNum(options.timeoutSeconds),
      };

const extractRunnerError = (
  stdout: string,
  stderr: string,
  status: number | null,
  signal: NodeJS.Signals | null,
): string => {
  const raw = stdout.trim() || stderr.trim();
  if (raw.startsWith("error: ")) return raw.slice("error: ".length);
  if (raw.startsWith("refused: ")) return raw.slice("refused: ".length);
  return raw || `${RUNNER_BINARY_NAME} exited ${status ?? signal}`;
};

const stripSingleTrailingNewline = (text: string): string =>
  text.endsWith("\n") ? text.slice(0, -1) : text;

const resolvedHomeArg = (homeFolder: string | undefined): string => {
  if (homeFolder !== undefined && homeFolder.includes("\0")) {
    throw new Error("home folder contains a NUL byte");
  }
  const home = runnerPaths(homeFolder).home;
  if (home.includes("\0")) throw new Error("home folder contains a NUL byte");
  return home;
};

export const runHooks = (
  agent: Agent,
  nativeEvent: string,
  stdinText: string,
  homeFolder?: string,
): Promise<string> => {
  if (
    agent.includes("\0") ||
    nativeEvent.includes("\0") ||
    (homeFolder !== undefined && homeFolder.includes("\0"))
  ) {
    return Promise.resolve(neutralOutput(agent, nativeEvent));
  }
  let home: string;
  let bin: string;
  try {
    home = resolvedHomeArg(homeFolder);
    bin = resolveRunnerBinary();
  } catch {
    return Promise.resolve(neutralOutput(agent, nativeEvent));
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = (output: string): void => {
      if (settled) return;
      settled = true;
      resolve(output);
    };
    let child: ReturnType<typeof NodeChildProcess.spawn>;
    try {
      child = NodeChildProcess.spawn(
        bin,
        ["--home", home, "run", "--skip-parent", agent, nativeEvent],
        {
          stdio: ["pipe", "pipe", "ignore"],
        },
      );
    } catch {
      finish(neutralOutput(agent, nativeEvent));
      return;
    }
    const chunks: Array<Buffer> = [];
    child.stdout?.on("data", (chunk: Buffer) => chunks.push(chunk));
    child.stdin?.on("error", () => undefined);
    child.on("error", () => finish(neutralOutput(agent, nativeEvent)));
    child.on("close", (code) => {
      finish(code === 0 ? Buffer.concat(chunks).toString("utf8") : neutralOutput(agent, nativeEvent));
    });
    child.stdin?.end(stdinText, "utf8");
  });
};

export const postInbox = (
  target: InboxTargetInput,
  text: string,
  homeFolder?: string,
  options?: PostInboxOptions,
): string => {
  const home = resolvedHomeArg(homeFolder);
  const bin = resolveRunnerBinary();
  const payload = JSON.stringify({ target, text, options: encodePostOptions(options) });
  const res = NodeChildProcess.spawnSync(
    bin,
    ["--home", home, "inbox", "post", "--stdin-json"],
    {
      input: payload,
      encoding: "utf8",
      maxBuffer: Number.POSITIVE_INFINITY,
      stdio: ["pipe", "pipe", "pipe"],
    },
  );
  if (res.error !== undefined) {
    const isEpipe = isObject(res.error) && res.error.code === "EPIPE";
    if (!(isEpipe && res.status !== null && res.status !== 0 && res.stdout.trim() !== "")) {
      throw res.error;
    }
  }
  if (res.status !== 0) {
    throw new Error(extractRunnerError(res.stdout, res.stderr, res.status, res.signal));
  }
  return stripSingleTrailingNewline(res.stdout);
};

export const drainInbox = (
  target: InboxTargetInput,
  homeFolder?: string,
): ReadonlyArray<string> => {
  const home = resolvedHomeArg(homeFolder);
  const bin = resolveRunnerBinary();
  const payload = Buffer.from(JSON.stringify({ target }), "utf8");
  const res = NodeChildProcess.spawnSync(
    bin,
    ["--home", home, "inbox", "drain", "--raw-framed", "--stdin-json"],
    {
      input: payload,
      encoding: "buffer",
      maxBuffer: Number.POSITIVE_INFINITY,
      stdio: ["pipe", "pipe", "pipe"],
    },
  );
  if (res.error !== undefined) {
    const isEpipe = isObject(res.error) && res.error.code === "EPIPE";
    if (!(isEpipe && res.status !== null && res.status !== 0 && res.stdout.length > 0)) {
      throw res.error;
    }
  }
  if (res.status !== 0) {
    throw new Error(
      extractRunnerError(
        res.stdout.toString("utf8"),
        res.stderr.toString("utf8"),
        res.status,
        res.signal,
      ),
    );
  }
  const buf = res.stdout;
  const messages: Array<string> = [];
  let offset = 0;
  while (offset < buf.length) {
    if (offset + 4 > buf.length) {
      throw new Error("truncated inbox drain frame header");
    }
    const len = buf.readUInt32LE(offset);
    offset += 4;
    if (offset + len > buf.length) {
      throw new Error("truncated inbox drain frame payload");
    }
    messages.push(buf.toString("utf8", offset, offset + len));
    offset += len;
  }
  return messages;
};

const isResumeResult = (value: unknown): value is ResumeResult =>
  isObject(value) &&
  (value.status === "resumed" ||
    value.status === "skipped" ||
    value.status === "refused" ||
    value.status === "failed");

export const resumeSession = (
  target: ResumeTarget,
  text: string,
  options?: ResumeOptions,
): Promise<ResumeResult> => {
  let home: string;
  let bin: string;
  let payload: string;
  try {
    home = resolvedHomeArg(options?.homeFolder);
    bin = resolveRunnerBinary();
    payload = JSON.stringify({ target, text, options: encodeResumeOptions(options) });
  } catch (cause) {
    return Promise.resolve({ status: "refused", reason: errorText(cause) });
  }
  const args: Array<string> = ["--home", home, "resume", "--json", "--stdin-json"];

  return new Promise((resolve) => {
    let settled = false;
    const finish = (result: ResumeResult): void => {
      if (settled) return;
      settled = true;
      resolve(result);
    };
    let child: ReturnType<typeof NodeChildProcess.spawn>;
    try {
      child = NodeChildProcess.spawn(bin, args, { stdio: ["pipe", "pipe", "pipe"] });
    } catch (cause) {
      finish({ status: "refused", reason: `could not start ${RUNNER_BINARY_NAME}: ${errorText(cause)}` });
      return;
    }
    const stdoutChunks: Array<Buffer> = [];
    const stderrChunks: Array<Buffer> = [];
    child.stdout?.on("data", (chunk: Buffer) => stdoutChunks.push(chunk));
    child.stderr?.on("data", (chunk: Buffer) => stderrChunks.push(chunk));
    child.stdin?.on("error", () => undefined);
    child.on("error", (cause) =>
      finish({ status: "refused", reason: `could not start ${RUNNER_BINARY_NAME}: ${errorText(cause)}` }),
    );
    child.on("close", (code, signal) => {
      const stdout = Buffer.concat(stdoutChunks).toString("utf8");
      const stderr = Buffer.concat(stderrChunks).toString("utf8");
      try {
        const parsed: unknown = JSON.parse(stdout.trim());
        if (isResumeResult(parsed)) {
          finish(parsed);
          return;
        }
      } catch {
        // Fall through to structured refusal below.
      }
      finish({ status: "refused", reason: extractRunnerError(stdout, stderr, code, signal) });
    });
    child.stdin?.end(payload, "utf8");
  });
};
