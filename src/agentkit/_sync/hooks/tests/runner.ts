import type { Agent } from "../../abstract/hooks.ts";
import { resolveRunnerBinary } from "../bridge.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");

const hookArgs = (agent: Agent, nativeEvent: string, home: string): ReadonlyArray<string> => [
  "--home",
  home,
  "run",
  agent,
  nativeEvent,
];

/** Gives one native hook call to the runner binary and returns the answer it prints. */
export const runHooks = (
  agent: Agent,
  nativeEvent: string,
  stdinText: string,
  home: string,
): Promise<string> =>
  new Promise((resolve, reject) => {
    const child = NodeChildProcess.spawn(
      resolveRunnerBinary(),
      hookArgs(agent, nativeEvent, home),
      { stdio: ["pipe", "pipe", "ignore"] },
    );
    const chunks: Array<Buffer> = [];
    child.stdout.on("data", (chunk: Buffer) => chunks.push(chunk));
    child.stdin.on("error", () => undefined);
    child.on("error", reject);
    child.on("close", (code) =>
      code === 0
        ? resolve(Buffer.concat(chunks).toString("utf8"))
        : reject(new Error(`the hook runner exited ${code}`)),
    );
    child.stdin.end(stdinText, "utf8");
  });

/** Like `runHooks`, for a test that a call returns at all: kills the runner after 10 seconds. */
export const runHooksWithin10Seconds = (
  agent: Agent,
  nativeEvent: string,
  stdinText: string,
  home: string,
) => {
  const { status, stdout } = NodeChildProcess.spawnSync(
    resolveRunnerBinary(),
    hookArgs(agent, nativeEvent, home),
    { input: stdinText, encoding: "utf8", timeout: 10_000, killSignal: "SIGKILL" },
  );
  return { status, stdout };
};
