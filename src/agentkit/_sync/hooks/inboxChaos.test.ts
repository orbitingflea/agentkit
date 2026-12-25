import { afterAll, describe, expect, it } from "vitest";

import { resolveRunnerBinary } from "./bridge.ts";
import { postInbox } from "./tests/inbox.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeCrypto = process.getBuiltinModule("node:crypto");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const RUNNER_BIN = resolveRunnerBinary();
const SESSION = "chaos-session";

const sessionFolderName = (sessionId: string): string =>
  `s-${NodeCrypto.createHash("sha256").update(`s\0${sessionId}`, "utf8").digest("hex")}`;

const tempFolders: Array<string> = [];
afterAll(() => {
  for (const folder of tempFolders.splice(0)) NodeFS.rmSync(folder, { recursive: true, force: true });
});

type Fault = "kill" | "pipe" | null;

interface Answer {
  readonly hookSpecificOutput?: { readonly additionalContext: string };
  readonly reason?: string;
}

/**
 * A stand-in for Claude Code that runs the real hook runner under faults: runners killed at any moment, answer
 * pipes that it closed, and answers that it drops without a trace. It writes its transcript as Claude Code 2.1
 * does. Without faults, it then takes a few turns to get what is left.
 */
const runSession = async (seed: number, turns: number) => {
  let state = seed;
  const random = (): number => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296;
  };
  const root = NodeFS.realpathSync(NodeFS.mkdtempSync("/tmp/agentkit-inbox-chaos-"));
  tempFolders.push(root);
  const home = NodePath.join(root, "home");
  const cwd = NodePath.join(root, "work");
  NodeFS.mkdirSync(home);
  NodeFS.mkdirSync(cwd);
  const transcript = NodePath.join(root, "session.jsonl");
  NodeFS.writeFileSync(transcript, "");
  const dir = NodePath.join(home, ".agentkit", "state", "inbox", sessionFolderName(SESSION));
  const record = (value: object) => NodeFS.appendFileSync(transcript, `${JSON.stringify(value)}\n`);
  const posted: Array<{ readonly text: string; readonly path: string }> = [];
  const missing: Array<string> = [];
  const counts = { killed: 0, closed: 0, dropped: 0, taken: 0 };
  let turn = 0;

  const post = (overdue: boolean): void => {
    const text = `m${posted.length} <&> "q"${random() < 0.2 ? "\n" : ""}`;
    posted.push({ text, path: postInbox(SESSION, text, home, ...(overdue ? ["--deadline-seconds", "0"] : [])) });
  };

  /** One hook call. The agent has the answer only of a runner that ended well and whose pipe it kept open. */
  const hook = (nativeEvent: string, extra: object, fault: Fault) =>
    new Promise<string | null>((resolve) => {
      const child = NodeChildProcess.spawn(RUNNER_BIN, ["--home", home, "run", "claude", nativeEvent], {
        stdio: ["pipe", "pipe", "ignore"],
        env: { PATH: process.env.PATH ?? "", HOME: "/nonexistent" },
      });
      let stdout = "";
      child.stdout.on("data", (chunk: Buffer) => {
        stdout += chunk.toString();
      });
      child.stdout.on("error", () => undefined);
      child.stdin.on("error", () => undefined);
      child.on("close", (status) => resolve(status === 0 && fault !== "pipe" ? stdout : null));
      const payload = JSON.stringify({
        session_id: SESSION,
        transcript_path: transcript,
        cwd,
        prompt_id: `prompt-${turn}`,
        hook_event_name: nativeEvent,
        tool_name: "Bash",
        tool_input: { command: "true" },
        ...extra,
      });
      if (fault === "kill") {
        counts.killed += 1;
        setTimeout(() => child.kill("SIGKILL"), 1 + random() * 12);
      }
      if (fault === "pipe") {
        counts.closed += 1;
        // Close the read end before sending stdin so fast native runs observe genuine EPIPE.
        child.stdout.once("close", () => child.stdin.end(payload));
        child.stdout.destroy();
      } else {
        child.stdin.end(payload);
      }
    });

  const take = (answer: string | null, faults: boolean): Answer | null => {
    if (answer === null || answer === "") return null;
    if (faults && random() < 0.15) {
      counts.dropped += 1;
      return null;
    }
    counts.taken += 1;
    return JSON.parse(answer);
  };
  const askModel = () => record({ type: "api-request", querySource: "sdk", timestamp: new Date().toISOString() });
  const recordContext = (answer: Answer | null, hookEvent: string) => {
    const text = answer?.hookSpecificOutput?.additionalContext;
    if (text !== undefined) {
      record({
        type: "attachment",
        attachment: { type: "hook_additional_context", hookEvent, content: ["of another hook", text] },
      });
    }
  };
  /** A message that is gone from its posted path must be in the transcript. */
  const checkPostedPaths = () => {
    const written = NodeFS.readFileSync(transcript, "utf8");
    for (const message of posted) {
      const inTranscript = written.includes(JSON.stringify(message.text.trim()).slice(1, -1));
      if (!NodeFS.existsSync(message.path) && !inTranscript) missing.push(message.text);
    }
  };

  const runTurn = async (faults: boolean) => {
    turn += 1;
    const fault = (): Fault => {
      const roll = faults ? random() : 1;
      return roll < 0.2 ? "kill" : roll < 0.3 ? "pipe" : null;
    };
    const atPrompt = take(await hook("UserPromptSubmit", { prompt: "go" }, fault()), faults);
    record({ type: "user", message: { role: "user", content: "go" } });
    recordContext(atPrompt, "UserPromptSubmit");
    askModel();
    const steps = 1 + Math.floor(random() * 3);
    for (let step = 0; step < steps; step += 1) {
      if (faults && random() < 0.6) post(random() < 0.3);
      // The assistant records of a reply reach the file late, as in Claude Code.
      record({ type: "assistant", message: { id: `msg-${turn}-${step}`, content: [{ type: "tool_use" }] } });
      const tools = Array.from({ length: 1 + Math.floor(random() * 4) }, async () => {
        await hook("PreToolUse", {}, fault());
        if (faults && random() < 0.3) post(false);
        recordContext(take(await hook("PostToolUse", {}, fault()), faults), "PostToolUse");
      });
      await Promise.all(tools);
      checkPostedPaths();
      askModel();
    }
    for (let stops = 0; ; stops += 1) {
      record({ type: "assistant", message: { id: `msg-${turn}-end-${stops}`, content: [{ type: "text", text: "done" }] } });
      const stop = take(await hook("Stop", { stop_hook_active: stops > 0, last_assistant_message: "done" }, fault()), faults);
      if (stop?.reason === undefined) break;
      expect(stops).toBeLessThan(5);
      record({ type: "user", isMeta: true, message: { role: "user", content: `Stop hook feedback:\n${stop.reason}` } });
      record({
        type: "attachment",
        attachment: {
          type: "hook_blocking_error",
          hookEvent: "Stop",
          blockingError: { blockingError: stop.reason },
        },
      });
      askModel();
    }
    checkPostedPaths();
  };

  for (let index = 0; index < turns; index += 1) await runTurn(true);
  const unsettled = () =>
    NodeFS.existsSync(dir) && NodeFS.readdirSync(dir).some((name) => !name.startsWith("delivered-"));
  for (let calm = 0; calm < 4 && unsettled(); calm += 1) await runTurn(false);

  const contexts = NodeFS.readFileSync(transcript, "utf8")
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => JSON.parse(line))
    .flatMap((entry): ReadonlyArray<string> => {
      if (entry.type !== "attachment") return [];
      const { content, blockingError } = entry.attachment;
      return [blockingError === undefined ? content.at(-1) : blockingError.blockingError];
    });
  // Each text starts with a number of its own.
  const timesTaken = ({ text }: { readonly text: string }): number => {
    const tag = text.slice(0, text.indexOf(" ") + 1);
    return contexts.reduce((total, context) => total + (context.includes(text) ? context.split(tag).length - 1 : 0), 0);
  };
  // The runner gives up on a message after 3 failed deliveries, and logs that.
  const ledger = NodePath.join(dir, "ledger.json");
  const failures: Record<string, number> = NodeFS.existsSync(ledger)
    ? JSON.parse(NodeFS.readFileSync(ledger, "utf8")).failures
    : {};
  const gaveUp = Object.keys(failures).filter((name) => failures[name] === 3);
  const errorLog = NodePath.join(home, ".agentkit", "state", "errors.jsonl");
  const problems = (NodeFS.existsSync(errorLog) ? NodeFS.readFileSync(errorLog, "utf8") : "")
    .split("\n")
    .filter((line) => line !== "")
    .map((line): string => JSON.parse(line).problem);
  return {
    posted: posted.length,
    counts,
    lost: posted
      .filter((message) => timesTaken(message) === 0 && !gaveUp.includes(NodePath.basename(message.path)))
      .map((message) => message.text),
    twice: posted.filter((message) => timesTaken(message) > 1).map((message) => message.text),
    missing,
    left: unsettled()
      ? NodeFS.readdirSync(dir).filter(
          (name) => !name.startsWith("delivered-") && !gaveUp.includes(name) && !(gaveUp.length > 0 && name === "ledger.json"),
        )
      : [],
    unlogged: gaveUp.filter((name) => !problems.some((problem) => problem.includes("undelivered") && problem.includes(name))),
    otherProblems: problems.filter((problem) => !/did not take (\d+ inbox message|.*\.msg in 3 tries)/.test(problem)),
  };
};

describe("the session inbox of an agent whose hook calls fail in every way", () => {
  it.each([1, 2, 3])("gives the agent each message once or logs it as undelivered (seed %i)", async (seed) => {
    const result = await runSession(seed, 6);

    expect(result.posted).toBeGreaterThan(5);
    expect(result.counts.killed + result.counts.closed + result.counts.dropped).toBeGreaterThan(5);
    expect(result).toMatchObject({ lost: [], twice: [], missing: [], left: [], unlogged: [], otherProblems: [] });
  }, 120_000);
});
