import { describe, expect, it } from "vitest";

import {
  AGENTS,
  ALL_EVENTS,
  HOOKS_MODULE,
  type HookStub as Stub,
  addedContext,
  checkpoint,
  contextOutput as context,
  deniedPreTool as denied,
  injected,
  makeAgyConversation as makeAgyConversationWithTemp,
  makeHookSandbox,
  permissionDenied,
  recorded,
  refusalReason,
  useTempFolder,
  userInput,
} from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeSandbox = (stubs: ReadonlyArray<Stub> = []) => makeHookSandbox(tempFolder, stubs);
const makeAgyConversation = (stubs: ReadonlyArray<Stub> = []) =>
  makeAgyConversationWithTemp(tempFolder, stubs);

// Refuses with the folder it runs in, the number of entries there, and the folder's mode bits.
const WHERE_SCRIPT =
  'echo "$(pwd -P)|$(ls -A | wc -l | tr -d " ")|$(stat -c %a . 2>/dev/null || stat -f %Lp .)" >&2; exit 2';

const START_PIPE_HOLDER = `const child = require("node:child_process").spawn("sleep", ["10"], { detached: true, stdio: "inherit" });
require("node:fs").writeFileSync(process.argv[1], String(child.pid));`;
const HOLD_PIPES = `${START_PIPE_HOLDER}\nsetTimeout(() => {}, 10_000);`;
const HOLD_PIPES_AND_BLOCK = `${START_PIPE_HOLDER}\nprocess.stderr.write(process.argv[2]);\nprocess.exit(2);`;

describe("the failure rule", () => {
  const brokenStubs: ReadonlyArray<Stub> = [
    { events: ["PreTool"], exit: 3, stderr: "crashed" },
    { events: ["PreTool"], command: ["/bin/sh", "-c", "sleep 30"], timeoutSeconds: 0.2 },
    { events: ["PreTool"], stdout: "not json" },
    { events: ["PreTool"], command: ["/nonexistent/hook"] },
  ];

  it.each([
    { agent: "claude", payload: recorded.claude.preToolUseShell, neutral: "" },
    { agent: "codex", payload: recorded.codex.preToolUseShell, neutral: "" },
    { agent: "agy", payload: recorded.agy.preToolUseShell, neutral: '{"decision":"allow"}' },
  ] as const)("lets the call through on $agent when every hook fails", async (row) => {
    const sandbox = makeSandbox(brokenStubs);

    expect(await sandbox.call(row.agent, "PreToolUse", row.payload)).toBe(row.neutral);
    expect(sandbox.errors()).toHaveLength(4);
  });

  it("ends a hook at its time limit while a child of it in another session holds its output", async () => {
    const pidFile = NodePath.join(tempFolder("agentkit-hooks-marks-"), "child.pid");
    const conversation = makeAgyConversation([
      {
        events: ["PostCompact"],
        timeoutSeconds: 0.5,
        command: [process.execPath, "-e", HOLD_PIPES, pidFile],
      },
      { events: ["PromptSubmit"], stdout: context("after the time limit") },
    ]);
    await conversation.fire("PreInvocation", recorded.agy.preInvocationSecondCall);
    conversation.append(checkpoint, userInput("next prompt"));

    const start = performance.now();
    const answer = await conversation.fire("PreInvocation", recorded.agy.preInvocationAfterCompaction);
    const seconds = (performance.now() - start) / 1000;

    expect(seconds, "the call ends soon after the time limit").toBeLessThan(3);
    process.kill(Number(NodeFS.readFileSync(pidFile, "utf8")), "SIGKILL");
    expect(answer, "the PromptSubmit hooks still run").toBe(injected("after the time limit"));
    expect(conversation.errors()).toMatchObject([{ problem: "timed out after 0.5 s" }]);
  }, 20_000);

  it("takes the answer of a hook that exits while a child of it in another session holds its output", async () => {
    const pidFile = NodePath.join(tempFolder("agentkit-hooks-marks-"), "child.pid");
    const sandbox = makeSandbox([
      {
        events: ["PreTool"],
        timeoutSeconds: 5,
        command: [process.execPath, "-e", HOLD_PIPES_AND_BLOCK, pidFile, "refused while a child runs"],
      },
    ]);

    const start = performance.now();
    const answer = await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell);
    const seconds = (performance.now() - start) / 1000;
    process.kill(Number(NodeFS.readFileSync(pidFile, "utf8")), "SIGKILL");

    expect(answer).toBe(denied("refused while a child runs"));
    expect(seconds, "the call ends soon after the hook exits, well before its 5 s limit").toBeLessThan(3);
    expect(sandbox.errors(), "nothing is logged as timed out").toEqual([]);
  }, 20_000);

  it("starts a hook in the working folder of the event", async () => {
    const sandbox = makeSandbox([
      { events: ["PreTool"], command: ["/bin/sh", "-c", "pwd >&2; exit 2"] },
    ]);
    const elsewhere = NodePath.join(sandbox.root, "elsewhere");
    NodeFS.mkdirSync(elsewhere);

    expect(
      await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell, elsewhere),
    ).toBe(denied(elsewhere));
  });

  it.each([
    {
      agent: "claude",
      nativeEvent: "PermissionRequest",
      payload: { ...recorded.claude.preToolUseShell, hook_event_name: "PermissionRequest" },
      event: "PermissionRequest",
      refused: permissionDenied("refused"),
    },
    {
      agent: "codex",
      nativeEvent: "PermissionRequest",
      payload: { ...recorded.codex.preToolUseShell, hook_event_name: "PermissionRequest" },
      event: "PermissionRequest",
      refused: permissionDenied("refused"),
    },
    {
      agent: "claude",
      nativeEvent: "PreToolUse",
      payload: recorded.claude.preToolUseShell,
      event: "PreTool",
      refused: denied("refused"),
    },
    {
      agent: "agy",
      nativeEvent: "PreToolUse",
      payload: recorded.agy.preToolUseShell,
      event: "PreTool",
      refused: '{"decision":"deny","reason":"refused"}',
    },
  ] as const)(
    "runs a $event hook on $agent when the working folder of the event is gone",
    async (row) => {
      const sandbox = makeSandbox([{ events: [row.event], exit: 2, stderr: "refused" }]);
      const gone = NodePath.join(sandbox.root, "gone");

      expect(await sandbox.call(row.agent, row.nativeEvent, row.payload, gone)).toBe(row.refused);
      expect(sandbox.errors()).toEqual([]);
      expect(sandbox.received()).toMatchObject([{ event: row.event, cwd: gone }]);
    },
  );

  it.each([
    { name: "is gone", make: (_path: string) => undefined },
    { name: "is a file", make: (path: string) => NodeFS.writeFileSync(path, "") },
    {
      name: "is a link to nothing",
      make: (path: string) => NodeFS.symlinkSync(`${path}-target`, path),
    },
  ])(
    "starts a hook in a new empty folder that it cannot write when the working folder of the event $name",
    async ({ make }) => {
      const sandbox = makeSandbox([
        { events: ["PreTool"], command: ["/bin/sh", "-c", WHERE_SCRIPT] },
      ]);
      const at = NodePath.join(sandbox.root, "not-a-folder");
      make(at);

      // TMPDIR can name a folder inside a repository, so the runner does not use it.
      const tmpdir = process.env.TMPDIR;
      process.env.TMPDIR = sandbox.root;
      let answer: string;
      try {
        answer = await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell, at);
      } finally {
        if (tmpdir === undefined) delete process.env.TMPDIR;
        else process.env.TMPDIR = tmpdir;
      }
      const [folder = "", entries, mode] = refusalReason(answer).split("|");

      expect(NodePath.dirname(folder)).toBe(NodeFS.realpathSync("/tmp"));
      expect(NodePath.basename(folder)).toMatch(/^agentkit-empty-/);
      expect({ entries, mode }).toEqual({ entries: "0", mode: "500" });
      expect(NodeFS.existsSync(folder), "the folder is removed after the run").toBe(false);
      expect(sandbox.errors()).toEqual([]);
    },
  );

  it("fails a hook whose working folder is a link to itself", async () => {
    const sandbox = makeSandbox([{ events: ["PreTool"], exit: 2, stderr: "refused" }]);
    const loop = NodePath.join(sandbox.root, "loop");
    NodeFS.symlinkSync(loop, loop);

    expect(await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell, loop)).toBe(
      "",
    );
    expect(sandbox.errors()).toMatchObject([
      { hook: "stub0", problem: expect.stringContaining("could not start") },
    ]);
  });

  it.each([
    {
      agent: "claude",
      nativeEvent: "PreToolUse",
      payload: (cwd: string): object => ({ ...recorded.claude.preToolUseShell, cwd }),
      refused: denied("refused"),
    },
    {
      agent: "agy",
      nativeEvent: "PreToolUse",
      payload: (cwd: string): object => ({ ...recorded.agy.preToolUseShell, cwd }),
      refused: '{"decision":"deny","reason":"refused"}',
    },
  ] as const)(
    "runs the hooks on $agent when the runner's own working folder was removed",
    ({ agent, nativeEvent, payload, refused }) => {
      const sandbox = makeSandbox([{ events: ["PreTool"], exit: 2, stderr: "refused" }]);
      const removed = NodePath.join(sandbox.root, "removed");
      NodeFS.mkdirSync(removed);
      const stdinText = JSON.stringify(payload(sandbox.cwd));
      const call = [agent, nativeEvent, stdinText, sandbox.home].map((value) => JSON.stringify(value));
      // Node runs code given with -e only in a working folder that exists, so the call is a file.
      const script = NodePath.join(sandbox.root, "call.mjs");
      NodeFS.writeFileSync(
        script,
        `const hooks = await import(${JSON.stringify(HOOKS_MODULE)});
process.stdout.write(JSON.stringify(await hooks.RunHooks(${call.join(", ")})));`,
      );
      const run = NodeChildProcess.spawnSync(
        "/bin/sh",
        ["-c", 'cd "$1" && rmdir "$1" && exec "$2" "$3"', "sh", removed, process.execPath, script],
        { encoding: "utf8", timeout: 10_000, killSignal: "SIGKILL" },
      );

      expect({ status: run.status, stdout: run.stdout }).toEqual({
        status: 0,
        stdout: JSON.stringify(refused),
      });
      expect(sandbox.errors()).toEqual([]);
    },
  );

  it("looks up a relative program next to the hook file, never in the working folder", async () => {
    const sandbox = makeSandbox([
      { events: ["PreTool"], command: ["refuse.sh"] },
      { events: ["PreTool"], command: ["./tools/refuse.sh"] },
      { events: ["PreTool"], command: ["missing/refuse.sh"] },
    ]);
    const script = (folder: string, reason: string) => {
      NodeFS.mkdirSync(folder, { recursive: true });
      NodeFS.writeFileSync(
        NodePath.join(folder, "refuse.sh"),
        `#!/bin/sh\necho ${reason} >&2\nexit 2\n`,
        { mode: 0o755 },
      );
    };
    script(sandbox.hooksDir, "next to the hook file");
    script(NodePath.join(sandbox.hooksDir, "tools"), "below the hook file");
    script(sandbox.cwd, "the working folder");
    script(NodePath.join(sandbox.cwd, "tools"), "the working folder");
    script(NodePath.join(sandbox.cwd, "missing"), "the working folder");

    expect(await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell)).toBe(
      denied("next to the hook file\n\nbelow the hook file"),
    );
    expect(sandbox.errors()).toMatchObject([
      { hook: "stub2", problem: expect.stringContaining("could not start") },
    ]);
  });

  it.each(
    AGENTS.flatMap((agent) =>
      ["PreToolUse", "Stop", "Sometimes"].map((nativeEvent) => ({ agent, nativeEvent })),
    ),
  )(
    "answers $agent $nativeEvent neutrally for input that is not a JSON object",
    async ({ agent, nativeEvent }) => {
      const sandbox = makeSandbox([{ events: ALL_EVENTS, exit: 2, stderr: "refused" }]);
      const agyNeutral = nativeEvent === "PreToolUse" ? '{"decision":"allow"}' : "{}";

      for (const stdinText of ["", "not json", "[]", "null", "7", '"text"']) {
        expect(await sandbox.callText(agent, nativeEvent, stdinText)).toBe(
          agent === "agy" ? agyNeutral : "",
        );
      }
      expect(sandbox.errors()).toHaveLength(6);
      expect(sandbox.errors()[0]).toMatchObject({
        agent,
        native_event: nativeEvent,
        problem: expect.stringContaining("runner error"),
      });
    },
  );

  it.each(AGENTS)("does not throw on %s for fields of the wrong type", async (agent) => {
    const sandbox = makeSandbox([{ events: ALL_EVENTS }]);
    const odd = {
      session_id: 7,
      conversationId: [],
      source: {},
      prompt: 7,
      lastUserInput: null,
      tool_name: {},
      tool_input: "text",
      toolCall: "text",
      stop_hook_active: "yes",
      last_assistant_message: 7,
      transcriptPath: 7,
      artifactDirectoryPath: 7,
      workspacePaths: "text",
      terminationReason: "NO_TOOL_CALL",
      stepIdx: "text",
      error: 7,
    };
    const nativeEvents = [
      "SessionStart",
      "UserPromptSubmit",
      "PreInvocation",
      "PreToolUse",
      "PostToolUse",
      "PostInvocation",
      "Stop",
    ];

    for (const nativeEvent of nativeEvents) {
      expect(typeof (await sandbox.call(agent, nativeEvent, odd))).toBe("string");
      expect(
        typeof (await sandbox.call(agent, nativeEvent, { ...odd, toolCall: { name: 7, args: 7 } })),
      ).toBe("string");
    }
    expect(sandbox.errors()).toEqual([]);
  });
});
