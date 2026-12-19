import { describe, expect, it } from "vitest";

import {
  AGENTS,
  type HookStub as Stub,
  addedContext,
  blockOutput as block,
  checkpoint,
  contextOutput as context,
  deniedPreTool as denied,
  inHooksChildProcess as inChildProcess,
  injected,
  makeAgyConversation as makeAgyConversationWithTemp,
  makeHookSandbox,
  recorded,
  reply,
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

const filesBelow = (folder: string): ReadonlyArray<string> =>
  NodeFS.readdirSync(folder, { recursive: true, withFileTypes: true })
    .filter((entry) => !entry.isDirectory())
    .map((entry) => NodePath.relative(folder, NodePath.join(entry.parentPath, entry.name)))
    .sort();

/** Each folder and file below `folder`, as its relative path, whether it is a folder, and its mode bits. */
const modesBelow = (folder: string): ReadonlyArray<readonly [string, boolean, number]> =>
  NodeFS.readdirSync(folder, { recursive: true, withFileTypes: true })
    .map((entry) => {
      const path = NodePath.join(entry.parentPath, entry.name);
      return [
        NodePath.relative(folder, path),
        entry.isDirectory(),
        NodeFS.lstatSync(path).mode & 0o777,
      ] as const;
    })
    .sort(([left], [right]) => left.localeCompare(right));

describe("what a hook call leaves on disk", () => {
  const agy = recorded.agy;

  it("is the session state and the failure log, under .agentkit/state of the home folder", async () => {
    const conversation = makeAgyConversation([
      { events: ["PostTool"], stdout: context("file too long") },
      { events: ["PreTool"], exit: 3, stderr: "crashed" },
    ]);
    const rules = filesBelow(conversation.home);
    conversation.append(userInput("first prompt"));

    await conversation.fire("SessionStart", agy.sessionStart);
    await conversation.fire("PreInvocation", agy.preInvocation);
    await conversation.fire("PreToolUse", agy.preToolUseEdit);
    await conversation.fire("PostToolUse", agy.postToolUseEdit);

    const written = filesBelow(conversation.home).filter((path) => !rules.includes(path));
    const sessionState = `.agentkit/state/agy/${agy.sessionStart.conversationId}/`;
    expect(written).toContain(".agentkit/state/errors.jsonl");
    expect(written.filter((path) => path.startsWith(sessionState))).toHaveLength(2);
    expect(written).toHaveLength(3);
    expect(filesBelow(conversation.cwd)).toEqual([]);
  });

  it("keeps every folder and file of the state open only to the user, also where others could read them", async () => {
    const conversation = makeAgyConversation([
      { events: ["PostTool"], stdout: context("file too long") },
      { events: ["PreTool"], exit: 3, stderr: "crashed" },
    ]);
    const state = NodePath.join(conversation.home, ".agentkit", "state");
    NodeFS.mkdirSync(state, { recursive: true, mode: 0o775 });
    NodeFS.chmodSync(state, 0o775);
    NodeFS.writeFileSync(NodePath.join(state, "errors.jsonl"), "", { mode: 0o664 });
    NodeFS.chmodSync(NodePath.join(state, "errors.jsonl"), 0o664);
    conversation.append(userInput("first prompt"));

    await conversation.fire("PreInvocation", agy.preInvocation);
    await conversation.fire("PreToolUse", agy.preToolUseEdit);
    await conversation.fire("PostToolUse", agy.postToolUseEdit);

    const modes = modesBelow(state);
    expect(modes.map(([path]) => path)).toContain("errors.jsonl");
    expect(modes.filter(([path]) => path.startsWith("agy/")).length).toBeGreaterThanOrEqual(3);
    expect(modes.filter(([, isFolder, mode]) => mode !== (isFolder ? 0o700 : 0o600))).toEqual([]);
    expect(NodeFS.statSync(state).mode & 0o777).toBe(0o700);
  });

  it("drops the state of an agy conversation that is older than 14 days", async () => {
    const conversation = makeAgyConversation([]);
    const stateDir = NodePath.join(conversation.home, ".agentkit", "state", "agy");
    for (const [name, days] of [
      ["old", 15],
      ["recent", 13],
    ] as const) {
      const folder = NodePath.join(stateDir, name);
      const time = new Date(Date.now() - days * 24 * 60 * 60 * 1000);
      NodeFS.mkdirSync(folder, { recursive: true });
      NodeFS.utimesSync(folder, time, time);
    }

    await conversation.fire("SessionStart", agy.sessionStart);

    expect(NodeFS.readdirSync(stateDir)).toEqual(["recent"]);
  });

  it.each(["state", "state/agy"])(
    "never removes an old conversation folder through a link at %s",
    async (linked) => {
      const conversation = makeAgyConversation([]);
      const outside = tempFolder("agentkit-outside-");
      const old = NodePath.join(outside, ...(linked === "state" ? ["agy"] : []), "old");
      NodeFS.mkdirSync(old, { recursive: true });
      const time = new Date(Date.now() - 15 * 24 * 60 * 60 * 1000);
      NodeFS.utimesSync(old, time, time);
      const link = NodePath.join(conversation.home, ".agentkit", linked);
      NodeFS.mkdirSync(NodePath.dirname(link), { recursive: true });
      NodeFS.symlinkSync(outside, link);

      await conversation.fire("SessionStart", agy.sessionStart);

      expect(NodeFS.existsSync(old), "the old folder behind the link is still there").toBe(true);
      expect(filesBelow(outside), "nothing is written behind the link").toEqual([]);
      expect(
        conversation.errors().some(({ problem }) => String(problem).includes(`${link} is a link`)),
        "the link is in the failure log when the log is not behind it",
      ).toBe(linked === "state/agy");
    },
  );

  it("reads no cursor from a linked conversation folder", async () => {
    const conversation = makeAgyConversation([
      { events: ["PromptSubmit"], stdout: context("today is Monday") },
    ]);
    const outside = tempFolder("agentkit-outside-");
    const cursor = NodePath.join(outside, "cursor.json");
    NodeFS.writeFileSync(cursor, JSON.stringify({ step: 5 }));
    const agyState = NodePath.join(conversation.home, ".agentkit", "state", "agy");
    NodeFS.mkdirSync(agyState, { recursive: true });
    NodeFS.symlinkSync(outside, NodePath.join(agyState, agy.preInvocation.conversationId));
    conversation.append(userInput("first prompt"));

    expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(
      injected("today is Monday"),
    );
    expect(NodeFS.readFileSync(cursor, "utf8"), "the cursor behind the link is unchanged").toBe(
      '{"step":5}',
    );
  });

  it("hands out no context from below a link in the state folder", async () => {
    const conversation = makeAgyConversation([]);
    const outside = tempFolder("agentkit-outside-");
    const pending = NodePath.join(outside, agy.postInvocation.conversationId, "pending");
    NodeFS.mkdirSync(pending, { recursive: true });
    NodeFS.writeFileSync(NodePath.join(pending, "00000001-call_1.txt"), "text from elsewhere");
    const link = NodePath.join(conversation.home, ".agentkit", "state", "agy");
    NodeFS.mkdirSync(NodePath.dirname(link), { recursive: true });
    NodeFS.symlinkSync(outside, link);

    expect(await conversation.fire("PostInvocation", agy.postInvocation)).toBe("{}");
    expect(NodeFS.readdirSync(pending), "the context behind the link stays").toEqual([
      "00000001-call_1.txt",
    ]);
    expect(conversation.errors()).toMatchObject([
      { problem: `the agy state could not be read or written: ${link} is a link` },
    ]);
  });

  it("hands out the pending contexts before and after a pending file that is a link", async () => {
    const conversation = makeAgyConversation([]);
    const { conversationId } = agy.postInvocation;
    const pending = NodePath.join(conversation.home, ".agentkit", "state", "agy", conversationId, "pending");
    NodeFS.mkdirSync(pending, { recursive: true });
    const outside = NodePath.join(tempFolder("agentkit-outside-"), "context.txt");
    NodeFS.writeFileSync(outside, "text from elsewhere");
    NodeFS.writeFileSync(NodePath.join(pending, "00000001-call_1.txt"), "first context");
    NodeFS.symlinkSync(outside, NodePath.join(pending, "00000002-call_2.txt"));
    NodeFS.writeFileSync(NodePath.join(pending, "00000003-call_3.txt"), "third context");

    expect(await conversation.fire("PostInvocation", agy.postInvocation)).toBe(
      injected("first context", "third context"),
    );
    expect(conversation.errors()).toMatchObject([
      {
        problem: expect.stringMatching(
          /^the agy state could not be read or written: .*(symbolic links|ELOOP|00000002-call_2)/i,
        ),
      },
    ]);
    expect(
      await conversation.fire("PostInvocation", agy.postInvocation),
      "the two contexts were handed out once",
    ).toBe("{}");
  });

  it.each([0o664, 0o444])(
    "keeps a failure log of mode %o that is above 1 MiB aside and starts a new one",
    async (mode) => {
      const sandbox = makeSandbox([{ events: ["PreTool"], exit: 3, stderr: "crashed" }]);
      const log = NodePath.join(sandbox.home, ".agentkit", "state", "errors.jsonl");
      NodeFS.mkdirSync(NodePath.dirname(log), { recursive: true });
      NodeFS.writeFileSync(log, `${JSON.stringify({ problem: "x".repeat(1024 * 1024) })}\n`);
      NodeFS.chmodSync(log, mode);
      const full = NodeFS.statSync(log).size;

      await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell);

      expect(sandbox.errors()).toMatchObject([{ hook: "stub0", problem: "exit code 3: crashed" }]);
      expect(NodeFS.statSync(`${log}.1`).size).toBe(full);
      expect([log, `${log}.1`].map((file) => NodeFS.statSync(file).mode & 0o777)).toEqual([
        0o600, 0o600,
      ]);
    },
  );

  it("answers and leaves a FIFO where the failure log goes, with no reader on it", () => {
    const sandbox = makeSandbox([{ events: ["PreTool"], exit: 3, stderr: "crashed" }]);
    const log = NodePath.join(sandbox.home, ".agentkit", "state", "errors.jsonl");
    NodeFS.mkdirSync(NodePath.dirname(log), { recursive: true });
    NodeChildProcess.execFileSync("mkfifo", [log]);
    const stdinText = JSON.stringify({ ...recorded.claude.preToolUseShell, cwd: sandbox.cwd });

    const run = inChildProcess(
      `const answer = await hooks.RunHooks("claude", "PreToolUse", ${JSON.stringify(stdinText)}, ${JSON.stringify(sandbox.home)});
process.stdout.write(JSON.stringify(answer));`,
    );

    expect({ status: run.status, stdout: run.stdout }, "RunHooks returns within 10 s").toEqual({
      status: 0,
      stdout: '""',
    });
    expect(sandbox.received(), "the failing hook ran").toHaveLength(1);
    expect(NodeFS.lstatSync(log).isFIFO(), "the FIFO stays").toBe(true);
  });
});

describe("project hooks", () => {
  const claudeShell = recorded.claude.preToolUseShell;
  const refuses = (reason: string): Stub => ({ events: ["PreTool"], exit: 2, stderr: reason });

  it.each([
    {
      agent: "claude",
      payload: recorded.claude.preToolUseShell,
      fired: denied("the project refuses"),
    },
    {
      agent: "codex",
      payload: recorded.codex.preToolUseShell,
      fired: denied("the project refuses"),
    },
    {
      agent: "agy",
      payload: recorded.agy.preToolUseShell,
      fired: '{"decision":"deny","reason":"the project refuses"}',
    },
  ] as const)("run on $agent from a folder deep inside the project", async (row) => {
    const sandbox = makeSandbox();
    const project = sandbox.project("plain", [refuses("the project refuses")]);
    const deep = NodePath.join(project.folder, "src", "deep");
    NodeFS.mkdirSync(deep, { recursive: true });

    expect(await sandbox.call(row.agent, "PreToolUse", row.payload, deep)).toBe(row.fired);

    expect(project.received()).toMatchObject([{ event: "PreTool", agent: row.agent, cwd: deep }]);
    expect(sandbox.errors()).toEqual([]);
  });

  it("get the three events that the runner works out for agy, with no user hook", async () => {
    const conversation = makeAgyConversation([]);
    const project = conversation.project("plain", [
      { events: ["SessionStart"], stdout: context("project rules") },
      { events: ["PromptSubmit"], stdout: context("project note") },
      { events: ["PostCompact"], stdout: context("project rules again") },
    ]);
    const agy = recorded.agy;
    const fire = (nativeEvent: string, payload: object) =>
      conversation.fire(nativeEvent, payload, project.folder);
    conversation.append(userInput("first prompt"));

    expect(await fire("SessionStart", agy.sessionStart)).toBe(injected("project rules"));
    expect(await fire("PreInvocation", agy.preInvocation)).toBe(injected("project note"));
    conversation.append(reply("ok"), checkpoint, userInput("next prompt"));
    expect(await fire("PreInvocation", agy.preInvocationAfterCompaction)).toBe(
      injected("project rules again", "project note"),
    );
  });

  it("come only from the nearest hooks folder at or above the working folder", async () => {
    const sandbox = makeSandbox();
    const outer = sandbox.project("outer", [refuses("outer")]);
    const inner = sandbox.project("outer/inner", [refuses("inner")]);
    const empty = sandbox.project("outer/empty", []);
    const call = (cwd: string) => sandbox.call("claude", "PreToolUse", claudeShell, cwd);

    expect(await call(outer.folder)).toBe(denied("outer"));
    expect(await call(inner.folder)).toBe(denied("inner"));
    expect(await call(empty.folder)).toBe("");
    expect(await call(sandbox.cwd)).toBe("");

    expect(outer.received()).toHaveLength(1);
    expect(inner.received()).toHaveLength(1);
  });

  it("never come from the user's own hooks folder, also through a link", async () => {
    const sandbox = makeSandbox([refuses("the user refuses")]);
    const above = sandbox.project("", [refuses("above the home folder")]);
    const linked = NodePath.join(sandbox.root, "linked");
    NodeFS.mkdirSync(linked);
    NodeFS.symlinkSync(NodePath.join(sandbox.home, ".agentkit"), NodePath.join(linked, ".agentkit"));
    const call = (cwd: string) => sandbox.call("claude", "PreToolUse", claudeShell, cwd);

    expect(await call(sandbox.home)).toBe(denied("the user refuses\n\nabove the home folder"));
    expect(await call(linked)).toBe(denied("the user refuses\n\nabove the home folder"));

    expect(sandbox.received()).toHaveLength(2);
    expect(above.received()).toHaveLength(2);
  });

  it("merge after the user's hooks, and a hook of the same name runs in both", async () => {
    const sandbox = makeSandbox([{ events: ["PromptSubmit"], stdout: context("from the user") }]);
    const project = sandbox.project("plain", [
      { events: ["PromptSubmit"], stdout: context("from the project") },
      { events: ["PromptSubmit"], stdout: context("and again") },
    ]);

    expect(
      await sandbox.call(
        "codex",
        "UserPromptSubmit",
        recorded.codex.userPromptSubmit,
        project.folder,
      ),
    ).toBe(addedContext("UserPromptSubmit", "from the user\n\nfrom the project\n\nand again"));
    expect(sandbox.received()).toHaveLength(1);
    expect(project.received()).toHaveLength(1);
  });

  it("look up a program in the project's hooks folder, and their failures are marked", async () => {
    const sandbox = makeSandbox();
    const project = sandbox.project("plain", [
      { events: ["PreTool"], command: ["refuse.sh"] },
      { events: ["PreTool"], command: ["tools/refuse.sh"] },
    ]);
    const script = (folder: string, reason: string) => {
      NodeFS.mkdirSync(folder, { recursive: true });
      NodeFS.writeFileSync(
        NodePath.join(folder, "refuse.sh"),
        `#!/bin/sh\necho ${reason} >&2\nexit 2\n`,
        { mode: 0o755 },
      );
    };
    script(project.hooksDir, "the project script");
    script(sandbox.hooksDir, "the user script");
    script(NodePath.join(project.folder, "tools"), "the working folder script");

    expect(await sandbox.call("claude", "PreToolUse", claudeShell, project.folder)).toBe(
      denied("the project script"),
    );
    expect(sandbox.errors()).toMatchObject([
      {
        hook: "project:stub1",
        project: project.folder,
        problem: expect.stringContaining("could not start"),
      },
    ]);
  });
});
