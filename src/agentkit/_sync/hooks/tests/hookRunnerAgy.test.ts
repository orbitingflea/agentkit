import { describe, expect, it } from "vitest";

import {
  AGENTS,
  type HookStub as Stub,
  agyRefusal,
  blockOutput as block,
  checkpoint,
  contextOutput as context,
  inHooksChildProcess as inChildProcess,
  injected,
  makeAgyConversation as makeAgyConversationWithTemp,
  makeHookSandbox,
  modelCallsTool,
  named,
  recorded,
  reply,
  stopHookContinued,
  toolResult,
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

describe("agy translation and state", () => {
  const agy = recorded.agy;
  const session_id = agy.sessionStart.conversationId;

  it("keeps the decision of the hooks when the agy state cannot be read or written", async () => {
    const conversation = makeAgyConversation([
      { events: ["PromptSubmit"], stdout: block("no secrets in prompts") },
      { events: ["PostTool"], stdout: context("file too long") },
    ]);
    const state = NodePath.join(conversation.home, ".agentkit", "state");
    NodeFS.mkdirSync(state, { recursive: true });
    NodeFS.writeFileSync(NodePath.join(state, "agy"), "not a folder");
    conversation.append(userInput("my password is hunter2"));

    expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(
      agyRefusal("no secrets in prompts"),
    );
    expect(await conversation.fire("PostToolUse", agy.postToolUseEdit)).toBe("{}");
    expect(await conversation.fire("PostInvocation", agy.preInvocation)).toBe("{}");
    const problems = conversation.errors().map((record) => String(record.problem));
    expect(problems.length).toBeGreaterThanOrEqual(3);
    expect(
      problems.every((problem) => problem.startsWith("the agy state could not be read or written: ")),
    ).toBe(true);
  });

  it("fires SessionStart once and PromptSubmit once per prompt", async () => {
    const conversation = makeAgyConversation([
      { events: ["SessionStart"], stdout: context("house rules") },
      { events: ["PromptSubmit"], stdout: context("today is Monday") },
    ]);
    conversation.append(userInput("first prompt"));

    expect(await conversation.fire("SessionStart", agy.sessionStart)).toBe(injected("house rules"));
    expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(
      injected("today is Monday"),
    );
    conversation.append(modelCallsTool, toolResult);
    expect(await conversation.fire("PreInvocation", agy.preInvocationSecondCall)).toBe("{}");
    conversation.append(reply("done"), stopHookContinued);
    expect(await conversation.fire("PreInvocation", agy.preInvocationSecondCall)).toBe("{}");
    conversation.append(reply("done, shorter"), userInput("second prompt"));
    expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(
      injected("today is Monday"),
    );

    const base = {
      agent: "agy",
      launch: "interactive-cli",
      automated: false,
      session_id,
      transcript_path: conversation.transcriptPath,
      cwd: conversation.cwd,
    };
    expect(conversation.received(0)).toEqual([{ ...base, event: "SessionStart" }]);
    expect(conversation.received(1)).toEqual([
      { ...base, event: "PromptSubmit", prompt: agy.preInvocation.lastUserInput },
      { ...base, event: "PromptSubmit", prompt: agy.preInvocation.lastUserInput },
    ]);
  });

  it("fires SessionStart for a resumed conversation", async () => {
    const conversation = makeAgyConversation([
      { events: ["SessionStart"], stdout: context("welcome back") },
    ]);
    conversation.append(userInput("first prompt"), reply("done"), userInput("second prompt"));

    expect(await conversation.fire("SessionStart", agy.sessionStart)).toBe(
      injected("welcome back"),
    );

    expect(conversation.received()).toEqual([
      {
        agent: "agy",
        launch: "interactive-cli",
        automated: false,
        session_id,
        transcript_path: conversation.transcriptPath,
        cwd: conversation.cwd,
        event: "SessionStart",
      },
    ]);
    expect(conversation.errors()).toEqual([]);
  });

  it("fires PostCompact once per compaction, before the prompt that follows it", async () => {
    const conversation = makeAgyConversation([
      { events: ["PostCompact"], stdout: context("rules again") },
      { events: ["PromptSubmit"], stdout: context("today is Monday") },
    ]);
    conversation.append(userInput("first prompt"));
    await conversation.fire("PreInvocation", agy.preInvocation);
    conversation.append(reply("ok"), userInput("/compact"));

    expect(await conversation.fire("PreInvocation", agy.preInvocationCompactCommand)).toBe("{}");
    expect(await conversation.fire("Stop", agy.stopAfterCompactCommand)).toBe("{}");
    conversation.append(checkpoint, userInput("next prompt"));
    expect(await conversation.fire("PreInvocation", agy.preInvocationAfterCompaction)).toBe(
      injected("rules again", "today is Monday"),
    );
    conversation.append(modelCallsTool, toolResult);
    expect(await conversation.fire("PreInvocation", agy.preInvocationSecondCall)).toBe("{}");

    expect(conversation.received(0)).toEqual([
      {
        agent: "agy",
        launch: "interactive-cli",
        automated: false,
        session_id,
        transcript_path: conversation.transcriptPath,
        cwd: conversation.cwd,
        event: "PostCompact",
      },
    ]);
    expect(conversation.received(1)).toHaveLength(2);
  });

  it("ends the PostCompact hooks of one call before its PromptSubmit hooks start", async () => {
    const marks = tempFolder("agentkit-hooks-marks-");
    const compacted = NodePath.join(marks, "compacted");
    const sh = (script: string, reply: string) => ({
      command: ["/bin/sh", "-c", script, "mark", compacted, context(reply)],
    });
    const conversation = makeAgyConversation([
      { events: ["PostCompact"], ...sh('sleep 0.3 && : > "$1" && printf %s "$2"', "rules again") },
      { events: ["PromptSubmit"], ...sh('test -e "$1" && printf %s "$2"', "after the rules") },
    ]);
    await conversation.fire("PreInvocation", agy.preInvocationSecondCall);
    conversation.append(checkpoint, userInput("next prompt"));

    expect(await conversation.fire("PreInvocation", agy.preInvocationAfterCompaction)).toBe(
      injected("rules again", "after the rules"),
    );
    expect(conversation.errors()).toEqual([]);
  });

  it("fires only the present prompt for a conversation that has no state yet", async () => {
    const conversation = makeAgyConversation([
      { events: ["PostCompact", "PromptSubmit"], stdout: context("text") },
    ]);
    conversation.append(userInput("old prompt"), checkpoint, reply("old"), userInput("new prompt"));

    expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(injected("text"));

    expect(conversation.received()).toMatchObject([{ event: "PromptSubmit" }]);
  });

  it("refuses a prompt by ending the turn with a message for the user", async () => {
    const conversation = makeAgyConversation([
      { events: ["PromptSubmit"], exit: 2, stderr: "no secrets in prompts" },
    ]);
    conversation.append(userInput("first prompt"));

    expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(
      agyRefusal("no secrets in prompts"),
    );
  });

  it("denies a tool call with the reason and otherwise leaves the call to agy", async () => {
    const conversation = makeAgyConversation([
      { events: ["PreTool"], toolClasses: ["shell"], exit: 2, stderr: "refused" },
    ]);

    expect(await conversation.fire("PreToolUse", agy.preToolUseShell)).toBe(
      '{"decision":"deny","reason":"refused"}',
    );
    expect(await conversation.fire("PreToolUse", agy.preToolUseEdit)).toBe('{"decision":"allow"}');

    expect(conversation.received()).toEqual([
      {
        agent: "agy",
        launch: "interactive-cli",
        automated: false,
        session_id,
        transcript_path: conversation.transcriptPath,
        cwd: conversation.cwd,
        event: "PreTool",
        tool_class: "shell",
        command: "echo forbidden-probe",
      },
    ]);
  });

  it("delivers PostTool context once, at the next hook before the model is called", async () => {
    const conversation = makeAgyConversation([
      { events: ["PostTool"], toolClasses: ["edit"], stdout: context("file too long") },
    ]);
    const secondCall = {
      ...agy.postToolUseEdit,
      stepIdx: agy.postToolUseEdit.stepIdx + 1,
      toolCall: { ...agy.postToolUseEdit.toolCall, id: "call_second" },
    };

    expect(
      await Promise.all([
        conversation.fire("PostToolUse", agy.postToolUseEdit),
        conversation.fire("PostToolUse", secondCall),
        conversation.fire("PostToolUse", { ...agy.postToolUseEdit, error: "exit status 1" }),
      ]),
    ).toEqual(["{}", "{}", "{}"]);
    expect(await conversation.fire("PostInvocation", agy.postInvocation)).toBe(
      injected("file too long", "file too long"),
    );
    expect(await conversation.fire("PostInvocation", agy.postInvocation)).toBe("{}");

    await conversation.fire("PostToolUse", agy.postToolUseEdit);
    conversation.append(userInput("prompt"));
    expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(
      injected("file too long"),
    );

    expect(conversation.received()).toHaveLength(3);
    expect(conversation.received()[0]).toEqual({
      agent: "agy",
      launch: "interactive-cli",
      automated: false,
      session_id,
      transcript_path: conversation.transcriptPath,
      cwd: conversation.cwd,
      event: "PostTool",
      tool_class: "edit",
      files: named("/work/project/notes.txt"),
    });
  });

  it("reads a transcript path that names a FIFO as no transcript, without waiting for a writer", () => {
    const sandbox = makeSandbox([
      { events: ["SessionStart"], stdout: context("house rules") },
      { events: ["PromptSubmit"], stdout: context("today is Monday") },
      { events: ["Stop"], stdout: block("go on") },
    ]);
    const transcriptPath = NodePath.join(sandbox.root, "transcript_full.jsonl");
    NodeChildProcess.execFileSync("mkfifo", [transcriptPath]);
    const calls = (
      [
        ["SessionStart", agy.sessionStart],
        ["PreInvocation", agy.preInvocation],
        ["Stop", agy.stop],
      ] as const
    ).map(([nativeEvent, payload]) => [
      nativeEvent,
      JSON.stringify({ ...payload, cwd: sandbox.cwd, transcriptPath }),
    ]);

    const run = inChildProcess(
      `const answers = [];
for (const [nativeEvent, stdinText] of ${JSON.stringify(calls)}) {
  answers.push(await hooks.RunHooks("agy", nativeEvent, stdinText, ${JSON.stringify(sandbox.home)}));
}
process.stdout.write(JSON.stringify(answers));`,
    );

    expect({ status: run.status, stdout: run.stdout }, "RunHooks returns within 10 s").toEqual({
      status: 0,
      stdout: JSON.stringify([
        injected("house rules"),
        injected("today is Monday"),
        '{"decision":"continue","reason":"go on"}',
      ]),
    });
    expect(sandbox.received(2)).toMatchObject([
      { event: "Stop", last_assistant_message: "", stop_hook_active: false },
    ]);
    expect(NodeFS.lstatSync(transcriptPath).isFIFO(), "the FIFO stays").toBe(true);
  });

  it("gives Stop the last reply and whether a Stop hook already continued the turn", async () => {
    const conversation = makeAgyConversation([
      { events: ["Stop"], stdout: block("reply is too long") },
    ]);
    conversation.append(userInput("prompt"), reply("a long reply"));

    expect(await conversation.fire("Stop", agy.stop)).toBe(
      '{"decision":"continue","reason":"reply is too long"}',
    );
    conversation.append(stopHookContinued, modelCallsTool, toolResult, reply("a short reply"));
    await conversation.fire("Stop", agy.stopAfterContinue);

    const base = {
      agent: "agy",
      launch: "interactive-cli",
      automated: false,
      session_id,
      transcript_path: conversation.transcriptPath,
      cwd: conversation.cwd,
      event: "Stop",
    };
    expect(conversation.received()).toEqual([
      { ...base, last_assistant_message: "a long reply", stop_hook_active: false },
      { ...base, last_assistant_message: "a short reply", stop_hook_active: true },
    ]);
  });
});

describe("the launch of an event", () => {
  const agy = recorded.agy;

  it.each(AGENTS)("does not run unmatched hooks on %s", async (agent) => {
    const sandbox = makeSandbox([
      { events: ["Stop"] },
      { events: ["PreTool"], toolClasses: ["edit"] },
      { events: ["PreTool"], agents: AGENTS.filter((other) => other !== agent) },
    ]);

    await sandbox.call(agent, "PreToolUse", recorded[agent].preToolUseShell);

    expect(sandbox.received(0)).toEqual([]);
  });

  it("delivers launch for an agy call whose PostCompact and PromptSubmit both run hooks", async () => {
    const conversation = makeAgyConversation([
      { events: ["PostCompact"], stdout: context("rules again") },
      { events: ["PromptSubmit"], stdout: context("today is Monday") },
    ]);
    await conversation.fire("PreInvocation", agy.preInvocationSecondCall);
    conversation.append(checkpoint, userInput("next prompt"));

    expect(await conversation.fire("PreInvocation", agy.preInvocationAfterCompaction)).toBe(
      injected("rules again", "today is Monday"),
    );
    expect([...conversation.received(0), ...conversation.received(1)]).toMatchObject([
      { event: "PostCompact", launch: "interactive-cli" },
      { event: "PromptSubmit", launch: "interactive-cli" },
    ]);
  });

  it("still keeps its place and hands out kept context for an agy call that no hook matches", async () => {
    const conversation = makeAgyConversation([
      { events: ["PostTool"], stdout: context("file too long") },
    ]);
    await conversation.fire("PostToolUse", agy.postToolUseEdit);
    conversation.append(userInput("first prompt"));

    expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(
      injected("file too long"),
    );

    NodeFS.writeFileSync(
      NodePath.join(conversation.hooksDir, "prompt.json"),
      JSON.stringify({
        events: ["PromptSubmit"],
        command: ["/bin/sh", "-c", "echo fired again >&2; exit 2"],
      }),
    );
    expect(
      await conversation.fire("PreInvocation", agy.preInvocationSecondCall),
      "the prompt that the earlier call saw does not fire again",
    ).toBe("{}");
    expect(conversation.errors()).toEqual([]);
  });
});
