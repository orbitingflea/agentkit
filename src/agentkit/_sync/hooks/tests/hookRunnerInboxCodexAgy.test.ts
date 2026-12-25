import { describe, expect, it } from "vitest";

import { resolveRunnerBinary } from "../bridge.ts";
import { postInbox, takeUnread } from "./inbox.ts";
import {
  type HookStub as Stub,
  type TranscriptStep,
  agyRefusal,
  blockOutput as block,
  contextOutput as context,
  makeAgyConversation as makeAgyConversationWithTemp,
  makeHookSandbox,
  modelCallsTool,
  recorded,
  reply,
  sessionFolderName,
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

describe("session inbox (Codex and agy transcript confirmation)", () => {
  const inboxDir = (home: string, sessionId: string) =>
    NodePath.join(home, ".agentkit", "state", "inbox", sessionFolderName(sessionId));
  const pointer = /^\[Message saved to (\/\S+) \((\d+) bytes\); read that file\.\]$/;
  const BATCH_TAG = /\[inbox:[0-9a-f]{12}\]\n/;
  const stripBatchTag = (text: string): string => text.replace(BATCH_TAG, "");
  const extractContext = (raw: string, expectedEvent: string): string => {
    const parsed = JSON.parse(raw);
    expect(parsed.hookSpecificOutput.hookEventName).toBe(expectedEvent);
    return String(parsed.hookSpecificOutput.additionalContext);
  };
  const extractBlock = (raw: string): string => {
    const parsed = JSON.parse(raw);
    expect(parsed.decision).toBe("block");
    return String(parsed.reason);
  };
  const extractAgyInjected = (raw: string): string => {
    const parsed = JSON.parse(raw);
    expect(parsed.injectSteps).toHaveLength(1);
    return String(parsed.injectSteps[0].systemMessage.systemMessage);
  };
  const entriesOf = (home: string, sessionId: string): ReadonlyArray<string> => {
    const dir = inboxDir(home, sessionId);
    return NodeFS.existsSync(dir) ? NodeFS.readdirSync(dir).sort() : [];
  };
  const unreadOf = (home: string, sessionId: string): ReadonlyArray<string> =>
    entriesOf(home, sessionId).filter((name) => name.endsWith(".msg"));
  const OVERDUE = ["--deadline-seconds", "0"] as const;

  describe("confirmed by the transcript of Codex", () => {
    const codex = recorded.codex;
    const session = codex.stop.session_id;
    const turn_id = codex.stop.turn_id;
    const makeSession = () => {
      const sandbox = makeSandbox();
      const transcript_path = NodePath.join(sandbox.root, "codex.jsonl");
      NodeFS.writeFileSync(transcript_path, "");
      const add = (...records: ReadonlyArray<object>) => {
        for (const record of records) NodeFS.appendFileSync(transcript_path, `${JSON.stringify(record)}\n`);
      };
      const item = (type: string) => ({ type: "response_item", payload: { type } });
      return {
        ...sandbox,
        transcript_path,
        fire: (nativeEvent: string, payload: object) =>
          sandbox.call("codex", nativeEvent, { ...payload, transcript_path }),
        recordsContext: (text: string) =>
          add({
            type: "response_item",
            payload: { type: "message", role: "developer", content: [{ type: "input_text", text }] },
          }),
        recordsStopBlock: (text: string) =>
          add({
            type: "event_msg",
            payload: { type: "item_completed", turn_id, item: { type: "HookPrompt", fragments: [{ text }] } },
          }),
        recordsPrompt: () =>
          add({ type: "event_msg", payload: { type: "item_completed", turn_id, item: { type: "UserMessage" } } }),
        recordsToolOutput: () => add(item("custom_tool_call_output"), { type: "event_msg", payload: { type: "token_count" } }),
        callsNextTool: () => add(item("custom_tool_call"), { type: "token_usage_record", payload: { turn_id } }),
      };
    };

    it("waits through the tool output that follows a tool's hook, and clears the messages at the context", async () => {
      const agent = makeSession();
      const posted = postInbox(session, "first", agent.home);

      const delivered = extractContext(await agent.fire("PostToolUse", codex.postToolUseEdit), "PostToolUse");
      expect(stripBatchTag(delivered)).toBe("first");
      agent.recordsToolOutput();
      expect(await agent.fire("PostToolUse", codex.postToolUseEdit)).toBe("");
      expect(NodeFS.existsSync(posted)).toBe(true);

      agent.recordsContext(delivered);
      agent.callsNextTool();
      expect(await agent.fire("PreToolUse", codex.preToolUseShell)).toBe("");
      expect(NodeFS.existsSync(inboxDir(agent.home, session))).toBe(false);
    });

    it("hands the messages out again when the model went on without them", async () => {
      const agent = makeSession();
      postInbox(session, "first", agent.home);
      await agent.fire("PostToolUse", codex.postToolUseEdit);

      agent.recordsToolOutput();
      agent.callsNextTool();
      expect(stripBatchTag(extractContext(await agent.fire("PostToolUse", codex.postToolUseEdit), "PostToolUse"))).toBe(
        "first",
      );
    });

    it("does not take the prompt of the turn for a later step after a UserPromptSubmit answer", async () => {
      const agent = makeSession();
      postInbox(session, "first", agent.home);

      const delivered = extractContext(await agent.fire("UserPromptSubmit", codex.userPromptSubmit), "UserPromptSubmit");
      expect(stripBatchTag(delivered)).toBe("first");
      agent.recordsPrompt();
      expect(await agent.fire("PreToolUse", codex.preToolUseShell)).toBe("");
      expect(unreadOf(agent.home, session)).toHaveLength(1);
      agent.recordsContext(delivered);
      expect(await agent.fire("PreToolUse", codex.preToolUseShell)).toBe("");
      expect(NodeFS.existsSync(inboxDir(agent.home, session))).toBe(false);
    });

    it("confirms a stop answer by the text as Codex keeps it, with < > & in it", async () => {
      const agent = makeSession();
      const text = "run `a < b && c > d`";
      postInbox(session, text, agent.home, ...OVERDUE);

      const reason = extractBlock(await agent.fire("Stop", codex.stop));
      expect(stripBatchTag(reason)).toBe(text);
      agent.recordsStopBlock(reason);
      expect(await agent.fire("Stop", codex.stopAfterContinue)).toBe("");
      expect(NodeFS.existsSync(inboxDir(agent.home, session))).toBe(false);
    });

    it("hands each of 200 messages to the agent once when 8 runners answer at the same time", async () => {
      const agent = makeSession();
      const sent = Array.from({ length: 200 }, (_, index) => `message ${index}`);
      for (const text of sent) postInbox(session, text, agent.home);
      const payload = JSON.stringify({ ...codex.postToolUseEdit, transcript_path: agent.transcript_path, cwd: agent.cwd });
      const runnerBin = resolveRunnerBinary();
      const runner = () =>
        new Promise<string>((resolve, reject) => {
          const child = NodeChildProcess.spawn(
            runnerBin,
            ["--home", agent.home, "run", "codex", "PostToolUse"],
            { stdio: ["pipe", "pipe", "inherit"], env: { PATH: process.env.PATH ?? "", HOME: "/nonexistent" } },
          );
          let stdout = "";
          child.stdout.on("data", (chunk: Buffer) => {
            stdout += chunk.toString();
          });
          child.on("error", reject);
          child.on("close", (status) => (status === 0 ? resolve(stdout) : reject(new Error(`exit ${status}`))));
          child.stdin.end(payload);
        });

      const answers = await Promise.all(Array.from({ length: 8 }, runner));

      expect(answers.filter((answer) => answer === "")).toHaveLength(7);
      const deliveredRaw = answers.find((answer) => answer !== "") ?? "";
      const deliveredCtx = extractContext(deliveredRaw, "PostToolUse");
      expect(stripBatchTag(deliveredCtx)).toBe(sent.join("\n\n"));
      expect(unreadOf(agent.home, session)).toHaveLength(200);

      // A message that comes in while the batch is on its way waits for the next tool.
      postInbox(session, "late", agent.home);
      agent.recordsContext(deliveredCtx);
      agent.recordsToolOutput();
      agent.callsNextTool();
      const next = await Promise.all(Array.from({ length: 8 }, runner));
      expect(next.filter((answer) => answer === "")).toHaveLength(7);
      const lateRaw = next.find((answer) => answer !== "") ?? "";
      expect(stripBatchTag(extractContext(lateRaw, "PostToolUse"))).toBe("late");
      expect(agent.errors()).toEqual([]);
    }, 60_000);
  });

  describe("on agy", () => {
    const agy = recorded.agy;
    const session = agy.sessionStart.conversationId;
    const injectedBy = (hook: string, text: string): TranscriptStep => ({
      type: "SYSTEM_MESSAGE",
      source: "SYSTEM_SDK",
      content: `<SYSTEM_MESSAGE>\nThe following system message was injected by a ${hook} hook:\n${text}\n</SYSTEM_MESSAGE>`,
    });
    const stopContinuedWith = (text: string): TranscriptStep => ({
      type: "SYSTEM_MESSAGE",
      source: "SYSTEM",
      content: `<SYSTEM_MESSAGE>\nStop hook blocked termination: ${text}\n</SYSTEM_MESSAGE>`,
    });

    it("adds messages at a new prompt and at a model call inside a turn, not after a tool", async () => {
      const conversation = makeAgyConversation([
        { events: ["PromptSubmit"], stdout: context("rule note") },
      ]);
      conversation.append(userInput("first prompt"));
      const atPrompt = postInbox(session, "at the prompt", conversation.home);

      const firstInjected = extractAgyInjected(await conversation.fire("PreInvocation", agy.preInvocation));
      expect(firstInjected).toMatch(/^rule note\n\n\[inbox:[0-9a-f]{12}\]\nat the prompt$/);
      expect(NodeFS.existsSync(atPrompt)).toBe(true);
      conversation.append(injectedBy("PreInvocation", firstInjected), modelCallsTool, toolResult);
      postInbox(session, "inside the turn", conversation.home);
      expect(await conversation.fire("PostToolUse", agy.postToolUseEdit)).toBe("{}");
      expect(unreadOf(conversation.home, session)).toHaveLength(1);
      const secondInjected = extractAgyInjected(await conversation.fire("PreInvocation", agy.preInvocationSecondCall));
      expect(stripBatchTag(secondInjected)).toBe("inside the turn");
      conversation.append(injectedBy("PreInvocation", secondInjected), reply("done"));
      expect(await conversation.fire("PostInvocation", agy.postInvocation)).toBe("{}");
      expect(NodeFS.existsSync(inboxDir(conversation.home, session))).toBe(false);
      expect(NodeFS.existsSync(NodePath.join(conversation.home, ".agentkit", "state", "agy", session, "pending"))).toBe(
        false,
      );
    });

    it("hands the messages out again at the next model call when the model went on without them", async () => {
      const conversation = makeAgyConversation([]);
      conversation.append(userInput("first prompt"));
      postInbox(session, "at the prompt", conversation.home);
      await conversation.fire("PreInvocation", agy.preInvocation);

      conversation.append(modelCallsTool, toolResult);
      const redelivered = extractAgyInjected(await conversation.fire("PreInvocation", agy.preInvocationSecondCall));
      expect(stripBatchTag(redelivered)).toBe("at the prompt");
    });

    it("goes on at a stop without a tool call once a message is overdue, and delivers it once", async () => {
      const conversation = makeAgyConversation([]);
      conversation.append(userInput("first prompt"), reply("done"));
      postInbox(session, "not yet due", conversation.home);

      expect(await conversation.fire("Stop", agy.stop)).toBe("{}");
      postInbox(session, "due", conversation.home, ...OVERDUE);
      expect(await conversation.fire("Stop", agy.stopAfterCompactCommand)).toBe("{}");
      expect(unreadOf(conversation.home, session)).toHaveLength(2);
      const stopAnswer = JSON.parse(await conversation.fire("Stop", agy.stop));
      expect(stopAnswer.decision).toBe("continue");
      expect(stripBatchTag(stopAnswer.reason)).toBe("not yet due\n\ndue");

      conversation.append(stopContinuedWith(stopAnswer.reason));
      expect(await conversation.fire("PreInvocation", agy.preInvocationSecondCall)).toBe("{}");
      expect(NodeFS.existsSync(inboxDir(conversation.home, session))).toBe(false);
    });

    it("leaves the messages unread at /compact and at a blocked prompt", async () => {
      const conversation = makeAgyConversation([
        { events: ["PromptSubmit"], stdout: block("not now") },
      ]);
      postInbox(session, "later", conversation.home);
      conversation.append(userInput("/compact"));
      expect(await conversation.fire("PreInvocation", agy.preInvocationCompactCommand)).toBe("{}");
      conversation.append(reply("ok"), userInput("blocked prompt"));
      expect(await conversation.fire("PreInvocation", agy.preInvocation)).toBe(agyRefusal("not now"));

      expect(takeUnread(session, conversation.home)).toEqual(["later"]);
    });

    it("leaves the parent's messages unread in a subagent", async () => {
      const conversation = makeAgyConversation([]);
      conversation.append(userInput("sub task"));
      postInbox(session, "for the parent", conversation.home);

      expect(
        await conversation.fire("PreInvocation", { ...agy.preInvocation, parentConversationId: "p1" }),
      ).toBe("{}");
      expect(takeUnread(session, conversation.home)).toEqual(["for the parent"]);
    });
  });
});
