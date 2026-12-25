import { describe, expect, it } from "vitest";

import { resolveRunnerBinary } from "../bridge.ts";
import { postInbox } from "./inbox.ts";
import {
  type HookStub as Stub,
  blockOutput as block,
  contextOutput as context,
  makeHookSandbox,
  recorded,
  sessionFolderName,
  useTempFolder,
} from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeSandbox = (stubs: ReadonlyArray<Stub> = []) => makeHookSandbox(tempFolder, stubs);

describe("session inbox (Claude Code transcript confirmation)", () => {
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

  describe("confirmed by the transcript of Claude Code", () => {
    const claude = recorded.claude;
    const session = claude.stop.session_id;
    const makeSession = (stubs: ReadonlyArray<Stub> = [], createTranscript = true) => {
      const sandbox = makeSandbox(stubs);
      const transcript_path = NodePath.join(sandbox.root, "claude.jsonl");
      if (createTranscript) NodeFS.writeFileSync(transcript_path, "");
      const add = (record: object) => NodeFS.appendFileSync(transcript_path, `${JSON.stringify(record)}\n`);
      return {
        ...sandbox,
        transcript_path,
        fire: (nativeEvent: string, payload: object) =>
          sandbox.call("claude", nativeEvent, { ...payload, transcript_path }),
        recordsContext: (text: string, hookEvent = "PostToolUse") =>
          add({ type: "attachment", attachment: { type: "hook_additional_context", hookEvent, content: [text] } }),
        recordsStopBlock: (text: string) =>
          add({
            type: "attachment",
            attachment: { type: "hook_blocking_error", hookEvent: "Stop", blockingError: { blockingError: text } },
          }),
        // The agent asks the model again, as it does once all tools of a reply and their hooks are done.
        asksModel: () => add({ type: "api-request", querySource: "sdk", timestamp: new Date(Date.now() + 50).toISOString() }),
      };
    };

    it("keeps each message at its posted path until the transcript has the context", async () => {
      const agent = makeSession();
      const posted = [postInbox(session, "first", agent.home), postInbox(session, "second", agent.home)];

      const delivered = extractContext(await agent.fire("PostToolUse", claude.postToolUseEdit), "PostToolUse");
      expect(stripBatchTag(delivered)).toBe("first\n\nsecond");
      for (const path of posted) expect(NodeFS.existsSync(path)).toBe(true);
      // The hook of a tool that ran beside the first comes before the agent wrote the context down.
      expect(await agent.fire("PostToolUse", claude.postToolUseEdit)).toBe("");
      expect(await agent.fire("PreToolUse", claude.preToolUseShell)).toBe("");
      expect(unreadOf(agent.home, session)).toHaveLength(2);

      agent.recordsContext(delivered, "PostToolUse");
      expect(await agent.fire("PreToolUse", claude.preToolUseShell)).toBe("");
      expect(NodeFS.existsSync(inboxDir(agent.home, session))).toBe(false);
      expect(await agent.fire("PostToolUse", claude.postToolUseEdit)).toBe("");
      expect(agent.errors()).toEqual([]);
    });

    it("never clears a dropped PostToolUse guard on unrelated UserPromptSubmit or PostToolUse hook text", async () => {
      const agent = makeSession();
      const guard = postInbox(session, "foreign-hook-review", agent.home);

      const delivered = extractContext(await agent.fire("PostToolUse", claude.postToolUseEdit), "PostToolUse");
      expect(stripBatchTag(delivered)).toBe("foreign-hook-review");
      // Drop PostToolUse output and record unrelated UserPromptSubmit and PostToolUse texts containing the phrase.
      agent.recordsContext("Unrelated rule: foreign-hook-review is a sample", "UserPromptSubmit");
      agent.recordsContext("Unrelated PostTool rule: foreign-hook-review", "PostToolUse");
      // Even the exact batch text under the wrong hookEvent (UserPromptSubmit) must NOT confirm PostToolUse.
      agent.recordsContext(delivered, "UserPromptSubmit");

      expect(await agent.fire("PreToolUse", claude.preToolUseShell)).toBe("");
      expect(NodeFS.existsSync(guard)).toBe(true);

      // Once the model advances, the next PostToolUse redelivers with a fresh batch id.
      agent.asksModel();
      const redelivered = extractContext(await agent.fire("PostToolUse", claude.postToolUseEdit), "PostToolUse");
      expect(stripBatchTag(redelivered)).toBe("foreign-hook-review");
      expect(redelivered).not.toBe(delivered);
      agent.recordsContext(redelivered, "PostToolUse");
      expect(await agent.fire("PreToolUse", claude.preToolUseShell)).toBe("");
      expect(NodeFS.existsSync(guard)).toBe(false);
    });

    it("keeps the first prompt's guard when transcript_path does not exist yet but its parent folder exists", async () => {
      const agent = makeSession([], false);
      expect(NodeFS.existsSync(agent.transcript_path)).toBe(false);
      const guard = postInbox(session, "first-prompt-review", agent.home);

      const delivered = extractContext(await agent.fire("UserPromptSubmit", claude.userPromptSubmit), "UserPromptSubmit");
      expect(stripBatchTag(delivered)).toBe("first-prompt-review");
      expect(NodeFS.existsSync(guard)).toBe(true);

      // Claude creates the transcript file and writes the UserPromptSubmit receipt.
      agent.recordsContext(delivered, "UserPromptSubmit");
      expect(await agent.fire("PreToolUse", claude.preToolUseShell)).toBe("");
      expect(NodeFS.existsSync(guard)).toBe(false);
    });

    it("gives the messages to one of two hook calls that run at once", async () => {
      const agent = makeSession([{ events: ["PostTool"], stdout: context("rule note") }]);
      postInbox(session, "first", agent.home);

      const answers = await Promise.all([
        agent.fire("PostToolUse", claude.postToolUseEdit),
        agent.fire("PostToolUse", claude.postToolUseEdit),
      ]);

      const contexts = answers.map((raw) => extractContext(raw, "PostToolUse")).sort();
      expect(contexts[0]).toBe("rule note");
      expect(contexts[1]).toMatch(/^rule note\n\n\[inbox:[0-9a-f]{12}\]\nfirst$/);
    });

    it("clears a delivered message at the stop that ends the turn", async () => {
      const agent = makeSession();
      postInbox(session, "first", agent.home);
      const delivered = extractContext(await agent.fire("PostToolUse", claude.postToolUseEdit), "PostToolUse");
      agent.recordsContext(delivered, "PostToolUse");
      agent.asksModel();

      expect(await agent.fire("Stop", claude.stop)).toBe("");
      expect(NodeFS.existsSync(inboxDir(agent.home, session))).toBe(false);
    });

    it("hands the messages out again when the agent went on without them", async () => {
      const agent = makeSession();
      const posted = postInbox(session, "first", agent.home);
      await agent.fire("PostToolUse", claude.postToolUseEdit);
      postInbox(session, "second", agent.home);

      agent.asksModel();
      expect(await agent.fire("PreToolUse", claude.preToolUseShell)).toBe("");
      expect(unreadOf(agent.home, session)).toHaveLength(2);
      expect(NodeFS.existsSync(posted)).toBe(true);
      const redelivered = extractContext(await agent.fire("PostToolUse", claude.postToolUseEdit), "PostToolUse");
      expect(stripBatchTag(redelivered)).toBe("first\n\nsecond");

      agent.recordsContext(redelivered, "PostToolUse");
      expect(await agent.fire("Stop", claude.stop)).toBe("");
      expect(NodeFS.existsSync(inboxDir(agent.home, session))).toBe(false);
      expect(agent.errors().map((error) => String(error.problem))).toEqual([
        "inbox: the agent did not take 1 inbox message(s); they stay unread",
      ]);
    });

    it("goes on at a stop with all messages once one is overdue, and delivers none of them twice", async () => {
      const agent = makeSession();
      const posted = [postInbox(session, "not yet due", agent.home), postInbox(session, "due", agent.home, ...OVERDUE)];

      const reason = extractBlock(await agent.fire("Stop", claude.stop));
      expect(stripBatchTag(reason)).toBe("not yet due\n\ndue");
      for (const path of posted) expect(NodeFS.existsSync(path)).toBe(true);

      agent.recordsStopBlock(reason);
      agent.asksModel();
      expect(await agent.fire("PostToolUse", claude.postToolUseEdit)).toBe("");
      expect(NodeFS.existsSync(inboxDir(agent.home, session))).toBe(false);
      expect(await agent.fire("Stop", claude.stopAfterContinue)).toBe("");
    });

    it("suppresses repeated Stop blocks within one turn and resets on a proven new turn", async () => {
      const agent = makeSession();
      const posted = postInbox(session, "due", agent.home, ...OVERDUE);

      const firstStop = extractBlock(await agent.fire("Stop", claude.stop));
      expect(stripBatchTag(firstStop)).toBe("due");
      agent.asksModel();
      // Same turn: suppressed so the turn ends cleanly.
      expect(await agent.fire("Stop", claude.stopAfterContinue)).toBe("");
      expect(await agent.fire("Stop", claude.stopAfterContinue)).toBe("");
      expect(NodeFS.existsSync(posted)).toBe(true);

      // Next turn (new prompt_id) resets turn-scoped Stop suppression and can deliver on Stop or PromptSubmit.
      const nextTurnStop = extractBlock(await agent.fire("Stop", { ...claude.stop, prompt_id: "turn-2" }));
      expect(stripBatchTag(nextTurnStop)).toBe("due");
      agent.recordsStopBlock(nextTurnStop);
      expect(await agent.fire("Stop", { ...claude.stopAfterContinue, prompt_id: "turn-2" })).toBe("");
      expect(NodeFS.existsSync(inboxDir(agent.home, session))).toBe(false);
    });

    it("preserves a same-turn mid-turn prompt and recovers on a new turn or SessionStart", async () => {
      const agent = makeSession();
      const posted = postInbox(session, "first", agent.home);
      await agent.fire("PostToolUse", claude.postToolUseEdit);

      // Same prompt_id: mid-turn prompt must NOT evict the in-flight batch.
      expect(await agent.fire("UserPromptSubmit", claude.userPromptSubmit)).toBe("");
      expect(NodeFS.existsSync(posted)).toBe(true);
      // New prompt_id (or SessionStart resume) recovers the unrecorded batch.
      expect(await agent.fire("SessionStart", { ...claude.sessionStart, source: "resume" })).toBe("");
      const recovered = extractContext(
        await agent.fire("UserPromptSubmit", { ...claude.userPromptSubmit, prompt_id: "next-turn" }),
        "UserPromptSubmit",
      );
      expect(stripBatchTag(recovered)).toBe("first");
    });

    const RUNNER_BIN = resolveRunnerBinary();
    const env = { PATH: process.env.PATH ?? "", HOME: "/nonexistent" };

    it("leaves the messages unread when the agent closed the pipe that takes the answer", async () => {
      const agent = makeSession();
      const posted = postInbox(session, "first", agent.home);
      const payload = JSON.stringify({ ...claude.postToolUseEdit, transcript_path: agent.transcript_path, cwd: agent.cwd });

      const status = await new Promise<number | null>((resolve, reject) => {
        const child = NodeChildProcess.spawn(
          RUNNER_BIN,
          ["--home", agent.home, "run", "claude", "PostToolUse"],
          { stdio: ["pipe", "pipe", "ignore"], env },
        );
        child.on("error", reject);
        child.on("close", resolve);
        child.stdout.destroy();
        child.stdin.end(payload);
      });

      expect(status).toBe(0);
      expect(entriesOf(agent.home, session)).toEqual([NodePath.basename(posted)]);
      expect(stripBatchTag(extractContext(await agent.fire("PostToolUse", claude.postToolUseEdit), "PostToolUse"))).toBe(
        "first",
      );
    });
  });
});
