import { describe, expect, it } from "vitest";

import { DrainInbox, PostInbox, RunHooks } from "../index.ts";
import {
  HOOKS_CLI,
  type HookStub as Stub,
  addedContext,
  blockOutput as block,
  contextOutput as context,
  encodeT3InboxTarget,
  makeHookSandbox,
  recorded,
  sessionFolderName,
  useTempFolder,
} from "./kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeSandbox = (stubs: ReadonlyArray<Stub> = []) => makeHookSandbox(tempFolder, stubs);

describe("session inbox", () => {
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
  const OVERDUE = { deadlineAfterMs: 0 };

  it.each([
    ["claude", "UserPromptSubmit", recorded.claude.userPromptSubmit],
    ["claude", "PostToolUse", recorded.claude.postToolUseEdit],
    ["codex", "UserPromptSubmit", recorded.codex.userPromptSubmit],
    ["codex", "PostToolUse", recorded.codex.postToolUseEdit],
  ] as const)("%s %s adds unread messages after the hooks' context", async (agent, nativeEvent, payload) => {
    const event = nativeEvent === "PostToolUse" ? "PostTool" : "PromptSubmit";
    const sandbox = makeSandbox([{ events: [event], stdout: context("rule note") }]);
    PostInbox(payload.session_id, "first", sandbox.home);
    PostInbox(payload.session_id, "second", sandbox.home, { deadlineAtMs: null });

    const ctx = extractContext(await sandbox.call(agent, nativeEvent, payload), nativeEvent);
    expect(ctx).toMatch(/^rule note\n\n\[inbox:[0-9a-f]{12}\]\nfirst\n\nsecond$/);
    expect(DrainInbox(payload.session_id, sandbox.home)).toEqual([]);
    expect(NodeFS.existsSync(inboxDir(sandbox.home, payload.session_id))).toBe(false);
    expect(sandbox.errors()).toEqual([]);
  });

  it.each([
    ["claude", "SessionStart", recorded.claude.sessionStart],
    ["claude", "PreToolUse", recorded.claude.preToolUseShell],
    ["claude", "Stop", recorded.claude.stop],
    ["codex", "Stop", recorded.codex.stop],
  ] as const)("%s %s leaves messages that are not overdue unread", async (agent, nativeEvent, payload) => {
    const sandbox = makeSandbox();
    PostInbox(payload.session_id, "later", sandbox.home);
    PostInbox(payload.session_id, "whenever", sandbox.home, { deadlineAtMs: null });

    expect(await sandbox.call(agent, nativeEvent, payload)).toBe("");

    expect(DrainInbox(payload.session_id, sandbox.home)).toEqual(["later", "whenever"]);
  });

  it.each([
    ["claude", recorded.claude.stop],
    ["codex", recorded.codex.stop],
  ] as const)("%s Stop goes on with all messages once one is overdue", async (agent, payload) => {
    const sandbox = makeSandbox([{ events: ["Stop"] }]);
    PostInbox(payload.session_id, "not yet due", sandbox.home);
    PostInbox(payload.session_id, "due", sandbox.home, OVERDUE);

    const reason = extractBlock(await sandbox.call(agent, "Stop", payload));
    expect(reason).toMatch(/^\[inbox:[0-9a-f]{12}\]\nnot yet due\n\ndue$/);
    expect(NodeFS.existsSync(inboxDir(sandbox.home, payload.session_id))).toBe(false);
    expect(sandbox.errors()).toEqual([]);
  });

  it("leaves the messages unread when a hook blocks the prompt", async () => {
    const sandbox = makeSandbox([{ events: ["PromptSubmit"], stdout: block("not now") }]);
    const payload = recorded.claude.userPromptSubmit;
    PostInbox(payload.session_id, "later", sandbox.home);

    expect(await sandbox.call("claude", "UserPromptSubmit", payload)).toBe(
      JSON.stringify({ decision: "block", reason: "not now" }),
    );
    expect(DrainInbox(payload.session_id, sandbox.home)).toEqual(["later"]);
  });

  it("leaves overdue messages unread when a hook blocks the stop, for the next event that can carry them", async () => {
    const sandbox = makeSandbox([{ events: ["Stop"], stdout: block("rewrite the reply") }]);
    const session = recorded.claude.stop.session_id;
    const posted = PostInbox(session, "due", sandbox.home, OVERDUE);

    expect(await sandbox.call("claude", "Stop", recorded.claude.stop)).toBe(block("rewrite the reply"));
    expect(entriesOf(sandbox.home, session)).toEqual([NodePath.basename(posted)]);
    const ctx = extractContext(await sandbox.call("claude", "PostToolUse", recorded.claude.postToolUseEdit), "PostToolUse");
    expect(stripBatchTag(ctx)).toBe("due");
  });

  it("hands a message over Claude's inline limit to a delivered file in the inbox folder", async () => {
    const sandbox = makeSandbox();
    const payload = recorded.claude.userPromptSubmit;
    const large = "x".repeat(12_000);
    const posted = PostInbox(payload.session_id, large, sandbox.home);
    PostInbox(payload.session_id, "small", sandbox.home);

    const ctx = extractContext(await sandbox.call("claude", "UserPromptSubmit", payload), "UserPromptSubmit");
    const [line = "", small] = stripBatchTag(ctx).split("\n\n");

    const match = pointer.exec(line);
    expect(match?.[2]).toBe("12000");
    const file = match?.[1] ?? "";
    expect(NodePath.dirname(file)).toBe(inboxDir(sandbox.home, payload.session_id));
    expect(NodePath.basename(file)).toMatch(/^delivered-.*\.txt$/);
    expect(NodeFS.readFileSync(file, "utf8")).toBe(large);
    expect(NodeFS.existsSync(posted)).toBe(false);
    expect(small).toBe("small");
    expect(NodeFS.readdirSync(NodePath.dirname(file))).toEqual([NodePath.basename(file)]);
    expect(NodeFS.existsSync(NodePath.join(sandbox.home, ".agentkit", "state", "context"))).toBe(false);
  });

  it("hands a message to a file when the hooks' context leaves too little room", async () => {
    const sandbox = makeSandbox([{ events: ["PostTool"], stdout: context("r".repeat(9_000)) }]);
    const payload = recorded.claude.postToolUseEdit;
    PostInbox(payload.session_id, "m".repeat(2_000), sandbox.home);

    const ctx = extractContext(await sandbox.call("claude", "PostToolUse", payload), "PostToolUse");
    const [rules, batchBlock = ""] = ctx.split("\n\n");

    expect(rules).toBe("r".repeat(9_000));
    const file = pointer.exec(stripBatchTag(batchBlock))?.[1] ?? "";
    expect(NodeFS.readFileSync(file, "utf8")).toBe("m".repeat(2_000));
  });

  it("leaves the messages unread when the context would be cut and the rest cannot go to a file", async () => {
    const sandbox = makeSandbox([{ events: ["PostTool"], stdout: context("r".repeat(9_000)) }]);
    const payload = recorded.claude.postToolUseEdit;
    const posted = Array.from({ length: 6 }, () => PostInbox(payload.session_id, "m".repeat(600), sandbox.home));
    // A custom home keeps the handoff files in its state folder, where a file now stands in the way.
    NodeFS.writeFileSync(NodePath.join(sandbox.home, ".agentkit", "state", "context"), "");

    expect(await sandbox.call("claude", "PostToolUse", payload)).toBe(addedContext("PostToolUse", "r".repeat(9_000)));

    expect(entriesOf(sandbox.home, payload.session_id)).toEqual(posted.map((path) => NodePath.basename(path)));
    expect(sandbox.errors().map((error) => String(error.problem))).toEqual([
      expect.stringContaining("could not write context handoff file"),
    ]);
  });

  it("keeps a 120-message Claude Stop reason bounded at 10,000 chars and leaves guards intact until confirmed", async () => {
    const sandbox = makeSandbox();
    const transcript_path = NodePath.join(sandbox.root, "claude-120.jsonl");
    NodeFS.writeFileSync(transcript_path, "");
    const session = recorded.claude.stop.session_id;
    const posted = Array.from({ length: 120 }, (_, i) =>
      PostInbox(session, `msg-${i} ${"x".repeat(400)}`, sandbox.home, OVERDUE),
    );

    const raw = await sandbox.call("claude", "Stop", { ...recorded.claude.stop, transcript_path });
    const reason = extractBlock(raw);
    expect(reason.length).toBeLessThanOrEqual(10_000);
    expect(reason).toContain("exceeded the 10000-char claude limit; full context written to ");
    // Every single guard file stays intact on disk until transcript confirms delivery.
    for (const path of posted) expect(NodeFS.existsSync(path)).toBe(true);

    // If handoff cannot be written, Stop aborts cleanly and keeps all 120 messages intact.
    const blockedBox = makeSandbox();
    const blockedPosted = Array.from({ length: 120 }, (_, i) =>
      PostInbox(session, `msg-${i} ${"y".repeat(400)}`, blockedBox.home, OVERDUE),
    );
    NodeFS.writeFileSync(NodePath.join(blockedBox.home, ".agentkit", "state", "context"), "");
    expect(await blockedBox.call("claude", "Stop", recorded.claude.stop)).toBe("");
    expect(unreadOf(blockedBox.home, session)).toHaveLength(120);
    for (const path of blockedPosted) expect(NodeFS.existsSync(path)).toBe(true);
  });

  it.each([
    ["claude", "UserPromptSubmit", { ...recorded.claude.userPromptSubmit, agent_id: "a1" }],
    [
      "codex",
      "PostToolUse",
      {
        ...recorded.codex.postToolUseEdit,
        transcript_path: "/x/rollout-2026-11-11T03-03-22-01a1c88f-0000-7362-a1d0-16d5fa557c06.jsonl",
      },
    ],
  ] as const)("a %s subagent leaves its parent's messages unread", async (agent, nativeEvent, payload) => {
    const sandbox = makeSandbox();
    PostInbox(payload.session_id, "for the parent", sandbox.home);

    expect(await sandbox.call(agent, nativeEvent, payload)).toBe("");
    expect(DrainInbox(payload.session_id, sandbox.home)).toEqual(["for the parent"]);
  });

  describe("TS bridge safety, static import hygiene, and inbox isolation", () => {
    it("never statically imports installer.ts from cli.ts", () => {
      const cliSrc = NodeFS.readFileSync(HOOKS_CLI, "utf8");
      expect(cliSrc).not.toMatch(/^\s*import\b.*["']\.\/(wake|resume|installer|sessions)\.ts["']/m);
    });

    it("returns neutralOutput without throwing on NUL bytes or --home as nativeEvent in RunHooks", async () => {
      const sandbox = makeSandbox();
      expect(await RunHooks("claude", "--home", "{}", sandbox.home)).toBe("");
      expect(await RunHooks("agy", "--home", "{}", sandbox.home)).toBe("{}");
      expect(await RunHooks("agy", "PreToolUse", "{}", `${sandbox.home}\0bad`)).toBe(
        '{"decision":"allow"}',
      );
      expect(await RunHooks("claude", "PreTool\0Use", "{}", sandbox.home)).toBe("");
      expect(await RunHooks("agy", "Stop\0", "{}", sandbox.home)).toBe("{}");
    });

    it("never decodes a crafted session_id containing an opaque agentkit:t3:v1 token as a T3 inbox target", async () => {
      const sandbox = makeSandbox();
      const t3Base = tempFolder("agentkit-runner-alias-");
      const victimToken = encodeT3InboxTarget(t3Base, "th-victim");
      PostInbox({ t3ThreadId: "th-victim", t3BaseDir: t3Base }, "victim secret", sandbox.home);

      const prevBase = process.env.T3CODE_BASE_DIR;
      delete process.env.T3CODE_BASE_DIR;
      try {
        const nonT3Out = await sandbox.call("claude", "PostToolUse", {
          ...recorded.claude.postToolUseEdit,
          session_id: victimToken,
        });
        expect(nonT3Out).toBe("");
        expect(DrainInbox({ t3ThreadId: "th-victim", t3BaseDir: t3Base }, sandbox.home)).toEqual([
          "victim secret",
        ]);
      } finally {
        if (prevBase === undefined) delete process.env.T3CODE_BASE_DIR;
        else process.env.T3CODE_BASE_DIR = prevBase;
      }
    });

    it("never runs global sweepOldInbox on PostCompact, AGENTKIT_AUTOMATED=1, or subagent SessionStart", async () => {
      const sandbox = makeSandbox();
      const staleDir = NodePath.join(sandbox.home, ".agentkit", "state", "inbox", "s-stale");
      NodeFS.mkdirSync(staleDir, { recursive: true, mode: 0o700 });

      await sandbox.call("claude", "SessionStart", recorded.claude.sessionStartAfterCompaction);
      expect(NodeFS.existsSync(staleDir)).toBe(true);

      await sandbox.call("claude", "SessionStart", { ...recorded.claude.sessionStart, agent_id: "sub-1" });
      expect(NodeFS.existsSync(staleDir)).toBe(true);

      const prevAuto = process.env.AGENTKIT_AUTOMATED;
      process.env.AGENTKIT_AUTOMATED = "1";
      try {
        await sandbox.call("claude", "SessionStart", recorded.claude.sessionStart);
        expect(NodeFS.existsSync(staleDir)).toBe(true);
      } finally {
        if (prevAuto === undefined) delete process.env.AGENTKIT_AUTOMATED;
        else process.env.AGENTKIT_AUTOMATED = prevAuto;
      }

      // Normal SessionStart DOES sweep the empty stale folder.
      await sandbox.call("claude", "SessionStart", recorded.claude.sessionStart);
      expect(NodeFS.existsSync(staleDir)).toBe(false);
    });
  });
});
