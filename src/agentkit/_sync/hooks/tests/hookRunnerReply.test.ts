import { describe, expect, it } from "vitest";

import type { HookEventName } from "../../abstract/hooks.ts";
import {
  type HookStub as Stub,
  addedContext,
  blockOutput as block,
  contextOutput as context,
  deniedPreTool as denied,
  makeHookSandbox,
  permissionDenied,
  recorded,
  refusalReason,
  useTempFolder,
} from "./kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeSandbox = (stubs: ReadonlyArray<Stub> = []) => makeHookSandbox(tempFolder, stubs);

const SPLIT_WRITE = `const [stream, text, code] = process.argv.slice(1);
const bytes = Buffer.from(text);
const at = bytes.findIndex((byte) => byte >= 0x80) + 1;
process[stream].write(bytes.subarray(0, at), () =>
  setTimeout(() => process[stream].write(bytes.subarray(at), () => process.exit(Number(code))), 200),
);`;

const splitWrite = (event: HookEventName, stream: string, text: string, exit: number): Stub => ({
  events: [event],
  command: [process.execPath, "-e", SPLIT_WRITE, stream, text, String(exit)],
});

describe("the reply of a hook", () => {
  const claude = recorded.claude;
  const NATIVE = {
    SessionStart: ["SessionStart", claude.sessionStart],
    PostCompact: ["SessionStart", claude.sessionStartAfterCompaction],
    PromptSubmit: ["UserPromptSubmit", claude.userPromptSubmit],
    PreTool: ["PreToolUse", claude.preToolUseShell],
    PermissionRequest: [
      "PermissionRequest",
      { ...claude.preToolUseShell, hook_event_name: "PermissionRequest" },
    ],
    PostTool: ["PostToolUse", claude.postToolUseEdit],
    Stop: ["Stop", claude.stop],
  } as const;

  it.each<{
    name: string;
    event: keyof typeof NATIVE;
    stub: Omit<Stub, "events">;
    stdout: string;
    problem: string | null;
  }>([
    { name: "no output is null", event: "PreTool", stub: {}, stdout: "", problem: null },
    {
      name: "the JSON null is null",
      event: "PreTool",
      stub: { stdout: "null\n" },
      stdout: "",
      problem: null,
    },
    {
      name: "exit 2 blocks with the text on stderr",
      event: "PreTool",
      stub: { exit: 2, stderr: " refused\n", stdout: "ignored" },
      stdout: denied("refused"),
      problem: null,
    },
    {
      name: "the block JSON blocks",
      event: "Stop",
      stub: { stdout: '{"decision":"block","reason":" go on "}\n' },
      stdout: block("go on"),
      problem: null,
    },
    {
      name: "the context JSON adds context",
      event: "SessionStart",
      stub: { stdout: context(" rules ") },
      stdout: addedContext("SessionStart", " rules "),
      problem: null,
    },
    {
      name: "PostCompact can add context",
      event: "PostCompact",
      stub: { stdout: context("rules") },
      stdout: addedContext("SessionStart", "rules"),
      problem: null,
    },
    {
      name: "Claude's permissionDecision is not a reply",
      event: "PreTool",
      stub: {
        stdout:
          '{"hookSpecificOutput":{"permissionDecision":"deny","permissionDecisionReason":"no"}}',
      },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "Claude's additionalContext is not a reply",
      event: "PromptSubmit",
      stub: { stdout: '{"hookSpecificOutput":{"additionalContext":"rules"}}' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "an empty object is not a reply",
      event: "PreTool",
      stub: { stdout: "{}" },
      stdout: "",
      problem: "stdout is not a hook reply: {}",
    },
    {
      name: "a block with another key is not a reply",
      event: "Stop",
      stub: { stdout: '{"decision":"block","reason":"go on","context":"note"}' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "a context with another key is not a reply",
      event: "SessionStart",
      stub: { stdout: '{"context":"rules","continue":true}' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "a block without a reason is not a reply",
      event: "Stop",
      stub: { stdout: '{"decision":"block"}' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "a block with a blank reason is not a reply",
      event: "Stop",
      stub: { stdout: '{"decision":"block","reason":"  "}' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "another decision is not a reply",
      event: "PreTool",
      stub: { stdout: '{"decision":"allow","reason":"fine"}' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "a blank context is not a reply",
      event: "SessionStart",
      stub: { stdout: '{"context":"  "}' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "a context that is not text is not a reply",
      event: "SessionStart",
      stub: { stdout: '{"context":["rules"]}' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "a JSON list is not a reply",
      event: "SessionStart",
      stub: { stdout: '[{"context":"rules"}]' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "a JSON text is not a reply",
      event: "SessionStart",
      stub: { stdout: '"rules"' },
      stdout: "",
      problem: "stdout is not a hook reply",
    },
    {
      name: "text that is not JSON fails",
      event: "SessionStart",
      stub: { stdout: "rules" },
      stdout: "",
      problem: "stdout is not JSON: rules",
    },
    {
      name: "exit 2 with empty stderr fails",
      event: "PreTool",
      stub: { exit: 2, stderr: " \n" },
      stdout: "",
      problem: "exit code 2 with nothing on stderr",
    },
    {
      name: "another exit code fails, also with a reply on stdout",
      event: "PreTool",
      stub: { exit: 1, stderr: "Traceback", stdout: block("refused") },
      stdout: "",
      problem: "exit code 1: Traceback",
    },
    {
      name: "a hook ended by a signal fails",
      event: "PreTool",
      stub: { command: ["/bin/sh", "-c", "kill -TERM $$"] },
      stdout: "",
      problem: "ended by signal SIGTERM",
    },
    {
      name: "a hook that runs past its time limit fails",
      event: "PreTool",
      stub: { command: ["/bin/sh", "-c", "sleep 30"], timeoutSeconds: 0.2 },
      stdout: "",
      problem: "timed out after 0.2 s",
    },
    {
      name: "a program that does not exist fails",
      event: "PreTool",
      stub: { command: ["/nonexistent/hook"] },
      stdout: "",
      problem: "could not start",
    },
    {
      name: "SessionStart cannot block",
      event: "SessionStart",
      stub: { exit: 2, stderr: "no" },
      stdout: "",
      problem: "SessionStart cannot block",
    },
    {
      name: "PostCompact cannot block",
      event: "PostCompact",
      stub: { stdout: block("no") },
      stdout: "",
      problem: "PostCompact cannot block",
    },
    {
      name: "PostTool cannot block with exit 2",
      event: "PostTool",
      stub: { exit: 2, stderr: "file too long" },
      stdout: "",
      problem: "PostTool cannot block",
    },
    {
      name: "PostTool cannot block with the block JSON",
      event: "PostTool",
      stub: { stdout: block("file too long") },
      stdout: "",
      problem: "PostTool cannot block",
    },
    {
      name: "the block JSON denies a PermissionRequest",
      event: "PermissionRequest",
      stub: { stdout: block(" not now ") },
      stdout: permissionDenied("not now"),
      problem: null,
    },
    {
      name: "PermissionRequest cannot add context",
      event: "PermissionRequest",
      stub: { stdout: context("note") },
      stdout: "",
      problem: "PermissionRequest cannot add context",
    },
    {
      name: "PreTool cannot add context",
      event: "PreTool",
      stub: { stdout: context("note") },
      stdout: "",
      problem: "PreTool cannot add context",
    },
    {
      name: "Stop cannot add context",
      event: "Stop",
      stub: { stdout: context("note") },
      stdout: "",
      problem: "Stop cannot add context",
    },
  ])("$name", async ({ event, stub, stdout, problem }) => {
    const sandbox = makeSandbox([{ events: [event], ...stub }]);
    const [nativeEvent, payload] = NATIVE[event];

    expect(await sandbox.call("claude", nativeEvent, payload)).toBe(stdout);

    expect(sandbox.errors()).toMatchObject(
      problem === null
        ? []
        : [
            {
              time: expect.stringMatching(/^20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/),
              hook: "stub0",
              event,
              agent: "claude",
              session_id: claude.stop.session_id,
              problem: expect.stringContaining(problem),
            },
          ],
    );
  });

  it("joins the reasons of every block, and the contexts when no hook blocks", async () => {
    const blocked = makeSandbox([
      { events: ["PreTool"], exit: 2, stderr: "reason one" },
      { events: ["PreTool"], exit: 3, stderr: "crashed" },
      { events: ["PreTool"], stdout: block("reason two") },
    ]);
    expect(await blocked.call("codex", "PreToolUse", recorded.codex.preToolUseShell)).toBe(
      denied("reason one\n\nreason two"),
    );
    expect(blocked.errors()).toMatchObject([{ hook: "stub1", problem: "exit code 3: crashed" }]);

    const informed = makeSandbox([
      { events: ["SessionStart"], stdout: context("first") },
      { events: ["SessionStart"], stdout: "not json" },
      { events: ["SessionStart"], stdout: context("second") },
    ]);
    expect(await informed.call("codex", "SessionStart", recorded.codex.sessionStart)).toBe(
      addedContext("SessionStart", "first\n\nsecond"),
    );
  });

  it("keeps a character whose bytes reach the runner in two parts, in a context on stdout", async () => {
    const sandbox = makeSandbox([splitWrite("SessionStart", "stdout", context("é"), 0)]);

    expect(await sandbox.call("claude", "SessionStart", recorded.claude.sessionStart)).toBe(
      addedContext("SessionStart", "é"),
    );
  });

  it("keeps a character whose bytes reach the runner in two parts, in a reason on stderr", async () => {
    const sandbox = makeSandbox([splitWrite("PreTool", "stderr", "é refused", 2)]);

    expect(await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell)).toBe(
      denied("é refused"),
    );
  });

  it("fails a hook whose stdout is over 1 MiB, also when it is fewer characters", async () => {
    const reply = 'JSON.stringify({ decision: "block", reason: "é".repeat(600_000) })';
    const sandbox = makeSandbox([
      { events: ["PreTool"], command: [process.execPath, "-e", `process.stdout.write(${reply})`] },
    ]);

    expect(await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell)).toBe("");
    expect(sandbox.errors()).toMatchObject([{ hook: "stub0", problem: "stdout over 1048576 bytes" }]);
  });

  it("blocks with the reason on stderr at exit 2, also when stdout is over 1 MiB", async () => {
    const script = `process.stdout.write("x".repeat(2 * 1024 * 1024));
process.stderr.write("build is protected");
process.exitCode = 2;`;
    const sandbox = makeSandbox([{ events: ["PreTool"], command: [process.execPath, "-e", script] }]);

    expect(await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell)).toBe(
      denied("build is protected"),
    );
    expect(sandbox.errors()).toEqual([]);
  });

  it("keeps Claude context up to 10,000 characters inline without writing a handoff file", async () => {
    const sandbox = makeSandbox([
      { events: ["SessionStart"], stdout: context("x".repeat(5000)) },
      { events: ["SessionStart"], stdout: context("y".repeat(4998)) },
    ]);

    const answer = JSON.parse(
      await sandbox.call("claude", "SessionStart", recorded.claude.sessionStart),
    );

    const text: string = answer.hookSpecificOutput.additionalContext;
    expect(text).toHaveLength(10_000);
    expect(text).toBe(`${"x".repeat(5000)}\n\n${"y".repeat(4998)}`);
    expect(NodeFS.existsSync(NodePath.join(sandbox.home, ".agentkit", "state", "context"))).toBe(
      false,
    );
  });

  it("writes a private handoff file when Claude context exceeds 10,000 characters", async () => {
    const first = "x".repeat(6000);
    const second = "y".repeat(6000);
    const full = `${first}\n\n${second}`;
    const sandbox = makeSandbox([
      { events: ["SessionStart"], stdout: context(first) },
      { events: ["SessionStart"], stdout: context(second) },
    ]);

    const answer = JSON.parse(
      await sandbox.call("claude", "SessionStart", recorded.claude.sessionStart),
    );

    const text: string = answer.hookSpecificOutput.additionalContext;
    expect(text.length).toBeLessThanOrEqual(10_000);
    expect(text.startsWith(`${first}\n\nyyy`)).toBe(true);
    const match = text.match(/full context written to ([^\s]+)\. Read that file for the rest\.\]$/);
    expect(match).not.toBeNull();
    const handoffFile = match?.[1] ?? "";
    expect(handoffFile.startsWith(NodePath.join(sandbox.home, ".agentkit", "state", "context"))).toBe(
      true,
    );
    expect(NodeFS.readFileSync(handoffFile, "utf8")).toBe(full);
    expect(NodeFS.statSync(handoffFile).mode & 0o777).toBe(0o600);
    expect(NodeFS.statSync(NodePath.dirname(handoffFile)).mode & 0o777).toBe(0o700);
  });

  it("keeps 12,002-character context inline on Codex and agy, and hands off above 64,000", async () => {
    const medium = makeSandbox([
      { events: ["SessionStart"], stdout: context("a".repeat(6000)) },
      { events: ["SessionStart"], stdout: context("b".repeat(6000)) },
    ]);

    const codexMedium = JSON.parse(
      await medium.call("codex", "SessionStart", recorded.codex.sessionStart),
    );
    expect(codexMedium.hookSpecificOutput.additionalContext).toBe(`${"a".repeat(6000)}\n\n${"b".repeat(6000)}`);

    const agyMedium = JSON.parse(
      await medium.call("agy", "SessionStart", recorded.agy.sessionStart),
    );
    expect(agyMedium.injectSteps[0].systemMessage.systemMessage).toBe(
      `${"a".repeat(6000)}\n\n${"b".repeat(6000)}`,
    );

    const hugeFirst = "m".repeat(35_000);
    const hugeSecond = "n".repeat(35_000);
    const huge = makeSandbox([
      { events: ["SessionStart"], stdout: context(hugeFirst) },
      { events: ["SessionStart"], stdout: context(hugeSecond) },
    ]);
    const codexHuge = JSON.parse(
      await huge.call("codex", "SessionStart", recorded.codex.sessionStart),
    );
    const text: string = codexHuge.hookSpecificOutput.additionalContext;
    expect(text.length).toBeLessThanOrEqual(64_000);
    const match = text.match(/full context written to ([^\s]+)\. Read that file for the rest\.\]$/);
    expect(match).not.toBeNull();
    const handoffFile = match?.[1] ?? "";
    expect(handoffFile.startsWith(NodePath.join(huge.home, ".agentkit", "state", "context"))).toBe(
      true,
    );
    expect(NodeFS.readFileSync(handoffFile, "utf8")).toBe(`${hugeFirst}\n\n${hugeSecond}`);
  });

  it("does not split a UTF-16 surrogate pair at the handoff slice boundary for either parity", async () => {
    for (const payload of ["😀".repeat(6000), `a${"😀".repeat(6000)}`]) {
      const sandbox = makeSandbox([{ events: ["SessionStart"], stdout: context(payload) }]);
      const answer = JSON.parse(
        await sandbox.call("claude", "SessionStart", recorded.claude.sessionStart),
      );
      const text: string = answer.hookSpecificOutput.additionalContext;
      expect(text.length).toBeLessThanOrEqual(10_000);
      expect(/[\ud800-\udfff]/.test(text.replace(/[\ud800-\udbff][\udc00-\udfff]/g, ""))).toBe(false);
      const match = text.match(/full context written to ([^\s]+)\. Read that file for the rest\.\]$/);
      expect(match).not.toBeNull();
      expect(NodeFS.readFileSync(match?.[1] ?? "", "utf8")).toBe(payload);
    }
  });
});
