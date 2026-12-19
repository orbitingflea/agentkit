import { describe, expect, it } from "vitest";

import type { Agent } from "../../abstract/hooks.ts";
import {
  AGENTS,
  ALL_EVENTS,
  type HookStub as Stub,
  addedContext,
  blockOutput as block,
  contextOutput as context,
  deniedPreTool as denied,
  makeHookSandbox,
  named,
  permissionDenied,
  recorded,
  useTempFolder,
} from "./kit.ts";

const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeSandbox = (stubs: ReadonlyArray<Stub> = []) => makeHookSandbox(tempFolder, stubs);

const claudeLikeCases = (agent: "claude" | "codex") => {
  const payloads = recorded[agent];
  return [
    {
      name: `${agent}: SessionStart context reaches a new session`,
      nativeEvent: "SessionStart",
      payload: payloads.sessionStart,
      stubs: [{ events: ["SessionStart"], stdout: context("house rules") }],
      stdout: addedContext("SessionStart", "house rules"),
      received: { event: "SessionStart" },
    },
    {
      name: `${agent}: a cleared session is a new session`,
      nativeEvent: "SessionStart",
      payload: { ...payloads.sessionStart, source: "clear" },
      stubs: [{ events: ["SessionStart"], stdout: context("house rules") }],
      stdout: addedContext("SessionStart", "house rules"),
      received: { event: "SessionStart" },
    },
    {
      name: `${agent}: a compaction fires PostCompact and not SessionStart`,
      nativeEvent: "SessionStart",
      payload: payloads.sessionStartAfterCompaction,
      stubs: [
        { events: ["PostCompact"], stdout: context("rules again") },
        { events: ["SessionStart"], stdout: context("must not run") },
      ],
      stdout: addedContext("SessionStart", "rules again"),
      received: { event: "PostCompact" },
    },
    {
      name: `${agent}: a resumed session fires SessionStart`,
      nativeEvent: "SessionStart",
      payload: { ...payloads.sessionStart, source: "resume" },
      stubs: [{ events: ["SessionStart"], stdout: context("welcome back") }],
      stdout: addedContext("SessionStart", "welcome back"),
      received: { event: "SessionStart" },
    },
    {
      name: `${agent}: an unknown SessionStart source fires nothing`,
      nativeEvent: "SessionStart",
      payload: { ...payloads.sessionStart, source: "unknown_source" },
      stubs: [{ events: ALL_EVENTS, stdout: context("must not run") }],
      stdout: "",
      received: null,
    },
    {
      name: `${agent}: PromptSubmit context`,
      nativeEvent: "UserPromptSubmit",
      payload: payloads.userPromptSubmit,
      stubs: [{ events: ["PromptSubmit"], stdout: context("today is Monday") }],
      stdout: addedContext("UserPromptSubmit", "today is Monday"),
      received: { event: "PromptSubmit", prompt: payloads.userPromptSubmit.prompt },
    },
    {
      name: `${agent}: PreTool deny for a shell call`,
      nativeEvent: "PreToolUse",
      payload: payloads.preToolUseShell,
      stubs: [{ events: ["PreTool"], toolClasses: ["shell"], exit: 2, stderr: "refused" }],
      stdout: denied("refused"),
      received: {
        event: "PreTool",
        tool_class: "shell",
        command: payloads.preToolUseShell.tool_input.command,
      },
    },
    {
      name: `${agent}: PermissionRequest deny for a shell call`,
      nativeEvent: "PermissionRequest",
      payload: { ...payloads.preToolUseShell, hook_event_name: "PermissionRequest" },
      stubs: [
        { events: ["PermissionRequest"], toolClasses: ["shell"], exit: 2, stderr: "refused" },
        { events: ["PreTool"], exit: 2, stderr: "must not run" },
      ],
      stdout: permissionDenied("refused"),
      received: {
        event: "PermissionRequest",
        tool_class: "shell",
        command: payloads.preToolUseShell.tool_input.command,
      },
    },
    {
      name: `${agent}: PermissionRequest without a decision prints nothing`,
      nativeEvent: "PermissionRequest",
      payload: { ...payloads.preToolUseShell, hook_event_name: "PermissionRequest" },
      stubs: [{ events: ["PermissionRequest"] }],
      stdout: "",
      received: {
        event: "PermissionRequest",
        tool_class: "shell",
        command: payloads.preToolUseShell.tool_input.command,
      },
    },
    {
      name: `${agent}: a shell hook does not run for a file edit`,
      nativeEvent: "PreToolUse",
      payload: payloads.preToolUseEdit,
      stubs: [{ events: ["PreTool"], toolClasses: ["shell"], exit: 2, stderr: "refused" }],
      stdout: "",
      received: null,
    },
    {
      name: `${agent}: PostTool context, and no tool result for the hook`,
      nativeEvent: "PostToolUse",
      payload: payloads.postToolUseEdit,
      stubs: [{ events: ["PostTool"], toolClasses: ["edit"], stdout: context("file too long") }],
      stdout: addedContext("PostToolUse", "file too long"),
      received: {
        event: "PostTool",
        tool_class: "edit",
        files: named("/work/project/notes.txt"),
      },
    },
    {
      name: `${agent}: Stop block makes the agent go on`,
      nativeEvent: "Stop",
      payload: payloads.stop,
      stubs: [{ events: ["Stop"], stdout: block("reply is too long") }],
      stdout: block("reply is too long"),
      received: {
        event: "Stop",
        stop_hook_active: false,
        last_assistant_message: payloads.stop.last_assistant_message,
      },
    },
    {
      name: `${agent}: a hook without a decision prints nothing`,
      nativeEvent: "Stop",
      payload: payloads.stopAfterContinue,
      stubs: [{ events: ["Stop"] }],
      stdout: "",
      received: {
        event: "Stop",
        stop_hook_active: true,
        last_assistant_message: payloads.stopAfterContinue.last_assistant_message,
      },
    },
  ] as const;
};

describe("Claude and Codex translation", () => {
  it.each([...claudeLikeCases("claude"), ...claudeLikeCases("codex")])(
    "$name",
    async ({ name, nativeEvent, payload, stubs, stdout, received }) => {
      const sandbox = makeSandbox(stubs);
      const agent: Agent = name.startsWith("claude") ? "claude" : "codex";

      expect(await sandbox.call(agent, nativeEvent, payload)).toBe(stdout);

      expect(sandbox.received()).toEqual(
        received === null
          ? []
          : [
              {
                agent,
                launch: "interactive-cli",
                automated: false,
                session_id: payload.session_id,
                transcript_path: payload.transcript_path,
                cwd: sandbox.cwd,
                ...received,
              },
            ],
      );
      expect(sandbox.errors()).toEqual([]);
    },
  );

  it.each(AGENTS)(
    "%s passes transcript_path as an absolute path and omits it when missing or blank",
    async (agent) => {
      const sandbox = makeSandbox([{ events: ["PromptSubmit"] }]);
      const nativeEvent = agent === "agy" ? "PreInvocation" : "UserPromptSubmit";
      const key = agent === "agy" ? "transcriptPath" : "transcript_path";
      const basePayload =
        agent === "agy" ? recorded.agy.preInvocation : recorded[agent].userPromptSubmit;

      await sandbox.call(agent, nativeEvent, { ...basePayload, [key]: "logs/session.jsonl" });
      const { [key]: _removed, ...withoutTranscript } = basePayload as Record<string, unknown>;
      await sandbox.call(agent, nativeEvent, withoutTranscript);
      await sandbox.call(agent, nativeEvent, { ...basePayload, [key]: "   " });

      const events = sandbox.received();
      expect(events).toHaveLength(3);
      expect(events[0]?.transcript_path).toBe(NodePath.join(sandbox.cwd, "logs/session.jsonl"));
      expect(Object.hasOwn(events[1] ?? {}, "transcript_path")).toBe(false);
      expect(Object.hasOwn(events[2] ?? {}, "transcript_path")).toBe(false);
    },
  );
});
