import { describe, expect, it } from "vitest";

import type { Agent } from "../../abstract/hooks.ts";
import {
  type HookStub as Stub,
  deniedPreTool,
  makeHookSandbox,
  permissionDenied,
  recorded,
  useTempFolder,
} from "./kit.ts";

const tempFolder = useTempFolder();
const makeSandbox = (stubs: ReadonlyArray<Stub> = []) => makeHookSandbox(tempFolder, stubs);

const nativeToolCall = (agent: Agent, name: string, args: object): object =>
  agent === "agy"
    ? { ...recorded.agy.preToolUseShell, toolCall: { id: "call_1", name, args } }
    : { ...recorded[agent].preToolUseShell, tool_name: name, tool_input: args };

const toolCallFields = (event: Record<string, unknown> | undefined) => {
  const {
    agent: _agent,
    launch: _launch,
    automated: _automated,
    session_id: _session,
    transcript_path: _transcript,
    cwd: _cwd,
    event: _event,
    ...call
  } = event ?? {};
  return call;
};

describe("t3-code/tool_call proxy unwrapping", () => {
  it.each<{
    label: string;
    agent: Agent;
    name: string;
    args: object;
    expected: object;
  }>([
    {
      label: "agy call_mcp_tool object arguments",
      agent: "agy",
      name: "call_mcp_tool",
      args: {
        ServerName: "t3-code",
        ToolName: "tool_call",
        Arguments: {
          name: "pull_request_create",
          arguments: { title: "Fix", environmentId: "vps-1" },
        },
      },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "pull_request_create",
        tool_input: { title: "Fix", environmentId: "vps-1" },
      },
    },
    {
      label: "agy call_mcp_tool JSON string arguments with whitespace-padded name",
      agent: "agy",
      name: "call_mcp_tool",
      args: {
        ServerName: "t3-code",
        ToolName: "tool_call",
        Arguments: '{"name":" pull_request_create\\n","arguments":{"title":"Fix"}}',
      },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "pull_request_create",
        tool_input: { title: "Fix" },
      },
    },
    {
      label: "agy call_mcp_tool with omitted inner arguments",
      agent: "agy",
      name: "call_mcp_tool",
      args: {
        ServerName: "t3-code",
        ToolName: "tool_call",
        Arguments: { name: "t3_environment_read" },
      },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "t3_environment_read",
        tool_input: {},
      },
    },
    {
      label: "agy eager mcp_t3-code_tool_call",
      agent: "agy",
      name: "mcp_t3-code_tool_call",
      args: {
        name: "pull_request_create",
        arguments: { title: "Eager" },
        toolSummary: "Create PR",
      },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "pull_request_create",
        tool_input: { title: "Eager" },
      },
    },
    {
      label: "claude mcp__t3-code__tool_call",
      agent: "claude",
      name: "mcp__t3-code__tool_call",
      args: { name: "pull_request_create", arguments: { title: "Claude" } },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "pull_request_create",
        tool_input: { title: "Claude" },
      },
    },
    {
      label: "codex mcp__t3-code__tool_call",
      agent: "codex",
      name: "mcp__t3-code__tool_call",
      args: { name: "pull_request_create", arguments: { title: "Codex" } },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "pull_request_create",
        tool_input: { title: "Codex" },
      },
    },
    {
      label: "nested tool_call stays un-unwrapped",
      agent: "agy",
      name: "call_mcp_tool",
      args: {
        ServerName: "t3-code",
        ToolName: "tool_call",
        Arguments: { name: "tool_call", arguments: { name: "pull_request_create" } },
      },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "tool_call",
        tool_input: { name: "tool_call", arguments: { name: "pull_request_create" } },
      },
    },
    {
      label: "tool_search via tool_call stays un-unwrapped",
      agent: "agy",
      name: "call_mcp_tool",
      args: {
        ServerName: "t3-code",
        ToolName: "tool_call",
        Arguments: { name: "tool_search", arguments: { query: "pr" } },
      },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "tool_call",
        tool_input: { name: "tool_search", arguments: { query: "pr" } },
      },
    },
    {
      label: "non-object inner arguments stays un-unwrapped",
      agent: "agy",
      name: "call_mcp_tool",
      args: {
        ServerName: "t3-code",
        ToolName: "tool_call",
        Arguments: { name: "pull_request_create", arguments: null },
      },
      expected: {
        tool_class: "mcp",
        server: "t3-code",
        tool: "tool_call",
        tool_input: { name: "pull_request_create", arguments: null },
      },
    },
    {
      label: "other MCP server tool_call is untouched",
      agent: "agy",
      name: "call_mcp_tool",
      args: {
        ServerName: "docs",
        ToolName: "tool_call",
        Arguments: { name: "search", arguments: { query: "hooks" } },
      },
      expected: {
        tool_class: "mcp",
        server: "docs",
        tool: "tool_call",
        tool_input: { name: "search", arguments: { query: "hooks" } },
      },
    },
  ])("$label", async ({ agent, name, args, expected }) => {
    const sandbox = makeSandbox([{ events: ["PreTool"] }]);

    await sandbox.call(agent, "PreToolUse", nativeToolCall(agent, name, args));

    expect(toolCallFields(sandbox.received().at(-1))).toEqual(expected);
    expect(sandbox.errors()).toEqual([]);
  });

  it("blocks proxied pull_request_create across PreTool and PermissionRequest and delivers unwrapped PostTool", async () => {
    const blockScript =
      'input=$(cat); case "$input" in *\'"server":"t3-code"\'*\'"tool":"pull_request_create"\'*) echo blocked >&2; exit 2 ;; esac';
    const sandbox = makeSandbox([
      {
        events: ["PreTool", "PermissionRequest"],
        toolClasses: ["mcp"],
        command: ["/bin/sh", "-c", blockScript],
      },
      { events: ["PostTool"], toolClasses: ["mcp"] },
    ]);

    expect(
      await sandbox.call(
        "agy",
        "PreToolUse",
        nativeToolCall("agy", "call_mcp_tool", {
          ServerName: "t3-code",
          ToolName: "tool_call",
          Arguments: { name: "pull_request_create", arguments: { title: "Upstream PR" } },
        }),
      ),
    ).toBe('{"decision":"deny","reason":"blocked"}');

    expect(
      await sandbox.call(
        "claude",
        "PreToolUse",
        nativeToolCall("claude", "mcp__t3-code__tool_call", {
          name: "pull_request_create",
          arguments: { title: "Claude PR" },
        }),
      ),
    ).toBe(deniedPreTool("blocked"));

    expect(
      await sandbox.call(
        "claude",
        "PermissionRequest",
        {
          ...nativeToolCall("claude", "mcp__t3-code__tool_call", {
            name: "pull_request_create",
            arguments: { title: "Claude PR" },
          }),
          hook_event_name: "PermissionRequest",
        },
      ),
    ).toBe(permissionDenied("blocked"));

    expect(
      await sandbox.call("agy", "PostToolUse", {
        ...recorded.agy.postToolUseEdit,
        toolCall: {
          id: "call_post_1",
          name: "call_mcp_tool",
          args: {
            ServerName: "t3-code",
            ToolName: "tool_call",
            Arguments: { name: "pull_request_merge", arguments: { prNumber: 7 } },
          },
        },
      }),
    ).toBe("{}");

    expect(sandbox.received(1)).toMatchObject([
      {
        agent: "agy",
        event: "PostTool",
        tool_class: "mcp",
        server: "t3-code",
        tool: "pull_request_merge",
        tool_input: { prNumber: 7 },
      },
    ]);
    expect(sandbox.errors()).toEqual([]);
  });
});
