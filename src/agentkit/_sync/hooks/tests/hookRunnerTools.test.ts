import { describe, expect, it } from "vitest";

import type { Agent, ToolClass } from "../../abstract/hooks.ts";
import {
  type HookSandbox as Sandbox,
  type HookStub as Stub,
  deniedPreTool as denied,
  makeHookSandbox,
  named,
  permissionDenied,
  recorded,
  useTempFolder,
} from "./kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeSandbox = (stubs: ReadonlyArray<Stub> = []) => makeHookSandbox(tempFolder, stubs);

const nativeToolCall = (agent: Agent, name: string, args: object): object =>
  agent === "agy"
    ? { ...recorded.agy.preToolUseShell, toolCall: { id: "call_1", name, args } }
    : { ...recorded[agent].preToolUseShell, tool_name: name, tool_input: args };

const sessionIdOf = (agent: Agent): string =>
  agent === "agy"
    ? recorded.agy.preToolUseShell.conversationId
    : recorded[agent].preToolUseShell.session_id;

/** The tool call fields of the PreTool event that a hook reads for one native tool call. */
const toolCallFor = async (
  sandbox: Sandbox,
  agent: Agent,
  name: string,
  args: object,
  extra: object = {},
): Promise<unknown> => {
  await sandbox.call(agent, "PreToolUse", { ...nativeToolCall(agent, name, args), ...extra });
  const event = sandbox.received().at(-1);
  expect(event).toMatchObject({
    agent,
    session_id: sessionIdOf(agent),
    cwd: sandbox.cwd,
    event: "PreTool",
  });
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

const PATCH = [
  "*** Begin Patch",
  "*** Add File: a.txt",
  "+alpha",
  "*** Update File: sub/b.txt",
  "*** Move to: /abs/c.txt",
  "*** Delete File: a.txt",
  "*** End Patch",
].join("\n");

describe("the tool call of an event", () => {
  it.each<{
    agent: Agent;
    name: string;
    args: object;
    expected: (cwd: string) => object;
  }>([
    {
      agent: "claude",
      name: "Bash",
      args: { command: "ls -la", description: "list" },
      expected: () => ({ tool_class: "shell", command: "ls -la" }),
    },
    {
      agent: "codex",
      name: "Bash",
      args: { command: "ls -la" },
      expected: () => ({ tool_class: "shell", command: "ls -la" }),
    },
    {
      agent: "agy",
      name: "run_command",
      args: { CommandLine: "ls -la", IsDaemon: false, toolSummary: "list" },
      expected: () => ({ tool_class: "shell", command: "ls -la" }),
    },
    {
      agent: "agy",
      name: "run_command",
      args: { command: "ls -la" },
      expected: () => ({ tool_class: "shell", command: "ls -la" }),
    },
    {
      agent: "claude",
      name: "Bash",
      args: { command: 7 },
      expected: () => ({ tool_class: "shell", command: "" }),
    },
    {
      agent: "claude",
      name: "Monitor",
      args: { command: "tail -f app.log", description: "watch", timeout_ms: 60000 },
      expected: () => ({ tool_class: "shell", command: "tail -f app.log" }),
    },
    {
      agent: "claude",
      name: "Monitor",
      args: { ws: { url: "ws://127.0.0.1:9/events" }, description: "watch", timeout_ms: 60000 },
      expected: () => ({ tool_class: "unknown", tool_name: "Monitor" }),
    },
    {
      agent: "claude",
      name: "Monitor",
      args: { command: 7, description: "watch" },
      expected: () => ({ tool_class: "unknown", tool_name: "Monitor" }),
    },
    {
      agent: "claude",
      name: "Write",
      args: { file_path: "notes.txt", content: "alpha" },
      expected: (cwd) => ({ tool_class: "edit", files: named(`${cwd}/notes.txt`) }),
    },
    {
      agent: "claude",
      name: "Edit",
      args: { file_path: "/abs/note ", old_string: "a", new_string: "b" },
      expected: () => ({ tool_class: "edit", files: named("/abs/note ") }),
    },
    {
      agent: "claude",
      name: "MultiEdit",
      args: { file_path: "sub/../a.txt", path: "a.txt" },
      expected: (cwd) => ({ tool_class: "edit", files: named(`${cwd}/a.txt`) }),
    },
    {
      agent: "claude",
      name: "NotebookEdit",
      args: { notebook_path: "book.ipynb" },
      expected: (cwd) => ({ tool_class: "edit", files: named(`${cwd}/book.ipynb`) }),
    },
    {
      agent: "claude",
      name: "Write",
      args: { file_path: "  ", content: "alpha" },
      expected: () => ({ tool_class: "edit", files: [] }),
    },
    {
      agent: "codex",
      name: "apply_patch",
      args: { command: PATCH },
      expected: (cwd) => ({
        tool_class: "edit",
        files: named(`${cwd}/a.txt`, `${cwd}/sub/b.txt`, "/abs/c.txt"),
      }),
    },
    {
      agent: "codex",
      name: "apply_patch",
      args: {},
      expected: () => ({ tool_class: "edit", files: [] }),
    },
    {
      agent: "agy",
      name: "write_file",
      args: { Path: "notes.txt", Content: "alpha" },
      expected: (cwd) => ({ tool_class: "edit", files: named(`${cwd}/notes.txt`) }),
    },
    {
      agent: "agy",
      name: "edit_file",
      args: { Path: "/abs/a.txt", FilePath: "/abs/b.txt", File: "/abs/a.txt" },
      expected: () => ({ tool_class: "edit", files: named("/abs/a.txt") }),
    },
    {
      agent: "agy",
      name: "write_to_file",
      args: { TargetFile: "/abs/a.txt" },
      expected: () => ({ tool_class: "edit", files: named("/abs/a.txt") }),
    },
    {
      agent: "agy",
      name: "replace_file_content",
      args: { TargetFile: "/abs/a.txt", SearchDirectory: "/abs/other" },
      expected: () => ({ tool_class: "edit", files: named("/abs/a.txt") }),
    },
    {
      agent: "agy",
      name: "multi_replace_file_content",
      args: { NotebookPath: "book.ipynb" },
      expected: (cwd) => ({ tool_class: "edit", files: named(`${cwd}/book.ipynb`) }),
    },
    {
      agent: "claude",
      name: "Read",
      args: { file_path: "a.txt", limit: 10 },
      expected: (cwd) => ({ tool_class: "read", file_path: `${cwd}/a.txt` }),
    },
    {
      agent: "agy",
      name: "view_file",
      args: { AbsolutePath: "/abs/a.txt" },
      expected: () => ({ tool_class: "read", file_path: "/abs/a.txt" }),
    },
    {
      agent: "agy",
      name: "read_file",
      args: { Path: "", AbsolutePath: " a.txt " },
      expected: (cwd) => ({ tool_class: "read", file_path: `${cwd}/ a.txt ` }),
    },
    {
      agent: "claude",
      name: "Read",
      args: {},
      expected: () => ({ tool_class: "unknown", tool_name: "Read" }),
    },
    {
      agent: "agy",
      name: "view_file",
      args: { AbsolutePath: "  " },
      expected: () => ({ tool_class: "unknown", tool_name: "view_file" }),
    },
    {
      agent: "claude",
      name: "mcp__docs__search",
      args: { query: "hooks" },
      expected: () => ({
        tool_class: "mcp",
        server: "docs",
        tool: "search",
        tool_input: { query: "hooks" },
      }),
    },
    {
      agent: "codex",
      name: "mcp__docs__search",
      args: { query: "hooks" },
      expected: () => ({
        tool_class: "mcp",
        server: "docs",
        tool: "search",
        tool_input: { query: "hooks" },
      }),
    },
    {
      agent: "agy",
      name: "call_mcp_tool",
      args: { ServerName: "docs", ToolName: "search", Arguments: { query: "hooks" } },
      expected: () => ({
        tool_class: "mcp",
        server: "docs",
        tool: "search",
        tool_input: { query: "hooks" },
      }),
    },
    {
      agent: "agy",
      name: "call_mcp_tool",
      args: { server_name: "docs", tool_name: "search", arguments: '{"query":"hooks"}' },
      expected: () => ({
        tool_class: "mcp",
        server: "docs",
        tool: "search",
        tool_input: { query: "hooks" },
      }),
    },
    {
      agent: "agy",
      name: "call_mcp_tool",
      args: { server: "docs", name: "search" },
      expected: () => ({ tool_class: "mcp", server: "docs", tool: "search", tool_input: {} }),
    },
    {
      agent: "agy",
      name: "mcp_docs_search_all",
      args: { query: "hooks", toolSummary: "Search the docs" },
      expected: () => ({
        tool_class: "mcp",
        server: "docs",
        tool: "search_all",
        tool_input: { query: "hooks" },
      }),
    },
    ...(
      [
        ["claude", "mcp__docs"],
        ["claude", "mcp__docs__"],
        ["claude", "mcp____search"],
        ["codex", "mcp__docs__search__all"],
        ["agy", "mcp_docs"],
        ["agy", "mcp_docs_"],
        ["agy", "mcp__search"],
        ["claude", "Grep"],
        ["claude", "Glob"],
        ["claude", "Agent"],
        ["claude", "Task"],
        ["claude", "Workflow"],
        ["codex", "spawn_agent"],
        ["codex", "send_input"],
        ["codex", "close_agent"],
        ["codex", "Write"],
        ["agy", "grep_search"],
        ["agy", "find_by_name"],
        ["agy", "list_dir"],
        ["agy", "invoke_subagent"],
        ["agy", "define_subagent"],
        ["agy", "manage_subagents"],
        ["agy", "send_message"],
        ["agy", "swarm"],
        ["agy", "Bash"],
        ["agy", "mcp__docs__search"],
      ] as const
    ).map(([agent, name]) => ({
      agent,
      name,
      args: { query: "hooks", file_path: "a.txt", Path: "a.txt" },
      expected: () => ({ tool_class: "unknown", tool_name: name }),
    })),
    ...[
      { ServerName: "docs" },
      { ToolName: "search" },
      { ServerName: "", ToolName: "search" },
      { ServerName: "docs", ToolName: "search", Arguments: "not json" },
      { ServerName: "docs", ToolName: "search", Arguments: "[1]" },
      { ServerName: "docs", ToolName: "search", Arguments: 5 },
    ].map((args) => ({
      agent: "agy" as const,
      name: "call_mcp_tool",
      args,
      expected: () => ({ tool_class: "unknown", tool_name: "call_mcp_tool" }),
    })),
  ])("$agent $name $args", async ({ agent, name, args, expected }) => {
    const sandbox = makeSandbox([{ events: ["PreTool"] }]);

    expect(await toolCallFor(sandbox, agent, name, args)).toEqual(expected(sandbox.cwd));
    expect(sandbox.errors()).toEqual([]);
  });

  const writeToolFile = (mcpDir: string, server: string, tool: string, properties: object) => {
    NodeFS.mkdirSync(NodePath.join(mcpDir, server), { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(mcpDir, server, `${tool}.json`),
      JSON.stringify({ name: tool, parameters: { type: "object", properties } }),
    );
  };
  const homeMcpDir = (sandbox: Sandbox): string =>
    NodePath.join(sandbox.home, ".gemini", "antigravity-cli", "mcp");

  it("splits an agy MCP tool name at the server folder that holds the tool file", async () => {
    const sandbox = makeSandbox([{ events: ["PreTool"] }]);
    writeToolFile(homeMcpDir(sandbox), "t3_code", "thread_read", { threadId: {} });
    writeToolFile(homeMcpDir(sandbox), "t3_code", "summarize", { toolSummary: {} });

    expect(
      await toolCallFor(sandbox, "agy", "mcp_t3_code_thread_read", {
        threadId: "1",
        toolSummary: "Read the thread",
      }),
    ).toEqual({
      tool_class: "mcp",
      server: "t3_code",
      tool: "thread_read",
      tool_input: { threadId: "1" },
    });
    expect(
      await toolCallFor(sandbox, "agy", "mcp_t3_code_summarize", { toolSummary: "short" }),
    ).toEqual({
      tool_class: "mcp",
      server: "t3_code",
      tool: "summarize",
      tool_input: { toolSummary: "short" },
    });
    expect(
      await toolCallFor(sandbox, "agy", "mcp_other_server_tool", { toolSummary: "x" }),
    ).toEqual({ tool_class: "mcp", server: "other", tool: "server_tool", tool_input: {} });
  });

  it("takes an agy MCP tool name that fits two servers as unknown", async () => {
    const sandbox = makeSandbox([{ events: ["PreTool"] }]);
    writeToolFile(homeMcpDir(sandbox), "a", "b_c", {});
    writeToolFile(homeMcpDir(sandbox), "a_b", "c", {});

    expect(await toolCallFor(sandbox, "agy", "mcp_a_b_c", {})).toEqual({
      tool_class: "unknown",
      tool_name: "mcp_a_b_c",
    });
  });

  it("reads the agy tool files next to the conversation's own data folder first", async () => {
    const sandbox = makeSandbox([{ events: ["PreTool"] }]);
    const appData = NodePath.join(sandbox.root, "appdata");
    writeToolFile(NodePath.join(appData, "mcp"), "my_docs", "search", {});
    writeToolFile(homeMcpDir(sandbox), "my", "docs_search", {});

    expect(
      await toolCallFor(
        sandbox,
        "agy",
        "mcp_my_docs_search",
        {},
        { artifactDirectoryPath: NodePath.join(appData, "brain", "conversation-1") },
      ),
    ).toEqual({ tool_class: "mcp", server: "my_docs", tool: "search", tool_input: {} });
    expect(await toolCallFor(sandbox, "agy", "mcp_my_docs_search", {})).toEqual({
      tool_class: "mcp",
      server: "my",
      tool: "docs_search",
      tool_input: {},
    });
  });
});

describe("a Claude Code Monitor call", () => {
  const monitorCall = (nativeEvent: string, args: object, extra: object = {}): object => ({
    ...nativeToolCall("claude", "Monitor", args),
    hook_event_name: nativeEvent,
    ...extra,
  });
  const command = { command: "pkill -f claude", description: "watch", timeout_ms: 60000 };
  const watch = { ws: { url: "ws://127.0.0.1:9/events" }, description: "watch", timeout_ms: 60000 };
  const shellStubs: ReadonlyArray<Stub> = [
    {
      events: ["PreTool", "PermissionRequest"],
      toolClasses: ["shell"],
      exit: 2,
      stderr: "refused",
    },
    { events: ["PostTool"], toolClasses: ["shell"] },
  ];

  it("with a command is refused by a shell rule, and reaches a PostTool shell rule", async () => {
    const sandbox = makeSandbox(shellStubs);

    expect(await sandbox.call("claude", "PreToolUse", monitorCall("PreToolUse", command))).toBe(
      denied("refused"),
    );
    expect(
      await sandbox.call("claude", "PermissionRequest", monitorCall("PermissionRequest", command)),
    ).toBe(permissionDenied("refused"));
    expect(
      await sandbox.call(
        "claude",
        "PostToolUse",
        monitorCall("PostToolUse", command, {
          tool_response: { taskId: "b1", timeoutMs: 60000, persistent: false },
        }),
      ),
    ).toBe("");
    const shellCall = { tool_class: "shell", command: "pkill -f claude" };
    expect(sandbox.received(0)).toMatchObject([
      { event: "PreTool", ...shellCall },
      { event: "PermissionRequest", ...shellCall },
    ]);
    expect(sandbox.received(1)).toMatchObject([{ event: "PostTool", ...shellCall }]);
    expect(sandbox.errors()).toEqual([]);
  });

  it("that watches a WebSocket runs no shell rule", async () => {
    const sandbox = makeSandbox(shellStubs);

    for (const nativeEvent of ["PreToolUse", "PermissionRequest", "PostToolUse"]) {
      expect(await sandbox.call("claude", nativeEvent, monitorCall(nativeEvent, watch))).toBe("");
    }
    expect(sandbox.received(0)).toEqual([]);
    expect(sandbox.received(1)).toEqual([]);
    expect(sandbox.errors()).toEqual([]);
  });
});
