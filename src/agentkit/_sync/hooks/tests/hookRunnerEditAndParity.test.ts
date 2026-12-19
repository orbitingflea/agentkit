import { describe, expect, it } from "vitest";

import type { Agent, HookEventName } from "../../abstract/hooks.ts";
import {
  AGENTS,
  type HookSandbox as Sandbox,
  type HookStub as Stub,
  addedContext,
  agyRefusal,
  blockOutput as block,
  contextOutput as context,
  deniedPreTool as denied,
  injected,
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

const patch = (...lines: ReadonlyArray<string>) =>
  ["*** Begin Patch", ...lines, "*** End Patch"].join("\n");

describe("the files of an edit call", () => {
  const TOOL_EVENTS: ReadonlyArray<HookEventName> = ["PreTool", "PermissionRequest", "PostTool"];
  const NATIVE_TOOL_EVENTS: Readonly<Record<string, string>> = {
    PreTool: "PreToolUse",
    PermissionRequest: "PermissionRequest",
    PostTool: "PostToolUse",
  };

  it.each<{ name: string; agent: Agent; tool: string; args: object; files: ReadonlyArray<string> }>([
    {
      name: "a Claude Write",
      agent: "claude",
      tool: "Write",
      args: { file_path: "a.txt", content: "new\n" },
      files: ["a.txt"],
    },
    {
      name: "a Claude Edit of an absolute path",
      agent: "claude",
      tool: "Edit",
      args: { file_path: "/abs/a.txt", old_string: "a", new_string: "b" },
      files: ["/abs/a.txt"],
    },
    {
      name: "a Claude MultiEdit",
      agent: "claude",
      tool: "MultiEdit",
      args: { file_path: "sub/a.txt", edits: [{ old_string: "a", new_string: "b" }] },
      files: ["sub/a.txt"],
    },
    {
      name: "a Claude NotebookEdit, which names its file notebook_path",
      agent: "claude",
      tool: "NotebookEdit",
      args: { notebook_path: "book.ipynb", cell_id: "c1", new_source: "print(2)" },
      files: ["book.ipynb"],
    },
    {
      name: "a Claude edit that names no file",
      agent: "claude",
      tool: "Edit",
      args: { old_string: "a", new_string: "b" },
      files: [],
    },
    {
      name: "a Claude edit with no arguments",
      agent: "claude",
      tool: "Write",
      args: {},
      files: [],
    },
    {
      name: "an agy write_file",
      agent: "agy",
      tool: "write_file",
      args: { Path: "a.txt", Content: "new\n" },
      files: ["a.txt"],
    },
    {
      name: "an agy write_to_file, which names its file TargetFile",
      agent: "agy",
      tool: "write_to_file",
      args: { TargetFile: "a.txt", CodeContent: "new\n" },
      files: ["a.txt"],
    },
    {
      name: "an agy edit_file that names two files, of which the first key in order counts",
      agent: "agy",
      tool: "edit_file",
      args: { FilePath: "b.txt", Path: "a.txt", Target: "x", Replacement: "y" },
      files: ["a.txt"],
    },
    {
      name: "an agy replace_file_content whose first key is blank",
      agent: "agy",
      tool: "replace_file_content",
      args: { Path: " ", AbsolutePath: "a.txt", TargetContent: "x", ReplacementContent: "y" },
      files: ["a.txt"],
    },
    {
      name: "an agy multi_replace_file_content of a notebook",
      agent: "agy",
      tool: "multi_replace_file_content",
      args: { NotebookPath: "book.ipynb", ReplacementChunks: [] },
      files: ["book.ipynb"],
    },
    {
      name: "an agy edit with no arguments",
      agent: "agy",
      tool: "write_file",
      args: {},
      files: [],
    },
    {
      name: "a Codex patch that adds, changes and deletes files",
      agent: "codex",
      tool: "apply_patch",
      args: {
        command: patch(
          "*** Add File: n.txt",
          "+one",
          "*** Update File: f.txt",
          "@@",
          "-a",
          "+b",
          "*** Delete File: gone.txt",
        ),
      },
      files: ["n.txt", "f.txt", "gone.txt"],
    },
    {
      name: "a Codex patch that moves a file, which names both paths",
      agent: "codex",
      tool: "apply_patch",
      args: {
        command: patch("*** Update File: src.txt", "*** Move to: dst/moved.txt", "@@", " x", "-y", "+z"),
      },
      files: ["src.txt", "dst/moved.txt"],
    },
    {
      name: "a Codex patch that names a file twice, which lists it once where it first stands",
      agent: "codex",
      tool: "apply_patch",
      args: {
        command: patch(
          "*** Add File: n.txt",
          "+one",
          "*** Delete File: sub/../a.txt",
          "*** Update File: n.txt",
          "@@",
          "-one",
          "+two",
          "*** Add File: a.txt",
          "+again",
        ),
      },
      files: ["n.txt", "a.txt"],
    },
    {
      name: "a Codex patch with CRLF line ends and white space after a path",
      agent: "codex",
      tool: "apply_patch",
      args: {
        command: patch("*** Update File: f.txt \t", "@@", "-a", "+b", "*** Delete File: gone.txt").replaceAll(
          "\n",
          "\r\n",
        ),
      },
      files: ["f.txt", "gone.txt"],
    },
    {
      name: "a Codex patch in Codex's heredoc form",
      agent: "codex",
      tool: "apply_patch",
      args: { command: `<<'EOF'\n${patch("*** Add File: a.txt", "+x")}\nEOF\n` },
      files: ["a.txt"],
    },
    {
      name: "a Codex patch whose headers are indented, which Codex reads outside an Update File hunk",
      agent: "codex",
      tool: "apply_patch",
      args: {
        command: patch("  *** Add File: g.txt", "+new", "\t*** Update File: f.txt", "@@", "-a", "+b"),
      },
      files: ["g.txt", "f.txt"],
    },
    {
      name: "a Codex Update File hunk with context lines that look like headers",
      agent: "codex",
      tool: "apply_patch",
      args: {
        command: patch(
          "*** Update File: f.txt",
          "@@",
          " *** Add File: context.txt",
          "  *** Move to: context.txt",
          "-a",
          "+b",
          "*** Delete File: gone.txt",
        ),
      },
      files: ["f.txt", "gone.txt"],
    },
    {
      name: "a Codex Update File hunk with the context line ` *** End Patch`, and a file after it",
      agent: "codex",
      tool: "apply_patch",
      args: {
        command: patch("*** Update File: f.txt", "@@", " *** End Patch", "-a", "+b", "*** Add File: b.md", "+x"),
      },
      files: ["f.txt", "b.md"],
    },
    {
      name: "a Codex header after U+0085, which is white space in Rust",
      agent: "codex",
      tool: "apply_patch",
      args: { command: patch("\u0085*** Add File: a.txt", "+x") },
      files: ["a.txt"],
    },
    {
      name: "a Codex header after U+FEFF, which is not white space in Rust",
      agent: "codex",
      tool: "apply_patch",
      args: { command: patch("\ufeff*** Add File: a.txt", "+x", "*** Add File: b.txt", "+y") },
      files: ["b.txt"],
    },
    {
      name: "a Codex patch that Codex refuses, which names the files of its headers",
      agent: "codex",
      tool: "apply_patch",
      args: { command: "*** Begin Patch\n*** Update File: f.txt\n@@\n-a\n+b\n" },
      files: ["f.txt"],
    },
    {
      name: "a Codex Move to outside an Update File hunk, and a header with no path",
      agent: "codex",
      tool: "apply_patch",
      args: { command: patch("*** Add File: a.txt", "+x", "*** Move to: b.txt", "*** Delete File:   ") },
      files: ["a.txt"],
    },
    {
      name: "a Codex patch with no command",
      agent: "codex",
      tool: "apply_patch",
      args: {},
      files: [],
    },
  ])("$name", async ({ agent, tool, args, files }) => {
    const sandbox = makeSandbox([{ events: TOOL_EVENTS }]);
    const expected = files.map((path) => ({ file_path: NodePath.resolve(sandbox.cwd, path) }));
    const events = TOOL_EVENTS.filter((event) => agent !== "agy" || event !== "PermissionRequest");

    for (const event of events) {
      for (const { file_path } of expected) {
        if (!file_path.startsWith(sandbox.root)) continue;
        if (NodeFS.existsSync(file_path)) NodeFS.rmSync(file_path);
        else {
          NodeFS.mkdirSync(NodePath.dirname(file_path), { recursive: true });
          NodeFS.writeFileSync(file_path, `before ${event}\n`);
        }
      }
      await sandbox.call(agent, NATIVE_TOOL_EVENTS[event] ?? "", {
        ...nativeToolCall(agent, tool, args),
        ...(agent === "agy" ? {} : { tool_use_id: "call_1" }),
      });
    }

    expect(sandbox.received().map(({ event, files }) => ({ event, files }))).toEqual(
      events.map((event) => ({ event, files: expected })),
    );
    expect(sandbox.errors()).toEqual([]);
    expect(
      NodeFS.existsSync(NodePath.join(sandbox.home, ".agentkit", "state")),
      "an edit call with a tool id keeps nothing in the state folder",
    ).toBe(false);
  });
});

describe("the same action on the three agents", () => {
  const mcpCall = { tool_class: "mcp", server: "docs", tool: "search", tool_input: { q: "x" } };

  it.each<{
    name: string;
    native: Readonly<Record<Agent, readonly [name: string, args: object]>>;
    expected: (cwd: string) => object;
  }>([
    {
      name: "a shell command",
      native: {
        claude: ["Bash", { command: "git status", description: "status" }],
        codex: ["Bash", { command: "git status" }],
        agy: ["run_command", { CommandLine: "git status", WaitMsBeforeAsync: 5000 }],
      },
      expected: () => ({ tool_class: "shell", command: "git status" }),
    },
    {
      name: "a file edit",
      native: {
        claude: ["Write", { file_path: "notes.txt", content: "alpha\n" }],
        codex: [
          "apply_patch",
          { command: "*** Begin Patch\n*** Add File: notes.txt\n+alpha\n*** End Patch\n" },
        ],
        agy: ["write_file", { Path: "notes.txt", Content: "alpha\n", Overwrite: true }],
      },
      expected: (cwd) => ({ tool_class: "edit", files: named(`${cwd}/notes.txt`) }),
    },
    {
      name: "an MCP call",
      native: {
        claude: ["mcp__docs__search", { q: "x" }],
        codex: ["mcp__docs__search", { q: "x" }],
        agy: ["mcp_docs_search", { q: "x", toolSummary: "Search" }],
      },
      expected: () => mcpCall,
    },
  ])("gives every hook the same event for $name", async ({ native, expected }) => {
    for (const agent of AGENTS) {
      const sandbox = makeSandbox([{ events: ["PreTool"] }]);
      expect(await toolCallFor(sandbox, agent, ...native[agent])).toEqual(expected(sandbox.cwd));
    }
  });

  it("fires PermissionRequest with the same event on Claude and Codex, and never on agy", async () => {
    const stubs: ReadonlyArray<Stub> = [
      { events: ["PermissionRequest"], exit: 2, stderr: "ask later" },
    ];
    for (const agent of ["claude", "codex"] as const) {
      const sandbox = makeSandbox(stubs);
      const payload = { ...recorded[agent].preToolUseEdit, hook_event_name: "PermissionRequest" };
      expect(await sandbox.call(agent, "PermissionRequest", payload)).toBe(
        permissionDenied("ask later"),
      );
      expect(sandbox.received()).toMatchObject([
        {
          event: "PermissionRequest",
          tool_class: "edit",
          files: [{ file_path: "/work/project/notes.txt" }],
        },
      ]);
    }
    const sandbox = makeSandbox(stubs);
    for (const nativeEvent of ["PreToolUse", "PermissionRequest"]) {
      expect(await sandbox.call("agy", nativeEvent, recorded.agy.preToolUseEdit)).toBe(
        nativeEvent === "PreToolUse" ? '{"decision":"allow"}' : "{}",
      );
    }
    expect(sandbox.received()).toEqual([]);
  });

  it.each<{
    name: string;
    stubs: ReadonlyArray<Stub>;
    outputs: Readonly<Record<Agent, string>>;
  }>([
    {
      name: "a refused prompt, which drops the context of the other hooks",
      stubs: [
        { events: ["PromptSubmit"], stdout: context("today is Monday") },
        { events: ["PromptSubmit"], exit: 2, stderr: "no secrets in prompts" },
        { events: ["PromptSubmit"], stdout: block("and no passwords") },
      ],
      outputs: {
        claude: block("no secrets in prompts\n\nand no passwords"),
        codex: block("no secrets in prompts\n\nand no passwords"),
        agy: agyRefusal("no secrets in prompts\n\nand no passwords"),
      },
    },
    {
      name: "two contexts for a prompt",
      stubs: [
        { events: ["PromptSubmit"], stdout: context("today is Monday") },
        { events: ["PromptSubmit"], stdout: context("it rains") },
      ],
      outputs: {
        claude: addedContext("UserPromptSubmit", "today is Monday\n\nit rains"),
        codex: addedContext("UserPromptSubmit", "today is Monday\n\nit rains"),
        agy: injected("today is Monday\n\nit rains"),
      },
    },
    {
      name: "hooks that all fail",
      stubs: [
        { events: ["PromptSubmit"], exit: 3, stderr: "crashed" },
        { events: ["PromptSubmit"], stdout: "{}" },
      ],
      outputs: { claude: "", codex: "", agy: "{}" },
    },
  ])("answers the same on every agent for $name", async ({ stubs, outputs }) => {
    for (const agent of AGENTS) {
      const sandbox = makeSandbox(stubs);
      const answer =
        agent === "agy"
          ? await sandbox.call("agy", "PreInvocation", recorded.agy.preInvocation)
          : await sandbox.call(agent, "UserPromptSubmit", recorded[agent].userPromptSubmit);
      expect(answer).toBe(outputs[agent]);
    }
  });
});
