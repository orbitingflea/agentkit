import { afterAll, describe, expect, it } from "vitest";

import type { Agent, AgentLaunch } from "../abstract/hooks.ts";
import { SetupHooks } from "./index.ts";
import { recorded } from "./tests/kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolders: Array<string> = [];

const tempFolder = (prefix: string): string => {
  const folder = NodeFS.realpathSync(NodeFS.mkdtempSync(`/tmp/${prefix}`));
  tempFolders.push(folder);
  return folder;
};

afterAll(() => {
  for (const folder of tempFolders.splice(0)) NodeFS.rmSync(folder, { recursive: true, force: true });
});

const CODEX_SESSION = recorded.codex.preToolUseShell.session_id;

interface T3DbData {
  readonly providerThreads?: ReadonlyArray<{
    readonly id: string;
    readonly threadId: string;
    readonly driver: string;
    readonly nativeId: string | null;
    readonly firstRunOrdinal?: number | null;
    readonly updatedAt?: string;
  }>;
  readonly runs?: ReadonlyArray<{
    readonly runId: string;
    readonly threadId: string;
    readonly ordinal: number;
    readonly providerThreadId: string | null;
    readonly status: string;
    readonly freshContext?: boolean;
    readonly userMessageId?: string;
  }>;
  readonly turnItems?: ReadonlyArray<{
    readonly id: string;
    readonly threadId: string;
    readonly runId: string | null;
    readonly ordinal: number;
    readonly type: string;
    readonly messageId?: string;
    readonly scheduledTaskId?: string;
  }>;
}

const writeT3State = (file: string, data: T3DbData): void => {
  const { DatabaseSync } = process.getBuiltinModule("node:sqlite");
  NodeFS.mkdirSync(NodePath.dirname(file), { recursive: true });
  const db = new DatabaseSync(file);
  db.exec(`
    CREATE TABLE orchestration_v2_projection_provider_threads (
      provider_thread_id TEXT PRIMARY KEY,
      thread_id TEXT,
      driver TEXT,
      status TEXT NOT NULL,
      first_run_ordinal INTEGER,
      updated_at TEXT NOT NULL,
      payload_json TEXT NOT NULL
    );
    CREATE TABLE orchestration_v2_projection_runs (
      run_id TEXT PRIMARY KEY,
      thread_id TEXT NOT NULL,
      ordinal INTEGER NOT NULL,
      provider_thread_id TEXT,
      status TEXT NOT NULL,
      payload_json TEXT NOT NULL
    );
    CREATE TABLE orchestration_v2_projection_turn_items (
      turn_item_id TEXT PRIMARY KEY,
      thread_id TEXT NOT NULL,
      run_id TEXT,
      ordinal INTEGER NOT NULL,
      type TEXT NOT NULL,
      payload_json TEXT NOT NULL
    );
  `);
  for (const row of data.providerThreads ?? []) {
    db.prepare(
      "INSERT INTO orchestration_v2_projection_provider_threads VALUES (?, ?, ?, ?, ?, ?, ?)",
    ).run(
      row.id,
      row.threadId,
      row.driver,
      "active",
      row.firstRunOrdinal ?? 1,
      row.updatedAt ?? new Date().toISOString(),
      JSON.stringify({
        nativeThreadRef: row.nativeId === null ? null : { nativeId: row.nativeId },
      }),
    );
  }
  for (const row of data.runs ?? []) {
    db.prepare("INSERT INTO orchestration_v2_projection_runs VALUES (?, ?, ?, ?, ?, ?)").run(
      row.runId,
      row.threadId,
      row.ordinal,
      row.providerThreadId,
      row.status,
      JSON.stringify({
        ...(row.freshContext ? { freshContext: true } : {}),
        ...(row.userMessageId === undefined ? {} : { userMessageId: row.userMessageId }),
      }),
    );
  }
  for (const row of data.turnItems ?? []) {
    db.prepare("INSERT INTO orchestration_v2_projection_turn_items VALUES (?, ?, ?, ?, ?, ?)").run(
      row.id,
      row.threadId,
      row.runId,
      row.ordinal,
      row.type,
      JSON.stringify({
        ...(row.messageId === undefined ? {} : { messageId: row.messageId }),
        ...(row.scheduledTaskId === undefined ? {} : { scheduledTaskId: row.scheduledTaskId }),
      }),
    );
  }
  db.close();
};

// Each hop runs the next program of HOP_CHAIN, so the runner sees the chain as its ancestors.
const HOP = `
const { spawnSync } = process.getBuiltinModule("node:child_process");
const [next, ...rest] = JSON.parse(process.env.HOP_CHAIN);
const run = spawnSync(next[0], next.slice(1), {
  input: process.env.HOP_INPUT,
  env: { ...process.env, HOP_CHAIN: JSON.stringify(rest) },
  encoding: "utf8",
});
process.stdout.write(run.stdout ?? "");
process.stderr.write(run.stderr ?? "");
process.exitCode = run.status ?? 1;
`;

const makeLaunchSandbox = () => {
  const root = tempFolder("agentkit-launch-");
  const home = NodePath.join(root, "home");
  const cwd = NodePath.join(root, "work");
  const bin = NodePath.join(root, "bin");
  const t3Base = NodePath.join(root, "t3");
  const serverEntry = NodePath.join(root, "t3code", "apps", "server", "src", "bin.ts");
  const captured = NodePath.join(root, "captured.jsonl");
  for (const folder of [cwd, bin, t3Base, NodePath.dirname(serverEntry)]) {
    NodeFS.mkdirSync(folder, { recursive: true });
  }
  NodeFS.writeFileSync(serverEntry, HOP);
  const report = SetupHooks(home);
  if ("refusedBecause" in report) throw new Error(report.refusedBecause);
  NodeFS.mkdirSync(NodePath.join(home, ".agentkit", "hooks"), { recursive: true });
  NodeFS.writeFileSync(
    NodePath.join(home, ".agentkit", "hooks", "capture.json"),
    JSON.stringify({
      events: ["SessionStart", "PreTool"],
      command: ["/bin/sh", "-c", 'cat >> "$1"; echo >> "$1"', "capture", captured],
    }),
  );
  const program = (name: string, ...args: ReadonlyArray<string>): ReadonlyArray<string> => {
    const path = NodePath.join(bin, name);
    if (!NodeFS.existsSync(path)) NodeFS.writeFileSync(path, HOP);
    return [process.execPath, path, ...args];
  };
  const t3Server = [process.execPath, serverEntry, "start", "--base-dir", t3Base];
  const nodeProxy = [process.execPath, "--input-type=module", "-e", `/* NodeChildProcessProxy */\n${HOP}`];
  const run = (
    agent: Agent,
    nativeEvent: string,
    payload: object,
    chain: ReadonlyArray<ReadonlyArray<string>>,
    env: Readonly<Record<string, string>>,
  ): Record<string, unknown> | undefined => {
    const runner = NodePath.join(home, ".agentkit", "hooks-runner", "agentkit-hooks-runner");
    const shell = ["/bin/sh", "-c", `"$0" run ${agent} ${nativeEvent}; exit $?`, runner];
    const [first = [], ...rest] = [...chain, shell];
    const cleanEnv: Record<string, string | undefined> = { ...process.env };
    delete cleanEnv.T3CODE_BASE_DIR;
    delete cleanEnv.T3CODE_THREAD_ID;
    delete cleanEnv.AGENTKIT_AUTOMATED;
    const result = NodeChildProcess.spawnSync(first[0] ?? "", first.slice(1), {
      env: {
        ...cleanEnv,
        ...env,
        HOP_CHAIN: JSON.stringify(rest),
        HOP_INPUT: JSON.stringify({ ...payload, cwd }),
      },
      encoding: "utf8",
    });
    expect(result.stderr).toBe("");
    const lines = NodeFS.existsSync(captured)
      ? NodeFS.readFileSync(captured, "utf8").split("\n").filter((line) => line.trim() !== "")
      : [];
    const last = lines.at(-1);
    return last === undefined ? undefined : JSON.parse(last);
  };
  return { root, home, cwd, t3Base, t3Server, nodeProxy, program, run };
};

type LaunchSandbox = ReturnType<typeof makeLaunchSandbox>;

describe("the launch of a hook event, from a real process tree", () => {
  const claudeTool = recorded.claude.preToolUseShell;
  const codexTool = recorded.codex.preToolUseShell;
  const agyTool = recorded.agy.preToolUseShell;

  it.each<{
    name: string;
    agent: Agent;
    nativeEvent?: string;
    payload: object;
    chain: (sandbox: LaunchSandbox) => ReadonlyArray<ReadonlyArray<string>>;
    env?: (sandbox: LaunchSandbox) => Readonly<Record<string, string>>;
    t3?: T3DbData;
    expected: { readonly launch: AgentLaunch; readonly t3_thread_id?: string };
  }>([
    {
      name: "claude in a terminal",
      agent: "claude",
      payload: claudeTool,
      chain: (s) => [s.program("claude")],
      expected: { launch: "interactive-cli" },
    },
    {
      name: "claude.exe -p",
      agent: "claude",
      payload: claudeTool,
      chain: (s) => [s.program("claude.exe", "-p", "hi")],
      expected: { launch: "headless-cli" },
    },
    {
      name: "claude -p from a T3 thread's shell",
      agent: "claude",
      payload: claudeTool,
      chain: (s) => [s.t3Server, s.program("claude", "--input-format", "stream-json"), s.program("claude", "-p", "hi")],
      env: (s) => ({ T3CODE_BASE_DIR: s.t3Base, T3CODE_THREAD_ID: "thread-1" }),
      expected: { launch: "headless-cli" },
    },
    {
      name: "spoofed codex app-server inside a T3 tool shell never claims T3 thread",
      agent: "codex",
      payload: codexTool,
      chain: (s) => [
        s.t3Server,
        s.nodeProxy,
        s.program("claude", "--input-format", "stream-json"),
        s.program("codex", "app-server"),
      ],
      env: (s) => ({ T3CODE_BASE_DIR: s.t3Base, T3CODE_THREAD_ID: "thread-outer" }),
      t3: {
        providerThreads: [{ id: "pt-c", threadId: "thread-c", driver: "codex", nativeId: CODEX_SESSION }],
      },
      expected: { launch: "headless-cli" },
    },
    {
      name: "a T3 thread of claude via NodeChildProcessProxy -> bin.ts",
      agent: "claude",
      payload: claudeTool,
      chain: (s) => [s.t3Server, s.nodeProxy, s.program("claude", "--input-format", "stream-json")],
      env: (s) => ({ T3CODE_BASE_DIR: s.t3Base, T3CODE_THREAD_ID: "thread-1" }),
      expected: { launch: "t3-thread", t3_thread_id: "thread-1" },
    },
    {
      name: "a T3 delegate of claude",
      agent: "claude",
      payload: claudeTool,
      chain: (s) => [s.t3Server, s.program("claude", "--input-format", "stream-json")],
      env: (s) => ({ T3CODE_BASE_DIR: s.t3Base, T3CODE_THREAD_ID: "thread:delegated-task:1" }),
      expected: { launch: "t3-delegate", t3_thread_id: "thread:delegated-task:1" },
    },
    {
      name: "a T3 thread of codex via shared codex app-server and read-only DB lookup",
      agent: "codex",
      payload: codexTool,
      chain: (s) => [s.t3Server, s.nodeProxy, s.program("codex", "app-server")],
      env: (s) => ({ T3CODE_BASE_DIR: s.t3Base }),
      t3: {
        providerThreads: [{ id: "pt-c", threadId: "thread-c", driver: "codex", nativeId: CODEX_SESSION }],
      },
      expected: { launch: "t3-thread", t3_thread_id: "thread-c" },
    },
    {
      name: "a T3 delegate of agy via NodeChildProcessProxy -> bin.ts",
      agent: "agy",
      payload: agyTool,
      chain: (s) => [s.t3Server, s.nodeProxy, s.program("agy", "acp")],
      env: (s) => ({ T3CODE_BASE_DIR: s.t3Base, T3CODE_THREAD_ID: "thread:delegated-task:7" }),
      expected: { launch: "t3-delegate", t3_thread_id: "thread:delegated-task:7" },
    },
    {
      name: "claude under claude-agent-acp",
      agent: "claude",
      payload: claudeTool,
      chain: (s) => [s.program("claude-agent-acp"), s.program("claude")],
      expected: { launch: "acp" },
    },
    {
      name: "a claude subagent",
      agent: "claude",
      payload: { ...claudeTool, agent_id: "a1", agent_type: "Explore" },
      chain: (s) => [s.program("claude")],
      expected: { launch: "subagent" },
    },
    {
      name: "codex in a terminal",
      agent: "codex",
      payload: codexTool,
      chain: (s) => [s.program("codex")],
      expected: { launch: "interactive-cli" },
    },
    {
      name: "codex exec",
      agent: "codex",
      payload: codexTool,
      chain: (s) => [s.program("codex", "exec", "hi")],
      expected: { launch: "headless-cli" },
    },
    {
      name: "codex-acp",
      agent: "codex",
      payload: codexTool,
      chain: (s) => [s.program("codex-acp")],
      expected: { launch: "acp" },
    },
    {
      name: "agy in a terminal",
      agent: "agy",
      payload: agyTool,
      chain: (s) => [s.program("agy")],
      expected: { launch: "interactive-cli" },
    },
    {
      name: "agy -p",
      agent: "agy",
      payload: agyTool,
      chain: (s) => [s.program("agy", "-p", "hi")],
      expected: { launch: "headless-cli" },
    },
    {
      name: "agy acp outside T3",
      agent: "agy",
      payload: agyTool,
      chain: (s) => [s.program("agy", "acp")],
      expected: { launch: "acp" },
    },
    {
      name: "an agy subagent",
      agent: "agy",
      payload: { ...agyTool, parentConversationId: "c0" },
      chain: (s) => [s.program("agy")],
      expected: { launch: "subagent" },
    },
  ])("$name", (row) => {
    const { agent, nativeEvent = "PreToolUse", payload, chain, env, t3, expected } = row;
    const sandbox = makeLaunchSandbox();
    if (t3 !== undefined) {
      writeT3State(NodePath.join(sandbox.t3Base, "userdata", "statev2.sqlite"), t3);
    }

    const event = sandbox.run(agent, nativeEvent, payload, chain(sandbox), env?.(sandbox) ?? {});

    expect(event).toMatchObject({ agent, launch: expected.launch });
    expect(event?.t3_thread_id).toBe(expected.t3_thread_id);
    expect("t3_thread_id" in (event ?? {})).toBe(expected.t3_thread_id !== undefined);
    expect("t3_base_dir" in (event ?? {})).toBe(false);
  });

  it("preserves T3 thread attribution when programmatic RunHooks is called from a custom Node script", () => {
    const sandbox = makeLaunchSandbox();
    const callerScript = NodePath.join(sandbox.root, "custom-caller.mjs");
    const hooksIndex = NodePath.join(import.meta.dirname, "index.ts");
    NodeFS.writeFileSync(
      callerScript,
      `import { RunHooks } from ${JSON.stringify(hooksIndex)};\n` +
        `const out = await RunHooks("claude", "PreToolUse", process.env.HOP_INPUT, ${JSON.stringify(sandbox.home)});\n` +
        `process.stdout.write(out);\n`,
    );
    const [first = [], ...rest] = [
      sandbox.t3Server,
      sandbox.nodeProxy,
      sandbox.program("claude", "--input-format", "stream-json"),
      [process.execPath, callerScript],
    ];
    const cleanEnv: Record<string, string | undefined> = { ...process.env };
    delete cleanEnv.T3CODE_BASE_DIR;
    delete cleanEnv.T3CODE_THREAD_ID;
    delete cleanEnv.AGENTKIT_AUTOMATED;
    const result = NodeChildProcess.spawnSync(first[0] ?? "", first.slice(1), {
      env: {
        ...cleanEnv,
        T3CODE_BASE_DIR: sandbox.t3Base,
        T3CODE_THREAD_ID: "thread-programmatic-api",
        HOP_CHAIN: JSON.stringify(rest),
        HOP_INPUT: JSON.stringify({ ...claudeTool, cwd: sandbox.cwd }),
      },
      encoding: "utf8",
    });
    expect(result.stderr).toBe("");
    const captured = NodePath.join(sandbox.root, "captured.jsonl");
    const lines = NodeFS.readFileSync(captured, "utf8").split("\n").filter((l) => l.trim() !== "");
    const event = JSON.parse(lines.at(-1)!);
    expect(event).toMatchObject({
      agent: "claude",
      launch: "t3-thread",
      t3_thread_id: "thread-programmatic-api",
    });
  });

  it("does not change the T3 state database", () => {
    const sandbox = makeLaunchSandbox();
    const file = NodePath.join(sandbox.t3Base, "userdata", "statev2.sqlite");
    writeT3State(file, {
      providerThreads: [{ id: "pt-c", threadId: "thread-c", driver: "codex", nativeId: CODEX_SESSION }],
    });
    const before = NodeFS.readdirSync(NodePath.dirname(file)).map((name) => {
      const path = NodePath.join(NodePath.dirname(file), name);
      return [name, NodeFS.readFileSync(path).toString("base64")];
    });

    sandbox.run(
      "codex",
      "PreToolUse",
      codexTool,
      [sandbox.t3Server, sandbox.nodeProxy, sandbox.program("codex", "app-server")],
      { T3CODE_BASE_DIR: sandbox.t3Base },
    );

    const after = NodeFS.readdirSync(NodePath.dirname(file)).map((name) => {
      const path = NodePath.join(NodePath.dirname(file), name);
      return [name, NodeFS.readFileSync(path).toString("base64")];
    });
    expect(after).toEqual(before);
  });

  it("keeps headless-cli launch distinct from AGENTKIT_AUTOMATED", () => {
    const sandbox = makeLaunchSandbox();
    const normal = sandbox.run(
      "claude",
      "PreToolUse",
      claudeTool,
      [sandbox.program("claude", "-p", "hi")],
      {},
    );
    const automated = sandbox.run(
      "claude",
      "PreToolUse",
      claudeTool,
      [sandbox.program("claude", "-p", "hi")],
      { AGENTKIT_AUTOMATED: "1" },
    );

    expect(normal).toMatchObject({ launch: "headless-cli", automated: false });
    expect(automated).toMatchObject({ launch: "headless-cli", automated: true });
  });
});
