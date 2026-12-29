import { afterAll, expect } from "vitest";

import type { Agent, HookEventName, ToolClass } from "../../abstract/hooks.ts";
import agyRecorded from "../fixtures/recorded/agy.json" with { type: "json" };
import claudeRecorded from "../fixtures/recorded/claude.json" with { type: "json" };
import codexRecorded from "../fixtures/recorded/codex.json" with { type: "json" };
import { CheckHooks, SetupHooks, TeardownHooks } from "../index.ts";
import { codexTrustHash } from "../install/codexTrust.ts";
import { runHooks } from "./runner.ts";

export { commandsIn as commands } from "../install/shims.ts";
export { codexTrustHash };

export const recorded = {
  claude: claudeRecorded,
  codex: codexRecorded,
  agy: agyRecorded,
} as const;

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeCrypto = process.getBuiltinModule("node:crypto");
const NodeFS = process.getBuiltinModule("node:fs");
const NodeOS = process.getBuiltinModule("node:os");
const NodePath = process.getBuiltinModule("node:path");

const HOOKS_DIR = NodePath.resolve(import.meta.dirname, "..");

export const HOOKS_CLI = NodePath.join(HOOKS_DIR, "cli.ts");
const HOOKS_MODULE = NodePath.join(HOOKS_DIR, "index.ts");

export const AGENTS: ReadonlyArray<Agent> = ["claude", "codex", "agy"];
export const ALL_AGENT_SET: ReadonlySet<Agent> = new Set(AGENTS);

export const ALL_EVENTS: ReadonlyArray<HookEventName> = [
  "SessionStart",
  "PromptSubmit",
  "PreTool",
  "PermissionRequest",
  "PostTool",
  "Stop",
  "PostCompact",
];

const DEFAULT_INBOX_DEADLINE_MS = 60_000;
export const MESSAGE_RE =
  /^(\d{15})-(\d{6})-[0-9a-f]{12}(?:-(\d{15}|none)(?:-(\d{15}|none))?)?\.msg$/;

const makeTempDir = (prefix: string): string => {
  if (process.platform !== "win32") return NodeFS.mkdtempSync(NodePath.join("/tmp", prefix));
  const tmpdir = NodeOS.tmpdir();
  const candidates = [
    tmpdir,
    ...(process.env.SystemRoot ? [NodePath.join(process.env.SystemRoot, "Temp")] : []),
    ...(process.env.ProgramData ? [process.env.ProgramData] : []),
  ];
  for (const dir of candidates) {
    try {
      const resolved = NodeFS.realpathSync.native(dir);
      if (/\s/.test(resolved)) continue;
      return NodeFS.mkdtempSync(NodePath.join(resolved, prefix));
    } catch {
    }
  }
  return NodeFS.mkdtempSync(NodePath.join(tmpdir, prefix));
};

/** Makes temp folders under /tmp, so walks upward never hit the user home folder, and removes them in a Vitest hook. */
export const useTempFolder = (
  registerCleanup: (fn: () => void) => void = afterAll,
): ((prefix: string) => string) => {
  const folders: Array<string> = [];
  registerCleanup(() => {
    for (const folder of folders.splice(0)) {
      try {
        NodeFS.chmodSync(folder, 0o700);
      } catch {
        // The test may already have removed the folder.
      }
      NodeFS.rmSync(folder, { recursive: true, force: true });
    }
  });
  return (prefix) => {
    const folder = NodeFS.realpathSync.native(makeTempDir(prefix));
    folders.push(folder);
    return folder;
  };
};

/** Canonical absolute path for a T3 base directory, resolving existing symlinks natively. */
export const canonicalizeBaseDir = (rawPath: string): string => {
  const resolved = NodePath.resolve(rawPath);
  try {
    return NodeFS.realpathSync.native(resolved);
  } catch {
    return resolved;
  }
};

const sha256Hex = (input: string): string =>
  NodeCrypto.createHash("sha256").update(input, "utf8").digest("hex");

const sessionFolderName = (sessionId: string): string =>
  `s-${sha256Hex(`s\0${sessionId}`)}`;

export const t3FolderName = (baseDir: string, threadId: string): string =>
  `t3-${sha256Hex(`t3\0${baseDir}\0${threadId}`)}`;

export const encodeT3InboxTarget = (baseDir: string, threadId: string): string =>
  `agentkit:t3:v1:${Buffer.from(
    JSON.stringify({ b: canonicalizeBaseDir(baseDir.trim()), t: threadId.trim() }),
    "utf8",
  ).toString("base64url")}`;

export const inboxRoot = (home: string): string =>
  NodePath.join(home, ".agentkit", "state", "inbox");

export const sessionInboxDir = (home: string, sessionId: string): string =>
  NodePath.join(inboxRoot(home), sessionFolderName(sessionId));

export const inboxDeadline = (messagePath: string): number | null => {
  const match = MESSAGE_RE.exec(NodePath.basename(messagePath));
  if (match === null) return null;
  const posted = Number(match[1]);
  const deadline = match[3];
  if (deadline === undefined) return posted + DEFAULT_INBOX_DEADLINE_MS;
  return deadline === "none" ? null : Number(deadline);
};

export const stamp = (ms: number): string => String(Math.floor(ms)).padStart(15, "0");

export const postedMs = (path: string): number => Number(NodePath.basename(path).slice(0, 15));

export const writeFile = (path: string, content: string, mode?: number): void => {
  NodeFS.mkdirSync(NodePath.dirname(path), { recursive: true });
  NodeFS.writeFileSync(path, content, mode === undefined ? undefined : { mode });
};

export const json = (value: unknown): string => `${JSON.stringify(value, null, 2)}\n`;

const readJsonLines = (file: string): ReadonlyArray<Record<string, unknown>> =>
  NodeFS.existsSync(file)
    ? NodeFS.readFileSync(file, "utf8")
        .split("\n")
        .filter((line) => line.trim() !== "")
        .map((line) => JSON.parse(line) as Record<string, unknown>)
    : [];

/** Every entry below a folder, with the mode and content of a file and the target of a link. */
export const tree = (folder: string): Readonly<Record<string, string>> => {
  const entries: Record<string, string> = {};
  const walk = (dir: string): void => {
    for (const name of NodeFS.readdirSync(dir).sort()) {
      const path = NodePath.join(dir, name);
      const stat = NodeFS.lstatSync(path);
      const key = NodePath.relative(folder, path);
      if (stat.isSymbolicLink()) {
        entries[key] = `link to ${NodeFS.readlinkSync(path)}`;
      } else if (stat.isDirectory()) {
        entries[key] = "folder";
        walk(path);
      } else if (name === "agentkit-hooks-runner") {
        const hash = NodeCrypto.createHash("sha256").update(NodeFS.readFileSync(path)).digest("hex");
        entries[key] = `${(stat.mode & 0o7777).toString(8)} sha256:${hash}`;
      } else {
        entries[key] = `${(stat.mode & 0o7777).toString(8)} ${NodeFS.readFileSync(path, "utf8")}`;
      }
    }
  };
  walk(folder);
  return entries;
};

/** Runs `code` in a child Node process with `hooks` pre-imported from `hooks/index.ts`. */
export const inHooksChildProcess = (code: string, timeout = 10_000) =>
  NodeChildProcess.spawnSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      `const hooks = await import(${JSON.stringify(HOOKS_MODULE)});\n${code}`,
    ],
    { encoding: "utf8", timeout, killSignal: "SIGKILL" },
  );

export interface HookStub {
  readonly events: ReadonlyArray<HookEventName>;
  readonly toolClasses?: ReadonlyArray<ToolClass>;
  readonly agents?: ReadonlyArray<Agent>;
  readonly automated?: boolean;
  readonly exit?: number;
  readonly stdout?: string;
  readonly stderr?: string;
  readonly command?: ReadonlyArray<string>;
  readonly timeoutSeconds?: number;
}

// Stubs of calls that run at the same time share a capture file, so each adds its line in one write.
const STUB_SCRIPT =
  'line="$1.$$"; { cat; echo; } > "$line"; cat "$line" >> "$1"; rm "$line"; printf %s "$2"; printf %s "$3" >&2; exit "$4"';

export const named = (...paths: ReadonlyArray<string>) =>
  paths.map((file_path) => ({ file_path }));

export const contextOutput = (text: string): string => JSON.stringify({ context: text });

export const blockOutput = (reason: string): string =>
  JSON.stringify({ decision: "block", reason });

export const deniedPreTool = (reason: string): string =>
  JSON.stringify({
    hookSpecificOutput: {
      hookEventName: "PreToolUse",
      permissionDecision: "deny",
      permissionDecisionReason: reason,
    },
  });

export const refusalReason = (answer: string): string =>
  (JSON.parse(answer) as { hookSpecificOutput: { permissionDecisionReason: string } })
    .hookSpecificOutput.permissionDecisionReason;

export const permissionDenied = (reason: string): string =>
  JSON.stringify({
    hookSpecificOutput: {
      hookEventName: "PermissionRequest",
      decision: { behavior: "deny", message: reason },
    },
  });

export const addedContext = (nativeEvent: string, text: string): string =>
  JSON.stringify({
    hookSpecificOutput: { hookEventName: nativeEvent, additionalContext: text },
  });

const writeStubRules = (
  hooksDir: string,
  stubs: ReadonlyArray<HookStub>,
  captureFile: (index: number) => string,
): void => {
  NodeFS.mkdirSync(hooksDir, { recursive: true });
  for (const [index, stub] of stubs.entries()) {
    const { exit = 0, stdout = "", stderr = "", command, ...rule } = stub;
    NodeFS.writeFileSync(
      NodePath.join(hooksDir, `stub${index}.json`),
      JSON.stringify({
        ...rule,
        command: command ?? [
          "/bin/sh",
          "-c",
          STUB_SCRIPT,
          "stub",
          captureFile(index),
          stdout,
          stderr,
          String(exit),
        ],
      }),
    );
  }
};

export const makeHookSandbox = (
  tempFolder: (prefix: string) => string,
  stubs: ReadonlyArray<HookStub> = [],
) => {
  const root = tempFolder("agentkit-hooks-");
  const home = NodePath.join(root, "home");
  const hooksDir = NodePath.join(home, ".agentkit", "hooks");
  const cwd = NodePath.join(root, "work");
  NodeFS.mkdirSync(cwd);
  const captureFile = (index: number) => NodePath.join(root, `captured-${index}.jsonl`);
  writeStubRules(hooksDir, stubs, captureFile);
  return {
    root,
    home,
    hooksDir,
    cwd,
    call: (agent: Agent, nativeEvent: string, payload: object, at: string = cwd) =>
      runHooks(agent, nativeEvent, JSON.stringify({ ...payload, cwd: at }), home),
    callText: (agent: Agent, nativeEvent: string, stdinText: string) =>
      runHooks(agent, nativeEvent, stdinText, home),
    received: (index = 0) => readJsonLines(captureFile(index)),
    errors: () => readJsonLines(NodePath.join(home, ".agentkit", "state", "errors.jsonl")),
    project: (name: string, projectStubs: ReadonlyArray<HookStub>) => {
      const folder = NodePath.join(root, name);
      const projectCapture = (index: number) =>
        NodePath.join(root, `captured-${name.replaceAll("/", "-")}-${index}.jsonl`);
      const projectHooksDir = NodePath.join(folder, ".agentkit", "hooks");
      writeStubRules(projectHooksDir, projectStubs, projectCapture);
      return {
        folder,
        hooksDir: projectHooksDir,
        received: (index = 0) => readJsonLines(projectCapture(index)),
      };
    },
  };
};

export type HookSandbox = ReturnType<typeof makeHookSandbox>;

/** A PreToolUse payload of one agent for one native tool call. */
export const nativeToolCall = (agent: Agent, name: string, args: object): object =>
  agent === "agy"
    ? { ...recorded.agy.preToolUseShell, toolCall: { id: "call_1", name, args } }
    : { ...recorded[agent].preToolUseShell, tool_name: name, tool_input: args };

/** The fields of an event that only its tool call sets. */
export const toolCallFields = (event: Record<string, unknown> | undefined) => {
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

/** Writes `refuse.sh`, a hook program that refuses with `reason`. */
export const writeRefuseScript = (folder: string, reason: string): void =>
  writeFile(
    NodePath.join(folder, "refuse.sh"),
    `#!/bin/sh\necho ${reason} >&2\nexit 2\n`,
    0o755,
  );

export const foreignHandler = (command: string) => ({
  type: "command",
  command,
  timeout: 10,
});

export const CLAUDE_SETTINGS = {
  model: "some-model",
  hooks: {
    PreToolUse: [
      { matcher: "Bash", hooks: [foreignHandler("/opt/guards/no_force_push.py")] },
      { matcher: "Write|Edit", hooks: [foreignHandler("/opt/guards/size.py")] },
    ],
    PermissionRequest: [{ matcher: "*", hooks: [foreignHandler("/opt/guards/deny.py")] }],
  },
  permissions: { allow: ["Bash(ls:*)"] },
};

export const CODEX_HOOKS = {
  description: "my hooks",
  hooks: {
    PreToolUse: [
      { matcher: "^Bash$", hooks: [foreignHandler("/opt/guards/no_force_push.py")] },
      { matcher: "^apply_patch$", hooks: [foreignHandler("/opt/guards/size.py")] },
    ],
    Stop: [{ hooks: [foreignHandler("/opt/guards/short_reply.py")] }],
  },
};

export const AGY_HANDLER_LINE = '{"type": "command", "command": "/opt/guards/agy.py"}';

export const AGY_HOOKS_TEXT = `{
  "my_rules": {
    "PreToolUse": [
      {
        "matcher": "run_command",
        "hooks": [
          ${AGY_HANDLER_LINE}
        ]
      }
    ],
    "Stop": [
      {"type": "command", "command": "/opt/guards/agy_stop.py"}
    ]
  },
  "agent_hooks": {
    "Stop": [
      {"type": "command", "command": "/opt/old/agent-hooks run agy Stop"}
    ]
  }
}
`;

export const makeInstallerHome = (
  tempFolder: (prefix: string) => string,
  prefix = "agentkit-home-",
) => {
  const home = tempFolder(prefix);
  const files = {
    claude: NodePath.join(home, ".claude", "settings.json"),
    codexHooks: NodePath.join(home, ".codex", "hooks.json"),
    codexConfig: NodePath.join(home, ".codex", "config.toml"),
    agy: NodePath.join(home, ".gemini", "config", "hooks.json"),
  };
  const stateKey = (suffix: string) => `[hooks.state."${files.codexHooks}:${suffix}"]`;
  const codexConfig = [
    'model = "some-model"',
    "",
    '[projects."/work/project"]',
    'trust_level = "trusted"',
    "",
    stateKey("pre_tool_use:0:0"),
    'trusted_hash = "sha256:aaaa"',
    "enabled = true",
    "",
    stateKey("pre_tool_use:1:0"),
    'trusted_hash = "sha256:bbbb"',
    "enabled = true",
    "",
    stateKey("stop:0:0"),
    'trusted_hash = "sha256:cccc"',
    "enabled = true",
    "",
    "[[profiles]]",
    'name = "work"',
    "",
    "[mcp_servers.docs]",
    'command = "docs-server"',
    "",
  ].join("\n");
  for (const [file, content] of [
    [files.claude, json(CLAUDE_SETTINGS)],
    [files.codexHooks, json(CODEX_HOOKS)],
    [files.codexConfig, codexConfig],
    [files.agy, AGY_HOOKS_TEXT],
  ] as const) {
    writeFile(file, content);
  }
  const runnerDir = NodePath.join(home, ".agentkit", "hooks-runner");
  const hooksDir = NodePath.join(home, ".agentkit", "hooks");
  const read = (file: string) => NodeFS.readFileSync(file, "utf8");
  return {
    home,
    files,
    runnerDir,
    runner: NodePath.join(runnerDir, "agentkit-hooks-runner"),
    hooksDir,
    errorLog: NodePath.join(home, ".agentkit", "state", "errors.jsonl"),
    env: { HOME: home, PATH: process.env.PATH ?? "" },
    read,
    readJson: (file: string) => JSON.parse(read(file)),
    snapshot: () => Object.values(files).map(read),
    tree: () => tree(home),
    stateKey,
    setup: () => SetupHooks(home),
    teardown: () => TeardownHooks(home),
    check: (cwd = home) => CheckHooks(cwd, home),
    rule: (name: string, content: unknown, folder = hooksDir) => {
      writeFile(
        NodePath.join(folder, `${name}.json`),
        typeof content === "string" ? content : json(content),
      );
    },
  };
};

export type InstallerHome = ReturnType<typeof makeInstallerHome>;

type CodexHandler = {
  readonly command: string;
  readonly timeout: number;
  readonly additionalContextLimit?: number;
};

export const refusal = (text: string) => ({ refusedBecause: expect.stringContaining(text) });

export const takeCodexContextLimitOut = (sandbox: InstallerHome): void => {
  const file: {
    hooks: Record<string, Array<{ matcher?: string; hooks: Array<CodexHandler> }>>;
  } = sandbox.readJson(sandbox.files.codexHooks);
  let config = sandbox.read(sandbox.files.codexConfig);
  for (const [nativeEvent, groups] of Object.entries(file.hooks)) {
    for (const group of groups) {
      group.hooks = group.hooks.map((handler) => {
        if (!handler.command.startsWith(sandbox.runner)) return handler;
        const { additionalContextLimit: _limit, ...withoutLimit } = handler;
        config = config.replace(
          codexTrustHash(nativeEvent, group, handler),
          codexTrustHash(nativeEvent, group, withoutLimit),
        );
        return withoutLimit;
      });
    }
  }
  NodeFS.writeFileSync(sandbox.files.codexHooks, json(file));
  NodeFS.writeFileSync(sandbox.files.codexConfig, config);
};

export interface TranscriptStep {
  readonly type: string;
  readonly source?: string;
  readonly content?: string;
  readonly toolCalls?: ReadonlyArray<string>;
}

export const makeAgyConversation = (
  tempFolder: (prefix: string) => string,
  stubs: ReadonlyArray<HookStub> = [],
) => {
  const sandbox = makeHookSandbox(tempFolder, stubs);
  const transcriptPath = NodePath.join(sandbox.root, "transcript_full.jsonl");
  NodeFS.writeFileSync(transcriptPath, "");
  let nextStep = 0;
  return {
    ...sandbox,
    transcriptPath,
    append: (...steps: ReadonlyArray<TranscriptStep>) => {
      for (const step of steps) {
        const line = {
          step_index: nextStep,
          source: step.source ?? (step.type === "USER_INPUT" ? "USER_EXPLICIT" : "MODEL"),
          type: step.type,
          status: "DONE",
          content: step.content ?? "",
          ...(step.toolCalls === undefined
            ? {}
            : { tool_calls: step.toolCalls.map((toolName) => ({ name: toolName, args: {} })) }),
        };
        NodeFS.appendFileSync(transcriptPath, `${JSON.stringify(line)}\n`);
        nextStep += 1;
      }
    },
    fire: (nativeEvent: string, payload: object, at?: string) =>
      sandbox.call("agy", nativeEvent, { ...payload, transcriptPath }, at),
  };
};

export const userInput = (text: string): TranscriptStep => ({
  type: "USER_INPUT",
  content: `<USER_REQUEST>\n${text}\n</USER_REQUEST>`,
});

export const modelCallsTool: TranscriptStep = { type: "PLANNER_RESPONSE", toolCalls: ["write_file"] };
export const toolResult: TranscriptStep = { type: "GENERIC", content: "Created file." };
export const reply = (text: string): TranscriptStep => ({ type: "PLANNER_RESPONSE", content: text });
export const stopHookContinued: TranscriptStep = {
  type: "SYSTEM_MESSAGE",
  source: "SYSTEM",
  content: "<SYSTEM_MESSAGE>\nStop hook blocked termination: reply is too long\n</SYSTEM_MESSAGE>",
};
export const checkpoint: TranscriptStep = {
  type: "CHECKPOINT",
  source: "SYSTEM",
  content: "# Resuming from a compaction",
};

export const injected = (...texts: ReadonlyArray<string>): string =>
  JSON.stringify({
    injectSteps: texts.map((text) => ({ systemMessage: { systemMessage: text } })),
  });

export const agyRefusal = (reason: string): string =>
  JSON.stringify({
    injectSteps: [{ errorMessage: { userMessage: reason } }],
    terminationBehavior: "terminate",
  });
