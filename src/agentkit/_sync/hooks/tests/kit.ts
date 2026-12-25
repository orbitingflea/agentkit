import { afterAll, expect } from "vitest";

import type { Agent, HookEventName, ToolClass } from "../../abstract/hooks.ts";
import agyRecorded from "../fixtures/recorded/agy.json" with { type: "json" };
import claudeRecorded from "../fixtures/recorded/claude.json" with { type: "json" };
import codexRecorded from "../fixtures/recorded/codex.json" with { type: "json" };
import { resolveRunnerBinary } from "../bridge.ts";
import { CheckHooks, SetupHooks, TeardownHooks } from "../index.ts";

export const recorded = {
  claude: claudeRecorded,
  codex: codexRecorded,
  agy: agyRecorded,
} as const;

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeCrypto = process.getBuiltinModule("node:crypto");
const NodeFS = process.getBuiltinModule("node:fs");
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

export const DEFAULT_INBOX_DEADLINE_MS = 60_000;
export const MESSAGE_NAME_RE = /^\d{15}-\d{6}-[0-9a-f]{12}-\d{15}-none\.msg$/;
export const MESSAGE_RE =
  /^(\d{15})-(\d{6})-[0-9a-f]{12}(?:-(\d{15}|none)(?:-(\d{15}|none))?)?\.msg$/;

export interface TempFolderTracker {
  readonly tempFolder: (prefix: string) => string;
  readonly cleanup: () => void;
}

/** Creates a temp-folder tracker under /tmp so walks upward never hit the user home folder. */
export const createTempFolders = (): TempFolderTracker => {
  const folders: Array<string> = [];
  return {
    tempFolder: (prefix: string): string => {
      const folder = NodeFS.realpathSync(NodeFS.mkdtempSync(`/tmp/${prefix}`));
      folders.push(folder);
      return folder;
    },
    cleanup: (): void => {
      for (const folder of folders.splice(0)) {
        NodeFS.rmSync(folder, { recursive: true, force: true });
      }
    },
  };
};

/** Registers temp-folder cleanup with a Vitest lifecycle hook and returns `tempFolder`. */
export const useTempFolder = (
  registerCleanup: (fn: () => void) => void = afterAll,
): ((prefix: string) => string) => {
  const tracker = createTempFolders();
  registerCleanup(() => tracker.cleanup());
  return tracker.tempFolder;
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

export const sha256Hex = (input: string): string =>
  NodeCrypto.createHash("sha256").update(input, "utf8").digest("hex");

export const sessionFolderName = (sessionId: string): string =>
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

export const inboxWakeAt = (messagePath: string): number | null => {
  const match = MESSAGE_RE.exec(NodePath.basename(messagePath));
  const wake = match?.[4];
  return wake === undefined || wake === "none" ? null : Number(wake);
};

export const stamp = (ms: number): string => String(Math.floor(ms)).padStart(15, "0");

export const fileMode = (path: string): number => NodeFS.statSync(path).mode & 0o777;

export const postedMs = (path: string): number => Number(NodePath.basename(path).slice(0, 15));

export const writeFile = (path: string, content: string, mode?: number): void => {
  NodeFS.mkdirSync(NodePath.dirname(path), { recursive: true });
  NodeFS.writeFileSync(path, content, mode === undefined ? undefined : { mode });
};

export const json = (value: unknown): string => `${JSON.stringify(value, null, 2)}\n`;

export const readJsonLines = (file: string): ReadonlyArray<Record<string, unknown>> =>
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

const hookArgs = (agent: Agent, nativeEvent: string, home: string): ReadonlyArray<string> => [
  "--home",
  home,
  "run",
  agent,
  nativeEvent,
];

/** Gives one native hook call to the runner binary and returns the answer it prints. */
export const runHooks = (
  agent: Agent,
  nativeEvent: string,
  stdinText: string,
  home: string,
): Promise<string> =>
  new Promise((resolve, reject) => {
    const child = NodeChildProcess.spawn(
      resolveRunnerBinary(),
      hookArgs(agent, nativeEvent, home),
      { stdio: ["pipe", "pipe", "ignore"] },
    );
    const chunks: Array<Buffer> = [];
    child.stdout.on("data", (chunk: Buffer) => chunks.push(chunk));
    child.stdin.on("error", () => undefined);
    child.on("error", reject);
    child.on("close", (code) =>
      code === 0
        ? resolve(Buffer.concat(chunks).toString("utf8"))
        : reject(new Error(`the hook runner exited ${code}`)),
    );
    child.stdin.end(stdinText, "utf8");
  });

/** Like `runHooks`, for a test that a call returns at all: kills the runner after 10 seconds. */
export const runHooksWithin10Seconds = (
  agent: Agent,
  nativeEvent: string,
  stdinText: string,
  home: string,
) => {
  const { status, stdout } = NodeChildProcess.spawnSync(
    resolveRunnerBinary(),
    hookArgs(agent, nativeEvent, home),
    { input: stdinText, encoding: "utf8", timeout: 10_000, killSignal: "SIGKILL" },
  );
  return { status, stdout };
};

export type InboxTarget = string | { readonly t3ThreadId: string; readonly t3BaseDir: string };

/** Posts one message through `inbox post` and returns the path of its file. */
export const postInbox = (
  target: InboxTarget,
  text: string,
  home: string,
  ...flags: ReadonlyArray<string>
): string => {
  const words =
    typeof target === "string"
      ? ["--", target, "-"]
      : [`--t3-thread=${target.t3ThreadId}`, `--t3-base-dir=${target.t3BaseDir}`, "-"];
  const run = NodeChildProcess.spawnSync(
    resolveRunnerBinary(),
    ["--home", home, "inbox", "post", ...flags, ...words],
    { input: text, encoding: "utf8" },
  );
  if (run.status !== 0) throw new Error(run.stdout || run.stderr);
  return run.stdout.trimEnd();
};

/** Takes the unread messages out of an inbox, oldest first. */
export const takeUnread = (target: InboxTarget, home: string): ReadonlyArray<string> => {
  const dir =
    typeof target === "string"
      ? sessionInboxDir(home, target)
      : NodePath.join(
          inboxRoot(home),
          t3FolderName(canonicalizeBaseDir(target.t3BaseDir), target.t3ThreadId),
        );
  if (!NodeFS.existsSync(dir)) return [];
  return NodeFS.readdirSync(dir)
    .filter((name) => MESSAGE_RE.test(name))
    .sort()
    .map((name) => {
      const path = NodePath.join(dir, name);
      const text = NodeFS.readFileSync(path, "utf8");
      NodeFS.rmSync(path);
      return text;
    });
};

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
export const STUB_SCRIPT =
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

export const writeStubRules = (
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

const snakeCase = (eventName: string): string =>
  eventName.replace(
    /[A-Z]/g,
    (letter, offset: number) => `${offset > 0 ? "_" : ""}${letter.toLowerCase()}`,
  );

const withSortedKeys = (value: unknown): unknown =>
  Array.isArray(value)
    ? value.map(withSortedKeys)
    : typeof value === "object" && value !== null
      ? Object.fromEntries(
          Object.entries(value)
            .sort(([left], [right]) => (left < right ? -1 : 1))
            .map(([key, item]) => [key, withSortedKeys(item)]),
        )
      : value;

export interface CodexHandler {
  readonly command: string;
  readonly timeout: number;
  readonly additionalContextLimit?: number;
}

/** Codex's own rule for the `trusted_hash` of one command handler of a matcher group. */
export const codexTrustHash = (
  eventName: string,
  group: { readonly matcher?: string },
  handler: CodexHandler,
): string => {
  const identity = {
    event_name: snakeCase(eventName),
    ...(group.matcher === undefined ? {} : { matcher: group.matcher }),
    hooks: [{ type: "command", async: false, ...handler }],
  };
  const text = JSON.stringify(withSortedKeys(identity));
  return `sha256:${NodeCrypto.createHash("sha256").update(text).digest("hex")}`;
};

export const commands = (value: unknown): ReadonlyArray<string> => {
  if (Array.isArray(value)) return value.flatMap(commands);
  if (typeof value !== "object" || value === null) return [];
  return [
    ...("command" in value && typeof value.command === "string" ? [value.command] : []),
    ...Object.values(value).flatMap(commands),
  ];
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
