import { describe, expect, it } from "vitest";

import type { Agent } from "../../abstract/hooks.ts";
import {
  AGY_HANDLER_LINE,
  AGY_HOOKS_TEXT,
  ALL_AGENT_SET as ALL_AGENTS,
  CLAUDE_SETTINGS,
  CODEX_HOOKS,
  codexTrustHash,
  commands,
  json,
  makeInstallerHome,
  useTempFolder,
} from "./kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeHome = (prefix?: string) => makeInstallerHome(tempFolder, prefix);
const RUNNER_FILES = ["agentkit-hooks-runner"];

describe("SetupHooks", () => {
  it("adds its entries, keeps every other entry, and changes nothing on a second call", () => {
    const sandbox = makeHome();
    const runner = sandbox.runner;
    const start = sandbox.tree();

    expect(sandbox.setup()).toEqual({
      changedFiles: [
        sandbox.runner,
        sandbox.files.claude,
        sandbox.files.codexHooks,
        sandbox.files.codexConfig,
        sandbox.files.agy,
      ],
      wiredAgents: ALL_AGENTS,
    });

    const claude = sandbox.readJson(sandbox.files.claude);
    expect({ ...claude, hooks: undefined }).toEqual({ ...CLAUDE_SETTINGS, hooks: undefined });
    expect(claude.hooks.PermissionRequest).toEqual([
      ...CLAUDE_SETTINGS.hooks.PermissionRequest,
      {
        hooks: [
          { type: "command", command: `${runner} run claude PermissionRequest`, timeout: 600 },
        ],
      },
    ]);
    expect(claude.hooks.PreToolUse).toEqual([
      ...CLAUDE_SETTINGS.hooks.PreToolUse,
      { hooks: [{ type: "command", command: `${runner} run claude PreToolUse`, timeout: 600 }] },
    ]);
    expect(claude.hooks.SessionStart).toEqual([
      {
        matcher: "startup|clear|compact|resume",
        hooks: [{ type: "command", command: `${runner} run claude SessionStart`, timeout: 600 }],
      },
    ]);
    expect(Object.keys(claude.hooks).sort()).toEqual([
      "PermissionRequest",
      "PostToolUse",
      "PreToolUse",
      "SessionStart",
      "Stop",
      "UserPromptSubmit",
    ]);

    const codex = sandbox.readJson(sandbox.files.codexHooks);
    expect(codex.description).toBe("my hooks");
    expect(commands(codex.hooks.PreToolUse)).toEqual([
      "/opt/guards/no_force_push.py",
      "/opt/guards/size.py",
      `${runner} run codex PreToolUse`,
    ]);
    const codexHandler = (nativeEvent: string) => codex.hooks[nativeEvent].at(-1).hooks[0];
    for (const nativeEvent of ["SessionStart", "UserPromptSubmit", "PostToolUse"]) {
      expect(codexHandler(nativeEvent)).toEqual({
        type: "command",
        command: `${runner} run codex ${nativeEvent}`,
        timeout: 600,
        additionalContextLimit: 0,
      });
    }
    expect(Object.keys(codex.hooks).sort()).toEqual([
      "PermissionRequest",
      "PostToolUse",
      "PreToolUse",
      "SessionStart",
      "Stop",
      "UserPromptSubmit",
    ]);
    for (const nativeEvent of ["PreToolUse", "PermissionRequest", "Stop"]) {
      expect(codexHandler(nativeEvent)).toEqual({
        type: "command",
        command: `${runner} run codex ${nativeEvent}`,
        timeout: 600,
      });
    }

    const before = JSON.parse(AGY_HOOKS_TEXT);
    const agy = sandbox.readJson(sandbox.files.agy);
    expect(agy.my_rules).toEqual(before.my_rules);
    expect(agy.agent_hooks).toEqual(before.agent_hooks);
    expect(sandbox.read(sandbox.files.agy)).toContain(`\n          ${AGY_HANDLER_LINE}\n`);
    expect(Object.keys(agy.agentkit_hooks)).toEqual([
      "SessionStart",
      "PreInvocation",
      "PreToolUse",
      "PostToolUse",
      "PostInvocation",
      "Stop",
    ]);
    expect(agy.agentkit_hooks.PreToolUse).toEqual([
      {
        matcher: "*",
        hooks: [{ type: "command", command: `${runner} run agy PreToolUse`, timeout: 600 }],
      },
    ]);
    expect(agy.agentkit_hooks.Stop).toEqual([
      { type: "command", command: `${runner} run agy Stop`, timeout: 600 },
    ]);

    const setUp = sandbox.tree();
    expect(Object.keys(setUp).filter((path) => setUp[path] !== start[path])).toEqual([
      ".agentkit",
      ".agentkit/hooks-runner",
      ...RUNNER_FILES.map((name) => `.agentkit/hooks-runner/${name}`),
      ".claude/settings.json",
      ".codex/config.toml",
      ".codex/hooks.json",
      ".gemini/config/hooks.json",
    ]);
    expect(sandbox.setup()).toEqual({ changedFiles: [], wiredAgents: ALL_AGENTS });
    expect(sandbox.tree()).toEqual(setUp);
  });

  it("writes to the settings file that the kernel reaches, also through a .. after a link", () => {
    const sandbox = makeHome();
    const shared = NodePath.join(sandbox.home, "shared");
    NodeFS.mkdirSync(NodePath.join(shared, "deep"), { recursive: true });
    NodeFS.renameSync(sandbox.files.claude, NodePath.join(shared, "s.json"));
    const beside = NodePath.join(NodePath.dirname(sandbox.files.claude), "s.json");
    NodeFS.writeFileSync(beside, "{}\n");
    NodeFS.symlinkSync(NodePath.join(shared, "deep"), NodePath.join(NodePath.dirname(beside), "dir"));
    NodeFS.symlinkSync("dir/../s.json", sandbox.files.claude);

    sandbox.setup();

    expect(NodeFS.readFileSync(beside, "utf8")).toBe("{}\n");
    expect(NodeFS.readlinkSync(sandbox.files.claude)).toBe("dir/../s.json");
    expect(sandbox.readJson(NodePath.join(shared, "s.json")).hooks.Stop).toBeDefined();
  });

  it("gives the agy PreInvocation entry time for two batches of hooks, also over an older entry", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const older = sandbox.readJson(sandbox.files.agy);
    older.agentkit_hooks.PreInvocation[0].timeout = 600;
    NodeFS.writeFileSync(sandbox.files.agy, json(older));

    expect(sandbox.setup()).toEqual({ changedFiles: [sandbox.files.agy], wiredAgents: ALL_AGENTS });

    const entries: Record<string, Array<{ timeout?: number; hooks?: Array<{ timeout: number }> }>> =
      sandbox.readJson(sandbox.files.agy).agentkit_hooks;
    expect(
      Object.fromEntries(
        Object.entries(entries).map(([event, [entry]]) => [event, entry?.hooks?.[0]?.timeout ?? entry?.timeout]),
      ),
    ).toEqual({
      SessionStart: 600,
      PreInvocation: 1200,
      PreToolUse: 600,
      PostToolUse: 600,
      PostInvocation: 600,
      Stop: 600,
    });
  });

  // The expected values are what Codex 0.167 reports as `currentHash` for these entries in `hooks/list`.
  it.each([
    [
      "SessionStart",
      "startup|clear|compact",
      undefined,
      "5dfcaf044349205dd11170a874a722fa66deb52a76e9eb213190246d507c029a",
    ],
    [
      "UserPromptSubmit",
      undefined,
      undefined,
      "241b3e554b4d507d15e6842fe3426dcdae7df68afa5abbe91cb3bda1005aaa97",
    ],
    [
      "PreToolUse",
      undefined,
      undefined,
      "95a1ed80f4ead8e4e53ef2ea788cd1e64cd9a096288ee9ef6ee321f7d4bac89a",
    ],
    [
      "PermissionRequest",
      undefined,
      undefined,
      "e9a2c95f86fb59a965fb75b0f2faf01fbd1913998ef0a19f4faf2b44f881abfd",
    ],
    [
      "PostToolUse",
      undefined,
      undefined,
      "801b1bbc3e59674c9062d43b3e4a576f6761894d865ea607fa3bd709dcb1c8e6",
    ],
    [
      "Stop",
      undefined,
      undefined,
      "6ab546bb3f485d54c2120446bb6bca4b9b5c6b60e1bc99207442d7edac3b6b2b",
    ],
    [
      "SessionStart",
      "startup|clear|compact",
      0,
      "6c270a899d740cef6ec272929e19c38cfbe0112010113e39789bc8fd577a9b6d",
    ],
    [
      "UserPromptSubmit",
      undefined,
      0,
      "6804c846569f6bbaa764a497c6999175a2e22904693f1fff3ff37eefb5ffeab7",
    ],
    [
      "PostToolUse",
      undefined,
      0,
      "f34010238e9ccde89f3203e7ee436903c29142095d8572ede2f79e2031e62ace",
    ],
  ] as const)(
    "is checked against the trust hash of Codex for %s with matcher %s and context limit %s",
    (nativeEvent, matcher, additionalContextLimit, hash) => {
      const handler = {
        command: `/srv/u/.agents/bin/agent-hooks run codex ${nativeEvent}`,
        timeout: 600,
        ...(additionalContextLimit === undefined ? {} : { additionalContextLimit }),
      };
      const group = matcher === undefined ? {} : { matcher };

      expect(codexTrustHash(nativeEvent, group, handler)).toBe(`sha256:${hash}`);
    },
  );

  it("trusts its Codex entries at the keys Codex uses, next to the tables of other entries", () => {
    const sandbox = makeHome();

    sandbox.setup();

    const config = sandbox.read(sandbox.files.codexConfig);
    const group = (nativeEvent: string) =>
      sandbox.readJson(sandbox.files.codexHooks).hooks[nativeEvent].at(-1);
    const table = (suffix: string, nativeEvent: string) =>
      [
        sandbox.stateKey(suffix),
        `trusted_hash = "${codexTrustHash(nativeEvent, group(nativeEvent), group(nativeEvent).hooks[0])}"`,
        "enabled = true",
      ].join("\n");
    for (const [suffix, nativeEvent] of [
      ["pre_tool_use:2:0", "PreToolUse"],
      ["stop:1:0", "Stop"],
      ["session_start:0:0", "SessionStart"],
      ["user_prompt_submit:0:0", "UserPromptSubmit"],
      ["permission_request:0:0", "PermissionRequest"],
      ["post_tool_use:0:0", "PostToolUse"],
    ] as const) {
      expect(config).toContain(table(suffix, nativeEvent));
    }
    expect(config).toContain('trusted_hash = "sha256:aaaa"');
    expect(config).toContain('[[profiles]]\nname = "work"');
    expect(config).toContain('[mcp_servers.docs]\ncommand = "docs-server"');
  });
});
