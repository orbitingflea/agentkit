import { describe, expect, it } from "vitest";

import {
  ALL_AGENT_SET as ALL_AGENTS,
  commands,
  foreignHandler,
  inHooksChildProcess as inChildProcess,
  json,
  makeInstallerHome,
  recorded,
  refusal,
  useTempFolder,
} from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeHome = (prefix?: string) => makeInstallerHome(tempFolder, prefix);

describe("SetupHooks (runner binary and guards)", () => {
  it("wires only the agents whose config folder exists", () => {
    const sandbox = makeHome();
    NodeFS.rmSync(NodePath.join(sandbox.home, ".codex"), { recursive: true });
    NodeFS.rmSync(NodePath.join(sandbox.home, ".gemini"), { recursive: true });

    expect(sandbox.setup()).toEqual({
      changedFiles: [sandbox.runner, sandbox.files.claude],
      wiredAgents: new Set(["claude"]),
    });
    expect(NodeFS.readdirSync(sandbox.home).sort()).toEqual([".agentkit", ".claude"]);
  });

  it("makes the files of an agent whose config folder holds none", () => {
    const sandbox = makeHome();
    for (const file of Object.values(sandbox.files)) NodeFS.rmSync(file);

    expect(sandbox.setup()).toMatchObject({ wiredAgents: ALL_AGENTS });

    expect(commands(sandbox.readJson(sandbox.files.claude))).toHaveLength(6);
    expect(commands(sandbox.readJson(sandbox.files.codexHooks))).toHaveLength(6);
    expect(commands(sandbox.readJson(sandbox.files.agy))).toHaveLength(6);
    expect(sandbox.read(sandbox.files.codexConfig).match(/^\[hooks\.state\./gm)).toHaveLength(6);
  });

  it("writes commands that a shell runs from a home folder with spaces and quotes", () => {
    const sandbox = makeHome("agentkit home' $HOME-");

    sandbox.setup();

    const command = sandbox.readJson(sandbox.files.claude).hooks.Stop.at(-1).hooks[0].command;
    const run = NodeChildProcess.spawnSync("/bin/sh", ["-c", command], {
      input: JSON.stringify(recorded.claude.stop),
      env: sandbox.env,
      encoding: "utf8",
    });
    expect(run.stderr).toBe("");
    expect(run.status).toBe(0);
    expect(sandbox.setup()).toMatchObject({ changedFiles: [] });
  });

  it("runs the native wired command with an empty PATH and no node binary", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const command = sandbox.readJson(sandbox.files.claude).hooks.Stop.at(-1).hooks[0].command;
    const run = NodeChildProcess.spawnSync("/bin/sh", ["-c", command], {
      input: JSON.stringify(recorded.claude.stop),
      env: { HOME: sandbox.home, PATH: "" },
      encoding: "utf8",
    });

    expect(run.stderr).toBe("");
    expect(run.stdout).toBe("");
    expect(run.status).toBe(0);
  });

  it("refuses an agy hook named agentkit_hooks that it did not write", () => {
    const sandbox = makeHome();
    const mine = { Stop: [foreignHandler("/opt/guards/mine.py")] };
    NodeFS.writeFileSync(sandbox.files.agy, json({ agentkit_hooks: mine }));
    const start = sandbox.tree();

    expect(sandbox.setup()).toEqual({
      refusedBecause: `${sandbox.files.agy}: the hook named "agentkit_hooks" holds entries that setup did not write; give them another name`,
    });
    expect(sandbox.tree()).toEqual(start);
    expect(sandbox.teardown()).toEqual({ changedFiles: [] });
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses an agentkit_hooks hook that also holds an entry it did not write", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const agy = sandbox.readJson(sandbox.files.agy);
    agy.agentkit_hooks.Stop.push(foreignHandler("/opt/guards/mine.py"));
    NodeFS.writeFileSync(sandbox.files.agy, json(agy));
    const mixed = sandbox.tree();

    expect(sandbox.setup()).toEqual(refusal('the hook named "agentkit_hooks" holds entries'));
    expect(sandbox.teardown()).toEqual(refusal('the hook named "agentkit_hooks" holds entries'));
    expect(sandbox.tree()).toEqual(mixed);
  });

  it("refuses an event of Claude or Codex whose value is not a list", () => {
    const sandbox = makeHome();
    NodeFS.writeFileSync(sandbox.files.claude, json({ hooks: { Stop: {}, Notification: {} } }));
    const start = sandbox.tree();

    expect(sandbox.setup()).toEqual({
      refusedBecause: `${sandbox.files.claude}: "hooks.Stop" is not a list`,
    });
    expect(sandbox.tree()).toEqual(start);
    expect(sandbox.teardown()).toEqual({ changedFiles: [] });
    expect(sandbox.tree()).toEqual(start);
  });

  it.each([
    ["claude", "{ not json"],
    ["claude", "[]"],
    ["claude", '{"hooks": []}'],
    ["codexHooks", "{ not json"],
    ["codexHooks", '{"hooks": "none"}'],
    ["agy", "{ not json"],
    ["agy", "null"],
  ] as const)("refuses a %s file that holds %s, as does TeardownHooks", (file, content) => {
    const sandbox = makeHome();
    sandbox.setup();
    NodeFS.writeFileSync(sandbox.files[file], content);
    const broken = sandbox.tree();

    expect(sandbox.setup()).toEqual(refusal(`${sandbox.files[file]}: `));
    expect(sandbox.teardown()).toEqual(refusal(`${sandbox.files[file]}: `));
    expect(sandbox.tree()).toEqual(broken);
  });

  it.each([
    ["a file", (path: string) => NodeFS.writeFileSync(path, "mine")],
    ["a link to a folder", (path: string) => NodeFS.symlinkSync(NodePath.dirname(path), path)],
    ["a link to nothing", (path: string) => NodeFS.symlinkSync("/nonexistent", path)],
  ] as const)("refuses a hooks-runner that is %s, as does TeardownHooks", (_kind, make) => {
    const sandbox = makeHome();
    NodeFS.mkdirSync(NodePath.dirname(sandbox.runnerDir));
    make(sandbox.runnerDir);
    const start = sandbox.tree();

    expect(sandbox.setup()).toEqual({
      refusedBecause: `${sandbox.runnerDir} exists and is not a folder`,
    });
    expect(sandbox.teardown()).toEqual({
      refusedBecause: `${sandbox.runnerDir} exists and is not a folder`,
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("writes through a config file that is a link", () => {
    const sandbox = makeHome();
    const real = NodePath.join(sandbox.home, "dotfiles-settings.json");
    NodeFS.renameSync(sandbox.files.claude, real);
    NodeFS.symlinkSync(real, sandbox.files.claude);

    sandbox.setup();

    expect(NodeFS.lstatSync(sandbox.files.claude).isSymbolicLink()).toBe(true);
    expect(commands(JSON.parse(NodeFS.readFileSync(real, "utf8")))).toHaveLength(9);
  });

  it("refuses a runner binary that is a link, and leaves non-file .mjs entries untouched", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const target = NodePath.join(sandbox.home, "elsewhere-bin");
    NodeFS.writeFileSync(target, "keep\n");
    NodeFS.rmSync(sandbox.runner);
    NodeFS.symlinkSync(target, sandbox.runner);
    const start = sandbox.tree();

    expect(sandbox.setup()).toEqual({ refusedBecause: `${sandbox.runner} is a link` });
    expect(sandbox.tree()).toEqual(start);
    expect(sandbox.check().problems).toContain(`${sandbox.runner} is a link`);

    // Restore the binary; a symlink or directory ending in .mjs is not a regular module file and stays.
    NodeFS.rmSync(sandbox.runner);
    expect(sandbox.setup()).toMatchObject({ wiredAgents: ALL_AGENTS });
    const linkTarget = NodePath.join(sandbox.home, "elsewhere.mjs");
    const linkMjs = NodePath.join(sandbox.runnerDir, "custom.mjs");
    const dirMjs = NodePath.join(sandbox.runnerDir, "archive.mjs");
    NodeFS.writeFileSync(linkTarget, "export {};\n");
    NodeFS.symlinkSync(linkTarget, linkMjs);
    NodeFS.mkdirSync(dirMjs);
    NodeFS.writeFileSync(NodePath.join(dirMjs, "notes"), "mine\n");
    const withExtras = sandbox.tree();

    expect(sandbox.check().problems).toEqual([]);
    expect(sandbox.setup()).toEqual({ changedFiles: [], wiredAgents: ALL_AGENTS });
    expect(sandbox.tree()).toEqual(withExtras);
  });

  it("writes a runner that answers a hook call as its own process, for its own home", () => {
    const sandbox = makeHome();
    sandbox.setup();
    NodeFS.mkdirSync(sandbox.hooksDir, { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(sandbox.hooksDir, "refuse.sh"),
      "#!/bin/sh\necho refused >&2\nexit 2\n",
      { mode: 0o755 },
    );
    sandbox.rule("refuse", { events: ["PreTool"], toolClasses: ["shell"], command: ["refuse.sh"] });
    const otherHome = tempFolder("agentkit-other-home-");
    const handler = sandbox.readJson(sandbox.files.agy).agentkit_hooks.PreToolUse[0].hooks[0];

    const run = NodeChildProcess.spawnSync("/bin/sh", ["-c", handler.command], {
      input: JSON.stringify({ ...recorded.agy.preToolUseShell, cwd: sandbox.home }),
      env: { ...sandbox.env, HOME: otherHome },
      encoding: "utf8",
    });

    expect(run.stderr).toBe("");
    expect(run.stdout).toBe('{"decision":"deny","reason":"refused"}');
    expect(run.status).toBe(0);
    expect(NodeFS.readdirSync(otherHome)).toEqual([]);
  });

  it("repairs a runner that lost its exact 0755 mode or holds stale .mjs modules", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const setUp = sandbox.tree();
    const stale = NodePath.join(sandbox.runnerDir, "fileEdits.mjs");
    NodeFS.writeFileSync(sandbox.cli, "export {};\n");
    NodeFS.writeFileSync(stale, "export {};\n");
    NodeFS.chmodSync(sandbox.runner, 0o700);

    expect(sandbox.check().problems).toEqual([
      `not set up: ${sandbox.runner} (write the hook runner binary)`,
      `not set up: ${sandbox.cli} (remove a runner module that is no longer used)`,
      `not set up: ${stale} (remove a runner module that is no longer used)`,
    ]);
    expect(sandbox.setup()).toMatchObject({
      changedFiles: [sandbox.runner, sandbox.cli, stale],
    });

    expect(sandbox.tree()).toEqual(setUp);
    expect(setUp[".agentkit/hooks-runner/agentkit-hooks-runner"]).toMatch(/^755 sha256:/);
    expect(NodeFS.readdirSync(sandbox.runnerDir)).toEqual(["agentkit-hooks-runner"]);
  });

  it("upgrades legacy cli.mjs wiring and Codex trust to agentkit-hooks-runner, removing stale .mjs last", () => {
    const sandbox = makeHome();
    const legacy = sandbox.cli;
    NodeFS.mkdirSync(sandbox.runnerDir, { recursive: true });
    NodeFS.writeFileSync(legacy, "export {};\n");
    const staleShapes = NodePath.join(sandbox.runnerDir, "shapes.mjs");
    NodeFS.writeFileSync(staleShapes, "export {};\n");
    // Wire Claude, Codex (hooks + trust), and Agy using legacy cli.mjs entries plus a custom cli.mjs check hook.
    const claude = sandbox.readJson(sandbox.files.claude);
    claude.hooks.Stop = [
      { hooks: [{ type: "command", command: `${legacy} run claude Stop`, timeout: 600 }] },
      { hooks: [{ type: "command", command: `${legacy} check`, timeout: 10 }] },
    ];
    NodeFS.writeFileSync(sandbox.files.claude, json(claude));

    const codex = sandbox.readJson(sandbox.files.codexHooks);
    codex.hooks.Stop.push({
      hooks: [{ type: "command", command: `${legacy} run codex Stop`, timeout: 600 }],
    });
    NodeFS.writeFileSync(sandbox.files.codexHooks, json(codex));

    const agy = sandbox.readJson(sandbox.files.agy);
    agy.agentkit_hooks = {
      Stop: [{ type: "command", command: `${legacy} run agy Stop`, timeout: 600 }],
    };
    NodeFS.writeFileSync(sandbox.files.agy, json(agy));

    expect(sandbox.setup()).toEqual({
      changedFiles: [
        sandbox.runner,
        sandbox.files.claude,
        sandbox.files.codexHooks,
        sandbox.files.codexConfig,
        sandbox.files.agy,
        legacy,
        staleShapes,
      ],
      wiredAgents: ALL_AGENTS,
    });
    expect(sandbox.check().problems).toEqual([]);
    expect(NodeFS.readdirSync(sandbox.runnerDir)).toEqual(["agentkit-hooks-runner"]);

    // Exactly one runner entry per event; custom `cli.mjs check` stays untouched.
    const claudeStop = sandbox.readJson(sandbox.files.claude).hooks.Stop;
    expect(claudeStop.flatMap((g: { hooks: Array<{ command: string }> }) => g.hooks.map((h) => h.command))).toEqual([
      `${legacy} check`,
      `${sandbox.runner} run claude Stop`,
    ]);
    const codexStop = sandbox.readJson(sandbox.files.codexHooks).hooks.Stop;
    expect(codexStop.flatMap((g: { hooks: Array<{ command: string }> }) => g.hooks.map((h) => h.command))).toEqual([
      "/opt/guards/short_reply.py",
      `${sandbox.runner} run codex Stop`,
    ]);
    expect(sandbox.readJson(sandbox.files.agy).agentkit_hooks.Stop).toEqual([
      { type: "command", command: `${sandbox.runner} run agy Stop`, timeout: 600 },
    ]);
    expect(sandbox.readJson(sandbox.files.agy).agentkit_hooks.PreInvocation).toEqual([
      { type: "command", command: `${sandbox.runner} run agy PreInvocation`, timeout: 1200 },
    ]);
    expect(sandbox.setup()).toMatchObject({ changedFiles: [] });

    // Teardown still removes both native and legacy entries even after the binary is deleted.
    NodeFS.unlinkSync(sandbox.runner);
    expect(sandbox.teardown()).not.toHaveProperty("refusedBecause");
    expect(NodeFS.existsSync(sandbox.runnerDir)).toBe(false);
    expect(sandbox.readJson(sandbox.files.claude).hooks.Stop).toEqual([
      { hooks: [{ type: "command", command: `${legacy} check`, timeout: 10 }] },
    ]);
  });

  it("refuses a destination agentkit-hooks-runner FIFO without hanging", () => {
    const sandbox = makeHome();
    NodeFS.mkdirSync(sandbox.runnerDir, { recursive: true });
    const mkfifo = NodeChildProcess.spawnSync("mkfifo", [sandbox.runner], { encoding: "utf8" });
    if (mkfifo.status !== 0) return;

    const result = inChildProcess(
      `process.stdout.write(JSON.stringify(hooks.SetupHooks(${JSON.stringify(sandbox.home)})));`,
    );
    expect(result.status).toBe(0);
    expect(JSON.parse(result.stdout)).toEqual({
      refusedBecause: `${sandbox.runner} is not a regular file`,
    });
  });
});
