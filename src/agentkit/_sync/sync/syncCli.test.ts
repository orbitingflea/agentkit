import { describe, expect, it } from "vitest";

import {
  SYNC_CLI,
  makeHome,
  makeLink,
  makeMigratedHome,
  makeProject,
  makeSkill,
  runSyncCli,
  useTempFolder,
  writeFile,
} from "./tests/kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

describe("the commands of sync/cli.ts", () => {
  it("find a unified host in sync, and change nothing on it", () => {
    const sandbox = makeMigratedHome(tempFolder);
    const start = sandbox.tree();
    const notes = [
      `note: ${sandbox.claude}/skills/claude-only (only Claude Code sees this skill; it is not in ${sandbox.canonical})`,
      `note: ${sandbox.claude}/skills/shared-copy (kept: the same content as ${sandbox.canonical}/shared-copy)`,
      `note: ${sandbox.gemini}/config/skills/shared-copy (agy lists shared-copy twice: from here and from ${sandbox.canonical})`,
    ];

    expect(runSyncCli(sandbox.home, "--home", sandbox.home, "check", "global")).toMatchObject({
      status: 0,
      stdout: `${notes.join("\n")}\nIn sync.\n`,
    });
    expect(runSyncCli(sandbox.home, "sync", "global", "--home", sandbox.home)).toMatchObject({
      status: 0,
      stdout: `${notes.join("\n")}\nNothing to change.\n`,
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("wire a fresh home, then find it in sync", () => {
    const sandbox = makeHome(tempFolder);

    const check = runSyncCli(sandbox.home, "--home", sandbox.home, "check", "global");
    const sync = runSyncCli(sandbox.home, "--home", sandbox.home, "sync", "global");

    expect(check.status).toBe(1);
    expect(check.stdout).toContain(
      `fix: ${sandbox.claude}/skills/alpha (link to ../../.agents/skills/alpha)\n`,
    );
    expect(sync.status).toBe(0);
    expect(sync.stdout).toContain(
      `changed: ${sandbox.claude}/skills/alpha (link to ../../.agents/skills/alpha)\n`,
    );
    expect(sync.stdout).toContain(`changed: ${sandbox.codex}/config.toml (trust the Codex hook entries)\n`);
    expect(runSyncCli(sandbox.home, "--home", sandbox.home, "sync", "global").stdout).toBe("Nothing to change.\n");
    expect(runSyncCli(sandbox.home, "--home", sandbox.home, "check", "global")).toMatchObject({
      status: 0,
      stdout: "In sync.\n",
    });
  });

  it("refuse with every conflict and change nothing", () => {
    const sandbox = makeHome(tempFolder);
    makeSkill(NodePath.join(sandbox.claude, "skills"), "beta", "# Mine\n");
    writeFile(NodePath.join(sandbox.claude, "CLAUDE.md"), "# Notes\n");
    const start = sandbox.tree();

    const run = runSyncCli(sandbox.home, "--home", sandbox.home, "sync", "global");

    expect(run.status).toBe(1);
    expect(run.stdout).toBe(
      [
        `conflict: ${sandbox.claude}/skills/beta (a folder that differs from ${sandbox.canonical}/beta stands where the link goes)`,
        `conflict: ${sandbox.claude}/CLAUDE.md (its first line must be @${sandbox.agentsFile})`,
        "refused: 2 conflicts. Nothing was changed. The unify-agent-config skill moves or merges such entries.",
        "",
      ].join("\n"),
    );
    expect(sandbox.tree()).toEqual(start);
  });

  it("wire the homes that target flags name, in place of those agents' defaults", () => {
    const sandbox = makeHome(tempFolder);
    const claudeB = NodePath.join(sandbox.home, "claude-b");
    NodeFS.mkdirSync(claudeB);

    const run = runSyncCli(sandbox.home, "--home", sandbox.home, "sync", "global", "--claude", "claude-b", "--codex", sandbox.codex);

    expect(run.status).toBe(0);
    expect(NodeFS.readlinkSync(NodePath.join(claudeB, "skills", "alpha"))).toBe("../../.agents/skills/alpha");
    expect(NodeFS.readdirSync(sandbox.claude)).toEqual([]);
    expect(NodeFS.readlinkSync(NodePath.join(sandbox.codex, "AGENTS.md"))).toBe("../.agents/AGENTS.md");
    expect(NodeFS.readlinkSync(NodePath.join(sandbox.gemini, "AGENTS.md"))).toBe("../.agents/AGENTS.md");
  });

  it("sync a project from a folder in it, and check it with the target homes", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const sub = NodePath.join(project.root, "sub");
    NodeFS.mkdirSync(sub);

    const sync = runSyncCli(sub, "--home", project.home, "sync", "project");

    expect(sync).toMatchObject({
      status: 0,
      stdout: [
        `changed: ${project.root}/.claude/skills (link to ../.agents/skills)`,
        `changed: ${project.root}/CLAUDE.md (create it with the line @AGENTS.md)`,
        "",
      ].join("\n"),
    });
    expect(runSyncCli(sub, "--home", project.home, "check", "project", project.root)).toMatchObject({
      status: 0,
      stdout: "In sync.\n",
    });
    const claudeB = tempFolder("agentkit-sync-claude-b-");
    const check = runSyncCli(sub, "--home", project.home, "check", "project", "--claude", claudeB);
    expect(check.status).toBe(1);
    expect(check.stdout).toContain(
      `problem: ${claudeB}/settings.json (not wired (add the Claude hook entries); run sync global)\n`,
    );
  });

  it("print the recent failed hook runs, which are not problems", () => {
    const sandbox = makeHome(tempFolder);
    sandbox.sync();
    writeFile(NodePath.join(sandbox.home, ".agentkit", "state", "errors.jsonl"), '{"problem":"earlier"}\n');

    expect(runSyncCli(sandbox.home, "--home", sandbox.home, "check", "global")).toMatchObject({
      status: 0,
      stdout: 'recent failure: {"problem":"earlier"}\nIn sync.\n',
    });
  });

  it.skipIf(process.getuid?.() === 0)("name the write that failed and the ones made before it", () => {
    const sandbox = makeHome(tempFolder);
    NodeFS.chmodSync(sandbox.codex, 0o555);

    const run = runSyncCli(sandbox.home, "--home", sandbox.home, "sync", "global");

    NodeFS.chmodSync(sandbox.codex, 0o755);
    expect(run.status).toBe(3);
    expect(run.stdout).toBe(
      [
        `changed: ${sandbox.claude}/skills/alpha (link to ../../.agents/skills/alpha)`,
        `changed: ${sandbox.claude}/skills/beta (link to ../../.agents/skills/beta)`,
        `changed: ${sandbox.claude}/CLAUDE.md (create it with the line @${sandbox.agentsFile})`,
        `failed: ${sandbox.codex}/AGENTS.md (EACCES: permission denied, symlink '../.agents/AGENTS.md' -> '${sandbox.codex}/AGENTS.md')`,
        "",
      ].join("\n"),
    );
  });

  it("report a project folder that it cannot read as a conflict, not as a crash", () => {
    const sandbox = makeHome(tempFolder);
    const loop = NodePath.join(sandbox.home, "loop");
    makeLink(loop, loop);

    const run = runSyncCli(sandbox.home, "--home", sandbox.home, "check", "project", loop);

    expect(run).toMatchObject({
      status: 1,
      stderr: expect.not.stringMatching(/\n\s+at /),
      stdout: expect.stringMatching(new RegExp(`^conflict: ${loop} \\(cannot read it: ELOOP`)),
    });
  });

  it("report a working folder that is gone as a conflict, not as a crash", () => {
    const sandbox = makeHome(tempFolder);
    const gone = NodeFS.mkdtempSync(NodePath.join(sandbox.home, "gone-"));

    const run = NodeChildProcess.spawnSync(
      "/bin/sh",
      ["-c", 'cd "$1" && rmdir "$1" && exec "$2" "$3" --home "$4" check project', "sh", gone, process.execPath, SYNC_CLI, sandbox.home],
      { env: { HOME: "/nonexistent", PATH: process.env.PATH ?? "" }, encoding: "utf8" },
    );

    expect(run).toMatchObject({
      status: 1,
      stderr: expect.not.stringMatching(/\n\s+at /),
      stdout: expect.stringMatching(/^conflict: \. \(cannot plan it: ENOENT/),
    });
  });

  it("take the path of a target flag as the kernel follows it, with a .. after a link", () => {
    const sandbox = makeHome(tempFolder);
    const deep = NodePath.join(sandbox.home, "deep");
    NodeFS.mkdirSync(NodePath.join(deep, "inner"), { recursive: true });
    makeLink(NodePath.join(deep, "inner"), NodePath.join(sandbox.home, "link"));
    NodeFS.mkdirSync(NodePath.join(deep, "claude-b"));
    NodeFS.mkdirSync(NodePath.join(sandbox.home, "claude-b"));

    const run = runSyncCli(sandbox.home, "--home", sandbox.home, "sync", "global", "--claude", "link/../claude-b");

    expect(run.status).toBe(0);
    expect(NodeFS.readlinkSync(NodePath.join(deep, "claude-b", "skills", "alpha"))).toBe("../../../.agents/skills/alpha");
    expect(NodeFS.readdirSync(NodePath.join(sandbox.home, "claude-b"))).toEqual([]);
  });

  it("default omitted scope to global and accept --home=<dir> with symlink ..", () => {
    const base = tempFolder("agentkit-sync-home-link-");
    const physical = makeHome(tempFolder);
    const other = makeHome(tempFolder);
    NodeFS.mkdirSync(NodePath.join(base, "homes", "work"), { recursive: true });
    makeLink(physical.home, NodePath.join(base, "homes", "target"));
    makeLink(other.home, NodePath.join(base, "target"));
    makeLink(NodePath.join(base, "homes", "work"), NodePath.join(base, "alias"));
    const untouched = other.tree();

    expect(runSyncCli(base, "sync", "--home=alias/../target").status).toBe(0);
    expect(runSyncCli(base, "check", "--home", "alias/../target")).toMatchObject({
      status: 0,
      stdout: "In sync.\n",
    });
    expect(other.tree()).toEqual(untouched);

    NodeFS.mkdirSync(NodePath.join(base, "new", "subhome", ".claude"), { recursive: true });
    expect(runSyncCli(base, "sync", "--home=alias/../new/subhome").status).toBe(1);
    expect(NodeFS.existsSync(NodePath.join(base, "new", "subhome", ".claude", "settings.json"))).toBe(false);
    expect(runSyncCli(base, "sync", "--home=missing/../target").status).toBe(1);
    expect(other.tree()).toEqual(untouched);

    // A broken default HOME does not block a valid explicit --home.
    const envWithBadHome = { ...process.env, HOME: `${base}/missing/../target` };
    const explicit = NodeChildProcess.spawnSync(
      process.execPath,
      [SYNC_CLI, "check", "--home", physical.home],
      { env: envWithBadHome, cwd: base, encoding: "utf8" },
    );
    expect(explicit).toMatchObject({ status: 0, stdout: "In sync.\n" });

    // Invalid UTF-8 in config.json is refused without writing.
    const badUtf8 = makeHome(tempFolder);
    NodeFS.mkdirSync(NodePath.join(badUtf8.home, ".agentkit"), { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(badUtf8.home, ".agentkit", "config.json"),
      Buffer.concat([Buffer.from('{"transcriptArchive":{"dir":"/tmp/'), Buffer.from([0xff]), Buffer.from('"}}')]),
    );
    const badStart = badUtf8.tree();
    const badSync = runSyncCli(badUtf8.home, "sync", "--home", badUtf8.home);
    expect(badSync.status).toBe(1);
    expect(badSync.stdout).toContain("not valid UTF-8");
    expect(badUtf8.tree()).toEqual(badStart);
  });

  it.each([[""], ["help"], ["--help"], ["sync --help"], ["check --help"]])(
    "print the usage for %j",
    (words) => {
      const run = runSyncCli("/tmp", ...words.split(" ").filter((word) => word !== ""));

      expect(run).toMatchObject({ status: 0, stdout: expect.stringMatching(/^Usage: /) });
    },
  );

  it.each([
    ["sync local"],
    ["sync global extra"],
    ["check project a b"],
    ["frobnicate global"],
    ["sync global --claude"],
    ["check global --claude --codex"],
    ["sync global --cursor /x"],
    ["--home"],
    ["--home="],
    ["--home /a --home /b check global"],
    ["sync project --codex /x"],
  ])("refuse the wrong use %j and change nothing", (words) => {
    const sandbox = makeHome(tempFolder);
    const start = sandbox.tree();

    const run = runSyncCli(sandbox.home, ...words.split(" "));

    expect(run.status).toBe(2);
    expect(run.stdout).toMatch(/^error: .*\nUsage: /);
    expect(sandbox.tree()).toEqual(start);
  });
});
