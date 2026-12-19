import { spawnSync } from "node:child_process";
import * as NodeFS from "node:fs";
import * as NodeOS from "node:os";
import * as NodePath from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { applyPlan } from "./apply.ts";
import { planConfig } from "./plan.ts";

const CLI = NodePath.resolve(import.meta.dirname, "cli.ts");
const tempDirs: Array<string> = [];

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    NodeFS.rmSync(dir, { recursive: true, force: true });
  }
});

const makeHome = () => {
  const root = NodeFS.mkdtempSync(NodePath.join(NodeOS.tmpdir(), "agentkit-codex-trust-"));
  tempDirs.push(root);
  const home = NodePath.join(root, "home");
  const skills = NodePath.join(home, ".agents", "skills", "alpha");
  const templateCodex = NodePath.join(home, ".agent-containers", "_templates", "codex");
  NodeFS.mkdirSync(skills, { recursive: true });
  NodeFS.writeFileSync(NodePath.join(skills, "SKILL.md"), "# alpha\n");
  NodeFS.writeFileSync(NodePath.join(home, ".agents", "AGENTS.md"), "# global rules\n");
  NodeFS.mkdirSync(templateCodex, { recursive: true });
  return { root, home, templateCodex };
};

const runCli = (args: ReadonlyArray<string>) =>
  spawnSync(process.execPath, [CLI, ...args], {
    encoding: "utf8",
    timeout: 30_000,
  });

const trustFilesIn = (configTomlPath: string): ReadonlyArray<string> => [
  ...new Set(
    [
      ...NodeFS.readFileSync(configTomlPath, "utf8").matchAll(
        /^\[hooks\.state\."(.*):[a-z_]+:\d+:\d+"\]$/gm,
      ),
    ].map(([, file]) => file ?? ""),
  ),
];

describe("sync global --codex-trust-dir", () => {
  it("keys Codex hook trust by --codex-trust-dir/hooks.json even when that dir does not exist yet", () => {
    const { home, templateCodex } = makeHome();
    const trustDir = NodePath.join(home, ".codex");
    expect(NodeFS.existsSync(trustDir)).toBe(false);

    const synced = runCli([
      "--home",
      home,
      "sync",
      "global",
      "--codex",
      templateCodex,
      "--codex-trust-dir",
      trustDir,
    ]);
    expect(synced.status, synced.stdout + synced.stderr).toBe(0);
    expect(NodeFS.existsSync(trustDir)).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(templateCodex, "hooks.json"))).toBe(true);
    expect(NodeFS.readlinkSync(NodePath.join(templateCodex, "AGENTS.md"))).toContain(".agents/AGENTS.md");
    expect(trustFilesIn(NodePath.join(templateCodex, "config.toml"))).toEqual([
      NodePath.join(trustDir, "hooks.json"),
    ]);

    const checkClean = runCli([
      "--home",
      home,
      "check",
      "global",
      "--codex",
      templateCodex,
      "--codex-trust-dir",
      trustDir,
    ]);
    expect(checkClean.status, checkClean.stdout + checkClean.stderr).toBe(0);
    expect(checkClean.stdout).toContain("In sync.\n");

    const repeat = runCli([
      "--home",
      home,
      "sync",
      "global",
      "--codex",
      templateCodex,
      "--codex-trust-dir",
      trustDir,
    ]);
    expect(repeat.status, repeat.stdout + repeat.stderr).toBe(0);
    expect(repeat.stdout).toContain("Nothing to change.\n");
  });

  it("without --codex-trust-dir still keys non-default Codex target trust by its real path", () => {
    const { home, templateCodex } = makeHome();

    const { planned } = planConfig({ scope: "global", targets: { codex: [templateCodex] } }, home);
    const applied = applyPlan(planned);
    expect("failedPath" in applied).toBe(false);
    expect(trustFilesIn(NodePath.join(templateCodex, "config.toml"))).toEqual([
      NodePath.join(NodeFS.realpathSync(templateCodex), "hooks.json"),
    ]);
  });

  it("detects trust drift when checking with a different --codex-trust-dir", () => {
    const { home, templateCodex } = makeHome();
    const trustDir = NodePath.join(home, ".codex");
    const otherTrustDir = NodePath.join(home, "other-codex");

    expect(
      runCli([
        "--home",
        home,
        "sync",
        "global",
        "--codex",
        templateCodex,
        "--codex-trust-dir",
        trustDir,
      ]).status,
    ).toBe(0);

    const drift = runCli([
      "--home",
      home,
      "check",
      "global",
      "--codex",
      templateCodex,
      "--codex-trust-dir",
      otherTrustDir,
    ]);
    expect(drift.status).toBe(1);
    expect(drift.stdout).toContain("config.toml (trust the Codex hook entries)");
  });

  it("rejects invalid --codex-trust-dir CLI usage", () => {
    const { home } = makeHome();

    const missingArg = runCli(["--home", home, "sync", "global", "--codex-trust-dir"]);
    expect(missingArg.status).toBe(2);
    expect(missingArg.stdout).toContain("--codex-trust-dir needs a folder");

    const duplicate = runCli([
      "--home",
      home,
      "sync",
      "global",
      "--codex-trust-dir",
      "/a",
      "--codex-trust-dir",
      "/b",
    ]);
    expect(duplicate.status).toBe(2);
    expect(duplicate.stdout).toContain("--codex-trust-dir is given twice");

    const onProject = runCli([
      "--home",
      home,
      "sync",
      "project",
      home,
      "--codex-trust-dir",
      "/a",
    ]);
    expect(onProject.status).toBe(2);
    expect(onProject.stdout).toContain("sync project writes only in the project");
  });
});
