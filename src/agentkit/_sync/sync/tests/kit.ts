import { expect } from "vitest";

import type {
  CheckScope,
  Finding,
  FindingLevel,
  SyncFailure,
  SyncRefusal,
  SyncReport,
  SyncScope,
  TargetHomes,
} from "../../abstract/sync.ts";
import { SetupHooks } from "../../hooks/index.ts";
import { runnerPaths } from "../../hooks/shapes.ts";
import { writeFile } from "../../hooks/tests/kit.ts";
import { CheckConfig, SyncConfig } from "../index.ts";

export { useTempFolder } from "../../hooks/tests/kit.ts";
export { writeFile };

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeCrypto = process.getBuiltinModule("node:crypto");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const SYNC_DIR = NodePath.resolve(import.meta.dirname, "..");

export const SYNC_CLI = NodePath.join(SYNC_DIR, "cli.ts");
export const SYNC_MODULE = NodePath.join(SYNC_DIR, "index.ts");
export const RUNNER_FILES = ["agentkit-hooks-runner"];

export const makeLink = (target: string, path: string): void => {
  NodeFS.mkdirSync(NodePath.dirname(path), { recursive: true });
  NodeFS.symlinkSync(target, path);
};

export const makeSkill = (folder: string, name: string, body = `# ${name}\n`): string => {
  writeFile(NodePath.join(folder, name, "SKILL.md"), body);
  return NodePath.join(folder, name);
};

/** Every entry below a folder: a file's mode and bytes, a link's text, and with `times` each mtime. */
export const tree = (folder: string, times = false): Readonly<Record<string, string>> => {
  const entries: Record<string, string> = {};
  const walk = (dir: string): void => {
    for (const name of NodeFS.readdirSync(dir).sort()) {
      const path = NodePath.join(dir, name);
      const stat = NodeFS.lstatSync(path);
      const key = NodePath.relative(folder, path);
      const time = times ? ` @${stat.mtimeMs}` : "";
      if (stat.isSymbolicLink()) {
        entries[key] = `link to ${NodeFS.readlinkSync(path)}${time}`;
      } else if (stat.isDirectory()) {
        entries[key] = `folder ${(stat.mode & 0o777).toString(8)}${time}`;
        walk(path);
      } else if (name === "agentkit-hooks-runner") {
        const hash = NodeCrypto.createHash("sha256").update(NodeFS.readFileSync(path)).digest("hex");
        entries[key] = `${(stat.mode & 0o7777).toString(8)} sha256:${hash}${time}`;
      } else {
        entries[key] =
          `${(stat.mode & 0o777).toString(8)} ${NodeFS.readFileSync(path, "base64")}${time}`;
      }
    }
  };
  walk(folder);
  return entries;
};

/** A home folder with the canonical skills alpha and beta, an AGENTS.md, and the three agent folders. */
export const makeHome = (
  tempFolder: (prefix: string) => string,
  prefix = "agentkit-sync-home-",
) => {
  const home = tempFolder(prefix);
  const canonical = NodePath.join(home, ".agents", "skills");
  const agentsFile = NodePath.join(home, ".agents", "AGENTS.md");
  makeSkill(canonical, "alpha");
  makeSkill(canonical, "beta");
  writeFile(agentsFile, "# Rules\n");
  const claude = NodePath.join(home, ".claude");
  const codex = NodePath.join(home, ".codex");
  const gemini = NodePath.join(home, ".gemini");
  for (const dir of [claude, codex, gemini]) NodeFS.mkdirSync(dir);
  return {
    home,
    canonical,
    agentsFile,
    claude,
    codex,
    gemini,
    sync: (scope: SyncScope = { scope: "global" }) => SyncConfig(scope, home),
    check: (scope: CheckScope = { scope: "global" }) => CheckConfig(scope, home),
    tree: (times = false) => tree(home, times),
  };
};

export type SyncHome = ReturnType<typeof makeHome>;

/** A home folder with Claude Code and one configured source, which holds an AGENTS.md and the skill alpha. */
export const makeSourcedHome = (tempFolder: (prefix: string) => string) => {
  const home = tempFolder("agentkit-sync-sourced-");
  const srcA = tempFolder("agentkit-sync-source-");
  const claude = NodePath.join(home, ".claude");
  NodeFS.mkdirSync(claude);
  writeFile(NodePath.join(srcA, "AGENTS.md"), "# from source A\n");
  makeSkill(NodePath.join(srcA, "skills"), "alpha");
  writeFile(NodePath.join(home, ".agentkit", "config.json"), JSON.stringify({ sources: [srcA] }));
  return { home, srcA, claude, statePath: syncedSkillsPath(home) };
};

export const syncedSkillsPath = (home: string): string =>
  NodePath.join(runnerPaths(home).stateDir, "synced-skills.json");

/**
 * A home folder laid out as a host where the unify-agent-config skill already ran: relative Claude Code links,
 * identical copies that another tool keeps, the agents' own entries, and the hooks set up.
 */
export const makeMigratedHome = (tempFolder: (prefix: string) => string): SyncHome => {
  const sandbox = makeHome(tempFolder, "agentkit-sync-migrated-");
  const { home, canonical, claude, codex, gemini } = sandbox;
  const work = NodePath.join(home, "work");
  makeSkill(canonical, "shared-copy", "# Shared copy\nAnother tool keeps a copy of this skill.\n");
  makeLink(makeSkill(NodePath.join(work, "checkout"), "gamma"), NodePath.join(canonical, "gamma"));
  NodeFS.rmSync(sandbox.agentsFile);
  writeFile(NodePath.join(work, "rules.md"), "# Global rules\n");
  makeLink(NodePath.join(work, "rules.md"), sandbox.agentsFile);
  writeFile(NodePath.join(home, ".agents", ".skill-lock.json"), "{}\n");

  for (const name of ["alpha", "beta", "gamma"]) {
    makeLink(`../../.agents/skills/${name}`, NodePath.join(claude, "skills", name));
  }
  NodeFS.cpSync(NodePath.join(canonical, "shared-copy"), NodePath.join(claude, "skills", "shared-copy"), {
    recursive: true,
  });
  makeLink(
    makeSkill(NodePath.join(work, "elsewhere"), "claude-only"),
    NodePath.join(claude, "skills", "claude-only"),
  );
  makeSkill(NodePath.join(claude, "skills", "synced"), "remote-one");
  makeSkill(NodePath.join(claude, "skills", ".trash"), "old");
  writeFile(
    NodePath.join(claude, "CLAUDE.md"),
    "@~/.agents/AGENTS.md\n\n<!-- other-tool -->\nText that another tool keeps.\n<!-- /other-tool -->\n",
  );

  makeLink("../.agents/AGENTS.md", NodePath.join(codex, "AGENTS.md"));
  const system = NodePath.join(codex, "skills", ".system");
  makeLink(makeSkill(system, "imagegen"), NodePath.join(codex, "skills", "imagegen"));
  makeLink(
    makeSkill(NodePath.join(home, "plugins"), "plugin-skill"),
    NodePath.join(codex, "skills", "plugin-skill"),
  );

  makeLink("../.agents/AGENTS.md", NodePath.join(gemini, "AGENTS.md"));
  writeFile(NodePath.join(gemini, "GEMINI.md"), "<!-- other-tool -->\n");
  writeFile(
    NodePath.join(gemini, "config", "skills.json"),
    JSON.stringify({ entries: [{ path: canonical }] }),
  );
  NodeFS.cpSync(
    NodePath.join(canonical, "shared-copy"),
    NodePath.join(gemini, "config", "skills", "shared-copy"),
    { recursive: true },
  );

  expect(SetupHooks(home)).toMatchObject({ wiredAgents: new Set(["claude", "codex", "agy"]) });
  return sandbox;
};

// A git hook or `git rebase --exec` hands GIT_DIR to what it runs; strip GIT_* so temp repos stay isolated.
export const gitEnv = (): Record<string, string | undefined> =>
  Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith("GIT_")));

export const git = (folder: string, ...args: ReadonlyArray<string>): string => {
  const run = NodeChildProcess.spawnSync("git", ["-C", folder, ...args], {
    encoding: "utf8",
    env: gitEnv(),
  });
  expect(run.stderr).toBe("");
  return run.stdout;
};

/** A git repository with the canonical skill alpha, an AGENTS.md at its top, and its own home folder. */
export const makeProject = (tempFolder: (prefix: string) => string) => {
  const sandbox = makeHome(tempFolder, "agentkit-sync-project-home-");
  const root = tempFolder("agentkit-sync-project-");
  git(root, "init", "-q");
  makeSkill(NodePath.join(root, ".agents", "skills"), "alpha");
  writeFile(NodePath.join(root, "AGENTS.md"), "# Project rules\n");
  git(root, "add", "-A");
  return {
    ...sandbox,
    root,
    syncProject: (folder = root) => SyncConfig({ scope: "project", folder }, sandbox.home),
    checkProject: (folder = root, targets?: TargetHomes) =>
      CheckConfig(
        { scope: "project", folder, ...(targets === undefined ? {} : { targets }) },
        sandbox.home,
      ),
    projectTree: (times = false) => tree(root, times),
  };
};

export const isRefusal = (result: SyncReport | SyncRefusal | SyncFailure): result is SyncRefusal =>
  "conflicts" in result;

/** Expects SyncConfig to refuse with the conflicts that CheckConfig lists, and to change nothing under `roots`. */
export const expectRefused = (
  scope: SyncScope & CheckScope,
  home: string,
  expected: Partial<Finding<"conflict">>,
  roots: ReadonlyArray<string> = [home],
): ReadonlyArray<Finding<"conflict">> => {
  const trees = () => roots.map((root) => tree(root));
  const before = trees();
  const checked = CheckConfig(scope, home).findings.filter((finding) => finding.level === "conflict");
  const synced = SyncConfig(scope, home);
  if (!isRefusal(synced)) throw new Error("expected SyncRefusal");
  expect(checked).toEqual(synced.conflicts);
  expect(synced.conflicts).toContainEqual(expect.objectContaining({ level: "conflict", ...expected }));
  expect(trees()).toEqual(before);
  return synced.conflicts;
};

export const levels = (findings: ReadonlyArray<Finding>, ...wanted: ReadonlyArray<FindingLevel>) =>
  findings.filter((finding) => wanted.includes(finding.level));

export const blocking = (findings: ReadonlyArray<Finding>) =>
  levels(findings, "fix", "conflict", "problem");

export const note = (path: string, text: string) =>
  expect.objectContaining({ level: "note", path, text });

export const conflictAt = (path: string, text: string | RegExp = /./) =>
  expect.objectContaining({
    level: "conflict",
    path,
    text: typeof text === "string" ? expect.stringContaining(text) : expect.stringMatching(text),
  });

export const runSyncCli = (cwd: string, ...args: ReadonlyArray<string>) =>
  NodeChildProcess.spawnSync(process.execPath, [SYNC_CLI, ...args], {
    cwd,
    env: { HOME: "/nonexistent", PATH: process.env.PATH ?? "" },
    encoding: "utf8",
  });
