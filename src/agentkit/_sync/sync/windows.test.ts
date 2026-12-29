import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { makeHome, makeProject, makeSkill, makeSourcedHome, useTempFolder, writeFile } from "./tests/kit.ts";
import { CheckConfig, SyncConfig } from "./index.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodeOS = process.getBuiltinModule("node:os");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const GLOBAL = { scope: "global" } as const;
const tempRoot = NodeOS.tmpdir();
const realPlatform = Object.getOwnPropertyDescriptor(process, "platform");

const refuseLinks = (): void => {
  vi.spyOn(NodeFS, "symlinkSync").mockImplementation(() => {
    throw Object.assign(new Error("EPERM: operation not permitted, symlink"), { code: "EPERM" });
  });
};

describe("sync and check with the platform set to Windows", () => {
  beforeEach(() => {
    Object.defineProperty(process, "platform", { ...realPlatform, value: "win32" });
    vi.stubEnv("AGENTKIT_HOOKS_RUNNER_BIN", "/nonexistent/agentkit-hooks-runner");
    vi.stubEnv("AGENTKIT_ASSETS_DIR", "");
    vi.stubEnv("TEMP", tempRoot);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    if (realPlatform !== undefined) Object.defineProperty(process, "platform", realPlatform);
  });

  it("link skills and instructions for all three agents without a hook runner or hook files", () => {
    const { home, claude, codex, gemini, canonical, sync, check, tree } = makeHome(tempFolder);

    expect(sync()).toMatchObject({ findings: [{ level: "note", kind: "hooks" }] });

    expect(NodeFS.realpathSync(NodePath.join(claude, "skills", "alpha"))).toBe(NodePath.join(canonical, "alpha"));
    expect(NodeFS.readFileSync(NodePath.join(codex, "AGENTS.md"), "utf8")).toBe("# Rules\n");
    expect(NodeFS.readFileSync(NodePath.join(gemini, "AGENTS.md"), "utf8")).toBe("# Rules\n");
    expect(NodeFS.readdirSync(codex)).toEqual(["AGENTS.md"]);
    expect(NodeFS.existsSync(NodePath.join(claude, "settings.json"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(home, ".agentkit"))).toBe(false);
    const synced = tree(true);
    expect(sync()).toMatchObject({ changed: [] });
    expect(check().findings.map((finding) => finding.level)).toEqual(["note"]);
    expect(tree(true)).toEqual(synced);
  });

  it("give each link the type of its target, also below a linked target folder", () => {
    const { home, claude, codex, sync } = makeHome(tempFolder);
    const elsewhere = NodePath.join(tempFolder("agentkit-sync-windows-"), "deep", "claude");
    NodeFS.mkdirSync(elsewhere, { recursive: true });
    NodeFS.rmdirSync(claude);
    NodeFS.symlinkSync(elsewhere, claude);
    const symlink = vi.spyOn(NodeFS, "symlinkSync");

    expect(sync()).toHaveProperty("changed");

    const types = new Map(symlink.mock.calls.map(([, path, type]) => [path, type]));
    expect(types.get(NodePath.join(claude, "skills", "alpha"))).toBe("dir");
    expect(types.get(NodePath.join(codex, "AGENTS.md"))).toBe("file");
    expect(NodeFS.existsSync(NodePath.join(home, ".claude", "skills", "alpha", "SKILL.md"))).toBe(true);
  });

  it("read the configured sources, add the skills of the agent module, and follow a skill that moves", () => {
    const { home, srcA } = makeSourcedHome(tempFolder);
    const srcB = NodePath.join(home, "source-b");
    const assets = tempFolder("agentkit-sync-assets-");
    makeSkill(NodePath.join(assets, "agent", "skills"), "unify");
    makeSkill(NodePath.join(assets, "task", "skills"), "task");
    makeSkill(NodePath.join(srcB, "skills"), "beta");
    vi.stubEnv("AGENTKIT_ASSETS_DIR", assets);
    writeFile(NodePath.join(home, ".agentkit", "config.json"), JSON.stringify({ sources: [srcA, "~/source-b"] }));

    expect(SyncConfig(GLOBAL, home)).toHaveProperty("changed");

    const skills = NodePath.join(home, ".agents", "skills");
    expect(NodeFS.readdirSync(skills).sort()).toEqual(["alpha", "beta", "unify"]);
    expect(NodeFS.readdirSync(NodePath.join(home, ".agentkit", "state"))).toEqual(["synced-skills.json"]);

    NodeFS.renameSync(NodePath.join(srcA, "skills", "alpha"), NodePath.join(srcB, "skills", "alpha"));
    const rename = NodeFS.renameSync;
    vi.spyOn(NodeFS, "renameSync").mockImplementation((from, to) => {
      if (NodeFS.lstatSync(to, { throwIfNoEntry: false })?.isSymbolicLink() === true) {
        throw Object.assign(new Error("EPERM: operation not permitted, rename"), { code: "EPERM" });
      }
      rename(from, to);
    });

    expect(SyncConfig(GLOBAL, home)).toHaveProperty("changed");
    expect(NodeFS.readlinkSync(NodePath.join(skills, "alpha"))).toBe(NodePath.join(srcB, "skills", "alpha"));
    expect(CheckConfig(GLOBAL, home).findings.map((finding) => finding.level)).toEqual(["note"]);
  });

  it("refuse every invalid source in the config file", () => {
    const { home } = makeSourcedHome(tempFolder);
    const config = NodePath.join(home, ".agentkit", "config.json");
    const texts = (value: string): ReadonlyArray<string> => {
      writeFile(config, value);
      const result = SyncConfig(GLOBAL, home);
      return "conflicts" in result ? result.conflicts.map((conflict) => conflict.text) : [];
    };

    expect(texts("{")).toEqual([expect.stringContaining("JSON")]);
    expect(texts('{"sources": "~/a"}')).toEqual(['"sources" must be a list of folder paths']);
    expect(texts('{"sources": ["relative", 3, "~/missing"]}')).toEqual([
      'source "relative" must be an absolute path or ~/...',
      "source 3 must be an absolute path or ~/...",
      expect.stringContaining(`${home}/missing`),
    ]);
    expect(texts('{"sources": null}')).toEqual(['"sources" must be a list of folder paths']);
    expect(texts('{"sources": ["~", "~/", "~/.agentkit"]}')).toEqual([
      `duplicate source ${home}`,
      "source must not be ~/.agents or ~/.agentkit",
    ]);
    NodeFS.rmSync(config);
    NodeFS.symlinkSync("missing.json", config);
    expect(SyncConfig(GLOBAL, home)).toEqual({ conflicts: [expect.objectContaining({ path: config })] });
  });

  it("refuse and change nothing when Windows does not allow symbolic links", () => {
    const { sync, check, tree } = makeHome(tempFolder);
    const before = tree(true);
    refuseLinks();

    expect(sync()).toEqual({ conflicts: [expect.objectContaining({ text: expect.stringContaining("Developer Mode") })] });
    expect(check().findings).toContainEqual(expect.objectContaining({ level: "conflict", path: null }));
    expect(tree(true)).toEqual(before);
  });

  it("need no symbolic links once everything is linked", () => {
    const { sync } = makeHome(tempFolder);
    expect(sync()).toHaveProperty("changed");
    refuseLinks();

    expect(sync()).toMatchObject({ changed: [] });
  });

  it("wire a project's skills and instructions", () => {
    const { home } = makeHome(tempFolder);
    const { root } = makeProject(tempFolder);
    const project = { scope: "project", folder: root } as const;

    expect(SyncConfig(project, home)).toHaveProperty("changed");

    expect(NodeFS.realpathSync(NodePath.join(root, ".claude", "skills"))).toBe(NodePath.join(root, ".agents", "skills"));
    expect(CheckConfig(project, home).findings.map((finding) => finding.level)).toEqual(["note"]);
  });

  it("check a project when the home folder has no agent folders", () => {
    const { root } = makeProject(tempFolder);
    const home = NodeFS.realpathSync(tempFolder("agentkit-sync-bare-home-"));
    const project = { scope: "project", folder: root } as const;

    expect(SyncConfig(project, home)).toHaveProperty("changed");
    expect(CheckConfig(project, home).findings.map((finding) => finding.level)).toEqual(["note"]);
  });

  it("refuse an import line with a backslash, which Claude Code cannot follow", () => {
    const { claude, canonical, sync } = makeHome(tempFolder);
    const instructions = NodePath.join(NodePath.dirname(canonical), "AGENTS.md");
    NodeFS.symlinkSync(instructions, NodePath.join(claude, "..\\AGENTS.md"));
    writeFile(NodePath.join(claude, "CLAUDE.md"), "@..\\AGENTS.md\n");

    expect(sync()).toEqual({
      conflicts: [expect.objectContaining({ text: expect.stringContaining("its first line must be @") })],
    });
  });

  it("take the user profile as the home folder and ignore HOME", () => {
    const { home } = makeHome(tempFolder);
    vi.stubEnv("HOME", tempFolder("agentkit-sync-other-home-"));
    vi.spyOn(NodeOS, "homedir").mockReturnValue(home);

    expect(SyncConfig(GLOBAL)).toHaveProperty("changed");
    expect(NodeFS.readFileSync(NodePath.join(home, ".claude", "CLAUDE.md"), "utf8")).toBe("@~/.agents/AGENTS.md\n");
  });
});
