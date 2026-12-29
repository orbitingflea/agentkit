import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { importSpec } from "./findings.ts";
import { CheckConfig, SyncConfig } from "./index.ts";
import { makeHome, makeProject, makeSkill, makeSourcedHome, useTempFolder, writeFile } from "./tests/kit.ts";
import { expandSourcePath } from "./windows.ts";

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
    NodeFS.symlinkSync(elsewhere, claude, "dir");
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
    const { home, srcA } = makeSourcedHome(tempFolder);
    const config = NodePath.join(home, ".agentkit", "config.json");
    const regularFile = NodePath.join(home, "not-a-dir.txt");
    writeFile(regularFile, "x\n");
    const aliasSrc = NodePath.join(home, "alias-src");
    NodeFS.symlinkSync(srcA, aliasSrc, "dir");
    const conflictsOf = (value: string) => {
      writeFile(config, value);
      const result = SyncConfig(GLOBAL, home);
      return "conflicts" in result
        ? result.conflicts.map(({ path, text }) => ({ path, text }))
        : [];
    };

    expect(conflictsOf("{")).toEqual([{ path: config, text: expect.stringContaining("JSON") }]);
    expect(conflictsOf('{"sources": "~/a"}')).toEqual([
      { path: config, text: '"sources" must be a list of folder paths' },
    ]);
    expect(conflictsOf(JSON.stringify({ sources: ["", "relative", 3, "~/missing", regularFile] }))).toEqual([
      { path: config, text: 'each entry of "sources" must be an absolute path or ~/...' },
      { path: config, text: 'source "relative" must be an absolute path or ~/...' },
      { path: config, text: 'each entry of "sources" must be an absolute path or ~/...' },
      { path: NodePath.join(home, "missing"), text: "source folder does not exist" },
      { path: regularFile, text: "source is not a folder" },
    ]);
    expect(conflictsOf('{"sources": null}')).toEqual([
      { path: config, text: '"sources" must be a list of folder paths' },
    ]);
    expect(conflictsOf(JSON.stringify({ sources: ["~", "~/", "~/.agentkit", srcA, aliasSrc] }))).toEqual([
      { path: home, text: `duplicate source (same folder as ${home})` },
      {
        path: NodePath.join(home, ".agentkit"),
        text: "source must not be or point into ~/.agents or ~/.agentkit",
      },
      { path: aliasSrc, text: `duplicate source (same folder as ${srcA})` },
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
    NodeFS.symlinkSync(instructions, NodePath.join(claude, "..\\AGENTS.md"), "file");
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

  it("refuse a linked synced-skills.json even when openSync ignores O_NOFOLLOW", () => {
    const { home, statePath } = makeSourcedHome(tempFolder);
    const target = NodePath.join(home, "outside.json");
    writeFile(target, '{"links": {}}\n');
    NodeFS.mkdirSync(NodePath.dirname(statePath), { recursive: true });
    NodeFS.symlinkSync(target, statePath, "file");
    const realOpenSync = NodeFS.openSync;
    const nofollow = NodeFS.constants.O_NOFOLLOW ?? 0;
    vi.spyOn(NodeFS, "openSync").mockImplementation((path, flags, mode) =>
      realOpenSync(path, typeof flags === "number" ? flags & ~nofollow : flags, mode),
    );

    const result = SyncConfig(GLOBAL, home);
    expect(result).toEqual({
      conflicts: [expect.objectContaining({ kind: "skills", path: statePath })],
    });
    expect(NodeFS.existsSync(NodePath.join(home, ".agents"))).toBe(false);
  });

  it("refuse ~//folder and mixed double-separator home paths even when the folder exists", () => {
    const { home } = makeSourcedHome(tempFolder);
    const folder = NodePath.join(home, "folder");
    NodeFS.mkdirSync(folder, { recursive: true });
    const config = NodePath.join(home, ".agentkit", "config.json");
    const bad = ["~//folder", "~\\\\folder", "~/\\folder", "~\\/folder"];
    writeFile(config, JSON.stringify({ sources: bad }));

    const result = SyncConfig(GLOBAL, home);
    expect(result).toEqual({
      conflicts: bad.map((source) =>
        expect.objectContaining({ text: `source ${JSON.stringify(source)} must be an absolute path or ~/...` }),
      ),
    });
  });

  it("refuse sources whose skills, AGENTS.md, or hooks link into managed entries", () => {
    const { home, canonical, agentsFile } = makeHome(tempFolder);
    const hooksDir = NodePath.join(home, ".agentkit", "hooks");
    NodeFS.mkdirSync(hooksDir, { recursive: true });
    const aliasSkills = tempFolder("agentkit-alias-skills-");
    const aliasAgents = tempFolder("agentkit-alias-agents-");
    const aliasHooks = tempFolder("agentkit-alias-hooks-");
    NodeFS.symlinkSync(canonical, NodePath.join(aliasSkills, "skills"), "dir");
    NodeFS.symlinkSync(agentsFile, NodePath.join(aliasAgents, "AGENTS.md"), "file");
    NodeFS.symlinkSync(hooksDir, NodePath.join(aliasHooks, "hooks"), "dir");
    const config = NodePath.join(home, ".agentkit", "config.json");
    writeFile(config, JSON.stringify({ sources: [aliasSkills, aliasAgents, aliasHooks] }));

    const result = SyncConfig(GLOBAL, home);
    expect(
      "conflicts" in result ? result.conflicts.map(({ path, text }) => ({ path, text })) : [],
    ).toEqual([
      { path: aliasSkills, text: "source must not be or point into ~/.agents or ~/.agentkit" },
      { path: aliasAgents, text: "source must not be or point into ~/.agents or ~/.agentkit" },
      { path: aliasHooks, text: "source must not be or point into ~/.agents or ~/.agentkit" },
    ]);
  });

  it("keep earlier conflicts when creating the link-check temporary folder fails", () => {
    const { claude, sync, check } = makeHome(tempFolder);
    const blocking = NodePath.join(claude, "skills", "alpha");
    writeFile(NodePath.join(blocking, "SKILL.md"), "# different\n");
    vi.spyOn(NodeFS, "mkdtempSync").mockImplementation(() => {
      throw Object.assign(new Error("EACCES: permission denied, mkdtemp"), { code: "EACCES" });
    });

    const checked = check().findings.filter((finding) => finding.level === "conflict");
    const synced = sync();
    expect("conflicts" in synced ? synced.conflicts : []).toEqual(checked);
    expect(checked).toContainEqual(expect.objectContaining({ path: blocking }));
    expect(checked).toContainEqual(expect.objectContaining({ text: expect.stringContaining("EACCES") }));
    expect(checked.length).toBeGreaterThanOrEqual(2);
  });

  it("create test temp folders under os.tmpdir() on Windows instead of hard-coded /tmp", () => {
    const customTemp = tempFolder("agentkit-custom-tmpdir-");
    vi.spyOn(NodeOS, "tmpdir").mockReturnValue(customTemp);
    const created = tempFolder("agentkit-inside-tmpdir-");

    expect(NodePath.dirname(created)).toBe(customTemp);
  });

  it("report a conflict when removing the link-check temporary folder fails", () => {
    const { sync, check, tree } = makeHome(tempFolder);
    const before = tree(true);
    const realRmSync = NodeFS.rmSync;
    const leftover: Array<string> = [];
    vi.spyOn(NodeFS, "rmSync").mockImplementation((target, options) => {
      const targetPath = String(target);
      if (NodePath.basename(targetPath).startsWith("agentkit-link-")) {
        leftover.push(targetPath);
        throw Object.assign(new Error("EBUSY: resource busy or locked, rm"), { code: "EBUSY" });
      }
      realRmSync(target, options);
    });

    try {
      const checked = check().findings.filter((finding) => finding.level === "conflict");
      const synced = sync();
      expect(checked).toEqual([
        expect.objectContaining({
          path: leftover[0],
          text: expect.stringContaining("EBUSY"),
        }),
      ]);
      expect(synced).toEqual({
        conflicts: [
          expect.objectContaining({
            path: leftover[1],
            text: expect.stringContaining("EBUSY"),
          }),
        ],
      });
      expect(tree(true)).toEqual(before);

      refuseLinks();
      const both = sync();
      expect("conflicts" in both ? both.conflicts : []).toEqual([
        expect.objectContaining({ path: null, text: expect.stringContaining("Developer Mode") }),
        expect.objectContaining({ path: leftover[2], text: expect.stringContaining("EBUSY") }),
      ]);
    } finally {
      for (const dir of leftover) realRmSync(dir, { recursive: true, force: true });
    }
  });

  it("avoid spaces when Windows os.tmpdir() is a link or short path resolving to a spaced folder", () => {
    const root = tempFolder("agentkit-win-link-space-");
    const spacedTmp = NodePath.join(root, "John Doe", "Temp");
    const linkTmp = NodePath.join(root, "tmp-link");
    const shortTmp = NodePath.join(root, "JOHNDO~1", "Temp");
    const sysRoot = NodePath.join(root, "Windows");
    const sysTemp = NodePath.join(sysRoot, "Temp");
    NodeFS.mkdirSync(spacedTmp, { recursive: true });
    NodeFS.mkdirSync(shortTmp, { recursive: true });
    NodeFS.mkdirSync(sysTemp, { recursive: true });
    NodeFS.symlinkSync(spacedTmp, linkTmp, "dir");
    vi.stubEnv("SystemRoot", sysRoot);

    vi.spyOn(NodeOS, "tmpdir").mockReturnValue(linkTmp);
    const fromLink = tempFolder("agentkit-nospace-link-");
    expect(NodePath.dirname(fromLink)).toBe(sysTemp);
    expect(/\s/.test(fromLink)).toBe(false);

    vi.spyOn(NodeOS, "tmpdir").mockReturnValue(shortTmp);
    const realNative = NodeFS.realpathSync.native;
    vi.spyOn(NodeFS.realpathSync, "native").mockImplementation(((p: Parameters<typeof realNative>[0], o?: Parameters<typeof realNative>[1]) => {
      if (String(p) === shortTmp) return spacedTmp;
      return realNative(p, o as never);
    }) as typeof realNative);
    const fromShort = tempFolder("agentkit-nospace-short-");
    expect(NodePath.dirname(fromShort)).toBe(sysTemp);
    expect(/\s/.test(fromShort)).toBe(false);
  });

  it("avoid spaces in Windows test temp folders when os.tmpdir() contains white space", () => {
    const root = tempFolder("agentkit-win-space-");
    const spacedTmp = NodePath.join(root, "John Doe", "Temp");
    const sysRoot = NodePath.join(root, "Windows");
    const sysTemp = NodePath.join(sysRoot, "Temp");
    NodeFS.mkdirSync(spacedTmp, { recursive: true });
    NodeFS.mkdirSync(sysTemp, { recursive: true });
    vi.spyOn(NodeOS, "tmpdir").mockReturnValue(spacedTmp);
    vi.stubEnv("SystemRoot", sysRoot);
    const created = tempFolder("agentkit-nospace-");

    expect(NodePath.dirname(created)).toBe(sysTemp);
    expect(/\s/.test(created)).toBe(false);
  });
});

describe("Windows path semantics (path.win32)", () => {
  const winHome = "C:\\Users\\alice";

  it("accepts drive-qualified, UNC, and valid home-expanded source paths", () => {
    expect(expandSourcePath("C:\\shared", winHome, NodePath.win32)).toBe("C:\\shared");
    expect(expandSourcePath("C:/shared", winHome, NodePath.win32)).toBe("C:/shared");
    expect(expandSourcePath("\\\\server\\share\\dir", winHome, NodePath.win32)).toBe("\\\\server\\share\\dir");
    expect(expandSourcePath("//server/share/dir", winHome, NodePath.win32)).toBe("//server/share/dir");
    expect(expandSourcePath("\\\\?\\C:\\shared", winHome, NodePath.win32)).toBe("\\\\?\\C:\\shared");
    expect(expandSourcePath("~", winHome, NodePath.win32)).toBe(winHome);
    expect(expandSourcePath("~/", winHome, NodePath.win32)).toBe(winHome);
    expect(expandSourcePath("~\\", winHome, NodePath.win32)).toBe(winHome);
    expect(expandSourcePath("~/team", winHome, NodePath.win32)).toBe("C:\\Users\\alice\\team");
    expect(expandSourcePath("~\\team", winHome, NodePath.win32)).toBe("C:\\Users\\alice\\team");
  });

  it.each([
    "/shared",
    "\\shared",
    "/",
    "\\",
    "//shared",
    "C:shared",
    "C:",
    "relative",
    "~//folder",
    "~\\\\folder",
    "~/\\folder",
    "~\\/folder",
    "~//",
    "~\\\\",
    "",
  ])("rejects ambiguous or drive-relative Windows source path %j", (source) => {
    expect(() => expandSourcePath(source, winHome, NodePath.win32)).toThrow(
      `source ${JSON.stringify(source)} must be an absolute path or ~/...`,
    );
  });

  it("converts Windows path separators to forward slashes in import specs", () => {
    expect(importSpec("C:\\Users\\alice\\.agents\\AGENTS.md", NodePath.win32.sep)).toBe(
      "C:/Users/alice/.agents/AGENTS.md",
    );
    expect(importSpec("..\\..\\.agents\\AGENTS.md", NodePath.win32.sep)).toBe(
      "../../.agents/AGENTS.md",
    );
  });
});
