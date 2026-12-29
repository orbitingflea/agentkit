import { afterEach, describe, expect, it, vi } from "vitest";

import { SetupHooks } from "../hooks/index.ts";
import { SyncConfig } from "./index.ts";
import {
  RUNNER_FILES,
  blocking,
  conflictAt,
  expectRefused,
  isRefusal,
  levels,
  makeHome,
  makeLink,
  makeMigratedHome,
  makeSkill,
  note,
  useTempFolder,
  writeFile,
} from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("SyncConfig, global scope (core wiring)", () => {
  it("changes nothing on a host that is already unified, and notes the copies and Claude-only skills", () => {
    const sandbox = makeMigratedHome(tempFolder);
    const start = sandbox.tree();

    const result = sandbox.sync();

    expect(sandbox.tree()).toEqual(start);
    expect(result).toEqual({
      changed: [],
      findings: [
        note(
          NodePath.join(sandbox.claude, "skills", "shared-copy"),
          `kept: the same content as ${NodePath.join(sandbox.canonical, "shared-copy")}`,
        ),
        note(
          NodePath.join(sandbox.claude, "skills", "claude-only"),
          `only Claude Code sees this skill; it is not in ${sandbox.canonical}`,
        ),
        note(
          NodePath.join(sandbox.gemini, "config", "skills", "shared-copy"),
          `agy lists shared-copy twice: from here and from ${sandbox.canonical}`,
        ),
      ],
    });
    expect(blocking(sandbox.check().findings)).toEqual([]);
  });

  it("wires a fresh home, and a second call changes nothing", () => {
    const sandbox = makeHome(tempFolder);

    const result = sandbox.sync();

    expect(isRefusal(result)).toBe(false);
    const setUp = sandbox.tree();
    expect(setUp[".claude/skills/alpha"]).toBe("link to ../../.agents/skills/alpha");
    expect(setUp[".claude/skills/beta"]).toBe("link to ../../.agents/skills/beta");
    expect(NodeFS.readFileSync(NodePath.join(sandbox.claude, "CLAUDE.md"), "utf8")).toBe(
      `@${sandbox.agentsFile}\n`,
    );
    expect(setUp[".codex/AGENTS.md"]).toBe("link to ../.agents/AGENTS.md");
    expect(setUp[".gemini/AGENTS.md"]).toBe("link to ../.agents/AGENTS.md");
    expect(JSON.parse(NodeFS.readFileSync(NodePath.join(sandbox.gemini, "config", "skills.json"), "utf8"))).toEqual({
      entries: [{ path: sandbox.canonical }],
    });
    for (const file of [".claude/settings.json", ".codex/hooks.json", ".codex/config.toml", ".gemini/config/hooks.json"]) {
      expect(setUp[file]).toBeDefined();
    }
    expect(NodeFS.readdirSync(NodePath.join(sandbox.home, ".agentkit", "hooks-runner")).sort()).toEqual(
      RUNNER_FILES,
    );

    expect(sandbox.sync()).toEqual({ changed: [], findings: [] });
    expect(sandbox.tree()).toEqual(setUp);
    expect(sandbox.check().findings).toEqual([]);
  });

  it("writes the hook files and the runner byte for byte as SetupHooks does", () => {
    const sandbox = makeHome(tempFolder);
    const pristine = tempFolder("agentkit-sync-pristine-");
    NodeFS.cpSync(sandbox.home, pristine, { recursive: true, verbatimSymlinks: true });
    const hookFiles = [
      ".claude/settings.json",
      ".codex/hooks.json",
      ".codex/config.toml",
      ".gemini/config/hooks.json",
      ...RUNNER_FILES.map((name) => `.agentkit/hooks-runner/${name}`),
    ];
    const hookTree = () => {
      const all = sandbox.tree();
      return Object.fromEntries(hookFiles.map((file) => [file, all[file]]));
    };
    SetupHooks(sandbox.home);
    const bySetup = hookTree();
    NodeFS.rmSync(sandbox.home, { recursive: true });
    NodeFS.cpSync(pristine, sandbox.home, { recursive: true, verbatimSymlinks: true });

    sandbox.sync();

    expect(Object.values(bySetup).every((entry) => entry !== undefined)).toBe(true);
    expect(hookTree()).toEqual(bySetup);
  });

  it("removes its link to a skill that left the canonical folder, and keeps every other entry", () => {
    const sandbox = makeHome(tempFolder);
    makeSkill(sandbox.canonical, "gone");
    sandbox.sync();
    makeLink(NodePath.join(sandbox.canonical, "gone"), NodePath.join(sandbox.codex, "skills", "gone"));
    makeLink(NodePath.join(sandbox.home, "elsewhere", "gone"), NodePath.join(sandbox.claude, "skills", "kept-link"));
    makeSkill(NodePath.join(sandbox.gemini, "config", "skills"), "gone");
    NodeFS.rmSync(NodePath.join(sandbox.canonical, "gone"), { recursive: true });
    const before = sandbox.tree();

    expect(sandbox.check().findings).toEqual([
      expect.objectContaining({ level: "fix", path: NodePath.join(sandbox.claude, "skills", "gone") }),
      note(
        NodePath.join(sandbox.claude, "skills", "kept-link"),
        `only Claude Code sees this skill; it is not in ${sandbox.canonical}`,
      ),
    ]);
    const result = sandbox.sync();

    expect(result).toMatchObject({
      changed: [
        {
          level: "fix",
          path: NodePath.join(sandbox.claude, "skills", "gone"),
          text: `remove this link of ours, since ${NodePath.join(sandbox.canonical, "gone")} is gone`,
        },
      ],
    });
    const after = sandbox.tree();
    expect(Object.keys(before).filter((key) => before[key] !== after[key])).toEqual([".claude/skills/gone"]);
    expect(after[".claude/skills/gone"]).toBeUndefined();
  });

  it("notes a Codex link of ours to a canonical skill, and keeps it", () => {
    const sandbox = makeHome(tempFolder);
    makeLink("../../.agents/skills/alpha", NodePath.join(sandbox.codex, "skills", "alpha"));

    const result = sandbox.sync();

    expect(result).toMatchObject({
      findings: [
        note(
          NodePath.join(sandbox.codex, "skills", "alpha"),
          `Codex lists alpha twice: from here and from ${sandbox.canonical}`,
        ),
      ],
    });
    expect(NodeFS.readlinkSync(NodePath.join(sandbox.codex, "skills", "alpha"))).toBe("../../.agents/skills/alpha");
  });

  it("refuses a different skill or a CLAUDE.md without the import, lists every conflict, and changes nothing", () => {
    const sandbox = makeHome(tempFolder);
    makeSkill(NodePath.join(sandbox.claude, "skills"), "alpha", "# My own alpha\n");
    writeFile(NodePath.join(sandbox.claude, "CLAUDE.md"), "# My notes\n@~/.agents/AGENTS.md\n");
    makeSkill(NodePath.join(sandbox.codex, "skills"), "beta", "# Codex beta\n");
    const start = sandbox.tree();

    const result = sandbox.sync();

    const conflicts = [
      conflictAt(
        NodePath.join(sandbox.claude, "skills", "alpha"),
        `a folder that differs from ${NodePath.join(sandbox.canonical, "alpha")} stands where the link goes`,
      ),
      conflictAt(
        NodePath.join(sandbox.claude, "CLAUDE.md"),
        `its first line must be @${sandbox.agentsFile}`,
      ),
      conflictAt(
        NodePath.join(sandbox.codex, "skills", "beta"),
        `Codex also reads ${NodePath.join(sandbox.canonical, "beta")}, and this folder of the same name differs from it`,
      ),
    ];
    expect(result).toEqual({ conflicts });
    expect(sandbox.tree()).toEqual(start);
    expect(levels(sandbox.check().findings, "conflict")).toEqual(conflicts);
  });

  it("notes an identical copy of a canonical skill in Codex's folder", () => {
    const sandbox = makeHome(tempFolder);
    NodeFS.cpSync(NodePath.join(sandbox.canonical, "beta"), NodePath.join(sandbox.codex, "skills", "beta"), {
      recursive: true,
    });

    expect(levels(sandbox.check().findings, "note", "conflict")).toEqual([
      note(NodePath.join(sandbox.codex, "skills", "beta"), `Codex lists beta twice: from here and from ${sandbox.canonical}`),
    ]);
  });

  it("refuses an entry that an agent keeps itself under a canonical name", () => {
    const sandbox = makeHome(tempFolder);
    makeSkill(sandbox.canonical, "synced");
    makeSkill(NodePath.join(sandbox.claude, "skills", "synced"), "remote");
    makeSkill(NodePath.join(sandbox.codex, "skills", ".system"), "beta");
    makeLink(
      NodePath.join(sandbox.codex, "skills", ".system", "beta"),
      NodePath.join(sandbox.codex, "skills", "beta"),
    );

    expect(levels(sandbox.check().findings, "conflict")).toEqual([
      conflictAt(NodePath.join(sandbox.claude, "skills", "synced"), "Claude Code keeps its own synced here"),
      conflictAt(NodePath.join(sandbox.codex, "skills", "beta"), "Codex keeps its own beta here"),
    ]);
  });

  it("counts a copy whose links name the same endpoints by other text as the same", () => {
    const sandbox = makeHome(tempFolder);
    const shared = NodePath.join(sandbox.home, "shared.md");
    writeFile(shared, "shared\n");
    makeLink(shared, NodePath.join(sandbox.canonical, "alpha", "shared.md"));
    NodeFS.mkdirSync(NodePath.join(sandbox.claude, "skills", "alpha"), { recursive: true });
    NodeFS.copyFileSync(
      NodePath.join(sandbox.canonical, "alpha", "SKILL.md"),
      NodePath.join(sandbox.claude, "skills", "alpha", "SKILL.md"),
    );
    makeLink("../../../shared.md", NodePath.join(sandbox.claude, "skills", "alpha", "shared.md"));

    expect(levels(sandbox.check().findings, "note", "conflict")).toEqual([
      note(
        NodePath.join(sandbox.claude, "skills", "alpha"),
        `kept: the same content as ${NodePath.join(sandbox.canonical, "alpha")}`,
      ),
    ]);

    NodeFS.chmodSync(NodePath.join(sandbox.claude, "skills", "alpha", "SKILL.md"), 0o755);
    expect(levels(sandbox.check().findings, "conflict")).toEqual([
      conflictAt(NodePath.join(sandbox.claude, "skills", "alpha")),
    ]);
  });

  it("accepts an import line that ends with CRLF", () => {
    const sandbox = makeHome(tempFolder);
    writeFile(NodePath.join(sandbox.claude, "CLAUDE.md"), `@${sandbox.agentsFile}\r\n\r\nMore.\r\n`);

    expect(levels(sandbox.check().findings, "conflict")).toEqual([]);
  });

  it("follows a CLAUDE.md link to a file that imports by a ~/ or absolute path, and never writes through it", () => {
    const sandbox = makeHome(tempFolder);
    const dotfile = NodePath.join(sandbox.home, "dotfiles", "CLAUDE.md");
    writeFile(dotfile, "@~/.agents/AGENTS.md\nMine.\n");
    makeLink(dotfile, NodePath.join(sandbox.claude, "CLAUDE.md"));

    expect(levels(sandbox.check().findings, "conflict")).toEqual([]);

    writeFile(dotfile, "@../.agents/AGENTS.md\n");
    const start = sandbox.tree();
    expect(sandbox.sync()).toEqual({
      conflicts: [conflictAt(NodePath.join(sandbox.claude, "CLAUDE.md"), `a link to ${dotfile}`)],
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses to make an import line with white space in it", () => {
    const sandbox = makeHome(tempFolder, "agentkit sync home ");

    expect(levels(sandbox.check().findings, "conflict")).toEqual([
      conflictAt(NodePath.join(sandbox.claude, "CLAUDE.md"), "white space"),
    ]);
  });

  it("refuses to make an import line with a backslash in it on POSIX", () => {
    if (process.platform === "win32") return;
    const sandbox = makeHome(tempFolder, "agentkit-sync-home\\back-");

    expectRefused(
      { scope: "global" },
      sandbox.home,
      { path: NodePath.join(sandbox.claude, "CLAUDE.md"), text: expect.stringContaining("backslash") },
    );
  });

  it("writes ~/ in a new CLAUDE.md when the home folder is the user's", () => {
    const sandbox = makeHome(tempFolder);
    vi.stubEnv("HOME", sandbox.home);

    SyncConfig({ scope: "global" });

    expect(NodeFS.readFileSync(NodePath.join(sandbox.claude, "CLAUDE.md"), "utf8")).toBe("@~/.agents/AGENTS.md\n");
  });

  it("takes a CLAUDE.md whose import reaches the canonical file by another path, or that is the canonical file", () => {
    const sandbox = makeHome(tempFolder);
    const dotFile = NodePath.join(sandbox.home, "dot", "AGENTS.md");
    writeFile(dotFile, "# Rules\n");
    NodeFS.rmSync(sandbox.agentsFile);
    makeLink("../dot/AGENTS.md", sandbox.agentsFile);
    const claudeFile = NodePath.join(sandbox.claude, "CLAUDE.md");
    writeFile(claudeFile, "@~/dot/AGENTS.md\n");

    expect(isRefusal(sandbox.sync())).toBe(false);
    expect(NodeFS.readFileSync(claudeFile, "utf8")).toBe("@~/dot/AGENTS.md\n");
    expect(sandbox.check().findings).toEqual([]);
    writeFile(claudeFile, `@${dotFile}\n`);
    expect(sandbox.check().findings).toEqual([]);

    writeFile(claudeFile, "# Mine\n");
    NodeFS.rmSync(sandbox.agentsFile);
    makeLink("../.claude/CLAUDE.md", sandbox.agentsFile);
    const kept = note(claudeFile, `kept: ${sandbox.agentsFile} is a link to this file, so Claude Code reads its text as it is`);
    expect(sandbox.check().findings).toEqual([kept]);
    expect(sandbox.sync()).toEqual({ changed: [], findings: [kept] });
    expect(NodeFS.readFileSync(claudeFile, "utf8")).toBe("# Mine\n");
  });

  it("changes nothing when it checks, whatever it finds", () => {
    for (const sandbox of [makeHome(tempFolder), makeMigratedHome(tempFolder)]) {
      makeSkill(NodePath.join(sandbox.claude, "skills"), "alpha", "# Mine\n");
      writeFile(NodePath.join(sandbox.gemini, "config", "skills.json"), "{}");
      const start = sandbox.tree(true);

      expect(blocking(sandbox.check().findings)).not.toEqual([]);
      expect(sandbox.tree(true)).toEqual(start);
    }
  });
});
