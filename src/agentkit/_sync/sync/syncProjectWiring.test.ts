import { afterEach, describe, expect, it, vi } from "vitest";

import {
  blocking,
  conflictAt,
  git,
  isRefusal,
  levels,
  makeHome,
  makeLink,
  makeProject,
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

describe("SyncConfig, project scope (wiring)", () => {
  it("links .claude/skills to the canonical folder and writes a CLAUDE.md beside each AGENTS.md", () => {
    const project = makeProject(tempFolder);
    writeFile(NodePath.join(project.root, "tracked", "AGENTS.md"), "# Tracked\n");
    git(project.root, "add", "tracked/AGENTS.md");
    writeFile(NodePath.join(project.root, "untracked", "AGENTS.md"), "# Untracked\n");
    writeFile(NodePath.join(project.root, ".gitignore"), "ignored/\n");
    writeFile(NodePath.join(project.root, "ignored", "AGENTS.md"), "# Ignored\n");
    project.sync();
    const homeBefore = project.tree();

    const result = project.syncProject(NodePath.join(project.root, "tracked"));

    expect(isRefusal(result)).toBe(false);
    const after = project.projectTree();
    expect(after[".claude/skills"]).toBe("link to ../.agents/skills");
    for (const folder of ["", "tracked/", "untracked/"]) {
      expect(NodeFS.readFileSync(NodePath.join(project.root, folder, "CLAUDE.md"), "utf8")).toBe("@AGENTS.md\n");
    }
    expect(after["ignored/CLAUDE.md"]).toBeUndefined();
    expect(project.tree()).toEqual(homeBefore);
    expect(project.syncProject()).toEqual({ changed: [], findings: [] });
    expect(project.checkProject().findings).toEqual([]);
  });

  it("links each skill inside a .claude/skills folder of the project", () => {
    const project = makeProject(tempFolder);
    project.sync();
    makeSkill(NodePath.join(project.root, ".claude", "skills"), "claude-only");

    project.syncProject();

    expect(NodeFS.readlinkSync(NodePath.join(project.root, ".claude", "skills", "alpha"))).toBe(
      "../../.agents/skills/alpha",
    );
    expect(levels(project.checkProject().findings, "fix", "conflict", "problem", "note")).toEqual([
      note(
        NodePath.join(project.root, ".claude", "skills", "claude-only"),
        `only Claude Code sees this skill; it is not in ${NodePath.join(project.root, ".agents", "skills")}`,
      ),
    ]);
  });

  it("accepts a CLAUDE.md that links to AGENTS.md or imports ./AGENTS.md, and refuses another", () => {
    const project = makeProject(tempFolder);
    project.sync();
    makeLink("AGENTS.md", NodePath.join(project.root, "CLAUDE.md"));
    writeFile(NodePath.join(project.root, "a", "AGENTS.md"), "# A\n");
    writeFile(NodePath.join(project.root, "a", "CLAUDE.md"), "@./AGENTS.md\n");
    writeFile(NodePath.join(project.root, "b", "AGENTS.md"), "# B\n");
    writeFile(NodePath.join(project.root, "b", "CLAUDE.md"), "# B for Claude\n");
    const start = project.projectTree();

    const result = project.syncProject();

    expect(result).toEqual({
      conflicts: [conflictAt(NodePath.join(project.root, "b", "CLAUDE.md"), /^its first line must be @AGENTS\.md$/)],
    });
    expect(project.projectTree()).toEqual(start);
  });

  it("takes a CLAUDE.md that AGENTS.md links to, and asks for no import line in it", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const claudeFile = NodePath.join(project.root, "CLAUDE.md");
    const agentsFile = NodePath.join(project.root, "AGENTS.md");
    NodeFS.rmSync(agentsFile);
    writeFile(claudeFile, "# Project rules\n");
    makeLink("CLAUDE.md", agentsFile);
    git(project.root, "add", "-A");
    const kept = note(claudeFile, `kept: ${agentsFile} is a link to this file, so Claude Code reads its text as it is`);

    expect(project.syncProject()).toEqual({
      changed: [expect.objectContaining({ path: NodePath.join(project.root, ".claude", "skills") })],
      findings: [kept],
    });
    expect(NodeFS.readFileSync(claudeFile, "utf8")).toBe("# Project rules\n");
    expect(project.checkProject().findings).toEqual([kept]);
  });

  it("lists a CLAUDE.md whose AGENTS.md is gone, and a .claude/skills link whose folder is gone, as problems, and keeps them", () => {
    const project = makeProject(tempFolder);
    project.sync();
    writeFile(NodePath.join(project.root, "a", "AGENTS.md"), "# A\n");
    git(project.root, "add", "-A");
    project.syncProject();
    NodeFS.mkdirSync(NodePath.join(project.root, "b"));
    git(project.root, "mv", "a/AGENTS.md", "b/AGENTS.md");
    project.syncProject();
    const aClaude = NodePath.join(project.root, "a", "CLAUDE.md");
    const goneImport = expect.objectContaining({
      level: "problem",
      kind: "instructions",
      agent: "claude",
      path: aClaude,
      text: `it imports ${NodePath.join(project.root, "a", "AGENTS.md")}, which is gone; sync keeps it`,
    });

    expect(project.checkProject().findings).toEqual([goneImport]);

    NodeFS.rmSync(NodePath.join(project.root, ".agents"), { recursive: true });
    const skillsLink = NodePath.join(project.root, ".claude", "skills");
    const start = project.projectTree();
    const goneLink = expect.objectContaining({
      level: "problem",
      kind: "skills",
      agent: "claude",
      path: skillsLink,
      text: `a link to ${NodePath.join(project.root, ".agents", "skills")}, which is gone; sync keeps it`,
    });

    expect(project.syncProject()).toEqual({ changed: [], findings: [goneLink, goneImport] });
    expect(project.projectTree()).toEqual(start);
    expect(project.checkProject().findings).toEqual([goneLink, goneImport]);
  });

  it("takes a .claude/CLAUDE.md that imports ../AGENTS.md in place of a CLAUDE.md, and refuses one that does not", () => {
    const project = makeProject(tempFolder);
    project.sync();
    writeFile(NodePath.join(project.root, ".claude", "CLAUDE.md"), "@../AGENTS.md\n");
    writeFile(NodePath.join(project.root, "sub", "AGENTS.md"), "# Sub\n");
    writeFile(NodePath.join(project.root, "sub", ".claude", "CLAUDE.md"), "# Sub notes\n");

    expect(levels(project.checkProject().findings, "fix", "conflict")).toEqual([
      expect.objectContaining({ level: "fix", path: NodePath.join(project.root, ".claude", "skills") }),
      conflictAt(NodePath.join(project.root, "sub", ".claude", "CLAUDE.md"), "unify-agent-config"),
    ]);

    writeFile(NodePath.join(project.root, "CLAUDE.md"), "# Not an import\n");
    expect(levels(project.checkProject().findings, "conflict")).toContainEqual(
      conflictAt(NodePath.join(project.root, "CLAUDE.md")),
    );
  });

  it("refuses a .claude/skills link to another folder", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const other = NodePath.join(project.root, "other-skills");
    makeSkill(other, "alpha", "# Other\n");
    makeLink("../other-skills", NodePath.join(project.root, ".claude", "skills"));

    expect(levels(project.checkProject().findings, "conflict")).toEqual([
      conflictAt(NodePath.join(project.root, ".claude", "skills"), "a link to ../other-skills"),
    ]);
  });

  it("makes no .claude/skills without canonical skills, and no CLAUDE.md for an AGENTS.md gone from disk", () => {
    const project = makeProject(tempFolder);
    project.sync();
    NodeFS.rmSync(NodePath.join(project.root, ".agents"), { recursive: true });
    NodeFS.rmSync(NodePath.join(project.root, "AGENTS.md"));

    expect(project.syncProject()).toEqual({ changed: [], findings: [] });
    expect(Object.keys(project.projectTree()).filter((key) => !key.startsWith(".git"))).toEqual([]);
  });

  it("works on a folder outside git as its own root", () => {
    const sandbox = makeHome(tempFolder);
    sandbox.sync();
    const folder = tempFolder("agentkit-sync-plain-");
    writeFile(NodePath.join(folder, "AGENTS.md"), "# Plain\n");
    writeFile(NodePath.join(folder, "sub", "AGENTS.md"), "# Not read outside git\n");

    sandbox.sync({ scope: "project", folder });

    expect(NodeFS.readFileSync(NodePath.join(folder, "CLAUDE.md"), "utf8")).toBe("@AGENTS.md\n");
    expect(NodeFS.existsSync(NodePath.join(folder, "sub", "CLAUDE.md"))).toBe(false);
  });

  it("reads the project of the folder, also when GIT_DIR names another repository", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const other = tempFolder("agentkit-sync-other-repo-");
    git(other, "init", "-q");
    const sub = NodePath.join(project.root, "sub");
    NodeFS.mkdirSync(sub);
    vi.stubEnv("GIT_DIR", NodePath.join(other, ".git"));

    project.syncProject(sub);

    expect(NodeFS.readFileSync(NodePath.join(project.root, "CLAUDE.md"), "utf8")).toBe("@AGENTS.md\n");
  });

  it("refuses a different same-named skill in a project folder that agy reads, and notes an identical one", () => {
    const project = makeProject(tempFolder);
    project.sync();
    makeSkill(NodePath.join(project.root, ".agent", "skills"), "alpha", "# Another alpha\n");
    NodeFS.cpSync(
      NodePath.join(project.root, ".agents", "skills", "alpha"),
      NodePath.join(project.root, "_agents", "skills", "alpha"),
      { recursive: true },
    );
    makeSkill(NodePath.join(project.root, ".codex", "skills"), "alpha", "# Codex does not read this\n");

    expect(levels(project.checkProject().findings, "conflict", "note")).toEqual([
      conflictAt(NodePath.join(project.root, ".agent", "skills", "alpha"), "agy also reads"),
      note(
        NodePath.join(project.root, "_agents", "skills", "alpha"),
        `agy lists alpha twice: from here and from ${NodePath.join(project.root, ".agents", "skills")}`,
      ),
    ]);
  });

  it("refuses a .claude/skills link to a copy of the canonical folder, and accepts one that ends there by another way", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const skillsLink = NodePath.join(project.root, ".claude", "skills");
    const copy = tempFolder("agentkit-sync-copy-");
    NodeFS.cpSync(NodePath.join(project.root, ".agents", "skills"), copy, { recursive: true });
    makeLink(copy, skillsLink);

    expect(project.syncProject()).toEqual({ conflicts: [conflictAt(skillsLink, `a link to ${copy}`)] });

    NodeFS.rmSync(skillsLink);
    makeLink(NodePath.join(project.root, ".agents"), NodePath.join(project.root, "alias"));
    makeLink("../alias/skills", skillsLink);
    expect(project.checkProject().findings).not.toContainEqual(expect.objectContaining({ path: skillsLink }));
  });

  it("takes an AGENTS.md of a canonical skill as part of the skill, not as project instructions", () => {
    const project = makeProject(tempFolder);
    const skill = makeSkill(NodePath.join(project.root, ".agents", "skills"), "vendored");
    writeFile(NodePath.join(skill, "AGENTS.md"), "# Vendored\n");
    git(project.root, "add", "-A");

    expect(levels(project.checkProject().findings, "conflict")).toEqual([]);
    expect(isRefusal(project.syncProject())).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(skill, "CLAUDE.md"))).toBe(false);
    expect(NodeFS.readFileSync(NodePath.join(project.root, "CLAUDE.md"), "utf8")).toBe("@AGENTS.md\n");
  });

  it("changes nothing when it checks a project", () => {
    const project = makeProject(tempFolder);
    writeFile(NodePath.join(project.root, "b", "AGENTS.md"), "# B\n");
    writeFile(NodePath.join(project.root, "b", "CLAUDE.md"), "# B for Claude\n");
    const start = { home: project.tree(true), project: project.projectTree(true) };

    expect(blocking(project.checkProject().findings)).not.toEqual([]);
    expect({ home: project.tree(true), project: project.projectTree(true) }).toEqual(start);
  });
});
