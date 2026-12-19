import { describe, expect, it } from "vitest";

import {
  conflictAt,
  git,
  levels,
  makeHome,
  makeLink,
  makeProject,
  tree,
  useTempFolder,
  writeFile,
} from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

describe("SyncConfig, project scope (hooks and guards)", () => {
  it("refuses a write that a link leads into a project hooks folder, and changes nothing", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const hooksDir = NodePath.join(project.root, ".agentkit", "hooks");
    writeFile(NodePath.join(hooksDir, "stop.json"), JSON.stringify({ events: ["Stop"], command: ["true"] }));
    makeLink(".agentkit/hooks", NodePath.join(project.root, ".claude"));
    git(project.root, "add", "-A");
    const start = project.projectTree();

    expect(project.syncProject()).toEqual({
      conflicts: [
        conflictAt(NodePath.join(project.root, ".claude", "skills"), `it leads through a link into the canonical ${hooksDir}`),
      ],
    });
    expect(project.projectTree()).toEqual(start);
  });

  it.skipIf(process.getuid?.() === 0)("lists a listed AGENTS.md in a folder that cannot be read as a problem", () => {
    const project = makeProject(tempFolder);
    const locked = NodePath.join(project.root, "locked");
    writeFile(NodePath.join(locked, "AGENTS.md"), "# Locked\n");
    git(project.root, "add", "-A");
    project.sync();
    project.syncProject();
    NodeFS.chmodSync(locked, 0o000);

    const findings = project.checkProject().findings;

    NodeFS.chmodSync(locked, 0o755);
    expect(levels(findings, "problem")).toContainEqual(
      expect.objectContaining({
        kind: "instructions",
        path: NodePath.join(locked, "AGENTS.md"),
        text: expect.stringMatching(/^cannot read it: EACCES.*, so no agent reads it$/),
      }),
    );
  });

  it("reports a working folder that is gone as a conflict, and does not throw", () => {
    const sandbox = makeHome(tempFolder);
    const gone = NodeFS.mkdtempSync(NodePath.join(sandbox.home, "gone-"));
    const start = process.cwd();
    process.chdir(gone);
    NodeFS.rmdirSync(gone);

    const results = (() => {
      try {
        return {
          check: sandbox.check({ scope: "project", folder: "." }).findings,
          sync: sandbox.sync({ scope: "project", folder: "." }),
          targets: levels(sandbox.check({ scope: "global", targets: { claude: ["claude-b"] } }).findings, "conflict"),
        };
      } finally {
        process.chdir(start);
      }
    })();

    expect(results).toEqual({
      check: [conflictAt(".", "ENOENT")],
      sync: { conflicts: [conflictAt(".", "ENOENT")] },
      targets: [conflictAt("claude-b", "ENOENT")],
    });
  });

  it("refuses a write whose folder leads out of the project through a link", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const outside = tempFolder("agentkit-sync-outside-");
    makeLink(outside, NodePath.join(project.root, ".claude"));
    const start = { project: project.projectTree(), outside: tree(outside) };

    expect(project.syncProject()).toEqual({
      conflicts: [conflictAt(NodePath.join(project.root, ".claude", "skills"), "leads out of the project")],
    });
    expect({ project: project.projectTree(), outside: tree(outside) }).toEqual(start);
  });

  it("refuses a folder where git fails for another reason than no repository", () => {
    const project = makeProject(tempFolder);

    expect(project.syncProject(NodePath.join(project.root, ".git"))).toEqual({
      conflicts: [
        expect.objectContaining({
          level: "conflict",
          path: NodePath.join(project.root, ".git"),
          text: expect.stringContaining("git cannot find the project root"),
        }),
      ],
    });
  });

  it("checks the hook wiring of every target and the project's hook rules, as problems", () => {
    const project = makeProject(tempFolder);
    const nested = NodePath.join(project.root, "pkg");
    writeFile(
      NodePath.join(project.root, ".agentkit", "hooks", "top.json"),
      JSON.stringify({ events: ["Stop"], command: ["top.sh"] }),
    );
    writeFile(
      NodePath.join(nested, ".agentkit", "hooks", "nested.json"),
      JSON.stringify({ events: ["Never"], command: ["x"] }),
    );
    git(project.root, "add", "-A");
    const claudeB = tempFolder("agentkit-sync-claude-b-");

    const findings = project.checkProject(project.root, { claude: [project.claude, claudeB] }).findings;

    expect(levels(findings, "fix", "conflict")).toEqual([
      expect.objectContaining({ level: "fix", path: NodePath.join(project.root, ".claude", "skills") }),
      expect.objectContaining({ level: "fix", path: NodePath.join(project.root, "CLAUDE.md") }),
    ]);
    const problems = levels(findings, "problem");
    expect(problems).toContainEqual(
      expect.objectContaining({
        kind: "hooks",
        agent: "claude",
        path: NodePath.join(claudeB, "settings.json"),
        text: "not wired (add the Claude hook entries); run sync global",
      }),
    );
    expect(problems).toContainEqual(
      expect.objectContaining({
        path: NodePath.join(project.root, ".agentkit", "hooks", "top.json"),
        text: "top.sh is not in the hooks folder and not on PATH",
      }),
    );
    expect(problems).toContainEqual(
      expect.objectContaining({ path: NodePath.join(nested, ".agentkit", "hooks", "nested.json") }),
    );

    project.sync({ scope: "global", targets: { claude: [project.claude, claudeB] } });
    expect(
      levels(project.checkProject(project.root, { claude: [project.claude, claudeB] }).findings, "problem").filter(
        (finding) => finding.text.includes("not wired"),
      ),
    ).toEqual([]);
  });

  it("lists a missing named target as a problem in project scope", () => {
    const project = makeProject(tempFolder);
    project.sync();
    project.syncProject();

    expect(
      project.checkProject(project.root, { codex: [NodePath.join(project.home, "nowhere")] }).findings,
    ).toEqual([
      expect.objectContaining({ level: "problem", agent: "codex", text: "the target folder does not exist" }),
    ]);
  });

  it("refuses a write below a folder of the project that is a link to nothing", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const claudeFolder = NodePath.join(project.root, ".claude");
    makeLink("../agentkit-sync-missing/claude", claudeFolder);
    const start = project.projectTree();

    expect(project.syncProject()).toEqual({
      conflicts: [conflictAt(NodePath.join(claudeFolder, "skills"), `${claudeFolder} is a link to nothing`)],
    });
    expect(project.projectTree()).toEqual(start);
  });

  it.skipIf(process.getuid?.() === 0)("refuses a project folder that it cannot read, and a check does not throw for it", () => {
    const sandbox = makeHome(tempFolder);
    const locked = NodePath.join(sandbox.home, "locked");
    NodeFS.mkdirSync(NodePath.join(locked, "sub"), { recursive: true });
    const loop = NodePath.join(sandbox.home, "loop");
    makeLink(loop, loop);
    const folders = [NodePath.join(locked, "sub"), loop];
    NodeFS.chmodSync(locked, 0o000);

    const results = folders.map((folder) => ({
      check: levels(sandbox.check({ scope: "project", folder }).findings, "conflict"),
      sync: sandbox.sync({ scope: "project", folder }),
    }));

    NodeFS.chmodSync(locked, 0o755);
    expect(results).toEqual([
      { check: [conflictAt(folders[0] ?? "", "EACCES")], sync: { conflicts: [conflictAt(folders[0] ?? "", "EACCES")] } },
      { check: [conflictAt(loop, "ELOOP")], sync: { conflicts: [conflictAt(loop, "ELOOP")] } },
    ]);
  });

  it("checks the rules of a hooks folder that git lists as a link, and each rule folder once", () => {
    const project = makeProject(tempFolder);
    project.sync();
    const rules = tempFolder("agentkit-sync-rules-");
    writeFile(NodePath.join(rules, "bad.json"), JSON.stringify({ events: ["Never"], command: ["x"] }));
    makeLink(rules, NodePath.join(project.root, "pkg", ".agentkit", "hooks"));
    const top = NodePath.join(project.root, ".agentkit", "hooks", "top.json");
    writeFile(top, JSON.stringify({ events: ["Never"], command: ["x"] }));
    git(project.root, "add", "-A");

    const paths = levels(project.checkProject().findings, "problem").map((finding) => finding.path);

    expect(paths.filter((path) => path?.endsWith(".json"))).toEqual([
      top,
      NodePath.join(project.root, "pkg", ".agentkit", "hooks", "bad.json"),
    ]);
  });

  it("checks a hooks folder that git lists only through files deeper in it", () => {
    const project = makeProject(tempFolder);
    const hooksDir = NodePath.join(project.root, "pkg", ".agentkit", "hooks");
    writeFile(NodePath.join(hooksDir, "scripts", "keep"), "");
    writeFile(NodePath.join(project.root, ".gitignore"), "*.json\n");
    writeFile(NodePath.join(hooksDir, "stop.json"), "{ not json");
    git(project.root, "add", "-A");

    expect(levels(project.checkProject().findings, "problem")).toContainEqual(
      expect.objectContaining({ kind: "hooks", path: NodePath.join(hooksDir, "stop.json") }),
    );
  });

  it.skipIf(process.getuid?.() === 0)("lists a project AGENTS.md that cannot be read as a problem", () => {
    const project = makeProject(tempFolder);
    const file = NodePath.join(project.root, "AGENTS.md");
    NodeFS.chmodSync(file, 0o000);

    const findings = project.checkProject().findings;

    NodeFS.chmodSync(file, 0o644);
    expect(levels(findings, "problem")).toContainEqual(
      expect.objectContaining({ kind: "instructions", path: file, text: expect.stringContaining("cannot be read") }),
    );
  });
});
