import * as NodeFS from "node:fs";
import * as NodePath from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { CheckScope, Finding, SyncScope } from "../abstract/sync.ts";
import { CheckConfig, SyncConfig } from "./index.ts";
import { git, makeLink, useTempFolder, writeFile } from "./tests/kit.ts";

const tempFolder = useTempFolder(afterEach);

const makeSkill = (skillsDir: string, name: string): void => {
  writeFile(NodePath.join(skillsDir, name, "SKILL.md"), `---\nname: ${name}\n---\n`);
};

const snapshotTree = (root: string): Record<string, string> => {
  const entries: Record<string, string> = {};
  const walk = (dir: string, prefix: string): void => {
    for (const name of NodeFS.readdirSync(dir).sort()) {
      const full = NodePath.join(dir, name);
      const key = prefix === "" ? name : `${prefix}/${name}`;
      const stat = NodeFS.lstatSync(full);
      if (stat.isSymbolicLink()) {
        entries[key] = `link:${NodeFS.readlinkSync(full)}`;
      } else if (stat.isDirectory()) {
        entries[key] = "dir";
        walk(full, key);
      } else {
        entries[key] = `file:${NodeFS.readFileSync(full).toString("base64")}`;
      }
    }
  };
  if (NodeFS.existsSync(root)) walk(root, "");
  return entries;
};

const makeGlobalHome = () => {
  const home = tempFolder("agentkit-guard-pins-");
  const canonical = NodePath.join(home, ".agents", "skills");
  const agentsFile = NodePath.join(home, ".agents", "AGENTS.md");
  const claude = NodePath.join(home, ".claude");
  const codex = NodePath.join(home, ".codex");
  const gemini = NodePath.join(home, ".gemini");
  makeSkill(canonical, "alpha");
  writeFile(agentsFile, "# rules\n");
  NodeFS.mkdirSync(claude, { recursive: true });
  NodeFS.mkdirSync(codex, { recursive: true });
  NodeFS.mkdirSync(gemini, { recursive: true });
  return { home, canonical, agentsFile, claude, codex, gemini };
};

const assertRefusedWithParity = (
  scope: SyncScope & CheckScope,
  home: string,
  expectedConflict: Partial<Finding<"conflict">>,
  rootsToKeepUnchanged: ReadonlyArray<string> = [home],
): ReadonlyArray<Finding<"conflict">> => {
  const before = rootsToKeepUnchanged.map(snapshotTree);
  const checked = CheckConfig(scope, home).findings.filter(
    (finding): finding is Finding<"conflict"> => finding.level === "conflict",
  );
  const synced = SyncConfig(scope, home);
  expect("conflicts" in synced).toBe(true);
  if (!("conflicts" in synced)) throw new Error("expected SyncRefusal");
  expect(checked).toEqual(synced.conflicts);
  expect(synced.conflicts).toContainEqual(expect.objectContaining({ level: "conflict", ...expectedConflict }));
  expect(rootsToKeepUnchanged.map(snapshotTree)).toEqual(before);
  return synced.conflicts;
};

describe("sync guard write-collision pins (global single-source)", () => {
  it("refuses a later makesEntry write that lands as an ancestor of an earlier write", () => {
    const h = makeGlobalHome();
    makeSkill(h.canonical, "skills");
    const claudeA = NodePath.join(h.home, "claude-a");
    const claudeB = NodePath.join(h.home, "claude-b");
    NodeFS.mkdirSync(claudeA, { recursive: true });
    NodeFS.mkdirSync(claudeB, { recursive: true });
    // claudeA/skills does not exist yet -> claudeA plans link at claudeA/skills/alpha.
    // claudeB/skills -> claudeA -> claudeB plans link for skill "skills" at claudeA/skills (ancestor!).
    makeLink(claudeA, NodePath.join(claudeB, "skills"));

    assertRefusedWithParity(
      { scope: "global", targets: { claude: [claudeA, claudeB], codex: [], agy: [] } },
      h.home,
      {
        path: NodePath.join(claudeB, "skills", "skills"),
        text: `${NodePath.join(claudeA, "skills", "alpha")}, which sync also writes, is below it`,
      },
    );
  });

  it("refuses a skill link and a hook file write that land on the same physical path", () => {
    const h = makeGlobalHome();
    makeSkill(h.canonical, "hooks.json");
    const agyConfig = NodePath.join(h.gemini, "config");
    NodeFS.mkdirSync(agyConfig, { recursive: true });
    makeLink(agyConfig, NodePath.join(h.claude, "skills"));

    assertRefusedWithParity(
      { scope: "global" },
      h.home,
      {
        kind: "hooks",
        agent: "agy",
        path: NodePath.join(agyConfig, "hooks.json"),
        text: expect.stringContaining(`the same file as ${NodePath.join(h.claude, "skills", "hooks.json")}`),
      },
    );
  });

  it("refuses conflicting claims when two agents need different targets at the same physical entry", () => {
    const h = makeGlobalHome();
    makeSkill(h.canonical, "AGENTS.md");
    makeLink(h.codex, NodePath.join(h.claude, "skills"));

    assertRefusedWithParity(
      { scope: "global", targets: { claude: [h.claude], codex: [h.codex], agy: [] } },
      h.home,
      {
        kind: "instructions",
        agent: "codex",
        path: NodePath.join(h.codex, "AGENTS.md"),
        text: expect.stringContaining(
          `the same entry as ${NodePath.join(h.claude, "skills", "AGENTS.md")}, where Claude Code needs another thing`,
        ),
      },
    );
  });

  it("refuses a hook file symlinked to ~/.agentkit/config.json as a write into a canonical source", () => {
    const h = makeGlobalHome();
    const configFile = NodePath.join(h.home, ".agentkit", "config.json");
    writeFile(configFile, "{}\n");
    const settings = NodePath.join(h.claude, "settings.json");
    makeLink(configFile, settings);

    assertRefusedWithParity(
      { scope: "global" },
      h.home,
      {
        kind: "hooks",
        agent: "claude",
        path: settings,
        text: `it leads through a link into the canonical ${configFile}; sync never writes there`,
      },
    );
  });

  it("refuses a write whose parent folder is a symlink loop (ELOOP) without throwing", () => {
    const h = makeGlobalHome();
    const configDir = NodePath.join(h.gemini, "config");
    makeLink("config", configDir);

    const conflicts = assertRefusedWithParity(
      { scope: "global" },
      h.home,
      {
        path: NodePath.join(configDir, "skills.json"),
        text: expect.stringMatching(/ELOOP|too many symbolic links/i),
      },
    );
    expect(conflicts).toContainEqual(
      expect.objectContaining({
        path: NodePath.join(configDir, "hooks.json"),
        text: expect.stringMatching(/ELOOP|too many symbolic links/i),
      }),
    );
  });
});

describe("sync guard write-collision pins (global multi-source)", () => {
  const makeMultiHome = () => {
    const home = tempFolder("agentkit-guard-multi-");
    const srcA = tempFolder("agentkit-guard-src-");
    const claude = NodePath.join(home, ".claude");
    const codex = NodePath.join(home, ".codex");
    NodeFS.mkdirSync(claude, { recursive: true });
    NodeFS.mkdirSync(codex, { recursive: true });
    writeFile(NodePath.join(srcA, "AGENTS.md"), "# from source A\n");
    makeSkill(NodePath.join(srcA, "skills"), "alpha");
    writeFile(NodePath.join(home, ".agentkit", "config.json"), `${JSON.stringify({ sources: [srcA] }, null, 2)}\n`);
    return { home, srcA, claude, codex };
  };

  it("refuses a stage-1 skill materialization write that lands inside a configured source subfolder", () => {
    const { home, srcA } = makeMultiHome();
    const targetSub = NodePath.join(srcA, "skills", "alpha");
    makeLink(targetSub, NodePath.join(home, ".agents", "skills"));

    assertRefusedWithParity(
      { scope: "global" },
      home,
      {
        kind: "skills",
        path: NodePath.join(home, ".agents", "skills", "alpha"),
        text: `it leads through a link into the canonical ${NodePath.join(srcA, "skills")}; sync never writes there`,
      },
      [home, srcA],
    );
  });

  it("refuses a stage-2 write landing on a configured source hook file or inside a configured source skills folder", () => {
    const { home, srcA, claude } = makeMultiHome();
    const srcRule = NodePath.join(srcA, "hooks", "guard.json");
    writeFile(srcRule, JSON.stringify({ events: ["Stop"], command: ["/bin/sh"] }));
    const settings = NodePath.join(claude, "settings.json");
    makeLink(srcRule, settings);

    assertRefusedWithParity(
      { scope: "global" },
      home,
      {
        kind: "hooks",
        agent: "claude",
        path: settings,
        text: `it leads through a link into the canonical ${NodePath.join(srcA, "hooks")}; sync never writes there`,
      },
      [home, srcA],
    );

    // Stage-2 CLAUDE.md inside a custom Claude target pointing to srcA/skills is also refused.
    NodeFS.unlinkSync(settings);
    const linkedClaude = NodePath.join(home, "linked-claude");
    makeLink(NodePath.join(srcA, "skills"), linkedClaude);
    assertRefusedWithParity(
      { scope: "global", targets: { claude: [linkedClaude], codex: [], agy: [] } },
      home,
      {
        kind: "instructions",
        agent: "claude",
        path: NodePath.join(linkedClaude, "CLAUDE.md"),
        text: `it leads through a link into the canonical ${NodePath.join(srcA, "skills")}; sync never writes there`,
      },
      [home, srcA],
    );
  });

  it("refuses a stage-2 write landing on a not-yet-created generated ~/.agents/AGENTS.md", () => {
    const { home, srcA, claude } = makeMultiHome();
    makeSkill(NodePath.join(srcA, "skills"), "AGENTS.md");
    NodeFS.mkdirSync(NodePath.join(home, ".agents"), { recursive: true });
    // ~/.agents/AGENTS.md does not exist on disk yet, only planned by stage 1.
    makeLink(NodePath.join(home, ".agents"), NodePath.join(claude, "skills"));

    assertRefusedWithParity(
      { scope: "global", targets: { claude: [claude], codex: [], agy: [] } },
      home,
      {
        kind: "skills",
        agent: "claude",
        path: NodePath.join(claude, "skills", "AGENTS.md"),
        text: `it leads through a link into the canonical ${NodePath.join(home, ".agents", "AGENTS.md")}; sync never writes there`,
      },
      [home, srcA],
    );
  });

  it("refuses a stage-2 write landing inside a custom Codex target's read-only skills folder", () => {
    const { home, srcA, claude } = makeMultiHome();
    const customCodex = tempFolder("agentkit-guard-codex-");
    const codexSkills = NodePath.join(customCodex, "skills");
    NodeFS.mkdirSync(codexSkills, { recursive: true });
    makeLink(codexSkills, NodePath.join(claude, "skills"));

    assertRefusedWithParity(
      { scope: "global", targets: { claude: [claude], codex: [customCodex], agy: [] } },
      home,
      {
        kind: "skills",
        agent: "claude",
        path: NodePath.join(claude, "skills", "alpha"),
        text: `Codex also reads skills in ${codexSkills}, where sync writes nothing`,
      },
      [home, srcA, customCodex],
    );
  });
});

describe("sync guard write-collision pins (project scope)", () => {
  const makeProject = () => {
    const home = tempFolder("agentkit-guard-proj-home-");
    const root = tempFolder("agentkit-guard-proj-root-");
    makeSkill(NodePath.join(root, ".agents", "skills"), "alpha");
    writeFile(NodePath.join(root, "AGENTS.md"), "# project\n");
    return { home, root };
  };

  it("refuses project .claude/skills writes that land in agy's read-only .agent/skills folder", () => {
    const { home, root } = makeProject();
    NodeFS.mkdirSync(NodePath.join(root, ".agent"), { recursive: true });
    makeLink(NodePath.join(root, ".agent"), NodePath.join(root, ".claude"));

    assertRefusedWithParity(
      { scope: "project", folder: root },
      home,
      {
        kind: "skills",
        agent: "claude",
        path: NodePath.join(root, ".claude", "skills"),
        text: `agy also reads skills in ${NodePath.join(root, ".agent", "skills")}, where sync writes nothing`,
      },
      [root],
    );
  });

  it("refuses project writes that land inside a canonical project skill folder", () => {
    const { home, root } = makeProject();
    const canonicalSkill = NodePath.join(root, ".agents", "skills", "alpha");
    makeLink(canonicalSkill, NodePath.join(root, ".claude"));

    assertRefusedWithParity(
      { scope: "project", folder: root },
      home,
      {
        kind: "skills",
        agent: "claude",
        path: NodePath.join(root, ".claude", "skills"),
        text: `it leads through a link into the canonical ${NodePath.join(root, ".agents", "skills")}; sync never writes there`,
      },
      [root],
    );
  });

  it("refuses conflicting project skill and instruction claims on the same path", () => {
    const { home, root } = makeProject();
    git(root, "init", "-q");
    makeSkill(NodePath.join(root, ".agents", "skills"), "CLAUDE.md");
    const skillsDir = NodePath.join(root, ".claude", "skills");
    writeFile(NodePath.join(skillsDir, "AGENTS.md"), "# nested instructions\n");

    assertRefusedWithParity(
      { scope: "project", folder: root },
      home,
      {
        kind: "instructions",
        agent: "claude",
        path: NodePath.join(skillsDir, "CLAUDE.md"),
        text: expect.stringContaining(
          `the same entry as ${NodePath.join(skillsDir, "CLAUDE.md")}, where Claude Code needs another thing`,
        ),
      },
      [root],
    );
  });
});
