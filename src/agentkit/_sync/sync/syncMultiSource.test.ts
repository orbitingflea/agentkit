import { describe, expect, it } from "vitest";

import { CheckConfig, SyncConfig } from "./index.ts";
import { makeLink, useTempFolder, writeFile } from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

describe("SyncConfig and CheckConfig with multi-source ~/.agentkit/config.json", () => {
  const makeFreshMultiHome = () => {
    const home = tempFolder("agentkit-multi-home-");
    for (const dir of [".claude", ".codex", ".gemini", ".agentkit"]) {
      NodeFS.mkdirSync(NodePath.join(home, dir), { recursive: true });
    }
    const srcA = tempFolder("agentkit-src-a-");
    const srcB = tempFolder("agentkit-src-b-");
    return { home, srcA, srcB };
  };

  const writeConfig = (home: string, value: unknown): void => {
    writeFile(NodePath.join(home, ".agentkit", "config.json"), `${JSON.stringify(value, null, 2)}\n`);
  };

  it("synthesizes AGENTS.md in source order, materializes skills alongside external skills, and is idempotent", () => {
    const { home, srcA, srcB } = makeFreshMultiHome();
    writeFile(NodePath.join(srcA, "AGENTS.md"), "# Shared Rules\nRule A.\n");
    writeFile(NodePath.join(srcB, "AGENTS.md"), "# Local Rules\nRule B.\n");
    writeFile(NodePath.join(srcA, "skills", "shared-skill", "SKILL.md"), "---\nname: shared-skill\n---\n");
    writeFile(NodePath.join(srcB, "skills", "local-skill", "SKILL.md"), "---\nname: local-skill\n---\n");
    // External skill already in ~/.agents/skills must stay untouched and sync to Claude.
    const externalDir = tempFolder("agentkit-ext-skill-");
    writeFile(NodePath.join(externalDir, "SKILL.md"), "---\nname: ext-skill\n---\n");
    makeLink(externalDir, NodePath.join(home, ".agents", "skills", "ext-skill"));
    writeConfig(home, { sources: [srcA, srcB] });

    const beforeCheck = CheckConfig({ scope: "global" }, home);
    const first = SyncConfig({ scope: "global" }, home);
    expect("changed" in first).toBe(true);
    if (!("changed" in first)) return;
    expect(beforeCheck.findings.filter((f) => f.level === "fix")).toEqual(first.changed);

    const agentsText = NodeFS.readFileSync(NodePath.join(home, ".agents", "AGENTS.md"), "utf8");
    expect(agentsText).toBe(
      `<!-- agentkit:generated -->\n<!-- source: ${NodePath.join(srcA, "AGENTS.md")} -->\n# Shared Rules\nRule A.\n\n<!-- source: ${NodePath.join(srcB, "AGENTS.md")} -->\n# Local Rules\nRule B.\n`,
    );
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "shared-skill"))).toBe(
      NodePath.join(srcA, "skills", "shared-skill"),
    );
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "local-skill"))).toBe(
      NodePath.join(srcB, "skills", "local-skill"),
    );
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "ext-skill"))).toBe(externalDir);
    for (const name of ["shared-skill", "local-skill", "ext-skill"]) {
      expect(NodeFS.readlinkSync(NodePath.join(home, ".claude", "skills", name))).toBe(
        `../../.agents/skills/${name}`,
      );
    }
    expect(NodeFS.readlinkSync(NodePath.join(home, ".codex", "AGENTS.md"))).toBe("../.agents/AGENTS.md");
    expect(NodeFS.readlinkSync(NodePath.join(home, ".gemini", "AGENTS.md"))).toBe("../.agents/AGENTS.md");
    expect(NodeFS.readFileSync(NodePath.join(home, ".claude", "CLAUDE.md"), "utf8")).toBe(
      `@${NodePath.join(home, ".agents", "AGENTS.md")}\n`,
    );
    expect(JSON.parse(NodeFS.readFileSync(NodePath.join(home, ".gemini", "config", "skills.json"), "utf8"))).toEqual({
      entries: [{ path: NodePath.join(home, ".agents", "skills") }],
    });

    // Second sync changes nothing and check is clean.
    const second = SyncConfig({ scope: "global" }, home);
    expect(second).toEqual({ changed: [], findings: [] });
    expect(CheckConfig({ scope: "global" }, home).findings).toEqual([]);

    // Updating a source AGENTS.md updates the generated file.
    writeFile(NodePath.join(srcB, "AGENTS.md"), "# Local Rules\nRule B2.\n");
    const updated = SyncConfig({ scope: "global" }, home);
    expect("changed" in updated && updated.changed.map((c) => c.path)).toEqual([
      NodePath.join(home, ".agents", "AGENTS.md"),
    ]);
    expect(NodeFS.readFileSync(NodePath.join(home, ".agents", "AGENTS.md"), "utf8")).toContain("Rule B2.");

    // Removing a skill from a source cleans both ~/.agents/skills and ~/.claude/skills links, keeping external.
    NodeFS.rmSync(NodePath.join(srcB, "skills", "local-skill"), { recursive: true, force: true });
    const pruned = SyncConfig({ scope: "global" }, home);
    expect("changed" in pruned).toBe(true);
    expect(NodeFS.existsSync(NodePath.join(home, ".agents", "skills", "local-skill"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(home, ".claude", "skills", "local-skill"))).toBe(false);
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "ext-skill"))).toBe(externalDir);

    // Moving a skill between sources atomically relinks it.
    NodeFS.renameSync(
      NodePath.join(srcA, "skills", "shared-skill"),
      NodePath.join(srcB, "skills", "shared-skill"),
    );
    const moved = SyncConfig({ scope: "global" }, home);
    expect("changed" in moved).toBe(true);
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "shared-skill"))).toBe(
      NodePath.join(srcB, "skills", "shared-skill"),
    );
    expect(CheckConfig({ scope: "global" }, home).findings).toEqual([]);

    // A link stays ours while its source is a dead link.
    const statePath = NodePath.join(home, ".agentkit", "state", "synced-skills.json");
    const recorded = NodeFS.readFileSync(statePath, "utf8");
    NodeFS.rmSync(NodePath.join(srcB, "skills", "shared-skill"), { recursive: true });
    NodeFS.symlinkSync("/nonexistent", NodePath.join(srcA, "skills", "shared-skill"));
    expect("changed" in SyncConfig({ scope: "global" }, home)).toBe(true);
    expect(NodeFS.readFileSync(statePath, "utf8")).toBe(recorded);
  });

  it("refuses on duplicate skills across sources, external skill collisions, non-generated AGENTS.md, and duplicate hooks", () => {
    const { home, srcA, srcB } = makeFreshMultiHome();
    writeFile(NodePath.join(srcA, "AGENTS.md"), "# A\n");
    writeFile(NodePath.join(home, ".agents", "AGENTS.md"), "# Hand edited\n");
    writeFile(NodePath.join(srcA, "skills", "dup-skill", "SKILL.md"), "---\nname: dup-skill\n---\n");
    writeFile(NodePath.join(srcB, "skills", "dup-skill", "SKILL.md"), "---\nname: dup-skill\n---\n");
    writeFile(NodePath.join(srcA, "skills", "ext-clash", "SKILL.md"), "---\nname: ext-clash\n---\n");
    writeFile(NodePath.join(home, ".agents", "skills", "ext-clash", "SKILL.md"), "---\nname: ext-clash\n---\n");
    writeFile(
      NodePath.join(srcA, "hooks", "dup-hook.json"),
      JSON.stringify({ events: ["Stop"], command: ["/bin/sh"] }),
    );
    writeFile(
      NodePath.join(srcB, "hooks", "dup-hook.json"),
      JSON.stringify({ events: ["Stop"], command: ["/bin/sh"] }),
    );
    writeConfig(home, { sources: [srcA, srcB] });

    const refused = SyncConfig({ scope: "global" }, home);
    expect("conflicts" in refused).toBe(true);
    if (!("conflicts" in refused)) return;
    expect(refused.conflicts).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ kind: "skills", path: NodePath.join(srcB, "skills", "dup-skill") }),
        expect.objectContaining({ kind: "skills", path: NodePath.join(home, ".agents", "skills", "ext-clash") }),
        expect.objectContaining({ kind: "instructions", path: NodePath.join(home, ".agents", "AGENTS.md") }),
        expect.objectContaining({ kind: "hooks", path: NodePath.join(srcB, "hooks", "dup-hook.json") }),
      ]),
    );
    // Nothing was changed on refusal.
    expect(NodeFS.readFileSync(NodePath.join(home, ".agents", "AGENTS.md"), "utf8")).toBe("# Hand edited\n");
    expect(NodeFS.existsSync(NodePath.join(home, ".claude", "CLAUDE.md"))).toBe(false);
    // CheckConfig matches SyncConfig conflicts exactly.
    const check = CheckConfig({ scope: "global" }, home);
    expect(check.findings.filter((f) => f.level === "conflict")).toEqual(refused.conflicts);
  });

  it("refuses on invalid config.json or missing source folder and notes unmatched disabledHooks", () => {
    const { home, srcA } = makeFreshMultiHome();
    writeFile(NodePath.join(srcA, "AGENTS.md"), "# A\n");
    writeConfig(home, { sources: [srcA, NodePath.join(home, "no-such-source")] });

    const refused = SyncConfig({ scope: "global" }, home);
    expect("conflicts" in refused).toBe(true);
    if ("conflicts" in refused) {
      expect(refused.conflicts).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            path: NodePath.join(home, "no-such-source"),
            text: "source folder does not exist",
          }),
        ]),
      );
    }

    writeConfig(home, { sources: [srcA], disabledHooks: ["nonexistent_hook"] });
    const ok = SyncConfig({ scope: "global" }, home);
    expect("changed" in ok).toBe(true);
    if ("findings" in ok) {
      expect(ok.findings).toContainEqual(
        expect.objectContaining({
          level: "note",
          kind: "hooks",
          path: NodePath.join(home, ".agentkit", "config.json"),
          text: 'disabled hook "nonexistent_hook" matches no user hook rule',
        }),
      );
    }
  });

  it("prunes stale links when a source's entire skills/ directory is removed, and handles ~ as a source", () => {
    const { home, srcA, srcB } = makeFreshMultiHome();
    writeFile(NodePath.join(srcA, "skills", "only", "SKILL.md"), "---\nname: only\n---\n");
    writeFile(NodePath.join(home, "AGENTS.md"), "# Home Source\n");
    writeConfig(home, { sources: ["~", srcA, srcB] });

    const first = SyncConfig({ scope: "global" }, home);
    expect("changed" in first).toBe(true);
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "only"))).toBe(
      NodePath.join(srcA, "skills", "only"),
    );

    // Move skill to srcB and remove srcA/skills completely (as Git does when empty).
    writeFile(NodePath.join(srcB, "skills", "only", "SKILL.md"), "---\nname: only\n---\n");
    NodeFS.rmSync(NodePath.join(srcA, "skills"), { recursive: true, force: true });
    const moved = SyncConfig({ scope: "global" }, home);
    expect("changed" in moved).toBe(true);
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "only"))).toBe(
      NodePath.join(srcB, "skills", "only"),
    );

    // Delete srcB/skills completely; stale link in ~/.agents/skills and ~/.claude/skills is pruned.
    NodeFS.rmSync(NodePath.join(srcB, "skills"), { recursive: true, force: true });
    const pruned = SyncConfig({ scope: "global" }, home);
    expect("changed" in pruned).toBe(true);
    expect(NodeFS.existsSync(NodePath.join(home, ".agents", "skills", "only"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(home, ".claude", "skills", "only"))).toBe(false);
  });

  it("refuses stage1 writes into a read-only agent skills folder, and recognizes identical copies on first sync", () => {
    const { home, srcA } = makeFreshMultiHome();
    writeFile(NodePath.join(srcA, "AGENTS.md"), "# A\n");
    writeFile(NodePath.join(srcA, "skills", "copied", "SKILL.md"), "---\nname: copied\n---\n");
    // Identical copy in ~/.claude/skills before first multi-source sync is kept with a note, not refused.
    writeFile(NodePath.join(home, ".claude", "skills", "copied", "SKILL.md"), "---\nname: copied\n---\n");
    writeConfig(home, { sources: [srcA] });

    const synced = SyncConfig({ scope: "global" }, home);
    expect("changed" in synced).toBe(true);
    if ("findings" in synced) {
      expect(synced.findings).toContainEqual(
        expect.objectContaining({
          level: "note",
          kind: "skills",
          agent: "claude",
          path: NodePath.join(home, ".claude", "skills", "copied"),
        }),
      );
    }

    // Symlinking ~/.agents/skills to ~/.codex/skills causes stage1 to refuse instead of writing there.
    const { home: home2, srcA: src2 } = makeFreshMultiHome();
    writeFile(NodePath.join(src2, "AGENTS.md"), "# A\n");
    writeFile(NodePath.join(src2, "skills", "alpha", "SKILL.md"), "---\nname: alpha\n---\n");
    NodeFS.mkdirSync(NodePath.join(home2, ".codex", "skills"), { recursive: true });
    makeLink(NodePath.join(home2, ".codex", "skills"), NodePath.join(home2, ".agents", "skills"));
    writeConfig(home2, { sources: [src2] });

    const refused = SyncConfig({ scope: "global" }, home2);
    expect("conflicts" in refused).toBe(true);
    expect(NodeFS.readdirSync(NodePath.join(home2, ".codex", "skills"))).toEqual([]);
  });

  it("removes stale generated AGENTS.md when no source provides one, and prunes managed skills when a source is removed from config.json", () => {
    const { home, srcA, srcB } = makeFreshMultiHome();
    writeFile(NodePath.join(srcA, "AGENTS.md"), "# A\n");
    writeFile(NodePath.join(srcA, "skills", "from-a", "SKILL.md"), "---\nname: from-a\n---\n");
    writeFile(NodePath.join(srcB, "skills", "from-b", "SKILL.md"), "---\nname: from-b\n---\n");
    writeConfig(home, { sources: [srcA, srcB] });

    const first = SyncConfig({ scope: "global" }, home);
    expect("changed" in first).toBe(true);
    expect(NodeFS.existsSync(NodePath.join(home, ".agents", "AGENTS.md"))).toBe(true);
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "from-a"))).toBe(
      NodePath.join(srcA, "skills", "from-a"),
    );

    // Remove srcA from config.json completely; from-a is pruned and stale generated AGENTS.md is deleted.
    writeConfig(home, { sources: [srcB] });
    const removedA = SyncConfig({ scope: "global" }, home);
    expect("changed" in removedA).toBe(true);
    expect(NodeFS.existsSync(NodePath.join(home, ".agents", "AGENTS.md"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(home, ".agents", "skills", "from-a"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(home, ".claude", "skills", "from-a"))).toBe(false);
    expect(NodeFS.readlinkSync(NodePath.join(home, ".agents", "skills", "from-b"))).toBe(
      NodePath.join(srcB, "skills", "from-b"),
    );

    // Delete config.json completely; from-b is also pruned and repeat sync changes nothing.
    NodeFS.unlinkSync(NodePath.join(home, ".agentkit", "config.json"));
    const cleared = SyncConfig({ scope: "global" }, home);
    expect("changed" in cleared).toBe(true);
    expect(NodeFS.existsSync(NodePath.join(home, ".agents", "skills", "from-b"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(home, ".claude", "skills", "from-b"))).toBe(false);

    const repeat = SyncConfig({ scope: "global" }, home);
    expect("changed" in repeat && repeat.changed).toEqual([]);
  });
});
