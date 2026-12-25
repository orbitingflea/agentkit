import { describe, expect, it } from "vitest";

import { runnerPaths } from "../hooks/shapes.ts";
import { guardWrites } from "./guard.ts";
import {
  expectRefused,
  makeLink,
  makeSkill,
  makeSourcedHome,
  syncedSkillsPath,
  useTempFolder,
  writeFile,
} from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

describe("D7: single-pass guardWrites across materialize and agents zones", () => {
  it("refuses a stage-2 skill link that lands on stage-1 synced-skills.json", () => {
    const { home, srcA, claude, statePath } = makeSourcedHome(tempFolder);
    makeSkill(NodePath.join(srcA, "skills"), "synced-skills.json");
    const stateDir = NodePath.dirname(statePath);
    NodeFS.mkdirSync(stateDir, { recursive: true });
    makeLink(stateDir, NodePath.join(claude, "skills"));

    expectRefused({ scope: "global" }, home, {
      kind: "skills",
      agent: "claude",
      path: NodePath.join(claude, "skills", "synced-skills.json"),
      text: `the same file as ${statePath}, which sync also writes`,
    }, [home, srcA]);
  });

  it("refuses a stage-2 hook file write symlinked to stage-1 synced-skills.json", () => {
    const { home, srcA, claude, statePath } = makeSourcedHome(tempFolder);
    writeFile(statePath, `${JSON.stringify({ links: {} }, null, 2)}\n`);
    const settings = NodePath.join(claude, "settings.json");
    makeLink(statePath, settings);

    expectRefused({ scope: "global" }, home, {
      kind: "hooks",
      agent: "claude",
      path: settings,
      text: `the same file as ${statePath}, which sync also writes`,
    }, [home, srcA]);
  });

  it("refuses a stage-2 entry that lands as an ancestor of stage-1 synced-skills.json", () => {
    const { home, srcA, claude, statePath } = makeSourcedHome(tempFolder);
    makeSkill(NodePath.join(srcA, "skills"), "state");
    makeLink(NodePath.join(home, ".agentkit"), NodePath.join(claude, "skills"));

    expectRefused({ scope: "global" }, home, {
      kind: "skills",
      agent: "claude",
      path: NodePath.join(claude, "skills", "state"),
      text: `${statePath}, which sync also writes, is below it`,
    }, [home, srcA]);
  });

  it("refuses a stage-2 hook file write symlinked to synced-skills.json during managed-state cleanup", () => {
    const home = tempFolder("agentkit-d7-cleanup-");
    const claude = NodePath.join(home, ".claude");
    NodeFS.mkdirSync(claude, { recursive: true });
    const goneTarget = NodePath.join(home, "gone-src", "skills", "alpha");
    const canonicalSkill = NodePath.join(home, ".agents", "skills", "alpha");
    makeLink(goneTarget, canonicalSkill);
    const statePath = syncedSkillsPath(home);
    writeFile(statePath, `${JSON.stringify({ links: { alpha: goneTarget } }, null, 2)}\n`);
    const settings = NodePath.join(claude, "settings.json");
    makeLink(statePath, settings);

    expectRefused({ scope: "global" }, home, {
      kind: "hooks",
      agent: "claude",
      path: settings,
      text: `the same file as ${statePath}, which sync also writes`,
    });
  });

  it("judges a state op through its last symlink for source bounds and dangling links", () => {
    const home = tempFolder("agentkit-d7-state-");
    const canonical = NodePath.join(home, "canonical.json");
    writeFile(canonical, "{}\n");
    const stateDir = runnerPaths(home).stateDir;
    const stateLink = NodePath.join(stateDir, "synced-skills.json");
    makeLink(canonical, stateLink);
    const danglingLink = NodePath.join(stateDir, "dangling.json");
    makeLink(NodePath.join(home, "nonexistent.json"), danglingLink);

    const bounds = { sources: [canonical], readOnly: new Map(), root: null };
    const guarded = guardWrites(
      [
        {
          zone: "materialize",
          item: {
            level: "fix",
            kind: "skills",
            agent: null,
            path: stateLink,
            text: "record managed skill links",
            op: { op: "state", home, path: stateLink, before: null, content: "{}\n" },
          },
        },
        {
          zone: "materialize",
          item: {
            level: "fix",
            kind: "skills",
            agent: null,
            path: danglingLink,
            text: "record managed skill links",
            op: { op: "state", home, path: danglingLink, before: null, content: "{}\n" },
          },
        },
      ],
      { materialize: bounds, agents: bounds },
    );

    expect(guarded).toEqual([
      expect.objectContaining({
        level: "conflict",
        path: stateLink,
        text: `it leads through a link into the canonical ${canonical}; sync never writes there`,
      }),
      expect.objectContaining({
        level: "conflict",
        path: danglingLink,
        text: `cannot reach its folder: ${danglingLink} is a link to nothing`,
      }),
    ]);
  });
});
