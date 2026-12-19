import { describe, expect, it } from "vitest";

import { applyOp } from "./apply.ts";
import { planConfig } from "./plan.ts";
import { makeHome as createHome, makeLink, useTempFolder, writeFile } from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeHome = () => createHome(tempFolder);

describe("binary-only hooks runner in sync", () => {
  it("removes stale regular .mjs modules on global sync and keeps directories and links in hooks-runner", () => {
    const sandbox = makeHome();
    sandbox.sync();
    const runnerDir = NodePath.join(sandbox.home, ".agentkit", "hooks-runner");
    const staleCli = NodePath.join(runnerDir, "cli.mjs");
    const retired = NodePath.join(runnerDir, "retired.mjs");
    const archiveNote = NodePath.join(runnerDir, "archive.mjs", "notes");
    const elsewhere = NodePath.join(sandbox.home, "elsewhere.mjs");
    const customLink = NodePath.join(runnerDir, "custom.mjs");
    writeFile(staleCli, "export {};\n");
    writeFile(retired, "export {};\n");
    writeFile(archiveNote, "mine\n");
    writeFile(elsewhere, "keep\n");
    makeLink(elsewhere, customLink);

    const expectedFixes = [staleCli, retired].map((path) => ({
      level: "fix",
      kind: "hooks",
      agent: null,
      path,
      text: "remove a runner module that is no longer used",
    }));
    expect(sandbox.check().findings).toEqual(expectedFixes);

    expect(sandbox.sync()).toEqual({ changed: expectedFixes, findings: [] });
    expect(NodeFS.existsSync(staleCli)).toBe(false);
    expect(NodeFS.existsSync(retired)).toBe(false);
    expect(NodeFS.readFileSync(archiveNote, "utf8")).toBe("mine\n");
    expect(NodeFS.lstatSync(customLink).isSymbolicLink()).toBe(true);
    expect(NodeFS.readFileSync(elsewhere, "utf8")).toBe("keep\n");
    expect(sandbox.sync()).toEqual({ changed: [], findings: [] });
    expect(sandbox.check().findings).toEqual([]);
  });

  it("plans delete-file for a stale runner module in global scope and a problem in project scope", () => {
    const sandbox = makeHome();
    sandbox.sync();
    const retired = NodePath.join(sandbox.home, ".agentkit", "hooks-runner", "retired.mjs");
    writeFile(retired, "export {};\n");

    const globalItems = planConfig({ scope: "global" }, sandbox.home).planned.filter((item) => item.path === retired);
    expect(globalItems).toEqual([
      {
        level: "fix",
        kind: "hooks",
        agent: null,
        path: retired,
        text: "remove a runner module that is no longer used",
        op: { op: "delete-file", path: retired, before: "export {};\n" },
      },
    ]);
    // TOCTOU guard: modifying the stale module after planning aborts deletion.
    writeFile(retired, "export const changed = 1;\n");
    const plannedOp = globalItems[0];
    expect(() => plannedOp?.level === "fix" && applyOp(plannedOp.op)).toThrow("the file changed after the plan");
    expect(NodeFS.readFileSync(retired, "utf8")).toBe("export const changed = 1;\n");

    const projectItems = planConfig({ scope: "project", folder: sandbox.home }, sandbox.home).planned.filter(
      (item) => item.path === retired,
    );
    expect(projectItems).toEqual([
      {
        level: "problem",
        kind: "hooks",
        agent: null,
        path: retired,
        text: "not wired (remove a runner module that is no longer used); run sync global",
      },
    ]);
  });

  it("upgrades legacy cli.mjs wiring before deleting stale .mjs modules", () => {
    const sandbox = makeHome();
    const runnerDir = NodePath.join(sandbox.home, ".agentkit", "hooks-runner");
    const runnerBin = NodePath.join(runnerDir, "agentkit-hooks-runner");
    const staleCli = NodePath.join(runnerDir, "cli.mjs");
    writeFile(staleCli, "export {};\n");
    writeFile(
      NodePath.join(sandbox.claude, "settings.json"),
      JSON.stringify({
        hooks: { Stop: [{ hooks: [{ type: "command", command: `${staleCli} run claude Stop`, timeout: 600 }] }] },
      }),
    );

    const result = sandbox.sync();
    expect("changed" in result).toBe(true);
    if (!("changed" in result)) return;
    const hookPaths = result.changed.filter((item) => item.kind === "hooks").map((item) => item.path);
    expect(hookPaths.indexOf(runnerBin)).toBeGreaterThanOrEqual(0);
    expect(hookPaths.indexOf(NodePath.join(sandbox.claude, "settings.json"))).toBeGreaterThan(
      hookPaths.indexOf(runnerBin),
    );
    expect(hookPaths.indexOf(staleCli)).toBeGreaterThan(
      hookPaths.indexOf(NodePath.join(sandbox.claude, "settings.json")),
    );
    expect(NodeFS.readdirSync(runnerDir)).toEqual(["agentkit-hooks-runner"]);
  });
});
