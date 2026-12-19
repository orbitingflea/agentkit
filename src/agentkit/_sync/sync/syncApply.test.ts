import { describe, expect, it } from "vitest";

import { applyChanges } from "../hooks/installer.ts";
import { applyOp, applyPlan } from "./apply.ts";
import { planConfig } from "./plan.ts";
import { makeHome, makeLink, makeSkill, useTempFolder, writeFile } from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

describe("applying a plan", () => {
  it("fails a link when an entry appeared after the plan, and leaves the entry", () => {
    const sandbox = makeHome(tempFolder);
    const { planned } = planConfig({ scope: "global" }, sandbox.home);
    const path = NodePath.join(sandbox.claude, "skills", "alpha");
    const op = planned.find((item) => item.level === "fix" && item.path === path);
    makeSkill(NodePath.join(sandbox.claude, "skills"), "alpha", "# Appeared\n");

    expect(() => op?.level === "fix" && applyOp(op.op)).toThrow(/EEXIST/);
    expect(NodeFS.readFileSync(NodePath.join(path, "SKILL.md"), "utf8")).toBe("# Appeared\n");
  });

  it("creates no CLAUDE.md over one that appeared after the plan, and leaves no file of its own", () => {
    const sandbox = makeHome(tempFolder);
    const { planned } = planConfig({ scope: "global" }, sandbox.home);
    const path = NodePath.join(sandbox.claude, "CLAUDE.md");
    const op = planned.find((item) => item.level === "fix" && item.path === path);
    writeFile(path, "# Appeared\n");

    expect(() => op?.level === "fix" && applyOp(op.op)).toThrow(/EEXIST/);
    expect(NodeFS.readdirSync(sandbox.claude)).toEqual(["CLAUDE.md"]);
    expect(NodeFS.readFileSync(path, "utf8")).toBe("# Appeared\n");
  });

  it("fails a hook file write when the file changed after the plan", () => {
    const sandbox = makeHome(tempFolder);
    const path = NodePath.join(sandbox.claude, "settings.json");
    writeFile(path, "{}\n");
    const { planned } = planConfig({ scope: "global" }, sandbox.home);
    const op = planned.find((item) => item.level === "fix" && item.path === path);
    writeFile(path, '{"model": "m"}\n');

    expect(() => op?.level === "fix" && applyOp(op.op)).toThrow("the file changed after the plan");
    expect(NodeFS.readFileSync(path, "utf8")).toBe('{"model": "m"}\n');
  });

  it("stops at the first op that fails and returns the ones applied", () => {
    const sandbox = makeHome(tempFolder);
    const { planned } = planConfig({ scope: "global" }, sandbox.home);
    makeSkill(NodePath.join(sandbox.claude, "skills"), "beta", "# Appeared\n");

    expect(applyPlan(planned)).toEqual({
      applied: [expect.objectContaining({ path: NodePath.join(sandbox.claude, "skills", "alpha") })],
      failedPath: NodePath.join(sandbox.claude, "skills", "beta"),
      reason: expect.stringContaining("EEXIST"),
    });
    expect(NodeFS.existsSync(NodePath.join(sandbox.claude, "CLAUDE.md"))).toBe(false);
  });

  it("refuses to overwrite a TOCTOU dangling symlink on an absent file op (D8)", () => {
    const sandbox = makeHome(tempFolder);
    const { planned } = planConfig({ scope: "global" }, sandbox.home);
    const settingsPath = NodePath.join(sandbox.claude, "settings.json");
    const op = planned.find((item) => item.level === "fix" && item.path === settingsPath);
    expect(op?.level).toBe("fix");
    const missingTarget = NodePath.join(sandbox.home, "nonexistent-settings.json");
    makeLink(missingTarget, settingsPath);

    expect(() => op?.level === "fix" && applyOp(op.op)).toThrow(/EEXIST/);
    expect(NodeFS.lstatSync(settingsPath).isSymbolicLink()).toBe(true);
    expect(NodeFS.readlinkSync(settingsPath)).toBe(missingTarget);
    expect(NodeFS.existsSync(missingTarget)).toBe(false);
    expect(NodeFS.readdirSync(sandbox.claude)).toEqual(["settings.json"]);
  });

  it("refuses to overwrite a TOCTOU dangling symlink or regular file in applyChanges when before is null (D8)", () => {
    const dir = tempFolder("agentkit-d8-apply-");
    const linkPath = NodePath.join(dir, "dangling.json");
    const missingTarget = NodePath.join(dir, "missing-target.json");
    makeLink(missingTarget, linkPath);

    expect(() =>
      applyChanges([{ kind: "write", path: linkPath, before: null, content: '{"wired":true}\n', why: "test" }]),
    ).toThrow(/EEXIST/);
    expect(NodeFS.lstatSync(linkPath).isSymbolicLink()).toBe(true);
    expect(NodeFS.readlinkSync(linkPath)).toBe(missingTarget);
    expect(NodeFS.existsSync(missingTarget)).toBe(false);
    expect(NodeFS.readdirSync(dir)).toEqual(["dangling.json"]);

    const existingPath = NodePath.join(dir, "appeared.json");
    writeFile(existingPath, '{"keep":true}\n');
    expect(() =>
      applyChanges([{ kind: "write", path: existingPath, before: null, content: '{"wired":true}\n', why: "test" }]),
    ).toThrow(/EEXIST/);
    expect(NodeFS.readFileSync(existingPath, "utf8")).toBe('{"keep":true}\n');
    expect(NodeFS.readdirSync(dir).sort()).toEqual(["appeared.json", "dangling.json"]);
  });
});
