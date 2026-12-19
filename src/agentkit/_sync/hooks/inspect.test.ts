import * as NodeFS from "node:fs";
import * as NodeOS from "node:os";
import * as NodePath from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { CheckConfig, SyncConfig } from "../sync/index.ts";
import { CheckHooks } from "./index.ts";
import { inspectHooks } from "./inspect.ts";

const tempDirs: Array<string> = [];
const savedRunnerBin = process.env.AGENTKIT_HOOKS_RUNNER_BIN;

afterEach(() => {
  if (savedRunnerBin === undefined) delete process.env.AGENTKIT_HOOKS_RUNNER_BIN;
  else process.env.AGENTKIT_HOOKS_RUNNER_BIN = savedRunnerBin;
  for (const dir of tempDirs.splice(0)) {
    NodeFS.rmSync(dir, { recursive: true, force: true });
  }
});

const tempFolder = (prefix: string): string => {
  const dir = NodeFS.mkdtempSync(NodePath.join(NodeOS.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
};

const writeFile = (path: string, content: string, mode?: number): void => {
  NodeFS.mkdirSync(NodePath.dirname(path), { recursive: true });
  NodeFS.writeFileSync(path, content, mode === undefined ? undefined : { mode });
};

const makeFakeBin = (body: string, mode = 0o755): string => {
  const dir = tempFolder("agentkit-fake-inspect-");
  const bin = NodePath.join(dir, "agentkit-hooks-runner");
  writeFile(bin, body, mode);
  return bin;
};

describe("inspectHooks bridge", () => {
  it("reports missing checkout binary via moduleDir when env override is unset", () => {
    delete process.env.AGENTKIT_HOOKS_RUNNER_BIN;
    const home = tempFolder("agentkit-inspect-home-");
    const fakeHooksDir = NodePath.join(tempFolder("agentkit-inspect-mod-"), "hooks");
    NodeFS.mkdirSync(fakeHooksDir, { recursive: true });

    const expectedPath = NodePath.join(
      fakeHooksDir,
      "..", "..", "..", "..",
      "hooks-rs",
      "target",
      "release",
      "agentkit-hooks-runner",
    );
    expect(inspectHooks(home, { user: true, moduleDir: fakeHooksDir })).toEqual({
      ok: false,
      path: expectedPath,
      reason: "agentkit-hooks-runner binary is missing; build hooks-rs first",
    });
  });

  it("reports invalid home, NUL bytes, non-executable binary, non-zero exit, and malformed JSON", () => {
    const home = tempFolder("agentkit-inspect-errs-");

    expect(inspectHooks("", { user: true })).toMatchObject({ ok: false, path: null });
    expect(inspectHooks(`${home}\0bad`)).toMatchObject({ ok: false });
    expect(inspectHooks(home, { projectsOf: [`${home}\0bad`] })).toMatchObject({ ok: false });

    const dirBin = tempFolder("agentkit-inspect-dirbin-");
    process.env.AGENTKIT_HOOKS_RUNNER_BIN = dirBin;
    expect(inspectHooks(home)).toEqual({
      ok: false,
      path: dirBin,
      reason: "not a regular file",
    });

    const nonExec = makeFakeBin("#!/bin/sh\nexit 0\n", 0o644);
    process.env.AGENTKIT_HOOKS_RUNNER_BIN = nonExec;
    expect(inspectHooks(home)).toEqual({
      ok: false,
      path: nonExec,
      reason: expect.stringContaining("could not run agentkit-hooks-runner"),
    });

    const failing = makeFakeBin("#!/bin/sh\necho 'error: boom' >&2\nexit 2\n");
    process.env.AGENTKIT_HOOKS_RUNNER_BIN = failing;
    expect(inspectHooks(home)).toEqual({
      ok: false,
      path: failing,
      reason: "boom",
    });

    const badJson = makeFakeBin("#!/bin/sh\nprintf '{not json'\n");
    process.env.AGENTKIT_HOOKS_RUNNER_BIN = badJson;
    expect(inspectHooks(home)).toEqual({
      ok: false,
      path: badJson,
      reason: expect.stringContaining("invalid inspect JSON"),
    });

    const badShape = makeFakeBin("#!/bin/sh\nprintf '{}'\n");
    process.env.AGENTKIT_HOOKS_RUNNER_BIN = badShape;
    expect(inspectHooks(home, { user: true })).toEqual({
      ok: false,
      path: badShape,
      reason: "invalid inspect output from agentkit-hooks-runner",
    });

    const wrongProjectCount = makeFakeBin(
      `#!/bin/sh\nprintf '{"config":{"path":"x","sources":[],"disabledHooks":[],"problems":[]},"user":null,"projects":[],"recentFailures":[]}'\n`,
    );
    process.env.AGENTKIT_HOOKS_RUNNER_BIN = wrongProjectCount;
    expect(inspectHooks(home, { projectsOf: [home] })).toEqual({
      ok: false,
      path: wrongProjectCount,
      reason: "invalid inspect output from agentkit-hooks-runner",
    });
  });

  it("normalizes empty and relative projectsOf entries for the Rust CLI", () => {
    const home = tempFolder("agentkit-inspect-rel-");
    const result = inspectHooks(home, { user: true, projectsOf: ["", "."] });
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.report.projects).toHaveLength(2);
      expect(result.report.user).not.toBeNull();
    }
  });
});

describe("missing runner binary fails loudly without running further", () => {
  const setupFixture = () => {
    const home = tempFolder("agentkit-missing-bin-home-");
    const src = tempFolder("agentkit-missing-bin-src-");
    const project = tempFolder("agentkit-missing-bin-proj-");

    NodeFS.mkdirSync(NodePath.join(home, ".claude"), { recursive: true });
    writeFile(NodePath.join(src, "AGENTS.md"), "# source instructions\n");
    writeFile(NodePath.join(src, "skills", "demo", "SKILL.md"), "# demo skill\n");
    writeFile(NodePath.join(home, ".agentkit", "config.json"), JSON.stringify({ sources: [src] }));

    writeFile(NodePath.join(project, "AGENTS.md"), "# project instructions\n");
    writeFile(NodePath.join(project, ".agents", "skills", "local", "SKILL.md"), "# local skill\n");

    const missingBin = NodePath.join(home, "absent-agentkit-hooks-runner");
    return { home, project, missingBin };
  };

  it("stops CheckHooks, CheckConfig, and SyncConfig (global and project) when binary is missing", () => {
    const { home, project, missingBin } = setupFixture();
    process.env.AGENTKIT_HOOKS_RUNNER_BIN = missingBin;

    const expectedFinding = {
      level: "conflict" as const,
      kind: "hooks" as const,
      agent: null,
      path: missingBin,
      text: "missing file",
    };

    // CheckHooks fails loudly with only the missing binary problem (no wiring/rule findings).
    expect(CheckHooks(project, home)).toEqual({
      problems: [`${missingBin}: missing file`],
      recentFailures: [],
    });

    // CheckConfig global reports only the missing binary conflict, not sources-derived findings.
    expect(CheckConfig({ scope: "global" }, home)).toEqual({
      findings: [expectedFinding],
      recentFailures: [],
    });

    // SyncConfig global refuses with the exact same conflict and writes nothing.
    expect(SyncConfig({ scope: "global" }, home)).toEqual({
      conflicts: [expectedFinding],
    });
    expect(NodeFS.existsSync(NodePath.join(home, ".agents"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(home, ".agentkit", "hooks-runner"))).toBe(false);

    // CheckConfig project reports only the missing binary conflict.
    expect(CheckConfig({ scope: "project", folder: project }, home)).toEqual({
      findings: [expectedFinding],
      recentFailures: [],
    });

    // SyncConfig project refuses with the exact same conflict and writes nothing.
    expect(SyncConfig({ scope: "project", folder: project }, home)).toEqual({
      conflicts: [expectedFinding],
    });
    expect(NodeFS.existsSync(NodePath.join(project, "CLAUDE.md"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(project, ".claude"))).toBe(false);
  });

  it("also fails loudly and stops when the runner binary exits non-zero", () => {
    const { home, project } = setupFixture();
    const brokenBin = makeFakeBin("#!/bin/sh\necho 'error: runner crashed' >&2\nexit 1\n");
    process.env.AGENTKIT_HOOKS_RUNNER_BIN = brokenBin;

    const expectedFinding = {
      level: "conflict" as const,
      kind: "hooks" as const,
      agent: null,
      path: brokenBin,
      text: "runner crashed",
    };

    expect(CheckHooks(project, home)).toEqual({
      problems: [`${brokenBin}: runner crashed`],
      recentFailures: [],
    });
    expect(CheckConfig({ scope: "global" }, home)).toEqual({
      findings: [expectedFinding],
      recentFailures: [],
    });
    expect(SyncConfig({ scope: "global" }, home)).toEqual({
      conflicts: [expectedFinding],
    });
  });
});
