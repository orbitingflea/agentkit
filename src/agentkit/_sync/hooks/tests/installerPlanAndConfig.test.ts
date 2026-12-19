import { describe, expect, it } from "vitest";

import { findRunnerBinarySource } from "../bridge.ts";
import { SetupHooks } from "../index.ts";
import { planHookWiring } from "../installer.ts";
import { json, makeInstallerHome, recorded, useTempFolder } from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeHome = (prefix?: string) => makeInstallerHome(tempFolder, prefix);

describe("planHookWiring", () => {
  const trustKeys = (text: string) =>
    [...text.matchAll(/^\[hooks\.state\."(.*):pre_tool_use:\d+:\d+"\]$/gm)].map(([, file]) => file);

  const codexConfigChange = (plan: ReturnType<typeof planHookWiring>, dir: string) =>
    plan.changes.find((change) => change.path === NodePath.join(dir, "config.toml"));

  it("keys the trust of a Codex home that CODEX_HOME names by its real path", () => {
    const sandbox = makeHome();
    const real = NodePath.join(sandbox.home, "codex-b");
    const link = NodePath.join(sandbox.home, "codex-b-link");
    NodeFS.mkdirSync(real);
    NodeFS.symlinkSync(real, link);

    const plan = planHookWiring(sandbox.home, [{ agent: "codex", dir: link, viaCodexHome: true }]);

    const change = codexConfigChange(plan, link);
    expect(plan.problems).toEqual([]);
    expect(change?.kind === "write" && typeof change.content === "string" && trustKeys(change.content)).toEqual([
      NodePath.join(real, "hooks.json"),
    ]);
  });

  it("keys the trust of the HOME default Codex home by its path as written", () => {
    const sandbox = makeHome();
    const real = NodePath.join(sandbox.home, "codex-real");
    NodeFS.renameSync(NodePath.join(sandbox.home, ".codex"), real);
    NodeFS.symlinkSync(real, NodePath.join(sandbox.home, ".codex"));
    const dir = NodePath.join(sandbox.home, ".codex");

    const plan = planHookWiring(sandbox.home, [{ agent: "codex", dir, viaCodexHome: false }]);

    const change = codexConfigChange(plan, dir);
    expect(
      change?.kind === "write" && typeof change.content === "string" && new Set(trustKeys(change.content)),
    ).toEqual(new Set([sandbox.files.codexHooks]));
  });

  it("refuses two Codex homes that share one config file", () => {
    const sandbox = makeHome();
    const other = NodePath.join(sandbox.home, "codex-b");
    NodeFS.mkdirSync(other);
    NodeFS.symlinkSync(sandbox.files.codexConfig, NodePath.join(other, "config.toml"));

    const plan = planHookWiring(sandbox.home, [
      { agent: "codex", dir: NodePath.join(sandbox.home, ".codex"), viaCodexHome: false },
      { agent: "codex", dir: other, viaCodexHome: true },
    ]);

    const text = `the Codex homes ${NodePath.join(sandbox.home, ".codex")} and ${other} share this file, so Codex cannot trust the entries of both`;
    const path = NodePath.join(other, "config.toml");
    expect(plan.problems).toEqual([{ path, text, line: `${path}: ${text}` }]);
  });

  it("plans a Claude settings file that two Claude homes share once", () => {
    const sandbox = makeHome();
    const other = NodePath.join(sandbox.home, "claude-b");
    NodeFS.mkdirSync(other);
    NodeFS.symlinkSync(sandbox.files.claude, NodePath.join(other, "settings.json"));

    const plan = planHookWiring(sandbox.home, [
      { agent: "claude", dir: NodePath.join(sandbox.home, ".claude") },
      { agent: "claude", dir: other },
    ]);

    expect(plan.problems).toEqual([]);
    expect(plan.changes.map((change) => change.path)).toContain(sandbox.files.claude);
    expect(plan.changes.map((change) => change.path)).not.toContain(
      NodePath.join(other, "settings.json"),
    );
  });

  it("keys the trust of a Codex home where the kernel reaches it, also through a .. after a link", () => {
    const sandbox = makeHome();
    const a = NodePath.join(sandbox.home, "a");
    const b = NodePath.join(sandbox.home, "b");
    for (const dir of [NodePath.join(a, "codex"), NodePath.join(b, "deep"), NodePath.join(b, "codex")]) {
      NodeFS.mkdirSync(dir, { recursive: true });
    }
    NodeFS.symlinkSync(NodePath.join(b, "deep"), NodePath.join(a, "jump"));
    const named = NodePath.join(sandbox.home, "codex-named");
    NodeFS.symlinkSync(`${a}/jump/../codex`, named);

    const plan = planHookWiring(sandbox.home, [{ agent: "codex", dir: named, viaCodexHome: true }]);

    const change = codexConfigChange(plan, named);
    expect(change?.kind === "write" && typeof change.content === "string" && trustKeys(change.content)).toEqual([
      NodePath.join(b, "codex", "hooks.json"),
    ]);
  });

  it("plans the file of a second Claude home that reaches another file through a .. after a link", () => {
    const sandbox = makeHome();
    const other = NodePath.join(sandbox.home, "claude-b");
    const reached = NodePath.join(sandbox.home, "d", ".claude", "settings.json");
    NodeFS.mkdirSync(NodePath.join(sandbox.home, "d", "e"), { recursive: true });
    NodeFS.mkdirSync(NodePath.dirname(reached));
    NodeFS.writeFileSync(reached, '{"mine":1}\n');
    NodeFS.symlinkSync(NodePath.join(sandbox.home, "d", "e"), NodePath.join(sandbox.home, "sub"));
    NodeFS.mkdirSync(other);
    NodeFS.symlinkSync("../sub/../.claude/settings.json", NodePath.join(other, "settings.json"));

    const plan = planHookWiring(sandbox.home, [
      { agent: "claude", dir: NodePath.join(sandbox.home, ".claude") },
      { agent: "claude", dir: other },
    ]);

    expect(plan.changes.map((change) => change.path)).toEqual(
      expect.arrayContaining([sandbox.files.claude, NodePath.join(other, "settings.json")]),
    );
  });

  it("plans the file of each agent, also one that a target of another agent shares", () => {
    const sandbox = makeHome();
    const claudeB = NodePath.join(sandbox.home, "claude-b");
    const agyB = NodePath.join(sandbox.home, "gemini-b");
    const agyC = NodePath.join(sandbox.home, "gemini-c");
    NodeFS.mkdirSync(NodePath.join(agyB, "config"), { recursive: true });
    NodeFS.mkdirSync(claudeB);
    NodeFS.mkdirSync(agyC);
    NodeFS.symlinkSync(sandbox.files.claude, NodePath.join(agyB, "config", "hooks.json"));

    const plan = planHookWiring(sandbox.home, [
      { agent: "claude", dir: NodePath.join(sandbox.home, ".claude") },
      { agent: "claude", dir: claudeB },
      { agent: "agy", dir: agyB },
      { agent: "agy", dir: agyC },
    ]);

    expect(plan.changes.map((change) => change.path)).toContain(
      NodePath.join(agyB, "config", "hooks.json"),
    );
  });
});

describe("CheckHooks with ~/.agentkit/config.json", () => {
  it("reports missing sources, duplicate user hook names, and skips executables for disabledHooks", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const srcA = tempFolder("agentkit-src-a-");
    const srcB = tempFolder("agentkit-src-b-");
    const missing = NodePath.join(sandbox.home, "missing-source");
    NodeFS.mkdirSync(NodePath.join(srcA, "hooks"), { recursive: true });
    NodeFS.mkdirSync(NodePath.join(srcB, "hooks"), { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(srcA, "hooks", "dup.json"),
      json({ events: ["Stop"], command: ["/bin/sh"] }),
    );
    NodeFS.writeFileSync(
      NodePath.join(srcB, "hooks", "dup.json"),
      json({ events: ["Stop"], command: ["/bin/sh"] }),
    );
    NodeFS.writeFileSync(
      NodePath.join(srcA, "hooks", "muted.json"),
      json({ events: ["Stop"], command: ["/nonexistent/bin/tool"] }),
    );
    NodeFS.writeFileSync(
      NodePath.join(sandbox.home, ".agentkit", "config.json"),
      json({ sources: [srcA, srcB, missing], disabledHooks: ["muted"] }),
    );

    expect(sandbox.check().problems).toEqual([
      `${missing}: source folder does not exist`,
      `${NodePath.join(srcB, "hooks", "dup.json")}: duplicate hook name "dup" (also defined at ${NodePath.join(srcA, "hooks", "dup.json")})`,
    ]);
  });

  it("installed runner executes hooks loaded from configured sources", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const src = tempFolder("agentkit-src-");
    NodeFS.mkdirSync(NodePath.join(src, "hooks"), { recursive: true });
    const script = NodePath.join(src, "hooks", "greet.sh");
    NodeFS.writeFileSync(script, '#!/bin/sh\nprintf \'{"context":"hello from source"}\'\n', { mode: 0o755 });
    NodeFS.writeFileSync(
      NodePath.join(src, "hooks", "greet.json"),
      json({ events: ["SessionStart"], command: ["greet.sh"] }),
    );
    NodeFS.writeFileSync(
      NodePath.join(sandbox.home, ".agentkit", "config.json"),
      json({ sources: [src] }),
    );

    expect(sandbox.check().problems).toEqual([]);
    const run = NodeChildProcess.spawnSync(sandbox.runner, ["run", "claude", "SessionStart"], {
      input: JSON.stringify({ ...recorded.claude.sessionStart, cwd: sandbox.home }),
      encoding: "utf8",
    });
    expect(run.status).toBe(0);
    expect(JSON.parse(run.stdout)).toMatchObject({
      hookSpecificOutput: { additionalContext: "hello from source" },
    });
  });

  it("upgrades and tears down single-quoted legacy cli.mjs entries", () => {
    const sandbox = makeHome();
    const claude = sandbox.readJson(sandbox.files.claude);
    claude.hooks.PreToolUse.push({
      matcher: "*",
      hooks: [{ type: "command", command: `'${sandbox.cli}' run claude PreToolUse`, timeout: 600 }],
    });
    NodeFS.writeFileSync(sandbox.files.claude, json(claude));

    const setupRes = sandbox.setup();
    expect("wiredAgents" in setupRes).toBe(true);
    const afterSetup = sandbox.readJson(sandbox.files.claude).hooks.PreToolUse;
    const cmdsAfterSetup = afterSetup.flatMap((g: { hooks: Array<{ command: string }> }) =>
      g.hooks.map((h) => h.command),
    );
    expect(cmdsAfterSetup).not.toContain(`'${sandbox.cli}' run claude PreToolUse`);
    expect(cmdsAfterSetup).toContain(`${sandbox.runner} run claude PreToolUse`);

    // Put a single-quoted legacy entry back and verify teardown removes it cleanly.
    const claudeLegacy = sandbox.readJson(sandbox.files.claude);
    claudeLegacy.hooks.PreToolUse.push({
      matcher: "*",
      hooks: [{ type: "command", command: `'${sandbox.cli}' run claude PreToolUse`, timeout: 600 }],
    });
    NodeFS.writeFileSync(sandbox.files.claude, json(claudeLegacy));

    const teardownRes = sandbox.teardown();
    expect("changedFiles" in teardownRes).toBe(true);
    const cmdsAfterTeardown = sandbox
      .readJson(sandbox.files.claude)
      .hooks.PreToolUse.flatMap((g: { hooks: Array<{ command: string }> }) => g.hooks.map((h) => h.command));
    expect(cmdsAfterTeardown).not.toContain(`'${sandbox.cli}' run claude PreToolUse`);
    expect(cmdsAfterTeardown).not.toContain(`${sandbox.runner} run claude PreToolUse`);
  });

  it.skipIf(process.getuid?.() === 0)(
    "attributes unreadable destination runner binary errors to the destination path",
    () => {
    const sandbox = makeHome();
    expect("wiredAgents" in sandbox.setup()).toBe(true);
    NodeFS.chmodSync(sandbox.runner, 0o000);
    try {
      const res = sandbox.setup();
      expect("refusedBecause" in res).toBe(true);
      if ("refusedBecause" in res) {
        expect(res.refusedBecause).toContain(sandbox.runner);
        expect(res.refusedBecause).not.toContain(NodePath.join("hooks-rs", "target", "release"));
      }
    } finally {
      NodeFS.chmodSync(sandbox.runner, 0o755);
    }
  });

  it("reports self-referential symlink loops instead of throwing in findRunnerBinarySource", () => {
    const dir = tempFolder("agentkit-eloop-");
    const loopPath = NodePath.join(dir, "agentkit-hooks-runner");
    NodeFS.symlinkSync("agentkit-hooks-runner", loopPath);

    const found = findRunnerBinarySource(dir);
    expect(found.ok).toBe(false);
    if (!found.ok) {
      expect(found.path).toBe(loopPath);
      expect(found.reason).toMatch(/ELOOP|too many levels/i);
    }
  });
});
