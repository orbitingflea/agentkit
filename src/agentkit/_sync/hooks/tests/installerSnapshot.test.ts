import { describe, expect, it } from "vitest";

import { createSnapshots, planHookWiring, snapshotText } from "../installer.ts";
import {
  inHooksChildProcess,
  makeInstallerHome,
  refusal,
  useTempFolder,
} from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeHome = (prefix?: string) => makeInstallerHome(tempFolder, prefix);

describe("total hook planning on filesystem errors (D6)", () => {
  it.skipIf(process.getuid?.() === 0)(
    "refuses an unreadable Codex config.toml in SetupHooks, TeardownHooks, and CheckHooks without throwing",
    () => {
      const sandbox = makeHome();
      const config = sandbox.files.codexConfig;
      NodeFS.chmodSync(config, 0o000);
      try {
        expect(sandbox.setup()).toEqual(refusal(config));
        expect(sandbox.teardown()).toEqual(refusal(config));
        expect(sandbox.check().problems).toContainEqual(expect.stringContaining(config));
      } finally {
        NodeFS.chmodSync(config, 0o644);
      }
      expect(NodeFS.existsSync(sandbox.runnerDir)).toBe(false);
    },
  );

  it("refuses a directory at Codex config.toml without throwing or mutating other files", () => {
    const sandbox = makeHome();
    const config = sandbox.files.codexConfig;
    NodeFS.rmSync(config);
    NodeFS.mkdirSync(config);
    const before = sandbox.tree();

    expect(sandbox.setup()).toEqual(refusal(config));
    expect(sandbox.teardown()).toEqual(refusal(config));
    expect(sandbox.check().problems).toContainEqual(expect.stringContaining(config));
    expect(sandbox.tree()).toEqual(before);
  });

  it("refuses a FIFO at a hook config file in SetupHooks and CheckHooks without hanging", () => {
    const sandbox = makeHome();
    const config = sandbox.files.codexConfig;
    NodeFS.rmSync(config);
    const mkfifo = NodeChildProcess.spawnSync("mkfifo", [config], { encoding: "utf8" });
    if (mkfifo.status !== 0) return;

    const run = inHooksChildProcess(
      `process.stdout.write(JSON.stringify({ setup: hooks.SetupHooks(${JSON.stringify(sandbox.home)}), check: hooks.CheckHooks(${JSON.stringify(sandbox.home)}, ${JSON.stringify(sandbox.home)}) }));`,
    );

    expect(run.status, "SetupHooks and CheckHooks return without hanging on FIFO").toBe(0);
    const parsed = JSON.parse(run.stdout) as {
      readonly setup: { readonly refusedBecause?: string };
      readonly check: { readonly problems: ReadonlyArray<string> };
    };
    expect(parsed.setup).toEqual(refusal(config));
    expect(parsed.check.problems).toContainEqual(expect.stringContaining(config));
    expect(NodeFS.lstatSync(config).isFIFO()).toBe(true);
  });

  it("refuses a dangling symlink at a hook config file without replacing it", () => {
    const sandbox = makeHome();
    const settings = sandbox.files.claude;
    NodeFS.rmSync(settings);
    NodeFS.symlinkSync(NodePath.join(sandbox.home, "missing-settings.json"), settings);
    const before = sandbox.tree();

    expect(sandbox.setup()).toEqual(refusal("a link to nothing"));
    expect(sandbox.check().problems).toContainEqual(expect.stringContaining("a link to nothing"));
    expect(sandbox.tree()).toEqual(before);
  });

  it("refuses ENOTDIR when .agentkit is a regular file in SetupHooks, TeardownHooks, and CheckHooks", () => {
    const sandbox = makeHome();
    const agentkitPath = NodePath.join(sandbox.home, ".agentkit");
    NodeFS.writeFileSync(agentkitPath, "not a folder\n");
    const before = sandbox.tree();

    expect(sandbox.setup()).toEqual(refusal(sandbox.runnerDir));
    expect(sandbox.teardown()).toEqual(refusal(sandbox.runnerDir));
    expect(sandbox.check().problems).toContainEqual(expect.stringContaining(sandbox.runnerDir));
    expect(sandbox.tree()).toEqual(before);
  });

  it("refuses ENOTDIR when .gemini/config is a regular file without mutating other agents", () => {
    const sandbox = makeHome();
    const geminiConfig = NodePath.join(sandbox.home, ".gemini", "config");
    NodeFS.rmSync(geminiConfig, { recursive: true });
    NodeFS.writeFileSync(geminiConfig, "not a folder\n");
    const before = sandbox.tree();

    expect(sandbox.setup()).toEqual(refusal(sandbox.files.agy));
    expect(sandbox.check().problems).toContainEqual(expect.stringContaining(sandbox.files.agy));
    expect(sandbox.tree()).toEqual(before);
  });

  it.skipIf(process.getuid?.() === 0)(
    "refuses an unreadable hooks-runner directory in SetupHooks and CheckHooks without throwing",
    () => {
      const sandbox = makeHome();
      NodeFS.mkdirSync(sandbox.runnerDir, { recursive: true });
      NodeFS.chmodSync(sandbox.runnerDir, 0o000);
      try {
        expect(sandbox.setup()).toEqual(refusal(sandbox.runnerDir));
        expect(sandbox.check().problems).toContainEqual(expect.stringContaining(sandbox.runnerDir));
      } finally {
        NodeFS.chmodSync(sandbox.runnerDir, 0o755);
      }
    },
  );
});

describe("Snapshots single-read cache and blocked states", () => {
  it("reads each physical landing once across repeated reads and symlink aliases", () => {
    const dir = tempFolder("agentkit-snap-cache-");
    const real = NodePath.join(dir, "real.json");
    const alias = NodePath.join(dir, "alias.json");
    NodeFS.writeFileSync(real, '{"v":1}\n', { mode: 0o640 });
    NodeFS.symlinkSync(real, alias);

    const files = createSnapshots();
    const first = files.read(real);
    expect(first.state).toBe("file");
    if (first.state !== "file") return;
    expect(first.path).toBe(real);
    expect(first.landing).toBe(real);
    expect(first.mode & 0o777).toBe(0o640);
    expect(snapshotText(first)).toBe('{"v":1}\n');

    // Mutate disk after the first snapshot; both real path and symlink alias must reuse the cached bytes.
    NodeFS.writeFileSync(real, '{"v":2}\n');

    const repeat = files.read(real);
    expect(repeat).toBe(first);

    const viaAlias = files.read(alias);
    expect(viaAlias.state).toBe("file");
    if (viaAlias.state !== "file") return;
    expect(viaAlias.path).toBe(alias);
    expect(viaAlias.landing).toBe(real);
    expect(snapshotText(viaAlias)).toBe('{"v":1}\n');
  });

  it("classifies absent paths through symlinked parents, and blocks symlink loops and dangling parents", () => {
    const dir = tempFolder("agentkit-snap-states-");
    const realParent = NodePath.join(dir, "real-parent");
    const linkParent = NodePath.join(dir, "link-parent");
    NodeFS.mkdirSync(realParent);
    NodeFS.symlinkSync(realParent, linkParent);

    const files = createSnapshots();
    const absentPath = NodePath.join(linkParent, "settings.json");
    expect(files.read(absentPath)).toEqual({
      state: "absent",
      path: absentPath,
      landing: NodePath.join(realParent, "settings.json"),
    });

    const loop = NodePath.join(dir, "loop.json");
    NodeFS.symlinkSync(loop, loop);
    const loopSnap = files.read(loop);
    expect(loopSnap.state).toBe("blocked");
    if (loopSnap.state === "blocked") {
      expect(loopSnap.problem).toContain("ELOOP");
    }

    const danglingDir = NodePath.join(dir, "dangling-dir");
    NodeFS.symlinkSync(NodePath.join(dir, "no-such-dir"), danglingDir);
    const underDangling = NodePath.join(danglingDir, "hooks.json");
    const parentSnap = files.read(underDangling);
    expect(parentSnap.state).toBe("blocked");
    if (parentSnap.state === "blocked") {
      expect(parentSnap.problem).toContain(`${danglingDir} is a link to nothing`);
    }
  });

  it("lets planHookWiring reuse a pre-loaded Snapshots instance without re-reading disk", () => {
    const sandbox = makeHome();
    const files = createSnapshots();
    const snap = files.read(sandbox.files.claude);
    expect(snap.state).toBe("file");

    // Corrupt settings.json on disk after snapshot; planHookWiring using `files` sees the cached snapshot.
    NodeFS.writeFileSync(sandbox.files.claude, "{ not json");
    const plan = planHookWiring(
      sandbox.home,
      [{ agent: "claude", dir: NodePath.join(sandbox.home, ".claude") }],
      false,
      files,
    );
    expect(plan.problems).toEqual([]);
    expect(plan.changes.map((c) => c.path)).toEqual([sandbox.files.claude]);
  });
});
