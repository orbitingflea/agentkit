import * as NodeFS from "node:fs";
import * as NodeOS from "node:os";
import * as NodePath from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { CheckScope, Finding, SyncScope } from "../abstract/sync.ts";
import { CheckConfig, SyncConfig } from "./index.ts";

const tempDirs: Array<string> = [];
const restoreModes: Array<{ readonly path: string; readonly mode: number }> = [];

afterEach(() => {
  for (const entry of restoreModes.splice(0).reverse()) {
    try {
      NodeFS.chmodSync(entry.path, entry.mode);
    } catch {
      // Best-effort cleanup when test already removed the entry.
    }
  }
  for (const dir of tempDirs.splice(0)) {
    NodeFS.rmSync(dir, { recursive: true, force: true });
  }
});

const tempFolder = (prefix: string): string => {
  const dir = NodeFS.mkdtempSync(NodePath.join(NodeOS.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
};

const writeFile = (path: string, content: string): void => {
  NodeFS.mkdirSync(NodePath.dirname(path), { recursive: true });
  NodeFS.writeFileSync(path, content);
};

const makeSkill = (skillsDir: string, name: string): void => {
  writeFile(NodePath.join(skillsDir, name, "SKILL.md"), `---\nname: ${name}\n---\n`);
};

const stateFileOf = (home: string): string =>
  NodePath.join(home, ".agentkit", "state", "synced-skills.json");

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
        try {
          entries[key] = `file:${NodeFS.readFileSync(full).toString("base64")}`;
        } catch (cause) {
          const code = typeof cause === "object" && cause !== null && "code" in cause ? String(cause.code) : "ERR";
          entries[key] = `unreadable:${code}:${stat.mode & 0o777}`;
        }
      }
    }
  };
  if (NodeFS.existsSync(root)) walk(root, "");
  return entries;
};

const makeMultiHome = () => {
  const home = tempFolder("agentkit-corrupt-multi-");
  const srcA = tempFolder("agentkit-corrupt-src-");
  const claude = NodePath.join(home, ".claude");
  const codex = NodePath.join(home, ".codex");
  NodeFS.mkdirSync(claude, { recursive: true });
  NodeFS.mkdirSync(codex, { recursive: true });
  writeFile(NodePath.join(srcA, "AGENTS.md"), "# from source A\n");
  makeSkill(NodePath.join(srcA, "skills"), "alpha");
  writeFile(
    NodePath.join(home, ".agentkit", "config.json"),
    `${JSON.stringify({ sources: [srcA] }, null, 2)}\n`,
  );
  return { home, srcA, claude, codex, statePath: stateFileOf(home) };
};

const makeSingleHome = () => {
  const home = tempFolder("agentkit-corrupt-single-");
  const claude = NodePath.join(home, ".claude");
  NodeFS.mkdirSync(claude, { recursive: true });
  makeSkill(NodePath.join(home, ".agents", "skills"), "alpha");
  writeFile(NodePath.join(home, ".agents", "AGENTS.md"), "# rules\n");
  return { home, claude, statePath: stateFileOf(home) };
};

const assertRefusedWithParity = (
  scope: SyncScope & CheckScope,
  home: string,
  statePath: string,
  expectedText: string | RegExp,
  rootsToKeepUnchanged: ReadonlyArray<string>,
): ReadonlyArray<Finding<"conflict">> => {
  const before = rootsToKeepUnchanged.map(snapshotTree);
  const checkup = CheckConfig(scope, home);
  const checkedConflicts = checkup.findings.filter(
    (finding): finding is Finding<"conflict"> => finding.level === "conflict",
  );
  const stateFixes = checkup.findings.filter(
    (finding) => finding.level === "fix" && finding.path === statePath,
  );
  expect(stateFixes).toEqual([]);

  const synced = SyncConfig(scope, home);
  expect("conflicts" in synced).toBe(true);
  if (!("conflicts" in synced)) throw new Error("expected SyncRefusal");
  expect(checkedConflicts).toEqual(synced.conflicts);
  expect(synced.conflicts).toContainEqual(
    expect.objectContaining({
      level: "conflict",
      kind: "skills",
      agent: null,
      path: statePath,
      text: typeof expectedText === "string" ? expectedText : expect.stringMatching(expectedText),
    }),
  );
  expect(rootsToKeepUnchanged.map(snapshotTree)).toEqual(before);
  return synced.conflicts;
};

describe("corrupt or unreadable synced-skills.json pre-apply conflicts", () => {
  it.each([
    ["invalid JSON", "{not valid json", /^not JSON:/],
    ["empty file", "", /^not JSON:/],
    ["truncated JSON", '{"links": {"alpha": "/tmp/a"', /^not JSON:/],
    ["JSON array", "[]\n", "it does not hold a JSON object"],
    ["JSON null", "null\n", "it does not hold a JSON object"],
    ["missing links key", "{}\n", 'its "links" is not an object'],
    ["links is array", '{"links": []}\n', 'its "links" is not an object'],
    ["links is null", '{"links": null}\n', 'its "links" is not an object'],
    ["non-string link value", '{"links": {"alpha": 123}}\n', 'an entry of its "links" is not a string'],
  ])("refuses multi-source sync with zero mutations when synced-skills.json holds %s", (_label, raw, expected) => {
    const { home, srcA, statePath } = makeMultiHome();
    writeFile(statePath, raw);

    assertRefusedWithParity({ scope: "global" }, home, statePath, expected, [home, srcA]);
    expect(NodeFS.existsSync(NodePath.join(home, ".agents"))).toBe(false);
  });

  it("refuses multi-source sync when synced-skills.json is a symlink even to valid JSON", () => {
    const { home, srcA, statePath } = makeMultiHome();
    const target = NodePath.join(home, "outside.json");
    writeFile(target, '{"links": {}}\n');
    NodeFS.mkdirSync(NodePath.dirname(statePath), { recursive: true });
    NodeFS.symlinkSync(target, statePath);

    assertRefusedWithParity({ scope: "global" }, home, statePath, /^cannot read it:/, [home, srcA]);
  });

  it("refuses multi-source sync when synced-skills.json is a directory", () => {
    const { home, srcA, statePath } = makeMultiHome();
    NodeFS.mkdirSync(statePath, { recursive: true });

    assertRefusedWithParity({ scope: "global" }, home, statePath, /^cannot read it:/, [home, srcA]);
  });

  it("refuses multi-source sync when ~/.agentkit/state is a regular file or symlink", () => {
    const { home, srcA, statePath } = makeMultiHome();
    const stateDir = NodePath.dirname(statePath);
    writeFile(stateDir, "not a folder\n");
    assertRefusedWithParity({ scope: "global" }, home, statePath, /^cannot read it:/, [home, srcA]);

    NodeFS.unlinkSync(stateDir);
    const realDir = NodePath.join(home, "real-state");
    NodeFS.mkdirSync(realDir, { recursive: true });
    NodeFS.symlinkSync(realDir, stateDir);
    assertRefusedWithParity({ scope: "global" }, home, statePath, /^cannot read it:/, [home, srcA]);
  });

  it("refuses multi-source sync when synced-skills.json is unreadable (chmod 000)", () => {
    if (process.getuid?.() === 0) return;
    const { home, srcA, statePath } = makeMultiHome();
    writeFile(statePath, '{"links": {}}\n');
    NodeFS.chmodSync(statePath, 0o000);
    restoreModes.push({ path: statePath, mode: 0o600 });

    assertRefusedWithParity({ scope: "global" }, home, statePath, /^cannot read it:/, [home, srcA]);
  });

  it("lists synced-skills.json conflict alongside other conflicts and changes nothing", () => {
    const { home, srcA, statePath } = makeMultiHome();
    writeFile(statePath, "{corrupt");
    const blockingSkill = NodePath.join(home, ".agents", "skills", "alpha");
    writeFile(blockingSkill, "unmanaged file\n");

    const conflicts = assertRefusedWithParity({ scope: "global" }, home, statePath, /^not JSON:/, [home, srcA]);
    expect(conflicts).toContainEqual(
      expect.objectContaining({
        level: "conflict",
        kind: "skills",
        path: blockingSkill,
      }),
    );
  });

  it("refuses empty-sources sync when synced-skills.json is corrupt after removing config.json (with or without generated AGENTS.md)", () => {
    const { home, srcA, statePath } = makeMultiHome();
    const initial = SyncConfig({ scope: "global" }, home);
    expect("changed" in initial).toBe(true);

    // Case 1: config.json removed while generated AGENTS.md is still present (enters managed branch).
    NodeFS.unlinkSync(NodePath.join(home, ".agentkit", "config.json"));
    writeFile(statePath, "{corrupt");
    assertRefusedWithParity({ scope: "global" }, home, statePath, /^not JSON:/, [home, srcA]);

    // Case 2: generated AGENTS.md also gone (enters single-source branch with stale skill links).
    NodeFS.unlinkSync(NodePath.join(home, ".agents", "AGENTS.md"));
    assertRefusedWithParity({ scope: "global" }, home, statePath, /^not JSON:/, [home, srcA]);
  });

  it("refuses single-source global sync when synced-skills.json is corrupt", () => {
    const { home, statePath } = makeSingleHome();
    writeFile(statePath, '{"links": {"alpha": false}}\n');

    assertRefusedWithParity(
      { scope: "global" },
      home,
      statePath,
      'an entry of its "links" is not a string',
      [home],
    );
  });

  it("accepts valid empty synced-skills.json and recovers cleanly once corrupt state is removed", () => {
    const { home, statePath } = makeSingleHome();
    writeFile(statePath, '{\n  "links": {}\n}\n');
    const syncedSingle = SyncConfig({ scope: "global" }, home);
    expect("changed" in syncedSingle).toBe(true);

    const multi = makeMultiHome();
    writeFile(multi.statePath, "{corrupt");
    assertRefusedWithParity({ scope: "global" }, multi.home, multi.statePath, /^not JSON:/, [
      multi.home,
      multi.srcA,
    ]);

    NodeFS.unlinkSync(multi.statePath);
    const recovered = SyncConfig({ scope: "global" }, multi.home);
    expect("changed" in recovered).toBe(true);
    expect(JSON.parse(NodeFS.readFileSync(multi.statePath, "utf8"))).toEqual({
      links: { alpha: NodePath.join(multi.srcA, "skills", "alpha") },
    });

    const repeat = SyncConfig({ scope: "global" }, multi.home);
    expect("changed" in repeat && repeat.changed).toEqual([]);
  });
});
