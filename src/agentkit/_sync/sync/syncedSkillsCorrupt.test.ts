import * as NodeFS from "node:fs";
import * as NodePath from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { Finding } from "../abstract/sync.ts";
import { CheckConfig, SyncConfig } from "./index.ts";
import {
  expectRefused,
  makeSkill,
  makeSourcedHome,
  syncedSkillsPath,
  useTempFolder,
  writeFile,
} from "./tests/kit.ts";

const tempFolder = useTempFolder(afterEach);

const makeSingleHome = () => {
  const home = tempFolder("agentkit-corrupt-single-");
  const claude = NodePath.join(home, ".claude");
  NodeFS.mkdirSync(claude, { recursive: true });
  makeSkill(NodePath.join(home, ".agents", "skills"), "alpha");
  writeFile(NodePath.join(home, ".agents", "AGENTS.md"), "# rules\n");
  return { home, claude, statePath: syncedSkillsPath(home) };
};

const expectStateRefused = (
  home: string,
  text: string | RegExp,
  roots: ReadonlyArray<string>,
): ReadonlyArray<Finding<"conflict">> => {
  const path = syncedSkillsPath(home);
  const { findings } = CheckConfig({ scope: "global" }, home);
  expect(findings.filter((finding) => finding.level === "fix" && finding.path === path)).toEqual([]);
  return expectRefused(
    { scope: "global" },
    home,
    {
      kind: "skills",
      agent: null,
      path,
      text: typeof text === "string" ? text : expect.stringMatching(text),
    },
    roots,
  );
};

describe("corrupt or unreadable synced-skills.json pre-apply conflicts", () => {
  it.each([
    ["invalid JSON", "{not valid json", /^not JSON:/],
    ["empty file", "", /^not JSON:/],
    ["JSON array", "[]\n", "it does not hold a JSON object"],
    ["missing links key", "{}\n", 'its "links" is not an object'],
    ["links is array", '{"links": []}\n', 'its "links" is not an object'],
    ["non-string link value", '{"links": {"alpha": 123}}\n', 'an entry of its "links" is not a string'],
  ])("refuses multi-source sync with zero mutations when synced-skills.json holds %s", (_label, raw, expected) => {
    const { home, srcA, statePath } = makeSourcedHome(tempFolder);
    writeFile(statePath, raw);

    expectStateRefused(home, expected, [home, srcA]);
    expect(NodeFS.existsSync(NodePath.join(home, ".agents"))).toBe(false);
  });

  it("refuses multi-source sync when synced-skills.json is a symlink even to valid JSON", () => {
    const { home, srcA, statePath } = makeSourcedHome(tempFolder);
    const target = NodePath.join(home, "outside.json");
    writeFile(target, '{"links": {}}\n');
    NodeFS.mkdirSync(NodePath.dirname(statePath), { recursive: true });
    NodeFS.symlinkSync(target, statePath);

    expectStateRefused(home, /^cannot read it:/, [home, srcA]);
  });

  it("refuses multi-source sync when synced-skills.json is a directory", () => {
    const { home, srcA, statePath } = makeSourcedHome(tempFolder);
    NodeFS.mkdirSync(statePath, { recursive: true });

    expectStateRefused(home, /^cannot read it:/, [home, srcA]);
  });

  it("refuses multi-source sync when ~/.agentkit/state is a regular file or symlink", () => {
    const { home, srcA, statePath } = makeSourcedHome(tempFolder);
    const stateDir = NodePath.dirname(statePath);
    writeFile(stateDir, "not a folder\n");
    expectStateRefused(home, /^cannot read it:/, [home, srcA]);

    NodeFS.unlinkSync(stateDir);
    const realDir = NodePath.join(home, "real-state");
    NodeFS.mkdirSync(realDir, { recursive: true });
    NodeFS.symlinkSync(realDir, stateDir);
    expectStateRefused(home, /^cannot read it:/, [home, srcA]);
  });

  it("refuses multi-source sync when synced-skills.json is unreadable (chmod 000)", () => {
    if (process.getuid?.() === 0) return;
    const { home, srcA, statePath } = makeSourcedHome(tempFolder);
    writeFile(statePath, '{"links": {}}\n');
    NodeFS.chmodSync(statePath, 0o000);

    expectStateRefused(home, /^cannot read it:/, [srcA]);
  });

  it("lists synced-skills.json conflict alongside other conflicts and changes nothing", () => {
    const { home, srcA, statePath } = makeSourcedHome(tempFolder);
    writeFile(statePath, "{corrupt");
    const blockingSkill = NodePath.join(home, ".agents", "skills", "alpha");
    writeFile(blockingSkill, "unmanaged file\n");

    const conflicts = expectStateRefused(home, /^not JSON:/, [home, srcA]);
    expect(conflicts).toContainEqual(
      expect.objectContaining({
        level: "conflict",
        kind: "skills",
        path: blockingSkill,
      }),
    );
  });

  it("refuses empty-sources sync when synced-skills.json is corrupt after removing config.json (with or without generated AGENTS.md)", () => {
    const { home, srcA, statePath } = makeSourcedHome(tempFolder);
    const initial = SyncConfig({ scope: "global" }, home);
    expect("changed" in initial).toBe(true);

    // Case 1: config.json removed while generated AGENTS.md is still present (enters managed branch).
    NodeFS.unlinkSync(NodePath.join(home, ".agentkit", "config.json"));
    writeFile(statePath, "{corrupt");
    expectStateRefused(home, /^not JSON:/, [home, srcA]);

    // Case 2: generated AGENTS.md also gone (enters single-source branch with stale skill links).
    NodeFS.unlinkSync(NodePath.join(home, ".agents", "AGENTS.md"));
    expectStateRefused(home, /^not JSON:/, [home, srcA]);
  });

  it("refuses single-source global sync when synced-skills.json is corrupt", () => {
    const { home, statePath } = makeSingleHome();
    writeFile(statePath, '{"links": {"alpha": false}}\n');

    expectStateRefused(home, 'an entry of its "links" is not a string', [home]);
  });

  it("accepts valid empty synced-skills.json and recovers cleanly once corrupt state is removed", () => {
    const { home, statePath } = makeSingleHome();
    writeFile(statePath, '{\n  "links": {}\n}\n');
    const syncedSingle = SyncConfig({ scope: "global" }, home);
    expect("changed" in syncedSingle).toBe(true);

    const multi = makeSourcedHome(tempFolder);
    writeFile(multi.statePath, "{corrupt");
    expectStateRefused(multi.home, /^not JSON:/, [multi.home, multi.srcA]);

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
