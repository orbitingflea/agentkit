import { describe, expect, it } from "vitest";

import type { Finding } from "../abstract/sync.ts";
import {
  blocking,
  conflictAt,
  isRefusal,
  levels,
  makeHome,
  makeLink,
  note,
  useTempFolder,
  writeFile,
} from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

describe("SyncConfig, global scope (source and config problems)", () => {
  it("removes no link and lists one problem when the canonical skills folder is missing", () => {
    const sandbox = makeHome(tempFolder);
    sandbox.sync();
    NodeFS.rmSync(sandbox.canonical, { recursive: true });
    const before = sandbox.tree();

    const result = sandbox.sync();

    expect(result).toEqual({
      changed: [],
      findings: [
        expect.objectContaining({
          level: "problem",
          path: sandbox.canonical,
          text: "it is missing, so no skill is linked or listed",
        }),
      ],
    });
    expect(sandbox.tree()).toEqual(before);
  });

  it("keeps a link to a canonical skill that is a link to nothing, and lists the problem", () => {
    const sandbox = makeHome(tempFolder);
    makeLink(NodePath.join(sandbox.home, "checkout", "away"), NodePath.join(sandbox.canonical, "away"));
    makeLink("../../.agents/skills/away", NodePath.join(sandbox.claude, "skills", "away"));

    const findings = sandbox.check().findings;

    expect(findings).toContainEqual(
      expect.objectContaining({ level: "problem", path: NodePath.join(sandbox.canonical, "away") }),
    );
    expect(findings).not.toContainEqual(
      expect.objectContaining({ path: NodePath.join(sandbox.claude, "skills", "away") }),
    );
  });

  it("removes no link to a canonical entry that is a file, not a skill", () => {
    const sandbox = makeHome(tempFolder);
    writeFile(NodePath.join(sandbox.canonical, "README.md"), "# Skills\n");
    makeLink("../../.agents/skills/README.md", NodePath.join(sandbox.claude, "skills", "README.md"));

    expect(sandbox.check().findings).not.toContainEqual(
      expect.objectContaining({ path: NodePath.join(sandbox.claude, "skills", "README.md") }),
    );
  });

  it("lists a canonical skill without SKILL.md as a problem and still links it", () => {
    const sandbox = makeHome(tempFolder);
    NodeFS.mkdirSync(NodePath.join(sandbox.canonical, "draft"));

    const result = sandbox.sync();

    expect(result).toMatchObject({
      findings: [
        {
          level: "problem",
          path: NodePath.join(sandbox.canonical, "draft"),
          text: "it has no readable SKILL.md, so no agent loads it",
        },
      ],
    });
    expect(NodeFS.readlinkSync(NodePath.join(sandbox.claude, "skills", "draft"))).toBe("../../.agents/skills/draft");
  });

  it("lists a missing canonical AGENTS.md as a problem and links no instruction file", () => {
    const sandbox = makeHome(tempFolder);
    NodeFS.rmSync(sandbox.agentsFile);

    const findings = sandbox.check().findings;

    expect(levels(findings, "problem")).toEqual([
      expect.objectContaining({ kind: "instructions", path: sandbox.agentsFile }),
    ]);
    expect(findings).not.toContainEqual(expect.objectContaining({ kind: "instructions", level: "fix" }));
  });

  it("refuses a read error at a claimed path, and a check does not throw for it", () => {
    const sandbox = makeHome(tempFolder);
    writeFile(NodePath.join(sandbox.claude, "skills"), "not a folder\n");
    writeFile(NodePath.join(sandbox.gemini, "config"), "not a folder\n");

    expect(levels(sandbox.check().findings, "conflict")).toEqual([
      conflictAt(NodePath.join(sandbox.claude, "skills"), "a file, not a folder"),
      conflictAt(NodePath.join(sandbox.gemini, "config", "skills.json"), "cannot read it: ENOTDIR"),
      conflictAt(NodePath.join(sandbox.gemini, "config", "skills"), "cannot read it: ENOTDIR"),
      conflictAt(NodePath.join(sandbox.gemini, "config", "hooks.json"), "cannot read it: ENOTDIR"),
    ]);
  });

  it("lists a Codex AGENTS.override.md with text, and agy skill filters, as problems", () => {
    const sandbox = makeHome(tempFolder);
    sandbox.sync();
    writeFile(NodePath.join(sandbox.codex, "AGENTS.override.md"), "# Other rules\n");
    const linkToCanonical = NodePath.join(sandbox.home, "skills-link");
    makeLink(sandbox.canonical, linkToCanonical);
    writeFile(
      NodePath.join(sandbox.gemini, "config", "skills.json"),
      JSON.stringify({ entries: [{ path: linkToCanonical, exclude: ["beta"] }, { path: "~/.agents/skills" }] }),
    );

    expect(levels(sandbox.check().findings, "fix", "conflict", "problem", "note")).toEqual([
      expect.objectContaining({
        level: "problem",
        path: NodePath.join(sandbox.codex, "AGENTS.override.md"),
        text: expect.stringContaining("Codex reads this file in place of AGENTS.md"),
      }),
      note(
        NodePath.join(sandbox.gemini, "config", "skills.json"),
        "agy does not load the entry ~/.agents/skills; it loads only an absolute path",
      ),
      expect.objectContaining({
        level: "problem",
        path: NodePath.join(sandbox.gemini, "config", "skills.json"),
        text: expect.stringContaining("a filter (include_only or exclude)"),
      }),
    ]);
  });

  it("adds the canonical entry to an agy skills.json, keeping its other entries and layout", () => {
    const sandbox = makeHome(tempFolder);
    const file = NodePath.join(sandbox.gemini, "config", "skills.json");
    writeFile(file, '{\n    "entries": [\n        {"path": "/opt/skills"}\n    ],\n    "other": true\n}\n');

    sandbox.sync();

    expect(NodeFS.readFileSync(file, "utf8")).toBe(
      `{\n    "entries": [\n        {"path": "/opt/skills"},\n        {\n            "path": ${JSON.stringify(sandbox.canonical)}\n        }\n    ],\n    "other": true\n}\n`,
    );
  });

  it("refuses an agy skills.json that is not a JSON object with a list of entries", () => {
    const sandbox = makeHome(tempFolder);
    const file = NodePath.join(sandbox.gemini, "config", "skills.json");
    for (const text of ["[]", '{"entries": {}}', '{"entries": ["/x"]}', "{ not json"]) {
      writeFile(file, text);
      expect(levels(sandbox.check().findings, "conflict")).toEqual([conflictAt(file)]);
    }
  });

  it("lists the user's invalid hook rules and missing programs as problems", () => {
    const sandbox = makeHome(tempFolder);
    const hooksDir = NodePath.join(sandbox.home, ".agentkit", "hooks");
    writeFile(NodePath.join(hooksDir, "bad.json"), JSON.stringify({ events: ["Sometimes"], command: ["x"] }));
    writeFile(NodePath.join(hooksDir, "absent.json"), JSON.stringify({ events: ["Stop"], command: ["absent.sh"] }));

    expect(levels(sandbox.check().findings, "problem")).toEqual([
      expect.objectContaining({ kind: "hooks", path: NodePath.join(hooksDir, "bad.json") }),
      expect.objectContaining({
        kind: "hooks",
        path: NodePath.join(hooksDir, "absent.json"),
        text: "absent.sh is not in the hooks folder and not on PATH",
      }),
    ]);
  });

  it("refuses an agy skills.json whose entries are null", () => {
    const sandbox = makeHome(tempFolder);
    const file = NodePath.join(sandbox.gemini, "config", "skills.json");
    writeFile(file, '{"entries":null,"keep":true}');

    expect(levels(sandbox.check().findings, "conflict")).toEqual([conflictAt(file, '"entries" is not a list')]);
  });

  it.skipIf(process.getuid?.() === 0)("lists a canonical skill whose SKILL.md cannot be read as a problem", () => {
    const sandbox = makeHome(tempFolder);
    const skillFile = NodePath.join(sandbox.canonical, "alpha", "SKILL.md");
    NodeFS.chmodSync(skillFile, 0o000);

    const findings = sandbox.check().findings;

    NodeFS.chmodSync(skillFile, 0o644);
    expect(levels(findings, "problem")).toEqual([
      expect.objectContaining({
        path: NodePath.join(sandbox.canonical, "alpha"),
        text: "it has no readable SKILL.md, so no agent loads it",
      }),
    ]);
  });

  it("lists the problem of each rule at its own file, also when two of them read the same", () => {
    const sandbox = makeHome(tempFolder);
    const hooksDir = NodePath.join(sandbox.home, ".agentkit", "hooks");
    writeFile(NodePath.join(hooksDir, "a.json"), JSON.stringify({ events: ["Stop"], command: [".json: example-inexistent"] }));
    writeFile(NodePath.join(hooksDir, "a.json: .json"), JSON.stringify({ events: ["Stop"], command: ["example-inexistent"] }));

    expect(levels(sandbox.check().findings, "problem")).toEqual([
      expect.objectContaining({
        path: NodePath.join(hooksDir, "a.json"),
        text: ".json: example-inexistent is not in the hooks folder and not on PATH",
      }),
      expect.objectContaining({
        path: NodePath.join(hooksDir, "a.json: .json"),
        text: "example-inexistent is not in the hooks folder and not on PATH",
      }),
    ]);
  });

  it.skipIf(process.getuid?.() === 0)("lists a canonical AGENTS.md that cannot be read as a problem", () => {
    const sandbox = makeHome(tempFolder);
    NodeFS.chmodSync(sandbox.agentsFile, 0o000);

    const findings = sandbox.check().findings;

    NodeFS.chmodSync(sandbox.agentsFile, 0o644);
    expect(levels(findings, "problem")).toEqual([
      expect.objectContaining({ kind: "instructions", path: sandbox.agentsFile, text: expect.stringContaining("cannot be read") }),
    ]);
  });

  it("lists a target whose own setting turns hooks off as a problem, and leaves the setting", () => {
    const sandbox = makeHome(tempFolder);
    const settings = NodePath.join(sandbox.claude, "settings.json");
    const config = NodePath.join(sandbox.codex, "config.toml");
    writeFile(settings, '{ "disableAllHooks": true }\n');
    writeFile(config, "[features]\nhooks = false\n");
    const codexB = tempFolder("agentkit-sync-codex-b-");
    writeFile(NodePath.join(codexB, "config.toml"), "features.codex_hooks = false\n");
    const codexC = tempFolder("agentkit-sync-codex-c-");
    writeFile(NodePath.join(codexC, "config.toml"), "[features]\ncodex_hooks = false\nhooks = true\n");
    const targets = { codex: [sandbox.codex, codexB, codexC] };
    const off = (agent: string, path: string) =>
      expect.objectContaining({ level: "problem", kind: "hooks", agent, path, text: expect.stringContaining("runs no hook") });
    const offFindings = (findings: ReadonlyArray<Finding>) => findings.filter((finding) => finding.text.includes("runs no hook"));

    const result = sandbox.sync({ scope: "global", targets });

    expect(isRefusal(result)).toBe(false);
    expect(JSON.parse(NodeFS.readFileSync(settings, "utf8"))).toMatchObject({ disableAllHooks: true });
    expect(NodeFS.readFileSync(config, "utf8")).toMatch(/^\[features\]\nhooks = false\n/);
    const expected = [off("claude", settings), off("codex", config), off("codex", NodePath.join(codexB, "config.toml"))];
    expect(offFindings(sandbox.check({ scope: "global", targets }).findings)).toEqual(expected);
    const folder = tempFolder("agentkit-sync-plain-");
    expect(offFindings(sandbox.check({ scope: "project", folder, targets }).findings)).toEqual(expected);
  });

  it("makes no link to a canonical skill that is a link to nothing, so it never closes a loop", () => {
    const sandbox = makeHome(tempFolder);
    const alpha = NodePath.join(sandbox.canonical, "alpha");
    NodeFS.rmSync(alpha, { recursive: true });
    makeLink("../../.claude/skills/alpha", alpha);
    NodeFS.mkdirSync(NodePath.join(sandbox.claude, "skills"));

    expect(isRefusal(sandbox.sync())).toBe(false);

    expect(NodeFS.lstatSync(NodePath.join(sandbox.claude, "skills", "alpha"), { throwIfNoEntry: false })).toBeUndefined();
    expect(blocking(sandbox.check().findings)).toEqual([
      expect.objectContaining({ level: "problem", path: alpha, text: expect.stringContaining("a link to nothing") }),
    ]);
  });
});
