import { describe, expect, it } from "vitest";

import {
  SYNC_MODULE,
  conflictAt,
  isRefusal,
  levels,
  makeHome,
  makeLink,
  makeSkill,
  tree,
  useTempFolder,
  writeFile,
} from "./tests/kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

describe("SyncConfig, global scope (guards and hook conflicts)", () => {
  it("refuses a hook file that is a link to nothing", () => {
    const sandbox = makeHome(tempFolder);
    makeLink(NodePath.join(sandbox.home, "dotfiles", "settings.json"), NodePath.join(sandbox.claude, "settings.json"));
    const start = sandbox.tree();

    expect(sandbox.sync()).toEqual({
      conflicts: [
        expect.objectContaining({
          kind: "hooks",
          path: NodePath.join(sandbox.claude, "settings.json"),
          text: "a link to nothing; sync does not write through it",
        }),
      ],
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses a canonical skill under a name that Claude Code keeps itself, before it links one", () => {
    const sandbox = makeHome(tempFolder);
    makeSkill(sandbox.canonical, "synced");
    const start = sandbox.tree();

    expect(sandbox.sync()).toEqual({
      conflicts: [
        conflictAt(
          NodePath.join(sandbox.claude, "skills", "synced"),
          `Claude Code keeps the name synced for itself here; rename the canonical skill ${NodePath.join(sandbox.canonical, "synced")}`,
        ),
      ],
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses a write below a folder that is a link to nothing, before it writes anything", () => {
    const sandbox = makeHome(tempFolder);
    const config = NodePath.join(sandbox.gemini, "config");
    makeLink("/nonexistent/agentkit-gemini-config", config);
    const start = sandbox.tree();

    expect(levels(sandbox.check().findings, "conflict")).toEqual([
      conflictAt(NodePath.join(config, "skills.json"), `${config} is a link to nothing`),
      conflictAt(NodePath.join(config, "hooks.json"), `${config} is a link to nothing`),
    ]);
    expect(isRefusal(sandbox.sync())).toBe(true);
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses two writes that land on one file through a link", () => {
    const sandbox = makeHome(tempFolder);
    const settings = NodePath.join(sandbox.claude, "settings.json");
    const skillsList = NodePath.join(sandbox.gemini, "config", "skills.json");
    writeFile(settings, '{"keep":true}\n');
    makeLink(settings, skillsList);
    const start = sandbox.tree();

    expect(sandbox.sync()).toEqual({ conflicts: [conflictAt(settings, `the same file as ${skillsList}`)] });
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses a write that lands in a canonical source through a link", () => {
    const sandbox = makeHome(tempFolder);
    writeFile(sandbox.agentsFile, "{}\n");
    makeLink(sandbox.agentsFile, NodePath.join(sandbox.claude, "settings.json"));
    const start = sandbox.tree();

    expect(sandbox.sync()).toEqual({
      conflicts: [conflictAt(NodePath.join(sandbox.claude, "settings.json"), `the canonical ${sandbox.agentsFile}`)],
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses a Claude Code skills folder that Codex also reads, before it links a skill there", () => {
    const sandbox = makeHome(tempFolder);
    const shared = NodePath.join(sandbox.home, "shared-skills");
    NodeFS.mkdirSync(shared);
    makeLink(shared, NodePath.join(sandbox.claude, "skills"));
    makeLink(shared, NodePath.join(sandbox.codex, "skills"));
    const start = sandbox.tree();

    const result = sandbox.sync();

    expect(result).toEqual({
      conflicts: [
        conflictAt(NodePath.join(sandbox.claude, "skills", "alpha"), `Codex also reads skills in ${shared}`),
        conflictAt(NodePath.join(sandbox.claude, "skills", "beta"), `Codex also reads skills in ${shared}`),
      ],
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses a special file where a hook file goes, and never opens it", () => {
    const sandbox = makeHome(tempFolder);
    const settings = NodePath.join(sandbox.claude, "settings.json");
    NodeChildProcess.execFileSync("mkfifo", [settings]);
    const call = (name: string) => `sync.${name}({ scope: "global" }, ${JSON.stringify(sandbox.home)})`;

    const run = NodeChildProcess.spawnSync(
      process.execPath,
      [
        "--input-type=module",
        "-e",
        `const sync = await import(${JSON.stringify(SYNC_MODULE)});\n` +
          `process.stdout.write(JSON.stringify([${call("CheckConfig")}.findings, ${call("SyncConfig")}]));`,
      ],
      { encoding: "utf8", timeout: 10_000, killSignal: "SIGKILL" },
    );

    expect(run.status, "CheckConfig and SyncConfig return within 10 s").toBe(0);
    const [findings, result] = JSON.parse(run.stdout);
    const conflict = conflictAt(settings, "a special file");
    expect(levels(findings, "conflict")).toEqual([conflict]);
    expect(result).toEqual({ conflicts: [conflict] });
    expect(NodeFS.lstatSync(settings).isFIFO(), "the FIFO stays").toBe(true);
  });

  it("names the file and the agent of a hook file that it cannot wire", () => {
    const sandbox = makeHome(tempFolder);
    const file = NodePath.join(sandbox.gemini, "config", "hooks.json");
    writeFile(file, JSON.stringify({ agentkit_hooks: { Stop: [{ type: "command", command: "/opt/mine" }] } }));

    expect(levels(sandbox.check().findings, "conflict")).toEqual([
      {
        level: "conflict",
        kind: "hooks",
        agent: "agy",
        path: file,
        text: 'the hook named "agentkit_hooks" holds entries that setup did not write; give them another name',
      },
    ]);
  });

  it("refuses a link that would lead a later write of the plan elsewhere, and changes nothing", () => {
    const sandbox = makeHome(tempFolder);
    makeSkill(sandbox.canonical, "hooks-runner");
    NodeFS.mkdirSync(NodePath.join(sandbox.home, ".agentkit"));
    makeLink("../.agentkit", NodePath.join(sandbox.claude, "skills"));
    const start = sandbox.tree();

    const result = sandbox.sync();

    expect(isRefusal(result) && result.conflicts).toContainEqual(
      conflictAt(
        NodePath.join(sandbox.home, ".agentkit", "hooks-runner", "agentkit-hooks-runner"),
        NodePath.join(sandbox.claude, "skills", "hooks-runner"),
      ),
    );
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses a hook file that a target of another agent also reads, and changes nothing", () => {
    const sandbox = makeHome(tempFolder);
    const claudeB = tempFolder("agentkit-sync-claude-b-");
    const agyB = tempFolder("agentkit-sync-agy-b-");
    const settings = NodePath.join(sandbox.claude, "settings.json");
    const agyHooks = NodePath.join(sandbox.gemini, "config", "hooks.json");
    writeFile(settings, "{}\n");
    makeLink(settings, agyHooks);
    const targets = { claude: [sandbox.claude, claudeB], agy: [sandbox.gemini, agyB] };
    const start = [sandbox.tree(), tree(claudeB), tree(agyB)];

    const result = sandbox.sync({ scope: "global", targets });

    expect(isRefusal(result) && result.conflicts).toContainEqual({
      level: "conflict",
      kind: "hooks",
      agent: "agy",
      path: agyHooks,
      text: expect.stringContaining(`the same file as ${settings}`),
    });
    expect([sandbox.tree(), tree(claudeB), tree(agyB)]).toEqual(start);
  });

  it("refuses a hook file write that a link leads into the user's hook rules or a skill that Codex reads", () => {
    const cases = [
      (home: string) => {
        const rule = NodePath.join(home, ".agentkit", "hooks", "stop.json");
        writeFile(rule, JSON.stringify({ events: ["Stop"], command: ["true"] }));
        return { end: rule, text: `the canonical ${NodePath.dirname(rule)}` };
      },
      (home: string) => {
        const rule = NodePath.join(home, "rules", "stop.json");
        writeFile(rule, JSON.stringify({ events: ["Stop"], command: ["true"] }));
        makeLink(rule, NodePath.join(home, ".agentkit", "hooks", "stop.json"));
        return { end: rule, text: `the canonical ${rule}` };
      },
      (home: string) => {
        const info = NodePath.join(home, ".codex", "skills", "local-skill", "info.json");
        writeFile(info, "{}\n");
        return { end: info, text: `Codex also reads skills in ${NodePath.join(home, ".codex", "skills")}` };
      },
    ];
    for (const make of cases) {
      const sandbox = makeHome(tempFolder);
      const settings = NodePath.join(sandbox.claude, "settings.json");
      const { end, text } = make(sandbox.home);
      makeLink(end, settings);
      const start = sandbox.tree();

      expect(sandbox.sync()).toEqual({ conflicts: [conflictAt(settings, text)] });
      expect(sandbox.tree()).toEqual(start);
    }
  });

  it("names the agent of a hook file whose target holds the target of another agent", () => {
    const sandbox = makeHome(tempFolder);
    const file = NodePath.join(sandbox.gemini, "config", "hooks.json");
    writeFile(file, JSON.stringify({ agentkit_hooks: { Stop: [{ type: "command", command: "/opt/mine" }] } }));

    const findings = sandbox.check({
      scope: "global",
      targets: { claude: [NodePath.join(sandbox.gemini, "config")], agy: [sandbox.gemini] },
    }).findings;

    expect(levels(findings, "conflict")).toContainEqual(
      expect.objectContaining({ kind: "hooks", agent: "agy", path: file, text: expect.stringContaining("agentkit_hooks") }),
    );
  });

  it.skipIf(process.getuid?.() === 0)("lists every other hook finding when a hook file or the runner folder cannot be read", () => {
    const locked = makeHome(tempFolder);
    const config = NodePath.join(locked.codex, "config.toml");
    writeFile(config, "", 0o000);
    const blocked = makeHome(tempFolder);
    writeFile(NodePath.join(blocked.home, ".agentkit"), "not a folder\n");

    const findings = [locked.check().findings, blocked.check().findings];

    NodeFS.chmodSync(config, 0o644);
    expect(levels(findings[0] ?? [], "conflict")).toEqual([
      expect.objectContaining({ kind: "hooks", agent: "codex", path: config, text: expect.stringContaining("EACCES") }),
    ]);
    expect(levels(findings[1] ?? [], "conflict")).toEqual([
      expect.objectContaining({
        kind: "hooks",
        agent: null,
        path: NodePath.join(blocked.home, ".agentkit", "hooks-runner"),
        text: expect.stringContaining("ENOTDIR"),
      }),
    ]);
    for (const [index, sandbox] of [locked, blocked].entries()) {
      expect(findings[index]).toContainEqual(
        expect.objectContaining({ level: "fix", agent: "claude", path: NodePath.join(sandbox.claude, "settings.json") }),
      );
    }
  });

  it("says through a link only when a link leads the write into a canonical source", () => {
    const sandbox = makeHome(tempFolder);
    const skill = NodePath.join(sandbox.canonical, "alpha");

    const conflicts = levels(sandbox.check({ scope: "global", targets: { claude: [skill] } }).findings, "conflict");

    expect(conflicts).toContainEqual(
      conflictAt(NodePath.join(skill, "CLAUDE.md"), `it is in the canonical ${sandbox.canonical}; sync never writes there`),
    );
  });

  it("refuses a hook file write that a link leads into a skills folder that Codex reads, with no canonical skills", () => {
    const sandbox = makeHome(tempFolder);
    NodeFS.rmSync(sandbox.canonical, { recursive: true });
    writeFile(NodePath.join(sandbox.codex, "skills", "alpha", "metadata.json"), "{}\n");
    const settings = NodePath.join(sandbox.claude, "settings.json");
    makeLink("../.codex/skills/alpha/metadata.json", settings);
    const start = sandbox.tree();

    expect(sandbox.sync()).toEqual({
      conflicts: [conflictAt(settings, `Codex also reads skills in ${NodePath.join(sandbox.codex, "skills")}`)],
    });
    expect(sandbox.tree()).toEqual(start);
  });
});
