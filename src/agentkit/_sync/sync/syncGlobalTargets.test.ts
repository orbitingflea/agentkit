import { describe, expect, it } from "vitest";

import { CheckHooks } from "../hooks/index.ts";
import { SyncConfig } from "./index.ts";
import {
  blocking,
  isRefusal,
  levels,
  makeHome,
  makeLink,
  makeSkill,
  note,
  useTempFolder,
  writeFile,
} from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

describe("SyncConfig, global scope (targets and links)", () => {
  it("wires each of several Claude Code and Codex homes, and keys Codex trust by the real path", () => {
    const sandbox = makeHome(tempFolder);
    const claudeB = NodePath.join(sandbox.home, "instances", "claude-b");
    const codexB = NodePath.join(sandbox.home, "instances", "codex-b");
    const codexBLink = NodePath.join(sandbox.home, "codex-b-link");
    NodeFS.mkdirSync(claudeB, { recursive: true });
    NodeFS.mkdirSync(codexB, { recursive: true });
    makeLink(codexB, codexBLink);

    const result = sandbox.sync({
      scope: "global",
      targets: { claude: [sandbox.claude, claudeB], codex: [sandbox.codex, codexBLink] },
    });

    expect(isRefusal(result)).toBe(false);
    expect(NodeFS.readlinkSync(NodePath.join(claudeB, "skills", "alpha"))).toBe("../../../.agents/skills/alpha");
    expect(NodeFS.readlinkSync(NodePath.join(codexB, "AGENTS.md"))).toBe("../../.agents/AGENTS.md");
    const keys = (dir: string) => [
      ...new Set(
        [...NodeFS.readFileSync(NodePath.join(dir, "config.toml"), "utf8").matchAll(/^\[hooks\.state\."(.*):[a-z_]+:\d+:\d+"\]$/gm)].map(
          ([, file]) => file,
        ),
      ),
    ];
    expect(keys(sandbox.codex)).toEqual([NodePath.join(sandbox.codex, "hooks.json")]);
    expect(keys(codexB)).toEqual([NodePath.join(codexB, "hooks.json")]);
    for (const dir of [sandbox.claude, claudeB]) {
      expect(NodeFS.readFileSync(NodePath.join(dir, "settings.json"), "utf8")).toContain(" run claude Stop");
    }
    expect(NodeFS.existsSync(NodePath.join(sandbox.gemini, "config", "hooks.json"))).toBe(true);
    expect(
      sandbox.sync({ scope: "global", targets: { claude: [sandbox.claude, claudeB], codex: [sandbox.codex, codexBLink] } }),
    ).toEqual({ changed: [], findings: [] });
  });

  it("keys the trust of the default Codex home by its path as written, also through a link", () => {
    const sandbox = makeHome(tempFolder);
    const real = NodePath.join(sandbox.home, "dotfiles", "codex");
    NodeFS.mkdirSync(NodePath.dirname(real));
    NodeFS.renameSync(sandbox.codex, real);
    makeLink(real, sandbox.codex);

    sandbox.sync();

    expect(NodeFS.readFileSync(NodePath.join(real, "config.toml"), "utf8")).toContain(
      `[hooks.state."${NodePath.join(sandbox.codex, "hooks.json")}:stop:0:0"]`,
    );
  });

  it("plans a skills folder that two Claude Code homes share once", () => {
    const sandbox = makeHome(tempFolder);
    const claudeB = NodePath.join(sandbox.home, "claude-b");
    NodeFS.mkdirSync(NodePath.join(sandbox.claude, "skills"));
    makeLink(NodePath.join(sandbox.claude, "skills"), NodePath.join(claudeB, "skills"));

    const result = sandbox.sync({ scope: "global", targets: { claude: [sandbox.claude, claudeB] } });

    expect(result).toMatchObject({ findings: [] });
    expect(NodeFS.readdirSync(NodePath.join(sandbox.claude, "skills")).sort()).toEqual(["alpha", "beta"]);
  });

  it("refuses two Codex homes that share one config.toml, and changes nothing", () => {
    const sandbox = makeHome(tempFolder);
    const codexB = NodePath.join(sandbox.home, "codex-b");
    writeFile(NodePath.join(sandbox.codex, "config.toml"), 'model = "m"\n');
    NodeFS.mkdirSync(codexB);
    makeLink(NodePath.join(sandbox.codex, "config.toml"), NodePath.join(codexB, "config.toml"));
    const start = sandbox.tree();

    const result = sandbox.sync({ scope: "global", targets: { codex: [sandbox.codex, codexB] } });

    expect(result).toEqual({
      conflicts: [
        expect.objectContaining({
          level: "conflict",
          kind: "hooks",
          text: expect.stringContaining(`the Codex homes ${sandbox.codex} and ${codexB} share this file`),
        }),
      ],
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("refuses two targets that are one folder, and a named target that is missing or not a folder", () => {
    const sandbox = makeHome(tempFolder);
    const link = NodePath.join(sandbox.home, "claude-link");
    makeLink(sandbox.claude, link);
    const file = NodePath.join(sandbox.home, "a-file");
    writeFile(file, "");
    const start = sandbox.tree();

    const result = sandbox.sync({
      scope: "global",
      targets: { claude: [sandbox.claude, link], codex: [NodePath.join(sandbox.home, "nowhere")], agy: [file] },
    });

    expect(result).toEqual({
      conflicts: [
        expect.objectContaining({ level: "conflict", kind: null, agent: "claude", path: link }),
        expect.objectContaining({ level: "conflict", agent: "codex", text: "the target folder does not exist" }),
        expect.objectContaining({ level: "conflict", agent: "agy", text: "the target is not a folder" }),
      ],
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("skips a default folder that is missing, and refuses when no target is left", () => {
    const sandbox = makeHome(tempFolder);
    NodeFS.rmSync(sandbox.codex, { recursive: true });
    NodeFS.rmSync(sandbox.gemini, { recursive: true });

    expect(levels(sandbox.check().findings, "conflict", "note", "problem")).toEqual([]);

    NodeFS.rmSync(sandbox.claude, { recursive: true });
    expect(sandbox.sync()).toEqual({
      conflicts: [expect.objectContaining({ level: "conflict", path: sandbox.home, text: expect.stringContaining("no target folder") })],
    });
  });

  it("writes links that resolve from the real folder of a Claude Code home that is a link", () => {
    const sandbox = makeHome(tempFolder);
    const real = NodePath.join(sandbox.home, "dotfiles", "claude");
    NodeFS.mkdirSync(NodePath.dirname(real));
    NodeFS.renameSync(sandbox.claude, real);
    makeLink(real, sandbox.claude);
    makeLink("../../../.agents/skills/alpha", NodePath.join(real, "skills", "alpha"));

    const result = sandbox.sync();

    expect(result).toMatchObject({
      changed: expect.arrayContaining([
        expect.objectContaining({ path: NodePath.join(sandbox.claude, "skills", "beta") }),
      ]),
    });
    expect(NodeFS.readlinkSync(NodePath.join(real, "skills", "beta"))).toBe("../../../.agents/skills/beta");
    expect(NodeFS.realpathSync(NodePath.join(sandbox.claude, "skills", "beta"))).toBe(
      NodePath.join(sandbox.canonical, "beta"),
    );
    expect(blocking(sandbox.check().findings)).toEqual([]);
  });

  it("links a skills folder outside the home folder by its absolute path", () => {
    const sandbox = makeHome(tempFolder);
    const outside = tempFolder("agentkit-sync-claude-");

    sandbox.sync({ scope: "global", targets: { claude: [outside] } });

    expect(NodeFS.readlinkSync(NodePath.join(outside, "skills", "alpha"))).toBe(
      NodePath.join(sandbox.canonical, "alpha"),
    );
  });

  it("accepts a Claude Code skills folder that is a link to the canonical folder", () => {
    const sandbox = makeHome(tempFolder);
    makeLink("../.agents/skills", NodePath.join(sandbox.claude, "skills"));

    expect(levels(sandbox.check().findings, "fix", "conflict", "note")).not.toContainEqual(
      expect.objectContaining({ agent: "claude", kind: "skills" }),
    );
  });

  it("keeps a link whose text leaves the home folder by a .. after a link", () => {
    const sandbox = makeHome(tempFolder);
    const other = tempFolder("agentkit-sync-other-");
    NodeFS.mkdirSync(NodePath.join(other, "child"));
    makeSkill(NodePath.join(other, ".agents", "skills"), "archived");
    makeLink(NodePath.join(other, "child"), NodePath.join(sandbox.home, "go"));
    const link = NodePath.join(sandbox.claude, "skills", "archived");
    const text = `${sandbox.home}/go/../.agents/skills/archived`;
    makeLink(text, link);

    expect(sandbox.check().findings).toContainEqual(
      note(link, `only Claude Code sees this skill; it is not in ${sandbox.canonical}`),
    );
    sandbox.sync();
    expect(NodeFS.readlinkSync(link)).toBe(text);
  });

  it("keys the trust of the default Codex home as written when a flag names it, also by its real path", () => {
    const sandbox = makeHome(tempFolder);
    const real = NodePath.join(sandbox.home, "dot", "codex");
    NodeFS.mkdirSync(NodePath.dirname(real));
    NodeFS.renameSync(sandbox.codex, real);
    makeLink(real, sandbox.codex);
    const codexB = NodePath.join(sandbox.home, "codex-b");
    NodeFS.mkdirSync(codexB);
    sandbox.sync();
    const keys = (dir: string) => [
      ...new Set(
        [...NodeFS.readFileSync(NodePath.join(dir, "config.toml"), "utf8").matchAll(/^\[hooks\.state\."(.*):[a-z_]+:\d+:\d+"\]$/gm)].map(
          ([, file]) => file,
        ),
      ),
    ];

    for (const named of [sandbox.codex, real]) {
      expect(isRefusal(sandbox.sync({ scope: "global", targets: { codex: [named, codexB] } }))).toBe(false);
      expect(keys(real)).toEqual([NodePath.join(sandbox.codex, "hooks.json")]);
      expect(keys(codexB)).toEqual([NodePath.join(codexB, "hooks.json")]);
    }
    expect(sandbox.sync()).toEqual({ changed: [], findings: [] });
    expect(CheckHooks(sandbox.home, sandbox.home).problems).toEqual([]);
  });

  it("writes relative links in a home folder whose path holds a link", () => {
    const sandbox = makeHome(tempFolder);
    const home = NodePath.join(tempFolder("agentkit-sync-home-link-"), "home");
    makeLink(sandbox.home, home);

    SyncConfig({ scope: "global" }, home);

    expect(NodeFS.readlinkSync(NodePath.join(sandbox.claude, "skills", "alpha"))).toBe("../../.agents/skills/alpha");
  });

  it("wires a second Claude Code home whose hook file another path reaches through a .. after a link", () => {
    const sandbox = makeHome(tempFolder);
    const claudeB = NodePath.join(sandbox.home, "claude-b");
    const reached = NodePath.join(sandbox.home, "d", ".claude", "settings.json");
    writeFile(NodePath.join(sandbox.claude, "settings.json"), "{}\n");
    writeFile(reached, '{"mine":1}\n');
    NodeFS.mkdirSync(NodePath.join(sandbox.home, "d", "e"));
    makeLink(NodePath.join(sandbox.home, "d", "e"), NodePath.join(sandbox.home, "sub"));
    makeLink("../sub/../.claude/settings.json", NodePath.join(claudeB, "settings.json"));
    const scope = { scope: "global", targets: { claude: [sandbox.claude, claudeB] } } as const;

    expect(isRefusal(sandbox.sync(scope))).toBe(false);

    expect(JSON.parse(NodeFS.readFileSync(reached, "utf8"))).toMatchObject({ mine: 1, hooks: expect.any(Object) });
    expect(blocking(sandbox.check(scope).findings)).toEqual([]);
  });

  it("finds a named target or project folder as the kernel follows its path, with a .. after a link", () => {
    const sandbox = makeHome(tempFolder);
    const deep = NodePath.join(sandbox.home, "deep");
    NodeFS.mkdirSync(NodePath.join(deep, "inner"), { recursive: true });
    makeLink(NodePath.join(deep, "inner"), NodePath.join(sandbox.home, "link"));
    for (const folder of [deep, sandbox.home]) {
      NodeFS.mkdirSync(NodePath.join(folder, "claude-b"));
      writeFile(NodePath.join(folder, "plain", "AGENTS.md"), "# Plain\n");
    }
    const viaLink = (name: string) => `${sandbox.home}/link/../${name}`;

    expect(isRefusal(sandbox.sync({ scope: "global", targets: { claude: [viaLink("claude-b")] } }))).toBe(false);
    expect(isRefusal(sandbox.sync({ scope: "project", folder: viaLink("plain") }))).toBe(false);

    expect(NodeFS.readlinkSync(NodePath.join(deep, "claude-b", "skills", "alpha"))).toBe("../../../.agents/skills/alpha");
    expect(NodeFS.existsSync(NodePath.join(deep, "plain", "CLAUDE.md"))).toBe(true);
    expect(NodeFS.readdirSync(NodePath.join(sandbox.home, "claude-b"))).toEqual([]);
    expect(NodeFS.readdirSync(NodePath.join(sandbox.home, "plain"))).toEqual(["AGENTS.md"]);
  });
});
