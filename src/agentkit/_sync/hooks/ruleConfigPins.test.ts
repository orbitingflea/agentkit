import * as NodeFS from "node:fs";
import * as NodePath from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { CheckConfig, SyncConfig } from "../sync/index.ts";
import { CheckHooks, SetupHooks } from "./index.ts";
import { useTempFolder, writeFile } from "./tests/kit.ts";

const tempFolder = useTempFolder(afterEach);

const makeWiredHome = () => {
  const home = tempFolder("agentkit-rule-pins-");
  const claude = NodePath.join(home, ".claude");
  const hooksDir = NodePath.join(home, ".agentkit", "hooks");
  const configFile = NodePath.join(home, ".agentkit", "config.json");
  NodeFS.mkdirSync(claude, { recursive: true });
  NodeFS.mkdirSync(NodePath.join(home, ".agents", "skills"), { recursive: true });
  writeFile(NodePath.join(home, ".agents", "AGENTS.md"), "# rules\n");
  const setup = SetupHooks(home);
  expect("wiredAgents" in setup).toBe(true);
  return { home, claude, hooksDir, configFile };
};

const writeRule = (dir: string, name: string, value: unknown): string => {
  const file = NodePath.join(dir, `${name}.json`);
  writeFile(file, typeof value === "string" ? value : `${JSON.stringify(value, null, 2)}\n`);
  return file;
};

describe("host config.json validation fixtures", () => {
  it("reports a dangling symlink or directory at config.json in CheckHooks and refuses SyncConfig", () => {
    const dangling = makeWiredHome();
    NodeFS.symlinkSync("/nonexistent/agentkit-config.json", dangling.configFile);

    expect(CheckHooks(dangling.home, dangling.home).problems).toContain(
      `${dangling.configFile}: a link to nothing`,
    );
    const danglingSync = SyncConfig({ scope: "global" }, dangling.home);
    expect("conflicts" in danglingSync && danglingSync.conflicts).toContainEqual(
      expect.objectContaining({ path: dangling.configFile, text: "a link to nothing" }),
    );

    const folder = makeWiredHome();
    NodeFS.mkdirSync(folder.configFile, { recursive: true });

    expect(CheckHooks(folder.home, folder.home).problems).toContain(
      `${folder.configFile}: not a file`,
    );
    const folderSync = SyncConfig({ scope: "global" }, folder.home);
    expect("conflicts" in folderSync && folderSync.conflicts).toContainEqual(
      expect.objectContaining({ path: folder.configFile, text: "not a file" }),
    );
  });

  it.each([
    ["invalid JSON", "{ bad", "not JSON: "],
    ["JSON array", "[]", "the file does not hold a JSON object"],
    ["JSON null", "null", "the file does not hold a JSON object"],
    ["JSON string", '"text"', "the file does not hold a JSON object"],
    ["unknown top-level key", JSON.stringify({ unknownKey: true }), 'unknown key "unknownKey"'],
    ["non-list sources", JSON.stringify({ sources: "/tmp" }), '"sources" must be a list of folder paths'],
    [
      "non-list disabledHooks",
      JSON.stringify({ disabledHooks: "guard" }),
      '"disabledHooks" must be a list of hook names',
    ],
  ] as const)("reports %s in config.json", (_label, raw, expectedText) => {
    const { home, configFile } = makeWiredHome();
    writeFile(configFile, raw);

    expect(CheckHooks(home, home).problems).toEqual([
      expect.stringContaining(`${configFile}: ${expectedText}`),
    ]);
  });

  it("allows modelMaxInputTokens and transcriptArchive without schema validation while keeping other checks active", () => {
    const { home, configFile } = makeWiredHome();
    writeFile(
      configFile,
      JSON.stringify({
        modelMaxInputTokens: { "claude-opus": 200000, arbitrary: "ignored-here" },
        transcriptArchive: { dir: "/tmp/transcripts", index: "/tmp/transcripts/index.tsv" },
      }),
    );

    expect(CheckHooks(home, home).problems).toEqual([]);
    expect(CheckConfig({ scope: "global" }, home).findings.filter((f) => f.level === "conflict")).toEqual([]);
  });

  it("validates sources entries: non-strings, relative paths, ~//, files, duplicates, and managed-dir guards", () => {
    const { home, configFile } = makeWiredHome();
    const regularFile = NodePath.join(home, "not-a-dir.txt");
    writeFile(regularFile, "x\n");
    const validSrc = tempFolder("agentkit-valid-src-");
    const aliasSrc = NodePath.join(home, "alias-src");
    NodeFS.symlinkSync(validSrc, aliasSrc);

    const pointsToSkills = tempFolder("agentkit-pts-skills-");
    NodeFS.symlinkSync(NodePath.join(home, ".agents", "skills"), NodePath.join(pointsToSkills, "skills"));
    const pointsToAgentsMd = tempFolder("agentkit-pts-agents-md-");
    NodeFS.symlinkSync(NodePath.join(home, ".agents", "AGENTS.md"), NodePath.join(pointsToAgentsMd, "AGENTS.md"));
    const pointsToHooks = tempFolder("agentkit-pts-hooks-");
    NodeFS.mkdirSync(NodePath.join(home, ".agentkit", "hooks"), { recursive: true });
    NodeFS.symlinkSync(NodePath.join(home, ".agentkit", "hooks"), NodePath.join(pointsToHooks, "hooks"));

    writeFile(
      configFile,
      JSON.stringify({
        sources: [
          "",
          42,
          "relative/path",
          "~//double-slash",
          regularFile,
          NodePath.join(home, ".agents"),
          NodePath.join(home, ".agentkit"),
          pointsToSkills,
          pointsToAgentsMd,
          pointsToHooks,
          validSrc,
          aliasSrc,
        ],
      }),
    );

    expect(CheckHooks(home, home).problems).toEqual([
      `${configFile}: each entry of "sources" must be an absolute path or ~/...`,
      `${configFile}: each entry of "sources" must be an absolute path or ~/...`,
      `${configFile}: source "relative/path" must be an absolute path or ~/...`,
      `${configFile}: source "~//double-slash" must be an absolute path or ~/...`,
      `${regularFile}: source is not a folder`,
      `${NodePath.join(home, ".agents")}: source must not be or point into ~/.agents or ~/.agentkit`,
      `${NodePath.join(home, ".agentkit")}: source must not be or point into ~/.agents or ~/.agentkit`,
      `${pointsToSkills}: source must not be or point into ~/.agents or ~/.agentkit`,
      `${pointsToAgentsMd}: source must not be or point into ~/.agents or ~/.agentkit`,
      `${pointsToHooks}: source must not be or point into ~/.agents or ~/.agentkit`,
      `${aliasSrc}: duplicate source (same folder as ${validSrc})`,
    ]);
  });

  it("expands ~ and ~/subdir sources and loads their hook rules", () => {
    const { home, configFile } = makeWiredHome();
    const sub = NodePath.join(home, "shared-source");
    const script = NodePath.join(sub, "hooks", "ok.sh");
    writeFile(script, "#!/bin/sh\n", 0o755);
    writeRule(NodePath.join(sub, "hooks"), "from_tilde", {
      events: ["Stop"],
      command: ["ok.sh"],
    });
    writeFile(configFile, JSON.stringify({ sources: ["~/shared-source"] }));

    expect(CheckHooks(home, home).problems).toEqual([]);
  });

  it("validates disabledHooks entries and reports unmatched notes only when no user hook matches", () => {
    const { home, hooksDir, configFile } = makeWiredHome();
    writeFile(
      configFile,
      JSON.stringify({
        disabledHooks: ["", ".", "..", "a/b", "a\\b", 7, "with_ext.json"],
      }),
    );

    expect(CheckHooks(home, home).problems).toEqual([
      `${configFile}: invalid disabled hook name ""`,
      `${configFile}: invalid disabled hook name "."`,
      `${configFile}: invalid disabled hook name ".."`,
      `${configFile}: invalid disabled hook name "a/b"`,
      `${configFile}: invalid disabled hook name "a\\\\b"`,
      `${configFile}: invalid disabled hook name 7`,
      `${configFile}: invalid disabled hook name "with_ext.json" (omit .json)`,
    ]);

    // A disabled hook matching a user rule emits no unmatched note; one matching only a project rule does.
    const project = NodePath.join(home, "proj");
    writeRule(hooksDir, "user_muted", { events: ["Stop"], command: ["/nonexistent/user_muted"] });
    writeRule(NodePath.join(project, ".agentkit", "hooks"), "proj_only", {
      events: ["Stop"],
      command: ["/bin/sh"],
    });
    writeFile(configFile, JSON.stringify({ disabledHooks: ["user_muted", "proj_only"] }));

    expect(CheckHooks(project, home).problems).toEqual([]);
    const check = CheckConfig({ scope: "global" }, home);
    expect(check.findings.filter((f) => f.level === "note" && f.kind === "hooks")).toEqual([
      expect.objectContaining({
        path: configFile,
        text: 'disabled hook "proj_only" matches no user hook rule',
      }),
    ]);
  });
});

describe("hook rule file validation fixtures", () => {
  it.each([
    ["non-object array", "[]", "the file does not hold a JSON object"],
    ["non-object null", "null", "the file does not hold a JSON object"],
    ["unknown key", { events: ["Stop"], command: ["/bin/sh"], extra: 1 }, 'unknown key "extra"'],
    ["missing events", { command: ["/bin/sh"] }, '"events" must be a non-empty list'],
    ["empty events", { events: [], command: ["/bin/sh"] }, '"events" must be a non-empty list'],
    ["non-list events", { events: "Stop", command: ["/bin/sh"] }, '"events" must be a non-empty list'],
    ["missing command", { events: ["Stop"] }, '"command" must be a list of strings that starts with a program'],
    ["empty command", { events: ["Stop"], command: [] }, '"command" must be a list of strings that starts with a program'],
    [
      "empty command[0]",
      { events: ["Stop"], command: ["", "--flag"] },
      '"command" must be a list of strings that starts with a program',
    ],
    [
      "non-string command arg",
      { events: ["Stop"], command: ["/bin/sh", 1] },
      '"command" must be a list of strings that starts with a program',
    ],
    [
      "toolClasses on non-tool event",
      { events: ["Stop"], command: ["/bin/sh"], toolClasses: ["shell"] },
      '"toolClasses" is only for rules whose events are all PreTool, PermissionRequest or PostTool',
    ],
    [
      "toolClasses on mixed tool and non-tool events",
      { events: ["PreTool", "PromptSubmit"], command: ["/bin/sh"], toolClasses: ["shell"] },
      '"toolClasses" is only for rules whose events are all PreTool, PermissionRequest or PostTool',
    ],
    [
      "empty toolClasses",
      { events: ["PreTool"], command: ["/bin/sh"], toolClasses: [] },
      '"toolClasses" must be a non-empty list',
    ],
    [
      "unknown toolClass",
      { events: ["PostTool"], command: ["/bin/sh"], toolClasses: ["network"] },
      '"toolClasses" has the unknown value "network"',
    ],
    [
      "empty agents",
      { events: ["Stop"], command: ["/bin/sh"], agents: [] },
      '"agents" must be a non-empty list',
    ],
    [
      "unknown agent",
      { events: ["Stop"], command: ["/bin/sh"], agents: ["gemini"] },
      '"agents" has the unknown value "gemini"',
    ],
    [
      "non-boolean automated",
      { events: ["Stop"], command: ["/bin/sh"], automated: "true" },
      '"automated" must be a boolean',
    ],
    [
      "zero timeoutSeconds",
      { events: ["Stop"], command: ["/bin/sh"], timeoutSeconds: 0 },
      '"timeoutSeconds" must be a number from above 0 to 590',
    ],
    [
      "negative timeoutSeconds",
      { events: ["Stop"], command: ["/bin/sh"], timeoutSeconds: -5 },
      '"timeoutSeconds" must be a number from above 0 to 590',
    ],
    [
      "over-max timeoutSeconds",
      { events: ["Stop"], command: ["/bin/sh"], timeoutSeconds: 591 },
      '"timeoutSeconds" must be a number from above 0 to 590',
    ],
    [
      "string timeoutSeconds",
      { events: ["Stop"], command: ["/bin/sh"], timeoutSeconds: "10" },
      '"timeoutSeconds" must be a number from above 0 to 590',
    ],
  ] as const)("rejects %s", (_label, body, expectedText) => {
    const { home, hooksDir } = makeWiredHome();
    const file = writeRule(hooksDir, "case", body);

    expect(CheckHooks(home, home).problems).toEqual([`${file}: ${expectedText}`]);
  });

  it("accepts boundary valid rules including all tool events/classes, automated booleans, timeout limits, and ~/ command expansion", () => {
    const { home, hooksDir } = makeWiredHome();
    const homeBin = NodePath.join(home, "bin", "guard.sh");
    writeFile(homeBin, "#!/bin/sh\n", 0o755);

    writeRule(hooksDir, "all_tools", {
      events: ["PreTool", "PermissionRequest", "PostTool"],
      command: ["~/bin/guard.sh", "--arg"],
      toolClasses: ["shell", "edit", "read", "mcp", "unknown"],
      agents: ["claude", "codex", "agy"],
      automated: false,
      timeoutSeconds: 0.5,
    });
    writeRule(hooksDir, "max_timeout", {
      events: ["SessionStart", "PromptSubmit", "Stop", "PostCompact"],
      command: ["/bin/sh"],
      automated: true,
      timeoutSeconds: 590,
    });

    expect(CheckHooks(home, home).problems).toEqual([]);

    // Missing ~/ command is reported at the expanded path.
    const missingRule = writeRule(hooksDir, "missing_tilde", {
      events: ["Stop"],
      command: ["~/bin/missing.sh"],
    });
    expect(CheckHooks(home, home).problems).toEqual([
      `${missingRule}: ${NodePath.join(home, "bin", "missing.sh")} is missing or not executable`,
    ]);
  });

  it("ignores bare .json and *.json directories, counts dangling *.json links for duplicates, and reports non-folder hooks dir", () => {
    const { home, hooksDir, configFile } = makeWiredHome();
    const src = tempFolder("agentkit-src-dangling-");
    NodeFS.mkdirSync(hooksDir, { recursive: true });
    NodeFS.mkdirSync(NodePath.join(src, "hooks"), { recursive: true });

    // Bare ".json" and a directory named "subdir.json" are ignored.
    writeFile(NodePath.join(hooksDir, ".json"), "{ invalid");
    NodeFS.mkdirSync(NodePath.join(hooksDir, "subdir.json"));

    // Dangling symlink in source collides by name with a valid rule in ~/.agentkit/hooks.
    const danglingLink = NodePath.join(src, "hooks", "clash.json");
    NodeFS.symlinkSync("/nonexistent/clash.json", danglingLink);
    const localClash = writeRule(hooksDir, "clash", {
      events: ["Stop"],
      command: ["/nonexistent/should_not_be_checked_when_colliding"],
    });

    // Same name in project hooks is NOT a duplicate conflict.
    const project = NodePath.join(home, "proj");
    writeRule(hooksDir, "shared_with_project", { events: ["Stop"], command: ["/bin/sh"] });
    writeRule(NodePath.join(project, ".agentkit", "hooks"), "shared_with_project", {
      events: ["Stop"],
      command: ["/bin/sh"],
    });

    writeFile(configFile, JSON.stringify({ sources: [src] }));

    const problems = CheckHooks(project, home).problems;
    expect(problems).toContainEqual(expect.stringContaining(`${danglingLink}: `));
    expect(problems).toContain(
      `${localClash}: duplicate hook name "clash" (also defined at ${danglingLink})`,
    );
    expect(problems).not.toContainEqual(expect.stringContaining("should_not_be_checked_when_colliding"));
    expect(problems).not.toContainEqual(expect.stringContaining("shared_with_project"));

    // A regular file where a source's hooks folder goes is reported as a problem.
    const badHooksSrc = tempFolder("agentkit-bad-hooks-src-");
    const badHooksPath = NodePath.join(badHooksSrc, "hooks");
    writeFile(badHooksPath, "not a dir\n");
    writeFile(configFile, JSON.stringify({ sources: [badHooksSrc] }));

    expect(CheckHooks(home, home).problems).toContainEqual(
      expect.stringContaining(`${badHooksPath}: `),
    );
  });
});
