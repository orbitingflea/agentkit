import { describe, expect, it } from "vitest";

import {
  AGENTS,
  type HookSandbox as Sandbox,
  type HookStub as Stub,
  addedContext,
  contextOutput as context,
  deniedPreTool as denied,
  makeHookSandbox,
  recorded,
  useTempFolder,
} from "./kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeSandbox = (stubs: ReadonlyArray<Stub> = []) => makeHookSandbox(tempFolder, stubs);

describe("the rule files of a hooks folder", () => {
  const writeRule = (hooksDir: string, name: string, rule: unknown): void => {
    NodeFS.mkdirSync(hooksDir, { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(hooksDir, `${name}.json`),
      typeof rule === "string" ? rule : JSON.stringify(rule),
    );
  };
  const says = (text: string): ReadonlyArray<string> => ["/bin/sh", "-c", `printf %s '${text}'`];
  const adds = (name: string) => ({ events: ["SessionStart"], command: says(context(name)) });
  const startSession = (sandbox: Sandbox, at?: string) =>
    sandbox.call("claude", "SessionStart", recorded.claude.sessionStart, at);

  it("merge in the code point order of their names, and a name can be a number", async () => {
    const sandbox = makeSandbox();
    const names = ["b", "a-b", "\u{1F600}", "a", "9", "\uFF5E", "B", "10"];
    for (const name of names) writeRule(sandbox.hooksDir, name, adds(name));

    expect(await startSession(sandbox)).toBe(
      addedContext(
        "SessionStart",
        ["10", "9", "B", "a", "a-b", "b", "\uFF5E", "\u{1F600}"].join("\n\n"),
      ),
    );
    expect(sandbox.errors()).toEqual([]);
  });

  it("are the JSON files directly in the folder, also a link to a file", async () => {
    const sandbox = makeSandbox();
    const elsewhere = NodePath.join(sandbox.root, "elsewhere");
    writeRule(elsewhere, "target", adds("linked"));
    writeRule(sandbox.hooksDir, "direct", adds("direct"));
    NodeFS.symlinkSync(
      NodePath.join(elsewhere, "target.json"),
      NodePath.join(sandbox.hooksDir, "link.json"),
    );
    writeRule(NodePath.join(sandbox.hooksDir, "below"), "nested", adds("nested"));
    writeRule(NodePath.join(sandbox.hooksDir, "folder.json"), "inside", adds("inside"));
    writeRule(sandbox.hooksDir, "", adds("no name"));
    NodeFS.writeFileSync(NodePath.join(sandbox.hooksDir, "notes.txt"), JSON.stringify(adds("x")));
    NodeFS.writeFileSync(NodePath.join(sandbox.hooksDir, "rule.json.bak"), "{");

    expect(await startSession(sandbox)).toBe(addedContext("SessionStart", "direct\n\nlinked"));
    expect(sandbox.errors()).toEqual([]);
  });

  it("apply to the listed agents and tool classes only, with ~ as the home folder", async () => {
    const sandbox = makeSandbox([
      { events: ["PreTool"], agents: ["codex", "agy"], exit: 2, stderr: "not on claude" },
      { events: ["PreTool"], toolClasses: ["edit", "read"], exit: 2, stderr: "not for shell" },
    ]);
    NodeFS.mkdirSync(NodePath.join(sandbox.home, "bin"));
    NodeFS.writeFileSync(
      NodePath.join(sandbox.home, "bin", "guard"),
      '#!/bin/sh\necho "$1" >&2\nexit 2\n',
      { mode: 0o755 },
    );
    writeRule(sandbox.hooksDir, "tilde", {
      events: ["PreTool"],
      toolClasses: ["shell"],
      agents: ["claude"],
      command: ["~/bin/guard", "~/notes", "~"],
      timeoutSeconds: 590,
    });

    expect(await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell)).toBe(
      denied(`${sandbox.home}/notes`),
    );
    expect(await sandbox.call("codex", "PreToolUse", recorded.codex.preToolUseShell)).toBe(
      denied("not on claude"),
    );
    expect(await sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseEdit)).toBe(
      denied("not for shell"),
    );
  });

  const INVALID: ReadonlyArray<readonly [name: string, rule: unknown, reason: string]> = [
    ["agents-empty", { events: ["Stop"], command: ["x"], agents: [] }, '"agents" must be a non'],
    ["agents-unknown", { events: ["Stop"], command: ["x"], agents: ["cursor"] }, '"agents" has'],
    ["automated-null", { events: ["Stop"], command: ["x"], automated: null }, '"automated" must be a boolean'],
    ["automated-number", { events: ["Stop"], command: ["x"], automated: 1 }, '"automated" must be a boolean'],
    ["automated-text", { events: ["Stop"], command: ["x"], automated: "true" }, '"automated" must be a boolean'],
    ["command-empty", { events: ["Stop"], command: [] }, '"command" must be a list'],
    ["command-first-empty", { events: ["Stop"], command: ["", "x"] }, '"command" must be a list'],
    ["command-not-text", { events: ["Stop"], command: ["x", 7] }, '"command" must be a list'],
    ["command-text", { events: ["Stop"], command: "x" }, '"command" must be a list'],
    ["events-empty", { events: [], command: ["x"] }, '"events" must be a non-empty list'],
    ["events-missing", { command: ["x"] }, '"events" must be a non-empty list'],
    ["events-native", { events: ["PreToolUse"], command: ["x"] }, '"events" has the unknown'],
    ["key-enabled", { events: ["Stop"], command: ["x"], enabled: true }, 'unknown key "enabled"'],
    ["key-hooks", { hooks: { a: { events: ["Stop"], command: ["x"] } } }, 'unknown key "hooks"'],
    ["key-timeout", { events: ["Stop"], command: ["x"], timeout: 5 }, 'unknown key "timeout"'],
    ["key-tools", { events: ["PreTool"], command: ["x"], tools: ["shell"] }, 'unknown key "tools"'],
    ["key-version", { version: 1, events: ["Stop"], command: ["x"] }, 'unknown key "version"'],
    ["not-json", "{", "parsing"],
    ["not-object", [{ events: ["Stop"], command: ["x"] }], "does not hold a JSON object"],
    ["timeout-high", { events: ["Stop"], command: ["x"], timeoutSeconds: 590.5 }, "above 0 to 590"],
    ["timeout-text", { events: ["Stop"], command: ["x"], timeoutSeconds: "10" }, "above 0 to 590"],
    ["timeout-zero", { events: ["Stop"], command: ["x"], timeoutSeconds: 0 }, "above 0 to 590"],
    [
      "tool-classes-empty",
      { events: ["PreTool"], command: ["x"], toolClasses: [] },
      '"toolClasses" must be a non-empty list',
    ],
    [
      "tool-classes-on-stop",
      { events: ["PreTool", "Stop"], command: ["x"], toolClasses: ["shell"] },
      '"toolClasses" is only for rules whose events are all PreTool, PermissionRequest or PostTool',
    ],
    [
      "tool-classes-unknown",
      { events: ["PostTool"], command: ["x"], toolClasses: ["search"] },
      '"toolClasses" has the unknown value "search"',
    ],
  ];

  it("skip an invalid file, log it at the session start, and keep the valid files", async () => {
    const sandbox = makeSandbox();
    const project = sandbox.project("plain", []);
    for (const [name, rule] of INVALID) writeRule(sandbox.hooksDir, name, rule);
    writeRule(sandbox.hooksDir, "valid", adds("the user rule"));
    writeRule(project.hooksDir, "key-tools", INVALID.find(([name]) => name === "key-tools")?.[1]);
    writeRule(project.hooksDir, "valid", adds("the project rule"));

    expect(await startSession(sandbox, project.folder)).toBe(
      addedContext("SessionStart", "the user rule\n\nthe project rule"),
    );

    const problems = sandbox.errors().map((line) => String(line.problem));
    expect(problems).toHaveLength(INVALID.length + 1);
    for (const [index, [name, , reason]] of INVALID.entries()) {
      expect(problems[index]?.startsWith(`${sandbox.hooksDir}/${name}.json: `)).toBe(true);
      expect(problems[index]).toContain(reason);
    }
    expect(problems.at(-1)).toBe(`${project.hooksDir}/key-tools.json: unknown key "tools"`);
    expect(sandbox.errors()[0]).toMatchObject({ agent: "claude" });

    await sandbox.call("claude", "Stop", recorded.claude.stop, project.folder);
    expect(sandbox.errors()).toHaveLength(INVALID.length + 1);
  });
});

describe("automated runs and rule filtering", () => {
  const withAutomatedEnv = async <T>(
    value: string | undefined,
    body: () => Promise<T>,
  ): Promise<T> => {
    const previous = process.env.AGENTKIT_AUTOMATED;
    if (value === undefined) delete process.env.AGENTKIT_AUTOMATED;
    else process.env.AGENTKIT_AUTOMATED = value;
    try {
      return await body();
    } finally {
      if (previous === undefined) delete process.env.AGENTKIT_AUTOMATED;
      else process.env.AGENTKIT_AUTOMATED = previous;
    }
  };

  it.each(AGENTS)(
    "sets automated: true only when AGENTKIT_AUTOMATED=1 on %s",
    async (agent) => {
      const sandbox = makeSandbox([{ events: ["PreTool"] }]);
      for (const value of [undefined, "", "0", "true", "1"] as const) {
        await withAutomatedEnv(value, () =>
          sandbox.call(agent, "PreToolUse", recorded[agent].preToolUseShell),
        );
      }
      expect(sandbox.received().map((event) => event.automated)).toEqual([
        false,
        false,
        false,
        false,
        true,
      ]);
      expect(sandbox.errors()).toEqual([]);
    },
  );

  it("filters rules by automated", async () => {
    const sandbox = makeSandbox([
      { events: ["PreTool"], automated: false },
      { events: ["PreTool"], automated: true },
      { events: ["PreTool"] },
    ]);

    await withAutomatedEnv(undefined, () =>
      sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell),
    );
    expect(sandbox.received(0)).toMatchObject([{ automated: false }]);
    expect(sandbox.received(1)).toEqual([]);
    expect(sandbox.received(2)).toMatchObject([{ automated: false }]);

    await withAutomatedEnv("1", () =>
      sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell),
    );
    expect(sandbox.received(0)).toHaveLength(1);
    expect(sandbox.received(1)).toMatchObject([{ automated: true }]);
    expect(sandbox.received(2)).toMatchObject([{ automated: false }, { automated: true }]);
    expect(sandbox.errors()).toEqual([]);
  });

  it("runs no rules when automated filters out all rules", async () => {
    const sandbox = makeSandbox([{ events: ["PreTool"], automated: false }]);

    await withAutomatedEnv("1", () =>
      sandbox.call("claude", "PreToolUse", recorded.claude.preToolUseShell),
    );

    expect(sandbox.received(0)).toEqual([]);

    const onlyAutomated = makeSandbox([{ events: ["PreTool"], automated: true }]);

    await withAutomatedEnv(undefined, () =>
      onlyAutomated.call("codex", "PreToolUse", recorded.codex.preToolUseShell),
    );

    expect(onlyAutomated.received(0)).toEqual([]);
  });
});

describe("multi-source host config (~/.agentkit/config.json)", () => {
  const writeRule = (hooksDir: string, name: string, rule: unknown): void => {
    NodeFS.mkdirSync(hooksDir, { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(hooksDir, `${name}.json`),
      typeof rule === "string" ? rule : JSON.stringify(rule),
    );
  };
  const adds = (name: string) => ({
    events: ["SessionStart"],
    command: ["/bin/sh", "-c", 'printf %s "$1"', "sh", context(name)],
  });
  const startSession = (sandbox: Sandbox, at?: string) =>
    sandbox.call("claude", "SessionStart", recorded.claude.sessionStart, at);

  it("runs hooks from configured sources and ~/.agentkit/hooks in name order, resolving relative scripts per source", async () => {
    const sandbox = makeSandbox();
    const shared = NodePath.join(sandbox.home, "shared-source");
    const local = tempFolder("agentkit-local-source-");
    NodeFS.mkdirSync(NodePath.join(shared, "hooks", "sub"), { recursive: true });
    NodeFS.mkdirSync(NodePath.join(local, "hooks"), { recursive: true });
    const sharedScript = NodePath.join(shared, "hooks", "sub", "emit.sh");
    NodeFS.writeFileSync(sharedScript, '#!/bin/sh\nprintf \'{"context":"from shared"}\'\n', { mode: 0o755 });
    const localScript = NodePath.join(local, "hooks", "emit.sh");
    NodeFS.writeFileSync(localScript, '#!/bin/sh\nprintf \'{"context":"from local"}\'\n', { mode: 0o755 });
    writeRule(NodePath.join(shared, "hooks"), "20-shared", {
      events: ["SessionStart"],
      command: ["sub/emit.sh"],
    });
    writeRule(NodePath.join(local, "hooks"), "10-local", {
      events: ["SessionStart"],
      command: ["emit.sh"],
    });
    writeRule(sandbox.hooksDir, "30-home", adds("from home"));
    NodeFS.mkdirSync(NodePath.join(sandbox.home, ".agentkit"), { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(sandbox.home, ".agentkit", "config.json"),
      JSON.stringify({ sources: ["~/shared-source", local] }),
    );

    expect(await startSession(sandbox, sandbox.home)).toBe(
      addedContext("SessionStart", "from local\n\nfrom shared\n\nfrom home"),
    );
    expect(sandbox.errors()).toEqual([]);
  });

  it("skips duplicate user hook names, logs the conflict at SessionStart, and keeps project hooks of the same name", async () => {
    const sandbox = makeSandbox();
    const srcA = tempFolder("agentkit-src-a-");
    const srcB = tempFolder("agentkit-src-b-");
    const project = sandbox.project("app", []);
    writeRule(NodePath.join(srcA, "hooks"), "dup", adds("from A"));
    writeRule(NodePath.join(srcB, "hooks"), "dup", adds("from B"));
    writeRule(NodePath.join(srcA, "hooks"), "ok", adds("unique A"));
    writeRule(project.hooksDir, "dup", adds("from project"));
    NodeFS.mkdirSync(NodePath.join(sandbox.home, ".agentkit"), { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(sandbox.home, ".agentkit", "config.json"),
      JSON.stringify({ sources: [srcA, srcB] }),
    );

    expect(await startSession(sandbox, project.folder)).toBe(
      addedContext("SessionStart", "unique A\n\nfrom project"),
    );
    expect(sandbox.errors().map((entry) => String(entry.problem))).toEqual([
      `${NodePath.join(srcB, "hooks", "dup.json")}: duplicate hook name "dup" (also defined at ${NodePath.join(srcA, "hooks", "dup.json")})`,
    ]);
  });

  it("skips user hooks named in disabledHooks while still running project hooks of the same name", async () => {
    const sandbox = makeSandbox();
    const src = tempFolder("agentkit-src-");
    const project = sandbox.project("app", []);
    writeRule(NodePath.join(src, "hooks"), "muted", adds("muted user"));
    writeRule(NodePath.join(src, "hooks"), "kept", adds("kept user"));
    writeRule(project.hooksDir, "muted", adds("project muted"));
    NodeFS.mkdirSync(NodePath.join(sandbox.home, ".agentkit"), { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(sandbox.home, ".agentkit", "config.json"),
      JSON.stringify({ sources: [src], disabledHooks: ["muted"] }),
    );

    expect(await startSession(sandbox, project.folder)).toBe(
      addedContext("SessionStart", "kept user\n\nproject muted"),
    );
    expect(sandbox.errors()).toEqual([]);
  });

  it("logs invalid config.json at SessionStart and still runs hooks from ~/.agentkit/hooks", async () => {
    const sandbox = makeSandbox();
    writeRule(sandbox.hooksDir, "home", adds("home still runs"));
    NodeFS.mkdirSync(NodePath.join(sandbox.home, ".agentkit"), { recursive: true });
    NodeFS.writeFileSync(NodePath.join(sandbox.home, ".agentkit", "config.json"), "{bad json");

    expect(await startSession(sandbox, sandbox.home)).toBe(addedContext("SessionStart", "home still runs"));
    expect(sandbox.errors()).toHaveLength(1);
    expect(String(sandbox.errors()[0]?.problem)).toContain("config.json: not JSON");
  });

  it("does not double-run or bypass disabledHooks when a configured source is also a project's .agentkit folder", async () => {
    const sandbox = makeSandbox();
    const project = sandbox.project("app", []);
    writeRule(project.hooksDir, "once", adds("runs once"));
    writeRule(project.hooksDir, "muted", adds("must stay off"));
    NodeFS.mkdirSync(NodePath.join(sandbox.home, ".agentkit"), { recursive: true });
    NodeFS.writeFileSync(
      NodePath.join(sandbox.home, ".agentkit", "config.json"),
      JSON.stringify({
        sources: [NodePath.join(project.folder, ".agentkit")],
        disabledHooks: ["muted"],
      }),
    );

    expect(await startSession(sandbox, project.folder)).toBe(addedContext("SessionStart", "runs once"));
    expect(sandbox.errors()).toEqual([]);
  });
});
