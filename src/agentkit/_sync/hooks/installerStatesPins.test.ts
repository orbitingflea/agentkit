import * as NodeFS from "node:fs";
import * as NodePath from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { CheckHooks, SetupHooks, TeardownHooks } from "./index.ts";
import { tree, useTempFolder, writeFile } from "./tests/kit.ts";

const tempFolder = useTempFolder(afterEach);

const makeHome = (agents: ReadonlyArray<"claude" | "codex" | "agy"> = ["claude", "codex", "agy"]) => {
  const home = tempFolder("agentkit-installer-pins-");
  const claude = NodePath.join(home, ".claude");
  const codex = NodePath.join(home, ".codex");
  const gemini = NodePath.join(home, ".gemini");
  if (agents.includes("claude")) NodeFS.mkdirSync(claude, { recursive: true });
  if (agents.includes("codex")) NodeFS.mkdirSync(codex, { recursive: true });
  if (agents.includes("agy")) NodeFS.mkdirSync(gemini, { recursive: true });
  return {
    home,
    runnerDir: NodePath.join(home, ".agentkit", "hooks-runner"),
    runnerBin: NodePath.join(home, ".agentkit", "hooks-runner", "agentkit-hooks-runner"),
    files: {
      claude: NodePath.join(claude, "settings.json"),
      codexHooks: NodePath.join(codex, "hooks.json"),
      codexConfig: NodePath.join(codex, "config.toml"),
      agy: NodePath.join(gemini, "config", "hooks.json"),
    },
  };
};

describe("installer JSON formatting and foreign entry preservation", () => {
  it("preserves tab indentation, inline sibling formatting, key order, and trailing newline state across setup and teardown", () => {
    const h = makeHome(["claude"]);
    const original = '{\n\t"theme": "dark",\n\t"compact": [1, 2, 3],\n\t"nested": {"a": 1}\n}';
    writeFile(h.files.claude, original);

    const setup = SetupHooks(h.home);
    expect("wiredAgents" in setup).toBe(true);
    const wiredText = NodeFS.readFileSync(h.files.claude, "utf8");
    expect(wiredText.endsWith("\n")).toBe(false);
    expect(wiredText).toContain('\t"theme": "dark",');
    expect(wiredText).toContain('\t"compact": [1, 2, 3],');
    expect(wiredText).toContain('\t"nested": {"a": 1},');
    expect(wiredText).toContain('\t"hooks": {');

    const teardown = TeardownHooks(h.home);
    expect("changedFiles" in teardown).toBe(true);
    expect(NodeFS.readFileSync(h.files.claude, "utf8")).toBe(original);
  });

  it("preserves non-managed event keys and non-standard foreign groups in Claude and Codex hook files", () => {
    const h = makeHome(["claude", "codex"]);
    const initialClaude = {
      model: "opus",
      hooks: {
        Notification: { nonList: true },
        Stop: ["foreign-marker", { matcher: "keep-without-hooks-array" }],
      },
    };
    const initialCodex = {
      hooks: {
        CustomEvent: { keep: 1 },
        PreToolUse: [{ matcher: "custom", hooks: [{ type: "command", command: "/opt/foreign" }] }],
      },
    };
    writeFile(h.files.claude, `${JSON.stringify(initialClaude, null, 4)}\n`);
    writeFile(h.files.codexHooks, `${JSON.stringify(initialCodex, null, 4)}\n`);

    expect("wiredAgents" in SetupHooks(h.home)).toBe(true);
    const claudeAfter = JSON.parse(NodeFS.readFileSync(h.files.claude, "utf8"));
    expect(claudeAfter.hooks.Notification).toEqual({ nonList: true });
    expect(claudeAfter.hooks.Stop.slice(0, 2)).toEqual([
      "foreign-marker",
      { matcher: "keep-without-hooks-array" },
    ]);
    expect(NodeFS.readFileSync(h.files.claude, "utf8")).toContain('    "model": "opus"');

    const codexAfter = JSON.parse(NodeFS.readFileSync(h.files.codexHooks, "utf8"));
    expect(codexAfter.hooks.CustomEvent).toEqual({ keep: 1 });
    expect(codexAfter.hooks.PreToolUse[0]).toEqual(initialCodex.hooks.PreToolUse[0]);

    expect("changedFiles" in TeardownHooks(h.home)).toBe(true);
    expect(JSON.parse(NodeFS.readFileSync(h.files.claude, "utf8"))).toEqual(initialClaude);
    expect(JSON.parse(NodeFS.readFileSync(h.files.codexHooks, "utf8"))).toEqual(initialCodex);
  });

  it("deduplicates repeated own shims and repairs modified own Codex entries and their trust tables", () => {
    const h = makeHome(["claude", "codex"]);
    writeFile(
      h.files.claude,
      JSON.stringify(
        {
          hooks: {
            Stop: [
              { hooks: [{ type: "command", command: `${h.runnerBin} run claude Stop`, timeout: 600 }] },
              { hooks: [{ type: "command", command: `${h.runnerBin} run claude Stop`, timeout: 99 }] },
            ],
          },
        },
        null,
        2,
      ),
    );
    writeFile(
      h.files.codexHooks,
      JSON.stringify(
        {
          hooks: {
            Stop: [{ hooks: [{ type: "command", command: `${h.runnerBin} run codex Stop`, timeout: 42 }] }],
          },
        },
        null,
        2,
      ),
    );

    expect("wiredAgents" in SetupHooks(h.home)).toBe(true);
    const claudeStop = JSON.parse(NodeFS.readFileSync(h.files.claude, "utf8")).hooks.Stop;
    expect(claudeStop).toEqual([
      { hooks: [{ type: "command", command: `${h.runnerBin} run claude Stop`, timeout: 600 }] },
    ]);
    const codexStop = JSON.parse(NodeFS.readFileSync(h.files.codexHooks, "utf8")).hooks.Stop;
    expect(codexStop).toEqual([
      { hooks: [{ type: "command", command: `${h.runnerBin} run codex Stop`, timeout: 600 }] },
    ]);
    expect(CheckHooks(h.home, h.home).problems).toEqual([]);

    // User-modified timeout on our Codex entry is still removed cleanly by TeardownHooks.
    const edited = JSON.parse(NodeFS.readFileSync(h.files.codexHooks, "utf8"));
    edited.hooks.Stop[0].hooks[0].timeout = 123;
    writeFile(h.files.codexHooks, `${JSON.stringify(edited, null, 2)}\n`);
    expect("changedFiles" in TeardownHooks(h.home)).toBe(true);
    expect(JSON.parse(NodeFS.readFileSync(h.files.codexHooks, "utf8"))).toEqual({});
    expect(NodeFS.readFileSync(h.files.codexConfig, "utf8")).toBe("");
  });
});

describe("installer Codex TOML parser and trust edge states", () => {
  it("preserves [[array]] tables and fake headers inside multiline literal strings, and repairs stale trust tables", () => {
    const h = makeHome(["codex"]);
    const initialToml = [
      'model = "gpt-5"',
      "",
      "[[mcp_servers]]",
      'name = "demo"',
      "prompt = '''",
      '[hooks.state."fake:stop:0:0"]',
      "enabled = false",
      "'''",
      "",
    ].join("\n");
    writeFile(h.files.codexConfig, initialToml);

    expect("wiredAgents" in SetupHooks(h.home)).toBe(true);
    const wired = NodeFS.readFileSync(h.files.codexConfig, "utf8");
    expect(wired).toContain(initialToml.trimEnd());
    expect(CheckHooks(h.home, h.home).problems).toEqual([]);

    // Flip enabled = false and add an extra key on one of our trust tables; SetupHooks repairs it.
    const damaged = wired.replace("enabled = true", 'enabled = false\nextra = "drift"');
    writeFile(h.files.codexConfig, damaged);
    expect(CheckHooks(h.home, h.home).problems).toEqual([
      `not set up: ${h.files.codexConfig} (trust the Codex hook entries)`,
    ]);
    expect("wiredAgents" in SetupHooks(h.home)).toBe(true);
    expect(NodeFS.readFileSync(h.files.codexConfig, "utf8")).toBe(wired);
  });
});

describe("installer Antigravity and filesystem edge states", () => {
  it("rejects empty agentkit_hooks on setup, and leaves it on teardown", () => {
    const h = makeHome(["agy"]);
    // Empty agentkit_hooks object has zero runner commands: SetupHooks refuses, TeardownHooks leaves it alone.
    writeFile(h.files.agy, JSON.stringify({ agentkit_hooks: {} }));
    const before = tree(h.home);
    expect(SetupHooks(h.home)).toEqual({
      refusedBecause: expect.stringContaining('the hook named "agentkit_hooks" holds entries'),
    });
    expect(tree(h.home)).toEqual(before);
    expect(TeardownHooks(h.home)).toEqual({ changedFiles: [] });
    expect(tree(h.home)).toEqual(before);
  });

  it("refuses a directory at destination runner binary and preserves symlinked config file mode", () => {
    const dirHome = makeHome(["claude"]);
    NodeFS.mkdirSync(dirHome.runnerBin, { recursive: true });
    const dirStart = tree(dirHome.home);

    expect(SetupHooks(dirHome.home)).toEqual({
      refusedBecause: `${dirHome.runnerBin} is not a regular file`,
    });
    expect(CheckHooks(dirHome.home, dirHome.home).problems).toContain(
      `${dirHome.runnerBin} is not a regular file`,
    );
    expect(tree(dirHome.home)).toEqual(dirStart);

    // Writing through a symlinked settings.json preserves the target file's 0600 mode.
    const modeHome = makeHome(["claude"]);
    const realSettings = NodePath.join(modeHome.home, "private-settings.json");
    writeFile(realSettings, '{"private":true}\n', 0o600);
    NodeFS.symlinkSync(realSettings, modeHome.files.claude);

    expect("wiredAgents" in SetupHooks(modeHome.home)).toBe(true);
    expect(NodeFS.statSync(realSettings).mode & 0o777).toBe(0o600);
    expect("changedFiles" in TeardownHooks(modeHome.home)).toBe(true);
    expect(NodeFS.statSync(realSettings).mode & 0o777).toBe(0o600);
  });
});
