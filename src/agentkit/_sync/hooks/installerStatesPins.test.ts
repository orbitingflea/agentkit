import * as NodeFS from "node:fs";
import * as NodeOS from "node:os";
import * as NodePath from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { CheckConfig } from "../sync/index.ts";
import { CheckHooks, SetupHooks, TeardownHooks } from "./index.ts";

const tempDirs: Array<string> = [];

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    NodeFS.rmSync(dir, { recursive: true, force: true });
  }
});

const tempFolder = (prefix: string): string => {
  const dir = NodeFS.mkdtempSync(NodePath.join(NodeOS.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
};

const writeFile = (path: string, content: string, mode?: number): void => {
  NodeFS.mkdirSync(NodePath.dirname(path), { recursive: true });
  NodeFS.writeFileSync(path, content, mode === undefined ? undefined : { mode });
};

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
        entries[key] = `file:${(stat.mode & 0o777).toString(8)}:${NodeFS.readFileSync(full).toString("base64")}`;
      }
    }
  };
  if (NodeFS.existsSync(root)) walk(root, "");
  return entries;
};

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
    legacyCli: NodePath.join(home, ".agentkit", "hooks-runner", "cli.mjs"),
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
              { hooks: [{ type: "command", command: `${h.legacyCli} run claude Stop`, timeout: 600 }] },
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
  it.each([
    ["unclosed multiline basic string", 'note = """unterminated\n', "ends inside a multiline string or an array"],
    ["unclosed multiline literal string", "note = '''unterminated\n", "ends inside a multiline string or an array"],
    ["unclosed array", "items = [\n  1,\n", "ends inside a multiline string or an array"],
    [
      "inline hooks.state table at root",
      'hooks.state = { a = { enabled = true } }\n',
      'keeps hook trust outside [hooks.state."<key>"] tables',
    ],
    [
      "state assignment inside [hooks] table",
      "[hooks]\nstate = {}\n",
      'keeps hook trust outside [hooks.state."<key>"] tables',
    ],
    [
      "dotted subkey inside [hooks.state.<key>]",
      '[hooks.state."k"]\nsub.enabled = true\n',
      'keeps hook trust outside [hooks.state."<key>"] tables',
    ],
    [
      "multiline value inside [hooks.state.<key>]",
      '[hooks.state."k"]\ntrusted_hash = """\nsha256:abc\n"""\n',
      'keeps hook trust outside [hooks.state."<key>"] tables',
    ],
  ] as const)("refuses SetupHooks on %s, and allows TeardownHooks only when no Codex entries exist", (_label, toml, why) => {
    const h = makeHome(["codex"]);
    writeFile(h.files.codexConfig, toml);
    const before = snapshotTree(h.home);

    const setup = SetupHooks(h.home);
    expect("refusedBecause" in setup && setup.refusedBecause).toContain(why);
    expect(snapshotTree(h.home)).toEqual(before);

    // Without any Codex entries of ours, teardown does not need to touch config.toml.
    expect(TeardownHooks(h.home)).toEqual({ changedFiles: [] });
    expect(snapshotTree(h.home)).toEqual(before);
  });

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

  it("detects Codex hooks-off feature flags accurately in CheckConfig", () => {
    const checkFlag = (toml: string): ReadonlyArray<string> => {
      const h = makeHome(["codex"]);
      writeFile(NodePath.join(h.home, ".agents", "AGENTS.md"), "# rules\n");
      NodeFS.mkdirSync(NodePath.join(h.home, ".agents", "skills"), { recursive: true });
      writeFile(h.files.codexConfig, toml);
      return CheckConfig({ scope: "global" }, h.home)
        .findings.filter((f) => f.level === "problem" && f.kind === "hooks" && f.agent === "codex")
        .map((f) => f.text);
    };

    expect(checkFlag("[features]\nhooks = false\n")).toEqual([
      "the hooks feature is off here, so Codex runs no hook; sync leaves it",
    ]);
    expect(checkFlag("[features]\ncodex_hooks = false\n")).toEqual([
      "the hooks feature is off here, so Codex runs no hook; sync leaves it",
    ]);
    expect(checkFlag("features.hooks = false\n")).toEqual([
      "the hooks feature is off here, so Codex runs no hook; sync leaves it",
    ]);
    // Newer `hooks = true` overrides older `codex_hooks = false`.
    expect(checkFlag("[features]\ncodex_hooks = false\nhooks = true\n")).toEqual([]);
    // Fake `[features]` inside a multiline string does not turn hooks off.
    expect(checkFlag('note = """\n[features]\nhooks = false\n"""\n')).toEqual([]);
  });
});

describe("installer Antigravity and filesystem edge states", () => {
  it("keeps foreign agy hook groups, rejects empty agentkit_hooks on setup, and leaves it on teardown", () => {
    const h = makeHome(["agy"]);
    writeFile(
      h.files.agy,
      JSON.stringify({ custom_group: { Stop: [{ type: "command", command: "/opt/custom" }] } }, null, 2),
    );
    expect("wiredAgents" in SetupHooks(h.home)).toBe(true);
    const wired = JSON.parse(NodeFS.readFileSync(h.files.agy, "utf8"));
    expect(wired.custom_group).toEqual({ Stop: [{ type: "command", command: "/opt/custom" }] });
    expect(wired.agentkit_hooks.PreInvocation[0].timeout).toBe(1200);
    expect(wired.agentkit_hooks.PreToolUse[0]).toMatchObject({ matcher: "*" });
    expect(wired.agentkit_hooks.PostToolUse[0]).toMatchObject({ matcher: "*" });

    expect("changedFiles" in TeardownHooks(h.home)).toBe(true);
    expect(JSON.parse(NodeFS.readFileSync(h.files.agy, "utf8"))).toEqual({
      custom_group: { Stop: [{ type: "command", command: "/opt/custom" }] },
    });

    // Empty agentkit_hooks object has zero runner commands: SetupHooks refuses, TeardownHooks leaves it alone.
    writeFile(h.files.agy, JSON.stringify({ agentkit_hooks: {} }));
    const before = snapshotTree(h.home);
    expect(SetupHooks(h.home)).toEqual({
      refusedBecause: expect.stringContaining('the hook named "agentkit_hooks" holds entries'),
    });
    expect(snapshotTree(h.home)).toEqual(before);
    expect(TeardownHooks(h.home)).toEqual({ changedFiles: [] });
    expect(snapshotTree(h.home)).toEqual(before);
  });

  it("refuses symlink or directory at destination runner binary and preserves symlinked config file mode", () => {
    const linkHome = makeHome(["claude"]);
    const decoy = NodePath.join(linkHome.home, "decoy-bin");
    writeFile(decoy, "decoy\n");
    NodeFS.mkdirSync(linkHome.runnerDir, { recursive: true });
    NodeFS.symlinkSync(decoy, linkHome.runnerBin);
    const linkStart = snapshotTree(linkHome.home);

    expect(SetupHooks(linkHome.home)).toEqual({ refusedBecause: `${linkHome.runnerBin} is a link` });
    expect(CheckHooks(linkHome.home, linkHome.home).problems).toContain(`${linkHome.runnerBin} is a link`);
    expect(snapshotTree(linkHome.home)).toEqual(linkStart);

    const dirHome = makeHome(["claude"]);
    NodeFS.mkdirSync(dirHome.runnerBin, { recursive: true });
    const dirStart = snapshotTree(dirHome.home);

    expect(SetupHooks(dirHome.home)).toEqual({
      refusedBecause: `${dirHome.runnerBin} is not a regular file`,
    });
    expect(CheckHooks(dirHome.home, dirHome.home).problems).toContain(
      `${dirHome.runnerBin} is not a regular file`,
    );
    expect(snapshotTree(dirHome.home)).toEqual(dirStart);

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

  it("changes nothing across all agents and runner folder when any one agent config is refused", () => {
    const h = makeHome(["claude", "codex", "agy"]);
    writeFile(h.files.agy, "{ broken json");
    const before = snapshotTree(h.home);

    const refused = SetupHooks(h.home);
    expect("refusedBecause" in refused && refused.refusedBecause).toContain(h.files.agy);
    expect(snapshotTree(h.home)).toEqual(before);
    expect(NodeFS.existsSync(h.runnerDir)).toBe(false);
    expect(NodeFS.existsSync(h.files.claude)).toBe(false);
    expect(NodeFS.existsSync(h.files.codexHooks)).toBe(false);
  });
});
