import { describe, expect, it } from "vitest";

import {
  AGY_HOOKS_TEXT,
  CLAUDE_SETTINGS,
  CODEX_HOOKS,
  HOOKS_CLI as CLI,
  type InstallerHome as Home,
  codexTrustHash,
  commands,
  foreignHandler,
  json,
  makeInstallerHome,
  refusal,
  useTempFolder,
  writeFile,
} from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeHome = (prefix?: string) => makeInstallerHome(tempFolder, prefix);

describe("the commands of cli.ts", () => {
  const run = (env: NodeJS.ProcessEnv, cwd: string, ...args: ReadonlyArray<string>) =>
    NodeChildProcess.spawnSync(process.execPath, [CLI, ...args], { env, cwd, encoding: "utf8" });
  const command = (sandbox: Home, ...args: ReadonlyArray<string>) =>
    run(sandbox.env, sandbox.home, ...args);

  it("set up, check and take down the home folder from a checkout", () => {
    const sandbox = makeHome();
    const start = sandbox.snapshot();

    expect(command(sandbox, "check").status).toBe(1);
    const setup = command(sandbox, "setup");
    expect(setup.status).toBe(0);
    expect(setup.stdout).toContain(`changed ${sandbox.runner}\n`);
    expect(setup.stdout).toContain(`changed ${sandbox.files.claude}\n`);
    expect(setup.stdout).toContain("wired: claude, codex, agy\n");
    expect(command(sandbox, "setup").stdout).toBe(
      "Nothing to change.\nwired: claude, codex, agy\n",
    );
    expect(command(sandbox, "check")).toMatchObject({
      status: 0,
      stdout: "No problem found.\n",
    });

    expect(command(sandbox, "teardown").stdout).toContain(`changed ${sandbox.runnerDir}\n`);
    expect(sandbox.snapshot()).toEqual(start);
    expect(NodeFS.existsSync(sandbox.runnerDir)).toBe(false);
    expect(command(sandbox, "teardown").stdout).toBe("Nothing to change.\n");
  });

  it("work on the folder that --home names, and check the folder that check names", () => {
    const sandbox = makeHome();
    const other = makeHome();
    const project = NodePath.join(other.home, "work");
    other.rule("absent", { events: ["Stop"], command: ["x.sh"] }, `${project}/.agentkit/hooks`);
    const untouched = sandbox.tree();

    expect(command(sandbox, "--home", other.home, "setup").status).toBe(0);
    expect(command(sandbox, "check", "--home", other.home).stdout).toBe(
      "No problem found.\n",
    );
    expect(command(sandbox, "check", project, "--home", other.home)).toMatchObject({
      status: 1,
      stdout: `problem: ${project}/.agentkit/hooks/absent.json: x.sh is not in the hooks folder and not on PATH\n`,
    });
    NodeFS.mkdirSync(NodePath.dirname(other.errorLog), { recursive: true });
    NodeFS.writeFileSync(other.errorLog, '{"problem":"earlier"}\n');
    expect(command(sandbox, "--home", other.home, "check").stdout).toBe(
      'recent failure: {"problem":"earlier"}\nNo problem found.\n',
    );

    expect(other.check().problems).toEqual([]);
    expect(sandbox.tree()).toEqual(untouched);
  });

  it("resolve --home and --home= through a symlink followed by .. without touching the lexical sibling", () => {
    const base = tempFolder("agentkit-hooks-home-link-");
    const physical = makeHome();
    const sibling = makeHome();
    NodeFS.mkdirSync(NodePath.join(base, "homes", "work"), { recursive: true });
    NodeFS.symlinkSync(physical.home, NodePath.join(base, "homes", "target"));
    NodeFS.symlinkSync(sibling.home, NodePath.join(base, "target"));
    NodeFS.symlinkSync(NodePath.join(base, "homes", "work"), NodePath.join(base, "alias"));
    const untouched = sibling.tree();

    expect(run(physical.env, base, "--home=alias/../target", "setup").status).toBe(0);
    expect(run(physical.env, base, "--home", "alias/../target", "check")).toMatchObject({
      status: 0,
      stdout: "No problem found.\n",
    });
    expect(sibling.tree()).toEqual(untouched);

    NodeFS.mkdirSync(NodePath.join(base, "new", "subhome", ".claude"), { recursive: true });
    expect(run(physical.env, base, "--home=alias/../new/subhome", "setup").status).toBe(1);
    expect(NodeFS.existsSync(NodePath.join(base, "new", "subhome", ".claude", "settings.json"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(base, "new", "subhome", ".agentkit"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(base, "homes", "new"))).toBe(false);
    expect(run(physical.env, base, "--home=missing/../target", "setup").status).toBe(1);
    expect(sibling.tree()).toEqual(untouched);

    const badHomeEnv = { ...physical.env, HOME: `${base}/missing/../target` };
    expect(run(badHomeEnv, base, "--home", physical.home, "check")).toMatchObject({
      status: 0,
      stdout: "No problem found.\n",
    });
    expect(run(badHomeEnv, base, "inbox", "post", "s1", "hi").status).toBe(1);
    expect(sibling.tree()).toEqual(untouched);
  });

  it("say why a setup was refused and change nothing", () => {
    const sandbox = makeHome();
    NodeFS.writeFileSync(sandbox.files.agy, "{ not json");
    const start = sandbox.tree();

    const refused = command(sandbox, "setup");

    expect(refused.status).toBe(1);
    expect(refused.stdout).toContain(`refused: ${sandbox.files.agy}: `);
    expect(refused.stdout).toContain("Nothing was changed.\n");
    expect(sandbox.tree()).toEqual(start);
  });

  it.each([
    ["setup", "--dry-run"],
    ["teardown", "/some/folder"],
    ["check", "/some/folder /another/folder"],
    ["run", "codex Stop"],
    ["install", ""],
    ["setup", "--home"],
  ])("refuse %s %s and change nothing", (name, rest) => {
    const sandbox = makeHome();
    const start = sandbox.tree();

    const run = command(sandbox, name, ...rest.split(" ").filter((word) => word !== ""));

    expect(run.status).toBe(1);
    expect(run.stdout).toContain("Usage: ");
    expect(sandbox.tree()).toEqual(start);
  });
});

describe("TeardownHooks", () => {
  it("restores the starting files, removes the runner folder, and then changes nothing", () => {
    const sandbox = makeHome();
    const start = sandbox.snapshot();
    sandbox.setup();

    expect(sandbox.teardown()).toEqual({
      changedFiles: [
        sandbox.files.claude,
        sandbox.files.codexHooks,
        sandbox.files.codexConfig,
        sandbox.files.agy,
        sandbox.runnerDir,
      ],
    });

    expect(sandbox.snapshot()).toEqual(start);
    expect(NodeFS.existsSync(sandbox.runnerDir)).toBe(false);
    const tornDown = sandbox.tree();
    expect(sandbox.teardown()).toEqual({ changedFiles: [] });
    expect(sandbox.tree()).toEqual(tornDown);
  });

  it("keeps empty hook lists of the user", () => {
    const sandbox = makeHome();
    writeFile(sandbox.files.claude, '{ "hooks": {} }\n');
    writeFile(sandbox.files.codexHooks, '{ "hooks": { "Notification": [] } }\n');
    const start = sandbox.tree();
    expect(sandbox.teardown()).toEqual({ changedFiles: [] });
    expect(sandbox.tree()).toEqual(start);

    sandbox.setup();
    sandbox.teardown();
    expect(JSON.parse(NodeFS.readFileSync(sandbox.files.codexHooks, "utf8"))).toEqual({ hooks: { Notification: [] } });
  });

  it("keeps the user's hooks, project hooks, the state folder and the other entries", () => {
    const sandbox = makeHome();
    const project = NodePath.join(sandbox.home, "work", "project", ".agentkit", "hooks");
    sandbox.setup();
    sandbox.rule("mine", { events: ["Stop"], command: ["mine.sh"] });
    sandbox.rule("theirs", { events: ["Stop"], command: ["theirs.sh"] }, project);
    NodeFS.mkdirSync(NodePath.join(sandbox.home, ".agentkit", "state", "agy", "conversation"), {
      recursive: true,
    });
    NodeFS.writeFileSync(sandbox.errorLog, '{"problem":"earlier"}\n');
    NodeFS.writeFileSync(NodePath.join(sandbox.runnerDir, "notes.txt"), "left in the runner");
    const before = sandbox.tree();

    sandbox.teardown();

    const after = sandbox.tree();
    expect(Object.keys(after)).toEqual(
      Object.keys(before).filter((path) => !path.startsWith(".agentkit/hooks-runner")),
    );
    for (const path of [
      ".agentkit/hooks/mine.json",
      ".agentkit/state/errors.jsonl",
      ".agentkit/state/agy/conversation",
      "work/project/.agentkit/hooks/theirs.json",
    ]) {
      expect(after[path]).toBe(before[path]);
    }
    expect(commands(sandbox.readJson(sandbox.files.claude))).toEqual(commands(CLAUDE_SETTINGS));
    expect(commands(sandbox.readJson(sandbox.files.codexHooks))).toEqual(commands(CODEX_HOOKS));
    expect(sandbox.readJson(sandbox.files.agy)).toEqual(JSON.parse(AGY_HOOKS_TEXT));
  });

  it("keeps an entry of another program that stands in a group with ours", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const claude = sandbox.readJson(sandbox.files.claude);
    claude.hooks.Stop.at(-1).hooks.push(foreignHandler("/opt/guards/joined.py"));
    NodeFS.writeFileSync(sandbox.files.claude, json(claude));

    sandbox.teardown();

    expect(sandbox.readJson(sandbox.files.claude).hooks.Stop).toEqual([
      { hooks: [foreignHandler("/opt/guards/joined.py")] },
    ]);
  });

  it("replaces and removes entries that hold the runner path without quotes", () => {
    const sandbox = makeHome("agentkit home with spaces-");
    const start = sandbox.snapshot();
    const runner = sandbox.runner;
    const hookFiles = [sandbox.files.claude, sandbox.files.codexHooks, sandbox.files.agy];
    const takeQuotesOut = () => {
      const quoted = sandbox.readJson(sandbox.files.codexHooks).hooks;
      for (const file of hookFiles) {
        NodeFS.writeFileSync(file, sandbox.read(file).replaceAll(`'${runner}'`, runner));
      }
      const bare = sandbox.readJson(sandbox.files.codexHooks).hooks;
      let config = sandbox.read(sandbox.files.codexConfig);
      for (const nativeEvent of Object.keys(quoted)) {
        const [before, after] = [quoted[nativeEvent].at(-1), bare[nativeEvent].at(-1)];
        config = config.replace(
          codexTrustHash(nativeEvent, before, before.hooks[0]),
          codexTrustHash(nativeEvent, after, after.hooks[0]),
        );
      }
      NodeFS.writeFileSync(sandbox.files.codexConfig, config);
    };
    sandbox.setup();
    const setUp = sandbox.snapshot();
    takeQuotesOut();
    expect(sandbox.snapshot().join("")).not.toContain(`'${runner}'`);

    sandbox.setup();
    expect(sandbox.snapshot()).toEqual(setUp);

    takeQuotesOut();
    sandbox.teardown();
    expect(sandbox.snapshot()).toEqual(start);
  });

  it("leaves an empty file where SetupHooks made the file", () => {
    const sandbox = makeHome();
    for (const file of Object.values(sandbox.files)) NodeFS.rmSync(file);
    sandbox.setup();

    sandbox.teardown();

    expect(sandbox.snapshot()).toEqual(["{}\n", "{}\n", "", "{}\n"]);
  });

  it("keeps the trust of an entry that stood after ours", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const codex = sandbox.readJson(sandbox.files.codexHooks);
    codex.hooks.Stop.push({ hooks: [foreignHandler("/opt/guards/added_later.py")] });
    NodeFS.writeFileSync(sandbox.files.codexHooks, json(codex));
    NodeFS.appendFileSync(
      sandbox.files.codexConfig,
      `\n${sandbox.stateKey("stop:2:0")}\ntrusted_hash = "sha256:dddd"\nenabled = true\n`,
    );

    sandbox.teardown();

    expect(commands(sandbox.readJson(sandbox.files.codexHooks).hooks.Stop)).toEqual([
      "/opt/guards/short_reply.py",
      "/opt/guards/added_later.py",
    ]);
    const config = sandbox.read(sandbox.files.codexConfig);
    expect(config).toContain(`${sandbox.stateKey("stop:1:0")}\ntrusted_hash = "sha256:dddd"`);
    expect(config).not.toContain(sandbox.stateKey("stop:2:0"));
  });

  it("refuses a Codex config with trust in another form while its Codex entries are there", () => {
    const sandbox = makeHome();
    sandbox.setup();
    NodeFS.writeFileSync(sandbox.files.codexConfig, "[hooks]\nstate = {}\n");
    const setUp = sandbox.tree();

    expect(sandbox.teardown()).toEqual(refusal("it keeps hook trust outside"));
    expect(sandbox.tree()).toEqual(setUp);
  });
});
