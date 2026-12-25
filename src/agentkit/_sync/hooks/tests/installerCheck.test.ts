import { afterEach, describe, expect, it, vi } from "vitest";

import { inspectHooks } from "../inspect.ts";
import {
  foreignHandler,
  inHooksChildProcess as inChildProcess,
  json,
  makeInstallerHome,
  recorded,
  takeCodexContextLimitOut,
  useTempFolder,
} from "./kit.ts";
import { runHooks } from "./runner.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const makeHome = (prefix?: string) => makeInstallerHome(tempFolder, prefix);

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("CheckHooks", () => {
  it("lists what is not set up, and nothing after SetupHooks", () => {
    const sandbox = makeHome();

    expect(sandbox.check()).toEqual({
      problems: [
        `not set up: ${sandbox.runner} (write the hook runner binary)`,
        `not set up: ${sandbox.files.claude} (add the Claude hook entries)`,
        `not set up: ${sandbox.files.codexHooks} (add the Codex hook entries)`,
        `not set up: ${sandbox.files.codexConfig} (trust the Codex hook entries)`,
        `not set up: ${sandbox.files.agy} (add the Antigravity hook entries)`,
      ],
      recentFailures: [],
    });
    sandbox.setup();

    expect(sandbox.check()).toEqual({ problems: [], recentFailures: [] });
  });

  it("lists Codex entries that set no context limit, whose trust no longer fits", () => {
    const sandbox = makeHome();
    sandbox.setup();
    takeCodexContextLimitOut(sandbox);

    expect(sandbox.check().problems).toEqual([
      `not set up: ${sandbox.files.codexHooks} (add the Codex hook entries)`,
      `not set up: ${sandbox.files.codexConfig} (trust the Codex hook entries)`,
    ]);
  });

  it("lists a config file that SetupHooks would refuse", () => {
    const sandbox = makeHome();
    sandbox.setup();
    NodeFS.writeFileSync(sandbox.files.agy, "{ not json");

    expect(sandbox.check().problems).toEqual([expect.stringContaining(`${sandbox.files.agy}: `)]);
  });

  it("lists a home folder where no agent has a config folder", () => {
    const sandbox = makeHome();
    for (const folder of [".claude", ".codex", ".gemini"]) {
      NodeFS.rmSync(NodePath.join(sandbox.home, folder), { recursive: true });
    }
    sandbox.setup();

    expect(sandbox.check().problems).toEqual([
      `none of .claude, .codex and .gemini exists under ${sandbox.home}, so no agent runs the hooks`,
    ]);
  });

  it("does not list an agent without a config folder while another agent has one", () => {
    const sandbox = makeHome();
    NodeFS.rmSync(NodePath.join(sandbox.home, ".gemini"), { recursive: true });
    sandbox.setup();

    expect(sandbox.check().problems).toEqual([]);
  });

  it("reports no problem when node is absent from PATH because the wired runner is native", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const emptyBin = NodePath.join(sandbox.home, "empty-bin");
    NodeFS.mkdirSync(emptyBin);
    vi.stubEnv("PATH", emptyBin);

    expect(sandbox.check().problems).toEqual([]);
  });

  it("lists the rule files and programs that cannot run, of the user and the project", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const project = NodePath.join(sandbox.home, "work", "a project");
    const projectHooks = NodePath.join(project, ".agentkit", "hooks");
    const inside = NodePath.join(project, "src");
    NodeFS.mkdirSync(inside, { recursive: true });
    const script = (path: string, mode: number) => {
      NodeFS.mkdirSync(NodePath.dirname(path), { recursive: true });
      NodeFS.writeFileSync(path, "#!/bin/sh\n", { mode });
    };
    script(NodePath.join(sandbox.hooksDir, "ready.sh"), 0o755);
    script(NodePath.join(sandbox.hooksDir, "no_mode.sh"), 0o644);
    script(NodePath.join(projectHooks, "checks", "ready.sh"), 0o755);
    sandbox.rule("bad", { events: ["Sometimes"], command: ["x"] });
    sandbox.rule("broken", "{");
    sandbox.rule("absent", { events: ["Stop"], command: ["house_rules.sh"] });
    sandbox.rule("absolute", { events: ["Stop"], command: ["/opt/guards/size.py", "--max", "20"] });
    sandbox.rule("below", { events: ["Stop"], command: ["scripts/house_rules.sh"] });
    sandbox.rule("no_mode", { events: ["Stop"], command: ["no_mode.sh"] });
    sandbox.rule("onPath", { events: ["Stop"], command: ["sh"] });
    sandbox.rule("ready", { events: ["Stop"], command: ["./ready.sh"] });
    sandbox.rule("outer", "{", NodePath.join(sandbox.home, "work", ".agentkit", "hooks"));
    sandbox.rule("bad", { events: ["Stop"], command: ["x"], tools: ["shell"] }, projectHooks);
    sandbox.rule("absent", { events: ["Stop"], command: ["project_rules.sh"] }, projectHooks);
    sandbox.rule("ready", { events: ["Stop"], command: ["checks/ready.sh"] }, projectHooks);
    const user = sandbox.hooksDir;
    const invalid = [
      `${user}/bad.json: "events" has the unknown value "Sometimes"`,
      expect.stringContaining(`${user}/broken.json: `),
    ];
    const cannotStart = [
      `${user}/absent.json: house_rules.sh is not in the hooks folder and not on PATH`,
      `${user}/absolute.json: /opt/guards/size.py is missing or not executable`,
      `${user}/below.json: ${user}/scripts/house_rules.sh is missing or not executable`,
      `${user}/no_mode.json: ${user}/no_mode.sh is missing or not executable`,
    ];

    expect(sandbox.check().problems).toEqual([...invalid, ...cannotStart]);
    expect(sandbox.check(inside).problems).toEqual([
      ...invalid,
      `${projectHooks}/bad.json: unknown key "tools"`,
      ...cannotStart,
      `${projectHooks}/absent.json: project_rules.sh is not in the hooks folder and not on PATH`,
    ]);
  });

  it("accepts the hook programs inside the runner", () => {
    vi.stubEnv("PATH", "/nonexistent");
    const sandbox = makeHome();
    sandbox.setup();
    const inspected = inspectHooks(sandbox.home);
    const programs = inspected.ok ? (inspected.report.builtInPrograms ?? []) : [];
    programs.forEach((program, i) => sandbox.rule(`part${i}`, { events: ["Stop"], command: [program] }));

    expect(programs).toHaveLength(2);
    expect(sandbox.check().problems).toEqual([]);
  });

  it("does not list a hook script that an agent's own hook file also names", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const script = NodePath.join(sandbox.home, "guard.sh");
    NodeFS.writeFileSync(script, "#!/bin/sh\n", { mode: 0o755 });
    const claude = sandbox.readJson(sandbox.files.claude);
    claude.hooks.PreToolUse.unshift({ hooks: [foreignHandler(script)] });
    NodeFS.writeFileSync(sandbox.files.claude, json(claude));
    sandbox.rule("guard", { events: ["PreTool"], command: [script] });

    expect(sandbox.check().problems).toEqual([]);
  });

  it("reads the config folders under homeFolder, whatever the agents' own variables name", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const elsewhere = NodePath.join(sandbox.home, "elsewhere");
    vi.stubEnv("CLAUDE_CONFIG_DIR", elsewhere);
    vi.stubEnv("CODEX_HOME", elsewhere);

    expect(sandbox.check().problems).toEqual([]);
  });

  it("gives a failed hook run as a recent failure", async () => {
    const sandbox = makeHome();
    sandbox.setup();
    sandbox.rule("crash", { events: ["Stop"], command: ["/bin/sh", "-c", "exit 3"] });

    await runHooks(
      "claude",
      "Stop",
      JSON.stringify({ ...recorded.claude.stop, cwd: sandbox.home }),
      sandbox.home,
    );

    const { problems, recentFailures } = sandbox.check();
    expect(problems).toEqual([]);
    expect(recentFailures.map((line) => JSON.parse(line))).toMatchObject([
      { hook: "crash", event: "Stop", agent: "claude", problem: "exit code 3: " },
    ]);
  });

  it("gives the newest five failed runs, oldest first, and not as problems", () => {
    const sandbox = makeHome();
    sandbox.setup();
    NodeFS.mkdirSync(NodePath.dirname(sandbox.errorLog), { recursive: true });
    const lines = [1, 2, 3, 4, 5, 6, 7].map((n) => `{"hook":"guard","problem":"failure ${n}"}`);
    NodeFS.writeFileSync(sandbox.errorLog, `${lines.slice(0, 3).join("\n")}\n\n`);

    expect(sandbox.check()).toEqual({ problems: [], recentFailures: lines.slice(0, 3) });

    NodeFS.appendFileSync(sandbox.errorLog, `${lines.slice(3).join("\n")}\n`);
    expect(sandbox.check()).toEqual({ problems: [], recentFailures: lines.slice(2) });
  });

  it("reads no failure log through a link in the state folder", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const outside = tempFolder("agentkit-outside-");
    NodeFS.writeFileSync(
      NodePath.join(outside, "errors.jsonl"),
      '{"hook":"elsewhere","problem":"not this user\'s log"}\n',
    );
    const state = NodePath.dirname(sandbox.errorLog);
    NodeFS.symlinkSync(outside, state);

    expect(sandbox.check()).toEqual({ problems: [], recentFailures: [] });
  });

  it("returns and leaves a FIFO that stands where the failure log goes", () => {
    const sandbox = makeHome();
    sandbox.setup();
    NodeFS.mkdirSync(NodePath.dirname(sandbox.errorLog));
    NodeChildProcess.execFileSync("mkfifo", [sandbox.errorLog]);

    const run = inChildProcess(
      `process.stdout.write(JSON.stringify(hooks.CheckHooks(${JSON.stringify(sandbox.home)}, ${JSON.stringify(sandbox.home)})));`,
    );

    expect(run.status, "CheckHooks returns within 10 s").toBe(0);
    expect(JSON.parse(run.stdout)).toEqual({ problems: [], recentFailures: [] });
    expect(NodeFS.lstatSync(sandbox.errorLog).isFIFO(), "the FIFO stays").toBe(true);
  });

  it("keeps the mode of a state folder and failure log that others can read", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const state = NodePath.dirname(sandbox.errorLog);
    NodeFS.mkdirSync(state);
    NodeFS.chmodSync(state, 0o775);
    NodeFS.writeFileSync(sandbox.errorLog, '{"hook":"guard","problem":"failure"}\n');
    NodeFS.chmodSync(sandbox.errorLog, 0o664);

    expect(sandbox.check()).toEqual({
      problems: [],
      recentFailures: ['{"hook":"guard","problem":"failure"}'],
    });
    expect([state, sandbox.errorLog].map((path) => NodeFS.statSync(path).mode & 0o777)).toEqual([
      0o775, 0o664,
    ]);
  });

  it("changes nothing, whatever it finds", () => {
    const sandbox = makeHome();
    const project = NodePath.join(sandbox.home, "work");
    sandbox.rule("bad", { events: ["Sometimes"], command: ["x"] });
    sandbox.rule("absent", { events: ["Stop"], command: ["x.sh"] }, `${project}/.agentkit/hooks`);
    const notSetUp = sandbox.tree();

    expect(sandbox.check(project).problems).not.toEqual([]);
    expect(sandbox.tree()).toEqual(notSetUp);

    sandbox.setup();
    NodeFS.chmodSync(sandbox.runner, 0o644);
    NodeFS.writeFileSync(sandbox.files.codexConfig, "[hooks]\nstate = {}\n");
    const setUp = sandbox.tree();

    expect(sandbox.check(project).problems).not.toEqual([]);
    expect(sandbox.tree()).toEqual(setUp);
  });

  it("lists the problem of each rule, also when two of them read the same line", () => {
    const sandbox = makeHome();
    sandbox.setup();
    sandbox.rule("a", { events: ["Stop"], command: [".json: example-inexistent"] });
    sandbox.rule("a.json: ", { events: ["Stop"], command: ["example-inexistent"] });
    const line = `${sandbox.hooksDir}/a.json: .json: example-inexistent is not in the hooks folder and not on PATH`;

    expect(sandbox.check().problems).toEqual([line, line]);
  });
});
