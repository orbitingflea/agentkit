import { describe, expect, it } from "vitest";

import { resolveRunnerBinary } from "../bridge.ts";
import { SetupHooks } from "../index.ts";
import { postInbox, takeUnread } from "./inbox.ts";
import {
  HOOKS_CLI as CLI,
  inboxDeadline,
  postedMs,
  recorded,
  sessionInboxDir,
  stamp,
  useTempFolder,
} from "./kit.ts";
import { runHooks } from "./runner.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const SESSION = "3fc6e177-c836-45d4-9359-98a3275c3207";
const MAX_INBOX_TEXT_BYTES = 64 * 1024;
const sessionDir = (home: string, sessionId = SESSION) => sessionInboxDir(home, sessionId);

describe("cli.ts inbox post", () => {
  const cli = (args: ReadonlyArray<string>, input = "") =>
    NodeChildProcess.spawnSync(process.execPath, [CLI, ...args], {
      input,
      encoding: "utf8",
      env: { PATH: process.env.PATH ?? "", HOME: tempFolder("agentkit-inbox-fakehome-") },
    });

  it("posts the text given, or stdin for - or no text, and prints the message's path", () => {
    const home = tempFolder("agentkit-inbox-");
    const posts = [
      cli(["--home", home, "inbox", "post", SESSION, "from argument"]),
      cli(["--home", home, "inbox", "post", SESSION, "-"], "from stdin\n"),
      cli(["--home", home, "inbox", "post", SESSION], "no text word"),
      cli(["--home", home, "inbox", "post", SESSION, "--home"]),
      cli(["--home", home, "inbox", "post", "--", SESSION, "--json"]),
    ];

    for (const post of posts) {
      expect(post.status).toBe(0);
      expect(post.stdout).toMatch(new RegExp(`^${sessionDir(home)}/\\d{15}-\\d{6}-[0-9a-f]{12}-\\d{15}-none\\.msg\\n$`));
    }
    expect(takeUnread(SESSION, home)).toEqual(["from argument", "from stdin\n", "no text word", "--home", "--json"]);
  });

  it("takes the deadline before the session id and prints it with --json", () => {
    const home = tempFolder("agentkit-inbox-");
    const post = (...flags: ReadonlyArray<string>) => {
      const run = cli(["--home", home, "inbox", "post", ...flags, SESSION, "text"]);
      expect(run.status).toBe(0);
      const answer: { path: string; deadlineAt: string | null } = JSON.parse(run.stdout);
      expect(NodeFS.existsSync(answer.path)).toBe(true);
      return { ...answer, deadlineMs: inboxDeadline(answer.path), postedMs: postedMs(answer.path) };
    };

    const byDefault = post("--json");
    expect(Date.parse(byDefault.deadlineAt ?? "")).toBe(byDefault.deadlineMs);
    expect((byDefault.deadlineMs ?? 0) - byDefault.postedMs).toBe(60_000);
    const soon = post("--deadline-seconds", "2.5", "--json");
    expect((soon.deadlineMs ?? 0) - soon.postedMs).toBe(2500);
    expect(post("--json", "--deadline-at", "2030-03-17T17:46:40.250Z").deadlineAt).toBe("2030-03-17T17:46:40.250Z");
    expect(post("--no-deadline", "--json")).toMatchObject({ deadlineAt: null, deadlineMs: null });
    expect(takeUnread(SESSION, home)).toHaveLength(4);
  });

  it.each([
    [["inbox"]],
    [["inbox", "post"]],
    [["inbox", "read", SESSION]],
    [["inbox", "post", SESSION, "one", "two"]],
    [["inbox", "post", "--deadline-seconds", "soon", SESSION, "text"]],
    [["inbox", "post", "--deadline-seconds"]],
    [["inbox", "post", "--deadline-at", "tomorrow", SESSION, "text"]],
    [["inbox", "post", "--no-deadline", "--deadline-seconds", "5", SESSION, "text"]],
    [["inbox", "post", "--later", SESSION, "text"]],
  ])("refuses %j", (args) => {
    const run = cli(args);
    expect(run.status).toBe(1);
    expect(run.stdout).toContain("Usage: ");
  });

  it("refuses an empty message, a deadline before 1970, and a message over the limit without reading all of it", () => {
    const home = tempFolder("agentkit-inbox-");
    expect(cli(["--home", home, "inbox", "post", SESSION], "")).toMatchObject({
      status: 1,
      stdout: "error: the message is empty\n",
    });
    expect(cli(["--home", home, "inbox", "post", "--deadline-seconds", "-1", SESSION, "text"])).toMatchObject({
      status: 1,
      stdout: "error: the deadline is not a time\n",
    });
    const endless = NodeChildProcess.spawnSync(
      "/bin/sh",
      ["-c", `yes | "$1" "$2" --home "$3" inbox post "$4"`, "sh", process.execPath, CLI, home, SESSION],
      { encoding: "utf8", timeout: 20_000 },
    );
    expect(endless.stdout).toBe(`error: the message is over ${MAX_INBOX_TEXT_BYTES} bytes\n`);
    expect(NodeFS.existsSync(sessionDir(home))).toBe(false);
  });

  it("works from the installed runner, which hands the message to the next hook call", () => {
    const home = tempFolder("agentkit-inbox-");
    NodeFS.mkdirSync(NodePath.join(home, ".claude"));
    expect(SetupHooks(home)).toMatchObject({ wiredAgents: new Set(["claude"]) });
    const runnerDir = NodePath.join(home, ".agentkit", "hooks-runner");
    const nativeRunner = NodePath.join(runnerDir, "agentkit-hooks-runner");
    expect(NodeFS.readdirSync(runnerDir)).toEqual(["agentkit-hooks-runner"]);
    const env = { PATH: process.env.PATH ?? "", HOME: home };
    const runNative = (args: ReadonlyArray<string>, input = "") =>
      NodeChildProcess.spawnSync(nativeRunner, [...args], { input, encoding: "utf8", env });

    expect(runNative(["inbox", "post", SESSION, "from the runner"]).stdout).toMatch(/\.msg\n$/);
    const payload = { ...recorded.claude.userPromptSubmit, session_id: SESSION, cwd: home };
    const answer = JSON.parse(runNative(["run", "claude", "UserPromptSubmit"], JSON.stringify(payload)).stdout);
    expect(answer.hookSpecificOutput.hookEventName).toBe("UserPromptSubmit");
    expect(answer.hookSpecificOutput.additionalContext).toMatch(/^\[inbox:[0-9a-f]{12}\]\nfrom the runner$/);
    expect(NodeFS.existsSync(sessionDir(home))).toBe(false);
  });

  it("stores one message per key and loses none when several processes post at once", async () => {
    const home = tempFolder("agentkit-inbox-");
    const post = (key: string) =>
      new Promise<string>((resolve, reject) => {
        const args = ["--home", home, "inbox", "post", "--key", key, "--", SESSION, key];
        NodeChildProcess.execFile(resolveRunnerBinary(), args, (cause, stdout) =>
          cause === null ? resolve(stdout.trimEnd()) : reject(cause),
        );
      });
    const own = ["own-0", "own-1", "own-2"];

    const shared = await Promise.all(
      own.map(async (key) => {
        const path = await post("shared");
        await post(key);
        return path;
      }),
    );

    expect(new Set(shared).size).toBe(1);
    expect([...takeUnread(SESSION, home)].sort()).toEqual([...own, "shared"]);
  }, 20_000);

  it("sweeps expired delivered and stale files across ended sessions on SessionStart", async () => {
    const home = tempFolder("agentkit-inbox-");
    const endedSession = "ended-session-id";
    const activeSession = "active-session-id";
    const endedDir = sessionDir(home, endedSession);
    NodeFS.mkdirSync(endedDir, { recursive: true, mode: 0o700 });
    const oldMs = stamp(Date.now() - 25 * 60 * 60 * 1000);
    const oldDelivered = NodePath.join(endedDir, `delivered-${oldMs}-000000000000001-000001-aaaaaaaaaaaa.txt`);
    const oldPosting = NodePath.join(endedDir, ".posting.x.msg.1");
    NodeFS.writeFileSync(oldDelivered, "old delivered", { mode: 0o600 });
    NodeFS.writeFileSync(oldPosting, "half a post", { mode: 0o600 });
    const longAgo = new Date(Date.now() - 3600_000);
    NodeFS.utimesSync(oldPosting, longAgo, longAgo);

    const activeDir = sessionDir(home, activeSession);
    NodeFS.mkdirSync(activeDir, { recursive: true, mode: 0o700 });
    const freshDelivered = NodePath.join(
      activeDir,
      `delivered-${stamp(Date.now())}-000000000000001-000001-cccccccccccc.txt`,
    );
    NodeFS.writeFileSync(freshDelivered, "recent delivered", { mode: 0o600 });
    const unread = postInbox(activeSession, "still unread", home);

    const payload = JSON.stringify({ ...recorded.claude.sessionStart, session_id: "new-session", cwd: home });
    await runHooks("claude", "SessionStart", payload, home);

    expect(NodeFS.existsSync(endedDir)).toBe(false);
    expect(NodeFS.existsSync(freshDelivered)).toBe(true);
    expect(NodeFS.existsSync(unread)).toBe(true);
  });
});
