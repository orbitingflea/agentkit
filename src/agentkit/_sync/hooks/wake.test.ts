import { afterAll, describe, expect, it } from "vitest";

import { SetupHooks } from "./index.ts";
import { postInbox } from "./tests/inbox.ts";
import { canonicalizeBaseDir } from "./tests/kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolders: Array<string> = [];

const tempFolder = (prefix: string): string => {
  const folder = NodeFS.realpathSync(NodeFS.mkdtempSync(`/tmp/${prefix}`));
  tempFolders.push(folder);
  return folder;
};

const encodeT3InboxTarget = (baseDir: string, threadId: string): string =>
  `agentkit:t3:v1:${Buffer.from(
    JSON.stringify({ b: canonicalizeBaseDir(baseDir.trim()), t: threadId.trim() }),
    "utf8",
  ).toString("base64url")}`;

afterAll(() => {
  for (const folder of tempFolders.splice(0)) NodeFS.rmSync(folder, { recursive: true, force: true });
});

describe("inbox wake-scan end-to-end via installed hooks-runner", () => {
  it("opens zero SQLite files on empty and future-only ticks", () => {
    const emptyHome = tempFolder("agentkit-wake-empty-");
    NodeFS.mkdirSync(NodePath.join(emptyHome, ".claude"));
    expect(SetupHooks(emptyHome)).toMatchObject({ wiredAgents: new Set(["claude"]) });
    const bin = NodePath.join(emptyHome, ".agentkit", "hooks-runner", "agentkit-hooks-runner");

    const emptyRun = NodeChildProcess.spawnSync(bin, ["inbox", "wake-scan", "--json"], {
      encoding: "utf8",
      env: { ...process.env, HOME: emptyHome },
    });
    expect(emptyRun.status).toBe(0);
    expect(JSON.parse(emptyRun.stdout)).toMatchObject({
      scanned: 0,
      wakesDispatched: 0,
      skippedOverlap: false,
      maintenanceRan: false,
    });
    expect(NodeFS.existsSync(NodePath.join(emptyHome, ".agentkit", "state", "wake-scan.lock"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(emptyHome, ".agentkit", "state", "inbox.lock"))).toBe(false);

    // Future-only message with fresh maintenance marker skips wake-scan.lock.
    const futureHome = tempFolder("agentkit-wake-future-");
    const t3Base = tempFolder("agentkit-wake-base-");
    NodeFS.mkdirSync(NodePath.join(futureHome, ".claude"));
    expect(SetupHooks(futureHome)).toMatchObject({ wiredAgents: new Set(["claude"]) });
    postInbox({ t3ThreadId: "th-future", t3BaseDir: t3Base }, "later", futureHome, "--wake-after-seconds=3600");
    NodeFS.writeFileSync(NodePath.join(futureHome, ".agentkit", "state", "wake-maintenance"), "", {
      mode: 0o600,
    });

    const futureBin = NodePath.join(futureHome, ".agentkit", "hooks-runner", "agentkit-hooks-runner");
    const futureRun = NodeChildProcess.spawnSync(futureBin, ["inbox", "wake-scan", "--json"], {
      encoding: "utf8",
      env: { ...process.env, HOME: futureHome },
    });
    expect(futureRun.status).toBe(0);
    expect(JSON.parse(futureRun.stdout)).toMatchObject({
      scanned: 1,
      wakesDispatched: 0,
      maintenanceRan: false,
    });
    expect(NodeFS.existsSync(NodePath.join(futureHome, ".agentkit", "state", "wake-scan.lock"))).toBe(false);
  });

  it("skips overlapping scan via wake-scan.lock and works end-to-end through installed binary", async () => {
    const home = tempFolder("agentkit-wake-e2e-");
    const t3Base = tempFolder("agentkit-wake-e2ebase-");
    NodeFS.mkdirSync(NodePath.join(home, ".claude"));
    expect(SetupHooks(home)).toMatchObject({ wiredAgents: new Set(["claude"]) });

    const token = encodeT3InboxTarget(t3Base, "th-e2e");
    postInbox(token, "wake me", home, "--wake-after-seconds=0");

    const nativeBin = NodePath.join(home, ".agentkit", "hooks-runner", "agentkit-hooks-runner");

    // Overlap check: hold wake-scan.lock in a child process via node:sqlite.
    const lockPath = NodePath.join(home, ".agentkit", "state", "wake-scan.lock");
    NodeFS.mkdirSync(NodePath.dirname(lockPath), { recursive: true, mode: 0o700 });
    const holder = NodeChildProcess.spawn(
      process.execPath,
      [
        "--input-type=module",
        "-e",
        `const { DatabaseSync } = process.getBuiltinModule("node:sqlite");
const db = new DatabaseSync(${JSON.stringify(lockPath)});
db.exec("BEGIN IMMEDIATE");
process.stdout.write("locked\\n");
setInterval(() => {}, 1000);`,
      ],
      { stdio: ["ignore", "pipe", "ignore"] },
    );
    try {
      await new Promise<void>((resolve, reject) => {
        holder.stdout.once("data", (buf: Buffer) =>
          buf.toString().includes("locked") ? resolve() : reject(new Error(buf.toString())),
        );
        holder.once("error", reject);
      });
      const overlapped = NodeChildProcess.spawnSync(nativeBin, ["inbox", "wake-scan", "--json"], {
        encoding: "utf8",
        env: { ...process.env, HOME: home },
      });
      expect(overlapped.status).toBe(0);
      expect(JSON.parse(overlapped.stdout).skippedOverlap).toBe(true);
    } finally {
      holder.kill("SIGKILL");
      await new Promise((resolve) => holder.once("close", resolve));
    }

    // End-to-end through installed native binary with stub `t3` and unrelated HOME.
    const binDir = tempFolder("agentkit-wake-bin-");
    NodeFS.writeFileSync(
      NodePath.join(binDir, "t3"),
      `#!${process.execPath}
process.stdout.write(JSON.stringify({
  threadId: "th-e2e",
  messageId: "m-e2e",
  runId: "r-e2e",
  status: "starting",
  delivery: "started",
}));
`,
      { mode: 0o755 },
    );
    const run = NodeChildProcess.spawnSync(nativeBin, ["inbox", "wake-scan", "--json"], {
      encoding: "utf8",
      env: { ...process.env, PATH: `${binDir}:${process.env.PATH ?? ""}`, HOME: "/nonexistent" },
    });
    expect(run.status).toBe(0);
    expect(JSON.parse(run.stdout)).toMatchObject({
      scanned: 1,
      wakesDispatched: 1,
      resumed: 1,
      skippedOverlap: false,
    });
  });
});
