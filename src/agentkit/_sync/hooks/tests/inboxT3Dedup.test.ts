import { describe, expect, it } from "vitest";

import { DrainInbox, PostInbox } from "../index.ts";
import {
  HOOKS_CLI as CLI,
  HOOKS_MODULE,
  encodeT3InboxTarget,
  inboxRoot,
  inboxWakeAt,
  sessionInboxDir,
  t3FolderName,
  useTempFolder,
} from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const SESSION = "3fc6e177-c836-45d4-9359-98a3275c3207";
const MAX_IDEMPOTENCY_KEY_BYTES = 4096;
const sessionDir = (home: string, sessionId = SESSION) => sessionInboxDir(home, sessionId);

describe("cli.ts inbox post (T3 targets and deduplication)", () => {
  const cli = (args: ReadonlyArray<string>, input = "") =>
    NodeChildProcess.spawnSync(process.execPath, [CLI, ...args], {
      input,
      encoding: "utf8",
      env: { PATH: process.env.PATH ?? "", HOME: tempFolder("agentkit-inbox-fakehome-") },
    });

  it("enforces disjoint sessionId vs opaque agentkit:t3:v1: namespaces and canonicalizes symlinked T3 base dirs", () => {
    const home = tempFolder("agentkit-inbox-t3-");
    const realBase = tempFolder("agentkit-t3-real-");
    const linkBase = NodePath.join(tempFolder("agentkit-t3-link-"), "t3-link");
    NodeFS.symlinkSync(realBase, linkBase);

    // Raw session ids forbid ':'; malformed tokens never downgrade to session ids.
    for (const bad of ["has:colon", "agentkit:t3:v1:not-valid!!!", "agentkit:t3:v1:"]) {
      expect(() => PostInbox(bad, "hi", home)).toThrow();
      expect(() => DrainInbox(bad, home)).toThrow();
    }
    // Missing t3BaseDir and unset T3CODE_BASE_DIR refuses instead of guessing ~/.t3.
    const prevBase = process.env.T3CODE_BASE_DIR;
    delete process.env.T3CODE_BASE_DIR;
    try {
      expect(() => PostInbox({ t3ThreadId: "th-1" }, "hi", home)).toThrow(/T3 base directory/);
    } finally {
      if (prevBase !== undefined) process.env.T3CODE_BASE_DIR = prevBase;
    }

    const tokenFromLink = encodeT3InboxTarget(linkBase, "th-1");

    const p1 = PostInbox({ t3ThreadId: "th-1", t3BaseDir: realBase }, "from real", home, {
      wakeAfterSeconds: 120,
    });
    const p2 = PostInbox(tokenFromLink, "from opaque link", home, { wakeAfterSeconds: 60 });
    expect(NodePath.dirname(p1)).toBe(NodePath.dirname(p2));
    expect(NodePath.basename(NodePath.dirname(p1))).toBe(t3FolderName(realBase, "th-1"));
    expect(inboxWakeAt(p1)).not.toBeNull();
    expect(inboxWakeAt(p2)).not.toBeNull();
    const targetJson = JSON.parse(
      NodeFS.readFileSync(NodePath.join(NodePath.dirname(p1), "target.json"), "utf8"),
    );
    expect(targetJson).toEqual({ kind: "t3", base_dir: realBase, thread_id: "th-1" });

    // Non-T3 session accepts --wake-after-seconds with wake=none (exit 0 compatibility).
    const sessPath = PostInbox(SESSION, "non-t3", home, { wakeAfterSeconds: 30 });
    expect(inboxWakeAt(sessPath)).toBeNull();

    // Permanent inbox.lock exists; zero .locks/ or .keys/ directories.
    expect(NodeFS.existsSync(NodePath.join(home, ".agentkit", "state", "inbox.lock"))).toBe(true);
    expect(NodeFS.existsSync(NodePath.join(inboxRoot(home), ".locks"))).toBe(false);
    expect(NodeFS.existsSync(NodePath.join(inboxRoot(home), ".keys"))).toBe(false);

    expect(DrainInbox({ inboxTarget: tokenFromLink }, home)).toEqual(["from real", "from opaque link"]);
    expect(NodeFS.existsSync(NodePath.dirname(p1))).toBe(false);
    expect(DrainInbox(SESSION, home)).toEqual(["non-t3"]);
  });

  it("deduplicates keyed posts (including >256B keys) across drain, enforces expires_at_ms, and unlinks finalPath if dedup commit fails", () => {
    const home = tempFolder("agentkit-inbox-dedup-");
    const longKey = "k".repeat(1024);
    const first = PostInbox(SESSION, "once", home, { idempotencyKey: longKey });
    const dup = PostInbox(SESSION, "once again", home, { idempotencyKey: longKey });
    expect(dup).toBe(first);
    expect(DrainInbox(SESSION, home)).toEqual(["once"]);
    expect(NodeFS.existsSync(sessionDir(home))).toBe(false);

    // Still deduplicated within 24h even after drain & folder removal!
    const afterDrain = PostInbox(SESSION, "retry after drain", home, { idempotencyKey: longKey });
    expect(afterDrain).toBe(first);
    expect(DrainInbox(SESSION, home)).toEqual([]);

    // Oversized key rejected.
    expect(() =>
      PostInbox(SESSION, "bad", home, { idempotencyKey: "x".repeat(MAX_IDEMPOTENCY_KEY_BYTES + 1) }),
    ).toThrow(/bytes/);

    // Expire the key in SQLite; next post with the same key posts fresh without waiting for maintenance.
    const { DatabaseSync } = process.getBuiltinModule("node:sqlite");
    const lockDb = new DatabaseSync(NodePath.join(home, ".agentkit", "state", "inbox.lock"));
    lockDb.exec("UPDATE dedup_keys SET expires_at_ms = 1");
    lockDb.close();

    const fresh = PostInbox(SESSION, "after expiry", home, { idempotencyKey: longKey });
    expect(fresh).not.toBe(first);
    expect(DrainInbox(SESSION, home)).toEqual(["after expiry"]);

    // Post-rename dedup commit: if dedup_keys insert/commit fails (simulating SQLITE_FULL),
    // finalPath is unlinked inside the same lock with no orphan file or row.
    const lockFile = NodePath.join(home, ".agentkit", "state", "inbox.lock");
    const triggerDb = new DatabaseSync(lockFile);
    triggerDb.exec(`
      CREATE TRIGGER fail_dedup_insert BEFORE INSERT ON dedup_keys
      BEGIN
        SELECT RAISE(ABORT, 'simulated SQLITE_FULL');
      END;
    `);
    triggerDb.close();
    try {
      expect(() => PostInbox(SESSION, "must roll back", home, { idempotencyKey: "k-full" })).toThrow(
        /simulated SQLITE_FULL/,
      );
      const remaining = NodeFS.existsSync(sessionDir(home))
        ? NodeFS.readdirSync(sessionDir(home)).filter((f) => f.endsWith(".msg"))
        : [];
      expect(remaining).toEqual([]);
      expect(DrainInbox(SESSION, home)).toEqual([]);
    } finally {
      const cleanupDb = new DatabaseSync(lockFile);
      cleanupDb.exec("DROP TRIGGER IF EXISTS fail_dedup_insert");
      cleanupDb.close();
    }
  });

  it("serializes concurrent multi-process keyed and unkeyed posts without SQLite locking deadlocks", async () => {
    const home = tempFolder("agentkit-inbox-concurrent-keyed-");
    const workers = 6;
    const script = (workerId: number) => `
      import * as hooks from ${JSON.stringify(HOOKS_MODULE)};
      const shared = hooks.PostInbox(${JSON.stringify(SESSION)}, "shared-${workerId}", ${JSON.stringify(home)}, {
        idempotencyKey: "shared-key",
        lockWaitMs: 15000,
      });
      const uniqueA = hooks.PostInbox(${JSON.stringify(SESSION)}, "unique-${workerId}-a", ${JSON.stringify(home)}, {
        idempotencyKey: "unique-key-${workerId}-a",
        lockWaitMs: 15000,
      });
      const unkeyed = hooks.PostInbox(${JSON.stringify(SESSION)}, "unkeyed-${workerId}", ${JSON.stringify(home)}, {
        lockWaitMs: 15000,
      });
      process.stdout.write(JSON.stringify({ shared, uniqueA, unkeyed }));
    `;
    const runWorker = (workerId: number) =>
      new Promise<{ status: number | null; stdout: string; stderr: string }>((resolve) => {
        const child = NodeChildProcess.spawn(
          process.execPath,
          ["--input-type=module", "-e", script(workerId)],
          { stdio: ["ignore", "pipe", "pipe"] },
        );
        let stdout = "";
        let stderr = "";
        child.stdout.on("data", (d: Buffer) => {
          stdout += d.toString("utf8");
        });
        child.stderr.on("data", (d: Buffer) => {
          stderr += d.toString("utf8");
        });
        child.on("close", (status) => resolve({ status, stdout, stderr }));
      });

    const results = await Promise.all(Array.from({ length: workers }, (_, i) => runWorker(i)));
    for (const r of results) {
      expect(r.stderr).toBe("");
      expect(r.status).toBe(0);
    }
    const parsed = results.map((r) => JSON.parse(r.stdout) as { shared: string; uniqueA: string; unkeyed: string });
    // Every worker observed the exact same deduped path for shared-key.
    expect(new Set(parsed.map((p) => p.shared)).size).toBe(1);
    const drained = DrainInbox(SESSION, home);
    // 1 shared + workers unique + workers unkeyed.
    expect(drained).toHaveLength(1 + workers * 2);
  });

  it("supports CLI --t3-thread, --t3-base-dir, --target, --wake-after-seconds, and --key", () => {
    const home = tempFolder("agentkit-inbox-cli-t3-");
    const t3Base = tempFolder("agentkit-cli-t3base-");
    const first = cli([
      "--home",
      home,
      "inbox",
      "post",
      "--t3-thread",
      "th-cli-1",
      "--t3-base-dir",
      t3Base,
      "--wake-after-seconds",
      "45",
      "--key",
      "k-cli-1",
      "--json",
      "hello t3",
    ]);
    expect(first.status).toBe(0);
    const parsed1 = JSON.parse(first.stdout);
    expect(parsed1.wakeAt).not.toBeNull();
    expect(NodeFS.existsSync(parsed1.path)).toBe(true);

    const token = encodeT3InboxTarget(t3Base, "th-cli-1");
    const dup = cli([
      "--home",
      home,
      "inbox",
      "post",
      "--target",
      token,
      "--key",
      "k-cli-1",
      "--json",
      "dup text",
    ]);
    expect(dup.status).toBe(0);
    expect(JSON.parse(dup.stdout).path).toBe(parsed1.path);
    expect(DrainInbox({ t3ThreadId: "th-cli-1", t3BaseDir: t3Base }, home)).toEqual(["hello t3"]);
  });

  it("handles undefined inboxTarget property and trims whitespace-padded t3BaseDir before byte cap", () => {
    const home = tempFolder("agentkit-inbox-t3-edge-");
    const t3Base = tempFolder("agentkit-t3-edge-base-");

    const targetWithUndef = {
      inboxTarget: undefined,
      t3ThreadId: "th-undef",
      t3BaseDir: t3Base,
    } as unknown as Parameters<typeof PostInbox>[0];
    const p1 = PostInbox(targetWithUndef, "undef inboxTarget ok", home);
    expect(NodeFS.existsSync(p1)).toBe(true);
    expect(DrainInbox(targetWithUndef, home)).toEqual(["undef inboxTarget ok"]);

    const paddedBase = `${" ".repeat(2050)}${t3Base}${" ".repeat(2050)}`;
    expect(Buffer.byteLength(paddedBase, "utf8")).toBeGreaterThan(4096);
    const p2 = PostInbox({ t3ThreadId: "th-padded", t3BaseDir: paddedBase }, "padded base ok", home);
    expect(NodeFS.existsSync(p2)).toBe(true);
    expect(DrainInbox({ t3ThreadId: "th-padded", t3BaseDir: t3Base }, home)).toEqual(["padded base ok"]);

    expect(() =>
      PostInbox({ t3ThreadId: "th-too-long", t3BaseDir: `/${"a".repeat(4097)}` }, "too long", home),
    ).toThrow(/4096 bytes/);
  });
});
