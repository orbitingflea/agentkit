import { describe, expect, it } from "vitest";

import { DrainInbox, PostInbox } from "../index.ts";
import { MAX_SESSION_ID_BYTES } from "../shapes.ts";
import {
  HOOKS_MODULE,
  MESSAGE_NAME_RE as MESSAGE_NAME,
  fileMode as mode,
  inHooksChildProcess as inChild,
  inboxDeadline,
  inboxRoot,
  postedMs,
  sessionInboxDir,
  stamp,
  useTempFolder,
} from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();
const SESSION = "3fc6e177-c836-45d4-9359-98a3275c3207";
const MAX_INBOX_TEXT_BYTES = 64 * 1024;
const MAX_INBOX_SESSION_ID_BYTES = MAX_SESSION_ID_BYTES;
const sessionDir = (home: string, sessionId = SESSION) => sessionInboxDir(home, sessionId);
const entries = (home: string) => NodeFS.readdirSync(sessionDir(home)).sort();

describe("PostInbox and DrainInbox", () => {
  it("keep messages private and hand them out once, oldest first", () => {
    const home = tempFolder("agentkit-inbox-");
    const first = PostInbox(SESSION, "first", home);
    const second = PostInbox(SESSION, "second", home);

    expect(NodePath.dirname(first)).toBe(sessionDir(home));
    expect(NodePath.basename(first)).toMatch(MESSAGE_NAME);
    expect(mode(first)).toBe(0o600);
    expect(mode(second)).toBe(0o600);
    expect(mode(sessionDir(home))).toBe(0o700);
    expect(mode(inboxRoot(home))).toBe(0o700);
    expect(DrainInbox(SESSION, home)).toEqual(["first", "second"]);
    expect(DrainInbox(SESSION, home)).toEqual([]);
    expect(NodeFS.existsSync(sessionDir(home))).toBe(false);
    expect(DrainInbox("other session", home)).toEqual([]);
  });

  it("keep every session id inside its own inbox folder and refuse ids that cannot name one", () => {
    const home = tempFolder("agentkit-inbox-");
    const sneaky = "../../../etc/passwd";
    expect(NodePath.dirname(PostInbox(sneaky, "hi", home))).toBe(sessionDir(home, sneaky));
    expect(DrainInbox(sneaky, home)).toEqual(["hi"]);

    for (const bad of ["", "   ", "\ud800x", "a\0b", "é".repeat(MAX_INBOX_SESSION_ID_BYTES / 2 + 1)]) {
      expect(() => PostInbox(bad, "hi", home)).toThrow();
      expect(() => DrainInbox(bad, home)).toThrow();
    }
    expect(() => PostInbox("é".repeat(MAX_INBOX_SESSION_ID_BYTES / 2), "hi", home)).not.toThrow();
    expect(() => PostInbox(SESSION, " \n ", home)).toThrow("empty");
    expect(() => PostInbox(SESSION, "é".repeat(MAX_INBOX_TEXT_BYTES / 2 + 1), home)).toThrow("bytes");
    expect(DrainInbox(SESSION, home)).toEqual([]);
  });

  it("preserves NUL bytes, leading dashes, and oversized text EPIPE errors across the TS->Rust bridge", () => {
    const home = tempFolder("agentkit-inbox-bridge-");
    PostInbox("--dash-session", "with\0nul", home);
    PostInbox("--dash-session", "-", home);
    PostInbox("--dash-session", "--flag", home);
    expect(DrainInbox("--dash-session", home)).toEqual(["with\0nul", "-", "--flag"]);

    // Very large message (>64 KiB) can trigger EPIPE on stdin write; bridge must still report domain size error.
    expect(() => PostInbox(SESSION, "x".repeat(512 * 1024), home)).toThrow(/65536 bytes/);

    // Lone surrogates and NUL in idempotencyKey and T3 fields throw domain errors.
    expect(() => PostInbox(SESSION, "hi", home, { idempotencyKey: "bad\uD800key" })).toThrow(
      "not well-formed Unicode",
    );
    expect(() => PostInbox(SESSION, "hi", home, { idempotencyKey: "bad\0key" })).toThrow("NUL byte");
    expect(() => PostInbox(SESSION, "hi", home, { idempotencyKey: "" })).toThrow("empty");
    expect(() => PostInbox({ t3ThreadId: "th\uD800", t3BaseDir: "/tmp" }, "hi", home)).toThrow(
      "not well-formed Unicode",
    );
    expect(() => PostInbox({ t3ThreadId: "th", t3BaseDir: "/tmp/\0bad" }, "hi", home)).toThrow("NUL byte");

    // Padded opaque token (>150 KiB JSON whitespace) is compactly re-encoded so argv never hits E2BIG.
    const t3Base = tempFolder("agentkit-inbox-padded-t3-");
    const paddedJson = `${" ".repeat(150_000)}${JSON.stringify({ b: t3Base, t: "th-pad" })}${" ".repeat(50_000)}`;
    const paddedToken = `agentkit:t3:v1:${Buffer.from(paddedJson, "utf8").toString("base64url")}`;
    PostInbox({ inboxTarget: paddedToken }, "from padded", home);
    expect(DrainInbox({ inboxTarget: paddedToken }, home)).toEqual(["from padded"]);

    // Whitespace-only t3BaseDir falls back to T3CODE_BASE_DIR.
    const prevBase = process.env.T3CODE_BASE_DIR;
    process.env.T3CODE_BASE_DIR = t3Base;
    try {
      PostInbox({ t3ThreadId: "th-ws", t3BaseDir: "   " }, "env fallback", home);
      expect(DrainInbox({ t3ThreadId: "th-ws", t3BaseDir: "   " }, home)).toEqual(["env fallback"]);
    } finally {
      if (prevBase === undefined) delete process.env.T3CODE_BASE_DIR;
      else process.env.T3CODE_BASE_DIR = prevBase;
    }
  });

  it("give every message a deadline: a minute after the post unless the caller says otherwise", () => {
    const home = tempFolder("agentkit-inbox-");
    const byDefault = PostInbox(SESSION, "default", home);
    const after = PostInbox(SESSION, "after", home, { deadlineAfterMs: 1500 });
    const at = PostInbox(SESSION, "at", home, { deadlineAtMs: 1_900_000_000_000.4 });
    const never = PostInbox(SESSION, "never", home, { deadlineAtMs: null });

    expect((inboxDeadline(byDefault) ?? 0) - postedMs(byDefault)).toBe(60_000);
    expect((inboxDeadline(after) ?? 0) - postedMs(after)).toBe(1500);
    expect(inboxDeadline(at)).toBe(1_900_000_000_000);
    expect(inboxDeadline(never)).toBeNull();
    expect(NodePath.basename(never)).toMatch(/-none-none\.msg$/);
    // A message from before deadlines existed is due a minute after its post.
    expect(inboxDeadline(`/x/${stamp(5000)}-000001-0123456789ab.msg`)).toBe(65_000);

    for (const bad of [
      { deadlineAtMs: 5, deadlineAfterMs: 5 },
      { deadlineAtMs: null, deadlineAfterMs: 5 },
      { deadlineAfterMs: -1 },
      { deadlineAfterMs: Number.NaN },
      { deadlineAtMs: Number.POSITIVE_INFINITY },
      { deadlineAtMs: -1 },
    ]) {
      expect(() => PostInbox(SESSION, "bad", home, bad)).toThrow("deadline");
    }
    expect(DrainInbox(SESSION, home)).toEqual(["default", "after", "at", "never"]);
  });

  it("order a post after every message that is already there, also one of another process and clock", () => {
    const home = tempFolder("agentkit-inbox-");
    PostInbox(SESSION, "first", home);
    const ahead = stamp(Date.now() + 3_600_000);
    // Another process posted these with a clock that is an hour ahead, in one millisecond.
    NodeFS.writeFileSync(NodePath.join(sessionDir(home), `${ahead}-000007-ffffffffffff-none.msg`), "second");
    NodeFS.writeFileSync(NodePath.join(sessionDir(home), `${ahead}-999999-ffffffffffff.msg`), "third");

    const fourth = PostInbox(SESSION, "fourth", home);
    const fifth = inChild(
      `process.stdout.write(hooks.PostInbox(${JSON.stringify(SESSION)}, "fifth", ${JSON.stringify(home)}));`,
    ).stdout;

    expect(NodePath.basename(fourth).slice(0, 22)).toBe(`${stamp(Number(ahead) + 1)}-000000`);
    expect(NodePath.basename(fifth).slice(0, 22)).toBe(`${stamp(Number(ahead) + 1)}-000001`);
    // The deadline still counts from the real time of the post.
    expect(inboxDeadline(fourth) ?? 0).toBeLessThan(Date.now() + 61_000);
    expect(DrainInbox(SESSION, home)).toEqual(["first", "second", "third", "fourth", "fifth"]);
  });

  it("assigns strictly distinct monotonic (ms, seq) stems across concurrent same-millisecond posts", async () => {
    const home = tempFolder("agentkit-inbox-");
    const startAt = Date.now() + 800;
    const worker = (id: number) => `const hooks = await import(${JSON.stringify(HOOKS_MODULE)});
while (Date.now() < ${startAt});
const out = [];
for (let i = 0; i < 15; i += 1) {
  out.push(hooks.PostInbox(${JSON.stringify(SESSION)}, "p" + ${id} + "-" + i, ${JSON.stringify(home)}));
}
process.stdout.write(JSON.stringify(out));`;
    const run = (id: number) =>
      new Promise<ReadonlyArray<string>>((resolve, reject) => {
        const child = NodeChildProcess.spawn(process.execPath, ["--input-type=module", "-e", worker(id)]);
        let stdout = "";
        child.stdout.on("data", (chunk: Buffer) => {
          stdout += chunk.toString();
        });
        child.on("error", reject);
        child.on("close", (status) =>
          status === 0 ? resolve(JSON.parse(stdout)) : reject(new Error(`poster exited ${status}`)),
        );
      });

    const paths = (await Promise.all(Array.from({ length: 8 }, (_, id) => run(id)))).flat();
    expect(paths).toHaveLength(120);
    // Every (postedMs, sequence) stem must be unique even when multiple posts land in the same ms.
    const stems = paths.map((p) => NodePath.basename(p).slice(0, 22));
    expect(new Set(stems).size).toBe(120);
    expect(DrainInbox(SESSION, home)).toHaveLength(120);
  }, 30_000);

  it("sweep what is old or left by a dead process, and bring back a claim of an older runner", () => {
    const home = tempFolder("agentkit-inbox-");
    PostInbox(SESSION, "kept", home);
    const dir = sessionDir(home);
    const now = Date.now();
    const deadPid = NodeChildProcess.spawnSync(process.execPath, ["-e", ""]).pid;
    const lostName = `${stamp(now - 120_000)}-000001-aaaaaaaaaaaa.msg`;
    const oldClaim = NodePath.join(dir, `.claiming.${stamp(now - 120_000)}-${lostName}.1.aa`);
    const freshClaim = NodePath.join(dir, `.claiming.${stamp(now)}-${stamp(now)}-000002-bbbbbbbbbbbb.msg.1.bb`);
    const oldPosting = NodePath.join(dir, ".posting.c.msg.1");
    const oldDelivered = NodePath.join(dir, `delivered-${stamp(now - 25 * 3600_000)}-d.txt`);
    const freshDelivered = NodePath.join(dir, `delivered-${stamp(now - 3600_000)}-e.txt`);
    const deadLock = NodePath.join(dir, `.lock.${deadPid}.1.cccccccccccc`);
    for (const file of [freshClaim, oldPosting, oldDelivered, freshDelivered, deadLock]) {
      NodeFS.writeFileSync(file, "x");
    }
    NodeFS.writeFileSync(oldClaim, "claimed long ago");
    const longAgo = new Date(now - 3600_000);
    NodeFS.utimesSync(oldPosting, longAgo, longAgo);

    expect(DrainInbox(SESSION, home)).toEqual(["claimed long ago", "kept"]);
    expect(entries(home)).toEqual([NodePath.basename(freshClaim), NodePath.basename(freshDelivered)].sort());
  });

  it("drop an entry that is not a regular file", () => {
    const home = tempFolder("agentkit-inbox-");
    PostInbox(SESSION, "real", home);
    const elsewhere = NodePath.join(home, "secret.txt");
    NodeFS.writeFileSync(elsewhere, "secret");
    NodeFS.symlinkSync(elsewhere, NodePath.join(sessionDir(home), `${stamp(0)}-000000-000000000000.msg`));

    expect(DrainInbox(SESSION, home)).toEqual(["real"]);
    expect(NodeFS.readFileSync(elsewhere, "utf8")).toBe("secret");
    expect(NodeFS.existsSync(sessionDir(home))).toBe(false);
  });

  it.each(["inbox", "session"])("refuse a linked %s folder before listing it", (linked) => {
    const home = tempFolder("agentkit-inbox-");
    const target = tempFolder("agentkit-inbox-target-");
    const message = `${stamp(Date.now())}-000001-000000000000.msg`;
    const inside = linked === "inbox" ? NodePath.join(target, NodePath.basename(sessionDir(home))) : target;
    NodeFS.mkdirSync(inside, { recursive: true });
    NodeFS.writeFileSync(NodePath.join(inside, message), "elsewhere");
    const link = linked === "inbox" ? inboxRoot(home) : sessionDir(home);
    NodeFS.mkdirSync(NodePath.dirname(link), { recursive: true });
    NodeFS.symlinkSync(linked === "inbox" ? target : inside, link);

    expect(() => DrainInbox(SESSION, home)).toThrow("a link");
    expect(() => PostInbox(SESSION, "hi", home)).toThrow("a link");
    expect(NodeFS.readdirSync(inside)).toEqual([message]);
  });

  it("hand each of 200 messages to exactly one of 8 drains that run at once", async () => {
    const home = tempFolder("agentkit-inbox-");
    const sent = Array.from({ length: 200 }, (_, index) => `message ${index}`);
    for (const text of sent) PostInbox(SESSION, text, home);
    const startAt = Date.now() + 1500;
    const code = `const { DrainInbox } = await import(${JSON.stringify(HOOKS_MODULE)});
while (Date.now() < ${startAt});
process.stdout.write(JSON.stringify(DrainInbox(${JSON.stringify(SESSION)}, ${JSON.stringify(home)})));`;
    const drain = () =>
      new Promise<ReadonlyArray<string>>((resolve, reject) => {
        const child = NodeChildProcess.spawn(process.execPath, ["--input-type=module", "-e", code]);
        let stdout = "";
        child.stdout.on("data", (chunk: Buffer) => {
          stdout += chunk.toString();
        });
        child.on("error", reject);
        child.on("close", (status) =>
          status === 0 ? resolve(JSON.parse(stdout)) : reject(new Error(`drain exited ${status}`)),
        );
      });

    const results = await Promise.all(Array.from({ length: 8 }, drain));

    const delivered = results.flat();
    expect(delivered).toHaveLength(200);
    expect(new Set(delivered)).toEqual(new Set(sent));
    for (const result of results) {
      const indexes = result.map((text) => Number(text.split(" ")[1]));
      expect(indexes).toEqual([...indexes].sort((left, right) => left - right));
    }
    expect(DrainInbox(SESSION, home)).toEqual([]);
  }, 30_000);
});

describe("the SQLite lock of an inbox session", () => {
  it("releases immediately when a holder is SIGKILLed while holding BEGIN IMMEDIATE", async () => {
    const home = tempFolder("agentkit-inbox-");
    PostInbox(SESSION, "first", home);
    const lockPath = NodePath.join(home, ".agentkit", "state", "inbox.lock");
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
    await new Promise<void>((resolve, reject) => {
      holder.stdout.once("data", (buf: Buffer) =>
        buf.toString().includes("locked") ? resolve() : reject(new Error(buf.toString())),
      );
      holder.once("error", reject);
    });

    holder.kill("SIGKILL");
    await new Promise((resolve) => holder.once("close", resolve));

    const startedAt = Date.now();
    const drained = DrainInbox(SESSION, home);
    expect(Date.now() - startedAt).toBeLessThan(1000);
    expect(drained).toEqual(["first"]);
    expect(NodeFS.existsSync(sessionDir(home))).toBe(false);
  });
});
