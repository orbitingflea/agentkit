import { afterAll, describe, expect, it } from "vitest";

import { ResumeSession } from "./index.ts";
import { canonicalizeBaseDir } from "./tests/kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const CLI = NodePath.join(import.meta.dirname, "cli.ts");
const MAX_RESUME_TEXT_CHARS = 120_000;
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

const makeStubT3 = (scriptBody: string) => {
  const binDir = tempFolder("agentkit-resume-bin-");
  const logFile = NodePath.join(binDir, "invocations.jsonl");
  const t3Path = NodePath.join(binDir, "t3");
  NodeFS.writeFileSync(
    t3Path,
    `#!${process.execPath}
const fs = require("node:fs");
const stdin = fs.readFileSync(0, "utf8");
fs.appendFileSync(${JSON.stringify(logFile)}, JSON.stringify({ argv: process.argv.slice(2), stdin }) + "\\n");
${scriptBody}
`,
    { mode: 0o755 },
  );
  const env = {
    ...process.env,
    PATH: `${binDir}:${process.env.PATH ?? ""}`,
  };
  const readCalls = (): Array<{ argv: Array<string>; stdin: string }> =>
    NodeFS.existsSync(logFile)
      ? NodeFS.readFileSync(logFile, "utf8")
          .trim()
          .split("\n")
          .filter(Boolean)
          .map((line) => JSON.parse(line))
      : [];
  return { binDir, env, readCalls };
};

describe("ResumeSession (T3-only via Rust bridge)", () => {
  it("refuses invalid text, over-120k text, invalid timeoutSeconds, lone surrogates, NULs, and non-T3 targets without spawning t3", async () => {
    const stub = makeStubT3("process.exit(0);");
    const prevPath = process.env.PATH;
    process.env.PATH = stub.env.PATH;
    try {
      expect(await ResumeSession({ t3ThreadId: "th-1", t3BaseDir: "/tmp" }, "   ")).toMatchObject({
        status: "refused",
      });
      expect(
        await ResumeSession({ t3ThreadId: "th-1", t3BaseDir: "/tmp" }, null as unknown as string),
      ).toEqual({
        status: "refused",
        reason: "the message is empty",
      });
      expect(
        await ResumeSession({ t3ThreadId: "th-1", t3BaseDir: "/tmp" }, "x".repeat(MAX_RESUME_TEXT_CHARS + 1)),
      ).toMatchObject({ status: "refused" });
      expect(
        await ResumeSession({ t3ThreadId: "th-1", t3BaseDir: "/tmp" }, "hi", { timeoutSeconds: 0 }),
      ).toMatchObject({ status: "refused" });
      expect(
        await ResumeSession({ t3ThreadId: "th-1", t3BaseDir: "/tmp" }, "hi", { timeoutSeconds: 3601 }),
      ).toMatchObject({ status: "refused" });
      expect(await ResumeSession({ inboxTarget: "plain-session-id" }, "hi")).toMatchObject({
        status: "refused",
      });
      expect(
        await ResumeSession({ t3ThreadId: "th-\uD800", t3BaseDir: "/tmp" }, "hi"),
      ).toEqual({
        status: "refused",
        reason: "the T3 thread id is not well-formed Unicode",
      });
      expect(
        await ResumeSession({ t3ThreadId: "th-\0bad", t3BaseDir: "/tmp" }, "hi"),
      ).toEqual({
        status: "refused",
        reason: "the T3 thread id contains a NUL byte",
      });
      expect(
        await ResumeSession({ t3ThreadId: "   ", t3BaseDir: "/tmp" }, "hi"),
      ).toEqual({
        status: "refused",
        reason: "the T3 thread id is empty",
      });
      expect(stub.readCalls()).toEqual([]);
    } finally {
      process.env.PATH = prevPath;
    }
  });

  it("handles padded opaque tokens and whitespace-only t3BaseDir fallback via ResumeSession", async () => {
    const t3Base = tempFolder("agentkit-resume-padded-");
    const paddedJson = `${" ".repeat(150_000)}${JSON.stringify({ b: t3Base, t: "th-pad" })}${" ".repeat(50_000)}`;
    const paddedToken = `agentkit:t3:v1:${Buffer.from(paddedJson, "utf8").toString("base64url")}`;
    const stubOk = makeStubT3(`
const threadId = process.argv[process.argv.indexOf("--") + 1];
process.stdout.write(JSON.stringify({
  threadId,
  messageId: "m-pad",
  runId: "r-pad",
  status: "starting",
  delivery: "started",
}));
`);
    const prevPath = process.env.PATH;
    const prevBase = process.env.T3CODE_BASE_DIR;
    process.env.PATH = stubOk.env.PATH;
    process.env.T3CODE_BASE_DIR = t3Base;
    try {
      expect(
        await ResumeSession({ inboxTarget: paddedToken }, "padded body", { idleOnly: true, silent: true }),
      ).toEqual({
        status: "resumed",
        route: "t3",
        t3: { thread_id: "th-pad", base_dir: t3Base },
        delivery: "started",
        run_id: "r-pad",
      });
      expect(
        await ResumeSession({ t3ThreadId: "th-env", t3BaseDir: "   " }, "env base fallback"),
      ).toEqual({
        status: "resumed",
        route: "t3",
        t3: { thread_id: "th-env", base_dir: t3Base },
        delivery: "started",
        run_id: "r-pad",
      });
    } finally {
      process.env.PATH = prevPath;
      if (prevBase === undefined) delete process.env.T3CODE_BASE_DIR;
      else process.env.T3CODE_BASE_DIR = prevBase;
    }
  });

  it("invokes t3 thread send with -- separator, stdin -, --idle-only, --silent, and sets terminal on thread_not_found", () => {
    const t3Base = tempFolder("agentkit-resume-base-");
    const token = encodeT3InboxTarget(t3Base, "-leading-dash-thread");
    const stubOk = makeStubT3(`
const threadId = process.argv[process.argv.indexOf("--") + 1];
process.stdout.write(JSON.stringify({
  threadId,
  messageId: "m-1",
  runId: "r-9",
  status: "starting",
  delivery: "started",
}));
`);

    const ok = NodeChildProcess.spawnSync(
      process.execPath,
      [CLI, "resume", "--idle-only", "--silent", "--json", "--target", token, "--", "-leading-text"],
      { encoding: "utf8", env: stubOk.env },
    );
    expect(ok.status).toBe(0);
    expect(JSON.parse(ok.stdout)).toEqual({
      status: "resumed",
      route: "t3",
      t3: { thread_id: "-leading-dash-thread", base_dir: t3Base },
      delivery: "started",
      run_id: "r-9",
    });
    expect(stubOk.readCalls()).toEqual([
      {
        argv: [
          "thread",
          "send",
          "--base-dir",
          t3Base,
          "--idle-only",
          "--silent",
          "--json",
          "--",
          "-leading-dash-thread",
          "-",
        ],
        stdin: "-leading-text",
      },
    ]);

    const stubNotFound = makeStubT3(`
process.stderr.write("Error: thread_not_found: The thread was not found.\\n");
process.exit(1);
`);
    const missing = NodeChildProcess.spawnSync(
      process.execPath,
      [CLI, "resume", "--json", "--t3-thread", "th-gone", "--t3-base-dir", t3Base, "hello"],
      { encoding: "utf8", env: stubNotFound.env },
    );
    expect(missing.status).toBe(1);
    expect(JSON.parse(missing.stdout)).toMatchObject({
      status: "failed",
      route: "t3",
      terminal: true,
    });
  });
});
