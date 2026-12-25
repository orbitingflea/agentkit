import { expect } from "vitest";

import { resolveRunnerBinary } from "../bridge.ts";
import { canonicalizeBaseDir, inboxRoot, MESSAGE_RE, sessionInboxDir, t3FolderName } from "./kit.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

export type InboxTarget = string | { readonly t3ThreadId: string; readonly t3BaseDir: string };

/** Posts one message through `inbox post` and returns the path of its file. */
export const postInbox = (
  target: InboxTarget,
  text: string,
  home: string,
  ...flags: ReadonlyArray<string>
): string => {
  const words =
    typeof target === "string"
      ? ["--", target, "-"]
      : [`--t3-thread=${target.t3ThreadId}`, `--t3-base-dir=${target.t3BaseDir}`, "-"];
  const run = NodeChildProcess.spawnSync(
    resolveRunnerBinary(),
    ["--home", home, "inbox", "post", ...flags, ...words],
    { input: text, encoding: "utf8" },
  );
  if (run.status !== 0) throw new Error(run.stdout || run.stderr);
  return run.stdout.trimEnd();
};

/** Takes the unread messages out of an inbox, oldest first. */
export const takeUnread = (target: InboxTarget, home: string): ReadonlyArray<string> => {
  const dir =
    typeof target === "string"
      ? sessionInboxDir(home, target)
      : NodePath.join(
          inboxRoot(home),
          t3FolderName(canonicalizeBaseDir(target.t3BaseDir), target.t3ThreadId),
        );
  if (!NodeFS.existsSync(dir)) return [];
  return NodeFS.readdirSync(dir)
    .filter((name) => MESSAGE_RE.test(name))
    .sort()
    .map((name) => {
      const path = NodePath.join(dir, name);
      const text = NodeFS.readFileSync(path, "utf8");
      NodeFS.rmSync(path);
      return text;
    });
};

export const POINTER = /^\[Message saved to (\/\S+) \((\d+) bytes\); read that file\.\]$/;
export const OVERDUE = ["--deadline-seconds", "0"] as const;

export const stripBatchTag = (text: string): string => text.replace(/\[inbox:[0-9a-f]{12}\]\n/, "");

export const extractContext = (raw: string, expectedEvent: string): string => {
  const parsed = JSON.parse(raw);
  expect(parsed.hookSpecificOutput.hookEventName).toBe(expectedEvent);
  return String(parsed.hookSpecificOutput.additionalContext);
};

export const extractBlock = (raw: string): string => {
  const parsed = JSON.parse(raw);
  expect(parsed.decision).toBe("block");
  return String(parsed.reason);
};

export const extractAgyInjected = (raw: string): string => {
  const parsed = JSON.parse(raw);
  expect(parsed.injectSteps).toHaveLength(1);
  return String(parsed.injectSteps[0].systemMessage.systemMessage);
};

export const entriesOf = (home: string, sessionId: string): ReadonlyArray<string> => {
  const dir = sessionInboxDir(home, sessionId);
  return NodeFS.existsSync(dir) ? NodeFS.readdirSync(dir).sort() : [];
};

export const unreadOf = (home: string, sessionId: string): ReadonlyArray<string> =>
  entriesOf(home, sessionId).filter((name) => name.endsWith(".msg"));
