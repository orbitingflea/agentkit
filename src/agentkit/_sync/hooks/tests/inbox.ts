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
