import type { Finding, SyncFailure, SyncReport } from "../abstract/sync.ts";
import { applyChanges } from "../hooks/installer.ts";
import {
  errorText,
  readBytesIfPresent,
  readStateFile,
  readTextIfPresent,
  runnerPaths,
  writeStateFile,
} from "../hooks/shapes.ts";
import { type Op, opPath, type Planned } from "./findings.ts";

const NodeCrypto = process.getBuiltinModule("node:crypto");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

export const applyOp = (op: Op): void => {
  switch (op.op) {
    case "link":
      NodeFS.mkdirSync(NodePath.dirname(op.path), { recursive: true });
      NodeFS.symlinkSync(op.text, op.path);
      return;
    case "relink": {
      if (NodeFS.readlinkSync(op.path) !== op.before) throw new Error("the link changed after the plan");
      const folder = NodePath.dirname(op.path);
      const temporary = NodePath.join(
        folder,
        `.${NodePath.basename(op.path)}.${process.pid}.${NodeCrypto.randomUUID()}.tmp`,
      );
      NodeFS.symlinkSync(op.text, temporary);
      try {
        NodeFS.renameSync(temporary, op.path);
      } catch (cause) {
        NodeFS.rmSync(temporary, { force: true });
        throw cause;
      }
      return;
    }
    case "unlink":
      if (NodeFS.readlinkSync(op.path) !== op.text) throw new Error("the link changed after the plan");
      NodeFS.unlinkSync(op.path);
      return;
    case "create":
      applyChanges([{ kind: "write", path: op.path, before: null, content: op.content, why: "create" }]);
      return;
    case "delete-file": {
      const stat = NodeFS.lstatSync(op.path);
      if (!stat.isFile() || NodeFS.readFileSync(op.path, "utf8") !== op.before) {
        throw new Error("the file changed after the plan");
      }
      NodeFS.unlinkSync(op.path);
      return;
    }
    case "state": {
      const paths = runnerPaths(op.home);
      if (readStateFile(paths, op.path) !== op.before) {
        throw new Error("the state file changed after the plan");
      }
      writeStateFile(paths, op.path, op.content);
      return;
    }
    case "file": {
      const { path, before } = op.change;
      if (before === null) {
        applyChanges([op.change]);
        return;
      }
      const unchanged =
        typeof before === "string"
          ? readTextIfPresent(path) === before
          : (() => {
              const actual = readBytesIfPresent(path);
              return (
                actual !== null &&
                Buffer.from(before.buffer, before.byteOffset, before.byteLength).equals(actual)
              );
            })();
      if (!unchanged) {
        throw new Error("the file changed after the plan");
      }
      applyChanges([op.change]);
      return;
    }
  }
};

export const findingOf = (planned: Planned): Finding => {
  if (planned.level !== "fix") return planned;
  const { op: _op, ...finding } = planned;
  return finding;
};

/** Applies the fixes of a plan without conflicts, in order, and stops at the first that fails. */
export const applyPlan = (planned: ReadonlyArray<Planned>): SyncReport | SyncFailure => {
  const changed: Array<Finding<"fix">> = [];
  const findings: Array<Finding<"problem" | "note">> = [];
  for (const item of planned) {
    if (item.level === "problem" || item.level === "note") findings.push({ ...item, level: item.level });
    if (item.level !== "fix") continue;
    try {
      applyOp(item.op);
    } catch (cause) {
      return { applied: changed, failedPath: item.path ?? opPath(item.op), reason: errorText(cause) };
    }
    const { op: _op, ...finding } = item;
    changed.push(finding);
  }
  return { changed, findings };
};
