import { resolveRunnerBinaryLookup } from "../bridge.ts";
import {
  createSnapshots,
  lstatEntry,
  type Snapshots,
} from "./snapshot.ts";
import {
  type ChangePlan,
  type FileWrite,
  type PathRemoval,
  runnerOf,
  type WiringProblem,
} from "./targets.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

/** What stops a change of the runner folder, or null. */
const folderProblem = (dir: string): WiringProblem | null => {
  const entry = lstatEntry(dir);
  if (!entry.ok) return { path: dir, text: entry.problem, line: `${dir}: ${entry.problem}` };
  if (entry.stat === null || entry.stat.isDirectory()) return null;
  return {
    path: dir,
    text: "it exists and is not a folder",
    line: `${dir} exists and is not a folder`,
  };
};

export const planRunnerRemoval = (home: string): ChangePlan<PathRemoval> => {
  const { dir } = runnerOf(home);
  const problem = folderProblem(dir);
  if (problem !== null) return { changes: [], problems: [problem] };
  return {
    changes: NodeFS.existsSync(dir)
      ? [{ path: dir, kind: "remove", why: "remove the hook runner" }]
      : [],
    problems: [],
  };
};

/** The write that brings the runner binary of the home folder up to date, if it needs one. */
export const planRunner = (home: string, files: Snapshots = createSnapshots()): ChangePlan => {
  const runner = runnerOf(home);
  const changes: Array<FileWrite> = [];
  const problems: Array<WiringProblem> = [];
  const problemAt = (path: string, text: string, line: string): void => {
    problems.push({ path, text, line });
  };

  const problem = folderProblem(runner.dir);
  if (problem !== null) return { changes, problems: [problem] };

  const binEntry = lstatEntry(runner.entry);
  if (!binEntry.ok) {
    problemAt(runner.entry, binEntry.problem, `${runner.entry}: ${binEntry.problem}`);
  } else if (binEntry.stat !== null && !binEntry.stat.isFile()) {
    const what = binEntry.stat.isSymbolicLink() ? "a link" : "not a regular file";
    problemAt(runner.entry, `it is ${what}`, `${runner.entry} is ${what}`);
  } else {
    const binSource = resolveRunnerBinaryLookup(NodePath.dirname(import.meta.dirname));
    if (!binSource.ok) {
      problemAt(binSource.path, binSource.reason, `${binSource.path}: ${binSource.reason}`);
    } else {
      const srcSnap = files.read(binSource.path);
      if (srcSnap.state !== "file") {
        const reason = srcSnap.state === "blocked" ? srcSnap.problem : "missing file";
        problemAt(binSource.path, reason, `${binSource.path}: ${reason}`);
      } else {
        const destSnap = files.read(runner.entry);
        if (destSnap.state === "blocked") {
          problemAt(runner.entry, destSnap.problem, `${runner.entry}: ${destSnap.problem}`);
        } else {
          const unchanged =
            destSnap.state === "file" &&
            Buffer.compare(destSnap.bytes, srcSnap.bytes) === 0 &&
            (destSnap.mode & 0o7777) === 0o755;
          if (!unchanged) {
            changes.push({
              path: runner.entry,
              kind: "write",
              before: destSnap.state === "file" ? destSnap.bytes : null,
              content: srcSnap.bytes,
              mode: 0o755,
              why: "write the hook runner binary",
            });
          }
        }
      }
    }
  }

  return { changes, problems };
};
