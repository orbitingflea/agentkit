import { resolveRunnerBinaryLookup } from "../bridge.ts";
import {
  createSnapshots,
  lstatEntry,
  readDirEntries,
  type Snapshots,
} from "./snapshot.ts";
import { type ChangePlan, type FileChange, runnerOf, type WiringProblem } from "./targets.ts";

const NodePath = process.getBuiltinModule("node:path");

/** Every change of the runner folder of the home folder: its binary and stale `.mjs` removals, or with `remove` the whole folder. */
export const planRunner = (
  home: string,
  remove = false,
  files: Snapshots = createSnapshots(),
): ChangePlan => {
  const runner = runnerOf(home);
  const changes: Array<FileChange> = [];
  const problems: Array<WiringProblem> = [];
  const problemAt = (path: string, text: string, line: string): void => {
    problems.push({ path, text, line });
  };

  const runnerDirEntry = lstatEntry(runner.dir);
  if (!runnerDirEntry.ok) {
    problemAt(runner.dir, runnerDirEntry.problem, `${runner.dir}: ${runnerDirEntry.problem}`);
    return { changes, problems };
  }
  if (runnerDirEntry.stat !== null && !runnerDirEntry.stat.isDirectory()) {
    problemAt(
      runner.dir,
      "it exists and is not a folder",
      `${runner.dir} exists and is not a folder`,
    );
    return { changes, problems };
  }
  if (remove) {
    if (runnerDirEntry.stat !== null) {
      changes.push({ path: runner.dir, kind: "remove", why: "remove the hook runner" });
    }
    return { changes, problems };
  }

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

  if (runnerDirEntry.stat !== null) {
    const entries = readDirEntries(runner.dir);
    if (!entries.ok) {
      problemAt(runner.dir, entries.problem, `${runner.dir}: ${entries.problem}`);
    } else {
      for (const name of entries.names) {
        if (!name.endsWith(".mjs")) continue;
        const full = NodePath.join(runner.dir, name);
        const entry = lstatEntry(full);
        if (!entry.ok) {
          problemAt(full, entry.problem, `${full}: ${entry.problem}`);
        } else if (entry.stat !== null && entry.stat.isFile()) {
          changes.push({
            path: full,
            kind: "remove",
            why: "remove a runner module that is no longer used",
          });
        }
      }
    }
  }

  return { changes, problems };
};
