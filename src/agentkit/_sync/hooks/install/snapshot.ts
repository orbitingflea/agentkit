import type { Stats } from "node:fs";

import { errorText, isNoEntry, physicalPath } from "../shapes.ts";

const NodeFS = process.getBuiltinModule("node:fs");

export const DANGLING_LINK_PROBLEM = "a link to nothing";

export type Snapshot =
  | { readonly state: "absent"; readonly path: string; readonly landing: string }
  | {
      readonly state: "file";
      readonly path: string;
      readonly landing: string;
      readonly bytes: Uint8Array;
      readonly mode: number;
    }
  | { readonly state: "blocked"; readonly path: string; readonly problem: string };

export interface Snapshots {
  read(path: string): Snapshot;
}

export type LstatResult =
  | { readonly ok: true; readonly stat: Stats | null }
  | { readonly ok: false; readonly problem: string };

export type ReadDirResult =
  | { readonly ok: true; readonly names: ReadonlyArray<string> }
  | { readonly ok: false; readonly problem: string };

export const snapshotText = (
  snapshot: Extract<Snapshot, { readonly state: "file" }>,
): string =>
  Buffer.from(
    snapshot.bytes.buffer,
    snapshot.bytes.byteOffset,
    snapshot.bytes.byteLength,
  ).toString("utf8");

export const lstatEntry = (path: string): LstatResult => {
  try {
    return { ok: true, stat: NodeFS.lstatSync(path) };
  } catch (cause) {
    if (isNoEntry(cause)) return { ok: true, stat: null };
    return { ok: false, problem: `cannot read it: ${errorText(cause)}` };
  }
};

export const readDirEntries = (path: string): ReadDirResult => {
  try {
    return { ok: true, names: NodeFS.readdirSync(path).sort() };
  } catch (cause) {
    if (isNoEntry(cause)) return { ok: true, names: [] };
    return { ok: false, problem: `cannot read it: ${errorText(cause)}` };
  }
};

const readRegularFile = (
  path: string,
):
  | { readonly ok: true; readonly bytes: Uint8Array; readonly mode: number }
  | { readonly ok: false; readonly problem: string } => {
  const { O_NONBLOCK, O_RDONLY } = NodeFS.constants;
  let fd: number;
  try {
    fd = NodeFS.openSync(path, O_RDONLY | O_NONBLOCK);
  } catch (cause) {
    return { ok: false, problem: `cannot read it: ${errorText(cause)}` };
  }
  try {
    const stat = NodeFS.fstatSync(fd);
    if (!stat.isFile()) {
      const what = stat.isDirectory() ? "a folder" : "a special file";
      return { ok: false, problem: `${what}, not a regular file` };
    }
    return {
      ok: true,
      bytes: NodeFS.readFileSync(fd),
      mode: stat.mode & 0o7777,
    };
  } catch (cause) {
    return { ok: false, problem: `cannot read it: ${errorText(cause)}` };
  } finally {
    NodeFS.closeSync(fd);
  }
};

/**
 * Total, single-read snapshot cache keyed by caller path and physical landing.
 * Never throws on filesystem errors and never blocks on a FIFO or other special file.
 */
export const createSnapshots = (): Snapshots => {
  const byPath = new Map<string, Snapshot>();
  const byLanding = new Map<
    string,
    | { readonly state: "file"; readonly bytes: Uint8Array; readonly mode: number }
    | { readonly state: "blocked"; readonly problem: string }
  >();

  const read = (path: string): Snapshot => {
    const cached = byPath.get(path);
    if (cached !== undefined) return cached;

    const save = (snapshot: Snapshot): Snapshot => {
      byPath.set(path, snapshot);
      return snapshot;
    };

    const entry = lstatEntry(path);
    if (!entry.ok) {
      return save({ state: "blocked", path, problem: entry.problem });
    }
    if (entry.stat === null) {
      try {
        return save({ state: "absent", path, landing: physicalPath(path, true) });
      } catch (cause) {
        return save({
          state: "blocked",
          path,
          problem: `cannot reach its folder: ${errorText(cause)}`,
        });
      }
    }

    let end = entry.stat;
    if (entry.stat.isSymbolicLink()) {
      try {
        end = NodeFS.statSync(path);
      } catch (cause) {
        if (isNoEntry(cause)) {
          return save({ state: "blocked", path, problem: DANGLING_LINK_PROBLEM });
        }
        return save({ state: "blocked", path, problem: `cannot read it: ${errorText(cause)}` });
      }
    }

    if (!end.isFile()) {
      const what = end.isDirectory() ? "a folder" : "a special file";
      return save({ state: "blocked", path, problem: `${what}, not a regular file` });
    }

    let landing: string;
    try {
      landing = physicalPath(path, true);
    } catch (cause) {
      return save({
        state: "blocked",
        path,
        problem: `cannot reach its folder: ${errorText(cause)}`,
      });
    }

    const loaded = byLanding.get(landing);
    if (loaded !== undefined) {
      return save(
        loaded.state === "file"
          ? { state: "file", path, landing, bytes: loaded.bytes, mode: loaded.mode }
          : { state: "blocked", path, problem: loaded.problem },
      );
    }

    const file = readRegularFile(landing);
    if (!file.ok) {
      byLanding.set(landing, { state: "blocked", problem: file.problem });
      return save({ state: "blocked", path, problem: file.problem });
    }

    byLanding.set(landing, { state: "file", bytes: file.bytes, mode: file.mode });
    return save({ state: "file", path, landing, bytes: file.bytes, mode: file.mode });
  };

  return { read };
};
