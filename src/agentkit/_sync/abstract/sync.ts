import type { Agent } from "./hooks.ts";

export type ConfigKind = "skills" | "instructions" | "hooks";

export interface TargetHomes {
  readonly claude?: ReadonlyArray<string>; // Default: [homeFolder/.claude] if present; [] for none.
  readonly codex?: ReadonlyArray<string>; // Default: [homeFolder/.codex] if present; [] for none.
  readonly agy?: ReadonlyArray<string>; // Default: [homeFolder/.gemini] if present; [] for none.
}

export type SyncScope =
  | {
      readonly scope: "global";
      readonly targets?: TargetHomes;
    }
  | {
      readonly scope: "project";
      readonly folder: string; // Project root is folder's git work tree top, else folder.
    };

export type CheckScope =
  | {
      readonly scope: "global";
      readonly targets?: TargetHomes;
    }
  | {
      readonly scope: "project";
      readonly folder: string;
      readonly targets?: TargetHomes; // Homes whose hook wiring to check.
    };

export type FindingLevel =
  | "fix" // Change SyncConfig applies.
  | "conflict" // Blocker that makes SyncConfig refuse.
  | "problem" // Issue that stops an agent; SyncConfig leaves it alone.
  | "note"; // Needs no change.

export interface Finding<L extends FindingLevel = FindingLevel> {
  readonly level: L;
  readonly kind: ConfigKind | null; // null: not one config kind, such as a target or project folder.
  readonly agent: Agent | null; // null: not one agent, such as a canonical source or shared runner.
  readonly path: string | null; // null: not one file, such as node on PATH.
  readonly text: string; // One line: what differs or what SyncConfig changes.
}

export interface SyncReport {
  readonly changed: ReadonlyArray<Finding<"fix">>; // In the order applied.
  readonly findings: ReadonlyArray<Finding<"problem" | "note">>;
}

export interface SyncRefusal {
  readonly conflicts: ReadonlyArray<Finding<"conflict">>; // Never empty.
}

export interface SyncFailure {
  readonly applied: ReadonlyArray<Finding<"fix">>; // In the order applied.
  readonly failedPath: string;
  readonly reason: string;
}

export interface ConfigCheckup {
  readonly findings: ReadonlyArray<Finding>;
  readonly recentFailures: ReadonlyArray<string>; // Recent failed hook runs, as in HookCheckup.
}

export type SyncConfig = (
  scope: SyncScope,
  homeFolder?: string, // Default: the user's home folder.
) => SyncReport | SyncRefusal | SyncFailure;
/*
 * Points each agent at the canonical skills, instructions, and hooks for scope.
 *
 * Side-effect input: Reads homeFolder/.agentkit/config.json when present.
 * Side-effect outputs: Global writes links, generated AGENTS.md and source skill links in
 * homeFolder/.agents/, missing CLAUDE.md, agy skills.json, hook wiring, runner, and state.
 * Project writes only under project root. On Windows it leaves hooks out.
 *
 * Promises:
 * - Conflicts change nothing and list all conflicts.
 * - Deletes only stale links or generated AGENTS.md.
 * - Idempotent.
 */

export type CheckConfig = (
  scope: CheckScope,
  homeFolder?: string, // Default: the user's home folder.
) => ConfigCheckup;
/*
 * Reports where agent config differs from the canonical sources for scope.
 *
 * Promises:
 * - "fix" and "conflict" findings match exactly what SyncConfig would apply or refuse over.
 * - Changes nothing.
 */
