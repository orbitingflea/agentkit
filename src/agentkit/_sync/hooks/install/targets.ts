import type { Agent } from "../../abstract/hooks.ts";
import { RUNNER_BINARY_NAME } from "../bridge.ts";
import { AGENTS } from "../shapes.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const ENTRY_BINARY = RUNNER_BINARY_NAME;
const LEGACY_ENTRY_MODULE = "cli.mjs";

/** The one hook runner of a home folder, which every wired agent starts. */
export interface Runner {
  readonly dir: string;
  /** The program that the agents start for each hook call. */
  readonly entry: string;
  /** Legacy Node entry (`cli.mjs`), recognized for upgrade and teardown. */
  readonly legacyEntry: string;
}

export const runnerOf = (home: string): Runner => {
  const dir = NodePath.join(home, ".agentkit", "hooks-runner");
  return {
    dir,
    entry: NodePath.join(dir, ENTRY_BINARY),
    legacyEntry: NodePath.join(dir, LEGACY_ENTRY_MODULE),
  };
};

/** One agent config folder whose hook files start the runner. */
export type HookTarget =
  | { readonly agent: "claude" | "agy"; readonly dir: string }
  | {
      readonly agent: "codex";
      readonly dir: string;
      /**
       * Codex finds dir through CODEX_HOME, which it resolves to its real path, so the trust keys name
       * `<real dir>/hooks.json`. Codex keys the default `~/.codex` of HOME as written.
       */
      readonly viaCodexHome: boolean;
      /**
       * When set, trust keys use `<trustDir>/hooks.json` as written instead of deriving from `dir`.
       * Used when syncing a template folder that is later mounted onto `<trustDir>`.
       */
      readonly trustDir?: string;
    };

export const DEFAULT_FOLDERS: Readonly<Record<Agent, string>> = {
  claude: ".claude",
  codex: ".codex",
  agy: ".gemini",
};

/** `<home>/.claude`, `.codex` and `.gemini`, each only when it exists. */
export const defaultHookTargets = (home: string): ReadonlyArray<HookTarget> =>
  AGENTS.flatMap((agent): ReadonlyArray<HookTarget> => {
    const dir = NodePath.join(home, DEFAULT_FOLDERS[agent]);
    if (!NodeFS.existsSync(dir)) return [];
    return [agent === "codex" ? { agent, dir, viaCodexHome: false } : { agent, dir }];
  });

/** The files of a target that the wiring reads and writes. */
export const hookFilesOf = (target: HookTarget): ReadonlyArray<string> => {
  switch (target.agent) {
    case "claude":
      return [NodePath.join(target.dir, "settings.json")];
    case "codex":
      return [NodePath.join(target.dir, "hooks.json"), NodePath.join(target.dir, "config.toml")];
    case "agy":
      return [NodePath.join(target.dir, "config", "hooks.json")];
  }
};

export type FileChange =
  | {
      readonly kind: "write";
      readonly path: string;
      /** The text or bytes that the plan read at path, or null when no file was there. */
      readonly before: string | Uint8Array | null;
      readonly content: string | Uint8Array;
      readonly mode?: number;
      readonly why: string;
    }
  | {
      /** Takes a file out, or a folder with all that it holds. */
      readonly kind: "remove";
      readonly path: string;
      readonly why: string;
    };

/** One thing that stops hooks from running, at the file it is about. */
export interface HookProblem {
  readonly path: string | null;
  readonly text: string;
}

/** A reason the wiring cannot be planned, with the line that SetupHooks and CheckHooks give for it. */
export interface WiringProblem extends HookProblem {
  readonly path: string;
  readonly line: string;
}

export interface ChangePlan {
  readonly changes: ReadonlyArray<FileChange>;
  readonly problems: ReadonlyArray<WiringProblem>;
}
