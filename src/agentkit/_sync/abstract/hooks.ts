export type Agent = "claude" | "codex" | "agy";

export type AgentLaunch =
  | "interactive-cli"
  | "headless-cli"
  | "acp"
  | "subagent"
  | "t3-thread"
  | "t3-delegate";

export interface FileEdit {
  readonly file_path: string;
}

export type ToolCall =
  | {
      readonly tool_class: "shell";
      readonly command: string;
      readonly persists_cwd?: boolean;
    }
  | {
      readonly tool_class: "edit";
      readonly files: ReadonlyArray<FileEdit>;
    }
  | {
      readonly tool_class: "read";
      readonly file_path: string;
    }
  | {
      readonly tool_class: "mcp";
      readonly server: string;
      readonly tool: string;
      readonly tool_input: Readonly<Record<string, unknown>>;
    }
  | {
      readonly tool_class: "unknown";
      readonly tool_name: string;
    };

export type ToolClass = ToolCall["tool_class"];

interface HookEventBase {
  readonly agent: Agent;
  readonly launch: AgentLaunch;
  readonly automated: boolean;
  readonly session_id: string;
  readonly t3_thread_id?: string;
  readonly t3_base_dir?: string;
  readonly t3_run_id?: string;
  readonly scheduled_fresh?: boolean;
  readonly inbox_target?: string; // Opaque agentkit:t3:v1:... token for normal T3-managed runs; omitted for subagents, scheduled fresh-context runs, and non-T3 runs.
  readonly transcript_path?: string;
  readonly cwd: string;
}

export interface SessionStartEvent extends HookEventBase {
  readonly event: "SessionStart";
}

export interface PromptSubmitEvent extends HookEventBase {
  readonly event: "PromptSubmit";
  readonly prompt: string;
}

export type PreToolEvent = HookEventBase &
  ToolCall & {
    readonly event: "PreTool";
  };

export type PermissionRequestEvent = HookEventBase &
  ToolCall & {
    readonly event: "PermissionRequest";
  };

export type PostToolEvent = HookEventBase &
  ToolCall & {
    readonly event: "PostTool";
  };

export interface StopEvent extends HookEventBase {
  readonly event: "Stop";
  readonly last_assistant_message: string;
  readonly stop_hook_active: boolean;
}

export interface PostCompactEvent extends HookEventBase {
  readonly event: "PostCompact";
}

export type HookEvent =
  | SessionStartEvent
  | PromptSubmitEvent
  | PreToolEvent
  | PermissionRequestEvent
  | PostToolEvent
  | StopEvent
  | PostCompactEvent;

export type HookEventName = HookEvent["event"];

export interface HookRule {
  readonly events: ReadonlyArray<HookEventName>;
  readonly command: ReadonlyArray<string>;
  readonly toolClasses?: ReadonlyArray<ToolClass>; // Default: all classes (PreTool, PermissionRequest, PostTool only).
  readonly agents?: ReadonlyArray<Agent>; // Default: all three agents.
  readonly automated?: boolean; // Default: both automated and non-automated runs.
  readonly timeoutSeconds?: number; // Default: 10; above 0 and at most 590.
}

export interface HookBlock {
  readonly decision: "block";
  readonly reason: string;
}

export interface HookAddContext {
  readonly context: string;
}

export type HookReply = HookBlock | HookAddContext | null;

export type BlockableHookEvent =
  | PromptSubmitEvent
  | PreToolEvent
  | PermissionRequestEvent
  | StopEvent;

export type AddContextHookEvent =
  | SessionStartEvent
  | PromptSubmitEvent
  | PostToolEvent
  | PostCompactEvent;

export interface HookRefusal {
  readonly refusedBecause: string;
}

export interface HookSetupReport {
  readonly changedFiles: ReadonlyArray<string>;
  readonly wiredAgents: ReadonlySet<Agent>;
}

export interface HookTeardownReport {
  readonly changedFiles: ReadonlyArray<string>;
}

export type SetupHooks = (
  homeFolder?: string, // Default: the user's home folder.
) => HookSetupReport | HookRefusal;
/*
 * Wires the three agents so their hook events call the hook runner.
 *
 * Requires: Node 22.18 or newer on PATH when an agent runs hooks.
 * Side-effect input: Reads .claude/settings.json, .codex/hooks.json, .codex/config.toml and
 * .gemini/config/hooks.json under homeFolder.
 * Side-effect outputs: When returning HookRefusal, changes nothing. Otherwise writes the hook
 * runner to homeFolder/.agentkit/hooks-runner/ and adds its entries to the four files for each
 * agent whose config folder exists (wiredAgents).
 *
 * Promises:
 * - Existing entries in the four files stay in place and still run, and a repeat call changes
 *   nothing.
 */

export type TeardownHooks = (
  homeFolder?: string, // Default: the user's home folder.
) => HookTeardownReport | HookRefusal;
/*
 * Removes the hook runner and the config entries added by SetupHooks.
 *
 * Side-effect input: Reads .claude/settings.json, .codex/hooks.json, .codex/config.toml and
 * .gemini/config/hooks.json under homeFolder.
 * Side-effect outputs: When returning HookRefusal, changes nothing. Otherwise deletes
 * homeFolder/.agentkit/hooks-runner/ and removes only the entries added by SetupHooks from
 * the four files.
 *
 * Promises:
 * - Keeps homeFolder/.agentkit/hooks/, project .agentkit/hooks/ folders,
 *   homeFolder/.agentkit/state/, and other entries in the four files; a repeat call changes
 *   nothing.
 */

export interface HookCheckup {
  readonly problems: ReadonlyArray<string>;
  readonly recentFailures: ReadonlyArray<string>;
}

export type CheckHooks = (
  cwd: string,
  homeFolder?: string, // Default: the user's home folder.
) => HookCheckup;
/*
 * Checks whether the hook setup and the hooks that apply in folder cwd can run as written.
 *
 * Side-effect input: Reads PATH, the four agent config files, and .agentkit/ (including
 * config.json sources) under homeFolder, plus the nearest .agentkit/hooks/ at or above cwd.
 *
 * Promises:
 * - problems lists current issues (including duplicate user hook names) and is empty when
 *   there are none; recentFailures lists recent failed runs without counting as problems.
 * - Changes nothing.
 */
