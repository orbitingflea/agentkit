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
 * Wires the three agents so their hook events invoke RunHooks.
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

export interface T3SessionRef {
  readonly thread_id: string;
  readonly base_dir: string;
}

export interface T3InboxTarget {
  readonly t3ThreadId: string;
  readonly t3BaseDir?: string; // Requires explicit t3BaseDir or process.env.T3CODE_BASE_DIR; never guesses ~/.t3.
}

export interface OpaqueInboxTarget {
  readonly inboxTarget: string; // Must be a valid `agentkit:t3:v1:...` token.
}

export type InboxTargetInput = string | T3InboxTarget | OpaqueInboxTarget;

export interface PostInboxOptions {
  readonly deadlineAtMs?: number | null; // UTC epoch ms, or null for no deadline; mutually exclusive with deadlineAfterMs.
  readonly deadlineAfterMs?: number; // Non-negative ms from post time; default 60,000 when both fields are omitted.
  readonly wakeAfterSeconds?: number; // Finite 0..604,800; encoded in filename for T3 targets, ignored (wake=none) for raw session targets.
  readonly idempotencyKey?: string; // Non-empty, well-formed Unicode, no NUL, <= 4096 UTF-8 bytes; 24-hour dedup per inbox.
  readonly lockWaitMs?: number; // Finite 1..60,000; default 5,000.
}

export type PostInbox = (
  target: InboxTargetInput,
  text: string,
  homeFolder?: string, // Default: the user's home folder.
  options?: PostInboxOptions,
) => string;
/*
 * Writes one unread message for target and returns the absolute path of its file.
 *
 * Side-effect outputs: Serializes access via permanent homeFolder/.agentkit/state/inbox.lock
 * (SQLite BEGIN IMMEDIATE lock + 24-hour dedup_keys table). Creates a private 0600 file under
 * homeFolder/.agentkit/state/inbox/ (`t3-<sha256>/` for T3 targets, `s-<sha256>/` for raw session
 * ids) via atomic rename. When idempotencyKey is set, inserts and commits dedup_keys after rename
 * under the same lock and unlinks the message file if commit fails. Refuses symlinked state folders, raw session ids containing
 * `:` or over 120 bytes, malformed `agentkit:t3:v1:...` tokens, missing T3 base dirs, empty or
 * over-64-KiB text, invalid deadlines, invalid wake delays, and invalid keys.
 *
 * Promises:
 * - Repeated keyed posts for the same target within 24 hours return the original path without
 *   writing a duplicate file, even after the message is drained.
 * - The returned path exists until delivery is confirmed, expired, or DrainInbox removes it.
 */

export type DrainInbox = (
  target: InboxTargetInput,
  homeFolder?: string, // Default: the user's home folder.
) => ReadonlyArray<string>;
/*
 * Atomically claims and removes unread messages for target not currently in flight, oldest first.
 *
 * Side-effect input/outputs: Reads and removes message files under
 * homeFolder/.agentkit/state/inbox/, refusing symlinked state folders, settling completed
 * deliveries, and sweeping expired and orphan files.
 *
 * Promises:
 * - Concurrent drains never return the same message twice.
 * - On a partial unlink failure, returns strictly the FIFO prefix actually unlinked from disk
 *   (throwing only when zero messages were unlinked).
 * - Returns an empty array when the target has no claimable unread messages.
 */

export type ResumeTarget = T3InboxTarget | OpaqueInboxTarget;

export type ResumeRoute = "t3";

export interface ResumeOptions {
  readonly idleOnly?: boolean;
  readonly silent?: boolean;
  readonly homeFolder?: string; // Default: the user's home folder.
  readonly timeoutSeconds?: number; // Finite > 0 and <= 3600; default 60.
}

export type ResumeResult =
  | {
      readonly status: "resumed";
      readonly route: ResumeRoute;
      readonly t3: T3SessionRef;
      readonly delivery: string;
      readonly run_id: string;
    }
  | {
      readonly status: "skipped";
      readonly route: ResumeRoute;
      readonly t3: T3SessionRef;
      readonly reason: string;
    }
  | {
      readonly status: "refused";
      readonly reason: string;
    }
  | {
      readonly status: "failed";
      readonly route: ResumeRoute;
      readonly t3: T3SessionRef;
      readonly reason: string;
      readonly terminal?: true;
    };

export type ResumeSession = (
  target: ResumeTarget,
  text: string,
  options?: ResumeOptions,
) => Promise<ResumeResult>;
/*
 * Resumes a T3-managed thread via `t3 thread send --base-dir <base_dir> [--idle-only] [--silent]
 * --json -- <thread_id> -`, delivering text on stdin.
 *
 * Promises:
 * - Refuses non-T3 targets, empty or over-120,000-character text, invalid timeouts, and malformed
 *   targets without spawning `t3`.
 * - Decodes T3's `OrchestratorMcpThreadSendResult` strictly, verifying `threadId` matches the
 *   target and failing closed on malformed or unrecognized responses.
 */

export type RunHooks = (
  agent: Agent,
  nativeEvent: string,
  stdinText: string,
  homeFolder?: string, // Default: the user's home folder.
) => Promise<string>;
/*
 * Handles one native hook call from agent and returns the native stdout text for that agent.
 *
 * Side-effect input: Reads homeFolder/.agentkit/config.json (sources and disabledHooks), rule
 * files in each source's hooks/ folder, homeFolder/.agentkit/hooks/, and the nearest
 * .agentkit/hooks/ folder at or above event.cwd, inbox and Antigravity state under
 * homeFolder/.agentkit/state/, .gemini/ under homeFolder, the session transcript, the caller's
 * process tree and environment, and the optional T3 session identity from the hook input.
 * Side-effect outputs: Runs matching HookRule commands, delivers unread messages under
 * homeFolder/.agentkit/state/inbox/ for non-subagent runs (using `t3-<sha256>/` for normal T3
 * threads and `s-<sha256>/` for non-T3 or scheduled fresh-context runs, on PostTool and
 * PromptSubmit for Claude Code and Codex, on PreInvocation skipping /compact for Antigravity,
 * and on Stop when at least one message is overdue, with a 60-second default deadline),
 * removes message files once the agent transcript confirms delivery (or stdout finishes when
 * no transcript exists), updates failure logs under homeFolder/.agentkit/state/, and writes
 * oversized hook context handoff files to /tmp/agentkit-hook-context-<uid>/ (or
 * homeFolder/.agentkit/state/context/ when homeFolder differs from the user's home folder, or if
 * the fixed /tmp folder is unavailable).
 *
 * Promises:
 * - Each <name>.json file in a hooks folder defines one HookRule; user hooks from configured
 *   sources and homeFolder/.agentkit/hooks/ (skipping disabledHooks and duplicate user names)
 *   merge before project hooks, in <name> order.
 * - Each matching command runs in event.cwd, or its own new empty read-only folder if missing
 *   or not a folder (a relative command[0] with a folder part comes from its <name>.json
 *   folder; a bare name comes from that folder when the file is there, else from PATH), reads
 *   one HookEvent JSON from stdin (with absolute file_path and transcript_path values), and returns
 *   HookReply JSON on stdout at exit 0 (empty means null) or a block reason on stderr at exit 2;
 *   any other outcome is a failed run.
 * - Any HookBlock on a BlockableHookEvent blocks and joins reasons (leaving inbox messages
 *   unread); otherwise HookAddContext replies on an AddContextHookEvent join contexts, with
 *   any delivered inbox messages for non-subagent runs appended after rule contexts. Inbox
 *   messages that fit the remaining inline limit (10,000 characters on Claude Code, 64,000 on
 *   Codex and Antigravity) are injected inline; larger ones are linked to a 24-hour delivered
 *   .txt file and injected as a file-path pointer, keeping the original message file until
 *   confirmed. Invalid rules, disallowed replies, and failed runs count as null, and other
 *   hooks still count.
 * - Aside from each agent's inline context handoff limit, the same event and hook replies give
 *   the same result on every agent that fires the event, and malformed native input never throws.
 */
