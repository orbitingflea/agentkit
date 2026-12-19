import type { Agent } from "../../abstract/hooks.ts";
import { isObject, type JsonObject, MAX_HOOK_TIMEOUT_SECONDS } from "../shapes.ts";
import { sameJson } from "./jsonText.ts";
import type { Runner } from "./targets.ts";

// Matches Rust Agy PreInvocation running PostCompact and PromptSubmit in sequence.
const AGY_PRE_INVOCATION_MAX_EVENTS = 2;
export const SHIM_TIMEOUT_SECONDS = MAX_HOOK_TIMEOUT_SECONDS + 10;
const AGY_PRE_INVOCATION_TIMEOUT_SECONDS =
  AGY_PRE_INVOCATION_MAX_EVENTS * MAX_HOOK_TIMEOUT_SECONDS + 20;

export const NATIVE_EVENTS: Readonly<Record<Agent, ReadonlyArray<string>>> = {
  claude: [
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PermissionRequest",
    "PostToolUse",
    "Stop",
  ],
  codex: [
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PermissionRequest",
    "PostToolUse",
    "Stop",
  ],
  agy: ["SessionStart", "PreInvocation", "PreToolUse", "PostToolUse", "PostInvocation", "Stop"],
};
const AGY_TOOL_EVENTS: ReadonlySet<string> = new Set(["PreToolUse", "PostToolUse"]);
const SESSION_START_MATCHER = "startup|clear|compact|resume";
export const AGY_HOOK_NAME = "agentkit_hooks";

const SHELL_SAFE_WORD = /^[A-Za-z0-9_@%+=:,./-]+$/;

const singleQuote = (word: string): string => `'${word.replaceAll("'", "'\\''")}'`;

const shellQuote = (word: string): string =>
  SHELL_SAFE_WORD.test(word) ? word : singleQuote(word);

// The agents hand the command to a shell. Both the native binary and legacy cli.mjs (quoted or bare) are ours.
export const runnerWords = (runner: Runner): ReadonlyArray<string> => [
  ...new Set([
    shellQuote(runner.entry),
    singleQuote(runner.entry),
    runner.entry,
    shellQuote(runner.legacyEntry),
    singleQuote(runner.legacyEntry),
    runner.legacyEntry,
  ]),
];

export const startsRunner = (command: unknown, runner: Runner, agent?: Agent): boolean =>
  typeof command === "string" &&
  runnerWords(runner).some((word) =>
    command.startsWith(`${word} run ${agent === undefined ? "" : `${agent} `}`),
  );

// Codex replaces a hook context above its own limit with a preview and a file path. The runner
// already cuts the context, so 0 turns that limit off on the events where the runner gives context.
const CODEX_CONTEXT_EVENTS: ReadonlySet<string> = new Set([
  "SessionStart",
  "UserPromptSubmit",
  "PostToolUse",
]);
const CODEX_NO_CONTEXT_LIMIT = 0;

const shimHandler = (runner: string, agent: Agent, nativeEvent: string): JsonObject => ({
  type: "command",
  command: `${runner} run ${agent} ${nativeEvent}`,
  timeout:
    agent === "agy" && nativeEvent === "PreInvocation"
      ? AGY_PRE_INVOCATION_TIMEOUT_SECONDS
      : SHIM_TIMEOUT_SECONDS,
  ...(agent === "codex" && CODEX_CONTEXT_EVENTS.has(nativeEvent)
    ? { additionalContextLimit: CODEX_NO_CONTEXT_LIMIT }
    : {}),
});

// An entry without the context limit is also ours.
export const shimHandlerForms = (
  runner: string,
  agent: Agent,
  nativeEvent: string,
): ReadonlyArray<JsonObject> => {
  const { additionalContextLimit: _limit, ...withoutLimit } = shimHandler(
    runner,
    agent,
    nativeEvent,
  );
  return [shimHandler(runner, agent, nativeEvent), withoutLimit];
};

export const shimGroup = (
  runner: string,
  agent: "claude" | "codex",
  nativeEvent: string,
): JsonObject => ({
  ...(nativeEvent === "SessionStart" ? { matcher: SESSION_START_MATCHER } : {}),
  hooks: [shimHandler(runner, agent, nativeEvent)],
});

export const isOurHandler = (handler: unknown, runner: Runner, agent: Agent): boolean =>
  isObject(handler) && startsRunner(handler.command, runner, agent);

export const withShimGroups = (
  events: JsonObject,
  runner: Runner,
  agent: "claude" | "codex",
  remove: boolean,
): JsonObject => {
  const next: JsonObject = {};
  for (const name of new Set([...Object.keys(events), ...NATIVE_EVENTS[agent]])) {
    const groups = events[name];
    const wanted =
      !remove && NATIVE_EVENTS[agent].includes(name)
        ? shimGroup(shellQuote(runner.entry), agent, name)
        : null;
    if (groups !== undefined && !Array.isArray(groups)) {
      if (wanted !== null) throw new Error(`"hooks.${name}" is not a list`);
      next[name] = groups;
      continue;
    }
    let present = false;
    const kept: Array<unknown> = [];
    for (const group of groups ?? []) {
      const handlers = isObject(group) && Array.isArray(group.hooks) ? group.hooks : null;
      if (handlers === null || !handlers.some((handler) => isOurHandler(handler, runner, agent))) {
        kept.push(group);
      } else if (wanted !== null && !present && sameJson(group, wanted)) {
        present = true;
        kept.push(group);
      } else {
        const foreign = handlers.filter((handler) => !isOurHandler(handler, runner, agent));
        if (foreign.length > 0) kept.push({ ...group, hooks: foreign });
      }
    }
    if (wanted !== null && !present) kept.push(wanted);
    if (kept.length > 0) next[name] = kept;
  }
  return next;
};

export const agyShims = (runner: Runner): JsonObject =>
  Object.fromEntries(
    NATIVE_EVENTS.agy.map((nativeEvent) => {
      const handler = shimHandler(shellQuote(runner.entry), "agy", nativeEvent);
      return [
        nativeEvent,
        AGY_TOOL_EVENTS.has(nativeEvent) ? [{ matcher: "*", hooks: [handler] }] : [handler],
      ];
    }),
  );

export const commandsIn = (value: unknown): ReadonlyArray<string> => {
  if (Array.isArray(value)) return value.flatMap(commandsIn);
  if (!isObject(value)) return [];
  return [
    ...(typeof value.command === "string" ? [value.command] : []),
    ...Object.values(value).flatMap(commandsIn),
  ];
};
