import { isObject, type JsonObject } from "../shapes.ts";
import { splitToml, tableParts, tableValues, tomlEntry, tomlKeysAt } from "./codexToml.ts";
import { isOurHandler, SHIM_TIMEOUT_SECONDS } from "./shims.ts";
import type { Runner } from "./targets.ts";

const snakeCase = (eventName: string): string =>
  eventName.replace(
    /[A-Z]/g,
    (letter, offset: number) => `${offset > 0 ? "_" : ""}${letter.toLowerCase()}`,
  );

const sortedJson = (value: unknown): string =>
  JSON.stringify(value, (_key, item: unknown) =>
    isObject(item)
      ? Object.fromEntries(Object.entries(item).sort(([left], [right]) => (left < right ? -1 : 1)))
      : item,
  );

/** The hash Codex stores as `trusted_hash` for one command handler of a matcher group. */
export const codexTrustHash = (
  eventName: string,
  group: JsonObject,
  handler: JsonObject,
): string => {
  const NodeCrypto = process.getBuiltinModule("node:crypto");
  const identity = {
    event_name: snakeCase(eventName),
    ...(group.matcher === undefined ? {} : { matcher: group.matcher }),
    hooks: [
      {
        type: "command",
        command: handler.command,
        timeout: handler.timeout ?? SHIM_TIMEOUT_SECONDS,
        async: handler.async ?? false,
        ...(handler.statusMessage === undefined ? {} : { statusMessage: handler.statusMessage }),
        ...(handler.additionalContextLimit === undefined
          ? {}
          : { additionalContextLimit: handler.additionalContextLimit }),
      },
    ],
  };
  return `sha256:${NodeCrypto.createHash("sha256").update(sortedJson(identity)).digest("hex")}`;
};

export interface HandlerPosition {
  readonly key: string;
  readonly handler: unknown;
  readonly hash: string | null;
}

export const codexHandlerPositions = (
  events: JsonObject,
  trustFile: string,
  runner: Runner,
): ReadonlyArray<HandlerPosition> =>
  Object.entries(events).flatMap(([eventName, groups]) =>
    (Array.isArray(groups) ? groups : []).flatMap((group, groupIndex) =>
      (isObject(group) && Array.isArray(group.hooks) ? group.hooks : []).map(
        (handler, handlerIndex): HandlerPosition => ({
          key: `${trustFile}:${snakeCase(eventName)}:${groupIndex}:${handlerIndex}`,
          handler,
          hash:
            isObject(group) && isObject(handler) && isOurHandler(handler, runner, "codex")
              ? codexTrustHash(eventName, group, handler)
              : null,
        }),
      ),
    ),
  );

/** Why the hook trust in a Codex config cannot be edited here, or null when it can. */
export const codexTrustProblem = (text: string): string | null => {
  const { segments, unclosed } = splitToml(text);
  if (unclosed) return "it ends inside a multiline string or an array";
  const otherForm = segments.some((segment) => {
    if (segment.tableKeys === null) return false;
    const entries = segment.lines.filter((line) => line.kind === "entry");
    if (segment.stateKey !== null) {
      // A trust table holds one-line keys with a string or boolean value, as Codex writes them.
      return (
        segment.lines.some((line) => line.kind === "inside") ||
        entries.some((line) => tomlEntry(line.text)?.keys.length !== 1)
      );
    }
    return (
      segment.tableKeys.length < 3 &&
      entries.some(({ text: line }) => {
        const path = tomlKeysAt(line, 0);
        if (path === null || line.charAt(path.end) !== "=") return false;
        const [first, second] = [...(segment.tableKeys ?? []), ...path.keys];
        return first === "hooks" && (second === undefined || second === "state");
      })
    );
  });
  return otherForm
    ? 'it keeps hook trust outside [hooks.state."<key>"] tables, a form that cannot be edited here'
    : null;
};

const trustTable = (key: string, hash: string): ReadonlyArray<string> => [
  `[hooks.state.${JSON.stringify(key)}]`,
  `trusted_hash = "${hash}"`,
  "enabled = true",
];

const withoutTrailingBlanks = (lines: ReadonlyArray<string>): ReadonlyArray<string> => {
  let end = lines.length;
  while (end > 0 && lines[end - 1]?.trim() === "") end -= 1;
  return lines.slice(0, end);
};

export const withCodexTrust = (
  text: string,
  before: ReadonlyArray<HandlerPosition>,
  after: ReadonlyArray<HandlerPosition>,
  ourHashes: ReadonlySet<string>,
): string => {
  const moved = new Map<string, string>();
  for (const old of before) {
    if (old.hash !== null) continue;
    const now = after.find((position) => position.handler === old.handler);
    if (now !== undefined && now.key !== old.key) moved.set(old.key, now.key);
  }
  const wanted = new Map<string, string>();
  for (const position of after) {
    if (position.hash !== null) wanted.set(position.key, position.hash);
  }
  const placed = new Set<string>();
  const lines: Array<string> = [];
  let changed = false;
  for (const segment of splitToml(text).segments) {
    const key = segment.stateKey;
    const values = tableValues(segment);
    const hash = values.get("trusted_hash");
    const ours = typeof hash === "string" && ourHashes.has(hash);
    const target = key === null || ours ? undefined : moved.get(key);
    const wantedHash = key === null || target !== undefined ? undefined : wanted.get(key);
    const { own, tail } = tableParts(segment);
    if (key === null) {
      lines.push(...own, ...tail);
    } else if (target !== undefined) {
      lines.push(`[hooks.state.${JSON.stringify(target)}]`, ...own.slice(1), ...tail);
      changed = true;
    } else if (wantedHash !== undefined && !placed.has(key)) {
      placed.add(key);
      if (values.size === 2 && hash === wantedHash && values.get("enabled") === true) {
        lines.push(...own, ...tail);
      } else {
        lines.push(...trustTable(key, wantedHash), ...tail);
        changed = true;
      }
    } else if (wantedHash !== undefined || ours) {
      // The table goes, and the comments after it stay.
      const kept = tail.findIndex((line) => line.trim() !== "");
      lines.push(...(kept < 0 ? [] : tail.slice(kept)));
      changed = true;
    } else {
      lines.push(...own, ...tail);
    }
  }
  const result = [...withoutTrailingBlanks(lines)];
  for (const [key, hash] of wanted) {
    if (placed.has(key)) continue;
    if (result.length > 0) result.push("");
    result.push(...trustTable(key, hash));
    changed = true;
  }
  if (!changed) return text;
  return result.length > 0 ? `${result.join("\n")}\n` : "";
};
