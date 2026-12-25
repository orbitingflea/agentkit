const TOML_ESCAPES: Readonly<Record<string, string>> = {
  b: "\b",
  t: "\t",
  n: "\n",
  f: "\f",
  r: "\r",
  e: "\u001b",
  '"': '"',
  "\\": "\\",
};
const TOML_HEX_ESCAPES: Readonly<Record<string, number>> = { x: 2, u: 4, U: 8 };

export interface TomlKeys {
  readonly keys: ReadonlyArray<string>;
  readonly end: number;
}

/** The dotted TOML key that starts at `start`, such as `a . "b c".'d'`, and the place after it. */
export const tomlKeysAt = (line: string, start: number): TomlKeys | null => {
  let at = start;
  const skipSpace = (): void => {
    while (line.charAt(at) === " " || line.charAt(at) === "\t") at += 1;
  };
  const keys: Array<string> = [];
  for (;;) {
    skipSpace();
    const quote = line.charAt(at);
    if (quote === '"' || quote === "'") {
      at += 1;
      let key = "";
      while (at < line.length && line.charAt(at) !== quote) {
        if (quote === "'" || line.charAt(at) !== "\\") {
          key += line.charAt(at);
          at += 1;
          continue;
        }
        const escape = line.charAt(at + 1);
        const digits = TOML_HEX_ESCAPES[escape];
        if (digits === undefined) {
          const text = TOML_ESCAPES[escape];
          if (text === undefined) return null;
          key += text;
          at += 2;
          continue;
        }
        const hex = line.slice(at + 2, at + 2 + digits);
        const code = Number.parseInt(hex, 16);
        if (hex.length !== digits || !/^[0-9A-Fa-f]+$/.test(hex) || code > 0x10ffff) return null;
        key += String.fromCodePoint(code);
        at += 2 + digits;
      }
      if (at >= line.length) return null;
      at += 1;
      keys.push(key);
    } else {
      const bare = /^[A-Za-z0-9_-]+/.exec(line.slice(at))?.[0];
      if (bare === undefined) return null;
      keys.push(bare);
      at += bare.length;
    }
    skipSpace();
    if (line.charAt(at) !== ".") return { keys, end: at };
    at += 1;
  }
};

/** The keys of a TOML table header line such as `  [a."b c"] # note`, or null for any other line. */
const tomlTableKeys = (line: string): ReadonlyArray<string> | null => {
  const open = /^[ \t]*\[(?!\[)/.exec(line);
  if (open === null) return null;
  const path = tomlKeysAt(line, open[0].length);
  if (path === null || !/^\][ \t]*(#.*)?\r?$/.test(line.slice(path.end))) return null;
  return path.keys;
};

interface TomlScan {
  /** The multiline string open at this place, as its three quotes, or null. */
  readonly string: string | null;
  /** How many arrays and inline tables are open at this place. */
  readonly depth: number;
}

const TOML_START: TomlScan = { string: null, depth: 0 };

/** Where a TOML line leaves the scan: in which multiline string, and how deep in brackets. */
const scanTomlLine = (line: string, from: TomlScan): TomlScan => {
  let string = from.string;
  let depth = from.depth;
  let at = 0;
  while (at < line.length) {
    const char = line.charAt(at);
    if (string !== null) {
      if (string === '"""' && char === "\\") {
        at += 2;
        continue;
      }
      let run = 0;
      while (line.charAt(at + run) === string.charAt(0)) run += 1;
      // Up to two quotes before the closing three belong to the string.
      if (run >= 3) string = null;
      at += Math.max(run, 1);
      continue;
    }
    if (char === "#") break;
    if (line.startsWith('"""', at) || line.startsWith("'''", at)) {
      string = line.slice(at, at + 3);
      at += 3;
      continue;
    }
    if (char === '"' || char === "'") {
      at += 1;
      while (at < line.length && line.charAt(at) !== char) {
        at += char === '"' && line.charAt(at) === "\\" ? 2 : 1;
      }
    } else if (char === "[" || char === "{") {
      depth += 1;
    } else if ((char === "]" || char === "}") && depth > 0) {
      depth -= 1;
    }
    at += 1;
  }
  return { string, depth };
};

/** A value that a trust table may hold: a one-line string, decoded, or a boolean. */
export type TomlValue = string | boolean;

/** The key and value of a line `key = value # note`, or null when the value is not a one-line string or boolean. */
export const tomlEntry = (
  line: string,
): { readonly keys: ReadonlyArray<string>; readonly value: TomlValue } | null => {
  const path = tomlKeysAt(line, 0);
  if (path === null || line.charAt(path.end) !== "=") return null;
  const rest = line.slice(path.end + 1).replace(/^[ \t]+/, "");
  const endsAt = (at: number) => /^[ \t]*(#.*)?\r?$/.test(rest.slice(at));
  const bool = /^(true|false)/.exec(rest)?.[0];
  if (bool !== undefined) {
    return endsAt(bool.length) ? { keys: path.keys, value: bool === "true" } : null;
  }
  if (!/^["']/.test(rest) || rest.startsWith('"""') || rest.startsWith("'''")) return null;
  const quoted = tomlKeysAt(rest, 0);
  const [value] = quoted?.keys ?? [];
  if (quoted === null || quoted.keys.length !== 1 || value === undefined || !endsAt(quoted.end)) {
    return null;
  }
  return { keys: path.keys, value };
};

/** A table header, the first line of a key and value, a blank or comment line, or a line inside a value. */
type TomlLineKind = "header" | "entry" | "trivia" | "inside";

interface TomlLine {
  readonly text: string;
  readonly kind: TomlLineKind;
}

export interface TomlSegment {
  /** The keys of the table that the lines belong to: none before the first table, null for an array of tables. */
  readonly tableKeys: ReadonlyArray<string> | null;
  readonly stateKey: string | null;
  readonly lines: ReadonlyArray<TomlLine>;
}

/** The lines of a TOML text by table, and whether a string or bracket is still open at its end. */
export const splitToml = (
  text: string,
): { readonly segments: ReadonlyArray<TomlSegment>; readonly unclosed: boolean } => {
  const segments: Array<{
    tableKeys: ReadonlyArray<string> | null;
    stateKey: string | null;
    lines: Array<TomlLine>;
  }> = [{ tableKeys: [], stateKey: null, lines: [] }];
  let scan = TOML_START;
  for (const line of text === "" ? [] : text.replace(/\n$/, "").split("\n")) {
    // Only a line that starts outside every string and bracket can be a header or a key.
    const atTop = scan.string === null && scan.depth === 0;
    const tableKeys = atTop ? tomlTableKeys(line) : null;
    let kind: TomlLineKind = "inside";
    if (tableKeys !== null || (atTop && /^[ \t]*\[\[/.test(line))) {
      const [first, second, third] = tableKeys ?? [];
      const isState = tableKeys?.length === 3 && first === "hooks" && second === "state";
      segments.push({ tableKeys, stateKey: isState ? (third ?? null) : null, lines: [] });
      kind = "header";
    } else if (atTop) {
      kind = /^[ \t]*(#.*)?\r?$/.test(line) ? "trivia" : "entry";
    }
    segments.at(-1)?.lines.push({ text: line, kind });
    scan = scanTomlLine(line, scan);
  }
  return { segments, unclosed: scan.string !== null || scan.depth !== 0 };
};

/**
 * Whether a Codex config turns hooks off: `hooks = false` in `[features]`, or the older name `codex_hooks`
 * when `hooks` is not set there, as Codex reads them.
 */
export const codexHooksOff = (text: string): boolean => {
  const features = new Map<string, TomlValue>();
  // `features = { a = 1, b = 2 }` says the same as `features.a = 1` and `features.b = 2`.
  const dotted = text.replace(/^[ \t]*features[ \t]*=[ \t]*\{([^{}]*)\}/gm, (_, entries: string) =>
    entries.split(",").map((entry) => `features.${entry.trim()}`).join("\n"),
  );
  for (const segment of splitToml(dotted).segments) {
    for (const line of segment.lines) {
      const entry = segment.tableKeys !== null && line.kind === "entry" ? tomlEntry(line.text) : null;
      const [table, name, ...rest] = [...(segment.tableKeys ?? []), ...(entry?.keys ?? [])];
      if (entry !== null && table === "features" && name !== undefined && rest.length === 0) {
        features.set(name, entry.value);
      }
    }
  }
  return (features.get("hooks") ?? features.get("codex_hooks")) === false;
};

/** A trust table's own lines, up to its last key and value, and the blank and comment lines after them. */
export const tableParts = (
  segment: TomlSegment,
): { readonly own: ReadonlyArray<string>; readonly tail: ReadonlyArray<string> } => {
  let end = 1;
  segment.lines.forEach((line, index) => {
    if (index > 0 && line.kind !== "trivia") end = index + 1;
  });
  const texts = segment.lines.map((line) => line.text);
  return { own: texts.slice(0, end), tail: texts.slice(end) };
};

/** The keys and values of a trust table. */
export const tableValues = (segment: TomlSegment): ReadonlyMap<string, TomlValue> =>
  new Map(
    segment.lines.flatMap((line) => {
      const entry = line.kind === "entry" ? tomlEntry(line.text) : null;
      const [key] = entry?.keys ?? [];
      return entry === null || key === undefined || entry.keys.length !== 1
        ? []
        : [[key, entry.value] as const];
    }),
  );

/** A key that two trust tables of a TOML text share, or null. */
export const repeatedStateKey = (text: string): string | null => {
  const keys = splitToml(text).segments.flatMap((segment) => segment.stateKey ?? []);
  return keys.find((key, index) => keys.indexOf(key) !== index) ?? null;
};
