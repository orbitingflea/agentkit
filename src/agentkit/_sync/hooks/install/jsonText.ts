import { isObject, type JsonObject, stringOr } from "../shapes.ts";

export const sameJson = (left: unknown, right: unknown): boolean =>
  JSON.stringify(left) === JSON.stringify(right);

interface JsonSpan {
  readonly start: number;
  readonly end: number;
  readonly members: ReadonlyArray<readonly [key: string | null, span: JsonSpan]>;
}

const jsonSpans = (text: string): JsonSpan => {
  let at = 0;
  const skipSpace = (): void => {
    while (at < text.length && " \t\r\n".includes(text.charAt(at))) at += 1;
  };
  const skipString = (): void => {
    at += 1;
    while (at < text.length && text.charAt(at) !== '"') at += text.charAt(at) === "\\" ? 2 : 1;
    at += 1;
  };
  const value = (): JsonSpan => {
    skipSpace();
    const start = at;
    const open = text.charAt(at);
    const members: Array<readonly [string | null, JsonSpan]> = [];
    if (open === "{" || open === "[") {
      at += 1;
      while (at < text.length) {
        skipSpace();
        const next = text.charAt(at);
        if (next === "}" || next === "]") break;
        if (next === ",") {
          at += 1;
          continue;
        }
        let key: string | null = null;
        if (open === "{") {
          const keyStart = at;
          skipString();
          key = stringOr(JSON.parse(text.slice(keyStart, at)), "");
          skipSpace();
          at += 1;
        }
        members.push([key, value()]);
      }
      at += 1;
    } else if (open === '"') {
      skipString();
    } else {
      while (at < text.length && !",]} \t\r\n".includes(text.charAt(at))) at += 1;
    }
    return { start, end: at, members };
  };
  return value();
};

const jsonLike = (
  value: unknown,
  span: JsonSpan | null,
  original: string,
  indent: string,
  depth: number,
): string => {
  if (span !== null) {
    const source = original.slice(span.start, span.end);
    if (sameJson(JSON.parse(source), value)) return source;
  }
  const lines = (open: string, close: string, items: ReadonlyArray<string>): string =>
    items.length === 0
      ? `${open}${close}`
      : `${open}\n${items.map((item) => `${indent.repeat(depth + 1)}${item}`).join(",\n")}\n${indent.repeat(depth)}${close}`;
  if (Array.isArray(value)) {
    const unused = [...(span?.members ?? [])];
    return lines(
      "[",
      "]",
      value.map((item: unknown) => {
        const index = unused.findIndex(([, member]) =>
          sameJson(JSON.parse(original.slice(member.start, member.end)), item),
        );
        const member = index < 0 ? null : (unused.splice(index, 1)[0]?.[1] ?? null);
        return jsonLike(item, member, original, indent, depth + 1);
      }),
    );
  }
  if (isObject(value)) {
    return lines(
      "{",
      "}",
      Object.entries(value).map(([key, item]) => {
        const member = span?.members.find(([name]) => name === key)?.[1] ?? null;
        return `${JSON.stringify(key)}: ${jsonLike(item, member, original, indent, depth + 1)}`;
      }),
    );
  }
  return JSON.stringify(value);
};

export const jsonTextLike = (value: unknown, original: string | null): string => {
  if (original === null) return `${JSON.stringify(value, null, 2)}\n`;
  const indent = /^([ \t]+)\S/m.exec(original)?.[1] ?? "  ";
  const text = jsonLike(value, jsonSpans(original), original, indent, 0);
  return original.endsWith("\n") ? `${text}\n` : text;
};

export const parseJsonObject = (text: string | null): JsonObject | null => {
  if (text === null) return null;
  const parsed: unknown = JSON.parse(text);
  if (!isObject(parsed)) throw new Error("the file does not hold a JSON object");
  return parsed;
};
