import type { FileChange } from "../hooks/installer.ts";
import { errorText, isFile } from "../hooks/shapes.ts";
import {
  describe,
  findingAt,
  linkTextOf,
  lstatOrNull,
  type Planned,
  realPathOrNull,
} from "./findings.ts";
import { isReadableFile } from "./relate.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

/** A problem at each instruction file that cannot be read, which no agent then reads however it is wired. */
export const unreadable = (files: ReadonlyArray<string>): ReadonlyArray<Planned> =>
  files
    .filter((file) => !isReadableFile(file))
    .map((path) =>
      findingAt("problem", { kind: "instructions", agent: null, path }, "it cannot be read, so no agent reads it"),
    );

const GENERATED_HEADER = "<!-- agentkit:generated -->";

const isGeneratedInstructions = (text: string): boolean => {
  const first = (text.split("\n", 1)[0] ?? "").replace(/\r$/, "");
  return first === GENERATED_HEADER;
};

const synthesizeInstructions = (
  parts: ReadonlyArray<{ readonly path: string; readonly text: string }>,
): string => {
  const body = parts
    .map(({ path, text }) => `<!-- source: ${path} -->\n${text.replace(/\r\n/g, "\n").trimEnd()}`)
    .join("\n\n");
  return `${GENERATED_HEADER}\n${body}\n`;
};

export interface MaterializedInstructions {
  readonly planned: ReadonlyArray<Planned>;
  readonly instructions: ReadonlyArray<string>;
  readonly plannedContent: string | null;
}

export const isGeneratedRegularFile = (path: string): boolean => {
  try {
    const entry = lstatOrNull(path);
    return entry !== null && entry.isFile() && isGeneratedInstructions(NodeFS.readFileSync(path, "utf8"));
  } catch {
    return false;
  }
};

export const planSourceInstructions = (
  sourceDirs: ReadonlyArray<string>,
  agentsFile: string,
): MaterializedInstructions => {
  const at = (path: string) => ({ kind: "instructions", agent: null, path }) as const;
  const planned: Array<Planned> = [];
  const parts: Array<{ readonly path: string; readonly text: string }> = [];
  const empty = (): MaterializedInstructions => ({ planned, instructions: [], plannedContent: null });
  const failAgents = (text: string): MaterializedInstructions => {
    planned.push(findingAt("conflict", at(agentsFile), text));
    return empty();
  };
  let sourceError = false;
  const failSource = (file: string, text: string): void => {
    planned.push(findingAt("conflict", at(file), text));
    sourceError = true;
  };
  for (const dir of sourceDirs) {
    const file = NodePath.join(dir, "AGENTS.md");
    try {
      const entry = lstatOrNull(file);
      if (entry === null) continue;
      if (entry.isSymbolicLink() && realPathOrNull(file) === null) {
        failSource(file, `a link to nothing: ${NodeFS.readlinkSync(file)}`);
      } else if (!isReadableFile(file)) {
        failSource(file, "it cannot be read as a file");
      } else {
        parts.push({ path: file, text: NodeFS.readFileSync(file, "utf8") });
      }
    } catch (cause) {
      failSource(file, `cannot read it: ${errorText(cause)}`);
    }
  }
  if (sourceError) return empty();
  if (parts.length === 0) {
    const keep = (): MaterializedInstructions => {
      planned.push(...unreadable([agentsFile]));
      return { planned, instructions: [agentsFile], plannedContent: null };
    };
    try {
      const entry = lstatOrNull(agentsFile);
      if (entry !== null && entry.isFile()) {
        const before = NodeFS.readFileSync(agentsFile, "utf8");
        if (isGeneratedInstructions(before)) {
          planned.push({
            ...findingAt("fix", at(agentsFile), "remove stale generated AGENTS.md, since no configured source provides one"),
            op: { op: "delete-file", path: agentsFile, before },
          });
          return empty();
        }
        return keep();
      }
    } catch (cause) {
      planned.push(findingAt("problem", at(agentsFile), `cannot read it: ${errorText(cause)}`));
      return { planned, instructions: [agentsFile], plannedContent: null };
    }
    if (isFile(agentsFile)) return keep();
    planned.push(findingAt("problem", at(agentsFile), "it is missing, so no instruction file is linked"));
    return empty();
  }
  const synthesized = synthesizeInstructions(parts);
  try {
    const entry = lstatOrNull(agentsFile);
    if (entry === null) {
      planned.push({
        ...findingAt("fix", at(agentsFile), "generate from configured sources"),
        op: { op: "create", path: agentsFile, content: synthesized },
      });
      return { planned, instructions: [agentsFile], plannedContent: synthesized };
    }
    if (entry.isSymbolicLink()) {
      const what = describe(entry, linkTextOf(agentsFile, entry));
      return failAgents(`${what} stands where the generated AGENTS.md goes; remove it first`);
    }
    if (!entry.isFile()) {
      return failAgents(`${describe(entry, null)} stands where the generated AGENTS.md goes`);
    }
    const before = NodeFS.readFileSync(agentsFile, "utf8");
    if (!isGeneratedInstructions(before)) {
      return failAgents(
        "a file not generated by agentkit stands where the generated AGENTS.md goes; move its text into a configured source and remove it first",
      );
    }
    if (before !== synthesized) {
      const why = "update from configured sources";
      const change: FileChange = { kind: "write", path: agentsFile, before, content: synthesized, why };
      planned.push({ ...findingAt("fix", at(agentsFile), why), op: { op: "file", change } });
    }
    return { planned, instructions: [agentsFile], plannedContent: synthesized };
  } catch (cause) {
    return failAgents(`cannot read it: ${errorText(cause)}`);
  }
};
