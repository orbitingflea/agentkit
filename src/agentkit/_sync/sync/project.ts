import { errorText, isMissingFile, isNoEntry, realPath } from "../hooks/shapes.ts";

const NodeChildProcess = process.getBuiltinModule("node:child_process");
const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const GIT_OUTPUT_BYTES = 256 * 1024 * 1024;

// What `git rev-parse --local-env-vars` lists. A git hook or `git rebase --exec` hands GIT_DIR to what it runs,
// and git would then answer for that repository in place of the one of the folder.
const GIT_REPOSITORY_VARIABLES: ReadonlySet<string> = new Set([
  "GIT_ALTERNATE_OBJECT_DIRECTORIES",
  "GIT_CONFIG",
  "GIT_CONFIG_PARAMETERS",
  "GIT_CONFIG_COUNT",
  "GIT_OBJECT_DIRECTORY",
  "GIT_DIR",
  "GIT_WORK_TREE",
  "GIT_IMPLICIT_WORK_TREE",
  "GIT_GRAFT_FILE",
  "GIT_INDEX_FILE",
  "GIT_NO_REPLACE_OBJECTS",
  "GIT_REPLACE_REF_BASE",
  "GIT_PREFIX",
  "GIT_SHALLOW_FILE",
  "GIT_COMMON_DIR",
]);

const git = (folder: string, args: ReadonlyArray<string>) =>
  NodeChildProcess.spawnSync("git", ["-C", folder, ...args], {
    encoding: "utf8",
    maxBuffer: GIT_OUTPUT_BYTES,
    env: {
      ...Object.fromEntries(Object.entries(process.env).filter(([name]) => !GIT_REPOSITORY_VARIABLES.has(name))),
      LC_ALL: "C",
    },
  });

interface Project {
  readonly root: string;
  /** Each listed AGENTS.md that is a file, or a link to one. */
  readonly instructions: ReadonlyArray<string>;
  /** Each listed AGENTS.md whose type cannot be read, with the error. */
  readonly unreadable: ReadonlyArray<{ readonly path: string; readonly error: string }>;
  /** Each listed CLAUDE.md, whatever stands there now. */
  readonly claudeFiles: ReadonlyArray<string>;
  readonly hookFolders: ReadonlyArray<string>;
}

/** The listed AGENTS.md paths sorted by what stands there; a missing one is gone, as git may not know yet. */
const sortInstructions = (paths: ReadonlyArray<string>): Pick<Project, "instructions" | "unreadable"> => {
  const instructions: Array<string> = [];
  const unreadable: Array<{ readonly path: string; readonly error: string }> = [];
  for (const path of paths) {
    try {
      if (NodeFS.statSync(path).isFile()) instructions.push(path);
    } catch (cause) {
      if (!isMissingFile(cause)) unreadable.push({ path, error: errorText(cause) });
    }
  }
  return { instructions, unreadable };
};

const isProjectPath = (file: string): boolean => {
  const name = NodePath.posix.basename(file);
  return name === "AGENTS.md" || name === "CLAUDE.md" || file.includes(".agentkit/hooks");
};

/** The folder of each `.agentkit/hooks` on a git-listed path, which is a hooks folder or a path in one. */
const hookProjectsOf = (file: string): ReadonlyArray<string> => {
  const parts = file.split("/");
  return parts.flatMap((part, index) =>
    part === ".agentkit" && parts[index + 1] === "hooks" ? [parts.slice(0, index).join("/")] : [],
  );
};

/**
 * The project of a folder: its real root, the AGENTS.md and CLAUDE.md files that git lists and the hook rule
 * folders, or why there is none. Outside git, the files at the root.
 */
export const readProject = (folder: string): Project | string => {
  try {
    if (!(NodeFS.statSync(folder, { throwIfNoEntry: false })?.isDirectory() ?? false)) {
      return "not a folder";
    }
    const top = git(folder, ["rev-parse", "--show-toplevel"]);
    const notInGit =
      (top.error !== undefined && isNoEntry(top.error)) ||
      (top.error === undefined && top.status !== 0 && top.stderr.includes("not a git repository"));
    if (notInGit) {
      const root = realPath(folder);
      return {
        root,
        ...sortInstructions([NodePath.join(root, "AGENTS.md")]),
        claudeFiles: [NodePath.join(root, "CLAUDE.md"), NodePath.join(root, ".claude", "CLAUDE.md")],
        hookFolders: [],
      };
    }
    const failure = (run: typeof top) =>
      run.error === undefined ? run.stderr.trim() : errorText(run.error);
    if (top.error !== undefined || top.status !== 0) {
      return `git cannot find the project root: ${failure(top)}`;
    }
    const root = realPath(top.stdout.replace(/\n$/, ""));
    const listed = git(root, ["ls-files", "-z", "-co", "--exclude-standard"]);
    if (listed.error !== undefined || listed.status !== 0) {
      return `git cannot list the project files: ${failure(listed)}`;
    }
    const files = [...new Set(listed.stdout.split("\0").filter(isProjectPath))].sort();
    const named = (name: string) =>
      files.filter((file) => NodePath.posix.basename(file) === name).map((file) => NodePath.join(root, file));
    const hookFolders = [
      ...new Set(files.flatMap((file) => hookProjectsOf(file).map((folder) => NodePath.join(root, folder)))),
    ];
    return { root, ...sortInstructions(named("AGENTS.md")), claudeFiles: named("CLAUDE.md"), hookFolders };
  } catch (cause) {
    return `cannot read it: ${errorText(cause)}`;
  }
};
