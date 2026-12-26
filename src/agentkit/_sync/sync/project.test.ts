import { describe, expect, it } from "vitest";

import { readProject } from "./project.ts";
import { git, useTempFolder, writeFile } from "./tests/kit.ts";

const tempFolder = useTempFolder();

describe("readProject", () => {
  it("orders tracked and untracked instructions and nested hook folders together amid unrelated files", () => {
    const root = tempFolder("agentkit-project-");
    git(root, "init", "-q");
    for (const file of ["a/AGENTS.md", "a/CLAUDE.md", "a/.agentkit/hooks/one.json"]) {
      writeFile(`${root}/${file}`, "tracked");
    }
    git(root, "add", "a");
    const blob = git(root, "rev-parse", ":a/AGENTS.md").trim();
    const entries = Array.from({ length: 2048 }, (_, i) => ["--cacheinfo", `100644,${blob},src/lib/${i}.ts`]);
    git(root, "update-index", "--add", ...entries.flat());
    for (const file of [
      "z/AGENTS.md",
      "z/CLAUDE.md",
      "z/.agentkit/hooks",
      "a/.agentkit/hooks/sub/.agentkit/hooks/rule.json",
      "otherAGENTS.md",
      "otherCLAUDE.md",
      "other.agentkit/hooks/rule.json",
      ".agentkit/hooks-old/rule.json",
    ]) {
      writeFile(`${root}/${file}`, "untracked");
    }
    expect(readProject(root)).toEqual({
      root,
      instructions: [`${root}/a/AGENTS.md`, `${root}/z/AGENTS.md`],
      unreadable: [],
      claudeFiles: [`${root}/a/CLAUDE.md`, `${root}/z/CLAUDE.md`],
      hookFolders: [`${root}/a`, `${root}/a/.agentkit/hooks/sub`, `${root}/z`],
    });
  });

  it("keeps the trailing slash when Git lists an embedded repository as CLAUDE.md", () => {
    const root = tempFolder("agentkit-project-");
    git(root, "init", "-q");
    git(root, "init", "-q", "sub/CLAUDE.md");
    expect(git(root, "ls-files", "-co", "--exclude-standard")).toBe("sub/CLAUDE.md/\n");
    expect(readProject(root)).toMatchObject({ claudeFiles: [`${root}/sub/CLAUDE.md/`] });
  });
});
