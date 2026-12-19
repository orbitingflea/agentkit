import type { Agent } from "../abstract/hooks.ts";
import type { ConfigKind } from "../abstract/sync.ts";

const NodePath = process.getBuiltinModule("node:path");

/** What one path must be, for the agent that reads it. */
export interface Claim {
  readonly kind: ConfigKind;
  readonly agent: Agent;
  readonly path: string;
  readonly want: Want;
}

export type Want =
  // A link to canonical must stand here.
  | { readonly is: "reach"; readonly canonical: string }
  // The agent reads canonical elsewhere, so no second copy belongs here.
  | { readonly is: "shadow"; readonly canonical: string }
  // Nothing of this name is in the canonical folder, so a link of ours here is stale.
  | { readonly is: "stray"; readonly canonical: string }
  | {
      readonly is: "import";
      readonly canonical: string;
      // What a new file holds: one line. null: no file here is fine, and none is made.
      readonly line: string | null;
      // Another file that, when present, does the import in place of this one.
      readonly instead: string | null;
    }
  // An agy skills.json whose entries name canonical by its absolute path.
  | { readonly is: "listed"; readonly canonical: string };

/** A config folder of one agent that the run wires. */
export interface Target {
  readonly agent: Agent;
  readonly dir: string;
}

/** The canonical sources of a scope, as read from disk, and the folders they go to. */
export type Sources = {
  readonly home: string;
  /** The home folder is the user's, so `~` in an import names it. */
  readonly userHome: boolean;
  readonly skills: string;
  /** The canonical skill names, or null when the canonical skills folder cannot be read. */
  readonly skillNames: ReadonlyArray<string> | null;
  /** Every name in the canonical skills folder, skill or not. */
  readonly skillEntries: ReadonlySet<string>;
  /** Global: the canonical AGENTS.md when present. Project: each AGENTS.md that git lists. */
  readonly instructions: ReadonlyArray<string>;
} & (
  | { readonly scope: "global"; readonly targets: ReadonlyArray<Target> }
  | { readonly scope: "project"; readonly root: string }
);

/**
 * A folder where the agent reads skills, which plan.ts lists and turns into claims with entryClaims. It has no
 * claims when the canonical skills cannot be read.
 */
export interface SkillsPlace {
  readonly is: "skills";
  readonly agent: Agent;
  readonly folder: string;
  readonly canonical: string;
  /** What a canonical name wants here. */
  readonly named: "reach" | "shadow";
  /** What any other name wants here. */
  readonly others: "stray" | "ignore";
  /** One link to the whole canonical folder is the form that sync writes here. */
  readonly wholeLink: boolean;
}

export type Place =
  | { readonly is: "claim"; readonly claim: Claim }
  | SkillsPlace
  // A file that the agent reads in place of its instructions when it is not empty.
  | { readonly is: "override"; readonly agent: Agent; readonly path: string };

type Base = "target" | "root" | "instructions";

type RowWant =
  | Pick<SkillsPlace, "is" | "named" | "others" | "wholeLink">
  | { readonly is: "reach" | "listed" | "override" }
  | { readonly is: "import"; readonly line: "home" | "beside" | null; readonly instead: string | null };

interface Row {
  readonly scope: Sources["scope"];
  readonly agent: Agent;
  readonly kind: ConfigKind;
  /** The folder that `at` is in: a target, the project root, or the folder of an AGENTS.md. */
  readonly base: Base;
  readonly at: string;
  readonly want: RowWant;
}

const SKILLS_HERE = { is: "skills", named: "reach", others: "stray", wholeLink: false } as const;
const SKILLS_ELSEWHERE = { is: "skills", named: "shadow", others: "ignore", wholeLink: false } as const;

/** Where each agent reads skills and instructions, per scope. */
export const LAYOUT: ReadonlyArray<Row> = [
  { scope: "global", agent: "claude", kind: "skills", base: "target", at: "skills", want: SKILLS_HERE },
  {
    scope: "global",
    agent: "claude",
    kind: "instructions",
    base: "target",
    at: "CLAUDE.md",
    want: { is: "import", line: "home", instead: null },
  },
  { scope: "global", agent: "codex", kind: "skills", base: "target", at: "skills", want: SKILLS_ELSEWHERE },
  { scope: "global", agent: "codex", kind: "instructions", base: "target", at: "AGENTS.md", want: { is: "reach" } },
  {
    scope: "global",
    agent: "codex",
    kind: "instructions",
    base: "target",
    at: "AGENTS.override.md",
    want: { is: "override" },
  },
  { scope: "global", agent: "agy", kind: "skills", base: "target", at: "config/skills.json", want: { is: "listed" } },
  { scope: "global", agent: "agy", kind: "skills", base: "target", at: "config/skills", want: SKILLS_ELSEWHERE },
  { scope: "global", agent: "agy", kind: "instructions", base: "target", at: "AGENTS.md", want: { is: "reach" } },
  {
    scope: "project",
    agent: "claude",
    kind: "skills",
    base: "root",
    at: ".claude/skills",
    want: { ...SKILLS_HERE, wholeLink: true },
  },
  {
    scope: "project",
    agent: "claude",
    kind: "instructions",
    base: "instructions",
    at: "CLAUDE.md",
    want: { is: "import", line: "beside", instead: ".claude/CLAUDE.md" },
  },
  {
    scope: "project",
    agent: "claude",
    kind: "instructions",
    base: "instructions",
    at: ".claude/CLAUDE.md",
    want: { is: "import", line: null, instead: null },
  },
  { scope: "project", agent: "agy", kind: "skills", base: "root", at: ".agent/skills", want: SKILLS_ELSEWHERE },
  { scope: "project", agent: "agy", kind: "skills", base: "root", at: "_agents/skills", want: SKILLS_ELSEWHERE },
  { scope: "project", agent: "agy", kind: "skills", base: "root", at: "_agent/skills", want: SKILLS_ELSEWHERE },
];

/** An entry of a skills folder, as OWNED judges it. */
export interface FolderEntry {
  readonly name: string;
  /**
   * The path that the entry's link text names, with its folders resolved as the kernel follows them, or null
   * when the entry is not a link or its folders cannot be resolved.
   */
  readonly linkTarget: string | null;
  /** The skills folder as given and as its real path. */
  readonly folders: ReadonlyArray<string>;
}

export const isStrictlyInside = (path: string, folder: string): boolean =>
  path.startsWith(`${folder}${NodePath.sep}`);

/** What each agent keeps in its own skills folder. Such an entry under a canonical name is a conflict. */
export const OWNED: Readonly<Record<Agent, (entry: FolderEntry) => boolean>> = {
  claude: ({ name }) => name.startsWith(".") || name === "synced",
  codex: ({ name, linkTarget, folders }) =>
    name.startsWith(".") ||
    (linkTarget !== null &&
      folders.some((folder) => isStrictlyInside(linkTarget, NodePath.join(folder, ".system")))),
  agy: ({ name }) => name.startsWith("."),
};

const importLine = (line: "home" | "beside", canonical: string, sources: Sources): string => {
  if (line === "beside") return `@${NodePath.basename(canonical)}`;
  return sources.userHome ? "@~/.agents/AGENTS.md" : `@${canonical}`;
};

const rowPlaces = (row: Row, base: string, canonicalFile: string | null, sources: Sources): ReadonlyArray<Place> => {
  const path = NodePath.join(base, row.at);
  const claim = (want: Want): ReadonlyArray<Place> => [
    { is: "claim", claim: { kind: row.kind, agent: row.agent, path, want } },
  ];
  const { want } = row;
  switch (want.is) {
    // Listed also with no canonical skills, since sync writes nothing in a folder where another agent reads.
    case "skills":
      return [{ ...want, agent: row.agent, folder: path, canonical: sources.skills }];
    case "listed":
      return sources.skillNames === null ? [] : claim({ is: "listed", canonical: sources.skills });
    case "override":
      return [{ is: "override", agent: row.agent, path }];
    case "reach":
      return canonicalFile === null ? [] : claim({ is: "reach", canonical: canonicalFile });
    case "import":
      return canonicalFile === null
        ? []
        : claim({
            is: "import",
            canonical: canonicalFile,
            line: want.line === null ? null : importLine(want.line, canonicalFile, sources),
            instead: want.instead === null ? null : NodePath.join(base, want.instead),
          });
  }
};

const basesOf = (row: Row, sources: Sources): ReadonlyArray<string> => {
  if (row.base === "instructions") return sources.instructions.map((file) => NodePath.dirname(file));
  if (sources.scope === "project") return [sources.root];
  return sources.targets.filter((target) => target.agent === row.agent).map((target) => target.dir);
};

/** Every place that the scope's rows name, in the order of the rows. */
export const placesFor = (sources: Sources): ReadonlyArray<Place> =>
  LAYOUT.filter((row) => row.scope === sources.scope).flatMap((row) =>
    basesOf(row, sources).flatMap((base) => {
      // A per-folder row imports the AGENTS.md beside it; any other names the one canonical file.
      const canonicalFile =
        row.base === "instructions"
          ? NodePath.join(base, "AGENTS.md")
          : (sources.instructions[0] ?? null);
      return rowPlaces(row, base, canonicalFile, sources);
    }),
  );

/**
 * The claims of a skills folder that holds `entries`: each canonical skill that must reach it or that it must
 * not shadow, and each other entry when a link of ours there would be stale.
 */
export const entryClaims = (
  place: SkillsPlace,
  entries: ReadonlyArray<string>,
  sources: Sources,
): ReadonlyArray<Claim> => {
  const names = sources.skillNames ?? [];
  const canonical = new Set(names);
  const present = new Set(entries);
  const claim = (name: string, is: "reach" | "shadow" | "stray"): Claim => ({
    kind: "skills",
    agent: place.agent,
    path: NodePath.join(place.folder, name),
    want: { is, canonical: NodePath.join(place.canonical, name) },
  });
  return [
    ...names
      .filter((name) => place.named === "reach" || present.has(name))
      .map((name) => claim(name, place.named)),
    ...(place.others === "stray"
      ? [...present]
          .filter((name) => !canonical.has(name) && !sources.skillEntries.has(name))
          .sort()
          .map((name) => claim(name, "stray"))
      : []),
  ];
};
