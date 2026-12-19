import type { Agent } from "../abstract/hooks.ts";
import type { CheckScope, ConfigKind, Finding, SyncScope, TargetHomes } from "../abstract/sync.ts";
import { applyPlan, findingOf } from "./apply.ts";
import { CheckConfig, SyncConfig } from "./index.ts";
import { planConfig } from "./plan.ts";

const USAGE = `Usage: agentkit <sync|check> [--home <dir>] [global|project] [folder] [target flags]
  sync [global]            wire each target home to the canonical skills, instructions and hooks
  check [global]           list what differs from that
  sync project [folder]    link the project's skills for Claude Code and write CLAUDE.md files
  check project [folder]   list what differs, the project's hook rules and each target's hook wiring
Target flags replace that agent's default home; repeat one for more homes:
  --claude <dir>   --codex <dir>   --agy <dir>
  --codex-trust-dir <dir>  key Codex hook trust by <dir>/hooks.json instead of the target path
Exit codes: 0 done or in sync, 1 refused or something to fix, 2 wrong use, 3 a write failed.
`;

const TARGET_FLAGS: Readonly<Record<string, Agent>> = {
  "--claude": "claude",
  "--codex": "codex",
  "--agy": "agy",
};

interface Invocation {
  readonly home: string | undefined;
  readonly command: "sync" | "check";
  readonly scope: "global" | "project";
  readonly folder: string | undefined;
  readonly targets: TargetHomes | undefined;
  readonly codexTrustDir: string | undefined;
}

const parseArguments = (argv: ReadonlyArray<string>): Invocation | string => {
  let home: string | undefined;
  let codexTrustDir: string | undefined;
  const targets: Partial<Record<Agent, Array<string>>> = {};
  const words: Array<string> = [];
  for (let at = 0; at < argv.length; at += 1) {
    const word = argv[at] ?? "";
    if (!word.startsWith("--")) {
      words.push(word);
      continue;
    }
    const eq = word.indexOf("=");
    const flag = eq >= 0 ? word.slice(0, eq) : word;
    const inline = eq >= 0 ? word.slice(eq + 1) : undefined;
    const agent = TARGET_FLAGS[flag];
    if (flag !== "--home" && flag !== "--codex-trust-dir" && agent === undefined) {
      return `unknown option ${flag}`;
    }
    const value = inline ?? argv[at + 1];
    // A folder whose name starts with -- can be given as ./--name.
    if (value === undefined || value === "" || (inline === undefined && value.startsWith("--"))) {
      return `${flag} needs a folder`;
    }
    if (inline === undefined) at += 1;
    if (flag === "--home") {
      if (home !== undefined) return "--home is given twice";
      home = value;
    } else if (flag === "--codex-trust-dir") {
      if (codexTrustDir !== undefined) return "--codex-trust-dir is given twice";
      codexTrustDir = value;
    } else if (agent !== undefined) {
      targets[agent] = [...(targets[agent] ?? []), value];
    }
  }
  const [command, rawScope, folder, extra] = words;
  if (command !== "sync" && command !== "check") {
    return command === undefined ? "no command" : `unknown command ${command}`;
  }
  const scope = rawScope ?? "global";
  if (scope !== "global" && scope !== "project") {
    return `unknown scope ${scope}`;
  }
  if (extra !== undefined || (scope === "global" && folder !== undefined)) {
    return `${command} ${scope} does not take ${extra ?? folder}`;
  }
  const named = Object.keys(targets).length > 0;
  if (command === "sync" && scope === "project" && (named || codexTrustDir !== undefined)) {
    return "sync project writes only in the project and takes no target flags";
  }
  return { home, command, scope, folder, targets: named ? targets : undefined, codexTrustDir };
};

const KIND_ORDER: ReadonlyArray<ConfigKind | null> = [null, "skills", "instructions", "hooks"];
const AGENT_ORDER: ReadonlyArray<Agent | null> = [null, "claude", "codex", "agy"];

const compareText = (left: string, right: string): number =>
  left < right ? -1 : left > right ? 1 : 0;

const byKindAgentPath = (left: Finding, right: Finding): number =>
  KIND_ORDER.indexOf(left.kind) - KIND_ORDER.indexOf(right.kind) ||
  AGENT_ORDER.indexOf(left.agent) - AGENT_ORDER.indexOf(right.agent) ||
  compareText(left.path ?? "", right.path ?? "");

const line = (label: string, finding: Finding): string =>
  finding.path === null ? `${label}: ${finding.text}\n` : `${label}: ${finding.path} (${finding.text})\n`;

const lines = (findings: ReadonlyArray<Finding>): string =>
  [...findings].sort(byKindAgentPath).map((finding) => line(finding.level, finding)).join("");

const main = (argv: ReadonlyArray<string>, print: (text: string) => void): number => {
  if (argv.length === 0 || argv[0] === "help" || argv.includes("--help") || argv.includes("-h")) {
    print(USAGE);
    return 0;
  }
  const invocation = parseArguments(argv);
  if (typeof invocation === "string") {
    print(`error: ${invocation}\n${USAGE}`);
    return 2;
  }
  const { home, command, folder, targets, codexTrustDir } = invocation;

  if (command === "check") {
    const scope: CheckScope =
      invocation.scope === "global"
        ? { scope: "global", ...(targets === undefined ? {} : { targets }) }
        : {
            scope: "project",
            // The planner resolves a relative path, and reports a working folder that is gone.
            folder: folder ?? ".",
            ...(targets === undefined ? {} : { targets }),
          };
    const checkup =
      codexTrustDir === undefined
        ? CheckConfig(scope, home)
        : (() => {
            const { planned, recentFailures } = planConfig(scope, home, { codexTrustDir });
            return { findings: planned.map(findingOf), recentFailures };
          })();
    print(lines(checkup.findings));
    for (const failure of checkup.recentFailures) print(`recent failure: ${failure}\n`);
    const clean = checkup.findings.every((finding) => finding.level === "note");
    if (clean) print("In sync.\n");
    return clean ? 0 : 1;
  }

  const scope: SyncScope =
    invocation.scope === "global"
      ? { scope: "global", ...(targets === undefined ? {} : { targets }) }
      : {
          scope: "project",
          // The planner resolves a relative path, and reports a working folder that is gone.
          folder: folder ?? ".",
        };
  const result =
    codexTrustDir === undefined
      ? SyncConfig(scope, home)
      : (() => {
          const { planned } = planConfig(scope, home, { codexTrustDir });
          const conflicts = planned.filter(
            (item): item is Finding<"conflict"> => item.level === "conflict",
          );
          return conflicts.length > 0 ? { conflicts } : applyPlan(planned);
        })();
  if ("conflicts" in result) {
    const count = result.conflicts.length;
    print(lines(result.conflicts));
    print(
      `refused: ${count} ${count === 1 ? "conflict" : "conflicts"}. Nothing was changed. ` +
        "The unify-agent-config skill moves or merges such entries.\n",
    );
    return 1;
  }
  if ("failedPath" in result) {
    for (const finding of result.applied) print(line("changed", finding));
    print(`failed: ${result.failedPath} (${result.reason})\n`);
    return 3;
  }
  for (const finding of result.changed) print(line("changed", finding));
  print(lines(result.findings));
  if (result.changed.length === 0) print("Nothing to change.\n");
  return 0;
};

process.exitCode = main(process.argv.slice(2), (text) => process.stdout.write(text));
