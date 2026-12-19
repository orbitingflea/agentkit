import { resolveRunnerBinary } from "./bridge.ts";
import { errorText } from "./shapes.ts";

// Load installer on demand so cold commands pay only what they need.
const installer = () => import("./index.ts");

const NodeChildProcess = process.getBuiltinModule("node:child_process");

const INBOX_POST =
  "post [--deadline-seconds <n> | --deadline-at <iso> | --no-deadline] [--wake-after-seconds <n>] [--key <idempotency-key>] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <target>) [text|-]";
const INBOX_DRAIN =
  "drain [--json | --raw-framed] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <target>)";
const INBOX_WAKE_SCAN = "wake-scan [--json]";
const RESUME_USAGE =
  "resume [--idle-only] [--silent] [--json] (--t3-thread <id> [--t3-base-dir <dir>] | --target <token> | [--] <inbox-target>) [text|-]";

const USAGE = `Usage: agentkit hooks [--home <dir>] <command>
  setup                                   write the hook runner and wire the three agents
  teardown                                remove the hook runner and its entries
  check [cwd]                             list what stops the hooks of a folder from running
  ${RESUME_USAGE}
                                          resume a T3-managed thread (stdin without text)
  inbox ${INBOX_POST}
                                          post a message to a session or T3 inbox (stdin without text)
  inbox ${INBOX_DRAIN}
                                          atomically claim and remove unread messages for a target
  inbox ${INBOX_WAKE_SCAN}
                                          scan T3 inboxes for due wakes and expired messages
`;

interface Invocation {
  readonly home: string | undefined;
  readonly words: ReadonlyArray<string>;
}

const isHomeFlag = (word: string): boolean => word === "--home" || word.startsWith("--home=");

const parseArguments = (argv: ReadonlyArray<string>): Invocation | null => {
  // After `inbox` or `resume`, every word is the command's own, so a message can be `--home`.
  const at =
    argv[0] !== undefined && isHomeFlag(argv[0])
      ? 0
      : argv[0] === "inbox" || argv[0] === "resume"
        ? -1
        : argv.findIndex(isHomeFlag);
  if (at < 0) return { home: undefined, words: argv };
  const word = argv[at] ?? "";
  if (word.startsWith("--home=")) {
    const home = word.slice("--home=".length);
    if (home === "") return null;
    return { home, words: [...argv.slice(0, at), ...argv.slice(at + 1)] };
  }
  const home = argv[at + 1];
  if (home === undefined || home === "") return null;
  return { home, words: [...argv.slice(0, at), ...argv.slice(at + 2)] };
};

const forwardToRunner = (invocation: Invocation, print: (text: string) => void): number => {
  const forwardArgs =
    invocation.home === undefined
      ? [...invocation.words]
      : ["--home", invocation.home, ...invocation.words];
  const fail = (cause: unknown): number => {
    print(`error: ${errorText(cause)}\n`);
    return 1;
  };
  let bin: string;
  try {
    bin = resolveRunnerBinary();
  } catch (cause) {
    return fail(cause);
  }
  let res: ReturnType<typeof NodeChildProcess.spawnSync>;
  try {
    res = NodeChildProcess.spawnSync(bin, forwardArgs, { stdio: "inherit" });
  } catch (cause) {
    return fail(cause);
  }
  if (res.error !== undefined) return fail(res.error);
  return res.status === null ? 1 : res.status;
};

const main = async (
  argv: ReadonlyArray<string>,
  print: (text: string) => void,
): Promise<number> => {
  const invocation = parseArguments(argv);
  const [command, ...args] = invocation?.words ?? [];
  const wrongUse = (problem: string): number => {
    print(`error: ${problem}\n${USAGE}`);
    return 1;
  };
  const refused = (reason: string): number => {
    print(`refused: ${reason}\nNothing was changed.\n`);
    return 1;
  };
  const printChanged = (files: ReadonlyArray<string>): void => {
    for (const file of files) print(`changed ${file}\n`);
    if (files.length === 0) print("Nothing to change.\n");
  };
  if (invocation === null) return wrongUse("--home needs a folder");
  const { home } = invocation;
  try {
    switch (command) {
      case "inbox":
      case "resume":
        return forwardToRunner(invocation, print);
      case "setup": {
        if (args[0] !== undefined) return wrongUse(`setup does not take ${args[0]}`);
        const report = (await installer()).SetupHooks(home);
        if ("refusedBecause" in report) return refused(report.refusedBecause);
        printChanged(report.changedFiles);
        print(`wired: ${[...report.wiredAgents].join(", ")}\n`);
        return 0;
      }
      case "teardown": {
        if (args[0] !== undefined) return wrongUse(`teardown does not take ${args[0]}`);
        const report = (await installer()).TeardownHooks(home);
        if ("refusedBecause" in report) return refused(report.refusedBecause);
        printChanged(report.changedFiles);
        return 0;
      }
      case "check": {
        if (args[1] !== undefined) return wrongUse(`check does not take ${args[1]}`);
        const checkup = (await installer()).CheckHooks(args[0] ?? process.cwd(), home);
        for (const problem of checkup.problems) print(`problem: ${problem}\n`);
        for (const failure of checkup.recentFailures) print(`recent failure: ${failure}\n`);
        if (checkup.problems.length === 0) print("No problem found.\n");
        return checkup.problems.length === 0 ? 0 : 1;
      }
      case undefined:
      case "help":
      case "--help":
      case "-h":
        print(USAGE);
        return 0;
      default:
        return wrongUse(`unknown command ${command}`);
    }
  } catch (cause) {
    print(`error: ${errorText(cause)}\n`);
    return 1;
  }
};

process.exitCode = await main(process.argv.slice(2), (text) => process.stdout.write(text));
