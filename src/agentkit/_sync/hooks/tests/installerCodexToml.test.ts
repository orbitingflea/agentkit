import { describe, expect, it } from "vitest";

import {
  ALL_AGENT_SET as ALL_AGENTS,
  type InstallerHome as Home,
  codexTrustHash,
  foreignHandler,
  json,
  makeInstallerHome,
  takeCodexContextLimitOut,
  useTempFolder,
} from "./kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");

const tempFolder = useTempFolder();
const makeHome = (prefix?: string) => makeInstallerHome(tempFolder, prefix);

describe("SetupHooks (Codex trust and TOML)", () => {
  it("replaces Codex entries that set no context limit, and their trust", () => {
    const sandbox = makeHome();
    sandbox.setup();
    takeCodexContextLimitOut(sandbox);
    const old = sandbox.readJson(sandbox.files.codexHooks);
    const addedLater = { hooks: [foreignHandler("/opt/guards/added_later.py")] };
    old.hooks.UserPromptSubmit.push(addedLater);
    NodeFS.writeFileSync(sandbox.files.codexHooks, json(old));
    NodeFS.appendFileSync(
      sandbox.files.codexConfig,
      `\n${sandbox.stateKey("user_prompt_submit:1:0")}\ntrusted_hash = "sha256:dddd"\nenabled = true\n`,
    );
    const oldConfig = sandbox.read(sandbox.files.codexConfig);
    const trustTables = (config: string) => config.match(/^\[hooks\.state\./gm)?.length;
    const oldHash = (nativeEvent: string) =>
      codexTrustHash(nativeEvent, old.hooks[nativeEvent][0], old.hooks[nativeEvent][0].hooks[0]);
    expect(oldConfig).toContain(oldHash("SessionStart"));

    expect(sandbox.setup()).toMatchObject({
      changedFiles: [sandbox.files.codexHooks, sandbox.files.codexConfig],
    });

    const codex = sandbox.readJson(sandbox.files.codexHooks);
    const ours = (nativeEvent: string) => ({
      type: "command",
      command: `${sandbox.runner} run codex ${nativeEvent}`,
      timeout: 600,
      additionalContextLimit: 0,
    });
    expect(codex.hooks.SessionStart).toEqual([
      { matcher: "startup|clear|compact|resume", hooks: [ours("SessionStart")] },
    ]);
    expect(codex.hooks.UserPromptSubmit).toEqual([
      addedLater,
      { hooks: [ours("UserPromptSubmit")] },
    ]);
    const config = sandbox.read(sandbox.files.codexConfig);
    expect(config).toContain(
      `${sandbox.stateKey("user_prompt_submit:0:0")}\ntrusted_hash = "sha256:dddd"`,
    );
    expect(config).toContain(
      `${sandbox.stateKey("user_prompt_submit:1:0")}\ntrusted_hash = "${codexTrustHash(
        "UserPromptSubmit",
        codex.hooks.UserPromptSubmit[1],
        ours("UserPromptSubmit"),
      )}"`,
    );
    for (const nativeEvent of ["SessionStart", "UserPromptSubmit", "PostToolUse"]) {
      expect(config).not.toContain(oldHash(nativeEvent));
    }
    expect(trustTables(config)).toBe(trustTables(oldConfig));
    expect(sandbox.setup()).toMatchObject({ changedFiles: [] });
  });

  it("moves its trust table when another entry is put before it", () => {
    const sandbox = makeHome();
    sandbox.setup();
    const codex = sandbox.readJson(sandbox.files.codexHooks);
    codex.hooks.Stop.unshift({ hooks: [foreignHandler("/opt/guards/new_first.py")] });
    NodeFS.writeFileSync(sandbox.files.codexHooks, json(codex));

    sandbox.setup();

    const config = sandbox.read(sandbox.files.codexConfig);
    const ourHash = codexTrustHash("Stop", codex.hooks.Stop[2], codex.hooks.Stop[2].hooks[0]);
    expect(config).toContain(`${sandbox.stateKey("stop:2:0")}\ntrusted_hash = "${ourHash}"`);
    expect(config).not.toContain(`${sandbox.stateKey("stop:1:0")}\ntrusted_hash = "${ourHash}"`);
    expect(config.split(ourHash)).toHaveLength(2);
  });

  /**
   * Gives the runner's UserPromptSubmit entry a timeout of 30 with its trust table holding `trust`, and puts a
   * trusted entry of another program after it.
   */
  const editRunnerEntryBeforeAnother = (sandbox: Home, trust: (editedHash: string) => string) => {
    sandbox.setup();
    const codex = sandbox.readJson(sandbox.files.codexHooks);
    const [group] = codex.hooks.UserPromptSubmit;
    const ours = group.hooks[0];
    const edited = { ...ours, timeout: 30 };
    group.hooks[0] = edited;
    codex.hooks.UserPromptSubmit.push({ hooks: [foreignHandler("/opt/guards/added_later.py")] });
    NodeFS.writeFileSync(sandbox.files.codexHooks, json(codex));
    const editedHash = codexTrustHash("UserPromptSubmit", group, edited);
    const config = sandbox
      .read(sandbox.files.codexConfig)
      .replace(codexTrustHash("UserPromptSubmit", group, ours), trust(editedHash));
    NodeFS.writeFileSync(
      sandbox.files.codexConfig,
      `${config}\n${sandbox.stateKey("user_prompt_submit:1:0")}\ntrusted_hash = "sha256:dddd"\nenabled = true\n`,
    );
    return editedHash;
  };

  const trustTableKeys = (config: string): ReadonlyArray<string> =>
    config.match(/^\[hooks\.state\..*\]$/gm) ?? [];

  it.each([
    { operation: "setup", tables: ["user_prompt_submit:0:0", "user_prompt_submit:1:0"] },
    { operation: "teardown", tables: ["user_prompt_submit:0:0"] },
  ] as const)(
    "$operation leaves one trust table per key when a runner entry that Codex trusted again was edited",
    ({ operation, tables }) => {
      const sandbox = makeHome();
      const editedHash = editRunnerEntryBeforeAnother(sandbox, (hash) => hash);

      sandbox[operation]();

      const config = sandbox.read(sandbox.files.codexConfig);
      expect(new Set(trustTableKeys(config)).size).toBe(trustTableKeys(config).length);
      expect(trustTableKeys(config).filter((key) => key.includes(":user_prompt_submit:"))).toEqual(
        tables.map(sandbox.stateKey),
      );
      expect(config).toContain(
        `${sandbox.stateKey("user_prompt_submit:0:0")}\ntrusted_hash = "sha256:dddd"`,
      );
      expect(config).not.toContain(editedHash);
    },
  );

  it("refuses a change that would leave two Codex trust tables under one key", () => {
    const sandbox = makeHome();
    editRunnerEntryBeforeAnother(sandbox, () => "sha256:eeee");
    const start = sandbox.tree();

    expect(sandbox.setup()).toEqual({
      refusedBecause: `${sandbox.files.codexConfig}: the change would write two trust tables [hooks.state."${sandbox.files.codexHooks}:user_prompt_submit:0:0"]`,
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it.each([
    ["indentation and a comment", (key: string) => `  [hooks.state.${key}]  # trusted by hand`],
    ["spaces inside the brackets", (key: string) => `[ hooks . state . ${key} ]`],
    ["quoted table names", (key: string) => `["hooks".'state'.${key}]`],
    ["a literal key", (key: string) => `[hooks.state.'${JSON.parse(key)}']`],
    ["an escaped key", (key: string) => `[hooks.state.${key.replace("/", "\\u002F")}]`],
    ["a carriage return", (key: string) => `[hooks.state.${key}]\r`],
  ] as const)("knows its trust tables when their headers have %s", (_form, header) => {
    const sandbox = makeHome();
    const reformat = (config: string) =>
      config
        .split("\n")
        .map((line) => {
          const key = /^\[hooks\.state\.(".*")\]$/.exec(line)?.[1];
          return key === undefined
            ? line.replace(/^(trusted_hash|enabled) /, "  $1 ")
            : header(key);
        })
        .join("\n");
    const start = reformat(sandbox.read(sandbox.files.codexConfig));
    sandbox.setup();
    const setUp = reformat(sandbox.read(sandbox.files.codexConfig));
    expect(setUp.split("[").length).toBe(start.split("[").length + 6);
    NodeFS.writeFileSync(sandbox.files.codexConfig, setUp);

    expect(sandbox.setup()).toMatchObject({ changedFiles: [] });

    sandbox.teardown();
    expect(sandbox.read(sandbox.files.codexConfig)).toBe(start);
  });

  it.each([
    '[hooks.state]\n"/some/hooks.json:stop:0:0" = { trusted_hash = "sha256:eeee", enabled = true }\n',
    "[hooks]\nstate = {}\n",
    'hooks = { state = {} }\n\n[projects."/work/project"]\ntrust_level = "trusted"\n',
    'hooks.state."/some/hooks.json:stop:0:0".enabled = true\n',
  ])("refuses a Codex config that keeps hook trust in a form it cannot edit: %j", (config) => {
    const sandbox = makeHome();
    NodeFS.writeFileSync(sandbox.files.codexConfig, config);
    const start = sandbox.tree();

    expect(sandbox.setup()).toEqual({
      refusedBecause: `${sandbox.files.codexConfig}: it keeps hook trust outside [hooks.state."<key>"] tables, a form that cannot be edited here`,
    });
    expect(sandbox.tree()).toEqual(start);
    expect(sandbox.teardown()).toEqual({ changedFiles: [] });
    expect(sandbox.tree()).toEqual(start);
  });

  it("sets up next to hook settings of Codex that are not trust", () => {
    const sandbox = makeHome();
    NodeFS.writeFileSync(
      sandbox.files.codexConfig,
      "[features]\nhooks = true\n\n[hooks]\nnotify = true\n\n[hooks.state]\n",
    );

    expect(sandbox.setup()).toMatchObject({ wiredAgents: ALL_AGENTS });
  });

  it.each(['"""', "'''"])(
    "keeps a Codex multiline %s string whose lines look like trust tables",
    (quote) => {
      const sandbox = makeHome();
      NodeFS.writeFileSync(sandbox.files.codexConfig, "");
      sandbox.setup();
      const ourTables = sandbox.read(sandbox.files.codexConfig).trimEnd();
      sandbox.teardown();
      const config = [
        `developer_instructions = ${quote}`,
        ourTables,
        "hooks = {}",
        `${quote}`,
        'model = "some-model"',
        "",
      ].join("\n");
      NodeFS.writeFileSync(sandbox.files.codexConfig, config);

      expect(sandbox.setup()).toMatchObject({ wiredAgents: ALL_AGENTS });
      expect(sandbox.read(sandbox.files.codexConfig).startsWith(config)).toBe(true);
      sandbox.teardown();
      expect(sandbox.read(sandbox.files.codexConfig)).toBe(config);
    },
  );

  /** The trust tables that SetupHooks writes into an empty Codex config, without its last newline. */
  const ourTrustTables = (sandbox: ReturnType<typeof makeHome>): string => {
    NodeFS.writeFileSync(sandbox.files.codexConfig, "");
    sandbox.setup();
    const tables = sandbox.read(sandbox.files.codexConfig).trimEnd();
    sandbox.teardown();
    return tables;
  };

  it("keeps the comments after its Codex trust tables, and finds nothing to set up", () => {
    const sandbox = makeHome();
    const rest = '# the docs server, kept by hand\n\n[mcp_servers.docs]\ncommand = "docs-server"\n';
    NodeFS.writeFileSync(sandbox.files.codexConfig, `${ourTrustTables(sandbox)}\n${rest}`);
    sandbox.setup();
    const setUp = sandbox.read(sandbox.files.codexConfig);

    expect(setUp.endsWith(`\n${rest}`)).toBe(true);
    expect(sandbox.check().problems).toEqual([]);
    expect(sandbox.setup()).toEqual({ changedFiles: [], wiredAgents: ALL_AGENTS });
    sandbox.teardown();
    expect(sandbox.read(sandbox.files.codexConfig)).toBe(rest);
  });

  it("reads Codex trust tables whose keys are quoted, and leaves one table per entry", () => {
    const sandbox = makeHome();
    const quoted = ourTrustTables(sandbox)
      .replaceAll("trusted_hash =", '"trusted_hash" =')
      .replaceAll("enabled =", "'enabled' =");
    NodeFS.writeFileSync(sandbox.files.codexConfig, `${quoted}\n`);

    expect(sandbox.setup()).toMatchObject({ wiredAgents: ALL_AGENTS });
    expect(sandbox.read(sandbox.files.codexConfig)).toBe(`${quoted}\n`);
    sandbox.teardown();
    expect(sandbox.read(sandbox.files.codexConfig)).toBe("");
  });

  it.each([
    ['a multiline string', 'developer_instructions = """\nnever closed\n'],
    ["an array", "notes = [\n  'never closed',\n"],
  ])("refuses a Codex config that ends inside %s", (_what, config) => {
    const sandbox = makeHome();
    NodeFS.writeFileSync(sandbox.files.codexConfig, config);
    const start = sandbox.tree();

    expect(sandbox.setup()).toEqual({
      refusedBecause: `${sandbox.files.codexConfig}: it ends inside a multiline string or an array`,
    });
    expect(sandbox.tree()).toEqual(start);
  });

  it("reads a line of a multiline array as a value, also when it looks like a table header", () => {
    const sandbox = makeHome();
    const config = 'matrix = [\n  ["hooks"]\n]\nstate = "kept"\n';
    NodeFS.writeFileSync(sandbox.files.codexConfig, config);

    expect(sandbox.setup()).toMatchObject({ wiredAgents: ALL_AGENTS });
    expect(sandbox.read(sandbox.files.codexConfig).startsWith(config)).toBe(true);
    sandbox.teardown();
    expect(sandbox.read(sandbox.files.codexConfig)).toBe(config);
  });
});
