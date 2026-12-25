import {
  errorText,
  isObject,
  type JsonObject,
  realPath,
} from "../shapes.ts";
import { repeatedStateKey } from "./codexToml.ts";
import {
  codexHandlerPositions,
  codexTrustHash,
  codexTrustProblem,
  type HandlerPosition,
  withCodexTrust,
} from "./codexTrust.ts";
import { jsonTextLike, parseJsonObject, sameJson } from "./jsonText.ts";
import {
  AGY_HOOK_NAME,
  agyShims,
  commandsIn,
  NATIVE_EVENTS,
  runnerWords,
  shimGroup,
  shimHandlerForms,
  startsRunner,
  withShimGroups,
} from "./shims.ts";
import { createSnapshots, type Snapshots, snapshotText } from "./snapshot.ts";
import {
  type ChangePlan,
  type FileWrite,
  hookFilesOf,
  type HookTarget,
  runnerOf,
  type WiringProblem,
} from "./targets.ts";

const NodePath = process.getBuiltinModule("node:path");

/**
 * Every change of the targets' hook files that wires them to the one runner of the home folder, or with
 * `remove` takes our part out of them again. planRunner plans the runner itself.
 */
export const planHookWiring = (
  home: string,
  targets: ReadonlyArray<HookTarget>,
  remove = false,
  files: Snapshots = createSnapshots(),
): ChangePlan => {
  const runner = runnerOf(home);
  const changes: Array<FileWrite> = [];
  const problems: Array<WiringProblem> = [];
  const problemAt = (path: string, text: string, line = `${path}: ${text}`): void => {
    problems.push({ path, text, line });
  };
  const verb = remove ? "remove" : "add";

  const editJsonFile = (
    file: string,
    label: string,
    edit: (current: JsonObject) => JsonObject,
  ): { readonly before: JsonObject; readonly after: JsonObject } | null => {
    const snap = files.read(file);
    if (snap.state === "blocked") {
      problemAt(file, snap.problem);
      return null;
    }
    const text = snap.state === "file" ? snapshotText(snap) : null;
    try {
      const before = parseJsonObject(text) ?? {};
      const after = edit(before);
      if (!sameJson(before, after)) {
        changes.push({
          path: file,
          kind: "write",
          before: text,
          content: jsonTextLike(after, text),
          why: `${verb} the ${label} hook entries`,
        });
      }
      return { before, after };
    } catch (cause) {
      problemAt(file, errorText(cause));
      return null;
    }
  };

  const editEventLists =
    (agent: "claude" | "codex") =>
    (current: JsonObject): JsonObject => {
      if (current.hooks !== undefined && !isObject(current.hooks)) {
        throw new Error('"hooks" is not an object');
      }
      const events = withShimGroups(current.hooks ?? {}, runner, agent, remove);
      if (sameJson(events, current.hooks ?? {})) return current;
      if (Object.keys(events).length > 0) return { ...current, hooks: events };
      const { hooks: _hooks, ...rest } = current;
      return rest;
    };

  // Targets of one agent can reach one file through links. Such a file is planned once, except for Codex:
  // it keys trust by the path it reads, so two Codex targets would each drop the trust of the other.
  const plannedBy = new Map<string, HookTarget>();
  const firstToPlan = (target: HookTarget, targetFiles: ReadonlyArray<string>): boolean => {
    if (targets.filter((other) => other.agent === target.agent).length < 2) return true;
    let first = true;
    for (const file of targetFiles) {
      const snap = files.read(file);
      if (snap.state === "blocked") {
        problemAt(file, snap.problem);
        return false;
      }
      const key = `${target.agent}:${snap.landing}`;
      const other = plannedBy.get(key);
      if (other === undefined) {
        plannedBy.set(key, target);
        continue;
      }
      first = false;
      if (target.agent === "codex") {
        problemAt(
          file,
          `the Codex homes ${other.dir} and ${target.dir} share this file, so Codex cannot trust the entries of both`,
        );
      }
    }
    return first;
  };

  const wireCodex = (dir: string, viaCodexHome: boolean, trustDir?: string): void => {
    const hooksFile = NodePath.join(dir, "hooks.json");
    const configFile = NodePath.join(dir, "config.toml");
    let trustFile = hooksFile;
    if (trustDir !== undefined) {
      trustFile = NodePath.join(trustDir, "hooks.json");
    } else if (viaCodexHome) {
      try {
        trustFile = NodePath.join(realPath(dir), "hooks.json");
      } catch (cause) {
        problemAt(dir, errorText(cause));
        return;
      }
    }
    const edited = editJsonFile(hooksFile, "Codex", editEventLists("codex"));
    if (edited === null) return;
    const positions = (file: JsonObject): ReadonlyArray<HandlerPosition> =>
      codexHandlerPositions(isObject(file.hooks) ? file.hooks : {}, trustFile, runner);
    const configSnap = files.read(configFile);
    if (configSnap.state === "blocked") {
      problemAt(configFile, configSnap.problem);
      return;
    }
    const configBefore = configSnap.state === "file" ? snapshotText(configSnap) : null;
    const configText = configBefore ?? "";
    const before = positions(edited.before);
    // An entry of ours as it stands is ours too, such as one that the user edited and Codex trusted again.
    const ourHashes = new Set([
      ...runnerWords(runner).flatMap((word) =>
        NATIVE_EVENTS.codex.flatMap((nativeEvent) =>
          shimHandlerForms(word, "codex", nativeEvent).map((handler) =>
            codexTrustHash(nativeEvent, shimGroup(word, "codex", nativeEvent), handler),
          ),
        ),
      ),
      ...before.flatMap((position) => position.hash ?? []),
    ]);
    // Without our entries there is no trust of ours to take out, so the other form can stay.
    const mustEditTrust = !remove || before.some((position) => position.hash !== null);
    const trustProblem = mustEditTrust ? codexTrustProblem(configText) : null;
    if (trustProblem !== null) problemAt(configFile, trustProblem);
    const nextConfig = withCodexTrust(configText, before, positions(edited.after), ourHashes);
    if (nextConfig === configText) return;
    const repeated = repeatedStateKey(nextConfig);
    if (repeated === null) {
      changes.push({
        path: configFile,
        kind: "write",
        before: configBefore,
        content: nextConfig,
        why: remove
          ? "remove the Codex trust tables of the hook entries"
          : "trust the Codex hook entries",
      });
    } else {
      problemAt(
        configFile,
        `the change would write two trust tables [hooks.state.${JSON.stringify(repeated)}]`,
      );
    }
  };

  const wireAgy = (dir: string): void => {
    const shims = agyShims(runner);
    editJsonFile(NodePath.join(dir, "config", "hooks.json"), "Antigravity", (current) => {
      const { [AGY_HOOK_NAME]: group, ...rest } = current;
      if (group === undefined) return remove ? current : { ...current, [AGY_HOOK_NAME]: shims };
      const commands = commandsIn(group);
      const ours = commands.filter((command) => startsRunner(command, runner, "agy")).length;
      if (ours === 0 && remove) return current;
      if (ours === 0 || ours < commands.length) {
        throw new Error(
          `the hook named "${AGY_HOOK_NAME}" holds entries that setup did not write; give them another name`,
        );
      }
      return remove ? rest : { ...rest, [AGY_HOOK_NAME]: shims };
    });
  };

  for (const target of targets) {
    if (!firstToPlan(target, hookFilesOf(target))) continue;
    if (target.agent === "claude") {
      editJsonFile(NodePath.join(target.dir, "settings.json"), "Claude", editEventLists("claude"));
    } else if (target.agent === "codex") {
      wireCodex(target.dir, target.viaCodexHome, target.trustDir);
    } else {
      wireAgy(target.dir);
    }
  }

  return { changes, problems };
};
