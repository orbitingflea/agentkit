import { describe, expect, it } from "vitest";

import type { Agent } from "../abstract/hooks.ts";
import type { Op } from "./findings.ts";
import { guardWrites, type GuardedItem, type WriteBounds, type Zone } from "./guard.ts";
import { makeLink, useTempFolder, writeFile } from "./tests/kit.ts";

const NodeFS = process.getBuiltinModule("node:fs");
const NodePath = process.getBuiltinModule("node:path");

const tempFolder = useTempFolder();

const fixItem = (zone: Zone, path: string, op: Op): GuardedItem => ({
  zone,
  item: { level: "fix", kind: "skills", agent: "claude", path, text: `fix ${path}`, op },
});

const linkFix = (path: string, zone: Zone = "agents"): GuardedItem =>
  fixItem(zone, path, { op: "link", path, text: "/canonical/target" });

const unlinkFix = (path: string, zone: Zone = "agents"): GuardedItem =>
  fixItem(zone, path, { op: "unlink", path, text: "/canonical/target" });

const emptyBounds = (overrides: Partial<WriteBounds> = {}): WriteBounds => ({
  sources: [],
  readOnly: new Map<string, Agent>(),
  root: null,
  ...overrides,
});

describe("guardWrites indexed ancestor checks", () => {
  it("reports the earliest matching entry in bounds.sources regardless of nesting order", () => {
    const dir = tempFolder("agentkit-guard-src-order-");
    const parent = NodePath.join(dir, "skills");
    const child = NodePath.join(parent, "alpha");
    const target = NodePath.join(child, "SKILL.md");
    NodeFS.mkdirSync(child, { recursive: true });

    const childFirst = emptyBounds({ sources: [child, parent, child] });
    const parentFirst = emptyBounds({ sources: [parent, child] });

    const [resChildFirst] = guardWrites([linkFix(target)], { materialize: childFirst, agents: childFirst });
    const [resParentFirst] = guardWrites([linkFix(target)], { materialize: parentFirst, agents: parentFirst });

    expect(resChildFirst).toEqual(
      expect.objectContaining({ level: "conflict", text: `it is in the canonical ${child}; sync never writes there` }),
    );
    expect(resParentFirst).toEqual(
      expect.objectContaining({ level: "conflict", text: `it is in the canonical ${parent}; sync never writes there` }),
    );
  });

  it("reports the earliest matching entry in bounds.readOnly insertion order", () => {
    const dir = tempFolder("agentkit-guard-ro-order-");
    const parent = NodePath.join(dir, "shared");
    const child = NodePath.join(parent, "nested");
    const target = NodePath.join(child, "alpha");
    NodeFS.mkdirSync(child, { recursive: true });

    const childFirst = emptyBounds({
      readOnly: new Map<string, Agent>([
        [child, "codex"],
        [parent, "agy"],
      ]),
    });
    const parentFirst = emptyBounds({
      readOnly: new Map<string, Agent>([
        [parent, "agy"],
        [child, "codex"],
      ]),
    });

    const [resChildFirst] = guardWrites([linkFix(target)], { materialize: childFirst, agents: childFirst });
    const [resParentFirst] = guardWrites([linkFix(target)], { materialize: parentFirst, agents: parentFirst });

    expect(resChildFirst).toEqual(
      expect.objectContaining({ level: "conflict", text: `Codex also reads skills in ${child}, where sync writes nothing` }),
    );
    expect(resParentFirst).toEqual(
      expect.objectContaining({ level: "conflict", text: `agy also reads skills in ${parent}, where sync writes nothing` }),
    );
  });

  it("breaks multi-condition write conflicts by earliest accepted write", () => {
    const dir = tempFolder("agentkit-guard-tiebreak-");
    const top = NodePath.join(dir, "a");
    const nested = NodePath.join(top, "b", "c");
    const otherNested = NodePath.join(top, "b", "d");
    NodeFS.mkdirSync(NodePath.join(top, "b"), { recursive: true });
    const bounds = emptyBounds();
    const zones = { materialize: bounds, agents: bounds };

    const descendantFirst = guardWrites([linkFix(nested), unlinkFix(top), linkFix(top)], zones);
    expect(descendantFirst[0]?.level).toBe("fix");
    expect(descendantFirst[1]?.level).toBe("fix");
    expect(descendantFirst[2]).toEqual(
      expect.objectContaining({ level: "conflict", text: `${nested}, which sync also writes, is below it` }),
    );

    const exactFirst = guardWrites([unlinkFix(top), linkFix(nested), linkFix(top)], zones);
    expect(exactFirst[0]?.level).toBe("fix");
    expect(exactFirst[1]?.level).toBe("fix");
    expect(exactFirst[2]).toEqual(
      expect.objectContaining({ level: "conflict", text: `the same file as ${top}, which sync also writes` }),
    );

    const multipleDescendants = guardWrites([linkFix(nested), linkFix(otherNested), linkFix(top)], zones);
    expect(multipleDescendants[2]).toEqual(
      expect.objectContaining({ level: "conflict", text: `${nested}, which sync also writes, is below it` }),
    );

    const unlinkDescendant = guardWrites([unlinkFix(nested), linkFix(top)], zones);
    expect(unlinkDescendant[1]).toEqual(
      expect.objectContaining({ level: "conflict", text: `${nested}, which sync also writes, is below it` }),
    );
  });

  it("preserves path-boundary, case, symlink, rejected-write, and per-zone semantics", () => {
    const dir = tempFolder("agentkit-guard-semantics-");
    const realTarget = NodePath.join(dir, "real");
    const linkedTarget = NodePath.join(dir, "linked");
    const blocked = NodePath.join(dir, "blocked");
    NodeFS.mkdirSync(realTarget, { recursive: true });
    NodeFS.mkdirSync(blocked, { recursive: true });
    writeFile(NodePath.join(realTarget, "settings.json"), "{}\n");
    makeLink(realTarget, linkedTarget);

    const matBounds = emptyBounds({ sources: [blocked] });
    const agentBounds = emptyBounds();
    const zones = { materialize: matBounds, agents: agentBounds };

    const result = guardWrites(
      [
        linkFix(NodePath.join(dir, "ab")),
        linkFix(NodePath.join(dir, "abc")),
        linkFix(NodePath.join(dir, "Alpha")),
        linkFix(NodePath.join(dir, "alpha")),
        linkFix(blocked, "materialize"),
        linkFix(NodePath.join(blocked, "child"), "agents"),
        fixItem("agents", NodePath.join(linkedTarget, "settings.json"), {
          op: "file",
          change: {
            kind: "write",
            path: NodePath.join(linkedTarget, "settings.json"),
            before: "{}\n",
            content: '{"ok":true}\n',
            why: "update settings",
          },
        }),
        linkFix(NodePath.join(realTarget, "settings.json"), "agents"),
      ],
      zones,
    );

    expect(result.slice(0, 4).every((entry) => entry.level === "fix")).toBe(true);
    expect(result[4]).toEqual(
      expect.objectContaining({ level: "conflict", text: `it is in the canonical ${blocked}; sync never writes there` }),
    );
    expect(result[5]?.level).toBe("fix");
    expect(result[6]).toEqual(
      expect.objectContaining({
        level: "fix",
        op: expect.objectContaining({
          op: "file",
          change: expect.objectContaining({ path: NodePath.join(realTarget, "settings.json") }),
        }),
      }),
    );
    expect(result[7]).toEqual(
      expect.objectContaining({
        level: "conflict",
        text: `the same file as ${NodePath.join(linkedTarget, "settings.json")}, which sync also writes`,
      }),
    );
  });

  it("matches root '/' as a strict ancestor and ignores empty string entries", () => {
    const dir = tempFolder("agentkit-guard-root-prefix-");
    const target = NodePath.join(dir, "child");

    const rootSource = emptyBounds({ sources: ["/"] });
    const [resSource] = guardWrites([linkFix(target)], { materialize: rootSource, agents: rootSource });
    expect(resSource).toEqual(
      expect.objectContaining({
        level: "conflict",
        text: "it is in the canonical /; sync never writes there",
      }),
    );

    const rootReadOnly = emptyBounds({ readOnly: new Map<string, Agent>([["/", "codex"]]) });
    const [resReadOnly] = guardWrites([linkFix(target)], { materialize: rootReadOnly, agents: rootReadOnly });
    expect(resReadOnly).toEqual(
      expect.objectContaining({
        level: "conflict",
        text: "Codex also reads skills in /, where sync writes nothing",
      }),
    );

    const emptySource = emptyBounds({ sources: [""] });
    const [resEmpty] = guardWrites([linkFix(target)], { materialize: emptySource, agents: emptySource });
    expect(resEmpty?.level).toBe("fix");
  });
});
