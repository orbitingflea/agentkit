---
type: Reference
title: "Mistake guards and security boundaries"
description: "Which protections are best effort against honest mistakes, which ones hold against a deliberate attempt, and what counts as a defect in each."
tags: [safety, hooks, review]
sources:
  - id: hook-format
    resource: "../src/agentkit/assets/agent/skills/unify-agent-config/hook-format.md"
    title: "Hook format, when a hook fails"
  - id: memory-guard
    resource: "../hooks-rs/memory/src/policy.rs"
    title: "Memory write guard"
  - id: leak-guard
    resource: "../src/agentkit/chat/_leak_guard.py"
    title: "Outbound chat text check"
  - id: scrub
    resource: "../src/agentkit/agent/_scrub.py"
    title: "Secret masking"
  - id: git-wrapper
    resource: "../src/agentkit/review/_egress/git_wrapper.py"
    title: "Git wrapper for the push check"
  - id: push-args
    resource: "../src/agentkit/review/_egress/git_push_args.py"
    title: "Remote address check"
  - id: release-asset
    resource: "../src/agentkit/review/_egress/release_asset.py"
    title: "Large release asset inspection"
  - id: sandbox
    resource: "../src/agentkit/agent/_sandbox.py"
    title: "Sandbox mounts"
  - id: store-http
    resource: "../src/agentkit/_store_access/_http.py"
    title: "Store token check"
  - id: request
    resource: "User request of 2026-12-25 to separate best-effort agent guardrails from security boundaries"
    title: "User request of 2026-12-25"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-26T13:01:06+00:00
status: stable
---

# Mistake guards and security boundaries

agentkit has two kinds of protection. Both can refuse an action, but they promise different things.

- A **mistake guard** catches a common mistake of an honest agent, such as deleting a memory file directly. It is best effort. It compares a command, a path or a text with known patterns, often regular expressions, and lets everything else through.
- A **security boundary** stops an action even when someone tries to get around it. Something that the agent does not control enforces it, such as the kernel or a server that checks a token.

| | Mistake guard | Security boundary |
| --- | --- | --- |
| Works against | An honest mistake | A deliberate attempt |
| Input that it does not recognize | Goes through | Is refused |
| A way around it | Expected | A defect |
| Can protect data or permissions on its own | No | Yes, within its stated limits |

## Examples of mistake guards

- **Memory write guard.** It blocks a shell command such as `rm`, `sed -i` or `>` when a path inside the memory pool stands in it. It does not parse the shell: a path in a variable, or a write behind `sudo` or inside a script, goes through.[^memory-guard]
- **Chat text check.** It refuses an outgoing message that looks like a dump of environment variables or contains a known token format.[^leak-guard]
- **Secret masking.** It replaces the literal secret and its JSON-escaped form in outputs and logs. Any other encoding of the secret stays readable.[^scrub]
- **Push privacy check.** It runs only when the agent starts the `git` wrapper,[^git-wrapper] and it decides from the address of the remote whether to check the push.[^push-args]
- **GitHub write proxy.** It checks only the requests that a client sends to its socket. For a release asset above 16 MiB it checks the name, size, hash and archive member names, and [not the content](review.md#github-write-proxy).[^release-asset]
- **Your own `PreTool` hooks.** A hook that crashes or runs out of time counts as no decision, and the tool call goes ahead.[^hook-format]
- **Tool allowlist.** `AllowlistTools` depends on the settings of each agent CLI and leaves [some tools open](agent.md#limits-of-the-tool-allowlist).

## Examples of security boundaries

- **Files in a `SandboxWorkspace`.** The run sees only the files that are mounted into it, and your workspace mounts are read-only. This boundary does not cover the network, which stays open.[^sandbox]
- **Artifact store access.** The server refuses an artifact request without a token that it issued.[^store-http]

## What counts as a defect

An input that gets past a mistake guard is not a defect by itself. "It does not catch this form" is therefore not a useful review finding.[^request] A new pattern for each such form adds code, can block legitimate work, and still leaves other forms open.

A mistake guard has a defect in these cases:

- It blocks legitimate work.
- It misses the plain, everyday form of the mistake that it is there to catch.
- A page, a message or other code treats it as a security boundary.

For a security boundary, one way around it is a defect. A protection that must hold against a deliberate attempt needs a security boundary, because more patterns do not turn a mistake guard into one.

[^hook-format]: Hook format, when a hook fails
[^memory-guard]: Memory write guard
[^leak-guard]: Outbound chat text check
[^scrub]: Secret masking
[^git-wrapper]: Git wrapper for the push check
[^push-args]: Remote address check
[^release-asset]: Large release asset inspection
[^sandbox]: Sandbox mounts
[^store-http]: Store token check
[^request]: User request of 2026-12-25
