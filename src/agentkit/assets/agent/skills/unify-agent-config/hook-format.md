# The unified hook format

The agentkit hook runner reads one rule file per hook. Your rules live in `~/.agentkit/hooks/<name>.json`, and a project's rules live in `<project root>/.agentkit/hooks/<name>.json`. The runner reads them at every hook call, so a new or changed rule needs no new setup and no new Codex trust.

`node <agentkit>/hooks/cli.ts setup` wires the three agents to the runner, `teardown` removes that wiring, and `check [cwd]` lists what stops the hooks of a folder from running. `<agentkit>` is a checkout of the agentkit repository. Its `hooks/hook-format.md` and `abstract/hooks.ts` are the full reference.

## A rule file

```json
{
  "events": ["PostTool"],
  "toolClasses": ["edit"],
  "command": ["file_size.py", "--max-kb", "20"],
  "agents": ["claude", "codex"],
  "timeoutSeconds": 20
}
```

| Key              | Meaning                                                                                                                         |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `events`         | One or more of the seven events below.                                                                                          |
| `command`        | The program and its arguments, as a list. No shell runs it.                                                                     |
| `toolClasses`    | Optional, and only when every event is `PreTool`, `PermissionRequest` or `PostTool`. Some of `shell`, `edit`, `read`, `mcp`, `unknown`. |
| `agents`         | Optional. Some of `claude`, `codex`, `agy`. Left out means all three.                                                           |
| `automated`      | Optional boolean. `true` runs only when `AGENTKIT_AUTOMATED` is `"1"`, `false` runs only otherwise. Left out means both.         |
| `timeoutSeconds` | Optional. Above 0 and at most 590. Left out means 10.                                                                           |

The file name without `.json` is the hook's name in the error log. The rules of one event run at the same time, and their answers are merged with the user's rules first, each folder's in the code point order of their names. Any other key, such as `tools`, `timeout`, `enabled` or `version`, makes the file invalid, and the runner skips it.

The runner takes a relative program with a folder part, such as `checks/size.py`, from the rule's folder. It takes a bare name from the rule's folder when the file is there, and from `PATH` otherwise. A leading `~/` is the home folder. It never looks in the agent's working folder.

## Events and the native hooks they replace

| Event               | Claude Code                              | Codex                                    | Antigravity (`agy`)                                    | The hook can                       |
| ------------------- | ---------------------------------------- | ---------------------------------------- | ------------------------------------------------------ | ---------------------------------- |
| `SessionStart`      | `SessionStart`, source `startup`, `clear` | the same                                | `SessionStart` of a new conversation                   | add context                        |
| `PromptSubmit`      | `UserPromptSubmit`                       | `UserPromptSubmit`                       | `PreInvocation` of a new prompt                        | refuse the prompt, or add context  |
| `PreTool`           | `PreToolUse`                             | `PreToolUse`                             | `PreToolUse`                                           | refuse the call                    |
| `PermissionRequest` | `PermissionRequest`                      | `PermissionRequest`                      | none                                                   | refuse the call                    |
| `PostTool`          | `PostToolUse`                            | `PostToolUse`                            | `PostToolUse` without an error                         | add context                        |
| `Stop`              | `Stop`                                   | `Stop`                                   | `Stop` with no more tool calls                         | make the agent go on               |
| `PostCompact`       | `SessionStart`, source `compact`         | the same                                 | `PreInvocation` after a compaction                     | add context                        |

A native `matcher` on tool names becomes `toolClasses`. A `shell`, `edit` or `read` event does not name the tool, so a hook whose matcher names some tools of such a class but not others *stays*. For a matcher on some `mcp` tools, the script checks `server` and `tool`; for some `unknown` tools, it checks `tool_name`.

On Claude Code, class `shell` also holds a `Monitor` call with a command. A native `Bash` matcher gets those calls at `PreToolUse` and `PermissionRequest`, so a hook on `Bash` there becomes a `shell` rule. At `PostToolUse` it does not get them, so a `PostToolUse` hook on `Bash` stays, unless its script also works when a `Monitor` command starts.

## What the script reads

One JSON object on stdin, with these fields and no others.

| Field                    | Events                               | Meaning                                                                         |
| ------------------------ | ------------------------------------ | ------------------------------------------------------------------------------- |
| `event`                  | all                                  | The unified event name.                                                         |
| `agent`                  | all                                  | `claude`, `codex` or `agy`.                                                     |
| `launch`                 | all                                  | `interactive-cli`, `headless-cli`, `acp`, `subagent`, `t3-thread` or `t3-delegate`. |
| `automated`              | all                                  | `true` when `AGENTKIT_AUTOMATED` is `"1"`, `false` otherwise.                   |
| `session_id`             | all                                  | The agent's id of the conversation.                                             |
| `t3_thread_id`           | all                                  | The T3 Code thread, when the runner found one.                                  |
| `transcript_path`        | all                                  | Absolute path to the conversation transcript file, when the agent reported one. |
| `cwd`                    | all                                  | The agent's working folder. The script starts there, or in a new empty read-only folder made for that run when that path does not exist or is not a folder. |
| `prompt`                 | PromptSubmit                         | The prompt text.                                                                |
| `tool_class`             | PreTool, PermissionRequest, PostTool | `shell`, `edit`, `read`, `mcp` or `unknown`.                                    |
| `command`                | the same, class `shell`              | The command line.                                                               |
| `files`                  | the same, class `edit`               | One `{file_path}` per file the call names.                                      |
| `file_path`              | the same, class `read`               | The file the call reads.                                                        |
| `server`, `tool`, `tool_input` | the same, class `mcp`          | The MCP server, its tool and the arguments.                                     |
| `tool_name`              | the same, class `unknown`            | The agent's own tool name.                                                      |
| `last_assistant_message` | Stop                                 | The model's last reply.                                                         |
| `stop_hook_active`       | Stop                                 | `true` when a Stop hook already made the agent go on in this turn.              |

Every path is absolute. `files` gives the paths that the event's tool input names, not the files' text. So it is the same at every event of one call, unless a hook in the agent's own file rewrote the input in between, as Claude Code and Codex allow at `PreToolUse`. A Codex patch names each file of its headers once, and a move names both paths.

`launch` says how the agent was started. `interactive-cli` is a terminal session and also the value when nothing else fits. `headless-cli` is a one-prompt run such as `claude -p`, `codex exec` or `agy -p`. `acp` is an editor through the Agent Client Protocol. `subagent` is a subagent the agent started. `t3-thread` is a T3 Code thread, and `t3-delegate` is a thread that a T3 Code agent delegated work to.

There is no `hook_event_name`, `tool_input` for non-MCP calls, `source`, `tool_response` or native payload. A script that reads them must change. Check `tool_class` and its fields instead of tool names.

## What the script answers

| The script                                                  | Meaning                      |
| ----------------------------------------------------------- | ---------------------------- |
| exits 0 and prints nothing, or `null`                       | No decision.                 |
| exits 2 with a reason on stderr                             | Block, with that reason.     |
| exits 0 and prints `{"decision": "block", "reason": "..."}` | Block.                       |
| exits 0 and prints `{"context": "..."}`                     | Give this text to the model. |

The object has exactly these keys. Claude Code's `hookSpecificOutput` shapes, `permissionDecision`, `additionalContext` and Codex's `decision.behavior` are not answers. A script that prints them must print the unified answer instead.

A block refuses the prompt on `PromptSubmit`, refuses the call on `PreTool` and `PermissionRequest`, and makes the agent go on at `Stop`. Only `SessionStart`, `PromptSubmit`, `PostTool` and `PostCompact` take context. The hooks of one event run at the same time. Any block wins, and the reasons are joined. Otherwise the contexts are joined; when the text exceeds the agent's inline limit (10,000 characters on Claude Code, 64,000 on Codex and Antigravity), the full text is written to a new file under `/tmp/agentkit-hook-context-<uid>/` with a handoff notice pointing to it.

A hook cannot approve a call, rewrite its input or ask the user, because not all three agents can do that. Such a hook stays in the agent's own file.

## When a hook fails

A run fails when the program cannot start, runs past its time limit, exits with a code other than 0 or 2, exits 2 with nothing on stderr, exits 0 with more than 1 MiB (1,048,576 bytes) on stdout, prints text that is not an answer, or gives an answer its event does not allow. Only the first 1 MiB of stderr is read. A failed run counts as no decision, and the other hooks still count.

Each failure adds a line to `~/.agentkit/state/errors.jsonl`. `check` prints the last five.

## Limits

- **Antigravity in T3 Code.** The runner supports the hook engine of the `agy` program. Set the Antigravity provider's binary path to `agy`, so that T3 Code runs it as `agy acp`.
- **Antigravity, automatic compaction.** After an automatic compaction the `PostCompact` text reaches the model one call late.
- **Codex trust.** Codex runs an entry only at the position it trusted. After you add an entry to `~/.codex/hooks.json` above the runner's entry, run `setup` again.
- **Other config folders.** A Claude Code with `CLAUDE_CONFIG_DIR`, or a Codex with `CODEX_HOME`, set to another folder does not run the hooks.
