# How to write a hook

A hook is one rule file and the command it names. Run `agentkit sync` to install the runner and register enabled modules. `agentkit hooks check` reports setup problems. The runner reads the rules on each event.

## A rule file

Each `<name>.json` file directly in a hooks folder is one rule, a `HookRule`. The runner reads hooks from enabled modules, `<source>/hooks/` for each folder listed in `~/.agentkit/config.json` `"sources"` plus `~/.agentkit/hooks/`, and a project's hooks live in `<project folder>/.agentkit/hooks/`. Duplicate user hook names across user folders are skipped and reported as conflicts; hook names in `config.json` `"disabledHooks"` are skipped. Files in subfolders and files with another ending are not rules. A link to a file counts.

```json
{
  "events": ["PostTool"],
  "toolClasses": ["edit"],
  "command": ["file_size.py", "--max-kb", "20"],
  "agents": ["claude", "codex"],
  "timeoutSeconds": 20
}
```

| Key              | Meaning                                                                                                                                                       |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `events`         | One or more of `SessionStart`, `PromptSubmit`, `PreTool`, `PermissionRequest`, `PostTool`, `Stop`, `PostCompact`.                                             |
| `command`        | The program and its arguments, as a list. No shell runs it.                                                                                                   |
| `toolClasses`    | Optional, and only when every event is `PreTool`, `PermissionRequest` or `PostTool`. Some of `shell`, `edit`, `read`, `mcp`, `unknown`. Left out means all. |
| `agents`         | Optional. Some of `claude`, `codex`, `agy`. Left out means all three.                                                                                         |
| `automated`      | Optional. `true` or `false`. Matches only events with the same `automated` value. Left out means both.                                                        |
| `timeoutSeconds` | Optional. Above 0 and at most 590. Left out means 10.                                                                                                         |

The runner looks up the program, `command[0]`, as follows. It never looks in the agent's working folder.

- An absolute path is used as it is.
- A relative path with a folder part, such as `checks/size.py` or `./size.py`, is taken from the hooks folder of the rule file.
- A bare name is taken from the hooks folder of the rule file when it is there, and from `PATH` when it is not. The names that `agentkit-hooks-runner inspect --json` lists under `builtInPrograms` run inside the runner, so they are not looked up on `PATH`.
- A leading `~` or `~/` in the program or an argument is the home folder.

A file is invalid when it is not a JSON object, a list is empty, a value is not one of those above, `command[0]` is empty, or it has a key that is not in the table. `tools`, `timeout`, `enabled`, `version` and `hooks` are such keys. An invalid file is skipped, and the other files of the folder still run. The runner writes one line for it to `~/.agentkit/state/errors.jsonl` when a session starts, and `check` lists it.

The name of the file is the name of the hook in the error log. The rules of one folder take effect in the order of their names, compared by Unicode code point. So `10` comes before `9`, and `B` before `a`.

## Events

| Event               | When it fires                                                       | What the hook can do                                               |
| ------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `SessionStart`      | A conversation starts, is cleared, or is resumed.                   | Give text to the model before its first call.                      |
| `PromptSubmit`      | You send a prompt.                                                  | Give text to the model with this prompt, or refuse the prompt.     |
| `PreTool`           | Before a tool call runs.                                            | Refuse the call. The model reads the reason.                       |
| `PermissionRequest` | The agent is about to ask you to approve a tool call.               | Refuse the call, so the agent does not ask you.                    |
| `PostTool`          | After a tool call that succeeded.                                   | Give text to the model in the same turn, before its next call.     |
| `Stop`              | The agent is about to end its turn.                                 | Make the agent go on. The model reads the reason.                  |
| `PostCompact`       | The conversation was compacted (summarized to save context).        | Give text to the model before its first call after the compaction. |

`PermissionRequest` fires on Claude Code and Codex only. Antigravity has no such hook, so a rule for it never runs there. It fires after `PreTool` for the same call, and only when the agent would ask you.

## What a hook command reads

The command starts in the agent's working folder and gets one JSON object, a `HookEvent`, on stdin. When that path does not exist or is not a folder, the runner makes a new empty folder for that run in `/tmp`, starts the command there, and removes the folder when the run ends. The runner does not use `TMPDIR`, and the hook cannot write in that folder. The JSON object has these fields and no others, and they mean the same on all three agents.

| Field                    | Events                                | Meaning                                                                                    |
| ------------------------ | ------------------------------------- | ------------------------------------------------------------------------------------------ |
| `event`                  | all                                   | The event name from the table above.                                                       |
| `agent`                  | all                                   | `claude`, `codex` or `agy`.                                                                |
| `launch`                 | all                                   | How the agent was started. See [Launch](#launch).                                          |
| `automated`              | all                                   | `true` when `AGENTKIT_AUTOMATED` is `"1"` (set by `agentkit`'s Python launcher; suppresses T3 thread claiming) or the session is T3's fast voice agent (its thread id starts with `voice-fast:`); `false` otherwise. Independent of `headless-cli` vs `interactive-cli`. |
| `session_id`             | all                                   | The agent's id of the conversation.                                                        |
| `t3_thread_id`           | all                                   | The T3 Code thread the agent works for. Only present when the runner found one.            |
| `t3_base_dir`            | all                                   | The canonical T3 Code data directory for a T3 scheduled fresh-session run; omitted otherwise. |
| `t3_run_id`              | all                                   | The T3 Code run id for a T3 scheduled fresh-session run when published by T3; omitted otherwise. |
| `scheduled_fresh`        | all                                   | `true` for a T3 scheduled fresh-session run; omitted otherwise.                            |
| `scheduled_turn`         | all                                   | `true` while a T3 scheduled task's prompt started the current turn and no person has written in it; omitted otherwise and in T3's own command checks. |
| `inbox_target`           | all                                   | Opaque `agentkit:t3:v1:...` inbox target for normal T3-managed runs; omitted for subagents, scheduled fresh-context runs, and non-T3 runs. |
| `transcript_path`        | all                                   | Absolute path to the conversation transcript file. Only present when the agent reported one. |
| `cwd`                    | all                                   | The working folder the agent reported, also when it no longer exists.                      |
| `prompt`                 | PromptSubmit                          | The prompt text.                                                                           |
| `tool_class`             | PreTool, PermissionRequest, PostTool  | The class of the tool call. The other fields of the call depend on it. See the next table. |
| `last_assistant_message` | Stop                                  | The model's last reply.                                                                    |
| `stop_hook_active`       | Stop                                  | `true` when a Stop hook already made the agent go on in this turn. Use it to avoid a loop. |

A tool call, a `ToolCall`, has one of five classes.

| `tool_class` | Other fields                                                     | The agents' tools                                               |
| ------------ | ---------------------------------------------------------------- | --------------------------------------------------------------- |
| `shell`      | `command`, the command line; optional `persists_cwd` (`false` when the shell does not keep `cwd` across calls, such as T3 unified bash). | `Bash` on Claude Code and Codex, `run_command` on Antigravity.  |
| `edit`       | `files`, one `FileEdit` per file the call names. It can be empty. | See the list below.                                            |
| `read`       | `file_path`, the file the call reads.                            | `Read` on Claude Code; `read_file`, `view_file` on Antigravity. |
| `mcp`        | `server`, `tool`, and `tool_input` with the arguments of the call. | A tool of an MCP server.                                      |
| `unknown`    | `tool_name`, the agent's own name of the tool.                   | Every other tool, such as a search tool or a subagent tool.     |

The `edit` tools are `Write`, `Edit`, `MultiEdit` and `NotebookEdit` on Claude Code; `apply_patch` on Codex, with every file of the patch; and `write_file`, `edit_file`, `write_to_file`, `replace_file_content` and `multi_replace_file_content` on Antigravity.

A Claude Code `Monitor` call with a command is `shell` too. It runs the command in the background, so its `PostTool` event comes when the watch starts. The event does not say whether `Bash` or `Monitor` runs the command. A `Monitor` call that watches a WebSocket runs no command and is `unknown`.

`file_path`, also in each `FileEdit`, is an absolute path. A path that the agent gave relative is taken from `cwd`.

A read call that names no file is `unknown`. So is an MCP call whose name does not give exactly one server and one tool, such as a Claude Code tool `mcp__a__b__c`. Antigravity names an MCP tool `mcp_<server>_<tool>`, and both parts can hold `_`. The runner finds the server with the tool files that Antigravity keeps in `~/.gemini/antigravity-cli/mcp/<server>/<tool>.json`. A name that fits two servers is `unknown`. A name that fits no tool file is split at its first `_`.

A call to `t3-code/tool_call` (or `t3_code/tool_call`) whose `name` is a non-empty tool name other than `tool_call` or `tool_search` and whose `arguments` is omitted or a JSON object is unwrapped before hooks run. Its `tool` becomes the trimmed `name` and its `tool_input` becomes `arguments` (or `{}` when omitted). Calls with other `name` or `arguments` values stay `tool_call`.

The agent's own payload and its tool results are not in the event, and its tool names are in it only as `tool_name` of an `unknown` call. A hook that needs them belongs in the agent's own hook file.

### File edits

A `FileEdit` is `{ "file_path": ... }`, one file that the call's arguments name. The runner takes the paths from the arguments only. It does not read the files, so a hook that needs a file's text reads it itself.

- **Every event of a call.** `PreTool`, `PermissionRequest` and `PostTool` each list the paths of their own tool input. So one call gives the same list at each of them, also when a file changed between them, unless a hook in the agent's own file rewrote the input in between, as Claude Code and Codex allow at `PreToolUse`.
- **Codex patches.** The list holds the path of each `*** Add File:`, `*** Delete File:`, `*** Update File:` and `*** Move to:` line of the patch, each path once, in the order of the patch. A moved file gives both its old and its new path. The list is the same when Codex refuses the patch or stops at a part that fails, so it can name a file that the call leaves as it was.

### Launch

`launch` is one of these values. The runner reads the agent's process, its parent, the environment and T3 Code's state database to find it, and changes none of them.

| `launch`          | The agent runs                                                                                     |
| ----------------- | -------------------------------------------------------------------------------------------------- |
| `interactive-cli` | in a terminal, started by you. This is also the value when nothing else fits.                      |
| `headless-cli`    | for one prompt or under a program, such as `claude -p`, `codex exec`, `codex review` or `agy -p`.  |
| `acp`             | under an editor through the Agent Client Protocol, such as `agy acp` or `claude-agent-acp`.        |
| `subagent`        | as a subagent that the agent itself started.                                                       |
| `t3-thread`       | in a T3 Code thread.                                                                               |
| `t3-delegate`     | in a thread that a T3 Code agent delegated work to.                                                |

Verified T3 launches have `T3CODE_BASE_DIR`, a T3 protocol command and a direct T3 server ancestor. A native hook can supply `t3Session` as a JSON object. When absent, the runner accepts the same object encoded in `T3CODE_SESSION`.

```json
{"v":1,"threadId":"thread-1","sessionId":"native-session-1","scheduledFresh":false}
```

T3 adds `"scheduledTurn":true` to the object during a turn that a scheduled task started, and removes it when a person writes.

`sessionId` must match the native hook session. `threadId` sets `t3_thread_id`. For `scheduledFresh: true`, optional `runId` sets `t3_run_id` alongside `t3_base_dir`. The `thread:delegated-task:` prefix identifies a delegate. Shared Codex servers require the session identity. Claude and Antigravity can use `T3CODE_THREAD_ID` for attribution alone when no identity was provided.

Only a verified thread with `scheduledFresh` set to `false` gets an `inbox_target`. A fresh scheduled run or unknown schedule uses its own session inbox. A native subagent keeps `launch` set to `subagent` and gets no inbox. The version 1 T3 command check accepts `scheduledFresh` alongside its verified `threadId` and `sessionId`.

## What a hook command answers

The answer is a `HookReply`.

| The command                                                 | Meaning                      |
| ----------------------------------------------------------- | ---------------------------- |
| exits 0 and prints nothing, or prints `null`                | No decision.                 |
| exits 2 with a reason on stderr                             | Block, with that reason.     |
| exits 0 and prints `{"decision": "block", "reason": "..."}` | Block.                       |
| exits 0 and prints `{"context": "..."}`                     | Give this text to the model. |

The JSON object has exactly these keys. An object with another key, a block without a reason, an empty context, and Claude Code's `hookSpecificOutput` shapes are not answers, and the run then counts as failed.

A block refuses the prompt on `PromptSubmit`, refuses the call on `PreTool` and `PermissionRequest`, and makes the agent go on at `Stop`. `SessionStart`, `PostTool` and `PostCompact` cannot block. Context is for `SessionStart`, `PromptSubmit`, `PostTool` and `PostCompact`. `PreTool`, `PermissionRequest` and `Stop` cannot add context.

The hooks of one event run at the same time. Their answers are merged with your rules first and the project's rules after them, each in the order of the rule names. When any hook blocks, the event is blocked, the reasons are joined with an empty line between them, and no context of this event reaches the model. When none blocks, the context texts are joined the same way. If the joined text exceeds the agent's inline limit (10,000 characters on Claude Code, 64,000 characters on Codex and Antigravity), the runner writes the full context to a new private file under `/tmp/agentkit-hook-context-<uid>/` and returns the leading text with a notice naming that file so the model can read the rest. One Antigravity call can carry `PostCompact` and `PromptSubmit` together. The `PostCompact` hooks then end before the `PromptSubmit` hooks start, and the `PostCompact` text comes first.

A hook cannot approve a tool call, rewrite its input or ask you a question, because not all three agents can do that. Keep such a hook in the agent's own hook file.

## When a hook fails

A hook run fails in these cases.

- The program cannot start, or the runner cannot make the empty folder.
- The hook runs past its time limit or is ended by a signal.
- It exits with a code other than 0 or 2, or exits 2 with nothing on stderr.
- It exits 0 and prints more than 1 MiB (1,048,576 bytes) on stdout. On stderr, only the first 1 MiB is read.
- It prints text that is not an answer from the table above.
- It gives an answer that its event does not allow.

A failed run counts as no decision. The prompt, tool call or turn end goes ahead, and the other hooks of the event still count. The rule is the same on every agent that fires the event. Input that is not what the agent normally sends never stops the agent either. The runner then answers with no decision.

Each failed run adds one line to `~/.agentkit/state/errors.jsonl`, with the time, the hook, the event, the agent, the session and the problem. `agentkit hooks check` prints the last five.
