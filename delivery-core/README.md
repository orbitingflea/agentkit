# Decisions of the chat router

This program knows which agent sessions follow which chat threads and how far each has come. It decides who gets which messages next, whether an agent's post must stop because the agent missed something, and when a thread shows that an agent is writing. It is written in [Rattle](https://github.com/anthropics/rattle). A proof checker confirms that the code follows the rules in `history/specs/`, `desk/specs/` and `signs/specs/`. If the code breaks a rule, the build fails.

The program opens no files. `agentkit.chat.Router` starts it, asks it one question at a time, and does what it answers. The program asks back for the log of a thread, and for each save of its rows.

A row is one session in one thread, or the place for the first session of a thread that has none. A message calls the agents if a human wrote it and addressed them.

## What is proven

`desk/specs/World.antt` describes the logs, the program and the disk, and everything that can happen: new messages, deleted messages, questions in any order, failed turns, and a stop of the program at any moment. `desk/lemmas/Story.antt` proves the first five rules for every sequence of such steps.

- No message is lost: an agent moves past a message that calls it only after a turn with that message ended well, after the agent named that message or a later one in a post, or if the agent began to follow the thread after it.
- To name a message with files in a post is not enough to move past it, unless the agent posts from the turn that gives it the files and can only post from there.
- A waiting message always has somebody who will handle it: a session at work, or a look at its thread that is still due. The exceptions are a closed router, a turn that failed, and a log that nobody can read. The messages then wait for the next message or a restart.
- A thread has at most one row for a session, no free place beside a session, and no session does two things at a time.
- A restart keeps all this, also if it comes between a change and its save.
- Each turn makes progress: it has at least one entry, and an entry after everything that the session read or failed with before.
- A turn has at most as many files as the runtime takes, unless one message alone has more. The thread whose first waiting message is the oldest comes first. Times count in whole seconds, and threads with the same time come in any order.
- An agent can name its own earlier post in a new one. Then no message up to the one that it named for the earlier post stops the new one. A message with files is no exception.
- An entry stays out of its turn only if it is deleted, or if the session wrote it. A session that replaced another one gets the posts of the old one too, in as many turns as it takes and also after a restart (`is_news` in `history/src/lib.rt`, `renew` in `desk/src/lib.rt`).
- After `close`, no turn begins and no thread gets a new session.
- Each thread has at most one running call for its writing sign, and shows the right sign after the last call if that call worked (`signs/lemmas/Story.antt`).

## What the router takes care of

The program can't check its caller. `tests/chat/` checks these duties:

- Only one thread at a time talks to the program, and each question gets its whole answer.
- The router asks `wake` for a thread after each new message in it, after `join`, `leave`, `quit` and a change of the kept place, and for every thread after `load`.
- It hands over each log as it is on the disk, in order, with deleted messages in their place. If it cannot read the log for a `wake` after a new message, it reports the error to its own caller.
- It answers `1` to `save` only if the disk has the new rows, and the old rows are still there if it answers `0`. It reports the error to its own caller.
- It runs each turn that the program gives, with these entries and their files, and then says `finish` only if the turn ended well, and `fail` or `quit` if not.
- It puts a new session in place with `claim` or `renew` before the first turn of that session, and throws the session away if the answer is not `given`.
- It asks `check` before a post and `posted` after it, and lets nothing else into the thread between the two.
- It makes each call that `signs` and `told` return, and reports each with `told`.

## What is assumed

- The file system works normally: a file that replaces another one is there as a whole or not at all.
- A runtime that says that a turn ended well has the text and the files of the turn.
- An agent that names a message in a post has seen the messages up to it.
- Rattle, its proof checker and the compiler are right.

## Lines

Both sides write lines of fields with a tab between them. The router writes names with percent encoding, so a name can contain any text. A flag is `1` or `0`. A place is a number of entries from the start of the log.

The router writes a question. The program first writes any number of these requests, and the router answers each:

| Request | Answer |
| --- | --- |
| `log`, thread | `log`, then for each entry six fields: `1` if it is not deleted, `1` if a human wrote it, `1` if it addresses the agents, the number of files, the time in seconds, and the author. If nobody can read the log now, `gone`. |
| `save`, number for the next row, rows | `1` if the disk has the rows, `0` if it has the old ones. After `0`, ignore the answer to the question. |

A row is seven fields: thread, session, author name of its posts, the place before which posts with this name are from a session that this one replaced, number, `1` if the session needs the earlier messages too, and the place up to which it has read. Then comes the line `ok` with the answer:

| Question | Answer |
| --- | --- |
| `load`, number for the next row, most files in a turn, `1` if agents post only from a running turn, `1` if the list of threads is complete, `1` if the disk has these rows, number of rows, rows, then for each thread its name, `1` if it is done, and the length of its log | `ready`, or `clash` if two rows do not fit together |
| `wake`, thread | The owners whose work begins. An owner is `thread` or `session` and a name. |
| `pick`, owner | The next step: `stop`; `start` and a thread that needs a session; or `turn`, thread, session, three flags (it needs the earlier messages, it replaced a session, it follows more threads), the place where the turn begins, and the place of each entry that it gives |
| `first`, owner, thread | The same for the first turn of a thread that is opened with a prompt, also if no message waits, or `none` |
| `claim`, thread, new session or `renew`, old session, new session | `given`, or `in_use`, `lost` or `closed` |
| `finish`, owner | |
| `fail`, owner | `1` if the owner still follows the thread of the turn |
| `quit`, owner | The threads to `wake` |
| `open`, thread, `1` if its work begins now | `1` if it worked |
| `join`, thread, session, `1` if both must be free | `now`, `already`, `taken`, `in_use`, or `gone` if nobody can read the log now |
| `leave`, thread, session | `1` if it followed the thread |
| `unused`, session | `1` if it follows no thread and does no work |
| `rows`, `thread` or `session`, name | The rows |
| `check`, thread, session, place of the message that the agent named, or an empty field | The place from which an unread message stops the post |
| `posted`, thread, session, the same place | |
| `busy`, session, `1` if it writes now | |
| `signs`, `1` to try again where a call failed | Calls to make: a thread, `1` to show the sign, and `1` if somebody just asked for it |
| `told`, thread, `1` if the call worked | One more call, or nothing |
| `status` | Pairs: `closed`, `thread` or `session` with work, `busy` session, and threads whose sign is `shown`, `unsure` or `telling` |
| `idle` | `1` if no work and no call runs |
| `close` | No work begins any more. |

## Build

See [Development](../docs/development.md). `bazel test //...` checks the proofs and runs the tests.
