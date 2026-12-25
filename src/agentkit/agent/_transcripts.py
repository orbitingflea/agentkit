"""Native session discovery for local transcript consumers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from agentkit.agent._session_stream_file import iter_transcript_paths
from agentkit.agent._view_archive_config import UUID_RE, extract_path_query

DEFAULT_TRANSCRIPT_ROOTS: tuple[str, ...] = (
    "~/.claude/projects",
    "~/.codex/sessions",
    "~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
    "~/.agent-containers/*/claude/projects",
    "~/.agent-containers/*/codex/sessions",
    "~/.agent-containers/*/gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
)


def default_transcript_roots() -> tuple[Path, ...]:
    """Return expanded default transcript root directories."""
    return tuple(Path(p).expanduser() for p in DEFAULT_TRANSCRIPT_ROOTS)


def iter_native_transcripts(roots: Sequence[Path]) -> Iterator[tuple[str, str, Path]]:
    """Yield provider, native session ID and main transcript path."""
    for path in iter_transcript_paths([root.expanduser().absolute() for root in roots]):
        if path.suffix != ".jsonl":
            continue
        session_id, provider, _ = extract_path_query(path)
        if not session_id or not UUID_RE.fullmatch(session_id):
            continue
        if (
            provider == "codex"
            and path.stem.startswith("rollout-")
            and path.stem.endswith(session_id)
            or provider == "claude"
            and path.stem == session_id
            and path.parent.parent.name == "projects"
            or provider == "antigravity"
            and path.name == "transcript_full.jsonl"
        ):
            yield provider, session_id, path
