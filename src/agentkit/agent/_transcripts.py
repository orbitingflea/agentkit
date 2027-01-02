"""Native session discovery for local transcript consumers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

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


def _is_in_project_folder(path: Path) -> bool:
    """Tell a main session file from a file that a session keeps in its own folder.

    A resolved link can hide the name ``projects``. Then only a parent folder named
    like a session below the Claude root shows that the file belongs to that session.
    """
    from agentkit.agent._view_archive_config import UUID_RE, provider_path

    prov, rel = provider_path(path.parts)
    if prov is None or "projects" in rel[:-1]:
        return path.parent.parent.name == "projects"
    return not any(UUID_RE.fullmatch(part) for part in rel[:-1])


def find_main_session(path: Path) -> tuple[str, str] | None:
    """Return provider and native session ID when a path names a main transcript."""
    if path.suffix != ".jsonl":
        return None
    from agentkit.agent._view_archive_config import UUID_RE, extract_path_query

    session_id, provider, _ = extract_path_query(path)
    if not provider or not session_id or not UUID_RE.fullmatch(session_id):
        return None
    if (
        provider == "codex"
        and path.stem.startswith("rollout-")
        and path.stem.endswith(session_id)
        or provider == "claude"
        and path.stem == session_id
        and _is_in_project_folder(path)
        or provider == "antigravity"
        and path.name == "transcript_full.jsonl"
    ):
        return provider, session_id
    return None


def iter_native_transcripts(roots: Sequence[Path]) -> Iterator[tuple[str, str, Path]]:
    """Yield provider, native session ID and main transcript path."""
    from agentkit.agent._session_stream_file import iter_transcript_paths

    for path in iter_transcript_paths([root.expanduser().absolute() for root in roots]):
        if (found := find_main_session(path)) is not None:
            yield *found, path
