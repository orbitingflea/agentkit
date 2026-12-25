"""What the delivery core promises, seen from the router."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest
from support.chat import chat

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat._attachments import Attachment
from agentkit.chat.testing import RecordingAdapter

Act = Callable[[int, str], None]


class _FileRuntime(MockRuntime):
    """Keeps the names of the files of each turn, and then calls `act` with its number."""

    max_file_bytes = 8

    def __init__(self) -> None:
        super().__init__()
        self.files: list[list[str]] = []
        self.act: Act = lambda _number, _sid: None

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
    ) -> None:
        self.files.append([name for name, _ in files])
        super().turn(session_id, input_text, env)
        self.act(len(self.files), session_id)


def _files(tmp_path: Path, has_file: bool) -> list[str]:
    path = tmp_path / "a.txt"
    path.write_bytes(b"one")
    return [str(path)] if has_file else []


def _post(core: Core, router: Router, sid: str, text: str, after: str = "") -> str:
    session = router.session(sid)
    assert session is not None
    return session.post(text, after=after or core.list_messages("p1", "k1")[-1].id)


@pytest.mark.parametrize("has_file", [False, True])
def test_second_post_of_a_turn_is_not_refused(tmp_path: Path, has_file: bool) -> None:
    runtime = _FileRuntime()
    posts: list[str] = []
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):

        def act(_number: int, sid: str) -> None:
            posts.append(_post(core, router, sid, "one"))
            posts.append(_post(core, router, sid, "two", posts[0]))

        runtime.act = act
        router.on_message("p1", "k1", "look", files=_files(tmp_path, has_file))
    assert len(posts) == 2
    assert len(runtime.calls) == 1


@pytest.mark.parametrize("has_file", [False, True])
def test_answered_message_does_not_come_again_after_a_failed_turn(
    tmp_path: Path, has_file: bool
) -> None:
    runtime = _FileRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):

        def act(number: int, sid: str) -> None:
            if number == 1:
                _post(core, router, sid, "answered")
                raise RuntimeError("late failure")

        runtime.act = act
        with pytest.raises(RuntimeError, match="late failure"):
            router.on_message("p1", "k1", "look", files=_files(tmp_path, has_file))
        router.on_message("p1", "k1", "next")
    history, _, news = runtime.calls[1][1].rpartition("\n\n")
    assert "look" in history
    assert "look" not in news and news.endswith("next")
    assert runtime.files[1] == []


def test_file_of_a_failed_turn_comes_after_later_posts(tmp_path: Path) -> None:
    runtime = _FileRuntime()
    with chat(tmp_path / "data", RecordingAdapter(), runtime) as (core, router):

        def act(number: int, _sid: str) -> None:
            if number == 2:
                raise RuntimeError("upload failed")

        runtime.act = act
        router.on_message("p1", "k1", "hi")
        with pytest.raises(RuntimeError, match="upload failed"):
            router.on_message("p1", "k1", "look", files=_files(tmp_path, True))
        first = _post(core, router, "sess-1", "one")
        _post(core, router, "sess-1", "two", first)
        router.on_message("p1", "k1", "next")
    assert runtime.files[-1] == ["a.txt"]
