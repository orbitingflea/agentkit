"""Session-free chat Core facade composed over ThreadStore and Outbox."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path
from typing import Self, Unpack

from agentkit.chat import _core_outbox as O
from agentkit.chat import _listing as L
from agentkit.chat import _types as T
from agentkit.chat import _validate as V
from agentkit.chat._adapter_port import AdapterPort
from agentkit.chat._attachments import Attachment
from agentkit.chat._bounded import KeyedLocks
from agentkit.chat._lifecycle import Lifecycle, gated
from agentkit.chat._prompts import _snippet
from agentkit.chat._store import ThreadStore, check_opt_uint
from agentkit.chat._validate import (
    ThreadStatus,
    check_status,
    check_str,
    require_str,
    segment,
)

__all__ = ["Core", "_snippet"]
_Str = str | None
_Int = int | None
_Hit = tuple[str, T.Thread]
_Recv = tuple[T.Thread, T.Message, str, bool]
_ListSt = L.ListStatus
_ThSt = ThreadStatus | None


def _str_seq(val: Sequence[str], field: str) -> None:
    bad = isinstance(val, str) or not isinstance(val, Sequence)
    if bad or not all(isinstance(x, str) for x in val):
        raise TypeError(f"{field} must be a sequence of strings")


def _adopt(t: T.Thread, title: str, shown: Sequence[str] | None) -> None:
    t.title, t.title_auto, t.title_prev = title, None, None
    t.title_shown = (title,) if shown is None else tuple(dict.fromkeys((*shown, title)))


class Core:
    """Headless chat bridge composed over `ThreadStore` and `Outbox`."""

    def __init__(self, *, data_dir: str | Path, adapter: T.Adapter) -> None:
        s, p, l = ThreadStore(data_dir), AdapterPort(adapter), KeyedLocks[str]()
        self._store, self._port, self._thread_locks = s, p, l
        self._life = Lifecycle(threading.Condition(), "Core")
        self._o = O.Outbox(s, p, l, self._notify, self._find_by_id, self._allowed)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._life.close()

    @property
    def io_lock_count(self) -> int:
        return len(self._thread_locks)

    def _allowed(self, ch: str) -> bool:
        return V.is_valid_segment(ch) and self._port.owns(ch)

    def _allowed_projects(self) -> list[str]:
        with self._store.locked():
            projs = self._store.list_projects()
        return [p for p in projs if self._allowed(p)]

    def _find_by_id(self, tid: str, check_allowed: bool = True) -> _Hit | None:
        check_str(tid, "thread_id")
        with self._store.locked():
            hits = self._store.find_by_id(tid)
        if check_allowed:
            hits = [m for m in hits if self._allowed(m[0])]
        if len(hits) > 1:
            raise ValueError(f"Ambiguous thread_id: {tid!r}")
        return hits[0] if hits else None

    def _notify(self, p: str, tid: str) -> None:
        if self._port.has_change_hook:
            with self._store.locked():
                t = self._store.load(p, tid)
            if t is not None:
                self._port.changed(p, t.key)

    @gated
    def thread_lock(self, thread_id: str) -> AbstractContextManager[None]:
        require_str(thread_id, "thread_id")
        return self._enter_lock(thread_id)

    @contextmanager
    def _enter_lock(self, tid: str) -> Generator[None]:
        with self._life.enter(), self._thread_locks.acquire(tid):
            yield

    def _tail(self, p: str, tid: str, limit: _Int) -> list[T.Message]:
        with self._store.locked():
            msgs = self._store.list_messages(p, tid)
        return msgs[-limit:] if limit is not None else msgs

    @gated
    def receive(
        self,
        project: str,
        key: str,
        text: str,
        title: _Str = None,
        **opts: Unpack[O.ReceiveOpts],
    ) -> _Recv:
        O.check_opts(opts, O.ReceiveOpts, "receive")
        require_str(key, "Thread key")
        return self._o.receive(project, text, key=key, title=title, **opts)

    @gated
    def receive_by_id(
        self, project: str, thread_id: str, text: str, **opts: Unpack[O.ReplyOpts]
    ) -> _Recv:
        O.check_opts(opts, O.ReplyOpts, "receive_by_id")
        require_str(thread_id, "thread_id")
        return self._o.receive(project, text, thread_id=thread_id, **opts)

    @gated
    def open_files(
        self, project: str, thread_id: str, msg: T.Message, stack: ExitStack
    ) -> list[Attachment]:
        return self._store.open_files(project, thread_id, msg, stack)

    @gated
    def ensure_thread(
        self,
        project: str,
        key: str,
        *,
        title: _Str = None,
        update_title: bool = True,
        notify: bool = True,
        title_auto: _Int = None,
        adoption_floor: _Int = None,
    ) -> tuple[T.Thread, bool]:
        segment(project, "project")
        require_str(key, "Thread key")
        O._opt_str(title, "title")
        if title is not None and update_title:
            self._port.check_title(title)
        check_opt_uint(title_auto, "title_auto")
        check_opt_uint(adoption_floor, "adoption_floor")
        st, t_upd = self._store, False
        with st.locked():
            t = st.find_by_key(project, key)
            chg = t is None
            if t is None:
                init, tid = key if title is None else title, uuid.uuid4().hex[:12]
                auto, fl = title_auto, adoption_floor
                t = T.Thread(tid, key, init, "", "open", auto, None, (init,), fl)
                st.create_empty_log(project, tid)
                st.save(project, t)
            elif update_title and title is not None and title != t.title:
                t.title, t.title_auto, t.title_prev = title, None, None
                st.save(project, t)
                chg = t_upd = True
        if chg and notify:
            self._notify(project, t.id)
        if t_upd:
            self._port.title_changed(project, t.key)
        return t, chg

    @gated
    def on_close(self, project: str, key: str) -> bool:
        with self._store.locked():
            if (t := self._store.find_by_key(project, key)) is None:
                return False
            t.status = "done"
            self._store.save(project, t)
        self._notify(project, t.id)
        return True

    @gated
    def on_rename(
        self,
        project: str,
        old_key: str,
        new_key: str,
        new_title: _Str = None,
        *,
        adopt_title: bool = False,
        keep_shown: Sequence[str] = (),
        thread_id: _Str = None,
    ) -> bool:
        if not new_key:
            raise ValueError("New thread key must be non-empty")
        O._bool(adopt_title, "adopt_title")
        if adopt_title and new_title is None:
            raise ValueError("new_title is required when adopt_title=True")
        O._opt_str(new_title, "new_title")
        _str_seq(keep_shown, "keep_shown")
        st, t_chg = self._store, False
        with st.locked():
            if (t := st.find_thread(project, old_key, thread_id)) is None:
                return False
            if new_key != old_key:
                if (hit := st.find_by_key(project, new_key)) and hit.id != t.id:
                    raise ValueError(f"Thread key already exists: {new_key!r}")
                t.key = new_key
            if adopt_title or (new_title is not None and new_title != t.title):
                assert new_title is not None
                _adopt(t, new_title, keep_shown if adopt_title else None)
                t_chg = True
            st.save(project, t)
        self._notify(project, t.id)
        if t_chg:
            self._port.title_changed(project, new_key)
        return True

    @gated
    def adopt_title(
        self,
        project: str,
        key: str,
        title: str,
        *,
        shown: Sequence[str] | None = None,
        thread_id: _Str = None,
    ) -> bool:
        segment(project, "project")
        check_str(key, "key")
        check_str(title, "title")
        if shown is not None:
            _str_seq(shown, "shown")
        with self._store.locked():
            if (t := self._store.find_thread(project, key, thread_id)) is None:
                return False
            _adopt(t, title, shown)
            self._store.save(project, t)
        self._notify(project, t.id)
        self._port.title_changed(project, key)
        return True

    def _title_shown(
        self, p: str, key: str, title: str, op: O.TitleShownOp, tid: _Str
    ) -> bool:
        segment(p, "project")
        check_str(key, "key")
        check_str(title, "title")
        if op not in ("record", "unrecord", "confirm"):
            raise ValueError(f"Invalid title_shown op: {op!r}")
        return self._store.mark_title_shown(p, key, title, op, tid)

    @gated
    def mark_title_shown(
        self,
        project: str,
        key: str,
        title: str,
        *,
        op: O.TitleShownOp = "confirm",
        thread_id: _Str = None,
    ) -> bool:
        return self._title_shown(project, key, title, op, thread_id)

    @gated
    def record_title_shown(
        self, project: str, key: str, title: str, *, thread_id: _Str = None
    ) -> bool:
        return self._title_shown(project, key, title, "record", thread_id)

    @gated
    def unrecord_title_shown(
        self, project: str, key: str, title: str, *, thread_id: _Str = None
    ) -> None:
        self._title_shown(project, key, title, "unrecord", thread_id)

    @gated
    def confirm_title_shown(
        self, project: str, key: str, title: str, *, thread_id: _Str = None
    ) -> None:
        self._title_shown(project, key, title, "confirm", thread_id)

    @gated
    def update_thread(
        self,
        project: str,
        key: str,
        *,
        status: _ThSt = None,
        follow: bool | None = None,
    ) -> None:
        self.update_thread_by_id(
            project,
            self._store.resolve_key(project, key),
            status=status,
            follow=follow,
        )

    @gated
    def update_thread_by_id(
        self,
        project: str,
        thread_id: str,
        *,
        status: _ThSt = None,
        follow: bool | None = None,
    ) -> None:
        if status is None and follow is None:
            raise ValueError("update_thread requires status or follow")
        if status is not None:
            check_status(status)
        if follow is not None:
            O._bool(follow, "follow")
        with self._store.locked():
            t = self._store.require(project, thread_id)
            if status is not None:
                t.status = status
            if follow is not None:
                t.follow = follow
            self._store.save(project, t)
        self._notify(project, thread_id)

    @gated
    def set_display_status(self, thread_id: str, status: _Str) -> bool:
        if status is not None and not check_str(status, "status"):
            raise ValueError("status must be non-empty or None")
        if (found := self._find_by_id(thread_id, True)) is None:
            return False
        self._port.set_status(found[0], found[1].key, status)
        return True

    @gated
    def sync_display_statuses(
        self, statuses: Mapping[str, str], *, fail_fast: bool = False
    ) -> int:
        return self._o.sync_display_statuses(statuses, fail_fast)

    @gated
    def set_title(
        self, thread_id: str, title: _Str = None, **opts: Unpack[O.TitleOpts]
    ) -> bool:
        return self._o.set_title(thread_id, title, **opts)

    @gated
    def open_thread(
        self, project: str, title: str, text: str = "", **opts: Unpack[O.OpenOpts]
    ) -> T.Thread:
        """Create a thread on the adapter, commit locally, and post any opener."""
        return self._o.open_thread(project, title, text, **opts)

    @gated
    def post(
        self, project: str, key: str, text: str = "", **opts: Unpack[O.PostOpts]
    ) -> str:
        O.check_opts(opts, O.PostOpts, "post")
        check_str(text, "text")
        return self._o.post(
            project, self._store.resolve_key(project, key), text, **opts
        )

    @gated
    def post_by_id(
        self, project: str, thread_id: str, text: str = "", **opts: Unpack[O.PostOpts]
    ) -> str:
        O.check_opts(opts, O.PostOpts, "post_by_id")
        return self._o.post(project, thread_id, text, **opts)

    @gated
    def edit(self, project: str, key: str, msg_id: str, text: str) -> None:
        check_str(msg_id, "msg_id")
        self._o.edit(project, self._store.resolve_key(project, key), text, msg_id)

    @gated
    def edit_by_id(self, project: str, thread_id: str, msg_id: str, text: str) -> None:
        check_str(msg_id, "msg_id")
        self._o.edit(project, thread_id, text, msg_id)

    @gated
    def edit_last(
        self, project: str, key: str, text: str, **opts: Unpack[O.EditLastOpts]
    ) -> str:
        O.check_opts(opts, O.EditLastOpts, "edit_last")
        return self._o.edit(
            project, self._store.resolve_key(project, key), text, **opts
        )

    @gated
    def edit_last_by_id(
        self, project: str, thread_id: str, text: str, **opts: Unpack[O.EditLastOpts]
    ) -> str:
        O.check_opts(opts, O.EditLastOpts, "edit_last_by_id")
        return self._o.edit(project, thread_id, text, **opts)

    @gated
    def delete(self, project: str, key: str, msg_id: str) -> None:
        check_str(msg_id, "msg_id")
        self._o.delete(project, self._store.resolve_key(project, key), msg_id)

    @gated
    def delete_by_id(self, project: str, thread_id: str, msg_id: str) -> None:
        self._o.delete(project, thread_id, msg_id)

    @gated
    def notify_by_id(self, project: str, thread_id: str, text: str) -> None:
        check_str(text, "text")
        with self._thread_locks.acquire(thread_id):
            with self._store.locked():
                key = self._store.require(project, thread_id).key
            self._port.notify(project, key, text)

    @gated
    def set_busy_by_id(self, project: str, thread_id: str, busy: bool) -> None:
        O._bool(busy, "busy")
        with self._store.locked():
            key = self._store.require(project, thread_id).key
        self._port.set_busy(project, key, busy)

    @gated
    def find_thread_by_key(
        self, project: str, key: str, *, thread_id: _Str = None
    ) -> T.Thread | None:
        with self._store.locked():
            return self._store.find_thread(project, key, thread_id)

    @gated
    def find_thread_by_id(
        self, thread_id: str, *, check_allowed: bool = True
    ) -> _Hit | None:
        return self._find_by_id(thread_id, check_allowed)

    @gated
    def list_threads(self, project: str) -> list[T.ThreadSummary]:
        with self._store.locked():
            return [t.to_summary() for t in self._store.list_all(project)]

    @gated
    def list_channels(self) -> list[T.Channel]:
        found = {c.id: c for c in self._port.channels() if self._allowed(c.id)}
        for p in self._allowed_projects():
            found.setdefault(p, T.Channel(p))
        return sorted(found.values(), key=lambda c: c.id)

    @gated
    def list_all_threads(
        self, *, channel: _Str = None, status: _ThSt = None
    ) -> list[_Hit]:
        O._opt_str(channel, "channel")
        if status is not None:
            check_status(status)
        ok = self._allowed_projects()
        projs = ok if channel is None else ([channel] if channel in ok else [])
        with self._store.locked():
            return [
                (p, t)
                for p in projs
                for t in self._store.list_all(p)
                if status is None or t.status == status
            ]

    @gated
    def resolve_thread(
        self, ref: str, *, channel: _Str = None, preferred_channel: _Str = None
    ) -> _Hit:
        require_str(ref, "thread")
        O._opt_str(channel, "channel")
        O._opt_str(preferred_channel, "preferred_channel")
        return self._store.resolve(
            ref, self._allowed_projects(), channel, preferred_channel
        )

    @gated
    def read_thread(
        self,
        ref: str,
        *,
        channel: _Str = None,
        preferred_channel: _Str = None,
        limit: _Int = None,
    ) -> str:
        L.validate_limit(limit)
        p, t = self.resolve_thread(
            ref, channel=channel, preferred_channel=preferred_channel
        )
        return L.format_messages(self._tail(p, t.id, limit))

    @gated
    def list_thread_rows(
        self, *, channel: _Str = None, status: _ListSt = "open"
    ) -> tuple[list[T.Channel], list[T.ListedThread]]:
        L.list_args({"channel": channel, "status": status, "limit": None})
        chans = self.list_channels()
        if channel is not None and not (chans := [c for c in chans if c.id == channel]):
            raise ValueError(f"Unknown channel: {channel!r}")
        lbl = {c.id: c.label for c in chans}
        ts = self.list_all_threads(
            channel=channel, status=None if status == "all" else status
        )
        with self._store.locked():
            mt, lt = self._store.thread_mtime, T.ListedThread
            rows = [
                lt(p, lbl.get(p, ""), t.id, t.key, t.status, t.title, mt(p, t.id))
                for p, t in ts
            ]
        rows.sort(key=lambda r: (-r.active_at, r.channel_id, r.id))
        return chans, rows

    @gated
    def format_thread_list(
        self, *, channel: _Str = None, status: _ListSt = "open", limit: _Int = None
    ) -> str:
        L.validate_limit(limit)
        return L.format_thread_rows(
            *self.list_thread_rows(channel=channel, status=status), limit
        )

    @gated
    def list_messages(
        self, project: str, key: str, *, limit: _Int = None
    ) -> list[T.Message]:
        return [m for m, _ in self.list_message_records(project, key, limit=limit)]

    @gated
    def list_message_records(
        self, project: str, key: str, *, limit: _Int = None
    ) -> list[tuple[T.Message, str]]:
        L.validate_limit(limit)
        with self._store.locked():
            if (t := self._store.find_by_key(project, key)) is None:
                return []
            recs = self._store.list_message_records(project, t.id)
        return recs[-limit:] if limit is not None else recs

    @gated
    def thread_log(self, project: str, thread_id: str) -> T.ThreadLog:
        with self._store.locked():
            self._store.require(project, thread_id)
            return self._store.log(project, thread_id)

    @gated
    def scan_threads(
        self, *, project_filter: Callable[[str], bool] | None = None
    ) -> list[tuple[str, str, T.Thread | Exception]]:
        return self._store.scan_all(project_filter)

    @gated
    def log_signature(self, project: str, thread_id: str) -> tuple[int, int] | None:
        with self._store.locked():
            return self._store.log_signature(project, thread_id)

    @gated
    def other_open_threads(
        self, project: str, thread_id: str, max_open_threads: _Int = None
    ) -> list[T.Thread]:
        with self._store.locked():
            st = self._store
            other = [
                t
                for t in st.list_all(project)
                if t.status == "open" and t.id != thread_id
            ]
            if max_open_threads is not None and len(other) > max_open_threads:
                other.sort(key=lambda t: (-st.thread_mtime(project, t.id), t.id))
                other = other[:max_open_threads]
        return other

    @gated
    def read(
        self,
        project: str,
        key: str,
        *,
        target_key: _Str = None,
        channel: _Str = None,
        limit: _Int = None,
    ) -> str:
        L.validate_limit(limit)
        if target_key is not None:
            check_str(target_key, "target_key")
            return self.read_thread(
                target_key, channel=channel, preferred_channel=project, limit=limit
            )
        if channel is not None:
            check_str(channel, "channel")
            raise ValueError("--channel needs --thread")
        return L.format_messages(
            self._tail(project, self._store.resolve_key(project, key), limit)
        )
