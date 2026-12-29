"""Bounded thread directory index (`ThreadIndex`) implementing `TitleSource` for Discord."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Collection, Sequence
from typing import TYPE_CHECKING

from agentkit.chat._bounded import BoundedDict
from agentkit.chat._discord_names import Place
from agentkit.chat._discord_settings import channel_project, project_place
from agentkit.chat._discord_wire import snowflake_timestamp
from agentkit.chat._names_model import TitleSnapshot

if TYPE_CHECKING:
    from agentkit.chat._core import Core
    from agentkit.chat._router import Router
    from agentkit.chat._types import Thread

THREAD_INDEX_MAX = 8192


class ThreadIndex:
    """Bounded thread-safe index of Core threads, places, and known keys; also a `TitleSource`."""

    __slots__ = (
        "_adopt_fn",
        "_core",
        "_guild_ids",
        "_known_evicted",
        "_known_keys",
        "_loaded_projects",
        "_lock",
        "_places",
        "_project",
        "_router",
        "_thread_ids",
    )

    def __init__(
        self,
        *,
        project: str,
        guild_ids: Collection[int],
        adopt_fn: Callable[[str, str], Awaitable[None]],
        max_entries: int = THREAD_INDEX_MAX,
    ) -> None:
        self._project = project
        self._guild_ids = guild_ids
        self._adopt_fn = adopt_fn
        self._lock = threading.Lock()
        self._core: Core | None = None
        self._router: Router | None = None
        self._loaded_projects: BoundedDict[str, None] = BoundedDict(max_entries)
        self._known_keys: BoundedDict[tuple[str, str], None] = BoundedDict(max_entries)
        self._known_evicted: bool = False
        self._places: BoundedDict[str, Place] = BoundedDict(max_entries)
        self._thread_ids: BoundedDict[str, str] = BoundedDict(max_entries)

    def channel_project(self, guild_id: int, parent_channel_id: int) -> str:
        return channel_project(self._project, guild_id, parent_channel_id)

    def project_place(self, project: str) -> Place:
        return project_place(self._project, self._guild_ids, project)

    def check_project_guild(self, project: str) -> int:
        return self.project_place(project)[0]

    def owns_project(self, project: str) -> bool:
        try:
            self.project_place(project)
        except ValueError:
            return False
        return True

    def bind(self, router: Router) -> bool:
        """Attach `router` (and its Core), reset cached keys, and report if Core changed."""
        with self._lock:
            changed_core = self._core is not router.core
            self._router = router
            self._core = router.core
            self._loaded_projects.clear()
            self._known_keys.clear()
            self._known_evicted = False
            if changed_core:
                self._places.clear()
                self._thread_ids.clear()
        return changed_core

    @property
    def core(self) -> Core | None:
        with self._lock:
            return self._core

    @property
    def router(self) -> Router | None:
        with self._lock:
            return self._router

    def _record_known_locked(self, project: str, key: str) -> None:
        entry = (project, key)
        if (
            entry not in self._known_keys
            and len(self._known_keys) >= self._known_keys.max_size
        ):
            self._known_evicted = True
        self._known_keys[entry] = None

    def add_known_key(self, project: str, key: str) -> None:
        with self._lock:
            self._record_known_locked(project, key)

    def preload_core_threads(self, core: Core) -> None:
        entries = core.list_all_threads()
        with self._lock:
            for project, thread in entries:
                self._places[thread.key] = self.project_place(project)
                self._thread_ids[thread.key] = thread.id

    def remember_place(self, key: str, place: Place) -> None:
        with self._lock:
            self._places[key] = place

    def place_of(self, key: str) -> Place | None:
        with self._lock:
            return self._places.get(key)

    def thread_id_of(self, key: str) -> str | None:
        with self._lock:
            return self._thread_ids.get(key)

    def is_cached_hint_eligible(self, project: str, key: str) -> bool:
        with self._lock:
            return key in self._places or (project, key) in self._known_keys

    def load_guild_threads(
        self, core: Core, guild_id: int, channel_ids: Sequence[int]
    ) -> list[tuple[str, Place, list[Thread]]]:
        by_project: dict[str, tuple[Place, list[Thread]]] = {}
        order: list[str] = []
        for ch_id in channel_ids:
            place = (guild_id, ch_id)
            proj = self.channel_project(*place)
            if proj not in by_project:
                by_project[proj] = (place, [])
                order.append(proj)
        for proj, thread in core.list_all_threads():
            if (entry := by_project.get(proj)) is not None:
                entry[1].append(thread)
        with self._lock:
            for proj in order:
                place, threads = by_project[proj]
                self._loaded_projects[proj] = None
                for thread in threads:
                    self._record_known_locked(proj, thread.key)
                    self._places[thread.key] = place
                    self._thread_ids[thread.key] = thread.id
        return [(proj, *by_project[proj]) for proj in order]

    async def ensure_project_loaded(self, core: Core, project: str) -> None:
        with self._lock:
            if project in self._loaded_projects:
                return
        # Core only learns threads through this adapter, so a channel's stored
        # keys are exactly its Discord threads routed before a restart.
        place = self.project_place(project)
        threads = await asyncio.to_thread(core.list_threads, project)
        with self._lock:
            if project not in self._loaded_projects:
                self._loaded_projects[project] = None
                for thread in threads:
                    self._record_known_locked(project, thread.key)
                    self._places[thread.key] = place

    async def is_known_key(self, core: Core, project: str, key: str) -> bool:
        await self.ensure_project_loaded(core, project)
        with self._lock:
            if (project, key) in self._known_keys:
                return True
            evicted = self._known_evicted
        if not evicted:
            return False
        found = await asyncio.to_thread(core.find_thread_by_key, project, key)
        if found is None:
            return False
        place = self.project_place(project)
        with self._lock:
            self._record_known_locked(project, key)
            self._places[key] = place
            self._thread_ids[key] = found.id
        return True

    def resolve_core_place(self, core: Core, key: str) -> tuple[str, Thread] | None:
        with self._lock:
            place = self._places.get(key)
            tid = self._thread_ids.get(key)
        if place is not None:
            project = self.channel_project(*place)
            thread = core.find_thread_by_key(project, key, thread_id=tid)
            if thread is not None:
                with self._lock:
                    self._thread_ids[key] = thread.id
                return project, thread
            return None
        for project, candidate in core.list_all_threads():
            if candidate.key == key:
                resolved_place = self.project_place(project)
                with self._lock:
                    self._places[key] = resolved_place
                    self._thread_ids[key] = candidate.id
                return project, candidate
        return None

    def core_title_of(self, core: Core, project: str, key: str) -> str | None:
        with self._lock:
            tid = self._thread_ids.get(key)
        thread = core.find_thread_by_key(project, key, thread_id=tid)
        if thread is None:
            return None
        with self._lock:
            self._thread_ids[key] = thread.id
        return thread.title

    def snapshot(self, key: str) -> TitleSnapshot | None:
        core = self.core
        if core is None:
            return None
        found = self.resolve_core_place(core, key)
        if found is None:
            return None
        _, thread = found
        sid = int(key)
        created_at = snowflake_timestamp(sid) if sid >= (1 << 22) else None
        return TitleSnapshot(
            title=thread.title,
            title_auto=thread.title_auto,
            title_shown=thread.title_shown,
            created_at=created_at,
        )

    def _resolve(self, key: str) -> tuple[Core, str, str | None] | None:
        with self._lock:
            core = self._core
            place = self._places.get(key)
            tid = self._thread_ids.get(key)
        if core is None:
            return None
        if place is not None:
            return core, self.channel_project(*place), tid
        found = self.resolve_core_place(core, key)
        if found is None:
            return None
        project, thread = found
        return core, project, thread.id

    def record_title_shown(self, key: str, title: str) -> bool:
        resolved = self._resolve(key)
        if resolved is None:
            return False
        core, project, tid = resolved
        return core.record_title_shown(project, key, title, thread_id=tid)

    def unrecord_title_shown(self, key: str, title: str) -> None:
        resolved = self._resolve(key)
        if resolved is None:
            return
        core, project, tid = resolved
        core.unrecord_title_shown(project, key, title, thread_id=tid)

    def confirm_title_shown(self, key: str, title: str) -> None:
        resolved = self._resolve(key)
        if resolved is None:
            return
        core, project, tid = resolved
        core.confirm_title_shown(project, key, title, thread_id=tid)

    async def adopt(self, key: str, base: str) -> None:
        await self._adopt_fn(key, base)
