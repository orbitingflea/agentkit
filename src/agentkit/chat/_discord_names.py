"""Discord codec, status-prefix helpers, and single-attempt HTTP name port."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Callable
from typing import Any

import agentkit.chat._names_model as m

DISCORD_MAX_THREAD_NAME = 100
# Single code points without U+FE0F so Discord stores exactly what we compare.
STATUS_PREFIXES = {"blocked": "\U0001f514 ", "in_progress": "⏩ ", "done": "✅ "}
_PREFIX_RE = re.compile(r"^(?:(?:\U0001f514|\u23e9|\u2705)\ufe0f?\s+)+")
THREAD_CHANNEL_TYPES = frozenset({10, 11})  # news, public threads
Place = tuple[int, int]
_API_BASE = "https://discord.com/api/v10"
_Stale = Callable[[], bool] | None
_PlaceOf = Callable[[str], Place | None]
_WR = m.WriteResult
logger = logging.getLogger(__name__)
_PARK_KINDS = frozenset({"archived", "forbidden", "gone"})


def type_value(kind: Any) -> Any:
    return getattr(kind, "value", kind)


def status_prefix(status: str | None) -> str:
    return "" if status is None else STATUS_PREFIXES.get(status, "")


def strip_status_prefix(name: str) -> str:
    hit = _PREFIX_RE.match(name)
    return name if hit is None or hit.end() == len(name) else name[hit.end() :]


def has_status_prefix(name: str) -> bool:
    return strip_status_prefix(name) != name


def format_status_title(name: str, prefix: str) -> str:
    return f"{prefix}{strip_status_prefix(name)}"[:DISCORD_MAX_THREAD_NAME].rstrip()


def is_thread_in(channel: Any, place: Place) -> bool:
    ok_t = type_value(getattr(channel, "type", None)) in THREAD_CHANNEL_TYPES
    gid = getattr(getattr(channel, "guild", None), "id", None)
    return ok_t and gid == place[0] and getattr(channel, "parent_id", None) == place[1]


class DiscordCodec:
    """Discord `NameCodec`: 100-char limit, idempotent prefixes, exact base match."""

    def __init__(self, *, strip: bool = False, max_len: int = 100) -> None:
        self.strip, self.max_len = strip, max_len

    def compose(self, base: str, badge: str) -> str:
        return f"{badge}{base}"[: self.max_len].rstrip()

    def split(self, name: str, managed: bool) -> tuple[str, str]:
        base = strip_status_prefix(name) if (managed or self.strip) else name
        return name[: len(name) - len(base)], base

    def matches_base(self, base: str, wire_name: str, managed: bool) -> bool:
        w_badge, _ = self.split(wire_name, managed)
        return self.compose(self.split(base, managed)[1], w_badge) == wire_name

    def urgent(self, badge: str) -> bool:
        return badge.startswith("\U0001f514")


def _finite_nonneg(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    try:
        num = float(val)
    except ValueError:
        return None
    return max(0.0, num) if math.isfinite(num) else None


def _snowflake(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return int(val) if isinstance(val, str) and val.isdigit() else None


def _classify(status: Any, code: Any) -> m.RefuseKind | None:
    if code == 50083:
        return "archived"
    ok = isinstance(status, int) and not isinstance(status, bool)
    if code == 50013 or (ok and status == 403):
        return "forbidden"
    if code == 10003 or (ok and status == 404):
        return "gone"
    return "error" if ok and 400 <= status < 500 else None


class DiscordPort:
    """Discord `NamePort` using raw 1-attempt aiohttp GET/PATCH with ClientTimeout."""

    def __init__(
        self, client: Any, place_of: _PlaceOf, *, io_timeout: float = 10.0
    ) -> None:
        self._client, self._place_of, self._io_timeout = client, place_of, io_timeout
        self._channels: dict[str, Any] = {}
        self._global_timer: asyncio.TimerHandle | None = None
        self._global_event: Any = None
        self._global_deadline = -math.inf

    def _clear_global(self) -> None:
        t, ev = self._global_timer, self._global_event
        self._global_timer = self._global_event = None
        self._global_deadline = -math.inf
        if t is not None:
            t.cancel()
        if ev is not None:
            ev.set()

    def close(self) -> None:
        self._channels.clear()
        self._clear_global()

    def _pause_global(self, http: Any, ra: float) -> None:
        if (gate := getattr(http, "_global_over", None)) is None or ra <= 0:
            return
        loop = asyncio.get_running_loop()
        dl = loop.time() + ra
        if dl <= self._global_deadline and self._global_timer is not None:
            return
        if self._global_timer is not None:
            self._global_timer.cancel()
        gate.clear()
        self._global_event, self._global_deadline = gate, dl
        self._global_timer = loop.call_later(ra, self._clear_global)

    def _err(self, key: str, st: Any, code: Any, body: Any, exc: Any, wr: bool) -> Any:
        k = _classify(st, code)
        if k in _PARK_KINDS:
            self._channels.pop(key, None)
            if not wr:
                if k == "forbidden":
                    return m.Forbidden(str(body))
                return m.Archived() if k == "archived" else m.Gone()
        if not wr:
            return m.ReadFailed(error=exc or RuntimeError(f"HTTP {st}: {body}"))
        det = str(body) if (exc or k in _PARK_KINDS) else f"HTTP {st}: {body}"
        if k:
            return m.WriteRefused(k, det)
        return m.WriteUnclear(error=exc, detail="" if exc else det)

    def _exc(self, key: str, exc: Exception, wr: bool) -> Any:
        if (ra := _finite_nonneg(getattr(exc, "retry_after", None))) is not None:
            return m.WriteLimited(ra) if wr else m.ReadFailed(retry_after=ra, error=exc)
        st, cd = getattr(exc, "status", None), getattr(exc, "code", None)
        return self._err(key, st, cd, exc, exc, wr)

    async def _raw_call(
        self, method: str, key: str, data: str | None = None, is_stale: _Stale = None
    ) -> tuple[bool, Any] | None:
        http = getattr(self._client, "http", None)
        if (session := getattr(http, "_HTTPClient__session", None)) is None:
            return None
        import aiohttp

        wr, gate = data is not None, getattr(http, "_global_over", None)
        if gate is not None and not gate.is_set():
            try:
                async with asyncio.timeout(self._io_timeout):
                    await gate.wait()
            except TimeoutError:
                rem = self._global_deadline - asyncio.get_running_loop().time()
                ok = math.isfinite(rem) and rem > 0
                ra = max(1.0, rem) if ok else self._io_timeout
                if wr:
                    return False, m.WriteAborted("global rate limit wait timed out", ra)
                return False, m.ReadFailed(retry_after=ra)
        if wr and is_stale is not None and is_stale():
            return False, m.WriteAborted(detail="stale before send")
        hdrs = {"Content-Type": "application/json"} if wr else {}
        if isinstance(ua := getattr(http, "user_agent", None), str) and ua:
            hdrs["User-Agent"] = ua
        if isinstance(tok := getattr(http, "token", None), str) and tok:
            hdrs["Authorization"] = f"Bot {tok}"
        to = aiohttp.ClientTimeout(total=self._io_timeout)
        kw: dict[str, Any] = {"headers": hdrs, "allow_redirects": False, "timeout": to}
        if wr:
            kw["data"] = data
        for opt in ("proxy", "proxy_auth"):
            if (val := getattr(http, opt, None)) is not None:
                kw[opt] = val
        try:
            url = f"{_API_BASE}/channels/{int(key)}"
            async with session.request(method, url, **kw) as resp:
                text = await resp.text()
                try:
                    body = json.loads(text)
                except (json.JSONDecodeError, TypeError):
                    body = text
                if resp.status == 429:
                    h = {k.lower(): v for k, v in resp.headers.items()}
                    d = body if isinstance(body, dict) else {}
                    ra = _finite_nonneg(d.get("retry_after"))
                    ra = _finite_nonneg(h.get("retry-after")) if ra is None else ra
                    gl = str(h.get("x-ratelimit-global", "")).lower() == "true"
                    ig, ra = d.get("global") is True or gl, 5.0 if ra is None else ra
                    if ig:
                        self._pause_global(http, ra)
                    if wr:
                        return False, m.WriteLimited(ra, ig)
                    return False, m.ReadFailed(ra, is_global=ig)
                if 200 <= resp.status < 300:
                    return True, body
                cd = body.get("code") if isinstance(body, dict) else None
                return False, self._err(key, resp.status, cd, body, None, wr)
        except Exception as exc:
            logger.debug("Discord %s failed for thread %s", method, key, exc_info=True)
            return False, m.WriteUnclear(error=exc) if wr else m.ReadFailed(error=exc)

    def _finish(
        self, key: str, ok_p: bool, raw: Any, arch: bool, ch: Any = None
    ) -> m.ReadResult:
        name = raw if isinstance(raw, str) else ""
        if not ok_p or arch:
            self._channels.pop(key, None)
            return m.Moved() if not ok_p else m.Archived(name)
        if ch is not None:
            self._channels[key] = ch
        if ch is not None or name:
            return m.Live(name)
        return m.ReadFailed(error=ValueError("Missing thread name"))

    async def read(self, key: str) -> m.ReadResult:
        place = self._place_of(key)
        if (raw := await self._raw_call("GET", key)) is not None:
            ok, val = raw
            if not ok:
                return val
            if not isinstance(val, dict):
                return m.ReadFailed(error=ValueError("Unexpected channel payload"))
            ok_p = place is None or (
                val.get("type") in THREAD_CHANNEL_TYPES
                and _snowflake(val.get("guild_id")) == place[0]
                and _snowflake(val.get("parent_id")) == place[1]
            )
            meta = val.get("thread_metadata")
            arch = isinstance(meta, dict) and meta.get("archived") is True
            return self._finish(key, ok_p, val.get("name"), arch)
        # Fallback omits `asyncio.timeout` (no-cancel rule preserving discord.py's
        # `_global_over`); real clients bound `client.http.request` via `wrap_http_timeout`.
        try:
            ch = await self._client.fetch_channel(int(key))
        except Exception as exc:
            logger.debug("Discord read failed for thread %s", key, exc_info=True)
            return self._exc(key, exc, False)
        ok_p = place is None or is_thread_in(ch, place)
        arch = bool(getattr(ch, "archived", False))
        return self._finish(key, ok_p, getattr(ch, "name", ""), arch, ch)

    async def write(self, key: str, name: str, *, is_stale: _Stale = None) -> _WR:
        data = json.dumps({"name": name})
        if (raw := await self._raw_call("PATCH", key, data, is_stale)) is not None:
            return m.WriteOk() if raw[0] else raw[1]
        if is_stale is not None and is_stale():
            return m.WriteAborted(detail="stale before edit")
        ch = self._channels.get(key) or self._client.get_channel(int(key))
        if ch is None:
            return m.WriteAborted(detail="channel not cached for edit", retry_after=1.0)
        try:
            async with asyncio.timeout(self._io_timeout):
                await ch.edit(name=name)
            return m.WriteOk()
        except Exception as exc:
            logger.debug("Discord edit failed for thread %s", key, exc_info=True)
            return self._exc(key, exc, True)
