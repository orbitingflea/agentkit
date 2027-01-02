"""Merged-session prompt framing and JSON reply parsing."""

import importlib
import json
import logging
import re
from collections.abc import Callable, Collection, Mapping
from types import MappingProxyType
from typing import Any

from agentkit._markdown import render
from agentkit.helper import (
    Config,
    Ctx,
    Cursor,
    HookEvent,
    LaunchBudget,
    Plugin,
    Post,
    State,
)

_LoadedItem = tuple[str, Config, Plugin, str]
_ActiveItem = tuple[str, Config, Plugin, str, str, Ctx]
_MAX_DECODE_FAILS = 128
_FENCE_RE = re.compile(
    r"(?m)^[ \t]*(`{3,})([^\r\n]*)\r?\n((?:.*?\r?\n)?)[ \t]*\1[^\S\r\n]*\r?$",
    re.DOTALL,
)
_INLINE_FENCE_RE = re.compile(
    r"(`{3,})(?:json)?[^\S\r\n]*\r?\n(.*?)\r?\n\1",
    re.DOTALL | re.IGNORECASE,
)


class _SubRecord:
    """Lightweight record proxy exposing one plugin's extracted reply."""

    __slots__ = ("_rec", "reply")

    def __init__(self, rec: Any, reply: str) -> None:
        self._rec = rec
        self.reply = reply

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rec, name)


_RECENT_RECEIPTS_LIMIT = 32


def format_receipt_key(key: str, post_key: str, ordinal: int) -> str:
    """Encode a per-post receipt key so keyed `#...` keys never collide with ordinals."""
    if post_key:
        if post_key.startswith("#"):
            prefix = key.removesuffix(post_key)
            return f"{prefix}#{post_key}"
        return key
    return f"{key.removesuffix(':')}:#{ordinal}"


def delivered_receipts_for(state: State, plugin_name: str) -> tuple[str, ...]:
    pfx = f"{plugin_name}:"
    posted = sorted(
        (
            (k[len(pfx) :], ts)
            for k, ts in state.get("posted", {}).items()
            if k.startswith(pfx) and len(k) > len(pfx)
        ),
        key=lambda kv: kv[1],
    )
    recent = [k for k, _ in posted[-_RECENT_RECEIPTS_LIMIT:]]
    delivered: list[str] = []
    for k in state.get("delivered", ()):
        if not k.startswith(pfx):
            continue
        suffix = k[len(pfx) :]
        if not suffix:
            continue
        if suffix.startswith("##"):
            delivered.append(suffix[1:])
        elif suffix.startswith("#") and suffix[1:].isdigit():
            continue
        else:
            delivered.append(suffix)
    return tuple(dict.fromkeys((*recent, *delivered)))


def make_ctx(
    events: tuple[HookEvent, ...],
    cursor: Cursor | None,
    row: Config,
    max_input_tokens: int | None,
    delivered_receipts: tuple[str, ...],
    *,
    request_prompt_budgets: Mapping[str, LaunchBudget] = MappingProxyType({}),
    event_timestamps: tuple[float | None, ...] = (),
) -> Ctx:
    return Ctx(
        events,
        cursor,
        row.get("options", {}),
        max_input_tokens=max_input_tokens,
        delivered_receipts=delivered_receipts,
        request_prompt_budgets=request_prompt_budgets,
        event_timestamps=event_timestamps,
    )


def load_plugins(
    conf: Config,
    helper_name: str,
    evs: tuple[HookEvent, ...],
    base: Cursor | None,
    *,
    stateless: bool,
    handled: set[str],
    log: logging.Logger,
    max_input_tokens: int | None,
    state: State,
    event_timestamps: tuple[float | None, ...] = (),
) -> tuple[list[_LoadedItem], list[str], list[str]]:
    bound: list[str] = []
    loaded: list[_LoadedItem] = []
    failed: list[str] = []
    for name, row in conf.get("plugin", {}).items():
        if row.get("helper") != helper_name:
            continue
        bound.append(name)
        try:
            plugin: Plugin = importlib.import_module(row["entry"]).PLUGIN
            pre_text = (
                ""
                if stateless and callable(getattr(plugin, "requests", None))
                else plugin.preamble(
                    make_ctx(
                        evs,
                        base,
                        row,
                        max_input_tokens,
                        delivered_receipts_for(state, name),
                        event_timestamps=event_timestamps,
                    )
                )
            )
            loaded.append((name, row, plugin, pre_text))
        except Exception:
            if name not in handled:
                failed.append(name)
            log.exception("plugin %s failed", name)
    return loaded, bound, failed


def tools_and_preamble(items: list[_LoadedItem]) -> tuple[list[str], str]:
    return (
        sorted({t for _, _, q, _ in items for t in getattr(q, "mcp_tools", ())}),
        items[0][3] if len(items) == 1 else _merged_preamble(items),
    )


def collect_active(
    items: list[_LoadedItem],
    events: tuple[HookEvent, ...],
    cur: Cursor | None,
    handled: list[str],
    failed: list[str],
    log: logging.Logger,
    *,
    max_input_tokens: int | None,
    state: State,
    event_timestamps: tuple[float | None, ...] = (),
) -> list[_ActiveItem]:
    active: list[_ActiveItem] = []
    for name, row, plugin, pre_text in items:
        if name in handled:
            continue
        ctx = make_ctx(
            events,
            cur,
            row,
            max_input_tokens,
            delivered_receipts_for(state, name),
            event_timestamps=event_timestamps,
        )
        try:
            text = plugin.prompt(ctx)
        except Exception:
            failed.append(name)
            log.exception("plugin %s prompt failed", name)
            continue
        if text:
            active.append((name, row, plugin, pre_text, text, ctx))
        else:
            handled.append(name)
    return active


def _call_handle(
    plugin: Plugin, ctx: Ctx, rec: Any, name: str, log: logging.Logger
) -> tuple[tuple[Post, ...] | None, str | None, bool]:
    try:
        raw = plugin.handle(ctx, rec)
        ctrl = getattr(raw, "agentkit_helper_control", None)
        if ctrl is None:
            return tuple(raw), None, False
        reason = getattr(raw, "reason", None) if ctrl == "retry_batch" else None
    except Exception:
        log.exception("plugin %s handle failed", name)
        return None, f"plugin {name} handle failed", True
    if ctrl == "retry_batch":
        msg = (
            reason
            if isinstance(reason, str) and reason
            else f"plugin {name} requested retry"
        )
        log.info("plugin %s requested retry: %s", name, msg)
        return None, msg, False
    log.warning("plugin %s returned unsupported control %r", name, ctrl)
    return None, f"unsupported control {ctrl!r} from plugin {name}", True


def route_reply(
    active: list[_ActiveItem],
    rec: Any,
    deliver_posts: Callable[[str, tuple[Post, ...]], None],
    handled: list[str],
    failed: list[str],
    log: logging.Logger,
) -> tuple[str | None, bool]:
    if len(active) == 1:
        name, _, plugin, _, _, ctx = active[0]
        posts, err, mark_fail = _call_handle(plugin, ctx, rec, name, log)
        if err is not None:
            if mark_fail:
                failed.append(name)
            return err, not mark_fail
        assert posts is not None
        deliver_posts(name, posts)
        handled.append(name)
        return None, False
    parsed = _parse_merged_reply(
        getattr(rec, "reply", None), [name for name, *_ in active]
    )
    if parsed is None:
        return "unparseable merged reply", False
    newly: list[str] = []
    retry_err: str | None = None
    for name, _, plugin, _, _, ctx in active:
        if name not in parsed:
            log.warning("merged reply missing key %r", name)
            failed.append(name)
            continue
        val = parsed[name]
        sub = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        posts, err, mark_fail = _call_handle(
            plugin, ctx, _SubRecord(rec, sub), name, log
        )
        if err is not None:
            if mark_fail:
                failed.append(name)
            else:
                retry_err = retry_err or err
            continue
        assert posts is not None
        deliver_posts(name, posts)
        newly.append(name)
    handled.extend(newly)
    if retry_err is not None:
        return retry_err, True
    if not newly and not handled:
        return "no active plugin handled merged reply", False
    return None, False


def _merged_preamble(items: list[_LoadedItem]) -> str:
    sections = [
        render("helper/shared#section", name=name, text=pre)
        for name, _, _, pre in items
    ]
    example = json.dumps({name: "..." for name, _, _, _ in items})
    sections.append(render("helper/shared#preamble", example=example))
    return "\n\n".join(sections)


def _turn_prompt(items: list[_ActiveItem], multi_session: bool) -> str:
    if len(items) == 1:
        name, _, _, _, text, _ = items[0]
        if not multi_session:
            return text
        return render("helper/shared#single", name=name, text=text)
    sections = [
        render("helper/shared#section", name=name, text=text)
        for name, _, _, _, text, _ in items
    ]
    keys = ", ".join(json.dumps(name) for name, _, _, _, _, _ in items)
    sections.append(render("helper/shared#reply", keys=keys))
    return "\n\n".join(sections)


def _scan_json_dicts(text: str, offset: int = 0) -> list[tuple[int, dict[str, Any]]]:
    dec = json.JSONDecoder()
    found: list[tuple[int, dict[str, Any]]] = []
    pos = 0
    fails = 0
    n = len(text)
    while pos < n and fails < _MAX_DECODE_FAILS:
        b_obj = text.find("{", pos)
        b_arr = text.find("[", pos)
        if b_obj < 0 and b_arr < 0:
            break
        idx = b_arr if b_obj < 0 else (b_obj if b_arr < 0 else min(b_obj, b_arr))
        try:
            obj, end = dec.raw_decode(text, idx)
        except (ValueError, RecursionError):
            fails += 1
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            found.append((offset + idx, obj))
        pos = end
    return found


def _collect_fenced(
    text: str,
    pattern: re.Pattern[str],
    *,
    lang_group: int | None,
    body_group: int,
    out: list[tuple[int, dict[str, Any]]],
) -> str:
    parts: list[str] = []
    last = 0
    for m in pattern.finditer(text):
        parts.append(text[last : m.start()])
        parts.append(" " * (m.end() - m.start()))
        last = m.end()
        if lang_group is not None and m.group(lang_group).strip().lower() not in (
            "",
            "json",
        ):
            continue
        body = m.group(body_group)
        try:
            parsed = json.loads(body)
        except (ValueError, RecursionError):
            out.extend(_scan_json_dicts(body, m.start(body_group)))
        else:
            if isinstance(parsed, dict):
                out.append((m.start(), parsed))
    parts.append(text[last:])
    return "".join(parts)


def _select_candidate(
    candidates: list[tuple[int, dict[str, Any]]], req: set[str]
) -> dict[str, Any] | None:
    candidates.sort(key=lambda pair: pair[0])
    best: dict[str, Any] | None = None
    best_hits = 0
    for _, obj in candidates:
        hits = len(req & obj.keys())
        if hits >= best_hits and hits > 0:
            best = obj
            best_hits = hits
    return best


def _parse_merged_reply(reply: Any, keys: Collection[str]) -> dict[str, Any] | None:
    if not isinstance(reply, str) or not (text := reply.strip()):
        return None
    req = set(keys)
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        pass
    else:
        if not isinstance(parsed, dict):
            return None
        return parsed if (req & parsed.keys()) else None
    candidates: list[tuple[int, dict[str, Any]]] = []
    masked = _collect_fenced(
        text, _FENCE_RE, lang_group=2, body_group=3, out=candidates
    )
    masked = _collect_fenced(
        masked, _INLINE_FENCE_RE, lang_group=None, body_group=2, out=candidates
    )
    candidates.extend(_scan_json_dicts(masked))
    return _select_candidate(candidates, req)
