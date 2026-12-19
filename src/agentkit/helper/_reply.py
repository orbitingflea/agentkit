"""Merged-session prompt framing and JSON reply parsing."""

import importlib
import json
import logging
import re
from collections.abc import Callable, Collection
from typing import Any

from agentkit.helper import Config, Ctx, Cursor, HookEvent, Plugin, Post, State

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


def delivered_receipts_for(state: State | None, plugin_name: str) -> tuple[str, ...]:
    if state is None:
        return ()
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
    delivered = [
        suffix
        for k in state.get("delivered", ())
        if k.startswith(pfx)
        and (suffix := k[len(pfx) :])
        and not (suffix.startswith("#") and suffix[1:].isdigit())
    ]
    return tuple(dict.fromkeys((*recent, *delivered)))


def load_plugins(
    conf: Config,
    helper_name: str,
    evs: tuple[HookEvent, ...],
    base: Cursor | None,
    *,
    stateless: bool,
    handled: set[str],
    log: logging.Logger,
    max_input_tokens: int | None = None,
    state: State | None = None,
) -> tuple[list[_LoadedItem], int, list[str]]:
    bound_count = 0
    loaded: list[_LoadedItem] = []
    failed: list[str] = []
    for name, row in conf.get("plugin", {}).items():
        if row.get("helper") != helper_name:
            continue
        bound_count += 1
        try:
            plugin: Plugin = importlib.import_module(row["entry"]).PLUGIN
            pre_text = (
                ""
                if stateless and callable(getattr(plugin, "requests", None))
                else plugin.preamble(
                    Ctx(
                        evs,
                        base,
                        row.get("options", {}),
                        max_input_tokens=max_input_tokens,
                        delivered_receipts=delivered_receipts_for(state, name),
                    )
                )
            )
            loaded.append((name, row, plugin, pre_text))
        except Exception:
            if name not in handled:
                failed.append(name)
            log.exception("plugin %s failed", name)
    return loaded, bound_count, failed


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
    max_input_tokens: int | None = None,
    state: State | None = None,
) -> list[_ActiveItem]:
    active: list[_ActiveItem] = []
    for name, row, plugin, pre_text in items:
        if name in handled:
            continue
        ctx = Ctx(
            events,
            cur,
            row.get("options", {}),
            max_input_tokens=max_input_tokens,
            delivered_receipts=delivered_receipts_for(state, name),
        )
        try:
            text = plugin.prompt(ctx)
        except Exception:
            if name not in failed:
                failed.append(name)
            log.exception("plugin %s prompt failed", name)
            continue
        if text:
            active.append((name, row, plugin, pre_text, text, ctx))
        elif name not in handled:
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
            if mark_fail and name not in failed:
                failed.append(name)
            return err, not mark_fail
        assert posts is not None
        deliver_posts(name, posts)
        if name not in handled:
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
            if name not in failed:
                failed.append(name)
            continue
        val = parsed[name]
        sub = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        posts, err, mark_fail = _call_handle(
            plugin, ctx, _SubRecord(rec, sub), name, log
        )
        if err is not None:
            if mark_fail:
                if name not in failed:
                    failed.append(name)
            else:
                retry_err = retry_err or err
            continue
        assert posts is not None
        deliver_posts(name, posts)
        newly.append(name)
    for name in newly:
        if name not in handled:
            handled.append(name)
    if retry_err is not None:
        return retry_err, True
    if not newly and not handled:
        return "no active plugin handled merged reply", False
    return None, False


def _merged_preamble(items: list[_LoadedItem]) -> str:
    sections = [f"[plugin:{name}]\n{pre}" for name, _, _, pre in items]
    example = json.dumps({name: "..." for name, _, _, _ in items})
    wrapper = (
        "Multiple plugins share this session. Follow each [plugin:<name>] section "
        "above. When a turn requests one plugin, reply directly in that plugin's "
        "required format. When a turn requests multiple plugins, reply with ONE "
        f"JSON object mapping each requested plugin name to its output, e.g. {example}."
    )
    return "\n\n".join([*sections, wrapper])


def _turn_prompt(items: list[_ActiveItem], multi_session: bool) -> str:
    if len(items) == 1:
        name, _, _, _, text, _ = items[0]
        if not multi_session:
            return text
        return (
            f"[plugin:{name}]\n{text}\n\n"
            f"Answer only [plugin:{name}] in its required format."
        )
    sections = [f"[plugin:{name}]\n{text}" for name, _, _, _, text, _ in items]
    keys = ", ".join(json.dumps(name) for name, _, _, _, _, _ in items)
    sections.append(f"Reply with one JSON object containing keys: {keys}.")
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
    if not parts:
        return text
    parts.append(text[last:])
    return "".join(parts)


def _select_candidate(
    candidates: list[tuple[int, dict[str, Any]]], req: set[str]
) -> dict[str, Any] | None:
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    if not req:
        return candidates[-1][1]
    full = [obj for _, obj in candidates if req <= obj.keys()]
    if full:
        return full[-1]
    best: dict[str, Any] | None = None
    best_hits = 0
    for _, obj in candidates:
        hits = len(req & obj.keys())
        if hits >= best_hits and hits > 0:
            best = obj
            best_hits = hits
    return best


def _parse_merged_reply(
    reply: Any, keys: Collection[str] = ()
) -> dict[str, Any] | None:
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
        return parsed if (not req or (req & parsed.keys())) else None
    candidates: list[tuple[int, dict[str, Any]]] = []
    masked = _collect_fenced(
        text, _FENCE_RE, lang_group=2, body_group=3, out=candidates
    )
    masked = _collect_fenced(
        masked, _INLINE_FENCE_RE, lang_group=None, body_group=2, out=candidates
    )
    candidates.extend(_scan_json_dicts(masked))
    return _select_candidate(candidates, req)
