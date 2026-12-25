"""Argument checks, time parsing, filtering, and layout for `list` and `read`."""

from __future__ import annotations

import difflib
import math
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, cast

from agentkit._markdown import render
from agentkit.chat._types import Channel, ListedThread, Message
from agentkit.chat._validate import opt_bool, opt_str

ListStatus = Literal["open", "done", "all"]
DEFAULT_LIST_LIMIT = 30
MAX_LIST_LIMIT = 200
_MAX_TITLE_CHARS = 100
_LINE_BREAK_RE = re.compile(r"\r\n|[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029]")
_REL_RE = re.compile(r"^([1-9]\d*)([smhdw])$", re.IGNORECASE)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
_TIME_HINT = "(use e.g. 30m, 6h, 2d, 1w, 2026-12-06, or 2026-12-06T14:00Z)"


@dataclass(frozen=True, slots=True)
class ListQuery:
    channel: str | None = None
    all_channels: bool = False
    status: ListStatus = "open"
    limit: int = DEFAULT_LIST_LIMIT
    search: str | None = None
    since_raw: str | None = None
    until_raw: str | None = None
    since_ts: float | None = None
    until_ts: float | None = None

    @property
    def filtered(self) -> bool:
        s = bool(self.search and self.search.strip())
        return s or self.since_ts is not None or self.until_ts is not None


@dataclass(frozen=True, slots=True)
class UnavailableChannel:
    channel_id: str
    label: str
    error: str


def validate_limit(limit: Any) -> int | None:
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError("limit must be a positive integer")
    return limit


def check_list_status(status: Any) -> ListStatus:
    if status not in ("open", "done", "all"):
        raise ValueError(f"Invalid status: {status!r}")
    return cast(ListStatus, status)


def parse_time_spec(
    raw: str, *, now: float | None = None, is_until: bool = False
) -> float:
    if not isinstance(raw, str):
        raise TypeError("time value must be a string")
    if not (text := raw.strip()):
        raise ValueError(f"Invalid time value: {raw!r} {_TIME_HINT}")
    cur = time.time() if now is None else now
    try:
        if m := _REL_RE.match(text):
            return cur - int(m.group(1)) * _UNITS[m.group(2).lower()]
        if _DATE_RE.match(text):
            d = date.fromisoformat(text)
            dt = datetime(d.year, d.month, d.day, tzinfo=UTC)
            return (
                ((dt + timedelta(days=1)).timestamp() - 1e-6)
                if is_until
                else dt.timestamp()
            )
        if "-" in text and any(sep in text for sep in ("T", "t", " ")):
            dt = datetime.fromisoformat(text)
            return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).timestamp()
    except (ValueError, OverflowError):
        raise ValueError(f"Invalid time value: {raw!r} {_TIME_HINT}") from None
    raise ValueError(f"Invalid time value: {raw!r} {_TIME_HINT}")


def list_args(
    args: Mapping[str, Any],
) -> tuple[str | None, bool, ListStatus, int | None]:
    ch, all_ch = opt_str(args, "channel"), opt_bool(args, "all")
    if all_ch and ch is not None:
        raise ValueError("--all cannot be combined with --channel")
    return (
        ch,
        all_ch,
        check_list_status(args.get("status", "open")),
        validate_limit(args.get("limit")),
    )


def parse_list_query(args: Mapping[str, Any], *, now: float | None = None) -> ListQuery:
    ch, all_ch, st, n = list_args(args)
    lim = DEFAULT_LIST_LIMIT if n is None else n
    if lim > MAX_LIST_LIMIT:
        raise ValueError(
            f"--limit must be <= {MAX_LIST_LIMIT}; use --until <timestamp> to page older threads"
        )
    srch, sr, ur = (
        opt_str(args, "search"),
        opt_str(args, "since"),
        opt_str(args, "until"),
    )
    cur = time.time() if now is None else now
    s_ts = parse_time_spec(sr, now=cur) if sr is not None else None
    u_ts = parse_time_spec(ur, now=cur, is_until=True) if ur is not None else None
    if s_ts is not None and u_ts is not None and s_ts > u_ts:
        raise ValueError("--since must be earlier than --until")
    return ListQuery(ch, all_ch, st, lim, srch, sr, ur, s_ts, u_ts)


def read_args(args: Mapping[str, Any]) -> tuple[str | None, str | None, int | None]:
    t, ch = opt_str(args, "thread"), opt_str(args, "channel")
    if ch is not None and t is None:
        raise ValueError("--channel needs --thread")
    return t, ch, validate_limit(args.get("limit"))


def _one_line(text: str) -> str:
    return _LINE_BREAK_RE.sub(" ", text)


def _hdr(cid: str, labels: Mapping[str, str]) -> str:
    lbl, clean = _one_line(labels.get(cid, "")), _one_line(cid)
    return f"{lbl} ({clean})" if lbl else clean


def format_age(active_at: float, now: float) -> str:
    if active_at <= 0:
        return ""
    d = now - active_at
    if d < 60:
        return "now"
    if d < 3600:
        return f"{int(d // 60)}m ago"
    if d < 86400:
        return f"{int(d // 3600)}h ago"
    if d <= 30 * 86400:
        return f"{int(d // 86400)}d ago"
    return datetime.fromtimestamp(active_at, tz=UTC).strftime("%Y-%m-%d")


def _row_line(r: ListedThread, now: float | None) -> str:
    parts = [_one_line(r.id)]
    if now is not None and (age := format_age(r.active_at, now)):
        parts.append(age)
    if r.key and r.key != r.id:
        parts.append(f"key={_one_line(r.key)}")
    if r.status != "open":
        parts.append(f"({_one_line(r.status)})")
    if now is not None and r.busy:
        parts.append("[busy]")
    t = " ".join(r.title.split())
    if now is not None and len(t) > _MAX_TITLE_CHARS:
        t = t[: _MAX_TITLE_CHARS - 1] + "\u2026"
    if t and t != r.key and (now is None or t != r.id):
        parts.append(t)
    return render("chat/prompts#listing", text=" ".join(parts))


def render_list(
    channels: Sequence[Channel],
    rows: Sequence[ListedThread],
    q: ListQuery,
    *,
    capped_channels: frozenset[str] = frozenset(),
    capped_sources: Sequence[str] = (),
    unavailable: Sequence[UnavailableChannel] = (),
    now: float | None = None,
) -> tuple[str, list[str], int]:
    cur = time.time() if now is None else now
    words = tuple(q.search.lower().split()) if q.search else ()
    matched = [
        r
        for r in rows
        if (q.since_ts is None or r.active_at >= q.since_ts)
        and (q.until_ts is None or r.active_at <= q.until_ts)
        and (
            not words or all(w in f"{r.title}\n{r.id}\n{r.key}".lower() for w in words)
        )
    ]
    matched.sort(key=lambda r: (-r.active_at, r.channel_id, r.id))
    shown, hidden = matched[: q.limit], matched[q.limit :]
    lbls = {r.channel_id: r.channel_label for r in rows if r.channel_label}
    lbls.update({c.id: c.label for c in channels if c.label or c.id not in lbls})
    totals = Counter(r.channel_id for r in matched)
    groups: dict[str, list[ListedThread]] = {}
    for r in shown:
        groups.setdefault(r.channel_id, []).append(r)
    hid_only: dict[str, float] = {}
    for r in hidden:
        if r.channel_id not in groups:
            hid_only[r.channel_id] = max(hid_only.get(r.channel_id, -1.0), r.active_at)

    def _ch(cid: str, n: int) -> str:
        base, tot, cap = _hdr(cid, lbls), totals[cid], cid in capped_channels
        return (
            f"{base} [{n} of {tot}{'+' if cap else ''} shown]"
            if n < tot or cap
            else base
        )

    lines: list[str] = []
    for cid, ms in groups.items():
        lines.append(_ch(cid, len(ms)))
        lines.extend(_row_line(r, cur) for r in ms)
    for cid, _ in sorted(hid_only.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(_ch(cid, 0))
    if not q.filtered:
        empty = sorted({c.id for c in channels} - groups.keys() - hid_only.keys())
        lines.extend(_hdr(cid, lbls) for cid in empty)
    uh = [
        (_hdr(u.channel_id, {u.channel_id: u.label}), u.error)
        for u in sorted(unavailable, key=lambda x: x.channel_id)
    ]
    lines.extend(f"{h} [unavailable]" for h, _ in uh)
    notes = [f"Warning: {h} unavailable: {err}" for h, err in uh]
    cap_msg = f"returned its newest {MAX_LIST_LIMIT} threads for this query; older threads may exist."
    notes.extend(f"Note: {s} {cap_msg}" for s in capped_sources)
    if hidden:
        tot = f"{len(matched)}+" if capped_channels else str(len(matched))
        cnts = Counter(r.channel_id for r in hidden).items()
        top = sorted(cnts, key=lambda kv: (-kv[1], kv[0]))[:3]
        parts = [f"Showing {len(shown)} of {tot} threads."]
        parts.append(f"Most hidden: {', '.join(f'{c} ({n})' for c, n in top)}.")
        if hidden[0].active_at > 0:
            ts = datetime.fromtimestamp(math.ceil(hidden[0].active_at), tz=UTC)
            parts.append(f"Older: --until {ts.strftime('%Y-%m-%dT%H:%M:%SZ')}.")
        un = [
            f
            for ok, f in (
                (not (q.search or "").strip(), "--search <words>"),
                (q.since_raw is None, "--since <when>"),
                (q.channel is None, "--channel <id>"),
                (q.limit < MAX_LIST_LIMIT, f"--limit {MAX_LIST_LIMIT}"),
            )
            if ok
        ]
        if un:
            parts.append(f"Narrow with: {', '.join(un)}.")
        notes.append(" ".join(parts))
    elif not matched:
        scope = f"channel {q.channel}" if q.channel is not None else "all channels"
        s, flts, hints = (q.search or "").strip(), [], []
        if s:
            flts.append(f"--search {s!r}")
        if q.since_raw is not None:
            flts.append(f"--since {q.since_raw}")
        if q.until_raw is not None:
            flts.append(f"--until {q.until_raw}")
        if q.status != "all":
            hints.append("--status all")
        if q.channel is not None:
            hints.append("--all")
        if flts:
            hints.append("broadening filters")
        fdesc = f" matching {' '.join(flts)}" if flts else ""
        htxt = f" Try {' or '.join(hints)}." if hints else ""
        notes.append(f"No {q.status} threads in {scope}{fdesc}.{htxt}")
    return "\n".join(lines), notes, len(shown)


def suggest_channel(unknown: str, channels: Sequence[Channel]) -> Channel | None:
    needle = unknown.strip().lower().lstrip("#")
    if not needle or not channels:
        return None
    pairs = [(c, c.id.lower(), c.label.strip().lower().lstrip("#")) for c in channels]
    preds = (
        lambda i, b: needle in (i, b),
        lambda i, _: i.endswith((f"-{needle}", f":{needle}")),
        lambda i, _: i.endswith(needle),
        lambda i, b: needle in i or (bool(b) and needle in b),
    )
    for pred in preds:
        if (hit := next((c for c, i, b in pairs if pred(i, b)), None)) is not None:
            return hit
    keys: dict[str, Channel] = {}
    for c, i, b in pairs:
        keys.setdefault(i, c)
        if b:
            keys.setdefault(b, c)
    close = difflib.get_close_matches(needle, list(keys), n=1, cutoff=0.5)
    return keys[close[0]] if close else None


def unknown_channel_error(channel: str, channels: Sequence[Channel]) -> str:
    parts = [f"Unknown channel: {channel!r}."]
    if sug := suggest_channel(channel, channels):
        lbl, sid = _one_line(sug.label), _one_line(sug.id)
        parts.append(f"Did you mean {sid} ({lbl})?" if lbl else f"Did you mean {sid}?")
    if channels:
        lbls = {c.id: c.label for c in channels}
        avail = ", ".join(_hdr(c, lbls) for c in sorted(lbls))
        parts.append(f"Available channels: {avail}.")
    return " ".join(parts)


def format_thread_rows(
    channels: Sequence[Channel], rows: Sequence[ListedThread], limit: int | None
) -> str:
    groups: dict[str, list[ListedThread]] = {}
    for r in rows[:limit] if limit is not None else rows:
        groups.setdefault(r.channel_id, []).append(r)
    for cid in sorted({c.id for c in channels} - groups.keys()):
        groups[cid] = []
    lbls = {c.id: c.label for c in channels}
    lines: list[str] = []
    for cid, ms in groups.items():
        lines.append(_hdr(cid, lbls))
        lines.extend(_row_line(m, None) for m in ms)
    return "\n".join(lines)


def indent_lines(text: str) -> str:
    """Indent continuation lines by two spaces to keep column-0 headers unambiguous."""
    return _LINE_BREAK_RE.sub("\n  ", text)


def message_body(msg: Message) -> str:
    """Join a message's text and its attachment names, with indented continuations."""
    parts = ([msg.text] if msg.text else []) + [f"[attachment] {n}" for n in msg.files]
    return indent_lines("\n".join(parts))


def format_messages(messages: Sequence[Message]) -> str:
    """Render messages as `[msg_id] role: text` lines."""
    lines: list[str] = []
    for m in messages:
        ref = f"{m.id} -> {m.reply_to}" if m.reply_to else m.id
        lines.append(f"[{ref}] {m.role}: {message_body(m)}")
    return "\n".join(lines)
