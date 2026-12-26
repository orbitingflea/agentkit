from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_archive_config import UUID_RE, canonical_provider


@dataclass(frozen=True, slots=True)
class IndexRow:
    remote_key: str
    provider: str
    uid: str
    rel: str
    mtime: str
    size: str
    format: str
    digest: str


def t3_member_name(uid: str) -> str:
    return sha256(uid.encode()).hexdigest() + ".json"


def _native_key(uid: str) -> str:
    return uid.lower() if UUID_RE.fullmatch(uid) else uid


def _row(parts: list[str], provider: str, uid: str) -> IndexRow:
    if len(parts) < 6:
        raise SessionViewError({"uid": uid, "columns": len(parts)})
    storage = parts[8] if len(parts) > 8 else ""
    stamp = parts[7] if len(parts) > 7 else ""
    return IndexRow(
        remote_key=parts[0].strip(),
        provider=provider,
        uid=uid,
        rel=parts[5] if storage else parts[5].strip(),
        size=parts[6] if len(parts) > 6 else "",
        format=storage,
        digest=parts[9] if len(parts) == 10 else "",
        mtime=stamp if storage else stamp.strip(),
    )


@dataclass
class IndexMatches:
    native: dict[str, list[list[str]]]
    threads: list[list[str]] = field(default_factory=list)
    other_owners: set[IndexRow] = field(default_factory=set)

    def rows(self, uid: str, provider_hint: str | None) -> list[IndexRow]:
        t3 = provider_hint == "t3"
        matches = self.threads if t3 else self.native.get(_native_key(uid), [])
        rows = []
        for parts in matches:
            provider = canonical_provider(parts[1])
            if provider_hint is not None and provider != provider_hint:
                continue
            row = _row(parts, provider, uid if t3 else parts[2].strip())
            if not row.remote_key or (
                row.remote_key.endswith(".batch") and not row.format
            ):
                raise SessionViewError(
                    {"remote_key": row.remote_key, "format": row.format}
                )
            if row.format:
                try:
                    when = datetime.strptime(row.mtime, "%Y-%m-%dT%H:%M:%SZ")
                    if when.isoformat() + "Z" != row.mtime:
                        raise ValueError
                except ValueError as exc:
                    raise SessionViewError({"mtime": row.mtime}) from exc
            rows.append(row)
        return rows


def read_index(
    index_path: Path,
    session_ids: tuple[str, ...] = (),
    thread_id: str | None = None,
) -> IndexMatches:
    matches = IndexMatches({_native_key(uid): [] for uid in session_ids})
    native_uuid = (
        session_ids[0].lower()
        if thread_id is None
        and len(session_ids) == 1
        and UUID_RE.fullmatch(session_ids[0])
        else None
    )
    needle = json.dumps(thread_id, ensure_ascii=False)[1:-1] if thread_id else None
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(index_path, flags)
    except OSError as exc:
        raise SessionViewError(
            f"could not read archive index {index_path}: {exc}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SessionViewError(f"archive index is not a regular file: {index_path}")
        first: list[str] = []
        with open(fd, "r", encoding="utf-8", errors="replace", closefd=False) as fh:
            for raw_line in fh:
                if raw_line.startswith("#"):
                    continue
                if native_uuid is not None and native_uuid not in raw_line.lower():
                    continue
                parts = raw_line.rstrip("\r\n").split("\t")
                if len(parts) < 3 or (parts[0] == "remote_key" and parts[2] == "uid"):
                    continue
                if len(parts) >= 6 and parts[4].strip() == "staged":
                    continue
                if canonical_provider(parts[1]) != "t3":
                    if not session_ids:
                        continue
                    key = _native_key(parts[2].strip())
                    if key in matches.native:
                        matches.native[key].append(parts)
                    continue
                if thread_id is None:
                    continue
                if not first or first[0] != parts[0] or first[5:] != parts[5:]:
                    first = parts
                if parts[2] != needle:
                    continue
                matches.threads.append(parts)
                if first[2] != needle and len(parts) == 10:
                    try:
                        owner = t3_member_name(json.loads(f'"{first[2]}"'))
                    except (json.JSONDecodeError, UnicodeEncodeError):
                        continue
                    if parts[5] == owner:
                        matches.other_owners.add(_row(parts, "t3", thread_id))
        return matches
    except OSError as exc:
        raise SessionViewError(
            f"could not read archive index {index_path}: {exc}"
        ) from exc
    finally:
        os.close(fd)
