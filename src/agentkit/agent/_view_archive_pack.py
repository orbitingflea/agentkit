from __future__ import annotations

import io
import json
import os
import re
import zlib
from datetime import datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_archive_cache import _LIMIT, open_object
from agentkit.agent._view_archive_config import (
    UUID_RE,
    ArchiveConfig,
    ArchiveMatch,
    extract_path_query,
    is_jsonl_name,
    view_provider_name,
)
from agentkit.agent._view_archive_index import IndexRow, t3_member_name

_FRAME_SIZE = 16 << 20
_DIGEST = re.compile("[0-9a-f]{64}")


class Version(NamedTuple):
    provider: str
    uid: str
    origin: str
    rel: str
    mtime: str
    version: int
    size: int
    digest: str
    kind: str


class Frame(NamedTuple):
    name: str
    offset: int
    size: int
    total: int


class Member(NamedTuple):
    source: Version
    frames: tuple[Frame, ...]
    metadata: dict[str, object] | None = None

    def match(self, root: Path | ArchiveConfig) -> ArchiveMatch:
        return ArchiveMatch(
            Path(self.source.origin),
            view_provider_name(self.source.provider),
            partial(self.read, root),
        )

    def read(self, root: Path | ArchiveConfig) -> bytes:
        stream = io.BytesIO()
        try:
            for frame in self.frames:
                decoder = zlib.decompressobj(31)
                chunk = decoder.decompress(
                    _read_object(root, frame.name, frame), _FRAME_SIZE + 1
                )
                if (
                    not chunk
                    or not decoder.eof
                    or decoder.unused_data
                    or len(chunk) > _FRAME_SIZE
                    or stream.tell() + len(chunk) > self.source.size
                ):
                    raise ValueError(frame.name)
                stream.write(chunk)
        except (OSError, ValueError, zlib.error) as exc:
            raise SessionViewError(
                {"pack1": self.source.rel, "frame": str(exc)}
            ) from exc
        data = stream.getvalue()
        if (
            len(data) != self.source.size
            or sha256(data).hexdigest() != self.source.digest
        ):
            raise SessionViewError(
                {"pack1": self.source.rel, "sha256": self.source.digest}
            )
        return data


def _read_object(
    root: Path | ArchiveConfig, name: str, frame: Frame | None = None
) -> bytes:
    total = frame.total if frame is not None else None
    with open_object(root, name, total) as (fd, size):
        if frame is None:
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(size)
            if sha256(data).hexdigest() + ".batch" != name:
                raise ValueError(name)
        else:
            data = os.pread(fd, frame.size, frame.offset)
            if len(data) != frame.size:
                raise ValueError(name)
        return data


def _origin(source: Version) -> Path:
    path = Path(source.origin)
    if (
        not path.is_absolute()
        or str(path) != source.origin
        or ".." in path.parts
        or any(c in source.origin for c in "\0\t\r\n")
        or not source.rel
        or not source.origin.endswith("/" + source.rel)
    ):
        raise ValueError(source.rel)
    if any(part in ("", ".", "..") for part in source.rel.split("/")):
        raise ValueError(source.rel)
    return path


def _kind(source: Version) -> str:
    path = _origin(source)
    if not is_jsonl_name(path.name):
        return "attachment"
    parts = source.rel.split("/")
    uid = source.uid.lower()
    if source.provider == "claude":
        _, _, preferred = extract_path_query(path)
        if preferred and preferred.startswith("subagents/"):
            if parts[0].lower() == uid and "/".join(parts[1:]) == preferred:
                return "child"
        elif path.stem.lower() == uid and source.rel == path.name:
            return "primary"
    elif source.provider == "antigravity":
        owner, _, _ = extract_path_query(path)
        if path.name == "transcript_full.jsonl" and owner and owner.lower() == uid:
            return "primary"
    elif source.provider == "codex" and path.stem.lower().endswith(uid):
        return "primary"
    raise ValueError(source.rel)


def _frame(parts: object) -> Frame:
    if not isinstance(parts, list):
        raise TypeError
    frame = Frame(*parts)
    if (
        not re.fullmatch(r"[0-9a-f]{64}\.gz", frame.name)
        or any(type(n) is not int for n in frame[1:])
        or not 0 <= frame.offset < frame.offset + frame.size <= frame.total <= _LIMIT
    ):
        raise ValueError
    return frame


def _metadata(
    source: Version, row: IndexRow, extra: list[object]
) -> dict[str, object] | None:
    if source.provider != "t3":
        if (
            extra
            or not UUID_RE.fullmatch(source.uid)
            or _kind(source) != source.kind
            or source.kind not in ("primary", "child")
        ):
            raise ValueError
        return None

    (metadata,) = extra
    if (
        source.kind != "t3thread1"
        or source.origin != ""
        or source.rel != t3_member_name(source.uid)
        or not isinstance(metadata, dict)
        or not isinstance(metadata.get("aliases"), list)
    ):
        raise ValueError
    if row.uid != source.uid and not any(
        isinstance(alias, list) and len(alias) == 2 and alias[1] == row.uid
        for alias in metadata["aliases"]
    ):
        raise ValueError
    return metadata


class Group(NamedTuple):
    indexed: Member
    siblings: list[tuple[Version, list[object], list[object]]]

    def attachments(self) -> tuple[Member, ...]:
        primary = self.indexed.source
        if primary.kind != "primary":
            raise SessionViewError({"uid": primary.uid, "kind": primary.kind})
        seen = {primary.rel}
        members = []
        for source, parts, extra in self.siblings:
            try:
                if not isinstance(source.rel, str) or source.rel in seen:
                    raise ValueError
                seen.add(source.rel)
                if source.kind == "child":
                    continue
                _origin(source)
                stamp = datetime.strptime(source.mtime, "%Y-%m-%dT%H:%M:%SZ")
                if (
                    source.kind != "attachment"
                    or extra
                    or "\\" in source.rel
                    or not source.rel.isprintable()
                    or source.rel.strip() != source.rel
                    or type(source.size) is not int
                    or not len(parts) <= source.size <= len(parts) * _FRAME_SIZE
                    or not _DIGEST.fullmatch(source.digest)
                    or stamp.isoformat() + "Z" != source.mtime
                ):
                    raise ValueError
                members.append(Member(source, tuple(_frame(part) for part in parts)))
            except (ValueError, TypeError) as exc:
                raise SessionViewError(
                    {"uid": primary.uid, "attachment": source.rel}
                ) from exc
        return tuple(sorted(members, key=lambda item: item.source.rel))


def load_member(root: Path | ArchiveConfig | None, row: IndexRow) -> Member:
    return load_group(root, row, include_attachments=False).indexed


def load_group(
    root: Path | ArchiveConfig | None, row: IndexRow, *, include_attachments: bool
) -> Group:
    path = root.pack_dir if isinstance(root, ArchiveConfig) else root
    if root is None or path is None or not path.is_absolute():
        raise SessionViewError({"transcriptArchive.packDir": str(path)})
    key = row.remote_key
    t3 = row.provider == "t3"
    version = None
    try:
        if (
            row.format != ("t3thread1" if t3 else "pack1")
            or not re.fullmatch(
                r"(?:[^/:\\\x00]+:)?(?:[^/:\\\x00]+/)*sessions/[0-9a-f]{64}\.batch", key
            )
            or any(part in (".", "..") for part in key.split(":")[-1].split("/"))
        ):
            raise ValueError
        data = _read_object(root, key.rsplit("/", 1)[-1])
        selected = None
        siblings = []
        previous = b""
        for line in io.BytesIO(data):
            if line <= previous or not line.endswith(b"\n"):
                raise ValueError
            previous = line
            record = json.loads(line.decode("utf-8"))
            if not isinstance(record, list):
                raise TypeError
            values, parts, *extra = record
            if not isinstance(values, list) or not isinstance(parts, list):
                raise TypeError
            source = Version(*values)
            if source.provider != row.provider:
                continue
            if not isinstance(source.uid, str) or not source.uid:
                raise ValueError
            if t3:
                if source.rel != row.rel and source.digest != row.digest:
                    continue
            elif source.uid.lower() != row.uid.lower():
                continue
            if (
                type(source.version) is not int
                or source.version < 1
                or version not in (None, source.version)
            ):
                raise ValueError
            version = source.version
            if source.rel != row.rel:
                if t3:
                    raise ValueError
                if include_attachments:
                    siblings.append((source, parts, extra))
                continue
            if (
                selected is not None
                or type(source.size) is not int
                or source.size <= 0
                or str(source.size) != row.size
                or source.mtime != row.mtime
                or source.digest != row.digest
                or not _DIGEST.fullmatch(row.digest)
                or not len(parts) <= source.size <= len(parts) * _FRAME_SIZE
            ):
                raise ValueError
            selected = Member(
                source,
                tuple(_frame(part) for part in parts),
                _metadata(source, row, extra),
            )
        if selected is None:
            raise ValueError
        return Group(selected, siblings)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise SessionViewError(
            {
                "format": row.format,
                "remote_key": key,
                "uid": row.uid,
                "rel": row.rel,
                **({"version": version} if t3 and version is not None else {}),
            }
        ) from exc
