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

_SCAN_CHUNK_BYTES = 1 << 20
_BACKWARD_INITIAL_BYTES = 4096
_MAX_PREFILTER_NEEDLES = 16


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


def _parse_index_line(raw_line: str) -> tuple[list[str], str] | None:
    if raw_line.startswith("#"):
        return None
    parts = raw_line.rstrip("\r\n").split("\t")
    if len(parts) < 3 or (parts[0] == "remote_key" and parts[2] == "uid"):
        return None
    if len(parts) >= 6 and parts[4].strip() == "staged":
        return None
    return parts, canonical_provider(parts[1])


def _record_other_owner(
    matches: IndexMatches,
    parts: list[str],
    first: list[str],
    needle: str,
    thread_id: str,
) -> None:
    if first[2] == needle or len(parts) != 10:
        return
    try:
        owner = t3_member_name(json.loads(f'"{first[2]}"'))
    except (json.JSONDecodeError, UnicodeEncodeError):
        return
    if parts[5] == owner:
        matches.other_owners.add(_row(parts, "t3", thread_id))


def _line_bounds(data: bytes, pos: int) -> tuple[int, int]:
    nl = data.rfind(b"\n", 0, pos)
    cr = data.rfind(b"\r", nl + 1, pos)
    start = (cr if cr != -1 else nl) + 1
    end_nl = data.find(b"\n", pos)
    end_limit = len(data) if end_nl == -1 else end_nl
    end_cr = data.find(b"\r", pos, end_limit)
    return start, end_limit if end_cr == -1 else end_cr


def _split_complete_lines(buf: bytes) -> tuple[bytes, bytes]:
    nl = buf.rfind(b"\n")
    cr = buf.rfind(b"\r", nl + 1)
    last_br = cr if cr != -1 else nl
    if last_br == -1:
        return b"", buf
    if last_br == len(buf) - 1 and buf[last_br] == 13:
        prev_nl = buf.rfind(b"\n", 0, last_br)
        prev_cr = buf.rfind(b"\r", prev_nl + 1, last_br)
        last_br = prev_cr if prev_cr != -1 else prev_nl
        if last_br == -1:
            return b"", buf
    scan_end = last_br + 1
    return buf[:scan_end], buf[scan_end:]


def _pread_exact(fd: int, offset: int, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    pos = offset
    while remaining > 0:
        if hasattr(os, "pread"):
            part = os.pread(fd, remaining, pos)
        else:
            saved = os.lseek(fd, 0, os.SEEK_CUR)
            try:
                os.lseek(fd, pos, os.SEEK_SET)
                part = os.read(fd, remaining)
            finally:
                os.lseek(fd, saved, os.SEEK_SET)
        if not part:
            break
        if len(part) == remaining and not chunks:
            return part
        chunks.append(part)
        pos += len(part)
        remaining -= len(part)
    return b"".join(chunks)


def _find_first_t3_owner(
    fd: int, line_start_offset: int, matched_parts: list[str]
) -> list[str]:
    first = matched_parts
    p0 = matched_parts[0]
    p5 = matched_parts[5:]
    cur_end = line_start_offset
    chunk_size = _BACKWARD_INITIAL_BYTES
    while cur_end > 0:
        raw_start = max(0, cur_end - chunk_size)
        buf = _pread_exact(fd, raw_start, cur_end - raw_start)
        if not buf:
            break
        if raw_start > 0:
            nl = buf.find(b"\n")
            cr = buf.find(b"\r", 0, len(buf) if nl == -1 else nl)
            if nl == -1 and cr == -1:
                chunk_size *= 4
                continue
            cut = cr if cr != -1 else nl
            if buf[cut] == 13 and cut + 1 < len(buf) and buf[cut + 1] == 10:
                cut += 2
            else:
                cut += 1
            if cut >= len(buf):
                chunk_size *= 4
                continue
            chunk_start = raw_start + cut
            chunk = buf[cut:]
        else:
            chunk_start = 0
            chunk = buf

        lower_chunk = chunk.lower()
        search_end = len(lower_chunk)
        while search_end > 0:
            hit = lower_chunk.rfind(b"t3", 0, search_end)
            if hit == -1:
                break
            ls, le = _line_bounds(chunk, hit)
            search_end = ls
            raw_line = chunk[ls:le]
            if raw_line.startswith(b"#"):
                continue
            parsed = _parse_index_line(raw_line.decode("utf-8", errors="replace"))
            if parsed is None or parsed[1] != "t3":
                continue
            prev_parts = parsed[0]
            if prev_parts[0] == p0 and prev_parts[5:] == p5:
                first = prev_parts
            else:
                return first
        cur_end = chunk_start
        chunk_size = min(chunk_size * 4, _SCAN_CHUNK_BYTES)
    return first


def _build_prefilter_needles(
    session_ids: tuple[str, ...], needle: str | None
) -> tuple[tuple[bytes, ...], tuple[bytes, ...]] | None:
    exact: list[bytes] = []
    ci: list[bytes] = []
    for uid in session_ids:
        if not uid or "\ufffd" in uid:
            return None
        if "\n" in uid or "\r" in uid or "\t" in uid:
            continue
        try:
            encoded = uid.encode("utf-8")
        except UnicodeEncodeError:
            continue
        if UUID_RE.fullmatch(uid):
            ci.append(encoded.lower())
        else:
            exact.append(encoded)
    ci_dedup = tuple(dict.fromkeys(ci))
    if needle is not None:
        if not needle or "\ufffd" in needle:
            return None
        try:
            encoded_needle = needle.encode("utf-8")
        except UnicodeEncodeError:
            pass
        else:
            if encoded_needle.lower() not in ci_dedup:
                exact.append(encoded_needle)
    exact_dedup = tuple(dict.fromkeys(exact))
    if len(exact_dedup) + len(ci_dedup) > _MAX_PREFILTER_NEEDLES:
        return None
    return exact_dedup, ci_dedup


def _collect_hits(
    haystack: bytes,
    scan: bytes,
    needles: tuple[bytes, ...],
    hit_lines: set[tuple[int, int]],
) -> None:
    scan_len = len(scan)
    for nb in needles:
        pos = haystack.find(nb)
        while pos != -1:
            ls, le = _line_bounds(scan, pos)
            hit_lines.add((ls, le))
            next_pos = (
                le + 2
                if le + 1 < scan_len and scan[le] == 13 and scan[le + 1] == 10
                else le + 1
            )
            pos = haystack.find(nb, next_pos)


def _read_index_text(
    fd: int,
    matches: IndexMatches,
    session_ids: tuple[str, ...],
    thread_id: str | None,
    needle: str | None,
) -> IndexMatches:
    first: list[str] = []
    with open(fd, "r", encoding="utf-8", errors="replace", closefd=False) as fh:
        for raw_line in fh:
            parsed = _parse_index_line(raw_line)
            if parsed is None:
                continue
            parts, provider = parsed
            if provider != "t3":
                if not session_ids:
                    continue
                key = _native_key(parts[2].strip())
                if key in matches.native:
                    matches.native[key].append(parts)
                continue
            if thread_id is None or needle is None:
                continue
            if not first or first[0] != parts[0] or first[5:] != parts[5:]:
                first = parts
            if parts[2] != needle:
                continue
            matches.threads.append(parts)
            _record_other_owner(matches, parts, first, needle, thread_id)
    return matches


def read_index(
    index_path: Path,
    session_ids: tuple[str, ...] = (),
    thread_id: str | None = None,
) -> IndexMatches:
    matches = IndexMatches({_native_key(uid): [] for uid in session_ids})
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
        built = _build_prefilter_needles(session_ids, needle)
        if built is None:
            return _read_index_text(fd, matches, session_ids, thread_id, needle)
        exact_needles, ci_needles = built
        if not exact_needles and not ci_needles:
            return matches

        carry = b""
        base_offset = 0
        while True:
            raw_chunk = os.read(fd, _SCAN_CHUNK_BYTES)
            eof = not raw_chunk
            buf = carry + raw_chunk
            if not buf:
                break
            if eof:
                scan, next_carry = buf, b""
            else:
                scan, next_carry = _split_complete_lines(buf)
                if not scan:
                    carry = next_carry
                    continue

            hit_lines: set[tuple[int, int]] = set()
            if exact_needles:
                _collect_hits(scan, scan, exact_needles, hit_lines)
            if ci_needles:
                _collect_hits(scan.lower(), scan, ci_needles, hit_lines)

            if hit_lines:
                for ls, le in sorted(hit_lines):
                    raw_bytes = scan[ls:le]
                    if raw_bytes.startswith(b"#"):
                        continue
                    parsed = _parse_index_line(
                        raw_bytes.decode("utf-8", errors="replace")
                    )
                    if parsed is None:
                        continue
                    parts, provider = parsed
                    if provider != "t3":
                        if not session_ids:
                            continue
                        key = _native_key(parts[2].strip())
                        if key in matches.native:
                            matches.native[key].append(parts)
                        continue
                    if thread_id is None or needle is None or parts[2] != needle:
                        continue
                    matches.threads.append(parts)
                    if len(parts) == 10:
                        first = _find_first_t3_owner(fd, base_offset + ls, parts)
                        _record_other_owner(matches, parts, first, needle, thread_id)

            base_offset += len(scan)
            carry = next_carry
            if eof:
                break
        return matches
    except OSError as exc:
        raise SessionViewError(
            f"could not read archive index {index_path}: {exc}"
        ) from exc
    finally:
        os.close(fd)
