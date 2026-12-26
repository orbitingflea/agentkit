"""Metadata inspection of GitHub release assets that are too large to inspect in full."""

from __future__ import annotations

import contextlib
import gzip
import io
import re
import subprocess
import tarfile
import zipfile
import zlib
from collections.abc import Generator, Iterator

from agentkit.review._egress.github_http import (
    InspectionPlan,
    MalformedWriteError,
    canonical_plan,
    extract_rest_repo_slug,
)
from agentkit.review._egress.http_wire import SpooledBody

RELEASE_ASSET_MAX_BYTES = 2 * 1024 * 1024 * 1024
_MAX_MEMBER_NAME_BYTES = 128 * 1024
_MAX_UNPACKED_BYTES = 8 * 1024 * 1024 * 1024
_ASSET_PATH_RE = re.compile(r"/repos/[^/]+/[^/]+/releases/\d+/assets/?")
_ARCHIVE_MAGIC: tuple[tuple[str, int, bytes], ...] = (
    ("zip", 0, b"PK\x03\x04"),
    ("tar", 257, b"ustar"),
    ("tar.gz", 0, b"\x1f\x8b"),
    ("tar.zst", 0, b"\x28\xb5\x2f\xfd"),
)
_DAMAGED_ARCHIVE_ERRORS = (
    tarfile.TarError,
    zipfile.BadZipFile,
    gzip.BadGzipFile,
    zlib.error,
    EOFError,
    UnicodeDecodeError,
    NotImplementedError,
)


def is_release_asset_upload(method: str, host: str, path: str) -> bool:
    """Return True for a POST that uploads a release asset to GitHub."""
    return (
        method == "POST"
        and host == "uploads.github.com"
        and _ASSET_PATH_RE.fullmatch(path) is not None
    )


def _tar_member_names(tar: tarfile.TarFile) -> Iterator[str]:
    for member in tar:
        yield member.name
        if member.offset_data + member.size > _MAX_UNPACKED_BYTES:
            raise tarfile.ReadError("unpacked archive exceeds the inspection limit")


@contextlib.contextmanager
def _open_member_names(
    archive_format: str, file: io.RawIOBase
) -> Generator[Iterator[str], None, None]:
    file.seek(0)
    if archive_format == "zip":
        with zipfile.ZipFile(file) as archive:
            yield iter(archive.namelist())
    elif archive_format == "tar.zst":
        with (
            subprocess.Popen(
                ["zstd", "-dcq"],
                stdin=file.fileno(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            ) as unpack,
            tarfile.open(fileobj=unpack.stdout, mode="r|", errors="replace") as tar,
        ):
            yield _tar_member_names(tar)
    else:
        mode = "r:gz" if archive_format == "tar.gz" else "r:"
        with tarfile.open(fileobj=file, mode=mode, errors="replace") as tar:
            yield _tar_member_names(tar)


def _list_archive(file: io.RawIOBase) -> dict[str, object] | None:
    file.seek(0)
    start = file.read(512) or b""
    archive_format = next(
        (name for name, at, magic in _ARCHIVE_MAGIC if start.startswith(magic, at)),
        None,
    )
    if archive_format is None:
        return None
    members: list[str] = []
    complete = False
    budget = _MAX_MEMBER_NAME_BYTES
    try:
        with _open_member_names(archive_format, file) as names:
            for name in names:
                budget -= len(name.encode("utf-8"))
                if budget < 0:
                    break
                members.append(name)
            else:
                complete = True
    except FileNotFoundError as exc:
        raise MalformedWriteError(
            "inspecting a .zst release asset needs `zstd` on PATH"
        ) from exc
    except _DAMAGED_ARCHIVE_ERRORS:
        if not members:
            return None
    return {
        "format": archive_format,
        "members": members,
        "members_complete": complete,
    }


def inspect_large_release_asset(
    *,
    host: str,
    path: str,
    query: str,
    content_type: str | None,
    content_encoding: str | None,
    body: SpooledBody,
) -> InspectionPlan:
    """Describe a spooled release asset by size, SHA-256, and archive member names."""
    if (content_encoding or "identity").strip().lower() != "identity":
        raise MalformedWriteError(
            f"unsupported Content-Encoding {content_encoding!r} on a large release asset"
        )
    asset: dict[str, object] = {
        "content_type": content_type,
        "sha256": body.sha256,
        "size_bytes": body.size,
    }
    archive = _list_archive(body.file)
    if archive is not None:
        asset["archive"] = archive
    return canonical_plan(
        method="POST",
        host=host,
        path=path,
        query=query,
        repo_slug=extract_rest_repo_slug(path),
        content={"release_asset": asset},
    )
