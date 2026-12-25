"""Attachment inputs (paths, open files, received fds) and their stored copies."""

from __future__ import annotations

import contextlib
import fcntl
import io
import os
import shutil
import stat
from collections.abc import Generator, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from agentkit.chat._fsio import fsync_dir

Attachment = tuple[str, io.BufferedIOBase]
FileInput = str | Attachment
StagedFiles = tuple[Path, tuple[str, ...]]


def close_fds(fds: list[int]) -> None:
    """Close and drain all file descriptors in `fds`."""
    while fds:
        fd = fds.pop()
        try:
            os.close(fd)
        except OSError:
            pass


def validate_attachment_name(name: object) -> str:
    """Ensure an attachment display name is a single safe UTF-8 basename."""
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise ValueError(f"Invalid attachment name: {name!r}")
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"Invalid attachment name: {name!r}") from None
    return name


def open_regular_file_fd(path: str) -> tuple[str, int]:
    """Open `path` non-blocking, verify it is a regular file, and return `(name, fd)`."""
    if not isinstance(path, str):
        raise TypeError("file path must be a string")
    if not path:
        raise ValueError("file path must be non-empty")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"Cannot attach {path!r}: {exc.strerror}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Cannot attach {path!r}: not a regular file")
        name = validate_attachment_name(Path(path).name)
    except BaseException:
        os.close(fd)
        raise
    return name, fd


def open_ipc_attachments(
    names: object,
    fds: list[int],
    stack: contextlib.ExitStack,
) -> list[Attachment]:
    """Bind validated `SCM_RIGHTS` file descriptors to attachment names in `stack`."""
    if isinstance(names, str) or not isinstance(names, Sequence):
        raise TypeError("files must be a sequence of filenames")
    if len(names) != len(fds):
        raise ValueError("file attachments require matching file descriptors")
    attachments: list[Attachment] = []
    for raw_name in names:
        name = validate_attachment_name(raw_name)
        fd = fds.pop(0)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"Cannot attach {name!r}: not a regular file")
            mode = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE
            if mode not in (os.O_RDONLY, os.O_RDWR):
                raise ValueError(f"Cannot attach {name!r}: file is not readable")
            os.lseek(fd, 0, os.SEEK_SET)
            fp = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        stack.enter_context(fp)
        attachments.append((name, fp))
    return attachments


def _validate_file_object(name: object, fp: object) -> Attachment:
    clean_name = validate_attachment_name(name)
    if (
        not isinstance(fp, io.BufferedIOBase)
        or fp.closed
        or not fp.readable()
        or not fp.seekable()
    ):
        raise TypeError("file attachment must be an open readable seekable binary file")
    try:
        st = os.fstat(fp.fileno())
    except (AttributeError, io.UnsupportedOperation, OSError):
        raise ValueError(f"Cannot attach {clean_name!r}: not a regular file") from None
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Cannot attach {clean_name!r}: not a regular file")
    fp.seek(0)
    return clean_name, fp


def resolve_attachments(files: object, stack: contextlib.ExitStack) -> list[Attachment]:
    """Open local paths or validate open `(name, fp)` pairs, registering owned fds."""
    if isinstance(files, str) or not isinstance(files, Sequence):
        raise TypeError(
            "files must be a sequence of path strings or (name, file) pairs"
        )
    resolved: list[Attachment] = []
    seen_fds: set[int] = set()
    for item in files:
        if isinstance(item, str):
            name, fd = open_regular_file_fd(item)
            try:
                fp = os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
            stack.enter_context(fp)
            resolved.append((name, fp))
        elif isinstance(item, tuple) and len(item) == 2:
            name, fp = _validate_file_object(item[0], item[1])
            fd = fp.fileno()
            if fd in seen_fds:
                raise ValueError(
                    "Cannot attach the same open file handle more than once"
                )
            seen_fds.add(fd)
            resolved.append((name, fp))
        else:
            raise TypeError(
                "files must be a sequence of path strings or (name, file) pairs"
            )
    return resolved


@contextlib.contextmanager
def staged_attachments(parent: Path, files: object) -> Generator[StagedFiles | None]:
    """Durably copy `files` into a temporary directory in `parent`, named by position."""
    with contextlib.ExitStack() as stack:
        attachments = resolve_attachments(files, stack)
        if not attachments:
            yield None
            return
        parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            stack.enter_context(TemporaryDirectory(prefix=".upload-", dir=parent))
        )
        for index, (_, source) in enumerate(attachments):
            with (staging / str(index)).open("xb") as target:
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
        fsync_dir(staging)
        yield staging, tuple(name for name, _ in attachments)


def keep_staged(staging: Path, directory: Path) -> None:
    """Durably move a staged copy to its final `directory`."""
    directory.parent.mkdir(exist_ok=True)
    staging.rename(directory)
    for path in directory.parents[:2]:
        fsync_dir(path)


def open_stored_attachments(
    directory: Path, names: Sequence[str], stack: contextlib.ExitStack
) -> list[Attachment]:
    """Open the copies kept by `keep_staged`, registering them in `stack`."""
    return [
        (name, stack.enter_context((directory / str(index)).open("rb")))
        for index, name in enumerate(names)
    ]
