"""Changes between two versions of a file, computed by `rdiff` from librsync."""

from __future__ import annotations

import contextlib
import hashlib
import shutil
import subprocess
import tempfile
from collections.abc import Generator
from typing import IO, BinaryIO

from agentkit._store_access._types import StoreError

_PROGRAM = "rdiff"
_CHUNK_SIZE = 64 * 1024

DELTA_ENCODING = "rdiff, gzip"


def can_delta() -> bool:
    """Return whether this machine has the program."""
    return shutil.which(_PROGRAM) is not None


def signature(old: BinaryIO) -> bytes:
    """Return the checksums of the blocks of a file."""
    proc = subprocess.run(
        [_PROGRAM, "signature", "/dev/stdin"],
        stdin=old,
        stdout=subprocess.PIPE,
        check=False,
    )
    if proc.returncode:
        raise StoreError(f"{_PROGRAM} signature failed with {proc.returncode}")
    return proc.stdout


def write_delta(old_signature: bytes, new: IO[bytes], delta: IO[bytes]) -> str:
    """Write what changed since the signed version and return the SHA-256 of `new`."""
    hasher = hashlib.sha256()
    with tempfile.NamedTemporaryFile() as signed:
        signed.write(old_signature)
        signed.flush()
        with subprocess.Popen(
            [_PROGRAM, "delta", signed.name, "-"], stdin=subprocess.PIPE, stdout=delta
        ) as proc:
            assert proc.stdin
            while chunk := new.read(_CHUNK_SIZE):
                hasher.update(chunk)
                proc.stdin.write(chunk)
    if proc.returncode:
        raise StoreError(f"{_PROGRAM} delta failed with {proc.returncode}")
    return hasher.hexdigest()


@contextlib.contextmanager
def patched(old: BinaryIO, delta_path: str) -> Generator[IO[bytes]]:
    """Yield the new version, which ends early or is wrong if the delta does not fit."""
    with subprocess.Popen(
        [_PROGRAM, "patch", "/dev/stdin", delta_path],
        stdin=old,
        stdout=subprocess.PIPE,
    ) as proc:
        assert proc.stdout
        yield proc.stdout
