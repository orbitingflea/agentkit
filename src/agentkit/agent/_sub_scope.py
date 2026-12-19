"""Subscription scope addressing and private filesystem helpers."""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import os
import stat
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias

from agentkit.agent._errors import ConfigError, SubscriptionError

T3_TOKEN_PREFIX: Final[str] = "agentkit:t3:v1:"
MAX_SESSION_ID_BYTES: Final[int] = 120
MAX_T3_BASE_DIR_BYTES: Final[int] = 4096
MAX_T3_THREAD_ID_BYTES: Final[int] = 512
LAUNCH_KINDS: Final[frozenset[str]] = frozenset(
    {"interactive-cli", "headless-cli", "acp", "subagent", "t3-thread", "t3-delegate"}
)
_JS_WS: Final[str] = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008"
    "\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)
_B64URL: Final[frozenset[str]] = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
)

SubscriptionScopeKind: TypeAlias = Literal["t3", "session"]


@dataclass(frozen=True, slots=True)
class SubscriptionScope:
    """Resolved subscription scope for a T3 thread or isolated session."""

    kind: SubscriptionScopeKind
    scope_id: str
    token: str
    base_dir: str | None = None
    thread_id: str | None = None
    session_id: str | None = None


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _clean_text(value: object, label: str, max_bytes: int) -> str:
    if not isinstance(value, str) or not value.strip(_JS_WS):
        raise ConfigError(f"{label} must be a non-empty string")
    if "\0" in value or len(value.encode()) > max_bytes:
        raise ConfigError(f"{label} invalid or over {max_bytes} bytes")
    return value


def _decode_t3_token(token: str) -> SubscriptionScope:
    if not token.startswith(T3_TOKEN_PREFIX):
        raise ConfigError(f"invalid opaque target (expected prefix {T3_TOKEN_PREFIX})")
    enc = token[len(T3_TOKEN_PREFIX) :]
    if not enc or len(enc) % 4 == 1 or any(c not in _B64URL for c in enc):
        raise ConfigError("invalid opaque target encoding")
    try:
        padded = enc + "=" * ((4 - len(enc) % 4) % 4)
        obj = json.loads(
            base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", "replace")
        )
    except (binascii.Error, ValueError, RecursionError) as exc:
        raise ConfigError("invalid opaque target payload") from exc
    if not isinstance(obj, dict) or len(obj) != 2:
        raise ConfigError("invalid opaque target fields")
    raw_base = _clean_text(obj.get("b"), "the T3 base directory", MAX_T3_BASE_DIR_BYTES)
    raw_thread = _clean_text(obj.get("t"), "the T3 thread id", MAX_T3_THREAD_ID_BYTES)
    resolved = os.path.normpath(os.path.abspath(raw_base.strip(_JS_WS)))
    if resolved.startswith("//"):
        resolved = "/" + resolved.lstrip("/")
    try:
        base_dir = str(Path(resolved).resolve(strict=True))
    except OSError:
        base_dir = resolved
    thread_id = raw_thread.strip(_JS_WS)
    scope_id = "t3-" + sha256_hex("t3\0" + base_dir + "\0" + thread_id)
    return SubscriptionScope("t3", scope_id, token, base_dir, thread_id)


def _validate_sid(session_id: object) -> str:
    clean = _clean_text(session_id, "the session id", MAX_SESSION_ID_BYTES)
    if ":" in clean:
        raise ConfigError("the session id cannot contain ':'")
    return clean


def resolve_subscription_scope(token: str) -> SubscriptionScope:
    """Resolve an opaque T3 target token or raw session id into its canonical scope."""
    if not isinstance(token, str):
        raise ConfigError("target token must be a string")
    if ":" in token:
        return _decode_t3_token(token)
    sid = _validate_sid(token)
    return SubscriptionScope(
        "session", "s-" + sha256_hex("s\0" + sid), sid, session_id=sid
    )


def scope_from_event(event: Mapping[str, Any]) -> SubscriptionScope:
    """Resolve the canonical subscription scope from a HookEvent payload."""
    if not isinstance(event, Mapping):
        raise ConfigError("hook event must be a JSON object")
    inbox = event.get("inbox_target")
    if inbox is not None:
        if not isinstance(inbox, str):
            raise ConfigError("inbox_target must be a string")
        if inbox.strip(_JS_WS):
            return _decode_t3_token(inbox)
    return resolve_subscription_scope(_validate_sid(event.get("session_id")))


def resolve_home(home: Path | None) -> Path:
    if home is None:
        return Path(os.path.abspath(str(Path.home())))
    raw = os.fspath(home)
    if not isinstance(raw, str) or not raw or "\0" in raw:
        raise ConfigError("home must be a non-empty path without NUL")
    return Path(os.path.abspath(os.path.expanduser(raw)))


def expand_path(raw: Path | str, *, home: Path | None, cwd: Path | None) -> str:
    text = os.fspath(raw)
    if not isinstance(text, str) or not text or "\0" in text:
        raise ConfigError("subscription path must be a non-empty string without NUL")
    expanded = (
        str(resolve_home(home)) + text[1:]
        if text == "~" or text.startswith("~/")
        else os.path.expanduser(text)
    )
    if not os.path.isabs(expanded):
        expanded = os.path.join(
            os.fspath(cwd if cwd is not None else Path.cwd()), expanded
        )
    return os.path.normpath(expanded)


def validate_allow_name(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\0" in value
        or "/" in value
        or "\\" in value
        or "=" in value
        or value in {".", "..", "~"}
        or any(ch.isspace() for ch in value)
    ):
        raise ConfigError(f"invalid allowlist name {value!r}")
    return value


def normalize_allowlist(
    allowlist: Mapping[str, Path | str] | Sequence[tuple[str, Path | str]] | None,
    *,
    home: Path | None,
    cwd: Path | None,
) -> tuple[tuple[str, str], ...] | None:
    if allowlist is None:
        return None
    if isinstance(allowlist, Mapping):
        pairs = list(allowlist.items())
    elif isinstance(allowlist, (str, bytes, bytearray)) or not isinstance(
        allowlist, Sequence
    ):
        raise ConfigError("allowlist must be a mapping or sequence of (name, path)")
    else:
        pairs = list(allowlist)
    resolved: dict[str, str] = {}
    for item in pairs:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ConfigError("allowlist items must be (name, path) pairs")
        raw_name, raw_path = item
        name = validate_allow_name(raw_name)
        path = expand_path(raw_path, home=home, cwd=cwd)
        if name in resolved and resolved[name] != path:
            raise ConfigError(f"conflicting allowlist entries for {name!r}")
        resolved[name] = path
    return tuple(sorted(resolved.items()))


def filter_paths(
    paths: Sequence[str],
    reference: Sequence[str],
    *,
    keep: bool,
    dedup: bool = False,
) -> tuple[str, ...]:
    """Filter paths by exact or realpath membership in reference."""
    ref_exact = set(reference)
    ref_real = {os.path.realpath(p) for p in reference}
    out: list[str] = []
    seen_real: set[str] = set()
    for p in paths:
        real = os.path.realpath(p)
        if (p in ref_exact or real in ref_real) != keep:
            continue
        if dedup:
            if real in seen_real:
                continue
            seen_real.add(real)
        out.append(p)
    return tuple(out)


def intersect_entries(
    entries: Sequence[str], allowlist: tuple[tuple[str, str], ...]
) -> tuple[str, ...]:
    return filter_paths(entries, [p for _, p in allowlist], keep=True, dedup=True)


def resolve_allowlist_items(
    paths: Sequence[Path | str],
    allowlist: tuple[tuple[str, str], ...] | None,
    *,
    home: Path,
    cwd: Path | None,
    action: str,
) -> list[str]:
    if allowlist is None:
        return [expand_path(raw, home=home, cwd=cwd) for raw in paths]
    by_name = dict(allowlist)
    by_exact = {p: p for _, p in allowlist}
    by_real = {os.path.realpath(p): p for _, p in allowlist}
    allowed_desc = ", ".join(f"{name}={p}" for name, p in allowlist) or "(none)"
    resolved: list[str] = []
    for raw in paths:
        text = os.fspath(raw)
        if not isinstance(text, str) or not text or "\0" in text:
            raise ConfigError(
                "subscription path must be a non-empty string without NUL"
            )
        if text in by_name:
            resolved.append(by_name[text])
            continue
        expanded = expand_path(raw, home=home, cwd=cwd)
        if expanded in by_exact:
            resolved.append(by_exact[expanded])
            continue
        real = os.path.realpath(expanded)
        if real in by_real:
            resolved.append(by_real[real])
            continue
        raise ConfigError(
            f"cannot {action} {text!r}: not in allowlist; allowed: {allowed_desc}"
        )
    return resolved


def dir_chain(base: Path, parts: tuple[str, ...], *, create: bool) -> Path | None:
    if create:
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SubscriptionError(f"cannot create {base}: {exc}") from exc
    uid = os.getuid()
    cur = base
    for part in parts:
        cur = cur / part
        if create:
            try:
                os.mkdir(cur, 0o700)
            except FileExistsError:
                pass
            except OSError as exc:
                raise SubscriptionError(f"cannot create {cur}: {exc}") from exc
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            if not create:
                return None
            raise SubscriptionError(f"missing {cur}") from None
        except OSError as exc:
            raise SubscriptionError(f"cannot inspect {cur}: {exc}") from exc
        if not stat.S_ISDIR(st.st_mode):
            raise SubscriptionError(f"{cur} is not a directory")
        if create and st.st_uid == uid and (st.st_mode & 0o077) != 0:
            try:
                os.chmod(cur, 0o700)
            except OSError as exc:
                raise SubscriptionError(f"cannot chmod {cur}: {exc}") from exc
    return cur


def write_private_file(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with open(fd, "wb", closefd=False) as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fd)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise
    finally:
        os.close(fd)


def prune_old_files(
    directory: Path,
    *,
    max_age_seconds: float,
    suffix: str = "",
    exclude: str | None = None,
    now: float | None = None,
) -> int:
    cutoff = (time.time() if now is None else now) - max_age_seconds
    removed = 0
    with contextlib.suppress(OSError):
        for entry in os.scandir(directory):
            if (suffix and not entry.name.endswith(suffix)) or entry.name == exclude:
                continue
            with contextlib.suppress(OSError):
                st = os.lstat(entry.path)
                if stat.S_ISREG(st.st_mode) and st.st_mtime < cutoff:
                    os.unlink(entry.path)
                    removed += 1
    return removed
