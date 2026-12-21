"""Loopback HTTP client and scoped bearer token cache for bounded T3 session views."""

from __future__ import annotations

import datetime
import hashlib
import http.client
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from agentkit.agent._errors import SessionViewError, _T3UnavailableError
from agentkit.agent._proc import ProcError, run_process
from agentkit.agent._view_snapshot import parse_t3_json
from agentkit.agent._view_text import compact_text
from agentkit.agent._view_types import SessionViewKind

HTTP_MAX_PAGE_LIMIT = 100
_SESSION_VIEW_HTTP_PATH = "/api/fork/session-view"
_TOKEN_REFRESH_MARGIN_SECONDS = 300.0
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kw: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _RejectRedirects)


def _runtime_origin(base_dir: str | None) -> tuple[str, str] | None:
    resolved = (
        os.path.normpath(os.path.abspath(os.path.expanduser(base_dir)))
        if base_dir is not None
        else str(Path.home() / ".t3")
    )
    path = Path(resolved) / "userdata" / "server-runtime.json"
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    origin = data.get("origin") if isinstance(data, Mapping) else None
    if not isinstance(origin, str) or not origin.strip():
        return None
    try:
        parts = urllib.parse.urlsplit(origin.strip())
        port = parts.port
    except ValueError:
        return None
    if (
        parts.scheme != "http"
        or parts.hostname not in _LOOPBACK_HOSTS
        or port is None
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        return None
    return resolved, origin.strip().rstrip("/")


def _load_token(cache_path: Path, origin: str) -> str | None:
    if cache_path.is_symlink() or not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping) or data.get("origin") != origin:
        return None
    token, exp = data.get("token"), data.get("expires_at")
    if (
        isinstance(token, str)
        and token
        and isinstance(exp, (int, float))
        and not isinstance(exp, bool)
        and float(exp) - time.time() > _TOKEN_REFRESH_MARGIN_SECONDS
    ):
        return token
    return None


def _save_token(cache_path: Path, origin: str, token: str, expires_at: float) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(cache_path.parent, 0o700)
        fd, tmp = tempfile.mkstemp(prefix=".tok-", dir=cache_path.parent)
        try:
            os.fchmod(fd, 0o600)
            body = json.dumps(
                {"origin": origin, "token": token, "expires_at": expires_at}
            ).encode("utf-8")
            with os.fdopen(fd, "wb") as fh:
                fh.write(body)
            os.replace(tmp, cache_path)
        except BaseException:
            os.unlink(tmp)
            raise
    except OSError:
        pass


def _mint_token(
    cache_path: Path,
    origin: str,
    base_dir: str | None,
    timeout_seconds: float,
    remaining: float,
) -> str:
    cmd = ["t3", "auth", "session", "issue"]
    if base_dir is not None:
        cmd.extend(["--base-dir", base_dir])
    cmd.extend(
        ["--scope", "orchestration:read", "--label", "agentkit-session-view", "--json"]
    )
    try:
        outcome = run_process(
            cmd, stdin=b"", env=dict(os.environ), timeout_seconds=remaining
        )
    except (OSError, ProcError) as exc:
        raise _T3UnavailableError(f"could not start t3: {exc}") from exc
    if outcome.timed_out:
        raise SessionViewError(f"t3 timed out after {timeout_seconds}s")
    stdout = outcome.stdout.decode("utf-8", errors="replace")
    stderr = outcome.stderr.decode("utf-8", errors="replace")
    if outcome.returncode != 0:
        detail = stderr.strip()
        suffix = f": {compact_text(detail, 500)}" if detail else ""
        raise _T3UnavailableError(f"t3 auth exited {outcome.returncode}{suffix}")
    try:
        data = json.loads(stdout)
    except ValueError as exc:
        raise SessionViewError("t3 auth returned invalid JSON") from exc
    token = data.get("token") if isinstance(data, Mapping) else None
    if not isinstance(token, str) or not token:
        raise SessionViewError("t3 auth returned missing token")
    expires_at = time.time() + 3600.0
    raw_exp = data.get("expiresAt")
    if isinstance(raw_exp, str) and raw_exp.strip():
        try:
            dt = datetime.datetime.fromisoformat(raw_exp.strip())
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.UTC)
            expires_at = dt.timestamp()
        except ValueError:
            pass
    _save_token(cache_path, origin, token, expires_at)
    return token


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(4096).decode("utf-8", errors="replace").strip()
    except (OSError, http.client.HTTPException):
        raw = ""
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("message"), str):
                return compact_text(parsed["message"], 500)
        except ValueError:
            pass
        return compact_text(raw, 500)
    return str(exc.reason or exc.code)


def open_t3_http_reader(
    *,
    base_dir: str | None,
    view: SessionViewKind = "trace",
    timeout_seconds: float = 60.0,
) -> Callable[[Mapping[str, str]], Mapping[str, Any]] | None:
    """Open a single-page reader with one authentication context and deadline per read."""
    runtime = _runtime_origin(base_dir)
    if runtime is None:
        return None
    resolved_dir, origin = runtime
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    state_root = (
        Path(xdg)
        if xdg and Path(xdg).is_absolute()
        else Path.home() / ".local" / "state"
    )
    digest = hashlib.sha256(resolved_dir.encode("utf-8")).hexdigest()[:16]
    cache_path = state_root / "agentkit" / "t3-session-view" / f"{digest}.json"
    deadline = time.monotonic() + timeout_seconds

    def remaining() -> float:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise SessionViewError(f"t3 timed out after {timeout_seconds}s")
        return rem

    token = _load_token(cache_path, origin) or _mint_token(
        cache_path, origin, base_dir, timeout_seconds, remaining()
    )

    def fetch(params: Mapping[str, str]) -> Mapping[str, Any]:
        nonlocal token
        url = f"{origin}{_SESSION_VIEW_HTTP_PATH}?{urllib.parse.urlencode(params)}"
        for attempt in range(2):
            req = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
                method="GET",
            )
            try:
                with _OPENER.open(req, timeout=remaining()) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                return parse_t3_json(body, view_label=view)
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    try:
                        cache_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    token = _mint_token(
                        cache_path, origin, base_dir, timeout_seconds, remaining()
                    )
                    continue
                raise _T3UnavailableError(
                    f"t3 HTTP {exc.code}: {_http_error_detail(exc)}"
                ) from exc
            except (
                TimeoutError,
                urllib.error.URLError,
                http.client.HTTPException,
                OSError,
            ) as exc:
                if isinstance(exc, TimeoutError) or isinstance(
                    getattr(exc, "reason", None), TimeoutError
                ):
                    raise SessionViewError(
                        f"t3 timed out after {timeout_seconds}s"
                    ) from exc
                raise _T3UnavailableError(
                    f"could not reach t3 HTTP server: {exc}"
                ) from exc
        raise _T3UnavailableError("t3 HTTP authentication failed")

    return fetch
