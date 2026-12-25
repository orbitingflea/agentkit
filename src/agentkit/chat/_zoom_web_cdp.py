"""Visible Chrome launcher and synchronous Chrome DevTools Protocol client."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

__all__ = [
    "DEFAULT_ZOOM_HOME_URL",
    "CdpClient",
    "CdpError",
    "VisibleChromeProcess",
    "find_chrome_binary",
    "validate_cdp_url",
]

logger = logging.getLogger("agentkit.chat.zoom_web.cdp")

DEFAULT_ZOOM_HOME_URL = "https://app.zoom.us/wc/home"
_CHROME_CANDIDATES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
)


class CdpError(RuntimeError):
    """Raised when Chrome DevTools Protocol transport or JS evaluation fails."""


def find_chrome_binary(explicit: str | None = None) -> str:
    """Locate a real Chrome/Chromium executable or raise `RuntimeError`."""
    if explicit is not None:
        candidate = explicit.strip()
        if not candidate:
            raise ValueError("chrome_binary must be a non-empty string")
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        raise RuntimeError(f"configured Chrome binary is not executable: {explicit!r}")
    for name in _CHROME_CANDIDATES:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise RuntimeError(
        "Chrome/Chromium binary not found on PATH; install Google Chrome or set chrome_binary"
    )


def validate_cdp_url(cdp_url: str) -> str:
    """Validate an `http(s)://` Chrome DevTools endpoint URL."""
    if not isinstance(cdp_url, str) or not cdp_url.strip():
        raise ValueError("cdp_url must be a non-empty string")
    cleaned = cdp_url.strip().rstrip("/")
    parts = urllib.parse.urlsplit(cleaned)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.query
        or parts.fragment
    ):
        raise ValueError(f"cdp_url must be an http(s) URL: {cdp_url!r}")
    return cleaned


def _http_get_json(url: str, *, timeout: float) -> Any:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class VisibleChromeProcess:
    """Launch and supervise a real visible Chrome window with local CDP enabled.

    Never enables headless mode, stealth flags, or automated verification bypasses.
    """

    def __init__(
        self,
        *,
        profile_dir: str | Path,
        initial_url: str = DEFAULT_ZOOM_HOME_URL,
        chrome_binary: str | None = None,
        cdp_port: int = 0,
        pulse_sink: str | None = None,
        display: str | None = None,
        startup_timeout: float = 20.0,
    ) -> None:
        if (
            isinstance(cdp_port, bool)
            or not isinstance(cdp_port, int)
            or not 0 <= cdp_port <= 65535
        ):
            raise ValueError("cdp_port must be an integer from 0 to 65535")
        if not isinstance(initial_url, str) or not initial_url.strip():
            raise ValueError("initial_url must be a non-empty string")
        self._profile_dir = Path(profile_dir).expanduser().resolve()
        self._initial_url = initial_url.strip()
        self._chrome_binary = chrome_binary
        self._requested_port = cdp_port
        self._pulse_sink = pulse_sink
        self._display = display
        self._startup_timeout = startup_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._cdp_url: str = ""
        self._lock = threading.Lock()

    @property
    def cdp_url(self) -> str:
        """Local HTTP DevTools URL (`http://127.0.0.1:<port>`) once started."""
        return self._cdp_url

    @property
    def argv(self) -> list[str]:
        """Return the launch argv for the visible Chrome browser."""
        binary = find_chrome_binary(self._chrome_binary)
        return [
            binary,
            f"--user-data-dir={self._profile_dir}",
            "--remote-debugging-address=127.0.0.1",
            f"--remote-debugging-port={self._requested_port}",
            "--no-first-run",
            "--no-default-browser-check",
            "--autoplay-policy=no-user-gesture-required",
            self._initial_url,
        ]

    def start(self) -> str:
        """Start visible Chrome and wait until its local CDP endpoint answers."""
        with self._lock:
            if self._proc is not None and self._cdp_url:
                return self._cdp_url
            self._profile_dir.mkdir(parents=True, exist_ok=True)
            port_file = self._profile_dir / "DevToolsActivePort"
            if self._requested_port == 0:
                try:
                    port_file.unlink()
                except FileNotFoundError:
                    pass
            env = os.environ.copy()
            if self._pulse_sink:
                env["PULSE_SINK"] = self._pulse_sink
            if self._display:
                env["DISPLAY"] = self._display
            err_log = self._profile_dir / "chrome-stderr.log"
            with err_log.open("wb") as err_fh:
                proc = subprocess.Popen(
                    self.argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=err_fh,
                    env=env,
                )
            self._proc = proc
        try:
            url = self._wait_for_cdp(proc, port_file, err_log)
        except BaseException:
            self.close()
            raise
        self._cdp_url = url
        return url

    def _wait_for_cdp(
        self, proc: subprocess.Popen[bytes], port_file: Path, err_log: Path
    ) -> str:
        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = ""
                try:
                    raw_err = err_log.read_bytes()[-4096:]
                    err = raw_err.decode("utf-8", errors="replace").strip()
                except OSError:
                    pass
                raise RuntimeError(
                    f"Chrome exited before CDP became ready (rc={proc.returncode}): {err}"
                )
            port = self._requested_port
            if port == 0 and port_file.is_file():
                try:
                    first_line = (
                        port_file.read_text(encoding="utf-8").splitlines()[0].strip()
                    )
                    port = int(first_line)
                except (OSError, IndexError, ValueError):
                    port = 0
            if port > 0:
                base = f"http://127.0.0.1:{port}"
                try:
                    _http_get_json(f"{base}/json/version", timeout=1.0)
                    return base
                except (OSError, ValueError):
                    pass
            time.sleep(0.15)
        raise RuntimeError(
            f"Chrome CDP did not become ready within {self._startup_timeout:.1f}s"
        )

    def close(self) -> None:
        """Terminate the managed Chrome process cleanly."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._cdp_url = ""
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _select_page_target(
    targets: Sequence[Mapping[str, Any]], url_hint: str = ""
) -> dict[str, Any] | None:
    pages = [
        dict(item)
        for item in targets
        if item.get("type") == "page"
        and isinstance(item.get("webSocketDebuggerUrl"), str)
    ]
    if not pages:
        return None
    hint = url_hint.strip().lower()
    if hint:
        for page in pages:
            if hint in str(page.get("url", "")).lower():
                return page
    for page in pages:
        url = str(page.get("url", "")).lower()
        host = urllib.parse.urlsplit(url).hostname or ""
        if host.endswith(("zoom.us", "zoom.com")):
            return page
    for page in pages:
        url = str(page.get("url", "")).lower()
        if not url.startswith(("devtools://", "chrome-extension://")):
            return page
    return pages[0]


class CdpClient:
    """Thread-safe synchronous Chrome DevTools Protocol client over `websockets`."""

    def __init__(
        self,
        cdp_url: str,
        *,
        target_url_hint: str = "",
        timeout: float = 10.0,
    ) -> None:
        self._cdp_url = validate_cdp_url(cdp_url)
        self._target_url_hint = target_url_hint
        self._timeout = timeout
        self._lock = threading.Lock()
        self._ws_cm: Any = None
        self._ws: Any = None
        self._cmd_id = 0

    def _discover_ws_url(self) -> str:
        try:
            targets = _http_get_json(
                f"{self._cdp_url}/json/list", timeout=self._timeout
            )
        except (OSError, ValueError) as exc:
            raise CdpError(
                f"failed to list Chrome CDP targets at {self._cdp_url}: {exc}"
            ) from exc
        if not isinstance(targets, list):
            raise CdpError("Chrome CDP /json/list returned non-list payload")
        chosen = _select_page_target(targets, self._target_url_hint)
        if chosen is None:
            raise CdpError("no inspectable Chrome page target found")
        return str(chosen["webSocketDebuggerUrl"])

    def _ensure_connected_locked(self) -> Any:
        if self._ws is not None:
            return self._ws
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect

        ws_url = self._discover_ws_url()
        try:
            cm = connect(
                ws_url,
                open_timeout=self._timeout,
                close_timeout=3.0,
                max_size=16 * 1024 * 1024,
            )
            ws = cm.__enter__()
            self._ws_cm = cm
            self._ws = ws
        except (OSError, ValueError, WebSocketException) as exc:
            raise CdpError(f"failed to connect to Chrome CDP target: {exc}") from exc
        return self._ws

    def _drop_socket_locked(self) -> None:
        cm = self._ws_cm
        ws = self._ws
        self._ws_cm = None
        self._ws = None
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except OSError:
                logger.debug("Ignored OSError while closing CDP socket", exc_info=True)
        elif ws is not None:
            try:
                ws.close()
            except OSError:
                logger.debug("Ignored OSError while closing CDP socket", exc_info=True)

    def command(
        self, method: str, params: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Send one CDP command and wait for its matching response payload."""
        from websockets.exceptions import WebSocketException

        with self._lock:
            ws = self._ensure_connected_locked()
            self._cmd_id += 1
            cid = self._cmd_id
            payload = {"id": cid, "method": method, "params": dict(params or {})}
            deadline = time.monotonic() + self._timeout
            try:
                ws.send(json.dumps(payload))
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"CDP command {method!r} timed out")
                    raw = ws.recv(timeout=remaining)
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    msg = json.loads(raw)
                    if isinstance(msg, dict) and msg.get("id") == cid:
                        if "error" in msg:
                            raise CdpError(f"CDP {method} failed: {msg['error']}")
                        result = msg.get("result")
                        return result if isinstance(result, dict) else {}
            except CdpError:
                raise
            except (OSError, ValueError, WebSocketException) as exc:
                self._drop_socket_locked()
                raise CdpError(f"CDP transport error during {method}: {exc}") from exc

    def evaluate(self, expression: str) -> Any:
        """Evaluate JavaScript in the active page and return its JSON value."""
        res = self.command(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": False,
            },
        )
        if "exceptionDetails" in res:
            raise CdpError(f"JavaScript exception: {res['exceptionDetails']}")
        inner = res.get("result")
        return inner.get("value") if isinstance(inner, dict) else None

    def insert_text(self, text: str) -> None:
        """Insert plain text into the currently focused page input via CDP."""
        self.command("Input.insertText", {"text": text})

    def dispatch_enter(self, *, shift: bool = False) -> None:
        """Dispatch Enter (or Shift+Enter) keyDown and keyUp events via CDP."""
        modifiers = 8 if shift else 0
        base = {
            "key": "Enter",
            "code": "Enter",
            "windowsVirtualKeyCode": 13,
            "nativeVirtualKeyCode": 13,
            "modifiers": modifiers,
        }
        self.command(
            "Input.dispatchKeyEvent",
            {"type": "keyDown", "text": "\r", "unmodifiedText": "\r", **base},
        )
        self.command("Input.dispatchKeyEvent", {"type": "keyUp", **base})

    def close(self) -> None:
        """Close any open CDP WebSocket connection."""
        with self._lock:
            self._drop_socket_locked()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
