"""Visible non-headless Chrome launcher and local CDP client for Zoom Web."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from agentkit.chat._t3_transport import CloseTracker

__all__ = [
    "MEETING_ID_RE",
    "CdpClient",
    "CdpError",
    "VisibleChromeProcess",
    "find_chrome_binary",
    "validate_cdp_url",
]

_CHROME_CANDIDATES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_ZOOM_HOST_RE = re.compile(r"(?:.+\.)?zoom\.(?:us|com)")
MEETING_ID_RE = re.compile(r"/(?:j|s|w|wc(?:/join)?)/(\d{9,13})\b")
_CHROME_START_S = 20.0
_CDP_TIMEOUT_S = 10.0


class CdpError(RuntimeError):
    """Raised when a Chrome DevTools Protocol call or JS evaluation fails."""


def find_chrome_binary(explicit: str | None = None) -> str:
    """Locate a local Chrome or Chromium binary."""
    if explicit:
        resolved = shutil.which(explicit)
        if resolved:
            return resolved
        raise FileNotFoundError(f"Chrome binary not found: {explicit}")
    for candidate in _CHROME_CANDIDATES:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise FileNotFoundError("no Chrome or Chromium binary found on PATH")


def validate_cdp_url(url: str) -> str:
    """Validate and normalize a loopback HTTP Chrome DevTools URL."""
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.port is None
        or parsed.hostname.lower() not in _LOOPBACK_HOSTS
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"cdp_url must be a loopback http://host:port URL: {url!r}")
    return cleaned


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_get_json(url: str, timeout: float = 5.0) -> Any:
    with _LOCAL_OPENER.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class VisibleChromeProcess:
    """Manage a real visible Chrome process with a loopback CDP endpoint."""

    def __init__(
        self,
        *,
        profile_dir: str | Path,
        initial_url: str,
        chrome_binary: str | None = None,
        pulse_sink: str | None = None,
        display: str | None = None,
    ) -> None:
        self._profile_dir = Path(profile_dir).expanduser().resolve()
        self._initial_url = initial_url.strip()
        self._chrome_binary = chrome_binary
        self._pulse_sink = pulse_sink
        self._display = display
        self._proc: subprocess.Popen[bytes] | None = None
        self.cdp_url = ""

    @property
    def argv(self) -> list[str]:
        """Visible Chrome launch command (never headless or stealth)."""
        return [
            find_chrome_binary(self._chrome_binary),
            f"--user-data-dir={self._profile_dir}",
            "--remote-debugging-address=127.0.0.1",
            "--remote-debugging-port=0",
            "--no-first-run",
            "--no-default-browser-check",
            "--autoplay-policy=no-user-gesture-required",
            self._initial_url,
        ]

    def start(self) -> str:
        """Start visible Chrome and wait until its loopback CDP endpoint responds."""
        if self._proc is not None and self._proc.poll() is None and self.cdp_url:
            return self.cdp_url
        if self._proc is not None:
            self.close()
        self._profile_dir.mkdir(parents=True, exist_ok=True)
        port_file = self._profile_dir / "DevToolsActivePort"
        port_file.unlink(missing_ok=True)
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
            self.cdp_url = self._wait_for_cdp(proc, port_file, err_log)
        except BaseException:
            self.close()
            raise
        return self.cdp_url

    def _wait_for_cdp(
        self, proc: subprocess.Popen[bytes], port_file: Path, err_log: Path
    ) -> str:
        deadline = time.monotonic() + _CHROME_START_S
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = (
                    err_log.read_bytes()[-2048:]
                    .decode("utf-8", errors="replace")
                    .strip()
                )
                raise RuntimeError(
                    f"Chrome exited before CDP was ready (rc={proc.returncode}): {err}"
                )
            port = 0
            if port_file.is_file():
                lines = port_file.read_text(encoding="utf-8").splitlines()
                port = int(lines[0]) if lines and lines[0].strip().isdigit() else 0
            if port > 0:
                base = f"http://127.0.0.1:{port}"
                try:
                    _http_get_json(f"{base}/json/version", timeout=1.0)
                    return base
                except (OSError, ValueError):
                    pass
            time.sleep(0.15)
        raise RuntimeError(f"Chrome CDP not ready within {_CHROME_START_S:.0f}s")

    def wait(self, timeout: float | None = None) -> int | None:
        """Wait for the managed Chrome process to exit and return its exit code."""
        proc = self._proc
        return None if proc is None else proc.wait(timeout=timeout)

    def close(self) -> None:
        """Terminate the managed Chrome process."""
        proc, self._proc, self.cdp_url = self._proc, None, ""
        if proc is not None and proc.poll() is None:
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


def _rank_page(url: str, url_hint: str) -> int:
    """Rank a tab: 0 is not the meeting, and 3 is the web client in a meeting."""
    parts = urllib.parse.urlsplit(url)
    is_match = (
        url_hint in url.lower()
        if url_hint
        else _ZOOM_HOST_RE.fullmatch((parts.hostname or "").lower())
    )
    if not is_match:
        return 0
    if not MEETING_ID_RE.search(parts.path):
        return 1
    return 3 if parts.path.startswith("/wc/") else 2


class CdpClient:
    """Thread-safe synchronous Chrome DevTools Protocol client."""

    def __init__(self, cdp_url: str, *, target_url_hint: str = "") -> None:
        self._cdp_url = validate_cdp_url(cdp_url)
        self._target_url_hint = target_url_hint.strip().lower()
        self._lock = threading.Lock()
        self._tracker = CloseTracker(
            urllib.request.ProxyHandler({}), closed_error="CDP client is closed"
        )
        self._ws: Any = None
        self._target_ws_url = ""
        self._cmd_id = 0

    def _best_page_locked(self) -> str:
        """Return the address of the best tab. In a tie, the tab after this one wins."""
        try:
            body = self._tracker.open_http(
                urllib.request.Request(f"{self._cdp_url}/json/list"),
                timeout=_CDP_TIMEOUT_S,
                max_bytes=16 * 1024 * 1024,
            )
            targets = json.loads(body.decode("utf-8"))
        except (OSError, RuntimeError, ValueError) as exc:
            raise CdpError(f"failed to list CDP targets: {exc}") from exc
        here = 0
        pages: list[tuple[int, str]] = []
        for page in targets:
            address = page.get("webSocketDebuggerUrl")
            if page.get("type") != "page" or not isinstance(address, str):
                continue
            if rank := _rank_page(str(page.get("url", "")), self._target_url_hint):
                pages.append((rank, address))
                if address == self._target_ws_url:
                    here = len(pages)
        if not pages:
            raise CdpError("no matching Zoom Web Chrome tab found")
        return max(pages[here:] + pages[:here], key=lambda page: page[0])[1]

    def _ensure_connected_locked(self, tab: str = "") -> Any:
        if self._tracker.closed:
            raise CdpError("CDP client is closed")
        if self._ws is not None:
            return self._ws
        from websockets.exceptions import WebSocketException

        address = self._target_ws_url = tab or self._best_page_locked()
        try:
            ws = self._tracker.connect_ws(
                address,
                proxy=None,
                open_timeout=_CDP_TIMEOUT_S,
                close_timeout=3.0,
                max_size=16 * 1024 * 1024,
            )
        except (OSError, RuntimeError, ValueError, WebSocketException) as exc:
            raise CdpError(f"failed to connect to CDP target: {exc}") from exc
        self._ws = ws.__enter__()
        return self._ws

    def _drop_locked(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except OSError:
                pass

    def connect(self, tab: str = "") -> str:
        """Connect if needed, to `tab` if given, and return the tab in use."""
        with self._lock:
            self._ensure_connected_locked(tab)
            return self._target_ws_url

    def refresh_target(self) -> bool:
        """Leave a tab that shows no meeting if another tab may show it."""
        with self._lock:
            if self._ws is None:
                return False
            try:
                if self._best_page_locked() == self._target_ws_url:
                    return False
            except CdpError:
                return False
            self._drop_locked()
            return True

    def command(
        self, method: str, params: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Send one CDP command and return its matching result object."""
        from websockets.exceptions import WebSocketException

        with self._lock:
            ws = self._ensure_connected_locked()
            self._cmd_id += 1
            cid = self._cmd_id
            deadline = time.monotonic() + _CDP_TIMEOUT_S
            try:
                ws.send(
                    json.dumps(
                        {"id": cid, "method": method, "params": dict(params or {})}
                    )
                )
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"CDP {method!r} timed out")
                    raw = ws.recv(timeout=remaining)
                    msg = json.loads(
                        raw.decode("utf-8", errors="replace")
                        if isinstance(raw, bytes)
                        else raw
                    )
                    if isinstance(msg, dict) and msg.get("id") == cid:
                        if "error" in msg:
                            raise CdpError(f"CDP {method} failed: {msg['error']}")
                        res = msg.get("result")
                        return res if isinstance(res, dict) else {}
            except (OSError, ValueError, WebSocketException) as exc:
                self._drop_locked()
                raise CdpError(f"CDP transport error in {method}: {exc}") from exc

    def evaluate(self, expression: str) -> Any:
        """Evaluate JS in the active Zoom Web tab and return its JSON value."""
        res = self.command(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": False},
        )
        if "exceptionDetails" in res:
            raise CdpError(f"JS exception: {res['exceptionDetails']}")
        inner = res.get("result")
        return inner.get("value") if isinstance(inner, dict) else None

    def insert_text(self, text: str) -> None:
        """Insert plain text into the focused element via CDP."""
        self.command("Input.insertText", {"text": text})

    def dispatch_enter(self, *, shift: bool = False) -> None:
        """Dispatch Enter (or Shift+Enter) keyDown and keyUp events via CDP."""
        base = {
            "key": "Enter",
            "code": "Enter",
            "windowsVirtualKeyCode": 13,
            "nativeVirtualKeyCode": 13,
            "modifiers": 8 if shift else 0,
        }
        self.command(
            "Input.dispatchKeyEvent",
            {"type": "keyDown", "text": "\r", "unmodifiedText": "\r", **base},
        )
        self.command("Input.dispatchKeyEvent", {"type": "keyUp", **base})

    def close(self) -> None:
        """Abort any active discovery/connect and close any open CDP WebSocket."""
        self._tracker.close()
        with self._lock:
            self._drop_locked()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
