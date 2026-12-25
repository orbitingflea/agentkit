"""Isolated PulseAudio/PipeWire null-sink and 16 kHz mono PCM16 capture via `parec`."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Self

__all__ = [
    "DEFAULT_FRAME_BYTES",
    "DEFAULT_FRAME_MS",
    "DEFAULT_SAMPLE_RATE",
    "IsolatedAudioSink",
    "PcmAudioCapture",
    "parec_command",
]

logger = logging.getLogger("agentkit.chat.zoom_web.audio")

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_FRAME_MS = 20
DEFAULT_FRAME_BYTES = (DEFAULT_SAMPLE_RATE * DEFAULT_FRAME_MS // 1000) * 2
_SINK_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def parec_command(
    source: str,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    frame_ms: int = DEFAULT_FRAME_MS,
    parec_binary: str | None = None,
) -> list[str]:
    """Build a `parec` command streaming mono s16le PCM from `source`."""
    binary = parec_binary or shutil.which("parec")
    if not binary:
        raise FileNotFoundError("parec not found on PATH")
    return [
        binary,
        f"--device={source.strip()}",
        "--format=s16le",
        f"--rate={sample_rate}",
        "--channels=1",
        f"--latency-msec={frame_ms}",
        "--raw",
    ]


class IsolatedAudioSink:
    """Create and unload a dedicated PulseAudio/PipeWire null sink."""

    def __init__(self, sink_name: str, *, pactl_binary: str | None = None) -> None:
        if not _SINK_NAME_RE.fullmatch(sink_name):
            raise ValueError("sink_name must be 1-64 chars from [A-Za-z0-9_.-]")
        self.sink_name = sink_name
        self._pactl = pactl_binary
        self.module_id: str | None = None

    @property
    def monitor_source(self) -> str:
        """PulseAudio/PipeWire monitor source name for this null sink."""
        return f"{self.sink_name}.monitor"

    def open(self) -> Self:
        """Load the null sink via `pactl`."""
        if self.module_id is not None:
            return self
        pactl = self._pactl or shutil.which("pactl")
        if not pactl:
            raise FileNotFoundError("pactl not found on PATH")
        res = subprocess.run(
            [
                pactl,
                "load-module",
                "module-null-sink",
                f"sink_name={self.sink_name}",
                "sink_properties=device.description=AgentKitZoomWeb",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"pactl load-module failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()}"
            )
        mod_id = (
            res.stdout.strip().splitlines()[-1].strip() if res.stdout.strip() else ""
        )
        if not mod_id.isdigit():
            raise RuntimeError(f"unexpected pactl module id: {res.stdout!r}")
        self.module_id = mod_id
        return self

    def close(self) -> None:
        """Unload the null sink if currently loaded."""
        mod_id = self.module_id
        if not mod_id:
            return
        pactl = self._pactl or shutil.which("pactl")
        if not pactl:
            logger.warning(
                "Cannot unload audio sink module %s: pactl not found", mod_id
            )
            return
        res = subprocess.run(
            [pactl, "unload-module", mod_id],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if res.returncode == 0:
            self.module_id = None
        else:
            logger.warning(
                "pactl unload-module %s failed (rc=%s): %s",
                mod_id,
                res.returncode,
                (res.stderr or res.stdout).strip(),
            )

    def __enter__(self) -> Self:
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()


class PcmAudioCapture:
    """Stream fixed-size mono PCM16 frames from `parec` (or a test command)."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        on_pcm: Callable[[bytes], None],
        frame_bytes: int = DEFAULT_FRAME_BYTES,
    ) -> None:
        self._command = list(command)
        self._on_pcm = on_pcm
        self._frame_bytes = frame_bytes
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        """Start the capture subprocess and frame reader thread."""
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._proc is not None:
            self.stop()
        stop = threading.Event()
        self._stop = stop
        err_fd, err_name = tempfile.mkstemp(prefix="agentkit-audio-", suffix=".log")
        err_path = Path(err_name)
        try:
            with os.fdopen(err_fd, "wb") as err_fh:
                proc = subprocess.Popen(
                    self._command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=err_fh,
                )
        except BaseException:
            err_path.unlink(missing_ok=True)
            raise
        self._proc = proc
        self._thread = threading.Thread(
            target=self._read_loop,
            args=(proc, err_path, stop),
            name="zoom-web-audio",
            daemon=True,
        )
        self._thread.start()

    def _emit_frame(self, frame: bytes) -> None:
        try:
            self._on_pcm(frame)
        except Exception:
            logger.warning("Audio PCM callback failed", exc_info=True)

    def _read_loop(
        self,
        proc: subprocess.Popen[bytes],
        err_path: Path,
        stop: threading.Event,
    ) -> None:
        try:
            stdout = proc.stdout
            if stdout is None:
                return
            while not stop.is_set():
                chunk = stdout.read(self._frame_bytes)
                if not chunk or stop.is_set():
                    break
                even = len(chunk) - (len(chunk) % 2)
                if even > 0:
                    self._emit_frame(chunk[:even])
            if not stop.is_set():
                try:
                    rc = proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    rc = proc.poll()
                tail = (
                    err_path.read_bytes()[-2048:]
                    .decode("utf-8", errors="replace")
                    .strip()
                    if err_path.is_file()
                    else ""
                )
                logger.error(
                    "Audio capture exited unexpectedly (rc=%s): %s",
                    rc,
                    tail or "no stderr output",
                )
        finally:
            err_path.unlink(missing_ok=True)

    def stop(self) -> None:
        """Terminate the capture subprocess and join the reader thread."""
        self._stop.set()
        proc, thread = self._proc, self._thread
        self._proc = None
        self._thread = None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
            if proc.stdout is not None:
                proc.stdout.close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
