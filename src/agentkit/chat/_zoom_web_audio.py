"""Isolated PulseAudio/PipeWire null sink and 16 kHz mono PCM16 capture stream."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Self

__all__ = [
    "CAPTURE_BACKENDS",
    "CHANNELS",
    "DEFAULT_FRAME_BYTES",
    "DEFAULT_FRAME_MS",
    "SAMPLE_RATE",
    "SAMPLE_WIDTH_BYTES",
    "IsolatedAudioSink",
    "PcmAudioCapture",
    "resolve_capture_command",
]

logger = logging.getLogger("agentkit.chat.zoom_web.audio")

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
DEFAULT_FRAME_MS = 20
DEFAULT_FRAME_BYTES = (SAMPLE_RATE * DEFAULT_FRAME_MS // 1000) * SAMPLE_WIDTH_BYTES
CAPTURE_BACKENDS = frozenset({"auto", "parec", "ffmpeg", "disabled"})
_SINK_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def validate_sink_name(sink_name: str) -> str:
    """Validate a PulseAudio/PipeWire sink name containing only safe characters."""
    if not isinstance(sink_name, str) or not _SINK_NAME_RE.fullmatch(sink_name):
        raise ValueError("audio sink name must be 1-64 characters of [A-Za-z0-9_.-]")
    return sink_name


def resolve_capture_command(
    source: str,
    backend: str = "auto",
    *,
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = DEFAULT_FRAME_MS,
) -> list[str]:
    """Return the subprocess argv to capture 16 kHz mono s16le PCM from `source`."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("audio source must be a non-empty string")
    if backend not in CAPTURE_BACKENDS or backend == "disabled":
        raise ValueError(f"unsupported audio capture backend: {backend!r}")
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")

    parec = shutil.which("parec") if backend in ("auto", "parec") else None
    if parec:
        return [
            parec,
            "--raw",
            "--format=s16le",
            f"--rate={sample_rate}",
            "--channels=1",
            "-d",
            source,
            f"--latency-msec={frame_ms}",
        ]
    ffmpeg = shutil.which("ffmpeg") if backend in ("auto", "ffmpeg") else None
    if ffmpeg:
        return [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "pulse",
            "-i",
            source,
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    wanted = "parec or ffmpeg" if backend == "auto" else backend
    raise RuntimeError(f"audio capture requires {wanted} on PATH")


class IsolatedAudioSink:
    """Manage a dedicated PulseAudio/PipeWire null sink for one browser instance."""

    def __init__(
        self,
        sink_name: str,
        *,
        pactl_bin: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._sink_name = validate_sink_name(sink_name)
        self._pactl_bin = pactl_bin
        self._timeout = timeout
        self._module_id: str | None = None
        self._lock = threading.Lock()

    @property
    def sink_name(self) -> str:
        """PulseAudio/PipeWire sink name to pass via `PULSE_SINK`."""
        return self._sink_name

    @property
    def monitor_source(self) -> str:
        """Monitor source name capturing only audio routed to this sink."""
        return f"{self._sink_name}.monitor"

    @property
    def module_id(self) -> str | None:
        """Loaded PulseAudio module ID, or `None` when not open."""
        return self._module_id

    def open(self) -> Self:
        """Load the isolated null sink module, failing loud if `pactl` is unavailable."""
        with self._lock:
            if self._module_id is not None:
                return self
            pactl = self._pactl_bin or shutil.which("pactl")
            if not pactl:
                raise RuntimeError(
                    "pactl is required to create an isolated browser audio sink"
                )
            try:
                proc = subprocess.run(
                    [
                        pactl,
                        "load-module",
                        "module-null-sink",
                        f"sink_name={self._sink_name}",
                        f"sink_properties=device.description={self._sink_name}",
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError(
                    f"failed to load isolated audio sink: {exc}"
                ) from exc
            if proc.returncode != 0 or not proc.stdout.strip():
                detail = (
                    proc.stderr.strip()
                    or proc.stdout.strip()
                    or f"exit {proc.returncode}"
                )
                raise RuntimeError(f"pactl load-module failed: {detail}")
            self._module_id = proc.stdout.strip()
            return self

    def close(self) -> None:
        """Unload the null sink module if loaded; safe to call repeatedly."""
        with self._lock:
            mod_id = self._module_id
            self._module_id = None
        if mod_id is None:
            return
        pactl = self._pactl_bin or shutil.which("pactl")
        if not pactl:
            return
        try:
            subprocess.run(
                [pactl, "unload-module", mod_id],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            logger.warning(
                "Failed to unload audio sink module %s", mod_id, exc_info=True
            )

    def __enter__(self) -> Self:
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()


class PcmAudioCapture:
    """Stream fixed-size mono PCM16 frames from an external capture subprocess."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        on_pcm: Callable[[bytes], None],
        frame_bytes: int = DEFAULT_FRAME_BYTES,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not command:
            raise ValueError("capture command must be non-empty")
        if isinstance(frame_bytes, bool) or frame_bytes <= 0 or frame_bytes % 2 != 0:
            raise ValueError("frame_bytes must be a positive even integer")
        self._command = list(command)
        self._on_pcm = on_pcm
        self._frame_bytes = frame_bytes
        self._env = None if env is None else dict(env)
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail = bytearray()
        self._stop = threading.Event()
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        """Return whether the capture worker thread is currently active."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self) -> None:
        """Spawn the capture subprocess and start streaming PCM16 frames."""
        with self._lock:
            if self._proc is not None:
                return
            self._stop.clear()
            self._stderr_tail.clear()
            env = os.environ.copy() if self._env is None else self._env
            proc = subprocess.Popen(
                self._command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            self._proc = proc
            err_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc,),
                name="zoom-web-audio-stderr",
                daemon=True,
            )
            err_thread.start()
            self._stderr_thread = err_thread
            self._thread = threading.Thread(
                target=self._read_loop,
                args=(proc, err_thread),
                name="zoom-web-audio",
                daemon=True,
            )
            self._thread.start()

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        stderr = proc.stderr
        if stderr is None:
            return
        try:
            while True:
                chunk = stderr.read(1024)
                if not chunk:
                    break
                self._stderr_tail.extend(chunk)
                if len(self._stderr_tail) > 4096:
                    del self._stderr_tail[:-4096]
        except OSError:
            pass

    def _read_loop(
        self, proc: subprocess.Popen[bytes], err_thread: threading.Thread
    ) -> None:
        stdout = proc.stdout
        pending = bytearray()
        try:
            if stdout is None:
                return
            while not self._stop.is_set():
                chunk = stdout.read(self._frame_bytes)
                if not chunk:
                    break
                pending.extend(chunk)
                while len(pending) >= self._frame_bytes:
                    frame = bytes(pending[: self._frame_bytes])
                    del pending[: self._frame_bytes]
                    try:
                        self._on_pcm(frame)
                    except Exception:
                        logger.warning("Audio PCM callback failed", exc_info=True)
            even = len(pending) - (len(pending) % 2)
            if even > 0 and not self._stop.is_set():
                try:
                    self._on_pcm(bytes(pending[:even]))
                except Exception:
                    logger.warning("Final audio PCM callback failed", exc_info=True)
        finally:
            if not self._stop.is_set():
                err_thread.join(timeout=0.5)
                err_text = (
                    bytes(self._stderr_tail).decode("utf-8", errors="replace").strip()
                )
                rc = proc.poll()
                if rc not in (None, 0) or err_text:
                    logger.warning(
                        "Audio capture process exited unexpectedly (rc=%s): %s",
                        rc,
                        err_text,
                    )

    def stop(self) -> None:
        """Stop reading, terminate the capture subprocess, and join the worker."""
        self._stop.set()
        with self._lock:
            proc = self._proc
            thread = self._thread
            err_thread = self._stderr_thread
            self._proc = None
            self._thread = None
            self._stderr_thread = None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        for worker in (thread, err_thread):
            if worker is not None and worker is not threading.current_thread():
                worker.join(timeout=3.0)

    def close(self) -> None:
        """Alias for `stop()`."""
        self.stop()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
