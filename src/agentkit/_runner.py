"""Shared custom Python runner specs and dynamic loader."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_LOAD_LOCK = threading.Lock()
_LOADED_RUNNERS: dict[tuple[Path, str], Any] = {}


@dataclass(frozen=True, slots=True)
class RunnerSpec:
    """Trusted custom Python runner declared in `host.toml`."""

    file: Path
    func: str


@dataclass(frozen=True, slots=True)
class SeatProfile:
    """One model seat mapped in `host.toml`."""

    name: str
    runner: str
    model: str
    effort: str = "high"


def load_custom_runner(spec: RunnerSpec, *, error_cls: type[Exception]) -> Any:
    """Dynamically load a trusted custom Python runner callable via file + func."""
    real_file = Path(os.path.realpath(spec.file))
    key = (real_file, spec.func)
    with _LOAD_LOCK:
        cached = _LOADED_RUNNERS.get(key)
        if cached is not None:
            return cached
        if not real_file.is_file():
            raise error_cls(f"runner file not found: {spec.file}")
        digest = hashlib.sha256(f"{real_file}:{spec.func}".encode()).hexdigest()[:16]
        module_spec = importlib.util.spec_from_file_location(
            f"agentkit_custom_runner_{digest}", real_file
        )
        if module_spec is None or module_spec.loader is None:
            raise error_cls(f"cannot load Python runner from {spec.file}")
        module = importlib.util.module_from_spec(module_spec)
        try:
            module_spec.loader.exec_module(module)
        except Exception as exc:
            raise error_cls(f"failed loading runner {spec.file}: {exc}") from exc
        fn = getattr(module, spec.func, None)
        if not callable(fn):
            raise error_cls(
                f"runner {spec.file} does not define callable {spec.func!r}"
            )
        _LOADED_RUNNERS[key] = fn
        return fn
