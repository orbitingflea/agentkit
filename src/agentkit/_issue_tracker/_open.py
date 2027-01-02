"""Find the one machine that owns the issues."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from agentkit._issue_tracker._types import IssueError, IssueTracker


def _base_dir(variable: str, fallback: str) -> Path:
    configured = os.environ.get(variable, "")
    base = Path(configured) if os.path.isabs(configured) else Path.home() / fallback
    return base / "agentkit-issue"


def default_root() -> Path:
    """Return the folder of issue documents on the machine that owns them."""
    return _base_dir("XDG_DATA_HOME", ".local/share")


def owner_url() -> str | None:
    """Return the address of the machine that owns the issues, or None on that machine."""
    path = _base_dir("XDG_CONFIG_HOME", ".config") / "config.toml"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if path.is_symlink():
            raise IssueError(f"{path}: a link to nothing") from None
        return None
    except (OSError, ValueError) as exc:
        raise IssueError(f"{path}: {exc}") from exc
    import tomllib

    try:
        config = tomllib.loads(raw)
    except ValueError as exc:
        raise IssueError(f"{path}: {exc}") from exc
    from agentkit._issue_tracker._client import is_valid_owner_url

    url = config.pop("url", "")
    if config or not is_valid_owner_url(url):
        raise IssueError(
            f"{path}: expected only `url`, an http address of the owner without credentials"
        )
    return url


def _remote_tracker_key(url: str) -> str:
    from urllib.parse import urlsplit

    parts = urlsplit(url.rstrip("/"))
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    default_port = 80 if scheme == "http" else 443
    port = parts.port
    netloc = host if port is None or port == default_port else f"{host}:{port}"
    return f"{scheme}://{netloc}{parts.path.rstrip('/')}"


def tracker_key(tracker: IssueTracker) -> str | None:
    """Return a canonical key for a built-in tracker, or None for custom trackers."""
    folder_cls = getattr(
        sys.modules.get("agentkit._issue_tracker._folder"), "IssueFolder", None
    )
    if folder_cls is not None and isinstance(tracker, folder_cls):
        return tracker.root.resolve().as_uri()
    client_cls = getattr(
        sys.modules.get("agentkit._issue_tracker._client"), "RemoteTracker", None
    )
    if client_cls is not None and isinstance(tracker, client_cls):
        return _remote_tracker_key(tracker.url)
    return None


def open_tracker() -> IssueTracker:
    """Open the local folder on the owner, or a connection to the owner elsewhere."""
    url = owner_url()
    if url is None:
        from agentkit._issue_tracker._folder import IssueFolder

        return IssueFolder(default_root())
    from agentkit._issue_tracker._client import RemoteTracker

    return RemoteTracker(url)
