from __future__ import annotations

import errno
import importlib.resources
import os
import secrets
import stat
import sys
from pathlib import Path

from agentkit.task._types import ValidationError, _has_surrogate

LOCAL_START = "<!-- agentkit-task:local-start -->"
LOCAL_END = "<!-- agentkit-task:local-end -->"
_MAX_TMP_ATTEMPTS = 128


def read_default_template() -> str:
    repo_path = Path(__file__).resolve().parents[2] / "skills" / "agentkit-task" / "SKILL.md"
    if repo_path.is_file():
        return read_text_arg(str(repo_path), "template")
    try:
        bundled = importlib.resources.files("agentkit.task._skills").joinpath("SKILL.md")
        return bundled.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        raise ValidationError(
            "default skill template not found; pass --template"
        ) from None


def read_text_arg(raw: str, what: str) -> str:
    try:
        if raw == "-":
            return sys.stdin.read()
        return Path(raw).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"{what} is not valid UTF-8") from exc
    except OSError as exc:
        raise ValidationError(f"cannot read {what}: {exc}") from exc


def render_skill(template: str, local: str) -> str:
    if "\x00" in local or _has_surrogate(local):
        raise ValidationError("local text must not contain NUL or lone surrogates")
    cleaned = local.strip("\r\n")
    if not cleaned.strip():
        raise ValidationError("local text must be non-empty")
    for marker in (LOCAL_START, LOCAL_END):
        if marker in cleaned:
            raise ValidationError(f"local text must not contain {marker}")
    for marker in (LOCAL_START, LOCAL_END):
        count = template.count(marker)
        if count != 1:
            raise ValidationError(
                f"template must contain {marker} exactly once (found {count})"
            )
    start = template.index(LOCAL_START)
    end = template.index(LOCAL_END)
    if end < start:
        raise ValidationError(f"{LOCAL_END} must come after {LOCAL_START}")
    head_end = template.find("\n", start)
    if head_end == -1 or head_end > end:
        raise ValidationError("local markers must be on separate lines")
    tail_start = template.rfind("\n", 0, end) + 1
    return template[: head_end + 1] + cleaned + "\n" + template[tail_start:]


def write_atomic(path: Path, text: str) -> None:
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    try:
        old_st: os.stat_result | None = os.lstat(path)
    except FileNotFoundError:
        old_st = None
    if old_st is not None and not stat.S_ISREG(old_st.st_mode):
        raise ValidationError(f"output must be a regular file, not a symlink: {path}")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    create_mode = 0o600 if old_st is not None else 0o666
    for _ in range(_MAX_TMP_ATTEMPTS):
        tmp = parent / f".{path.name}.agentkit-task-tmp-{secrets.token_hex(8)}"
        try:
            fd = os.open(tmp, flags, create_mode)
            break
        except FileExistsError:
            continue
    else:
        raise OSError(errno.EEXIST, "failed to allocate temporary output file")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            if old_st is not None:
                fchmod = getattr(os, "fchmod", None)
                if fchmod is not None:
                    fchmod(handle.fileno(), stat.S_IMODE(old_st.st_mode))
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def run_render_skill(
    *,
    local: str | None,
    local_file: str | None,
    template: str | None,
    output: str | None,
) -> None:
    if local is None:
        assert local_file is not None
        local = read_text_arg(local_file, "local file")
    template_text = (
        read_default_template()
        if template is None
        else read_text_arg(template, "template")
    )
    rendered = render_skill(template_text, local)
    if output is None:
        sys.stdout.write(rendered)
    else:
        write_atomic(Path(output), rendered)
