"""Outbound text guard blocking accidental shell environment dumps and secret tokens."""

from __future__ import annotations

import math
import re
from collections import Counter

_SHELL_MARKER_RE = re.compile(
    r"^(?:_|COLORTERM|CONDA_PREFIX|DBUS_SESSION_BUS_ADDRESS|DISPLAY|EDITOR|HOME|"
    r"HOSTNAME|LANG|LC_ALL|LOGNAME|LS_COLORS|MAIL|OLDPWD|PAGER|PATH|PWD|SHELL|"
    r"SHLVL|TERM|TMPDIR|USER|VIRTUAL_ENV|"
    r"(?:AGENTKIT_CHAT|SSH|T3|T3CODE|XDG)_[A-Z0-9_]+)$"
)
_SECRET_VAR_RE = re.compile(
    r"^(?:[A-Z0-9_]+_)?(?:ACCESS_KEY|API_?KEY|AUTHORIZATION|AUTH_(?:KEY|TOKEN)|"
    r"BEARER(?:_TOKEN)?|BOT_TOKEN|CLIENT_SECRET|CREDENTIALS?|ENCRYPTION_KEY|"
    r"MASTER_KEY|PASSW(?:D|ORD)|PRIVATE_KEY|SECRET(?:_KEY)?|SESSION_KEY|"
    r"SIGNING_KEY|TOKEN)$"
)
_PREFIXED_PLACEHOLDER_RE = re.compile(
    r"00000000|11111111|12345678|changeme|dummy|example|fake|placeholder|redacted|"
    r"sample|test[-_]|xxxx|your[-_]|yyyy|zzzz",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(
    r"00000000|11111111|12345678|change[-_]?me|dev[-_]token|dummy|example|fake|"
    r"insert[-_]|key[-_]here|local[-_]token|mock|not[-_]a[-_]secret|placeholder|"
    r"redacted|replace[-_]me|sample|secret[-_]here|test[-_](?:key|secret|token)|"
    r"todo|token[-_]here|xxxx|your[-_]|yyyy|zzzz",
    re.IGNORECASE,
)

_DECLARE_X_RE = re.compile(
    r"\bdeclare\s+-[A-Za-z]*x[A-Za-z]*\s+([A-Za-z_][A-Za-z0-9_]*)="
)
_EXPORT_LINE_RE = re.compile(r"^[ \t]*export[ \t]+([A-Z][A-Z0-9_]{1,}|_)=([^\r\n]*)")
_EXPORT_ANY_RE = re.compile(
    r"\bexport[ \t]+([A-Z][A-Z0-9_]{1,}|_)="
    r"(?:\"([^\"\r\n]*)\"|'([^'\r\n]*)'|([^\s\"'`)\]},;]*))"
)
_ENV_LINE_RE = re.compile(r"^[ \t]*([A-Z][A-Z0-9_]{1,}|_)=([^\r\n]*)")
_ENV_INLINE_RE = re.compile(
    r"(?:^|[\s\"'`(\[{,;])([A-Z][A-Z0-9_]{1,}|_)="
    r"(?:\"([^\"\r\n]*)\"|'([^'\r\n]*)'|([^\s\"'`)\]},;]+))"
)
_ENV_ASSIGN_RE = re.compile(
    r"(?:^|[\s\"'`(\[{,;])(?:declare\s+-[A-Za-z]*x[A-Za-z]*\s+|export\s+)?"
    r"([A-Z][A-Z0-9_]{2,})=(?:\"([^\"\r\n]+)\"|'([^'\r\n]+)'|([^\s\"'`()\[\]{},;]+))"
)
_JSON_ASSIGN_RE = re.compile(r'"([A-Z][A-Z0-9_]{2,})"\s*:\s*"([^"\r\n]+)"')
_AUTH_SCHEME_RE = re.compile(r"^(?:Bearer|Basic|Token)\s+", re.IGNORECASE)
_SHELL_VAR_REF_RE = re.compile(
    r"\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)"
)
_DOTTED_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_FILE_PATH_RE = re.compile(
    r"^(?:\.{1,2}/|~/|/(?:etc|home|tmp|var|usr|opt|root|run|dev|proc|sys|mnt|srv|"
    r"Users|Library|private|Applications)/)"
)
_AUTH_HEADER_RE = re.compile(
    r"\bAuthorization[\"']?\s*[:=]\s*[\"']?(?:Bearer|Basic)\s+([A-Za-z0-9._~+/=-]{16,})",
    re.IGNORECASE,
)
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]{1,32} )?PRIVATE KEY(?: BLOCK)?-----"
    r"(.*?)(?=-----BEGIN |-----END |\Z)",
    re.DOTALL,
)
_KEY_LINE_RE = re.compile(r"[A-Za-z0-9+/]{40,}")

# (category, required literal, pattern, strict_secret_check). Group 1 is the body.
# The literal must occur in every match, including every alternative.
_TOKEN_RULES: tuple[tuple[str, str, re.Pattern[str], bool], ...] = (
    ("github_token", "gh", re.compile(r"\bgh[pousr]_([A-Za-z0-9]{36,})\b"), False),
    (
        "github_token",
        "github_pat_",
        re.compile(r"\bgithub_pat_([A-Za-z0-9]{20,}_[A-Za-z0-9]{20,})\b"),
        False,
    ),
    (
        "anthropic_api_key",
        "sk-ant-",
        re.compile(
            r"\bsk-ant-(?:api\d{2}|admin\d{2}|oat\d{2}|ort\d{2})-"
            r"([A-Za-z0-9_-]{20,})(?![A-Za-z0-9_-])"
        ),
        False,
    ),
    (
        "openai_api_key",
        "sk-",
        re.compile(
            r"\bsk-(?:proj|svcacct|admin)-([A-Za-z0-9_-]{20,})(?![A-Za-z0-9_-])"
        ),
        False,
    ),
    (
        "openai_api_key",
        "sk-",
        re.compile(r"\bsk-([A-Za-z0-9]{20,}T3BlbkFJ[A-Za-z0-9]{20,})\b"),
        False,
    ),
    ("openai_api_key", "sk-", re.compile(r"\bsk-([A-Za-z0-9]{32,})\b"), True),
    (
        "google_api_key",
        "AIza",
        re.compile(r"\bAIza([0-9A-Za-z_-]{35})(?![0-9A-Za-z_-])"),
        False,
    ),
    (
        "aws_access_key",
        "A",
        re.compile(r"\b((?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16})\b"),
        False,
    ),
    (
        "slack_token",
        "xox",
        re.compile(r"\bxox[baprs]-([0-9]{8,}-[0-9A-Za-z-]{8,})(?![0-9A-Za-z-])"),
        False,
    ),
    (
        "discord_token",
        ".",
        re.compile(
            r"(?<![A-Za-z0-9_.-])"
            r"([MNO][A-Za-z0-9_-]{23,28}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,})"
            r"(?![A-Za-z0-9_.-])"
        ),
        True,
    ),
    (
        "discord_webhook",
        "/api/webhooks/",
        re.compile(
            r"https?://(?:(?:ptb|canary)\.)?discord(?:app)?\.com"
            r"/api/webhooks/\d{17,20}/([A-Za-z0-9_-]{40,})(?![A-Za-z0-9_-])"
        ),
        False,
    ),
    (
        "stripe_key",
        "_live_",
        re.compile(r"\b(?:sk|rk)_live_([0-9A-Za-z]{24,})\b"),
        False,
    ),
    ("npm_token", "npm_", re.compile(r"\bnpm_([A-Za-z0-9]{36})\b"), False),
    ("huggingface_token", "hf_", re.compile(r"\bhf_([A-Za-z0-9]{30,})\b"), False),
    (
        "jwt_token",
        "eyJ",
        re.compile(
            r"(?<![A-Za-z0-9_.-])"
            r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.([A-Za-z0-9_-]{20,})"
            r"(?![A-Za-z0-9_.-])"
        ),
        True,
    ),
)


class OutboundLeakError(ValueError):
    """Raised when outbound text appears to contain an env dump or secret token."""


def check_outbound_text(text: str, *, field: str = "text") -> None:
    """Reject outbound text that looks like a shell env dump or real secret."""
    if not text:
        return
    if (env_kind := _detect_env_dump(text)) is not None:
        raise OutboundLeakError(
            f"Outbound {field} blocked: detected shell environment dump ({env_kind}). "
            "Use single-quoted heredoc (- <<'MSG') instead of double-quoted shell "
            "arguments."
        )
    if (secret_kind := _detect_secret(text)) is not None:
        raise OutboundLeakError(
            f"Outbound {field} blocked: detected sensitive credential or token "
            f"({secret_kind}). Remove secrets before posting."
        )


def _marker_count(names: set[str]) -> int:
    return sum(1 for name in names if _SHELL_MARKER_RE.match(name))


def _real_match_vars(pattern: re.Pattern[str], text: str) -> set[str]:
    names: set[str] = set()
    for m in pattern.finditer(text):
        val = m.group(2) or m.group(3) or m.group(4) or ""
        if val.strip() and not _is_placeholder_value(val):
            names.add(m.group(1))
    return names


def _detect_env_dump(text: str) -> str | None:
    if "=" not in text:
        return None
    if (
        "declare" in text
        and len({m.group(1) for m in _DECLARE_X_RE.finditer(text)}) >= 3
    ):
        return "declare -x"
    lines = text.splitlines()
    export_real: set[str] = set()
    plain_real: set[str] = set()
    first_export: int | None = None
    first_plain: int | None = None
    for idx, line in enumerate(lines):
        if m := _EXPORT_LINE_RE.match(line):
            first_export = idx if first_export is None else first_export
            if (val := m.group(2).strip()) and not _is_placeholder_value(val):
                export_real.add(m.group(1))
        elif m := _ENV_LINE_RE.match(line):
            first_plain = idx if first_plain is None else first_plain
            val = m.group(2)
            if val and not val[0].isspace() and not _is_placeholder_value(val.strip()):
                plain_real.add(m.group(1))
    if first_export is not None:
        if first_export > 0:
            export_real.update(
                _real_match_vars(_EXPORT_ANY_RE, lines[first_export - 1])
            )
        if (len(export_real) >= 3 and _marker_count(export_real) >= 2) or len(
            export_real
        ) >= 6:
            return "export"
    if first_plain is not None:
        if first_plain > 0:
            plain_real.update(_real_match_vars(_ENV_INLINE_RE, lines[first_plain - 1]))
        markers = _marker_count(plain_real)
        if (
            (len(plain_real) >= 3 and markers >= 3)
            or (len(plain_real) >= 4 and markers >= 2)
            or len(plain_real) >= 8
        ):
            return "env"
    inline_real = _real_match_vars(_ENV_INLINE_RE, text)
    inline_markers = _marker_count(inline_real)
    if (len(inline_real) >= 4 and inline_markers >= 4) or (
        len(inline_real) >= 5 and inline_markers >= 3
    ):
        return "env"
    return None


def _detect_secret(text: str) -> str | None:
    if "-----BEGIN " in text:
        for m in _PRIVATE_KEY_RE.finditer(text.replace("\\/", "/")):
            if any(map(_looks_like_key_line, _KEY_LINE_RE.findall(m.group(1)))):
                return "private_key"
    for category, required, pattern, strict in _TOKEN_RULES:
        if required not in text:
            continue
        check = _looks_like_real_secret if strict else _looks_like_prefixed_token
        for m in pattern.finditer(text):
            if check(m.group(1)):
                return category
    if ":" in text or "=" in text:
        for m in _AUTH_HEADER_RE.finditer(text):
            if _looks_like_real_secret(m.group(1)):
                return "authorization_header"
    if "=" in text:
        for m in _ENV_ASSIGN_RE.finditer(text):
            val = m.group(2) or m.group(3) or m.group(4) or ""
            if _SECRET_VAR_RE.match(m.group(1)) and _looks_like_secret_assignment(val):
                return "secret_env_assignment"
    if '"' in text and ":" in text:
        for m in _JSON_ASSIGN_RE.finditer(text):
            if _SECRET_VAR_RE.match(m.group(1)) and _looks_like_secret_assignment(
                m.group(2)
            ):
                return "secret_env_assignment"
    return None


def _is_placeholder_value(raw: str) -> bool:
    val = raw.strip().strip("\"'")
    if not val or val.startswith(("$", "%", "<", "[", "{")):
        return True
    if any(tok in val for tok in ("...", "…", "***", "<", ">")):
        return True
    if _SHELL_VAR_REF_RE.search(val):
        return True
    return bool(_PLACEHOLDER_RE.search(val))


def _looks_like_secret_assignment(raw: str) -> bool:
    val = _AUTH_SCHEME_RE.sub("", raw.strip()).strip()
    if _FILE_PATH_RE.match(val) or _DOTTED_IDENT_RE.match(val):
        return False
    return _looks_like_real_secret(val)


def _looks_like_key_line(line: str) -> bool:
    """Judge by randomness alone, as a real key can contain any placeholder word."""
    upper_share = sum(ch.isupper() for ch in line) / len(line)
    return 0.2 <= upper_share <= 0.8 and _shannon_entropy(line) >= 4.0


def _looks_like_prefixed_token(body: str) -> bool:
    if _PREFIXED_PLACEHOLDER_RE.search(body):
        return False
    return len(set(body)) >= 6 and _shannon_entropy(body) >= 2.5


def _looks_like_real_secret(token: str) -> bool:
    if len(token) < 16 or any(ch.isspace() for ch in token):
        return False
    if token.startswith(("$", "%", "<", "[", "{", "./", "../", "~/")):
        return False
    if any(tok in token for tok in ("...", "…", "***", "<", ">")):
        return False
    if _PLACEHOLDER_RE.search(token):
        return False
    if len(set(token)) < (6 if len(token) < 20 else 8):
        return False
    lowers = sum(ch.islower() for ch in token)
    uppers = sum(ch.isupper() for ch in token)
    digits = sum(ch.isdigit() for ch in token)
    symbols = sum(not ch.isalnum() and ch not in "-_" for ch in token)
    if sum(c > 0 for c in (lowers, uppers, digits, symbols)) < 2:
        return False
    if not (digits >= 2 or (uppers >= 2 and lowers >= 2) or symbols >= 2):
        return False
    return _shannon_entropy(token) >= 3.0


def _shannon_entropy(value: str) -> float:
    length = len(value)
    counts = Counter(value)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())
