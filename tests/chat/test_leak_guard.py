"""Tests for outbound env-dump/secret leak guard and heredoc prompt/CLI guidance."""

from __future__ import annotations

import base64
import random
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from support.chat import chat
from support.cli import run_cli, run_t3_cli

from agentkit.chat import Core, MockRuntime, OutboundLeakError
from agentkit.chat._cli import build_parser
from agentkit.chat._external import ExternalBackend
from agentkit.chat._leak_guard import check_outbound_text
from agentkit.chat._listing import ListStatus
from agentkit.chat._prompts import DEFAULT_SYSTEM_PROMPT
from agentkit.chat._types import Channel, Thread, ThreadPage
from agentkit.chat.t3code import T3Bridge, t3_reply_hint, t3_system_prompt
from agentkit.chat.testing import RecordingAdapter


def _tok(*parts: str) -> str:
    return "".join(parts)


class _SpyExternal:
    prefix = "t3"

    def __init__(self) -> None:
        self.opened: list[tuple[str, str, str]] = []
        self.posted: list[tuple[str, str, str]] = []

    def list_channels(self) -> list[Channel]:
        return [Channel("t3")]

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        return ThreadPage((), complete=True)

    def read_thread(
        self, ref: str, channel: str | None = None, *, limit: int | None = None
    ) -> str:
        return ""

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        self.opened.append((channel, title, text))
        return Thread("ext-1", "ext-1", title)

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        self.posted.append((ref, channel, text))
        return "ext-msg-1"


_ENV_DUMPS: list[tuple[str, str, str]] = [
    (
        (
            'declare -x HOME="/home/ubuntu"\n'
            'declare -x PATH="/usr/local/bin:/usr/bin"\n'
            'declare -x SHELL="/bin/bash"'
        ),
        "declare -x",
        "/home/ubuntu",
    ),
    (
        (
            'Found `/var -> /private/var` then declare -x HOME="/home/alice"\n'
            'declare -x PWD="/srv/app"\ndeclare -x USER="alice" done'
        ),
        "declare -x",
        "/srv/app",
    ),
    (
        'declare -x A="val1" declare -x B="val2" declare -x C="val3"',
        "declare -x",
        "val2",
    ),
    (
        (
            "export HOME='/home/ubuntu'\nexport PATH='/usr/bin:/bin'\n"
            "export SHELL='/bin/bash'"
        ),
        "export",
        "/home/ubuntu",
    ),
    (
        "prefix export HOME='/home/u'\nexport PATH='/usr/bin'\nexport USER='u'",
        "export",
        "/home/u",
    ),
    (
        "\n".join(f"export APP_SETTING_{i}=value_{i}_prod" for i in range(6)),
        "export",
        "value_3_prod",
    ),
    (
        "HOME=/home/ubuntu\nPATH=/usr/bin:/bin\nSHELL=/bin/bash\nUSER=ubuntu",
        "env",
        "/home/ubuntu",
    ),
    (
        "Captured: HOME=/home/ubuntu\nPATH=/usr/bin\nSHELL=/bin/bash",
        "env",
        "/home/ubuntu",
    ),
    (
        "HOME=/home/ubuntu PATH=/usr/bin SHELL=/bin/bash USER=ubuntu",
        "env",
        "/home/ubuntu",
    ),
    (
        'HOME="/home/ubuntu" PATH="/usr/bin" SHELL="/bin/bash" USER="ubuntu"',
        "env",
        "/home/ubuntu",
    ),
    (
        'Captured: HOME="/home/ubuntu"\nPATH=/usr/bin\nSHELL=/bin/bash',
        "env",
        "/home/ubuntu",
    ),
    ("\n".join(f"SERVICE_OPT_{i}=realval{i}" for i in range(8)), "env", "realval5"),
]


@pytest.mark.parametrize(("payload", "expected_kind", "never_echo"), _ENV_DUMPS)
def test_blocks_shell_env_dumps_without_echoing(
    payload: str, expected_kind: str, never_echo: str
) -> None:
    with pytest.raises(OutboundLeakError) as exc_info:
        check_outbound_text(payload)
    assert isinstance(exc_info.value, ValueError)
    msg = str(exc_info.value)
    assert expected_kind in msg and never_echo not in msg


_HEX32 = _tok("9f8e7d6c5b4a3210", "fedcba9876543210")
_SECRETS: list[tuple[str, str]] = [
    (_HEX32, 'T3_ACP_MCP_AUTHORIZATION="Bearer {}"'),
    (
        _tok("aB3dE5fG7hI9jK1l", "M3nO5pQ7rS9tU1vW"),
        'declare -x AGENTKIT_CHAT_TOKEN="{}"',
    ),
    (_tok("zY9xW8vU7tS6rQ5p", "O4nM3lK2jI1hG0fE"), "AGENTKIT_CHAT_T3_TOKEN={}"),
    (
        _tok("550e8400-e29b-41d4-", "a716-446655440000"),
        '"T3_ACP_MCP_AUTHORIZATION": "{}"',
    ),
    (_HEX32, "Authorization: Bearer {}"),
    (_HEX32, '{{"Authorization": "Bearer {}"}}'),
    (_HEX32, "{{'Authorization': 'Bearer {}'}}"),
    (_tok("ghp_", "9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9uV8wX"), "token: {}"),
    (
        _tok(
            "github_pat_",
            "11AB9C7D5E3F2G8H4J6K0_",
            "aB9cD7eF5gH3iJ1kL8mN6oP4qR2sT0uV9wX7",
        ),
        "{}",
    ),
    (_tok("sk-ant-", "api03-", "Ab9Cd7Ef5Gh3Ij1Kl8Mn6Op4Qr2St0Uv9Wx7_-"), "key={}"),
    (_tok("sk-proj-", "Ab9Cd7Ef5Gh3Ij1Kl8Mn6Op4Qr2St0Uv9Wx7_-"), "here is {}"),
    (_tok("sk-", "9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9uV8wX"), "legacy {}"),
    (_tok("AIza", "SyD9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9u"), "{}"),
    (_tok("AKIA", "9J8K7L6M5N4P3Q2R"), "aws={}"),
    (
        _tok("/aB3dE5fG7hI9jK1lM3n", "O5pQ7rS9tU1vW2xY4zA+"),
        "AWS_SECRET_ACCESS_KEY={}",
    ),
    (_tok("xoxb-", "748291036451-", "987654321098-aB3dE5fG7hI9jK1lM3nO5pQ7"), "{}"),
    (
        _tok(
            "MTQ4MjkwMzc1NjE4NDkyMDM1Nzg5.",
            "GhIjKl.",
            "Mn9Op7Qr5St3Uv1Wx8Yz6Ab4Cd2Ef0_-",
        ),
        "{}",
    ),
    (
        _tok(
            "https://discord.com/api/webhooks/123456789012345678/",
            "aB3dE5fG7hI9jK1lM3nO5pQ7rS9tU1vW2xY4zA6bC8dE0f",
        ),
        "{}",
    ),
    (_tok("sk_live_", "9aB8cD7eF6gH5iJ4kL3mN2oP1qR0"), "{}"),
    (_tok("npm_", "9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9uV8wX"), "{}"),
    (_tok("hf_", "9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9uV8"), "{}"),
    (
        _tok(
            "eyJhbGciOiJIUzI1NiJ9.",
            "eyJzdWIiOiJ1c2VyXzEyMyJ9.",
            "9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9u",
        ),
        "{}",
    ),
    (
        _tok(
            "-----BEGIN RSA PRIVATE KEY-----\n",
            "MIIEpAIBAAKCAQEA9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9uV8wX\n",
            "-----END RSA PRIVATE KEY-----",
        ),
        "{}",
    ),
]


@pytest.mark.parametrize(("secret", "context_template"), _SECRETS)
def test_blocks_real_secret_tokens_and_never_echoes_secret(
    secret: str, context_template: str
) -> None:
    with pytest.raises(OutboundLeakError) as exc_info:
        check_outbound_text(context_template.format(secret))
    msg = str(exc_info.value)
    assert secret not in msg and secret[:12] not in msg


_SAFE_TEXTS = [
    "",
    "Fixed the bug where `export` inside double quotes printed `declare -x` lines.",
    "Make sure `T3_ACP_MCP_AUTHORIZATION`, `AGENTKIT_CHAT_TOKEN`, and `OPENAI_API_KEY` stay private.",
    "Run `export FOO=1` then `export BAR=2` then `export BAZ=3`.",
    "HOST=127.0.0.1\nPORT=8080\nDEBUG=true",
    "Check env:\nHOME=/home/user\nPATH=/usr/local/bin:$PATH",
    "\n".join(f"CONST_{i} = {i}" for i in range(12)),
    "\n".join(f"export APP_VAR_{i}=<your-value-{i}>" for i in range(8)),
    "T3_ACP_MCP_AUTHORIZATION=<token>",
    "AGENTKIT_CHAT_TOKEN=$TOKEN",
    'export OPENAI_API_KEY="sk-your-api-key-here"',
    "GITHUB_TOKEN=" + _tok("ghp_", "x" * 36),
    "AWS_ACCESS_KEY_ID=" + _tok("AKIA", "IOSFODNN7EXAMPLE"),
    "AWS_SECRET_ACCESS_KEY=" + _tok("wJalrXUtnFEMI/K7MDENG/bPxRfiCY", "EXAMPLEKEY"),
    "DISCORD_TOKEN=REDACTED",
    "MY_TOKEN=my-app-token-v2",
    "SSL_PRIVATE_KEY=/etc/ssl/private.pem",
    "T3CODE_THREAD_ID=550e8400-e29b-41d4-a716-446655440000",
    "SSH_PUBLIC_KEY=" + _tok("AAAAB3NzaC1yc2EAAAADAQABAAABgQ", "9aB8cD7eF6"),
    "OAUTH_TOKEN_URL=https://auth.example.com/oauth/token",
    "Commit 9f8e7d6c5b4a3210fedcba9876543210abcdef12 landed cleanly.",
    "Never paste `-----BEGIN PRIVATE KEY-----` into a chat thread.",
    "Authorization: Bearer <your-token-here>",
    'export PATH="$HOME/.local/bin:$PATH"\nexport EDITOR=vim\nexport PYTHONPATH=src',
    "Use `export HOME=/tmp`, `export PATH=/bin`, and `export SHELL=/bin/sh`.",
    "export AGENTKIT_CHAT_SOCKET=<path>\nexport AGENTKIT_CHAT_TOKEN=<token>\nexport T3CODE_THREAD_ID=<id>",
    "HOME=<your-home>\nPATH=<your-path>\nUSER=<your-user>",
    "HOME=/home/me\nPATH=$PATH:/x\nDEBUG=1",
    "SECRET_KEY = os.environ.get(key_name)",
    "BOT_TOKEN = config.discord.bot_token",
    "AUTH_TOKEN = client.auth.get_token()",
    "API_KEY = settings.OPENAI_API_KEY",
]


@pytest.mark.parametrize("text", _SAFE_TEXTS)
def test_allows_normal_discussion_var_names_and_placeholders(text: str) -> None:
    check_outbound_text(text)


_KEY_BODY = base64.b64encode(random.Random(492).randbytes(1200)).decode()
_KEY_LINES = [_KEY_BODY[i : i + 64] for i in range(0, len(_KEY_BODY), 64)]
_PEM_HEADERS = ["Proc-Type: 4,ENCRYPTED", "DEK-Info: DES-EDE3-CBC,3F17F5316E2BAC89", ""]


def _pem(body: list[str], label: str = "PRIVATE KEY") -> list[str]:
    return [f"-----BEGIN {label}-----", *body, f"-----END {label}-----"]


_KEY_LAYOUTS: dict[str, Callable[[list[str]], str]] = {
    "plain": "\n".join,
    "crlf": "\r\n".join,
    "spaces": " ".join,
    "json": lambda lines: '{"private_key": "' + "\\n".join(lines) + '\\n"}',
    "json in json": "\\\\n".join,
    "json with escaped slashes": lambda lines: (
        "\\r\\n".join(lines).replace("/", "\\/")
    ),
    "quoted": lambda lines: "\n".join(f"> {line}" for line in lines),
    "numbered": lambda lines: "\n".join(
        f"{i:6}\t{line}" for i, line in enumerate(lines)
    ),
    "source code": lambda lines: "\n".join(f'"{line}\\n" +' for line in lines),
}
_KEYS = {
    "whole": _pem(_KEY_LINES),
    "encrypted": _pem(_PEM_HEADERS + _KEY_LINES, "RSA PRIVATE KEY"),
    "pgp": _pem(
        ["Version: Tool v2.0 (https://tool.example)", "", *_KEY_LINES],
        "PGP PRIVATE KEY BLOCK",
    ),
    "word in body": _pem(["fAkE" + _KEY_LINES[0], *_KEY_LINES[1:]]),
    "cut off": _pem(_KEY_LINES)[:2],
}


@pytest.mark.parametrize("layout", _KEY_LAYOUTS)
@pytest.mark.parametrize("key", _KEYS)
def test_blocks_private_keys_in_every_layout(key: str, layout: str) -> None:
    text = _KEY_LAYOUTS[layout](_KEYS[key])
    for message in (text, f"mine: {text}\nthanks"):
        with pytest.raises(OutboundLeakError, match="private_key"):
            check_outbound_text(message)


@pytest.mark.parametrize(
    "text",
    [
        "\n".join(_pem(["..."])),
        "\n".join(_pem(["MIIEvQIBADANBg..."])),
        "\n".join(_pem(["<your private key>"])),
        "\n".join(_pem(["YOUR_PRIVATE_KEY_GOES_HERE_PLEASE_REPLACE"])),
        "\n".join(_pem(["MIIEpAIBAAKCAQEA" + "x" * 48])),
        "\n".join([*_pem(["..."]), _KEY_BODY]),
        f"`-----BEGIN PRIVATE KEY-----` was added in {_HEX32}.",
        f'"-----BEGIN PRIVATE KEY-----" was added in {_HEX32}.',
        "-----BEGIN PRIVATE KEY----- is the first line of every key file on disk.",
        '"-----BEGIN PRIVATE KEY-----" in src/agentkit/chat/LeakGuard/PrivateKeyDetector.py',
        r"-----BEGIN PRIVATE KEY----- is in C:\Users\Alice\Documents\MyProject\Tests\Guard.py",
        "'-----BEGIN PRIVATE KEY-----', 'OutboundLeakErrorHandler', 'PrivateKeyDetectorRule'",
        (
            "-----BEGIN PRIVATE KEY----- https://github.example/Tool/Repo/blob/"
            f"{_HEX32}/src/Guard/PrivateKeyDetector.py"
        ),
    ],
)
def test_allows_private_key_markers_without_a_key(text: str) -> None:
    check_outbound_text(text)


def test_core_boundaries_block_leaks_and_allow_inbound_receive(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    secret = _tok("ghp_", "9aB8cD7eF6gH5iJ4kL3mN2oP1qR0sT9uV8wX")
    env_dump = (
        'declare -x HOME="/root"\ndeclare -x PATH="/usr/bin"\ndeclare -x USER="root"'
    )
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        # Inbound human messages are never blocked.
        thread, _, _, _ = core.receive("p1", "k1", f"user pasted {secret}")
        assert core.list_messages("p1", "k1")[0].text == f"user pasted {secret}"

        # post / post_by_id block before sending or persisting.
        with pytest.raises(OutboundLeakError) as post_exc:
            core.post("p1", "k1", f"leaked {secret}")
        assert secret not in str(post_exc.value)
        with pytest.raises(OutboundLeakError) as post_id_exc:
            core.post_by_id("p1", thread.id, env_dump)
        assert "/root" not in str(post_id_exc.value)
        assert adapter.messages == []

        # edit / edit_by_id block before editing and keep prior text intact.
        m2 = core.post("p1", "k1", "clean reply")
        with pytest.raises(OutboundLeakError) as edit_exc:
            core.edit("p1", "k1", m2, f"oops {secret}")
        assert secret not in str(edit_exc.value)
        with pytest.raises(OutboundLeakError):
            core.edit_by_id("p1", thread.id, m2, env_dump)
        assert [m.text for m in core.list_messages("p1", "k1")][-1] == "clean reply"

        # open_thread blocks leaking title (including multiline dumps) or text BEFORE creating any thread.
        multiline_env = "\n".join(f"SERVICE_OPT_{i}=realval{i}" for i in range(8))
        with pytest.raises(OutboundLeakError) as title_exc:
            core.open_thread("p1", f"Title {secret}", "clean opener")
        assert secret not in str(title_exc.value)
        with pytest.raises(OutboundLeakError):
            core.open_thread("p1", multiline_env, "clean opener")
        with pytest.raises(OutboundLeakError) as body_exc:
            core.open_thread("p1", "Clean Title", env_dump)
        assert "/root" not in str(body_exc.value)
        assert adapter.opened == []

        # notify_by_id and set_title also block leaks (including multiline title dumps).
        with pytest.raises(OutboundLeakError):
            core.notify_by_id("p1", thread.id, f"notice {secret}")
        assert adapter.notices == []
        with pytest.raises(OutboundLeakError):
            core.set_title(thread.id, f"Renamed {secret}")
        with pytest.raises(OutboundLeakError):
            core.set_title(thread.id, multiline_env)
        found = core.find_thread_by_key("p1", "k1")
        assert found is not None and found.title == thread.title


def test_session_and_external_boundaries_block_leaks(tmp_path: Path) -> None:
    ext: ExternalBackend = _SpyExternal()
    secret = _tok("sk-proj-", "Ab9Cd7Ef5Gh3Ij1Kl8Mn6Op4Qr2St0Uv9Wx7_-")
    with chat(tmp_path, RecordingAdapter(), MockRuntime(), externals=(ext,)) as (
        core,
        router,
    ):
        router.on_message("p1", "k1", "hello")
        m1_id = core.list_messages("p1", "k1")[0].id
        session = router.session("sess-1")
        assert session is not None

        with pytest.raises(OutboundLeakError) as ext_post_exc:
            router.dispatch_command(
                "sess-1",
                "post",
                {"channel": "t3", "thread": "t3-1", "text": f"token {secret}"},
            )
        assert secret not in str(ext_post_exc.value)

        with pytest.raises(OutboundLeakError) as ext_open_exc:
            router.dispatch_command(
                "sess-1",
                "open-thread",
                {"channel": "t3", "title": "Clean", "text": f"token {secret}"},
            )
        assert secret not in str(ext_open_exc.value)

        with pytest.raises(OutboundLeakError):
            session.open_thread(f"Bad {secret}", "clean", channel="t3")

        assert isinstance(ext, _SpyExternal)
        assert ext.posted == [] and ext.opened == []

        with pytest.raises(OutboundLeakError):
            session.post(f"token {secret}", after=m1_id)
        m2_id = session.post("ok", after=m1_id)
        with pytest.raises(OutboundLeakError):
            session.edit(m2_id, f"token {secret}")
        with pytest.raises(OutboundLeakError):
            session.open_thread("Clean", f"token {secret}")


def test_cli_blocks_leaks_and_allows_heredoc_backticks(tmp_path: Path) -> None:
    secret = _HEX32
    leaked = f'T3_ACP_MCP_AUTHORIZATION="Bearer {secret}"'
    safe_backticks = "Use `export` or `$(cmd)` safely via `- <<'MSG'`."
    results: list[tuple[int, str, str]] = []

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        m1 = prompt.split("]", 1)[0].lstrip("[")
        for text in (leaked, safe_backticks):
            res = run_cli(["post", "--after", m1, "-"], env, text)
            results.append((res.returncode, res.stdout, res.stderr))

    with chat(tmp_path / "ipc", RecordingAdapter(), MockRuntime(on_turn)) as (
        core,
        router,
    ):
        router.on_message("p1", "k1", "hi")
        assert [m.text for m in core.list_messages("p1", "k1")][-1] == safe_backticks

    assert results[0][0] == 1
    assert "Outbound text blocked" in results[0][2] and secret not in results[0][2]
    assert results[1][0] == 0

    with tempfile.TemporaryDirectory(prefix="act3-lg-") as sock_dir:
        sock = Path(sock_dir) / "bridge.sock"
        with (
            chat(tmp_path / "t3", RecordingAdapter(), MockRuntime()) as (core, router),
            T3Bridge(router, socket_path=sock),
        ):
            router.on_message("p1", "k1", "hello")
            m1_id = core.list_messages("p1", "k1")[0].id
            thread = core.find_thread_by_key("p1", "k1")
            assert thread is not None
            sid = router.subscribers_of(thread.id)[0].session_id
            bad_t3 = run_t3_cli(
                ["--socket", str(sock), "post", "--after", m1_id, "-"],
                thread_id=sid,
                stdin_text=leaked,
            )
            assert bad_t3.returncode == 1
            assert "Outbound text blocked" in bad_t3.stderr
            assert secret not in bad_t3.stderr


def test_prompts_and_cli_help_default_to_heredoc_and_warn_double_quotes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sock = tmp_path / "bridge.sock"
    for prompt in (
        DEFAULT_SYSTEM_PROMPT,
        t3_system_prompt(sock),
        t3_system_prompt(sock, supports_reply=True, supports_files=True),
        t3_system_prompt(
            sock, supports_reply=True, supports_files=True, supports_open_thread=True
        ),
        t3_reply_hint(sock),
    ):
        for needle in ("- <<'MSG'", "double-quoted", "backticks", "$()"):
            assert needle in prompt

    for prog in ("agentkit chat", "agentkit chat t3"):
        parser = build_parser(prog)
        helps = [parser.format_help()]
        for cmd in ("post", "edit", "open-thread"):
            with pytest.raises(SystemExit):
                parser.parse_args([cmd, "--help"])
            helps.append(capsys.readouterr().out)
        for text in helps:
            flat = " ".join(text.replace("-\n", "-").split())
            for needle in ("- <<'MSG'", "double-quoted", "backticks", "$()"):
                assert needle in flat
