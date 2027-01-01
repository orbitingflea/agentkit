"""Run the Zoom Web page scripts in Chrome, on markup copied from Zoom's web client."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Generator

import pytest

from agentkit.chat._zoom_web_cdp import CdpClient, find_chrome_binary
from agentkit.chat._zoom_web_dom import ZoomWebDom

_LEAVE = '<button aria-label="Leave" class="footer__leave-btn">Leave</button>'
_CHAT_TOGGLE = (
    '<button aria-label="open the chat panel, 2 unread messages"'
    " onclick=\"this.setAttribute('aria-label', 'close the chat panel')\">Chat</button>"
)


def _row(index: int, *, msg_id: str = "", sender: str = "", body: str = "") -> str:
    data_id = f' data-id="{msg_id}"' if msg_id else ""
    header = (
        f'<span class="chat-message-text__user-name">{sender}</span>' if sender else ""
    )
    return (
        f'<div id="chat-item-container-{index}" class="chat-item-container"{data_id}>'
        f'<div class="new-chat-message__container">{header}{body}</div></div>'
    )


def _text(text: str, *, box_id: str = "") -> str:
    return f'<div id="{box_id}" class="new-chat-message__text-box">{text}</div>'


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Generator[CdpClient]:
    try:
        chrome = find_chrome_binary()
    except FileNotFoundError:
        pytest.skip("Chrome is not installed")
    tmp = tmp_path_factory.mktemp("chrome")
    page = tmp / "zoom-page.html"
    page.write_text("<!doctype html><title>Sync - Zoom</title>", encoding="utf-8")
    port_file = tmp / "profile" / "DevToolsActivePort"
    proc = subprocess.Popen(
        [
            chrome,
            "--headless=new",
            "--no-sandbox",
            "--no-first-run",
            f"--user-data-dir={port_file.parent}",
            "--remote-debugging-port=0",
            page.as_uri(),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while not port_file.is_file() or not port_file.read_text().strip():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        port = port_file.read_text().splitlines()[0]
        with CdpClient(
            f"http://127.0.0.1:{port}", target_url_hint="zoom-page"
        ) as connected:
            _wait_until_loaded(connected)
            yield connected
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _wait_until_loaded(client: CdpClient) -> None:
    """Wait for a complete page that no page script has read yet."""
    is_fresh = (
        "document.readyState==='complete'&&document.title!==''&&!document.__akPage"
    )
    deadline = time.monotonic() + 10
    while not client.evaluate(is_fresh):
        assert time.monotonic() < deadline
        time.sleep(0.02)


def _show(client: CdpClient, html: str, *, reload: bool = False) -> ZoomWebDom:
    if reload:
        client.command("Page.reload")
        _wait_until_loaded(client)
    client.evaluate(f"document.body.innerHTML={html!r};0")
    return ZoomWebDom(client)


def test_only_a_waiting_person_is_outside_the_meeting(client: CdpClient) -> None:
    host_panel = (
        '<div class="waiting-room-list-container__scrollable">Waiting (1)'
        '<button class="participants-item__waiting-room-action">Admit</button></div>'
    )
    assert _show(client, _LEAVE + host_panel).poll_state().in_meeting
    for waiting in (
        '<div class="waiting-room-container">Please wait</div>',
        '<div class="mobile-waiting-room">Please wait</div>',
        '<button class="preview-join-button">Join</button>',
    ):
        assert not _show(client, _LEAVE + waiting).poll_state().in_meeting


def test_the_dialog_that_ends_the_meeting_is_seen_over_the_page(
    client: CdpClient,
) -> None:
    def dialog(name: str, style: str = "") -> str:
        return (
            f'<div role="dialog" aria-label="{name}" aria-modal="true" style="{style}">'
            '<div class="zm-modal-body-title">Title</div><button>OK</button></div>'
        )

    dom = _show(client, _LEAVE + dialog("Meeting is end now"))
    state = dom.poll_state()
    assert not state.has_ended and not state.in_meeting  # It was over before we came.

    _show(client, _LEAVE)
    assert dom.poll_state().in_meeting
    for name in ("Meeting is end now", "You have been removed"):
        _show(client, _LEAVE + dialog(name))
        assert dom.poll_state().has_ended
        _show(client, _LEAVE + dialog(name, "display:none"))
        assert not dom.poll_state().has_ended
    for other in (_LEAVE + dialog("Leave meeting"), ""):
        _show(client, other)
        assert not dom.poll_state().has_ended


def test_open_chat_clicks_only_the_button_that_opens_the_panel(
    client: CdpClient,
) -> None:
    webinar_tab = '<button aria-label="Chat">Chat</button>'
    assert not _show(client, _LEAVE + webinar_tab).open_chat()
    dom = _show(client, _LEAVE + webinar_tab + _CHAT_TOGGLE)
    assert dom.open_chat()
    assert not dom.open_chat()


def test_a_file_row_names_the_sender_of_the_text_below_it(client: CdpClient) -> None:
    dom = _show(
        client,
        _LEAVE
        + _row(0, msg_id="m0", sender="Alice", body=_text("hi"))
        + _row(
            1,
            msg_id="m1",
            sender="Bob",
            body='<div class="new-chat-message__file-box" id="m1">plan.pdf</div>',
        )
        + _row(2, msg_id="m2", body=_text("see the file")),
    )
    assert [(m.sender, m.text) for m in dom.poll_state().chat_messages] == [
        ("Alice", "hi"),
        ("Bob", "see the file"),
    ]


def test_a_chat_message_keeps_its_id_when_the_page_changes(client: CdpClient) -> None:
    mention = '<span data-id="user-9">@Bob</span> hi'

    def ids(html: str, *, reload: bool = False) -> list[str]:
        dom = _show(client, _LEAVE + html, reload=reload)
        return [m.id for m in dom.poll_state().chat_messages]

    in_row = _row(0, msg_id="m1", sender="Alice", body=_text(mention))
    in_box = _row(4, sender="Alice", body=_text(mention, box_id="m1"))
    assert ids(in_row) == ids(in_box) == ids(in_box, reload=True) == ["m1"]

    old_client = _row(0, sender="Alice", body=_text("hi", box_id="chat-message-0"))
    first = ids(old_client)
    assert first == ids(old_client)
    assert first != ids(old_client, reload=True)
