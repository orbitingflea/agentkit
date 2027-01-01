"""Zoom Web DOM inspection, chat typing over CDP, and meeting text helpers."""

from __future__ import annotations

import hashlib
import re
import threading
import time
import urllib.parse
from collections.abc import Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from agentkit.chat._types import DeliveryUnknown
from agentkit.chat._zoom_web_cdp import MEETING_ID_RE, CdpClient, CdpError

__all__ = [
    "ZoomChatMessage",
    "ZoomPageState",
    "ZoomWebDom",
    "derive_meeting_key",
    "extract_meeting_id_key",
    "normalize_speaker_id",
    "parse_sender_label",
]

_SELF_MARKERS = frozenset({"me", "you"})
_SENDER_TO_RE = re.compile(r"^(.+)\s+to\s+\S.*$", re.IGNORECASE)
_SELF_SUFFIX_RE = re.compile(r"\s*\((?:[^()]*,\s*)?(?:me|you)\)\s*$", re.IGNORECASE)
_TALKING_SUFFIX_RE = re.compile(r"\s+is\s+talking\.?$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ZoomChatMessage:
    """One visible Zoom Web in-meeting chat message."""

    id: str
    sender: str
    text: str
    is_self: bool = False


@dataclass(frozen=True, slots=True)
class ZoomPageState:
    """Snapshot of Zoom Web meeting presence, active speaker, and chat messages."""

    url: str = ""
    title: str = ""
    in_meeting: bool = False
    has_ended: bool = False
    active_speaker: str = ""
    self_name: str = ""
    chat_messages: tuple[ZoomChatMessage, ...] = ()
    chat_input_ready: bool = False


def extract_meeting_id_key(url: str) -> str | None:
    """Return `zoom-<id>` when `url` contains a numeric Zoom meeting ID."""
    match = MEETING_ID_RE.search(urllib.parse.urlsplit(url.strip()).path)
    return f"zoom-{match.group(1)}" if match else None


def derive_meeting_key(url: str) -> str:
    """Derive a stable thread key from a Zoom meeting URL."""
    cleaned = url.strip()
    if not cleaned:
        return "zoom-meeting"
    numeric = extract_meeting_id_key(cleaned)
    if numeric is not None:
        return numeric
    parts = urllib.parse.urlsplit(cleaned)
    stable = (
        f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path}".rstrip("/")
        if parts.scheme and parts.netloc
        else cleaned
    )
    return f"zoom-{hashlib.sha256(stable.encode()).hexdigest()[:10]}"


def normalize_speaker_id(name: str) -> str:
    """Map a participant display name to a collision-free segmenter ID."""
    cleaned = " ".join(name.split()).lower()
    if not cleaned:
        return "meeting"
    return f"spk-{hashlib.sha256(cleaned.encode()).hexdigest()[:12]}"


def parse_sender_label(raw: str) -> tuple[str, bool]:
    """Normalize a Zoom chat sender label and report whether it marks the local user."""
    collapsed = " ".join(raw.split())
    if _SELF_SUFFIX_RE.search(collapsed):
        base = _SELF_SUFFIX_RE.sub("", collapsed).strip()
        return base or "Participant", True
    base = _SENDER_TO_RE.sub(r"\1", collapsed).strip()
    is_self = bool(_SELF_SUFFIX_RE.search(base))
    base = _SELF_SUFFIX_RE.sub("", base).strip()
    if base.lower() in _SELF_MARKERS:
        return base, True
    return base or "Participant", is_self


_DOCS_JS = (
    "const docs=[document];"
    "for(const f of document.querySelectorAll('iframe')){"
    "try{if(f.contentDocument&&!docs.includes(f.contentDocument))docs.push(f.contentDocument);}catch(_e){}}"
    "const vis=(e)=>{if(!e)return false;const r=e.getBoundingClientRect();return r.width>0&&r.height>0;};"
    "const q=(s)=>{for(const d of docs){const e=d.querySelector(s);if(e)return e;}return null;};"
    "const qVis=(s)=>{for(const d of docs){for(const e of d.querySelectorAll(s)){if(vis(e))return e;}}return null;};"
)
_INPUT_SEL = (
    'textarea[placeholder*="message" i],'
    'textarea[aria-label*="chat" i],'
    'textarea[class*="chat-box__chat-textarea"],'
    '[class*="chat-rtf-box__editor"][contenteditable="true"],'
    '[class*="chat-rtf-box__editor"] [contenteditable="true"],'
    "#chat-input"
)
_PRE_JOIN_SEL = '.waiting-room-container,.mobile-waiting-room,[class*="preview-join"]'
_IN_MEETING_SEL = (
    'button[class*="footer__leave-btn"],'
    '[class*="footer__leave-btn"] button,'
    'button[aria-label="Leave" i],'
    'button[aria-label*="end meeting" i],'
    '[class*="speaker-active-container"],'
    "#chat-list,"
    "#chat-list-content"
)
# The fixed names of the dialogs that Zoom shows over the meeting page once the host
# ends the meeting or removes this participant. A lost connection has another dialog.
_ENDED_SEL = (
    '[role="dialog"][aria-label="Meeting is end now"],'
    '[role="dialog"][aria-label="You have been removed"]'
)
_MSG_SEL = (
    '[id^="chat-item-container-"],'
    '[class*="chat-item-container"],'
    '[id^="chat-message-"],'
    '[class*="new-chat-message__container"],'
    "[data-message-id]"
)

_POLL_STATE_JS = (
    "(()=>{" + _DOCS_JS + "let speaker='';"
    'for(const d of docs){for(const e of d.querySelectorAll(\'[class*="active-speaker"] [class*="avatar-footer"] span,[class*="speaker-active-container"] [class*="avatar-footer"] span,[class*="video-frame--active"] [class*="avatar-footer"] span,[aria-label*="is talking" i]\')){'
    "const lbl=(e.getAttribute('aria-label')||'').trim();"
    "const t=(/is\\s+talking/i.test(lbl)?lbl:(e.textContent||lbl)).trim();if(t){speaker=t;break;}}if(speaker)break;}"
    "let selfName='';"
    'for(const d of docs){for(const e of d.querySelectorAll(\'[class*="avatar-footer"] span,[class*="participants-item__display-name"]\')){'
    "const t=(e.textContent||'').trim();if(/\\((?:[^()]*,\\s*)?(?:me|you)\\)\\s*$/i.test(t)){selfName=t;break;}}if(selfName)break;}"
    f"const chatInputReady=Boolean(qVis({_INPUT_SEL!r}));"
    f"const preJoin=Boolean(qVis({_PRE_JOIN_SEL!r}));"
    f"const inMeeting=!preJoin&&Boolean(q({_IN_MEETING_SEL!r})||chatInputReady||speaker);"
    f"const hasEnded=Boolean(qVis({_ENDED_SEL!r}));"
    f"const msgSel={_MSG_SEL!r};const messages=[];"
    "for(const d of docs){d.__akPage=d.__akPage||Math.random().toString(36).slice(2,10);"
    "for(const item of d.querySelectorAll(msgSel)){"
    "if(item.parentElement&&item.parentElement.closest(msgSel))continue;"
    'const sEl=item.querySelector(\'[class*="chat-message-text__user-name"],[class*="chat-item__sender"],[class*="user-name"]\');'
    'const tEl=item.querySelector(\'[class*="new-chat-message__text-box"],[class*="chat-message__text-content"],[class*="chat-item__chat-info-msg"]\');'
    "const text=tEl?(tEl.innerText||tEl.textContent||'').trim():'';"
    "const sender=sEl?(sEl.textContent||'').trim():'';"
    'const box=item.querySelector(\'[class*="new-chat-message__text-box"],[class*="new-chat-message__file-box"]\');'
    "const boxId=box&&!/^chat-/.test(box.id)?box.id:'';"
    "const named=item.querySelector('[data-message-id]');"
    "const id=item.getAttribute('data-id')||boxId||item.getAttribute('data-message-id')||(named?named.getAttribute('data-message-id'):'')||'';"
    "const place=d.__akPage+' '+item.id;"
    "const cls=String(item.className||'').toLowerCase();"
    "messages.push({id,place,sender,text,isSelfNode:cls.includes('self')||cls.includes('sender-me')||Boolean(item.querySelector('[class*=\"--self\"]'))});}}"
    'const topic=q(\'[class*="meeting-info"] [class*="topic"]\');'
    "return {url:String(window.location.href||''),title:String((topic?topic.textContent:document.title)||'').trim(),"
    "inMeeting,hasEnded,activeSpeaker:speaker,selfName,chatInputReady,chatMessages:messages};})()"
)

_FOCUS_CHAT_JS = (
    "(()=>{" + _DOCS_JS + f"const e=qVis({_INPUT_SEL!r});if(!e)return 'missing';"
    "if(e.disabled||e.getAttribute('aria-disabled')==='true')return 'disabled';"
    "const cur=('value' in e?e.value:e.textContent)||'';"
    "if(cur.trim())return 'non_empty';"
    "e.focus();return ((e.ownerDocument||document).activeElement===e)?'focused':'disabled';})()"
)

_OPEN_CHAT_JS = (
    "(()=>{"
    + _DOCS_JS
    + f"if(qVis({_PRE_JOIN_SEL!r})||!q({_IN_MEETING_SEL!r}))return false;"
    "const b=qVis('button[aria-label*=\"open the chat panel\" i]');"
    "if(!b)return false;b.click();return true;})()"
)

_SUBMIT_IF_PENDING_JS = (
    "(()=>{" + _DOCS_JS + f"const e=qVis({_INPUT_SEL!r});if(!e)return 'stuck';"
    "const cur=('value' in e?e.value:e.textContent)||'';if(!cur.trim())return 'empty';"
    "const d=e.ownerDocument||document;"
    'const b=d.querySelector(\'button[class*="chat-box__send-btn"],button[class*="chat-rtf-box__send"],button[aria-label="Send" i]\');'
    "if(b&&!b.disabled){b.click();return 'clicked';}return 'stuck';})()"
)

_INPUT_EMPTY_JS = (
    "(()=>{" + _DOCS_JS + f"const e=qVis({_INPUT_SEL!r});if(!e)return false;"
    "const cur=('value' in e?e.value:e.textContent)||'';return !cur.trim();})()"
)

_CLEAR_INPUT_JS = (
    "(()=>{" + _DOCS_JS + f"const e=qVis({_INPUT_SEL!r});if(!e)return false;"
    "if('value' in e){const d=e.ownerDocument||document;const proto=(d.defaultView||window).HTMLTextAreaElement?.prototype;"
    "const set=proto&&Object.getOwnPropertyDescriptor(proto,'value')?.set;"
    "if(set)set.call(e,'');else e.value='';}"
    "else{e.textContent='';}"
    "e.dispatchEvent(new Event('input',{bubbles:true}));return true;})()"
)


def _message_id(row: Mapping[str, Any]) -> str:
    """Return Zoom's id of a chat row, or one made from its page, place and content."""
    if row.get("id"):
        return str(row["id"])
    content = "\0".join(str(row.get(key, "")) for key in ("place", "sender", "text"))
    return f"dom-{hashlib.sha256(content.encode()).hexdigest()[:16]}"


def _read_messages(rows: Iterable[Mapping[str, Any]]) -> Iterator[ZoomChatMessage]:
    """Yield the rows that have text; a row without a sender belongs to the one above."""
    sender, is_own = "Participant", False
    for row in rows:
        if label := str(row.get("sender", "")).strip():
            sender, is_own = parse_sender_label(label)
            is_own = is_own or bool(row.get("isSelfNode"))
        if text := str(row.get("text", "")).strip():
            is_self = is_own or bool(row.get("isSelfNode"))
            yield ZoomChatMessage(_message_id(row), sender, text, is_self)


class ZoomWebDom:
    """Read Zoom Web meeting state/chat and send in-meeting chat via `CdpClient`."""

    def __init__(self, client: CdpClient) -> None:
        self._client = client
        self._page_lock = threading.Lock()
        self._live_tab = ""

    def _read_page(self) -> Mapping[str, Any]:
        """Read the tab in use. Only a tab that showed a live meeting can end it."""
        tab = self._client.connect()
        raw = self._client.evaluate(_POLL_STATE_JS)
        if not isinstance(raw, Mapping):
            return {}
        if raw.get("hasEnded") and tab != self._live_tab:
            return {**raw, "inMeeting": False, "hasEnded": False}
        if raw.get("inMeeting"):
            self._live_tab = tab
        return raw

    def poll_state(self) -> ZoomPageState:
        """Inspect the active Zoom Web tab for meeting presence, speaker, and chat."""
        with self._page_lock:
            raw = self._read_page()
            is_found = raw.get("inMeeting") or raw.get("hasEnded")
            if not is_found and self._client.refresh_target():
                raw = self._read_page()
        title = str(raw.get("title", "")).strip().removesuffix(" - Zoom").strip()
        raw_self = " ".join(str(raw.get("selfName", "")).split())
        self_name = _SELF_SUFFIX_RE.sub("", raw_self).strip() if raw_self else ""
        speaker = _SELF_SUFFIX_RE.sub(
            "",
            _TALKING_SUFFIX_RE.sub(
                "", " ".join(str(raw.get("activeSpeaker", "")).split())
            ),
        ).strip()
        return ZoomPageState(
            url=str(raw.get("url", "")),
            title=title,
            in_meeting=bool(raw.get("inMeeting", False)),
            has_ended=bool(raw.get("hasEnded", False)),
            active_speaker=speaker,
            self_name=self_name,
            chat_messages=tuple(_read_messages(raw.get("chatMessages") or ())),
            chat_input_ready=bool(raw.get("chatInputReady", False)),
        )

    def open_chat(self) -> bool:
        """Click the in-meeting Chat toggle button if the chat panel is closed."""
        with self._page_lock:
            return bool(self._client.evaluate(_OPEN_CHAT_JS))

    def _clear_input_best_effort(self, tab: str) -> None:
        with suppress(CdpError):
            self._client.connect(tab)
            self._client.evaluate(_CLEAR_INPUT_JS)

    def send_chat(self, text: str) -> None:
        """Type and submit one in-meeting Zoom Web chat message via CDP."""
        if not text.strip():
            raise ValueError("Zoom Web chat message must be non-empty")
        with self._page_lock:
            tab = self._client.connect()
            status = str(self._client.evaluate(_FOCUS_CHAT_JS) or "")
            if status == "missing" and bool(self._client.evaluate(_OPEN_CHAT_JS)):
                time.sleep(0.3)
                status = str(self._client.evaluate(_FOCUS_CHAT_JS) or "")
            if status == "non_empty":
                raise CdpError("Zoom Web chat input has unsent text")
            if status == "disabled":
                raise CdpError(
                    "Zoom Web chat input is disabled or could not be focused"
                )
            if status != "focused":
                raise CdpError("Zoom Web chat input is not open")
            lines = text.splitlines()
            try:
                for idx, line in enumerate(lines):
                    if line:
                        self._client.insert_text(line)
                    if idx + 1 < len(lines):
                        self._client.dispatch_enter(shift=True)
            except BaseException:
                self._clear_input_best_effort(tab)
                raise
            try:
                self._client.dispatch_enter(shift=False)
                time.sleep(0.2)
                submit = str(self._client.evaluate(_SUBMIT_IF_PENDING_JS) or "")
                if submit == "clicked":
                    time.sleep(0.2)
                    if bool(self._client.evaluate(_INPUT_EMPTY_JS)):
                        submit = "empty"
            except CdpError as exc:
                self._clear_input_best_effort(tab)
                raise DeliveryUnknown(exc) from exc
            if submit != "empty":
                self._clear_input_best_effort(tab)
                raise DeliveryUnknown(
                    CdpError("Zoom Web chat input did not clear after submit")
                )
