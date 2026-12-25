"""Zoom Web DOM inspection, chat typing over CDP, and meeting text helpers."""

from __future__ import annotations

import hashlib
import re
import threading
import time
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass

from agentkit.chat._types import DeliveryUnknown
from agentkit.chat._zoom_web_cdp import CdpClient, CdpError

__all__ = [
    "DEFAULT_MAX_CHAT_CHARS",
    "ZoomChatMessage",
    "ZoomPageState",
    "ZoomWebDom",
    "derive_meeting_key",
    "extract_meeting_id_key",
    "normalize_speaker_id",
    "parse_sender_label",
    "split_chat_text",
]

DEFAULT_MAX_CHAT_CHARS = 1000
_SELF_MARKERS = frozenset({"me", "you"})
_SENDER_TO_RE = re.compile(r"^(.+)\s+to\s+\S.*$", re.IGNORECASE)
_SELF_SUFFIX_RE = re.compile(r"\s*\((?:[^()]*,\s*)?(?:me|you)\)\s*$", re.IGNORECASE)
_TALKING_SUFFIX_RE = re.compile(r"\s+is\s+talking\.?$", re.IGNORECASE)
_MEETING_ID_RE = re.compile(r"/(?:j|s|w|wc(?:/join)?)/(\d{9,13})\b")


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
    active_speaker: str = ""
    self_name: str = ""
    chat_messages: tuple[ZoomChatMessage, ...] = ()
    chat_input_ready: bool = False


def extract_meeting_id_key(url: str) -> str | None:
    """Return `zoom-<id>` when `url` contains a numeric Zoom meeting ID."""
    match = _MEETING_ID_RE.search(urllib.parse.urlsplit(url.strip()).path)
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


def split_chat_text(text: str, max_chars: int = DEFAULT_MAX_CHAT_CHARS) -> list[str]:
    """Split `text` into Zoom chat chunks up to `max_chars` characters each."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not text.strip():
        return []
    stripped = text.strip("\r\n")
    chunks: list[str] = []
    while len(stripped) > max_chars:
        cut = stripped.rfind("\n", 0, max_chars + 1)
        sep = 1
        if cut <= 0 or not stripped[:cut].strip():
            cut = stripped.rfind(" ", 0, max_chars + 1)
        if cut <= 0 or not stripped[:cut].strip():
            cut = max_chars
            sep = 0
        chunk = stripped[:cut].rstrip()
        if chunk:
            chunks.append(chunk)
        stripped = stripped[cut + sep :]
    if stripped.strip():
        chunks.append(stripped.rstrip())
    return chunks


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
_PRE_JOIN_SEL = (
    '[class*="waiting-room"],'
    '[class*="preview-join"],'
    'button[class*="preview-join-button"]'
)
_IN_MEETING_SEL = (
    'button[class*="footer__leave-btn"],'
    '[class*="footer__leave-btn"] button,'
    'button[aria-label="Leave" i],'
    'button[aria-label*="end meeting" i],'
    '[class*="speaker-active-container"],'
    "#chat-list,"
    "#chat-list-content"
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
    f"const msgSel={_MSG_SEL!r};const messages=[];"
    "if(!window.__akChatBase)window.__akChatBase=Math.random().toString(36).slice(2,8);"
    "for(const d of docs){for(const item of d.querySelectorAll(msgSel)){"
    "if(item.parentElement&&item.parentElement.closest(msgSel))continue;"
    'const sEl=item.querySelector(\'[class*="chat-message-text__user-name"],[class*="chat-item__sender"],[class*="user-name"]\');'
    'const tEl=item.querySelector(\'[class*="new-chat-message__text-box"],[class*="chat-message__text-content"],[class*="chat-item__chat-info-msg"]\');'
    "const text=tEl?(tEl.innerText||tEl.textContent||'').trim():'';if(!text)continue;"
    "const sender=sEl?(sEl.textContent||'').trim():'';"
    "const idNode=item.querySelector('[id^=\"chat-message-\"],[data-message-id]');"
    "let id=item.getAttribute('id')||item.getAttribute('data-message-id')||(idNode&&(idNode.getAttribute('id')||idNode.getAttribute('data-message-id')))||'';"
    "if(!id){const sig=sender+'\\0'+text;"
    "if(item.getAttribute('data-ak-sig')===sig&&item.getAttribute('data-ak-id')){id=item.getAttribute('data-ak-id');}"
    "else{window.__akChatSeq=(window.__akChatSeq||0)+1;id='dom-'+window.__akChatBase+'-'+window.__akChatSeq;"
    "item.setAttribute('data-ak-id',id);item.setAttribute('data-ak-sig',sig);}}"
    "const cls=String(item.className||'').toLowerCase();"
    "messages.push({id,sender,text,isSelfNode:cls.includes('self')||cls.includes('sender-me')||Boolean(item.querySelector('[class*=\"--self\"]'))});}}"
    'const topic=q(\'[class*="meeting-info"] [class*="topic"]\');'
    "return {url:String(window.location.href||''),title:String((topic?topic.textContent:document.title)||'').trim(),"
    "inMeeting,activeSpeaker:speaker,selfName,chatInputReady,chatMessages:messages};})()"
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
    'const b=qVis(\'button[aria-label*="open the chat panel" i],button[aria-label="Chat" i]\');'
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


class ZoomWebDom:
    """Read Zoom Web meeting state/chat and send in-meeting chat via `CdpClient`."""

    def __init__(self, client: CdpClient) -> None:
        self._client = client
        self._send_lock = threading.Lock()

    def poll_state(self) -> ZoomPageState:
        """Inspect the active Zoom Web tab for meeting presence, speaker, and chat.

        Nodes without DOM message IDs (`id` or `data-message-id`) receive best-effort
        per-node `dom-*` IDs; virtualized remounts of such nodes may re-emit them.
        """
        raw = self._client.evaluate(_POLL_STATE_JS)
        if (
            not isinstance(raw, Mapping) or not bool(raw.get("inMeeting", False))
        ) and self._client.refresh_target():
            raw = self._client.evaluate(_POLL_STATE_JS)
        if not isinstance(raw, Mapping):
            return ZoomPageState()
        title = str(raw.get("title", "")).strip().removesuffix(" - Zoom").strip()
        raw_self = " ".join(str(raw.get("selfName", "")).split())
        self_name = _SELF_SUFFIX_RE.sub("", raw_self).strip() if raw_self else ""
        speaker = _SELF_SUFFIX_RE.sub(
            "",
            _TALKING_SUFFIX_RE.sub(
                "", " ".join(str(raw.get("activeSpeaker", "")).split())
            ),
        ).strip()
        messages: list[ZoomChatMessage] = []
        last_sender = ""
        last_self = False
        raw_msgs = raw.get("chatMessages")
        if isinstance(raw_msgs, list):
            for entry in raw_msgs:
                if not isinstance(entry, Mapping):
                    continue
                text = str(entry.get("text", "")).strip()
                msg_id = str(entry.get("id", "")).strip()
                if not text or not msg_id:
                    continue
                raw_sender = str(entry.get("sender", "")).strip()
                if raw_sender:
                    sender, label_self = parse_sender_label(raw_sender)
                    is_self = bool(entry.get("isSelfNode")) or label_self
                    last_sender, last_self = sender, is_self
                elif last_sender:
                    sender = last_sender
                    is_self = bool(entry.get("isSelfNode")) or last_self
                else:
                    sender = "Participant"
                    is_self = bool(entry.get("isSelfNode"))
                messages.append(
                    ZoomChatMessage(
                        id=msg_id,
                        sender=sender,
                        text=text,
                        is_self=is_self,
                    )
                )
        return ZoomPageState(
            url=str(raw.get("url", "")),
            title=title,
            in_meeting=bool(raw.get("inMeeting", False)),
            active_speaker=speaker,
            self_name=self_name,
            chat_messages=tuple(messages),
            chat_input_ready=bool(raw.get("chatInputReady", False)),
        )

    def open_chat(self) -> bool:
        """Click the in-meeting Chat toggle button if the chat panel is closed."""
        with self._send_lock:
            return bool(self._client.evaluate(_OPEN_CHAT_JS))

    def _clear_input_best_effort(self) -> None:
        try:
            self._client.evaluate(_CLEAR_INPUT_JS)
        except CdpError:
            pass

    def send_chat(self, text: str) -> None:
        """Type and submit one in-meeting Zoom Web chat message via CDP."""
        if not text.strip():
            raise ValueError("Zoom Web chat message must be non-empty")
        with self._send_lock:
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
                self._clear_input_best_effort()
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
                self._clear_input_best_effort()
                raise DeliveryUnknown(exc) from exc
            if submit != "empty":
                self._clear_input_best_effort()
                raise DeliveryUnknown(
                    CdpError("Zoom Web chat input did not clear after submit")
                )

    def close(self) -> None:
        """Close the underlying CDP client."""
        self._client.close()
