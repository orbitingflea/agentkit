"""Zoom Web DOM inspection, chat typing over CDP, and meeting text helpers."""

from __future__ import annotations

import hashlib
import re
import threading
import time
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass

from agentkit.chat._zoom_web_cdp import CdpClient, CdpError

__all__ = [
    "DEFAULT_MAX_CHAT_CHARS",
    "ZoomChatMessage",
    "ZoomPageState",
    "ZoomWebDom",
    "derive_meeting_key",
    "normalize_speaker_id",
    "parse_sender_label",
    "split_chat_text",
]

DEFAULT_MAX_CHAT_CHARS = 1000
_SELF_MARKERS = frozenset({"me", "you"})
_SENDER_TO_RE = re.compile(r"\s+to\s+.+$", re.IGNORECASE)
_SELF_SUFFIX_RE = re.compile(r"\s*\((?:me|you|host,\s*me)\)\s*$", re.IGNORECASE)
_TALKING_SUFFIX_RE = re.compile(r"\s+is\s+talking\.?$", re.IGNORECASE)
_MEETING_ID_RE = re.compile(r"/(?:j|s|w|wc(?:/join)?)/(\d{9,13})\b")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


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


def derive_meeting_key(url: str) -> str:
    """Derive a stable thread key from a Zoom meeting URL."""
    cleaned = url.strip()
    if not cleaned:
        return "zoom-meeting"
    parsed = urllib.parse.urlsplit(cleaned)
    match = _MEETING_ID_RE.search(parsed.path)
    if match:
        return f"zoom-{match.group(1)}"
    digest = hashlib.sha256(cleaned.encode()).hexdigest()[:10]
    return f"zoom-{digest}"


def normalize_speaker_id(name: str) -> str:
    """Map a participant display name to a stable per-speaker segmenter ID."""
    cleaned = " ".join(name.split())
    if not cleaned:
        return "meeting"
    slug = _SLUG_RE.sub("-", cleaned.lower()).strip("-")
    if slug:
        return slug[:48]
    digest = hashlib.sha256(cleaned.lower().encode()).hexdigest()[:10]
    return f"spk-{digest}"


def parse_sender_label(raw: str) -> tuple[str, bool]:
    """Normalize a Zoom chat sender label and report whether it marks the local user."""
    cleaned = " ".join(raw.split())
    if not cleaned:
        return "Participant", False
    base = _SENDER_TO_RE.sub("", cleaned).strip()
    is_self = bool(_SELF_SUFFIX_RE.search(base))
    base = _SELF_SUFFIX_RE.sub("", base).strip()
    if base.lower() in _SELF_MARKERS:
        return base, True
    return base or "Participant", is_self


def split_chat_text(text: str, max_chars: int = DEFAULT_MAX_CHAT_CHARS) -> list[str]:
    """Split `text` into Zoom chat chunks up to `max_chars` characters each."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]
    chunks: list[str] = []
    remaining = stripped
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break
        window = remaining[:max_chars]
        split_at = -1
        skip = 0
        for sep in ("\n\n", "\n", " "):
            idx = window.rfind(sep)
            if idx > 0:
                split_at = idx
                skip = len(sep)
                break
        if split_at <= 0:
            split_at = max_chars
            skip = 0
        part = remaining[:split_at].rstrip()
        if part:
            chunks.append(part)
        remaining = remaining[split_at + skip :].lstrip()
    return chunks


def _clean_speaker_label(raw: str) -> str:
    cleaned = " ".join(raw.split())
    cleaned = _TALKING_SUFFIX_RE.sub("", cleaned).strip()
    return _SELF_SUFFIX_RE.sub("", cleaned).strip()


_POLL_STATE_JS = r"""(() => {
  const docs = [document];
  for (const frame of document.querySelectorAll('iframe')) {
    try {
      if (frame.contentDocument && !docs.includes(frame.contentDocument)) {
        docs.push(frame.contentDocument);
      }
    } catch (_e) {}
  }
  const visible = (el) => {
    if (!el) return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const qFirst = (selectors) => {
    for (const d of docs) {
      for (const sel of selectors) {
        const el = d.querySelector(sel);
        if (el) return el;
      }
    }
    return null;
  };
  const qText = (selectors) => {
    for (const d of docs) {
      for (const sel of selectors) {
        for (const el of d.querySelectorAll(sel)) {
          const text = (el.textContent || el.getAttribute('aria-label') || '').trim();
          if (text) return text;
        }
      }
    }
    return '';
  };

  const speaker = qText([
    '[class*="active-speaker"] [class*="avatar-footer"] span',
    '[class*="active-speaker"] [class*="avatar-name"]',
    '[class*="speaker-active-container"] [class*="avatar-footer"] span',
    '[class*="speaker-active-container"] [class*="name"]',
    '[class*="single-"][class*="-container__video-frame"] [class*="avatar-footer"] span',
    '[class*="speaking"] [class*="avatar-footer"] span',
    '[class*="video-avatar__avatar--active"] [class*="avatar-name"]',
    '[aria-label*="is talking" i]',
  ]);

  let selfName = '';
  for (const d of docs) {
    for (const el of d.querySelectorAll('[class*="avatar-footer"] span, [class*="participants-item__display-name"]')) {
      const t = (el.textContent || '').trim();
      if (/\((me|you|host,\s*me)\)$/i.test(t)) {
        selfName = t;
        break;
      }
    }
    if (selfName) break;
  }

  const chatInput = qFirst([
    'textarea[placeholder*="message" i]',
    'textarea[aria-label*="chat" i]',
    '[class*="chat-box__chat-textarea"]',
    '[class*="chat-rtf-box__editor"][contenteditable="true"]',
    '[contenteditable="true"][aria-label*="chat" i]',
    '#chat-input',
  ]);
  const chatInputReady = visible(chatInput);

  const meetingMarker = qFirst([
    'button[aria-label*="leave" i]',
    'button[class*="footer__leave-btn"]',
    'button[aria-label*="mute" i]',
    '[class*="footer-button-base"]',
    '[class*="speaker-active-container"]',
    '[class*="single-"][class*="-container__video-frame"]',
    '[class*="video-avatar__avatar"]',
    '[aria-label*="Chat Message" i]',
    '#chat-list',
  ]);
  const inMeeting = Boolean(meetingMarker || chatInputReady || speaker);

  const messages = [];
  const seenNodes = new Set();
  for (const d of docs) {
    const containers = d.querySelectorAll(
      '[aria-label*="Chat Message" i], #chat-list, [class*="chat-virtualized-list"], [class*="chat-container"]'
    );
    const roots = containers.length ? containers : [d];
    for (const root of roots) {
      const items = root.querySelectorAll(
        '[id^="chat-message-"], [class*="new-chat-message__container"], [class*="chat-item__chat-info"], [data-message-id]'
      );
      for (const item of items) {
        if (seenNodes.has(item)) continue;
        seenNodes.add(item);
        const senderEl = item.querySelector(
          '[class*="chat-message-text__user-name"], [class*="chat-item__sender"], [class*="sender"], [class*="user-name"]'
        );
        const textEl = item.querySelector(
          '[class*="new-chat-message__text-box"], [class*="chat-message__text-content"], [class*="chat-item__chat-info-msg"], [class*="chat-message-text"]:not([class*="user-name"])'
        );
        const sender = senderEl ? (senderEl.textContent || '').trim() : '';
        const text = textEl ? (textEl.textContent || '').trim() : '';
        if (!text) continue;
        const rawId = item.getAttribute('id') || item.getAttribute('data-message-id') || item.getAttribute('data-id') || '';
        const cls = String(item.className || '').toLowerCase();
        const isSelfNode = cls.includes('self') || cls.includes('sender-me');
        messages.push({ id: rawId, sender, text, isSelfNode });
      }
    }
  }

  const topicEl = qFirst(['[class*="meeting-info"] [class*="topic"]']);
  const title = (topicEl ? topicEl.textContent : document.title) || '';
  return {
    url: window.location.href || '',
    title: title.trim(),
    inMeeting,
    activeSpeaker: speaker,
    selfName,
    chatInputReady,
    chatMessages: messages,
  };
})()"""

_FOCUS_CHAT_INPUT_JS = r"""(() => {
  const docs = [document];
  for (const frame of document.querySelectorAll('iframe')) {
    try {
      if (frame.contentDocument && !docs.includes(frame.contentDocument)) {
        docs.push(frame.contentDocument);
      }
    } catch (_e) {}
  }
  const selectors = [
    'textarea[placeholder*="message" i]',
    'textarea[aria-label*="chat" i]',
    '[class*="chat-box__chat-textarea"]',
    '[class*="chat-rtf-box__editor"][contenteditable="true"]',
    '[contenteditable="true"][aria-label*="chat" i]',
    '#chat-input',
  ];
  for (const d of docs) {
    for (const sel of selectors) {
      const el = d.querySelector(sel);
      if (!el) continue;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) continue;
      el.focus();
      if ('value' in el) {
        el.value = '';
      } else if (el.isContentEditable) {
        el.textContent = '';
      }
      return true;
    }
  }
  return false;
})()"""

_OPEN_IN_MEETING_CHAT_JS = r"""(() => {
  const docs = [document];
  for (const frame of document.querySelectorAll('iframe')) {
    try {
      if (frame.contentDocument && !docs.includes(frame.contentDocument)) {
        docs.push(frame.contentDocument);
      }
    } catch (_e) {}
  }
  const inMeetingSelectors = [
    'button[aria-label*="leave" i]',
    'button[class*="footer__leave-btn"]',
    '[class*="footer-button-base"]',
  ];
  let inMeeting = false;
  for (const d of docs) {
    if (inMeetingSelectors.some((s) => d.querySelector(s))) {
      inMeeting = true;
      break;
    }
  }
  if (!inMeeting) return false;
  const chatBtnSelectors = [
    'button[aria-label*="open the chat panel" i]',
    'button[aria-label*="chat" i][class*="footer"]',
    '[class*="footer-button"] button[aria-label*="chat" i]',
  ];
  for (const d of docs) {
    for (const sel of chatBtnSelectors) {
      const btn = d.querySelector(sel);
      if (!btn) continue;
      const rect = btn.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        btn.click();
        return true;
      }
    }
  }
  return false;
})()"""

_SUBMIT_IF_PENDING_JS = r"""(() => {
  const docs = [document];
  for (const frame of document.querySelectorAll('iframe')) {
    try {
      if (frame.contentDocument && !docs.includes(frame.contentDocument)) {
        docs.push(frame.contentDocument);
      }
    } catch (_e) {}
  }
  const inputSelectors = [
    'textarea[placeholder*="message" i]',
    'textarea[aria-label*="chat" i]',
    '[class*="chat-box__chat-textarea"]',
    '[class*="chat-rtf-box__editor"][contenteditable="true"]',
    '[contenteditable="true"][aria-label*="chat" i]',
    '#chat-input',
  ];
  for (const d of docs) {
    for (const sel of inputSelectors) {
      const el = d.querySelector(sel);
      if (!el) continue;
      const current = ('value' in el ? el.value : el.textContent) || '';
      if (!current.trim()) return true;
      const sendBtn = d.querySelector(
        'button[class*="chat-box__send-btn"], button[aria-label="Send" i], button[aria-label*="send message" i]'
      );
      if (sendBtn && !sendBtn.disabled) {
        sendBtn.click();
        return true;
      }
      return false;
    }
  }
  return false;
})()"""


class ZoomWebDom:
    """Read meeting state/chat and send in-meeting Zoom Web chat via `CdpClient`."""

    def __init__(self, client: CdpClient) -> None:
        self._client = client
        self._send_lock = threading.Lock()

    def poll_state(self) -> ZoomPageState:
        """Inspect the active Zoom Web page for meeting state, speaker, and chat."""
        raw = self._client.evaluate(_POLL_STATE_JS)
        if not isinstance(raw, Mapping):
            return ZoomPageState()
        raw_title = str(raw.get("title", "")).strip()
        if raw_title.endswith(" - Zoom"):
            raw_title = raw_title[: -len(" - Zoom")].strip()
        self_name, _ = (
            parse_sender_label(str(raw.get("selfName", "")))
            if raw.get("selfName")
            else ("", False)
        )
        messages: list[ZoomChatMessage] = []
        raw_msgs = raw.get("chatMessages")
        if isinstance(raw_msgs, list):
            for idx, entry in enumerate(raw_msgs):
                if not isinstance(entry, Mapping):
                    continue
                text = str(entry.get("text", "")).strip()
                if not text:
                    continue
                sender, label_self = parse_sender_label(str(entry.get("sender", "")))
                is_self = bool(entry.get("isSelfNode")) or label_self
                msg_id = str(entry.get("id", "")).strip()
                if not msg_id:
                    digest = hashlib.sha256(
                        f"{idx}\0{sender}\0{text}".encode()
                    ).hexdigest()[:16]
                    msg_id = f"dom-{idx}-{digest}"
                messages.append(
                    ZoomChatMessage(
                        id=msg_id, sender=sender, text=text, is_self=is_self
                    )
                )
        return ZoomPageState(
            url=str(raw.get("url", "")),
            title=raw_title,
            in_meeting=bool(raw.get("inMeeting", False)),
            active_speaker=_clean_speaker_label(str(raw.get("activeSpeaker", ""))),
            self_name=self_name,
            chat_messages=tuple(messages),
            chat_input_ready=bool(raw.get("chatInputReady", False)),
        )

    def send_chat(self, text: str) -> None:
        """Type and submit one in-meeting Zoom Web chat message via CDP."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Zoom Web chat message must be non-empty")
        with self._send_lock:
            focused = bool(self._client.evaluate(_FOCUS_CHAT_INPUT_JS))
            if not focused and bool(self._client.evaluate(_OPEN_IN_MEETING_CHAT_JS)):
                time.sleep(0.3)
                focused = bool(self._client.evaluate(_FOCUS_CHAT_INPUT_JS))
            if not focused:
                raise CdpError(
                    "Zoom Web chat input is not open; join the meeting and open Chat in Chrome"
                )
            lines = text.splitlines()
            for idx, line in enumerate(lines):
                if line:
                    self._client.insert_text(line)
                if idx + 1 < len(lines):
                    self._client.dispatch_enter(shift=True)
            self._client.dispatch_enter(shift=False)
            self._client.evaluate(_SUBMIT_IF_PENDING_JS)

    def close(self) -> None:
        """Close the underlying CDP client."""
        self._client.close()
