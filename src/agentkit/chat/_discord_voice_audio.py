"""Discord voice receive: end-to-end decryption, Opus decoding, and segmentation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import av
import davey
from discord.ext import voice_recv
from discord.ext.voice_recv.reader import UDPKeepAlive

from agentkit.chat._voice_segmenter import AudioClip, MultiSpeakerSegmenter

SAMPLE_RATE = 16_000
KEEPALIVE_S = 5
FAILURE_STREAK = 50
_E2EE_MARKER = b"\xfa\xfa"

logger = logging.getLogger("agentkit.chat.discord_voice")


class EncryptedVoiceClient(voice_recv.VoiceRecvClient):
    """Voice receive client that also removes Discord's end-to-end encryption."""

    def create_connection_state(self) -> Any:
        self.e2ee_state: Any = super().create_connection_state()
        return self.e2ee_state

    def listen(self, sink: Any, *, after: Any = None) -> None:
        """Start receiving, with keepalives every few seconds instead of every 5000."""
        UDPKeepAlive.delay = KEEPALIVE_S
        super().listen(sink, after=after)

    def decrypt_opus(self, user_id: int, payload: bytes) -> bytes:
        """Return the plain Opus packet, raising `ValueError` when it cannot be read."""
        state = self.e2ee_state
        if state.dave_protocol_version == 0 and not payload.endswith(_E2EE_MARKER):
            return payload
        if state.dave_session is None:
            raise ValueError("no end-to-end encryption session")
        return state.dave_session.decrypt(user_id, davey.MediaType.audio, payload)


class SpeechDecoder:
    """Turns one speaker's Opus packets into 16 kHz mono PCM16."""

    def __init__(self) -> None:
        self._codec: Any = av.CodecContext.create("opus", "r")
        self._codec.sample_rate = 48_000
        self._codec.layout = "stereo"
        self._resampler = av.AudioResampler(
            format="s16", layout="mono", rate=SAMPLE_RATE
        )

    def decode(self, packet: bytes) -> bytes:
        return b"".join(
            bytes(out.planes[0])[: out.samples * 2]
            for frame in self._codec.decode(av.Packet(packet))
            for out in self._resampler.resample(frame)
        )


def _strip_rtp_padding(packet: Any, payload: bytes) -> bytes:
    """Drop RFC 3550 padding, whose last byte holds the padding length."""
    if payload and getattr(packet, "padding", False):
        return payload[: max(0, len(payload) - payload[-1])]
    return payload


class SpeechSink(voice_recv.AudioSink):
    """Feeds each accepted member's speech to the shared segmenter."""

    def __init__(
        self,
        voice: Any,
        segmenter: MultiSpeakerSegmenter,
        accepts: Callable[[Any], bool],
        on_clips: Callable[[list[AudioClip]], None],
    ) -> None:
        super().__init__()
        self._voice = voice
        self._segmenter = segmenter
        self._accepts = accepts
        self._on_clips = on_clips
        self._decoders: dict[int, SpeechDecoder] = {}
        self._failures: dict[int, int] = {}

    def wants_opus(self) -> bool:
        return True

    def write(self, user: Any, data: Any) -> None:
        if user is None or not self._accepts(user):
            return
        payload = _strip_rtp_padding(data.packet, data.opus)
        if not payload:
            return
        if (pcm := self._decode(user, payload)) and (
            clips := self._segmenter.push_pcm16(
                str(user.id), pcm, sample_rate=SAMPLE_RATE
            )
        ):
            self._on_clips(clips)

    def _decode(self, user: Any, payload: bytes) -> bytes:
        if (decoder := self._decoders.get(user.id)) is None:
            decoder = self._decoders[user.id] = SpeechDecoder()
            self._segmenter.set_speaker_name(
                str(user.id), f"{user.display_name} <@{user.id}>"
            )
        try:
            pcm = decoder.decode(self._voice.decrypt_opus(user.id, payload))
        except (ValueError, av.FFmpegError) as exc:
            count = self._failures[user.id] = self._failures.get(user.id, 0) + 1
            if count == FAILURE_STREAK:
                logger.warning("Cannot read voice of user %s: %s", user.id, exc)
            return b""
        self._failures.pop(user.id, None)
        return pcm

    def cleanup(self) -> None:
        self._decoders.clear()
