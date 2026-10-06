"""Giving Gaia a voice.

Three of them, in order of how much of the internet they need:

* :class:`ElevenLabsTTS` — the real one, the same voice the ElevenLabs agent
  used, asked for as raw 16 kHz PCM so the
  :class:`~gaia.conversation.audio.Player` can push it at PortAudio without
  decoding anything;
* :class:`MacSayTTS` — macOS' built-in ``say``, rendered to a file and played
  the same way, so the installation still talks with no key and no network;
* :class:`NoTTS` — silence, for tests and for watching the loop think.

With ``GAIA_TTS=auto`` (the default) the best available one is picked at build
time, which means a laptop straight out of the box already answers out loud.

Every synthesiser reports the ``audio_format`` its bytes are in, because that is
all the player needs to know what to do with them.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx

from gaia.config import Settings

logger = logging.getLogger(__name__)

ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech"

#: ``pcm_16000`` comes back as bare 16 kHz mono PCM16 — the mic's own format.
OUTPUT_FORMAT = "pcm_16000"

REQUEST_TIMEOUT_S = 30.0

#: Host poked by :meth:`ElevenLabsTTS.warm` so the first real request skips the handshake.
ELEVENLABS_HOST_URL = "https://api.elevenlabs.io/"

WARM_TIMEOUT_S = 3.0

#: How much of the previous sentence is sent along for prosody continuity.
PREVIOUS_TEXT_CHARS = 300

#: How long ``say`` may take to render one reply before we give up on it.
SAY_TIMEOUT_S = 30.0

MISSING_VOICE = (
    "GAIA_TTS=elevenlabs needs GAIA_ELEVENLABS_VOICE_ID. "
    "Set it to the voice you want Gaia to speak with, or use GAIA_TTS=say."
)

MISSING_KEY = "GAIA_TTS=elevenlabs needs GAIA_ELEVENLABS_API_KEY. Set it, or use GAIA_TTS=say."

MISSING_SAY = (
    "GAIA_TTS=say needs the macOS `say` command, which this machine does not have. "
    "Use GAIA_TTS=elevenlabs, or GAIA_TTS=none to run silently."
)


@runtime_checkable
class TTS(Protocol):
    """Text in, audio out."""

    #: What :meth:`synth` returns: ``pcm``, ``aiff``, ``mp3`` or ``none``.
    audio_format: str

    async def synth(self, text: str) -> bytes:
        """Speak ``text``, returning the audio bytes."""

    async def aclose(self) -> None:
        """Release whatever the synthesiser holds open."""


@runtime_checkable
class StreamingTTS(Protocol):
    """A voice that can hand over audio while it is still being rendered."""

    def stream(self, text: str, previous_text: str = "") -> AsyncIterator[bytes]:
        """Speak ``text`` as a stream of audio chunks."""


class TTSStreamError(RuntimeError):
    """The streaming endpoint answered with something other than success."""


class NoTTS:
    """A voice that stays quiet, so the rest of the loop can be exercised."""

    audio_format = "none"

    async def synth(self, text: str) -> bytes:
        """Return nothing at all."""
        return b""

    async def aclose(self) -> None:
        """Nothing to close."""


class MacSayTTS:
    """macOS' ``say``, rendered to a file so the player owns the playback.

    ``say`` could speak straight to the speakers, but then barge-in would mean
    killing *its* process rather than the player's, and the loop would have two
    ways of being interrupted.  Rendering to AIFF and handing the bytes to
    :class:`~gaia.conversation.audio.Player` keeps one path for everything Gaia
    says, and the existing kill-the-subprocess barge-in works unchanged.
    """

    audio_format = "aiff"

    def __init__(self, voice: str = "", command: str | None = None) -> None:
        found = command or shutil.which("say")
        if not found:
            raise ValueError(MISSING_SAY)
        self.command = found
        self.voice = voice

    @classmethod
    def available(cls) -> bool:
        """Whether this machine has a ``say`` command at all."""
        return shutil.which("say") is not None

    async def synth(self, text: str) -> bytes:
        """Render ``text`` to AIFF; anything going wrong means she stays quiet."""
        if not text.strip():
            return b""
        directory = Path(tempfile.mkdtemp(prefix="gaia-say-"))
        path = directory / "say.aiff"
        argv = [self.command]
        if self.voice:
            argv += ["-v", self.voice]
        argv += ["--output-file", str(path), "--", text]
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _out, err = await asyncio.wait_for(process.communicate(), timeout=SAY_TIMEOUT_S)
            if process.returncode != 0:
                logger.warning("say failed (%s): %s", process.returncode, err.decode().strip())
                return b""
            return path.read_bytes()
        except Exception:
            logger.exception("`say` could not speak a line")
            return b""
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    async def aclose(self) -> None:
        """Nothing to close."""


class ElevenLabsTTS:
    """One POST per reply, answered with raw PCM ready to play.

    The voice settings — stability, similarity and speed — are the ones the
    ElevenLabs agent was tuned with, so she sounds the same whether she is
    driven from their platform or from this process.
    """

    audio_format = "pcm"

    def __init__(
        self,
        api_key: str,
        voice_id: str,
        model_id: str = "eleven_turbo_v2_5",
        stability: float = 0.55,
        similarity_boost: float = 0.8,
        speed: float = 0.89,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise ValueError(MISSING_KEY)
        if not voice_id:
            raise ValueError(MISSING_VOICE)
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.stability = stability
        self.similarity_boost = similarity_boost
        self.speed = speed
        self._client = client
        self._owns_client = client is None

    @property
    def client(self) -> httpx.AsyncClient:
        """The HTTP client, created on first use unless one was handed in."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=REQUEST_TIMEOUT_S,
                limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=120.0),
            )
        return self._client

    async def synth(self, text: str) -> bytes:
        """Synthesise ``text``; a failed request means she stays silent this turn."""
        if not text.strip():
            return b""
        try:
            response = await self.client.post(
                f"{ELEVENLABS_TTS_URL}/{self.voice_id}",
                params={"output_format": OUTPUT_FORMAT},
                headers={"xi-api-key": self.api_key, "Accept": "audio/*"},
                json={
                    "text": text,
                    "model_id": self.model_id,
                    "voice_settings": {
                        "stability": self.stability,
                        "similarity_boost": self.similarity_boost,
                        "speed": self.speed,
                    },
                },
                timeout=REQUEST_TIMEOUT_S,
            )
            response.raise_for_status()
        except Exception:
            logger.exception("ElevenLabs could not speak a line")
            return b""
        return response.content

    async def stream(self, text: str, previous_text: str = "") -> AsyncIterator[bytes]:
        """Synthesise ``text`` and yield raw PCM chunks as they arrive.

        Errors are not swallowed here; the caller decides how to fall back.

        Raises:
            TTSStreamError: when the endpoint answers with a non-2xx status.
        """
        if not text.strip():
            return
        body: dict[str, object] = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": self.stability,
                "similarity_boost": self.similarity_boost,
                "speed": self.speed,
            },
        }
        if previous_text:
            body["previous_text"] = previous_text[-PREVIOUS_TEXT_CHARS:]
        async with self.client.stream(
            "POST",
            f"{ELEVENLABS_TTS_URL}/{self.voice_id}/stream",
            params={"output_format": OUTPUT_FORMAT},
            headers={"xi-api-key": self.api_key, "Accept": "audio/*"},
            json=body,
            timeout=REQUEST_TIMEOUT_S,
        ) as response:
            if not response.is_success:
                await response.aread()
                raise TTSStreamError(f"status {response.status_code}")
            async for chunk in response.aiter_bytes():
                if chunk:
                    yield chunk

    async def warm(self) -> None:
        """Open a connection to ElevenLabs ahead of time; never raises."""
        try:
            await self.client.head(ELEVENLABS_HOST_URL, timeout=WARM_TIMEOUT_S)
        except Exception:
            logger.debug("ElevenLabs warm-up failed", exc_info=True)

    async def aclose(self) -> None:
        """Close the client, but only if this synthesiser opened it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None


def build_tts(settings: Settings, client: httpx.AsyncClient | None = None) -> TTS:
    """Return the voice ``settings.tts`` asks for, or the best one available.

    Raises:
        ValueError: for an unknown provider, or a named one that cannot run.
    """
    kind = (settings.tts or "auto").strip().lower()
    if kind == "auto":
        kind, reason = _auto_tts(settings)
    else:
        reason = "configured"
    if kind == "none":
        logger.info("TTS: silent (%s)", reason)
        return NoTTS()
    if kind == "say":
        voice = MacSayTTS(settings.say_voice)
        logger.info("TTS: macOS say, voice %s (%s)", settings.say_voice or "default", reason)
        return voice
    if kind == "elevenlabs":
        logger.info("TTS: ElevenLabs voice %s (%s)", settings.elevenlabs_voice_id, reason)
        return ElevenLabsTTS(
            settings.elevenlabs_api_key,
            settings.elevenlabs_voice_id,
            model_id=settings.elevenlabs_tts_model,
            stability=settings.elevenlabs_stability,
            similarity_boost=settings.elevenlabs_similarity,
            speed=settings.elevenlabs_speed,
            client=client,
        )
    raise ValueError(
        f"Unknown GAIA_TTS={settings.tts!r}; use 'auto', 'elevenlabs', 'say' or 'none'."
    )


def _auto_tts(settings: Settings) -> tuple[str, str]:
    """Pick a voice, and say why, when nobody named one."""
    if settings.elevenlabs_api_key and settings.elevenlabs_voice_id:
        return "elevenlabs", "auto"
    why = "no ElevenLabs key" if not settings.elevenlabs_api_key else "no ElevenLabs voice id"
    if MacSayTTS.available():
        return "say", why
    return "none", f"{why} and no `say` command"


__all__ = [
    "ELEVENLABS_HOST_URL",
    "ELEVENLABS_TTS_URL",
    "MISSING_KEY",
    "MISSING_SAY",
    "MISSING_VOICE",
    "OUTPUT_FORMAT",
    "TTS",
    "ElevenLabsTTS",
    "MacSayTTS",
    "NoTTS",
    "StreamingTTS",
    "TTSStreamError",
    "build_tts",
]
