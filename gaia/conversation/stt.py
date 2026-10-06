"""Turning what was said into words.

Two transcribers, one interface.  :class:`ElevenLabsSTT` sends each finished
utterance to Scribe, which is what the installation runs on; :class:`WhisperSTT`
runs `faster-whisper` on the machine itself, which is what it falls back to when
the venue's wifi does what venue wifi does.

Both are *batch*: the segmenter has already decided where the sentence ended,
so there is nothing to stream.  A whole utterance is a second or two of audio —
small enough to post, short enough that the round trip is not felt.

Both hand back a :class:`Transcript` rather than a bare string, because the
words alone do not say whether they were heard or invented: a room with music
in it produces confident-looking nonsense, and the voice loop needs the
provider's own doubt to throw that away.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from gaia.config import Settings
from gaia.conversation.audio import SAMPLE_RATE, wav_bytes

logger = logging.getLogger(__name__)

ELEVENLABS_STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"

#: Scribe's batch model: class default; production uses settings.scribe_model.
SCRIBE_MODEL = "scribe_v1"

REQUEST_TIMEOUT_S = 30.0
WARM_TIMEOUT_S = 3.0
WARM_URL = "https://api.elevenlabs.io/"
RAW_PCM_FORMAT = "pcm_s16le_16"

MISSING_FASTER_WHISPER = (
    "faster-whisper is not installed. Install it with `uv sync --extra stt`, "
    "or set GAIA_STT=elevenlabs to transcribe in the cloud instead."
)

MISSING_ELEVENLABS_KEY = (
    "GAIA_STT=elevenlabs needs GAIA_ELEVENLABS_API_KEY. "
    "Set it, or use GAIA_STT=whisper to transcribe locally."
)


@dataclass(frozen=True, slots=True)
class Transcript:
    """What was heard, and how sure the transcriber is of it.

    ``confidence`` is 0..1 where the provider offers something to derive it
    from, and ``None`` where it does not — which the caller must read as "no
    opinion", not as "no confidence".
    """

    text: str = ""
    confidence: float | None = None


@runtime_checkable
class STT(Protocol):
    """Speech in, words out — with the provider's doubt attached."""

    async def transcribe(self, pcm16_16k: bytes) -> Transcript:
        """Transcribe one utterance of 16 kHz mono 16-bit PCM."""

    async def aclose(self) -> None:
        """Release whatever the transcriber holds open."""


def _clamp01(value: float) -> float:
    """Keep a derived confidence inside 0..1."""
    return max(0.0, min(1.0, value))


class WhisperSTT:
    """`faster-whisper`, loaded once on first use and run off the event loop.

    Loading a model takes seconds and transcribing takes CPU, so both happen in
    a worker thread; the loop stays free to keep reading the microphone.
    """

    #: Local transcription is not worth running speculatively on a CPU.
    speculative_ok = False

    def __init__(
        self,
        model_name: str = "base",
        device: str = "auto",
        compute_type: str = "int8",
        language: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model: Any = None
        self._lock = asyncio.Lock()

    async def transcribe(self, pcm16_16k: bytes) -> Transcript:
        """Transcribe an utterance; an unusable model yields empty words."""
        if not pcm16_16k:
            return Transcript()
        model = await self._load()
        return await asyncio.to_thread(self._run, model, pcm16_16k)

    async def aclose(self) -> None:
        """Drop the model so its memory can go back."""
        self._model = None

    async def _load(self) -> Any:
        """Load the model once, without two utterances racing to do it."""
        async with self._lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._build)
            return self._model

    def _build(self) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(MISSING_FASTER_WHISPER) from exc
        logger.info("Loading faster-whisper %r (%s)", self.model_name, self.compute_type)
        return WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)

    def _run(self, model: Any, pcm: bytes) -> Transcript:
        """Blocking transcription of raw PCM, normalised to float32 in [-1, 1]."""
        import numpy

        samples = numpy.frombuffer(pcm, dtype=numpy.int16).astype(numpy.float32) / 32768.0
        segments, _info = model.transcribe(
            samples,
            language=self.language,
            beam_size=1,
            vad_filter=False,
        )
        found = list(segments)
        text = " ".join(str(segment.text).strip() for segment in found).strip()
        return Transcript(text=text, confidence=_whisper_confidence(found))


class ElevenLabsSTT:
    """ElevenLabs Scribe, one POST per utterance.

    The audio goes up as a WAV file because that is the shape the multipart
    endpoint expects; the header costs 44 bytes on top of PCM we already have.
    With ``raw_pcm`` (16 kHz only) the PCM goes up as it is, which Scribe
    transcribes with lower latency.
    """

    #: Cloud transcription may run on a speculative segment in the background.
    speculative_ok = True

    def __init__(
        self,
        api_key: str,
        model_id: str = SCRIBE_MODEL,
        client: httpx.AsyncClient | None = None,
        sample_rate: int = SAMPLE_RATE,
        raw_pcm: bool = False,
        tag_audio_events: bool | None = None,
    ) -> None:
        if not api_key:
            raise ValueError(MISSING_ELEVENLABS_KEY)
        self.api_key = api_key
        self.model_id = model_id
        self.sample_rate = sample_rate
        self.raw_pcm = raw_pcm
        self.tag_audio_events = tag_audio_events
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

    async def warm(self) -> None:
        """Open a connection ahead of the utterance; never raises."""
        try:
            await self.client.head(WARM_URL, timeout=WARM_TIMEOUT_S)
        except Exception:
            logger.debug("Scribe warm-up failed", exc_info=True)

    async def transcribe(self, pcm16_16k: bytes) -> Transcript:
        """Post one utterance to Scribe; a failed request is heard as silence."""
        if not pcm16_16k:
            return Transcript()
        data: dict[str, str] = {"model_id": self.model_id}
        if self.raw_pcm and self.sample_rate == 16000:
            data["file_format"] = RAW_PCM_FORMAT
            upload = ("utterance.pcm", pcm16_16k, "application/octet-stream")
        else:
            upload = ("utterance.wav", wav_bytes(pcm16_16k, self.sample_rate), "audio/wav")
        if self.tag_audio_events is not None:
            data["tag_audio_events"] = "true" if self.tag_audio_events else "false"
        try:
            response = await self.client.post(
                ELEVENLABS_STT_URL,
                headers={"xi-api-key": self.api_key},
                data=data,
                files={"file": upload},
                timeout=REQUEST_TIMEOUT_S,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception:
            logger.exception("Scribe could not transcribe an utterance")
            return Transcript()
        if not isinstance(payload, dict):  # pragma: no cover - defensive
            return Transcript()
        return Transcript(
            text=str(payload.get("text") or "").strip(),
            confidence=_scribe_confidence(payload),
        )

    async def aclose(self) -> None:
        """Close the client, but only if this transcriber opened it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None


def build_stt(settings: Settings, client: httpx.AsyncClient | None = None) -> STT:
    """Return the transcriber ``settings.stt`` asks for, or the best one available.

    ``auto`` — the default — prefers Scribe when there is a key to reach it
    with, and otherwise transcribes on this machine, so an installation with no
    network still hears.

    Raises:
        ValueError: for an unknown provider, or ElevenLabs without a key.
    """
    kind = (settings.stt or "auto").strip().lower()
    if kind == "auto":
        kind = "elevenlabs" if settings.elevenlabs_api_key else "whisper"
        reason = "auto" if kind == "elevenlabs" else "no ElevenLabs key"
    else:
        reason = "configured"
    if kind == "whisper":
        logger.info("STT: local faster-whisper %r (%s)", settings.whisper_model, reason)
        return WhisperSTT(settings.whisper_model)
    if kind == "elevenlabs":
        logger.info("STT: ElevenLabs Scribe (%s)", reason)
        return ElevenLabsSTT(
            settings.elevenlabs_api_key,
            model_id=settings.scribe_model,
            client=client,
            raw_pcm=settings.stt_raw_pcm,
            tag_audio_events=False,
        )
    raise ValueError(f"Unknown GAIA_STT={settings.stt!r}; use 'auto', 'whisper' or 'elevenlabs'.")


def _whisper_confidence(segments: list[Any]) -> float | None:
    """Turn faster-whisper's per-segment scores into one 0..1 number.

    ``avg_logprob`` is the mean log probability of the tokens in a segment, so
    ``exp`` of it is roughly how likely the model thought its own words were;
    ``no_speech_prob`` is how much of the segment it suspects was not speech at
    all.  Multiplying the two punishes exactly the case we are trying to catch:
    plausible-looking words invented over music.
    """
    scores: list[float] = []
    for segment in segments:
        logprob = getattr(segment, "avg_logprob", None)
        no_speech = getattr(segment, "no_speech_prob", None)
        if logprob is None and no_speech is None:
            continue
        likelihood = 1.0 if logprob is None else math.exp(min(0.0, float(logprob)))
        voiced = 1.0 if no_speech is None else 1.0 - _clamp01(float(no_speech))
        scores.append(_clamp01(likelihood * voiced))
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def _scribe_confidence(payload: dict[str, Any]) -> float | None:
    """Read Scribe's ``language_probability``, the only score it sends back."""
    raw = payload.get("language_probability")
    if raw is None:
        return None
    try:
        return round(_clamp01(float(raw)), 4)
    except (TypeError, ValueError):
        return None


__all__ = [
    "ELEVENLABS_STT_URL",
    "MISSING_ELEVENLABS_KEY",
    "MISSING_FASTER_WHISPER",
    "SCRIBE_MODEL",
    "STT",
    "ElevenLabsSTT",
    "Transcript",
    "WhisperSTT",
    "build_stt",
]
