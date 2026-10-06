"""Gaia's one mouth: the shared speaking resource.

A :class:`Speaker` owns the text-to-speech voice and the audio player and is the
only place where playback tasks are born.  The conversation and the reflection
both speak through it, so two voices can never overlap: every new speech stops
the old one first, and :meth:`Speaker.interject` simply declines while anyone is
speaking or being listened to.

Two ways of speaking a stream of sentences:

* **Path A** — a voice with ``stream()`` producing raw PCM and a player with
  ``play_stream()``: every sentence is streamed straight into one output stream,
  with ``previous_text`` carrying the prosody over from what was already said.
* **Path B** — everything else (``say``, NoTTS, fakes): each sentence is
  synthesised whole and played before the next one.

The background task never raises; errors are logged.  Only cancellation passes.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from gaia.conversation.tts import PREVIOUS_TEXT_CHARS

logger = logging.getLogger(__name__)

CONVERSATION = "conversation"
REFLECTION = "reflection"

# After this many sentences in a row without any audio, the rest stays silent.
MAX_SILENT_SENTENCES = 2


class Speaker:
    """Speak whole texts or sentence streams, one at a time, interruptibly."""

    def __init__(
        self,
        tts: Any,
        player: Any,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tts = tts
        self.player = player
        self.guard: Callable[[], bool] | None = None
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self._owner: str | None = None
        #: Playback tasks cut short by :meth:`stop`, whether or not they ended cancelled.
        self._stopped: weakref.WeakSet[asyncio.Task[None]] = weakref.WeakSet()

    @property
    def busy(self) -> bool:
        """True while a playback task is alive."""
        return self._task is not None and not self._task.done()

    @property
    def owner(self) -> str | None:
        """Who is speaking right now, or ``None`` when quiet."""
        return self._owner if self.busy else None

    async def speak(self, text: str, *, owner: str = CONVERSATION) -> asyncio.Task[None] | None:
        """Synthesise ``text`` whole and start playing it; ``None`` when there is no audio."""
        await self.stop()
        audio = await self.tts.synth(text)
        if not audio:
            if self.tts.audio_format == "none":
                print(f"gaia> {text}")
            return None
        while self.busy:  # something started while we were synthesising
            await self.stop()
        fmt = self.tts.audio_format
        return self._launch(lambda: self.player.play(audio, fmt), owner, started_at=self._clock())

    async def speak_stream(
        self,
        sentences: AsyncIterator[str],
        *,
        owner: str = CONVERSATION,
        on_first_audio: Callable[[], None] | None = None,
    ) -> asyncio.Task[None]:
        """Stop whatever is playing, then speak ``sentences`` in the background."""
        await self.stop()
        while self.busy:
            await self.stop()
        return self._start_stream(sentences, owner, on_first_audio)

    async def interject(self, text: str, *, owner: str = REFLECTION) -> asyncio.Task[None] | None:
        """Speak ``text`` unless someone is speaking or being listened to.

        The check and the start of the task happen without an ``await`` in
        between, so nothing can slip in after the check.
        """
        if self.busy:
            return None
        guard = self.guard
        if guard is not None:
            try:
                if guard():
                    return None
            except Exception:
                logger.exception("Speaker guard failed, declining to interject")
                return None
        return self._start_stream(_one(text), owner, None)

    async def stop(self) -> None:
        """Cut the current speech short and wait until its task has ended.

        Without a live speech this is a no-op: the player is only stopped when
        something of ours is actually playing.
        """
        task = self._task
        if task is None or task.done():
            return
        self._stopped.add(task)
        try:
            await self.player.stop()
        except Exception:
            logger.exception("Player failed to stop")
        if not task.done():
            task.cancel()
            await asyncio.wait({task})

    def was_stopped(self, task: asyncio.Task[Any] | None) -> bool:
        """Whether ``task`` was cut short by :meth:`stop` rather than ending on its own.

        A stopped player often lets its task finish normally instead of
        cancelled, so ``task.cancelled()`` alone misses most interruptions.
        """
        return task is not None and task in self._stopped

    async def aclose(self) -> None:
        """Stop speaking and close the voice."""
        await self.stop()
        try:
            await self.tts.aclose()
        except Exception:
            logger.exception("TTS failed to close")

    # -- internals ------------------------------------------------------------

    def _start_stream(
        self,
        sentences: AsyncIterator[str],
        owner: str,
        on_first_audio: Callable[[], None] | None,
    ) -> asyncio.Task[None]:
        return self._launch(
            lambda: self._speak_sentences(sentences, on_first_audio), owner, started_at=None
        )

    def _launch(
        self,
        body: Callable[[], Awaitable[None]],
        owner: str,
        *,
        started_at: float | None,
    ) -> asyncio.Task[None]:
        """Create the one playback task.  Synchronous: no ``await`` in here."""
        self._owner = owner
        self.started_at = started_at
        task = asyncio.create_task(self._run(body), name="gaia-speaker")
        self._task = task
        return task

    async def _run(self, body: Callable[[], Awaitable[None]]) -> None:
        try:
            await body()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Speaking failed")
        finally:
            if self._task is asyncio.current_task():
                self._owner = None
            self.ended_at = self._clock()

    def _first_audio_hook(self, callback: Callable[[], None] | None) -> Callable[[], None]:
        fired = False

        def hook() -> None:
            nonlocal fired
            if fired:
                return
            fired = True
            self.started_at = self._clock()
            if callback is not None:
                try:
                    callback()
                except Exception:
                    logger.exception("on_first_audio callback failed")

        return hook

    def _streams_pcm(self) -> bool:
        return (
            callable(getattr(self.tts, "stream", None))
            and self.tts.audio_format == "pcm"
            and hasattr(self.player, "play_stream")
        )

    async def _speak_sentences(
        self,
        sentences: AsyncIterator[str],
        on_first_audio: Callable[[], None] | None,
    ) -> None:
        hook = self._first_audio_hook(on_first_audio)
        try:
            if self._streams_pcm():
                await self.player.play_stream(self._pcm(sentences), on_first_audio=hook)
                return
            fmt = self.tts.audio_format
            async for sentence in sentences:
                if not sentence.strip():
                    continue
                audio = await self.tts.synth(sentence)
                if audio:
                    hook()
                    await self.player.play(audio, fmt)
                elif fmt == "none":
                    print(f"gaia> {sentence}")
        finally:
            await _aclose(sentences)

    async def _pcm(self, sentences: AsyncIterator[str]) -> AsyncIterator[bytes]:
        """Stream every sentence as PCM; fall back to ``synth`` once per failed sentence."""
        spoken = ""
        silent = 0
        try:
            async for sentence in sentences:
                if not sentence.strip():
                    continue
                got_audio = False
                stream = self.tts.stream(sentence, previous_text=spoken[-PREVIOUS_TEXT_CHARS:])
                try:
                    async for chunk in stream:
                        if chunk:
                            got_audio = True
                            yield chunk
                except Exception:
                    if got_audio:
                        logger.warning("TTS stream broke off mid-sentence", exc_info=True)
                    else:
                        logger.warning("TTS stream failed, falling back to synth", exc_info=True)
                        audio = b""
                        try:
                            audio = await self.tts.synth(sentence)
                        except Exception:
                            logger.exception("TTS synth fallback failed")
                        if audio:
                            got_audio = True
                            yield audio
                finally:
                    await _aclose(stream)
                if got_audio:
                    spoken = f"{spoken} {sentence}".strip()
                    silent = 0
                    continue
                silent += 1
                if silent >= MAX_SILENT_SENTENCES:
                    logger.warning(
                        "%d sentences in a row without audio, the rest stays silent", silent
                    )
                    async for _ in sentences:
                        pass
                    return
        finally:
            await _aclose(sentences)


async def _one(text: str) -> AsyncIterator[str]:
    """A sentence source holding exactly ``text``."""
    yield text


async def _aclose(source: Any) -> None:
    """Close an async generator if it can be closed; never raises."""
    aclose = getattr(source, "aclose", None)
    if aclose is None:
        return
    with contextlib.suppress(Exception):
        await aclose()


__all__ = ["CONVERSATION", "MAX_SILENT_SENTENCES", "REFLECTION", "Speaker"]
