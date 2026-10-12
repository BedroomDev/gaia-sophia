"""Assembling the installation, once, for whoever needs it.

``create_app`` used to build the registry, devices, bus, orchestrator,
knowledge base and heartbeat itself.  The text REPL (``gaia-talk``) needs the
very same objects without an HTTP server, so the assembly lives here and both
entry points call :func:`build_runtime`.

A :class:`Runtime` also knows how to start and stop itself — that is exactly
what the FastAPI lifespan does.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any

from gaia.config import Settings
from gaia.devices.manager import DeviceManager
from gaia.events import EventBus
from gaia.scenes.orchestrator import SceneOrchestrator
from gaia.scenes.registry import SceneRegistry
from gaia.services import Deps

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Runtime:
    """Everything the installation is made of, wired together but not started."""

    settings: Settings
    registry: SceneRegistry
    devices: DeviceManager
    bus: EventBus
    orchestrator: SceneOrchestrator
    store: Any | None
    search: Any | None
    vitals: Any | None
    heartbeat: Any | None
    voice: Any | None = None
    #: Barge-in asked for from the dashboard, remembered for the loop that is
    #: not running yet. ``None`` means "whatever the settings say".
    barge_in: bool | None = None
    #: Gaia's one mouth, shared by the voice loop and the heartbeat's
    #: reflections; built on first need by :meth:`ensure_speaker`.
    speaker: Any | None = None
    #: The browser conversations (``/talk``), a
    #: :class:`~gaia.conversation.web.WebVoiceManager`; ``None`` if it could not be built.
    web_voice: Any | None = None
    #: The background job behind ``/memory``, a
    #: :class:`~gaia.rag.pipeline.PipelineRunner`; ``None`` without a knowledge store.
    pipeline: Any | None = None
    #: Lucian's Descript drive flowing into her memory, a
    #: :class:`~gaia.descript.sync.DescriptSyncer`; ``None`` without a key or a pipeline.
    descript: Any | None = None
    #: Background warm-up tasks, referenced so they are not collected mid-run.
    _warm_tasks: set[Any] = field(default_factory=set, repr=False)

    def deps(self) -> Deps:
        """The dependency bundle the service layer works on."""
        return Deps(
            settings=self.settings,
            registry=self.registry,
            orchestrator=self.orchestrator,
            search=self.search,
            store=self.store,
            heartbeat=self.heartbeat,
            bus=self.bus,
        )

    async def start(self) -> None:
        """Bring the installation up: devices, the idle scene, the heartbeat."""
        await self.devices.start()
        try:
            await self.orchestrator.apply(self.settings.idle_scene, transition_s=0)
        except KeyError:
            logger.warning("Idle scene %r is not registered", self.settings.idle_scene)
        await self._start_heartbeat()
        self._start_reflection_voice()
        await self._start_voice()
        self._warm_knowledge()
        await self._start_pipeline()
        await self._start_descript()

    async def _start_pipeline(self) -> None:
        """Start the memory pipeline's worker; a failure only costs ``/memory``."""
        if self.pipeline is None:
            return
        try:
            await self.pipeline.start()
        except Exception:
            logger.exception("Could not start the memory pipeline")

    async def _stop_pipeline(self) -> None:
        """Stop the memory pipeline's worker; a failure is logged, never raised."""
        if self.pipeline is None:
            return
        try:
            await self.pipeline.stop()
        except Exception:
            logger.exception("Could not stop the memory pipeline")

    async def _start_descript(self) -> None:
        """Start the Descript sync after the pipeline; a failure only costs the sync."""
        if self.descript is None:
            return
        try:
            await self.descript.start()
        except Exception:
            logger.exception("Could not start the Descript sync")

    async def _stop_descript(self) -> None:
        """Stop the Descript sync and close its client; failures are logged, never raised."""
        if self.descript is None:
            return
        try:
            await self.descript.stop()
        except Exception:
            logger.exception("Could not stop the Descript sync")
        try:
            await self.descript.client.aclose()
        except Exception:
            logger.exception("Could not close the Descript client")

    def _warm_knowledge(self) -> None:
        """Load the embedding model in the background so the first search is instant."""
        if self.search is None:
            return

        async def _warm() -> None:
            try:
                warm = getattr(self.search, "warm", None)
                if callable(warm):
                    await warm()
                else:
                    await self.search.search("warmup", k=1)
                logger.info("Knowledge search warmed up")
            except Exception:
                logger.debug("Knowledge warm-up skipped", exc_info=True)

        import asyncio

        task = asyncio.create_task(_warm())
        self._warm_tasks.add(task)
        task.add_done_callback(self._warm_tasks.discard)

    async def stop(self) -> None:
        """Put it back to sleep. Safe to call without a preceding :meth:`start`."""
        await self._stop_descript()
        await self._stop_pipeline()
        await self.stop_web_voice()
        await self.stop_voice()
        await self._stop_heartbeat()
        if self.speaker is not None:
            try:
                await self.speaker.aclose()
            except Exception:
                logger.exception("Could not close the speaker")
        await self.devices.stop()

    async def stop_web_voice(self) -> None:
        """End every browser conversation; a failure is logged, never raised."""
        if self.web_voice is None:
            return
        try:
            await self.web_voice.stop_all()
        except Exception:
            logger.exception("Could not stop the browser conversations")

    async def _start_heartbeat(self) -> None:
        if self.heartbeat is None or not self.settings.heartbeat_enabled:
            return
        try:
            await maybe_await(self.heartbeat.start())
        except Exception:
            logger.exception("Could not start the heartbeat")

    async def _stop_heartbeat(self) -> None:
        if self.heartbeat is None:
            return
        try:
            await maybe_await(self.heartbeat.stop())
        except Exception:
            logger.exception("Could not stop the heartbeat")

    # -- voice -------------------------------------------------------------

    def ensure_speaker(self) -> Any | None:
        """Build the shared :class:`~gaia.conversation.speech.Speaker` once.

        It owns the TTS voice and the output device; the voice loop and the
        heartbeat's reflections both speak through it, so they never overlap.
        A failure (missing key, no audio device) is a warning and ``None``.
        """
        if self.speaker is not None:
            return self.speaker
        try:
            from gaia.conversation.audio import Player, resolve_device
            from gaia.conversation.speech import Speaker
            from gaia.conversation.tts import build_tts

            self.speaker = Speaker(
                build_tts(self.settings),
                Player(resolve_device(self.settings.speaker_device, "output")),
            )
        except Exception as exc:
            logger.warning("No voice to speak with: %s", exc)
            self.speaker = None
        return self.speaker

    def _start_reflection_voice(self) -> None:
        """Let reflections speak (GS-14) — only when asked for, and never under test."""
        settings = self.settings
        if not (
            settings.reflection_voice
            and settings.heartbeat_enabled
            and self.heartbeat is not None
            and not under_pytest()
        ):
            return
        speaker = self.ensure_speaker()
        if speaker is not None:
            self._give_heartbeat_speaker(speaker)

    def _give_heartbeat_speaker(self, speaker: Any) -> None:
        ctx = getattr(self.heartbeat, "ctx", None)
        if ctx is not None:
            ctx.speaker = speaker

    async def _start_voice(self) -> None:
        """Open the ears on startup, but never at the cost of the installation.

        A laptop without a microphone, a missing API key or an uninstalled
        `faster-whisper` all mean the same thing here: log it and keep the
        lights on. Voice can still be started later over ``POST /tools/voice``.
        """
        if not self.settings.voice_enabled or under_pytest():
            return
        try:
            await self.start_voice()
        except Exception as exc:
            logger.warning("Voice is off: %s", exc)

    async def start_voice(self) -> dict[str, Any]:
        """Build the voice loop if it does not exist yet, and start listening."""
        if self.voice is None:
            from gaia.conversation.voice import build_voice_loop

            speaker = self.ensure_speaker()
            self.voice = build_voice_loop(self.deps(), self.settings, self.bus, speaker=speaker)
            if speaker is not None and self.heartbeat is not None:
                self._give_heartbeat_speaker(speaker)
        if self.barge_in is not None:
            self.voice.set_barge_in(self.barge_in)
        await self.voice.start()
        return self.voice.status()

    async def stop_voice(self) -> dict[str, Any]:
        """Stop listening, if we ever were. Safe to call at any time."""
        if self.voice is None:
            return self.voice_status()
        try:
            await self.voice.stop()
        except Exception:
            logger.exception("Could not stop the voice loop")
        return self.voice.status()

    def set_barge_in(self, enabled: bool) -> dict[str, Any]:
        """Turn interruption on or off, now if she is running and later if not.

        The dome dashboard owns this switch: a room where the speakers wash
        into the microphone wants it off, and nobody should have to restart the
        installation — or edit ``.env`` — to try the other setting.
        """
        self.barge_in = bool(enabled)
        if self.voice is not None:
            self.voice.set_barge_in(self.barge_in)
        return self.voice_status()

    def voice_status(self) -> dict[str, Any]:
        """What the voice loop is doing, whether or not one was ever built."""
        if self.voice is None:
            return {
                "running": False,
                "state": "idle",
                "stt": self.settings.stt,
                "tts": self.settings.tts,
                "barge_in": (
                    self.settings.barge_in_enabled if self.barge_in is None else self.barge_in
                ),
            }
        return dict(self.voice.status())


def build_runtime(settings: Settings) -> Runtime:
    """Construct every part of the installation described by ``settings``."""
    registry = SceneRegistry.from_dir(settings.scenes_dir)
    devices = DeviceManager.from_settings(settings)
    bus = EventBus()
    orchestrator = SceneOrchestrator(registry=registry, devices=devices, bus=bus)
    if settings.hf_offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    store, search = _build_knowledge(settings)
    vitals, engine = _build_heartbeat(orchestrator, registry, settings, bus, store)
    runtime = Runtime(
        settings=settings,
        registry=registry,
        devices=devices,
        bus=bus,
        orchestrator=orchestrator,
        store=store,
        search=search,
        vitals=vitals,
        heartbeat=engine,
    )
    runtime.web_voice = _build_web_voice(runtime)
    runtime.pipeline = _build_pipeline(runtime)
    runtime.descript = _build_descript(runtime)
    return runtime


def _build_descript(runtime: Runtime) -> Any | None:
    """Build the Descript sync; without a key or a pipeline there is nothing to sync."""
    settings = runtime.settings
    if not settings.descript_api_key or runtime.pipeline is None:
        return None
    try:
        from gaia.descript.client import DescriptClient
        from gaia.descript.sync import DescriptSyncer

        client = DescriptClient(
            settings.descript_api_key,
            base_url=settings.descript_api_base,
            timeout_s=settings.descript_timeout_s,
        )
        return DescriptSyncer(settings, client, runtime.pipeline)
    except Exception:
        logger.exception("Could not build the Descript sync, continuing without it")
        return None


def _build_pipeline(runtime: Runtime) -> Any | None:
    """Build the memory pipeline over the server's own store; without one ``/memory`` is off."""
    if runtime.store is None or runtime.search is None:
        return None
    try:
        from gaia.rag.pipeline import PipelineRunner, default_steps

        return PipelineRunner(runtime.settings, default_steps(runtime.store, runtime.search))
    except Exception:
        logger.exception("Could not build the memory pipeline, continuing without it")
        return None


def _build_web_voice(runtime: Runtime) -> Any | None:
    """Build the manager of browser conversations; without it ``/talk`` is simply off."""
    try:
        from gaia.conversation.web import WebVoiceManager

        return WebVoiceManager(runtime)
    except Exception:
        logger.exception("Could not build the browser voice, continuing without it")
        return None


def _build_knowledge(settings: Settings) -> tuple[Any | None, Any | None]:
    """Build the knowledge store and search; a broken RAG must not stop the show."""
    try:
        from gaia.rag import build_from_settings

        store, _embedder, search = build_from_settings(settings)
    except Exception:
        logger.exception("Knowledge base unavailable, continuing without it")
        return None, None
    return store, search


def _build_heartbeat(
    orchestrator: SceneOrchestrator,
    registry: SceneRegistry,
    settings: Settings,
    bus: EventBus,
    store: Any | None,
) -> tuple[Any | None, Any | None]:
    """Build the vitals model and heartbeat engine if the package is installed."""
    try:
        from gaia.heartbeat.engine import HeartbeatEngine
        from gaia.heartbeat.vitals import VitalsModel
    except ImportError:
        logger.info("Heartbeat package not available, running without a heartbeat")
        return None, None
    try:
        vitals = _instantiate(VitalsModel, settings)
        engine = HeartbeatEngine(orchestrator, registry, vitals, settings, bus, store=store)
    except Exception:
        logger.exception("Could not build the heartbeat, running without it")
        return None, None
    return vitals, engine


def _instantiate(cls: Any, settings: Settings) -> Any:
    """Construct ``cls``, passing settings only when its signature asks for them."""
    try:
        parameters = list(inspect.signature(cls).parameters)
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        parameters = []
    if parameters and parameters[0] in {"settings", "config"}:
        return cls(settings)
    return cls()


def under_pytest() -> bool:
    """Whether we are running inside a test, where nothing may touch the mic."""
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules


async def maybe_await(result: Any) -> Any:
    """Await ``result`` when it is awaitable, otherwise pass it through."""
    return await result if inspect.isawaitable(result) else result
