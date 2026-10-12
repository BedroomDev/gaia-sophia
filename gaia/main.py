"""Application factory and the ``gaia-server`` entry point."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import FrameType
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from gaia import __version__
from gaia.api import dashboard as dashboard_api
from gaia.api import health as health_api
from gaia.api import heartbeat as heartbeat_api
from gaia.api import memory as memory_api
from gaia.api import talk as talk_api
from gaia.api import tools as tools_api
from gaia.api import webhooks as webhooks_api
from gaia.api.auth import BasicAuthMiddleware
from gaia.config import Settings, get_settings
from gaia.runtime import build_runtime

logger = logging.getLogger(__name__)

#: Name of the file in ``data_dir`` that holds the running server's PID (read by ``stop.sh``).
PID_FILE = "gaia-server.pid"

#: Tool secrets that are as good as none.
WEAK_TOOL_SECRETS = {"", "change-me"}


def configure_logging(level: str) -> None:
    """Set up root logging once, at the level the settings ask for."""
    logging.basicConfig(
        level=getattr(logging, level.strip().upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s | %(message)s",
        force=True,  # exactly one root handler, even if called again (no double lines)
    )
    # APScheduler logs every job run at INFO; the heartbeat fires several per second.
    logging.getLogger("apscheduler").setLevel(logging.WARNING)
    # sentence-transformers / huggingface phone home on model load; keep it quiet.
    for noisy in ("huggingface_hub", "sentence_transformers", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application and everything it orchestrates.

    The registry, devices, bus, orchestrator, knowledge base and heartbeat are
    constructed eagerly by :func:`gaia.runtime.build_runtime` and attached to
    ``app.state`` so the app is inspectable without running a server; the
    lifespan only starts and stops them.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="Gaia Sophia",
        version=__version__,
        summary="Voice-driven scene orchestration for sphere and projection.",
        lifespan=_lifespan,
    )
    if settings.basic_auth_password:
        # Added before CORS on purpose: the middleware added last runs outermost,
        # so CORS still answers preflights and decorates the 401s.
        app.add_middleware(
            BasicAuthMiddleware,
            username=settings.basic_auth_user,
            password=settings.basic_auth_password,
            upload_token=settings.upload_token,
            memory_user=settings.memory_user,
            memory_password=settings.memory_password,
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    runtime = build_runtime(settings)

    app.state.runtime = runtime
    #: Set by :class:`GaiaServer` on Ctrl-C/TERM so long-lived streams end at once.
    app.state.stopping = False
    app.state.settings = runtime.settings
    app.state.registry = runtime.registry
    app.state.devices = runtime.devices
    app.state.bus = runtime.bus
    app.state.orchestrator = runtime.orchestrator
    app.state.store = runtime.store
    app.state.search = runtime.search
    app.state.vitals = runtime.vitals
    app.state.heartbeat = runtime.heartbeat
    app.state.web_voice = runtime.web_voice
    app.state.pipeline = runtime.pipeline
    app.state.descript = runtime.descript

    app.include_router(health_api.router)
    app.include_router(tools_api.router)
    app.include_router(heartbeat_api.router)
    app.include_router(talk_api.router)
    app.include_router(webhooks_api.router)
    app.include_router(memory_api.router)
    dashboard_api.mount(app)
    logger.info("Gaia Sophia %s ready with %d scenes", __version__, len(runtime.registry))
    return app


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Bring the installation up on startup and put it back to sleep on shutdown."""
    runtime = app.state.runtime
    await runtime.start()
    try:
        yield
    finally:
        await runtime.stop()


class GaiaServer(uvicorn.Server):
    """A uvicorn server that tells the app it is stopping before it waits on it.

    Open SSE streams (dashboard, ``/sphere``, ``/projection``) would otherwise
    keep uvicorn in "Waiting for connections to close" — and the microphone
    open — until the browser tab goes away.  The flag lets them end within
    half a second; ``timeout_graceful_shutdown`` is the backstop.
    """

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        state = getattr(self.config.app, "state", None)
        if state is not None:
            state.stopping = True
        super().handle_exit(sig, frame)


def server_config(app: Any, settings: Settings) -> uvicorn.Config:
    """The uvicorn configuration ``gaia-server`` runs ``app`` with."""
    return uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.strip().lower(),
        log_config=None,  # use our logging config; don't add uvicorn's handlers
        timeout_graceful_shutdown=round(settings.shutdown_grace_s),
    )


def run() -> None:
    """``gaia-server``: serve the app with uvicorn using the configured host/port."""
    settings = get_settings()
    configure_logging(settings.log_level)
    if settings.require_basic_auth and not settings.basic_auth_password:
        logger.error(
            "GAIA_REQUIRE_BASIC_AUTH is set but GAIA_BASIC_AUTH_PASSWORD is empty"
            " — refusing to start"
        )
        raise SystemExit(2)
    if not settings.basic_auth_password:
        logger.warning(
            "GAIA_BASIC_AUTH_PASSWORD is not set — the pages and the dashboard controls"
            " are open to anyone who can reach this port"
        )
    if settings.tool_secret in WEAK_TOOL_SECRETS:
        logger.warning(
            "GAIA_TOOL_SECRET is unset or 'change-me' — anyone on the network can drive the tools"
        )
    server = GaiaServer(server_config(create_app(settings), settings))
    pid_path = Path(settings.data_dir) / PID_FILE
    try:
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
        server.run()
    finally:
        with suppress(OSError):
            if pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_path.unlink()


if __name__ == "__main__":  # pragma: no cover - manual invocation
    run()
