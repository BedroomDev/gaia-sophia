"""Application factory and the ``gaia-server`` entry point."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from gaia import __version__
from gaia.api import dashboard as dashboard_api
from gaia.api import health as health_api
from gaia.api import heartbeat as heartbeat_api
from gaia.api import tools as tools_api
from gaia.api import webhooks as webhooks_api
from gaia.config import Settings, get_settings
from gaia.runtime import build_runtime

logger = logging.getLogger(__name__)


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
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    runtime = build_runtime(settings)

    app.state.runtime = runtime
    app.state.settings = runtime.settings
    app.state.registry = runtime.registry
    app.state.devices = runtime.devices
    app.state.bus = runtime.bus
    app.state.orchestrator = runtime.orchestrator
    app.state.store = runtime.store
    app.state.search = runtime.search
    app.state.vitals = runtime.vitals
    app.state.heartbeat = runtime.heartbeat

    app.include_router(health_api.router)
    app.include_router(tools_api.router)
    app.include_router(heartbeat_api.router)
    app.include_router(webhooks_api.router)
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


def run() -> None:
    """``gaia-server``: serve the app with uvicorn using the configured host/port."""
    import uvicorn

    settings = get_settings()
    configure_logging(settings.log_level)
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.strip().lower(),
        log_config=None,  # use our logging config; don't add uvicorn's handlers
    )


if __name__ == "__main__":  # pragma: no cover - manual invocation
    run()
