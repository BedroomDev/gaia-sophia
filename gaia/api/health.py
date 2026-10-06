"""Liveness and status endpoint."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Request

from gaia import __version__
from gaia.api import state as app_state

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Report version, device health, current scene, vitals and knowledge size."""
    devices = app_state.get(request, "devices")
    orchestrator = app_state.get(request, "orchestrator")
    return {
        "ok": True,
        "version": __version__,
        "devices": await devices.health() if devices else None,
        "scene": orchestrator.state() if orchestrator else None,
        "heartbeat": await app_state.vitals(request),
        "knowledge": _knowledge(request),
    }


def _knowledge(request: Request) -> dict[str, Any] | None:
    store = app_state.get(request, "store")
    if store is None:
        return None
    try:
        return {"chunks": store.count()}
    except Exception:
        logger.exception("Could not count knowledge chunks")
        return {"chunks": None}
