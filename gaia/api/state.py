"""Helpers for talking to the objects that ``create_app`` puts on ``app.state``.

The heartbeat package is optional and written by another part of the system, so
everything here degrades to ``None`` instead of raising when it is absent, and
tolerates its hooks being either sync or async.
"""

from __future__ import annotations

from typing import Any

from fastapi import Request

from gaia import services
from gaia.services import Deps, call

__all__ = ["call", "get", "notify", "vitals"]


def get(request: Request, name: str) -> Any:
    """Return ``app.state.<name>`` or ``None`` if it was never set."""
    return getattr(request.app.state, name, None)


async def notify(request: Request, event_type: str, **data: Any) -> None:
    """Tell the heartbeat engine that something happened; never raises."""
    await services.notify(Deps.from_app(request.app), event_type, **data)


async def vitals(request: Request) -> dict[str, Any] | None:
    """Return the current vitals as a plain dict, or ``None`` without a heartbeat."""
    return await services.vitals(Deps.from_app(request.app))
