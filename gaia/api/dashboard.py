"""The live dashboard — a human window into Gaia's inner life.

The page itself is plain HTML/CSS/JS shipped inside the package: no build step,
no CDN, so a tablet in the tent can open it on the local network and a developer
can watch the heartbeat without any hardware attached.

Everything the page needs at runtime it already has: ``/health`` for the current
scene, ``/heartbeat/stream`` for the live events and ``/dashboard/config`` here
for the scene buttons. *Changing* something goes through ``/dashboard/control/*``
— the same handlers as ``/tools/*``, but without the tool secret: these routes
are protected by the Basic Auth in front of the whole page (when a password is
set) and refuse requests a browser marks as cross-site. ``/tools/*`` itself
stays guarded by the tool secret for the ElevenLabs agent.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from gaia.api import state as app_state
from gaia.api import tools as tools_api
from gaia.api.deps import verify_same_site

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dashboard"])

#: Scene, sphere and voice controls for the dashboard: the ``/tools/*`` handlers
#: without the tool secret (see the module docstring for what protects them).
control = APIRouter(
    prefix="/dashboard/control",
    tags=["dashboard"],
    dependencies=[Depends(verify_same_site)],
)
control.add_api_route("/set_scene", tools_api.set_scene, methods=["POST"])
control.add_api_route("/set_sphere", tools_api.set_sphere, methods=["POST"])
control.add_api_route("/voice", tools_api.voice, methods=["POST"])

#: Package directory the static assets are served from.
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
INDEX_FILE = STATIC_DIR / "dashboard" / "index.html"

#: The dashboard is a live view; a cached copy is always the wrong one.
NO_CACHE = {"Cache-Control": "no-store, max-age=0"}


class LiveStaticFiles(StaticFiles):
    """Static assets that a browser is never allowed to reuse on its own.

    ``StaticFiles`` sends an ``ETag`` and a ``Last-Modified`` but no
    ``Cache-Control``, which lets a browser treat the file as fresh for a while
    without asking. The page itself is ``no-store``, so a tablet in the tent
    reloaded it and kept running *yesterday's* script alongside it — the scene
    still appeared in the event log while the panel it should have repainted
    was wired up by a version of the file the browser had never fetched.
    """

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(NO_CACHE)
        return response


@router.get("/dashboard", include_in_schema=False)
async def dashboard() -> FileResponse:
    """Serve the dashboard page."""
    if not INDEX_FILE.is_file():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Dashboard page is not installed",
        )
    return FileResponse(INDEX_FILE, media_type="text/html", headers=NO_CACHE)


def page_response(name: str) -> FileResponse:
    """Serve ``static/<name>/index.html``, never cached; a missing file is a 500.

    Public so other page routes (``/talk``) serve their page the same way.
    """
    index = STATIC_DIR / name / "index.html"
    if not index.is_file():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"The {name} page is not installed",
        )
    return FileResponse(index, media_type="text/html", headers=NO_CACHE)


@router.get("/sphere", include_in_schema=False)
async def sphere_page() -> FileResponse:
    """Serve the full-screen sphere (kiosk view)."""
    return page_response("sphere")


@router.get("/projection", include_in_schema=False)
async def projection_page() -> FileResponse:
    """Serve the projection-mapping page."""
    return page_response("projection")


@router.get("/dashboard/config")
async def dashboard_config(request: Request) -> dict[str, Any]:
    """The scenes the page may offer; pressing them never needs a tool secret.

    Read-only: knowing the scene names reveals nothing. ``secret_required`` stays
    in the payload (always false) so older page versions keep working.
    """
    registry = app_state.get(request, "registry")
    scenes = registry.list() if registry else []
    return {
        "scenes": [
            {"name": s.name, "description": s.description, "tags": list(s.tags)} for s in scenes
        ],
        "secret_required": False,
    }


def mount(app: FastAPI) -> None:
    """Register the dashboard routes and serve ``/static`` from the package.

    A missing static directory only costs the dashboard, so it is logged rather
    than raised — the installation must still come up without it.
    """
    app.include_router(router)
    app.include_router(control)
    if not STATIC_DIR.is_dir():
        logger.warning("Static directory %s is missing, dashboard assets unavailable", STATIC_DIR)
        return
    app.mount("/static", LiveStaticFiles(directory=STATIC_DIR), name="static")
