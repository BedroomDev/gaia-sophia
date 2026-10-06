"""Shared FastAPI dependencies."""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, Request, status

#: Header the ElevenLabs webhook tools send to authenticate themselves.
TOOL_SECRET_HEADER = "X-Gaia-Tool-Secret"


async def verify_tool_secret(
    request: Request,
    x_gaia_tool_secret: str | None = Header(default=None, alias=TOOL_SECRET_HEADER),
) -> None:
    """Reject the request unless the header matches ``settings.tool_secret``.

    A missing header is treated like a wrong one, so an unauthenticated caller
    always sees 401 rather than a validation error that leaks the header name.
    """
    settings = request.app.state.settings
    expected = settings.tool_secret or ""
    supplied = x_gaia_tool_secret or ""
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing tool secret",
        )


async def verify_same_site(request: Request) -> None:
    """Refuse requests a browser marks as ``Sec-Fetch-Site: cross-site``.

    A missing header is allowed (curl, older browsers). There is deliberately no
    Origin/Host comparison: behind a reverse proxy it would turn away legitimate
    clicks on the dashboard.
    """
    if (request.headers.get("sec-fetch-site") or "").strip().lower() == "cross-site":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-site control requests are not allowed",
        )
