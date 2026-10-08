"""A small HTTP Basic Auth gate in front of the pages, the feed and the dashboard controls.

Active only when ``GAIA_BASIC_AUTH_PASSWORD`` is set. It is a plain ASGI
middleware (not ``BaseHTTPMiddleware``) so the SSE stream passes through
untouched and still ends promptly on shutdown.

Three paths are left alone because they authenticate themselves or must stay
reachable for a health probe: ``/healthz``, ``/tools/*`` (tool secret) and
``/webhooks/*`` (HMAC signature).

After a successful Basic login the response also sets an HttpOnly session
cookie, so ``fetch`` and ``EventSource`` are authenticated in every browser,
including iPad Safari, which does not always resend Basic credentials. The
cookie value is an HMAC bound to the user name and the password: changing the
password invalidates every cookie.

WebSocket handshakes (``/talk/ws``) pass the same gate: browsers send the
session cookie with the upgrade request, so one login on the page is enough.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

#: Name of the cookie that keeps a browser signed in after one Basic login.
SESSION_COOKIE = "gaia_session"
#: Lifetime of that cookie: 30 days.
SESSION_MAX_AGE_S = 30 * 24 * 3600
#: Realm shown in the browser's login prompt.
REALM = "Gaia Sophia"
#: Exact paths that never ask for a login.
EXEMPT_PATHS = frozenset({"/healthz"})
#: Path prefixes that never ask for a login (they carry their own secret).
EXEMPT_PREFIXES = ("/tools/", "/webhooks/")


def session_token(username: str, password: str) -> str:
    """The session cookie value for ``username`` — changes with the password."""
    return hmac.new(
        password.encode(), b"gaia-session:" + username.encode(), hashlib.sha256
    ).hexdigest()


def _is_exempt(path: str) -> bool:
    return path in EXEMPT_PATHS or path.startswith(EXEMPT_PREFIXES)


def _header(scope: Scope, name: bytes) -> bytes | None:
    for key, value in scope.get("headers") or []:
        if key.lower() == name:
            return value
    return None


def _cookie(scope: Scope, name: str) -> str | None:
    for key, value in scope.get("headers") or []:
        if key.lower() != b"cookie":
            continue
        for part in value.decode("latin-1").split(";"):
            cookie_name, sep, cookie_value = part.strip().partition("=")
            if sep and cookie_name == name:
                return cookie_value
    return None


class BasicAuthMiddleware:
    """Require HTTP Basic credentials (or the session cookie) for every non-exempt request."""

    def __init__(self, app: ASGIApp, username: str, password: str) -> None:
        self.app = app
        self._username = username.encode()
        self._password = password.encode()
        self._token = session_token(username, password)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        if kind not in {"http", "websocket"} or _is_exempt(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        if self._basic_ok(scope):
            # Only an HTTP response can carry Set-Cookie; a WebSocket handshake
            # is let through as it is.
            reply = self._with_cookie(scope, send) if kind == "http" else send
            await self.app(scope, receive, reply)
            return
        if self._cookie_ok(scope):
            await self.app(scope, receive, send)
            return
        await (self._deny(send) if kind == "http" else self._deny_websocket(send))

    def _basic_ok(self, scope: Scope) -> bool:
        header = _header(scope, b"authorization")
        if not header:
            return False
        scheme, _, encoded = header.partition(b" ")
        if scheme.lower() != b"basic":
            return False
        try:
            decoded = base64.b64decode(encoded.strip(), validate=True)
        except (binascii.Error, ValueError):
            return False
        user, sep, password = decoded.partition(b":")
        if not sep:
            return False
        user_ok = hmac.compare_digest(user, self._username)
        password_ok = hmac.compare_digest(password, self._password)
        return user_ok and password_ok

    def _cookie_ok(self, scope: Scope) -> bool:
        supplied = _cookie(scope, SESSION_COOKIE)
        if not supplied:
            return False
        return hmac.compare_digest(supplied.encode(), self._token.encode())

    def _with_cookie(self, scope: Scope, send: Send) -> Send:
        forwarded = (_header(scope, b"x-forwarded-proto") or b"").decode("latin-1")
        secure = forwarded.strip().lower() == "https" or scope.get("scheme") == "https"
        cookie = (
            f"{SESSION_COOKIE}={self._token}; Path=/; Max-Age={SESSION_MAX_AGE_S}; "
            "HttpOnly; SameSite=Lax"
        )
        if secure:
            cookie += "; Secure"

        async def send_with_cookie(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                headers.append((b"set-cookie", cookie.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        return send_with_cookie

    async def _deny(self, send: Send) -> None:
        body = b"Authentication required"
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"www-authenticate", f'Basic realm="{REALM}", charset="UTF-8"'.encode()),
                    (b"cache-control", b"no-store"),
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def _deny_websocket(self, send: Send) -> None:
        """Refuse the handshake: closing before accept makes uvicorn answer 403."""
        await send({"type": "websocket.close", "code": 1008, "reason": "Authentication required"})
