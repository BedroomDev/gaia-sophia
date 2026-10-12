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

With ``GAIA_UPLOAD_TOKEN`` set, the memory upload page (``/memory``, ``/memory/*``
and ``/static/memory/*``) also opens without a login: a link with
``?key=<token>`` (or the header ``X-Gaia-Upload-Token``) lets the request
through and sets its own HttpOnly ``gaia_memory`` cookie, which then opens only
those paths. The cookie value is an HMAC of the token, so it does not reveal
it, and changing the token invalidates every such cookie. Every other path
stays behind the Basic login.

With ``GAIA_MEMORY_PASSWORD`` set, a second Basic login (``GAIA_MEMORY_USER``,
``lucian`` by default) opens the same memory paths and nothing else; it sets the
same ``gaia_memory`` cookie. That cookie is an HMAC of the upload token if there
is one, else of the memory login, so either way changing the secret invalidates
it. Paths with ``..``, percent escapes or doubled slashes never count as memory
paths.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import posixpath
import urllib.parse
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
#: Name of the cookie that opens the memory upload page after one token link.
MEMORY_COOKIE = "gaia_memory"
#: Exact paths the upload token opens.
MEMORY_PATHS = frozenset({"/memory"})
#: Path prefixes the upload token opens.
MEMORY_PREFIXES = ("/memory/", "/static/memory/")
#: Header that may carry the upload token.
UPLOAD_TOKEN_HEADER = b"x-gaia-upload-token"
#: Query parameter that may carry the upload token.
UPLOAD_TOKEN_QUERY = "key"


def session_token(username: str, password: str) -> str:
    """The session cookie value for ``username`` — changes with the password."""
    return hmac.new(
        password.encode(), b"gaia-session:" + username.encode(), hashlib.sha256
    ).hexdigest()


def memory_token(secret: str) -> str:
    """The memory cookie value — an HMAC of ``secret``, changes with it.

    ``secret`` is the upload token, or ``user:password`` of the memory login
    when there is no token.
    """
    return hmac.new(secret.encode(), b"gaia-memory", hashlib.sha256).hexdigest()


def _is_exempt(path: str) -> bool:
    return path in EXEMPT_PATHS or path.startswith(EXEMPT_PREFIXES)


def _is_memory_path(path: str) -> bool:
    # Only a path that is already normal counts: no ``..``, no percent escapes,
    # no doubled slashes — so ``/static/memory/../shared/x`` stays behind the login.
    if posixpath.normpath(urllib.parse.unquote(path)) != path:
        return False
    return path in MEMORY_PATHS or path.startswith(MEMORY_PREFIXES)


def _header(scope: Scope, name: bytes) -> bytes | None:
    for key, value in scope.get("headers") or []:
        if key.lower() == name:
            return value
    return None


def _basic_credentials(scope: Scope) -> tuple[bytes, bytes] | None:
    """``(user, password)`` from a Basic ``Authorization`` header, or ``None``."""
    header = _header(scope, b"authorization")
    if not header:
        return None
    scheme, _, encoded = header.partition(b" ")
    if scheme.lower() != b"basic":
        return None
    try:
        decoded = base64.b64decode(encoded.strip(), validate=True)
    except (binascii.Error, ValueError):
        return None
    user, sep, password = decoded.partition(b":")
    if not sep:
        return None
    return user, password


def _cookie(scope: Scope, name: str) -> str | None:
    for key, value in scope.get("headers") or []:
        if key.lower() != b"cookie":
            continue
        for part in value.decode("latin-1").split(";"):
            cookie_name, sep, cookie_value = part.strip().partition("=")
            if sep and cookie_name == name:
                return cookie_value
    return None


def _set_cookie(scope: Scope, send: Send, name: str, value: str) -> Send:
    """Wrap ``send`` so the response start carries ``Set-Cookie: name=value``."""
    forwarded = (_header(scope, b"x-forwarded-proto") or b"").decode("latin-1")
    secure = forwarded.strip().lower() == "https" or scope.get("scheme") == "https"
    cookie = f"{name}={value}; Path=/; Max-Age={SESSION_MAX_AGE_S}; HttpOnly; SameSite=Lax"
    if secure:
        cookie += "; Secure"

    async def send_with_cookie(message: Message) -> None:
        if message["type"] == "http.response.start":
            headers = list(message.get("headers") or [])
            headers.append((b"set-cookie", cookie.encode("latin-1")))
            message = {**message, "headers": headers}
        await send(message)

    return send_with_cookie


class BasicAuthMiddleware:
    """Require HTTP Basic credentials (or the session cookie) for every non-exempt request."""

    def __init__(
        self,
        app: ASGIApp,
        username: str,
        password: str,
        upload_token: str = "",
        memory_user: str = "",
        memory_password: str = "",
    ) -> None:
        self.app = app
        self._username = username.encode()
        self._password = password.encode()
        self._token = session_token(username, password)
        self._upload_token = upload_token.encode()
        self._memory_user = memory_user.encode()
        self._memory_password = memory_password.encode()
        # One cookie secret for both ways in; empty = the memory branch is off.
        self._memory_secret = upload_token or (
            f"{memory_user}:{memory_password}" if memory_password else ""
        )
        self._memory_token = memory_token(self._memory_secret) if self._memory_secret else ""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        path = scope.get("path", "")
        if kind not in {"http", "websocket"} or _is_exempt(path):
            await self.app(scope, receive, send)
            return
        if self._basic_ok(scope):
            # Only an HTTP response can carry Set-Cookie; a WebSocket handshake
            # is let through as it is.
            reply = self._with_cookie(scope, send) if kind == "http" else send
            await self.app(scope, receive, reply)
            return
        if self._memory_secret and _is_memory_path(path):
            if self._upload_key_ok(scope) or self._memory_basic_ok(scope):
                reply = self._with_memory_cookie(scope, send) if kind == "http" else send
                await self.app(scope, receive, reply)
                return
            if self._memory_cookie_ok(scope):
                await self.app(scope, receive, send)
                return
        if self._cookie_ok(scope):
            await self.app(scope, receive, send)
            return
        await (self._deny(send) if kind == "http" else self._deny_websocket(send))

    def _basic_ok(self, scope: Scope) -> bool:
        credentials = _basic_credentials(scope)
        if credentials is None:
            return False
        user, password = credentials
        user_ok = hmac.compare_digest(user, self._username)
        password_ok = hmac.compare_digest(password, self._password)
        return user_ok and password_ok

    def _memory_basic_ok(self, scope: Scope) -> bool:
        if not self._memory_password:
            return False
        credentials = _basic_credentials(scope)
        if credentials is None:
            return False
        user, password = credentials
        user_ok = hmac.compare_digest(user, self._memory_user)
        password_ok = hmac.compare_digest(password, self._memory_password)
        return user_ok and password_ok

    def _cookie_ok(self, scope: Scope) -> bool:
        supplied = _cookie(scope, SESSION_COOKIE)
        if not supplied:
            return False
        return hmac.compare_digest(supplied.encode(), self._token.encode())

    def _upload_key_ok(self, scope: Scope) -> bool:
        if not self._upload_token:
            return False
        query = urllib.parse.parse_qs(
            (scope.get("query_string") or b"").decode("latin-1"), keep_blank_values=True
        )
        for supplied in query.get(UPLOAD_TOKEN_QUERY, []):
            if hmac.compare_digest(supplied.encode(), self._upload_token):
                return True
        header = _header(scope, UPLOAD_TOKEN_HEADER)
        return header is not None and hmac.compare_digest(header, self._upload_token)

    def _memory_cookie_ok(self, scope: Scope) -> bool:
        supplied = _cookie(scope, MEMORY_COOKIE)
        if not supplied:
            return False
        return hmac.compare_digest(supplied.encode(), self._memory_token.encode())

    def _with_cookie(self, scope: Scope, send: Send) -> Send:
        return _set_cookie(scope, send, SESSION_COOKIE, self._token)

    def _with_memory_cookie(self, scope: Scope, send: Send) -> Send:
        return _set_cookie(scope, send, MEMORY_COOKIE, self._memory_token)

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
