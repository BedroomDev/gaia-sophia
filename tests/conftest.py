"""Suite-wide hygiene: no ``.env``, no foreign network."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest

from gaia.config import Settings

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings never read the developer's real ``.env`` (and its real key)."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture(autouse=True)
def network_violations(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Refuse anything but local sockets, and fail the test at its end.

    Production code swallows the raised ``OSError``, so the verdict has to
    come from here: after the test, any recorded violation fails it.
    """
    violations: list[str] = []
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def allowed(host: Any) -> bool:
        if host is None:
            return True
        if isinstance(host, bytes):
            host = host.decode("ascii", "replace")
        return host in LOCAL_HOSTS

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if not allowed(host):
            violations.append(f"getaddrinfo({host!r})")
            raise OSError(f"foreign network use blocked: {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and address and not allowed(address[0]):
            violations.append(f"connect({address!r})")
            raise OSError(f"foreign network use blocked: {address!r}")
        return real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    yield violations
    if violations:
        pytest.fail("foreign network use: " + ", ".join(violations))
