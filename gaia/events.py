"""A tiny in-memory async event bus.

Publishing is fire-and-forget: it never blocks and never raises, so device or
API code can announce what happened without caring whether anyone listens.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_QUEUE_SIZE = 100
DEFAULT_HISTORY_SIZE = 200


def _now() -> datetime:
    return datetime.now(UTC)


class Event(BaseModel):
    """Something that happened, with a free-form payload."""

    type: str
    data: dict[str, Any] = Field(default_factory=dict)
    ts: datetime = Field(default_factory=_now)


class EventBus:
    """Fan-out of :class:`Event` objects to any number of subscriber queues."""

    def __init__(
        self,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        history_size: int = DEFAULT_HISTORY_SIZE,
    ) -> None:
        self._queue_size = queue_size
        self._subscribers: list[asyncio.Queue[Event]] = []
        self._history: deque[Event] = deque(maxlen=history_size)

    def subscribe(self) -> asyncio.Queue[Event]:
        """Register and return a new subscriber queue."""
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[Event]) -> None:
        """Remove a subscriber queue; unknown queues are ignored."""
        try:
            self._subscribers.remove(queue)
        except ValueError:
            logger.debug("unsubscribe() called with an unknown queue")

    def publish(self, type: str, **data: Any) -> Event:
        """Record an event and hand it to every subscriber.

        Full queues are skipped rather than awaited — a slow consumer must not
        stall the installation.
        """
        event = Event(type=type, data=data)
        self._history.append(event)
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                logger.debug("Dropping event %s for a full subscriber queue", type)
            except Exception:  # pragma: no cover - defensive, publish never raises
                logger.exception("Could not deliver event %s to a subscriber", type)
        return event

    def history(self, n: int = 100) -> list[Event]:
        """Return up to the ``n`` most recent events, oldest first."""
        if n <= 0:
            return []
        return list(self._history)[-n:]

    @property
    def subscriber_count(self) -> int:
        """How many queues are currently subscribed."""
        return len(self._subscribers)
