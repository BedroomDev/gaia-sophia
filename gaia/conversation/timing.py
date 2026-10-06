"""Where the time of a spoken turn goes, stage by stage.

A :class:`TurnTimer` collects named marks (``endpoint``, ``stt_done``,
``first_audio`` …) while one turn runs.  It travels in a :class:`ContextVar`,
so the brain and the voice loop can both mark it without any signature
carrying it around; without an active timer the module-level helpers are
no-ops, which keeps the text REPL and every test that has no timer untouched.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from typing import Any

latency_logger = logging.getLogger("gaia.latency")

#: The stages a turn passes through, in the order they normally happen.
STAGES = (
    "speech_end",
    "endpoint",
    "stt_done",
    "recall_start",
    "recall_done",
    "llm_request",
    "llm_first_token",
    "first_sentence",
    "reply_done",
    "tts_request",
    "first_audio",
)


class TurnTimer:
    """Marks for one turn, and the latencies that fall out of them."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self.marks: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.notes: dict[str, Any] = {}
        #: Whether this turn's latency has already been published.
        self.reported = False

    def mark(self, stage: str, at: float | None = None) -> None:
        """Record ``stage`` now (or at ``at``); the first mark of a stage wins."""
        if stage not in self.marks:
            self.marks[stage] = self.clock() if at is None else at

    def count(self, key: str, by: int = 1) -> None:
        """Add ``by`` to the counter ``key``."""
        self.counts[key] = self.counts.get(key, 0) + by

    def note(self, key: str, value: Any) -> None:
        """Remember ``value`` under ``key``, replacing an earlier one."""
        self.notes[key] = value

    def span_ms(self, start: str, end: str) -> int | None:
        """Whole milliseconds from ``start`` to ``end``, or ``None`` if either is missing."""
        if start not in self.marks or end not in self.marks:
            return None
        return round((self.marks[end] - self.marks[start]) * 1000)

    def report(self) -> dict[str, Any]:
        """Every latency in whole milliseconds (or ``None``), plus counts and notes."""
        stt_ms = self.span_ms("endpoint", "stt_done")
        data: dict[str, Any] = {
            "endpoint_ms": self.span_ms("speech_end", "endpoint"),
            "stt_ms": None if stt_ms is None else max(0, stt_ms),
            "recall_ms": self.span_ms("recall_start", "recall_done"),
            "llm_ttft_ms": self.span_ms("llm_request", "llm_first_token"),
            "first_sentence_ms": self.span_ms("llm_request", "first_sentence"),
            "llm_ms": self.span_ms("llm_request", "reply_done"),
            "tts_ttfa_ms": self.span_ms("tts_request", "first_audio"),
            "response_ms": self.span_ms("endpoint", "first_audio"),
            "first_audio_ms": self.span_ms("speech_end", "first_audio"),
            "tool_rounds": 0,
            "streamed": False,
        }
        data.update(self.counts)
        data.update(self.notes)
        return data


def format_report(report: dict[str, Any]) -> str:
    """The single log line for one turn."""

    def ms(key: str) -> str:
        value = report.get(key)
        return "-" if value is None else f"{value}ms"

    return (
        f"turn latency: first_audio={ms('first_audio_ms')} response={ms('response_ms')}"
        f" | endpoint={ms('endpoint_ms')} stt={ms('stt_ms')} recall={ms('recall_ms')}"
        f" llm_ttft={ms('llm_ttft_ms')} first_sentence={ms('first_sentence_ms')}"
        f" llm={ms('llm_ms')} tts={ms('tts_ttfa_ms')}"
        f" | rounds={report.get('tool_rounds', 0)} streamed={report.get('streamed', False)}"
    )


_current: ContextVar[TurnTimer | None] = ContextVar("gaia_turn_timer", default=None)


def activate(timer: TurnTimer) -> Token[TurnTimer | None]:
    """Make ``timer`` the active one for this context."""
    return _current.set(timer)


def deactivate(token: Token[TurnTimer | None]) -> None:
    """Undo a matching :func:`activate`."""
    _current.reset(token)


def current() -> TurnTimer | None:
    """The active timer, if a turn is being timed."""
    return _current.get()


def mark(stage: str) -> None:
    """Mark ``stage`` on the active timer; a no-op without one."""
    timer = _current.get()
    if timer is not None:
        timer.mark(stage)


def count(key: str, by: int = 1) -> None:
    """Count on the active timer; a no-op without one."""
    timer = _current.get()
    if timer is not None:
        timer.count(key, by)


def note(key: str, value: Any) -> None:
    """Note on the active timer; a no-op without one."""
    timer = _current.get()
    if timer is not None:
        timer.note(key, value)
