"""The turn timer's arithmetic, on a clock that only moves when told to."""

from __future__ import annotations

from gaia.conversation import timing
from gaia.conversation.timing import TurnTimer


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_first_mark_wins() -> None:
    clock = Clock()
    timer = TurnTimer(clock)
    timer.mark("endpoint")
    clock.now += 1
    timer.mark("endpoint")
    timer.mark("stt_done")
    assert timer.span_ms("endpoint", "stt_done") == 1000


def test_report_spans_and_defaults() -> None:
    clock = Clock()
    timer = TurnTimer(clock)
    timer.mark("speech_end", at=99.2)
    timer.mark("endpoint", at=100.0)
    timer.mark("stt_done", at=100.5)
    timer.mark("tts_request", at=101.0)
    timer.mark("first_audio", at=101.4)
    report = timer.report()
    assert report["endpoint_ms"] == 800
    assert report["stt_ms"] == 500
    assert report["tts_ttfa_ms"] == 400
    assert report["response_ms"] == 1400
    assert report["first_audio_ms"] == 2200
    assert report["recall_ms"] is None
    assert report["llm_ms"] is None
    assert report["tool_rounds"] == 0
    assert report["streamed"] is False


def test_negative_stt_is_clamped_and_counts_notes_merge() -> None:
    timer = TurnTimer(Clock())
    timer.mark("endpoint", at=10.0)
    timer.mark("stt_done", at=9.9)
    timer.count("tool_rounds")
    timer.count("tool_rounds", 2)
    timer.note("streamed", True)
    report = timer.report()
    assert report["stt_ms"] == 0
    assert report["tool_rounds"] == 3
    assert report["streamed"] is True


def test_module_helpers_are_noops_without_a_timer() -> None:
    assert timing.current() is None
    timing.mark("endpoint")
    timing.count("tool_rounds")
    timing.note("streamed", True)


def test_module_helpers_use_the_active_timer() -> None:
    timer = TurnTimer(Clock())
    token = timing.activate(timer)
    try:
        assert timing.current() is timer
        timing.mark("endpoint")
        timing.count("tool_rounds")
        timing.note("streamed", True)
    finally:
        timing.deactivate(token)
    assert timing.current() is None
    assert "endpoint" in timer.marks
    assert timer.counts == {"tool_rounds": 1}
    assert timer.notes == {"streamed": True}


def test_format_report_has_the_documented_shape() -> None:
    line = timing.format_report(TurnTimer(Clock()).report())
    assert line.startswith("turn latency: first_audio=-")
    assert "rounds=0 streamed=False" in line
