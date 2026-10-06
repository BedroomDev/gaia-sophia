"""Defaults of the latency-related settings."""

from __future__ import annotations

from gaia.config import Settings


def test_latency_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.voice_llm_model == ""
    assert s.llm_max_tokens == 220
    assert s.llm_provider_sort == "latency"
    assert s.voice_streaming is True
    assert s.scribe_model == "scribe_v2"
    assert s.stt_raw_pcm is True
    assert s.stt_speculative is True
    assert s.stt_early_silence_s == 0.3
    assert s.recall_translation_budget_s == 0.0
    assert s.reflection_voice is False
    assert s.reflection_voice_min_interval_minutes == 10.0
    assert s.reflection_voice_quiet_after_s == 120.0
    assert s.elevenlabs_tts_model == "eleven_flash_v2_5"
    assert s.min_silence_s == 0.8
    assert s.mic_reopen_delay_s == 0.4
