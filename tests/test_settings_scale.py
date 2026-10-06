"""Defaults of the scale-related settings."""

from __future__ import annotations

from gaia.config import Settings


def test_scale_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.shutdown_grace_s == 3.0
    assert s.webhook_allow_unsigned is False
    assert s.recall_k == 4
    assert s.recall_max_chars == 2000
    assert s.remember_translation_budget_s == 0.5
    assert s.voice_bridge is True
    assert s.voice_max_tool_rounds == 2
    assert s.voice_first_chunk_chars == 60
    assert s.current_md_chars == 2400
    assert s.display_image_hosts == ""
    assert s.search_hybrid is True
    assert s.search_min_similarity == 0.15
    assert s.search_recency_weight == 0.1
    assert s.search_recency_halflife_days == 365.0
    assert s.conversations_searchable is False
    assert s.chunk_max_words == 250
    assert s.chunk_overlap_words == 40
    assert s.embed_batch_size == 64
    assert s.local_max_seq_length == 0
    assert s.distill_model == ""
    assert s.distill_section_words == 6000
    assert s.distill_concurrency == 4
    assert s.overview_max_words == 350
    assert s.transcribe_engine == "auto"
    assert s.transcribe_piece_minutes == 240
    assert s.transcribe_whisper_model == "small"
    assert s.transcribe_diarize is True
    assert s.transcribe_tag_audio_events is False
