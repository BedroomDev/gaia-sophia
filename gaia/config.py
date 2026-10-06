"""Application settings (pydantic-settings, env prefix ``GAIA_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from the environment and ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="GAIA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # server
    host: str = "0.0.0.0"
    port: int = 8000
    public_url: str = "http://localhost:8000"
    tool_secret: str = "change-me"
    log_level: str = "INFO"

    # elevenlabs
    elevenlabs_api_key: str = ""
    elevenlabs_agent_id: str = "MwssNrwvoapxdRWthzbr"
    elevenlabs_webhook_secret: str = ""

    # sphere device
    sphere_driver: str = "null"  # null|wled|mqtt
    wled_host: str = ""
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic: str = "gaia/sphere"

    # projection device
    projection_driver: str = "null"  # null|osc
    osc_host: str = "127.0.0.1"
    osc_port: int = 9000

    # rag
    embedder: str = "hash"  # hash|openai|local
    local_embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    # Use the locally cached embedding model without contacting HuggingFace.
    # Keep true for the dome (works fully offline); set false only to fetch a new model.
    hf_offline: bool = True
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    chroma_dir: Path = Path("data/chroma")
    knowledge_dir: Path = Path("knowledge")
    knowledge_language: str = "en"
    translation_model: str = "anthropic/claude-haiku-4.5"
    query_translation: bool = True

    # llm (transcript distillation in gaia-prep, via OpenRouter)
    openrouter_api_key: str = ""
    llm_model: str = "anthropic/claude-sonnet-4.5"
    # Faster model for the spoken loop only; empty = llm_model.
    voice_llm_model: str = ""
    llm_max_tokens: int = 220
    llm_provider_sort: str = "latency"

    # scenes
    scenes_dir: Path = Path("scenes")

    # heartbeat
    heartbeat_enabled: bool = False
    idle_scene: str = "idle"
    idle_after_minutes: int = 10
    reflection_interval_minutes: int = 7
    reflection_llm: bool = True
    breath_enabled: bool = True
    pulse_enabled: bool = True
    reflection_voice: bool = False
    reflection_voice_min_interval_minutes: float = 10.0
    reflection_voice_quiet_after_s: float = 120.0

    # voice (ears and mouth: gaia.conversation.voice)
    voice_enabled: bool = False
    stt: str = "auto"  # auto|whisper|elevenlabs
    tts: str = "auto"  # auto|elevenlabs|say|none
    elevenlabs_voice_id: str = ""
    elevenlabs_tts_model: str = "eleven_flash_v2_5"
    elevenlabs_stability: float = 0.55
    elevenlabs_similarity: float = 0.8
    elevenlabs_speed: float = 0.89
    say_voice: str = ""
    whisper_model: str = "base"
    mic_device: str = ""
    speaker_device: str = ""
    vad: str = "auto"  # auto|webrtc|energy
    vad_aggressiveness: int = 3  # webrtcvad 0 (permissive) .. 3 (strict)
    min_silence_s: float = 0.8
    min_speech_s: float = 0.5
    max_utterance_s: float = 30
    voice_session_timeout_s: float = 90
    stt_min_words: int = 2
    stt_min_confidence: float = 0.4
    barge_in_enabled: bool = True
    barge_in_grace_s: float = 2.0
    barge_in_min_speech_s: float = 1.2
    #: Quiet window after a reply finishes before her ears trust an utterance
    #: again, so the acoustic tail of her own voice is not transcribed.
    mic_reopen_delay_s: float = 0.4
    voice_streaming: bool = True
    scribe_model: str = "scribe_v2"
    stt_raw_pcm: bool = True
    stt_speculative: bool = True
    stt_early_silence_s: float = 0.3
    recall_translation_budget_s: float = 0.0

    # runtime data
    data_dir: Path = Path("data")

    # webhooks
    ingest_on_webhook: bool = True


@lru_cache
def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return Settings()
