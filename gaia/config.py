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
    #: Seconds uvicorn waits for open connections (SSE) on shutdown.
    shutdown_grace_s: float = 3.0
    #: Accept post-call webhooks without a signature secret (off = 404).
    webhook_allow_unsigned: bool = False
    #: HTTP Basic Auth for pages, feed and dashboard controls; off while the password is empty.
    basic_auth_user: str = "gaia"
    basic_auth_password: str = ""
    #: Refuse to start without a Basic Auth password (the Docker image sets this).
    require_basic_auth: bool = False
    #: Link access to /memory without the dashboard login (``/memory?key=<token>``);
    #: empty = login only.
    upload_token: str = ""
    #: A second Basic-Auth login that opens only /memory, /memory/* and /static/memory/*;
    #: empty password = off.
    memory_user: str = "lucian"
    memory_password: str = ""
    #: Largest single file uploaded on /memory, in MiB.
    upload_max_file_mb: int = 512
    #: Most files per upload on /memory.
    upload_max_files: int = 20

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
    local_max_seq_length: int = 0  # 0 = model default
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
    #: Voice must be this many dB above the room's noise floor to count; 0 = off.
    vad_noise_gate_db: float = 0.0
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

    # web voice (a browser as microphone and loudspeaker: gaia.conversation.web)
    web_voice_enabled: bool = False
    web_voice_tts: str = "auto"  # auto|elevenlabs|none — the browser can only play pcm
    web_voice_max_sessions: int = 1
    web_barge_in_enabled: bool = True
    web_barge_in_grace_s: float = 0.6
    web_barge_in_min_speech_s: float = 0.5
    #: The noise gate for browser conversations: in a café the background is
    #: other people talking, which WebRTC's VAD rightly hears as voice.
    web_vad_noise_gate_db: float = 9.0
    #: After the last chunk has been sent, how long the browser is assumed to still be playing.
    web_playback_tail_s: float = 0.3

    # brain
    recall_k: int = 4
    recall_max_chars: int = 2000
    remember_translation_budget_s: float = 0.5
    voice_bridge: bool = True
    voice_max_tool_rounds: int = 2
    voice_first_chunk_chars: int = 60
    current_md_chars: int = 2400
    display_image_hosts: str = ""

    # web (what she reads beyond her own memory: gaia.conversation.websearch)
    #: Off = she only knows what she remembers; needs the OpenRouter key to take effect.
    web_search_enabled: bool = True
    web_search_provider: str = "openrouter"  # openrouter|none
    web_search_model: str = "anthropic/claude-haiku-4.5"
    #: Empty = OpenRouter picks (the model's own search if it has one, else Exa); or exa|native.
    web_search_engine: str = ""
    web_search_context_size: str = "low"  # low|medium|high for native engines; empty = omit
    web_search_max_results: int = 5
    #: Characters of what she reads in one turn (spoken: short).
    web_search_max_chars: int = 600
    web_search_timeout_s: float = 8.0
    #: Real provider calls per conversation (reading now and reading later); 0 = unlimited.
    web_search_max_per_session: int = 12
    #: Reading in the background while she answers, carried into the next turns.
    web_research_enabled: bool = True
    web_research_max_chars: int = 1200
    web_research_timeout_s: float = 25.0
    web_research_max_parallel: int = 2
    #: Characters of "what you have read tonight" added to each turn.
    web_research_context_chars: int = 2400

    # descript (Lucian's drive flows into her memory: gaia.descript)
    #: Personal API token from Descript Settings → API Tokens
    #: (the whole `dx_bearer_…:dx_secret_…`); empty = off.
    descript_api_key: str = ""
    descript_api_base: str = "https://descriptapi.com/v1"
    #: Drive folders to watch, `;`-separated; subfolders are included.
    descript_folders: str = "07 Full events;08 Interviews;09 Highlights"
    #: Until a folder selection is saved on /memory, only the folder index is
    #: refreshed and nothing is exported; false = GAIA_DESCRIPT_FOLDERS applies at once.
    descript_require_selection: bool = True
    #: `folder path=Event name;…` — projects below that path belong to that event
    #: (longest prefix wins).
    descript_event_map: str = "08 Interviews=Interviews;09 Highlights=Highlights"
    #: Minutes between two looks at the drive; 0 = only on "Sync now".
    descript_poll_minutes: float = 5.0
    #: Transcripts with fewer words (music clips, empty files) are skipped.
    descript_min_words: int = 20
    #: Compositions handed to the pipeline per sync round.
    descript_max_per_sync: int = 10
    #: Pause between two Descript API calls, in seconds.  1000 requests per hour
    #: = one every 3.6 s; 4 s keeps her under it (Descript enforces the hour as a
    #: sliding window: ~16 calls inside one minute already hit the limit).
    descript_min_call_interval_s: float = 4.0
    #: Shingle containment at or above which a transcript counts as a duplicate
    #: of an existing session.
    descript_duplicate_threshold: float = 0.8
    descript_timeout_s: float = 90.0

    # search
    search_hybrid: bool = True
    search_min_similarity: float = 0.15
    search_recency_weight: float = 0.1
    search_recency_halflife_days: float = 365.0
    conversations_searchable: bool = False

    # ingest
    chunk_max_words: int = 250
    chunk_overlap_words: int = 40
    embed_batch_size: int = 64

    # distillation and overview
    distill_model: str = ""  # empty = llm_model
    distill_section_words: int = 6000
    distill_concurrency: int = 4
    overview_max_words: int = 350

    # transcription
    transcribe_engine: str = "auto"  # auto|scribe|whisper
    transcribe_piece_minutes: int = 240
    transcribe_whisper_model: str = "small"
    transcribe_diarize: bool = True
    transcribe_tag_audio_events: bool = False

    # runtime data
    data_dir: Path = Path("data")

    # webhooks
    ingest_on_webhook: bool = True


@lru_cache
def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return Settings()
