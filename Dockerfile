# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

# System packages: curl (health check, fetching files), tzdata, ffmpeg/ffprobe (gaia-transcribe).
ARG INSTALL_FFMPEG=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl tzdata \
    && if [ "${INSTALL_FFMPEG}" = "1" ]; then apt-get install -y --no-install-recommends ffmpeg; fi \
    && rm -rf /var/lib/apt/lists/*

# Non-root user and the one persistent location (/var/lib/gaia, mounted as a volume by Coolify).
# /app/data and /app/knowledge point there so relative defaults never land next to the volume.
RUN groupadd --gid 1000 gaia \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash gaia \
    && mkdir -p /app /opt/hf /var/lib/gaia/data /var/lib/gaia/knowledge \
    && ln -s /var/lib/gaia/data /app/data \
    && ln -s /var/lib/gaia/knowledge /app/knowledge \
    && chown -R gaia:gaia /var/lib/gaia /opt/hf

WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH HF_HOME=/opt/hf
COPY pyproject.toml uv.lock ./

# Dependencies from the lock, but with CPU-only torch.
# On Linux the lock resolves torch from PyPI together with ~17 nvidia/cuda packages and triton
# (several GB, useless without a GPU). We install everything else hash-locked, skip those,
# and then install exactly the locked torch version from the PyTorch CPU index.
# uv is only bind-mounted for these steps and never part of the image: nobody can run
# `uv sync` in the container (it would swap CPU torch back for the CUDA build).
RUN --mount=from=ghcr.io/astral-sh/uv:0.11.9,source=/uv,target=/usr/local/bin/uv \
    set -eu; \
    export UV_PROJECT_ENVIRONMENT=/app/.venv UV_PYTHON=/usr/local/bin/python \
        UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1; \
    uv export --frozen --no-dev --extra local --no-emit-project --no-hashes -o /tmp/req.txt; \
    skip="$(sed -nE 's/^((nvidia|cuda)-[a-z0-9-]+|triton|torch)==.*/\1/p' /tmp/req.txt | sort -u)"; \
    torch="$(grep -E '^torch==[^ ;]+$' /tmp/req.txt || true)"; \
    if [ -z "${torch}" ]; then echo "no unconditional torch==<version> line in the lock export" >&2; exit 1; fi; \
    echo "skipping: $(echo ${skip})"; \
    no_install=""; \
    for name in ${skip}; do no_install="${no_install} --no-install-package ${name}"; done; \
    uv sync --frozen --no-dev --extra local --no-install-project ${no_install}; \
    uv pip install --python /app/.venv/bin/python --no-deps \
        --index-url https://download.pytorch.org/whl/cpu "${torch}"; \
    python -c "import torch; assert not torch.cuda.is_available(); print(torch.__version__)"; \
    rm /tmp/req.txt

# The embedding model is baked in so the container starts offline and deterministically,
# without a download on first start and without a cache volume. Another model = rebuild
# with --build-arg EMBEDDING_MODEL=... . The offline flags are set inline because Coolify
# may inject environment variables as build args.
ARG EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
RUN set -eu; \
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python -c \
        "import os; from sentence_transformers import SentenceTransformer as S; S(os.environ['EMBEDDING_MODEL'])"; \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -c \
        "import os; from sentence_transformers import SentenceTransformer as S; print('embedding dim', len(S(os.environ['EMBEDDING_MODEL']).encode(['hallo'])[0]))"; \
    chown -R gaia:gaia /opt/hf

# Install the project itself as editable against a stub package, so source changes
# do not invalidate this layer (pyproject only needs README.md for its metadata).
RUN --mount=from=ghcr.io/astral-sh/uv:0.11.9,source=/uv,target=/usr/local/bin/uv \
    set -eu; \
    export UV_PYTHON=/usr/local/bin/python UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
        UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1; \
    mkdir gaia && touch gaia/__init__.py README.md; \
    uv pip install --python /app/.venv/bin/python --no-deps -e .; \
    rm -rf gaia README.md

COPY agent/ ./agent/
COPY scenes/ ./scenes/
COPY gaia/ ./gaia/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TZ=Europe/Berlin \
    GAIA_HOST=0.0.0.0 \
    GAIA_PORT=8000 \
    GAIA_DATA_DIR=/var/lib/gaia/data \
    GAIA_CHROMA_DIR=/var/lib/gaia/data/chroma \
    GAIA_KNOWLEDGE_DIR=/var/lib/gaia/knowledge \
    GAIA_EMBEDDER=local \
    GAIA_LOCAL_EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    GAIA_VOICE_ENABLED=false \
    GAIA_REFLECTION_VOICE=false \
    GAIA_TTS=none \
    GAIA_REQUIRE_BASIC_AUTH=true

USER gaia
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${GAIA_PORT:-8000}/healthz" || exit 1
CMD ["gaia-server"]
