FROM python:3.11.13-bullseye AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    wget \
    build-essential \
    && pip install --no-cache-dir poetry==2.1.3 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*


ENV POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_IN_PROJECT=1 \
    POETRY_VIRTUALENVS_CREATE=1 \
    POETRY_CACHE_DIR=/tmp/poetry_cache \
    POETRY_HTTP_TIMEOUT=120

WORKDIR /app

COPY pyproject.toml poetry.lock ./
RUN touch README.md

# ARG POETRY_HTTP_BASIC_LABAI_PASSWORD
# ARG POETRY_HTTP_BASIC_LABAI_USERNAME

# ENV POETRY_HTTP_BASIC_LABAI_PASSWORD=$POETRY_HTTP_BASIC_LABAI_PASSWORD
# ENV POETRY_HTTP_BASIC_LABAI_USERNAME=$POETRY_HTTP_BASIC_LABAI_USERNAME
# RUN poetry add --source pytorch_gpu torch torchaudio
RUN poetry install --no-root --no-ansi && \
    rm -rf ~/.cache/pypoetry/cache ~/.cache/pip /tmp/poetry_cache
# FROM python:3.11-slim-bookworm
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

# RUN apt-get update && apt-get install -y --no-install-recommends \
#     curl \
#     wget \
#     ca-certificates \
#     && wget -q https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb \
#     && dpkg -i cuda-keyring_1.1-1_all.deb \
#     && apt-get update && apt-get install -y --no-install-recommends cudnn9 libcublas-12-4 \
#     && apt-get purge -y --auto-remove wget \
#     && apt-get clean \
#     && rm -rf /var/lib/apt/lists/* \
#     && rm -f cuda-keyring_1.1-1_all.deb
RUN apt-get update -y && apt-get install -y python3.11 python3.11-venv \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HOME=/app \
    XDG_CACHE_HOME=/app/.cache \
    XDG_CONFIG_HOME=/app/.config \
    MPLCONFIGDIR=/app/.config/matplotlib \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN groupadd -r -g 1000 appuser && \
    useradd -r -u 1000 -g appuser -d /app -s /bin/sh appuser && \
    mkdir -p /app/.cache /app/.config /app/.local \
    /app/tts_model /app/stt_model && \
    chown -R appuser:appuser /app

COPY --from=builder --chown=appuser:appuser ${VIRTUAL_ENV} ${VIRTUAL_ENV}

RUN ln -sf /usr/bin/python3.11 /app/.venv/bin/python \
    && ln -sf /usr/bin/python3.11 /app/.venv/bin/python3 \
    && ln -sf /usr/bin/python3.11 /app/.venv/bin/python3.11

COPY --chown=appuser:appuser api/ ./api/
COPY --chown=appuser:appuser speaker_samples/ ./speaker_samples/
COPY --chown=appuser:appuser yandex/ ./yandex/
COPY --chown=appuser:appuser cloudapi/ ./cloudapi/

ENV PYTHONUNBUFFERED=1

USER appuser

# Expose ports for both services
EXPOSE 5000 50051

# Run both FastAPI and gRPC servers
ENTRYPOINT ["python", "-u", "-m", "api.run_servers"]