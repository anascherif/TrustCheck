# syntax=docker/dockerfile:1.7
# ══════════════════════════════════════════════════════════════
# TrustCheck — production image
#
#   docker build -t trustcheck .
#   docker run --rm -p 8000:8000 --env-file .env trustcheck
#
# Build args:
#   INSTALL_ML=true|false   include PyTorch/diffusers/librosa (default true = full product)
#   TORCH_INDEX_URL         wheel index for torch/torchvision (default: CPU-only builds)
#   INSTALL_FFMPEG=true     ffmpeg for decoding m4a/aac/webm audio and exotic video codecs
# ══════════════════════════════════════════════════════════════

ARG PYTHON_VERSION=3.12
ARG NODE_VERSION=22

# ─── Stage 1: static Next.js export ───────────────────────────
FROM node:${NODE_VERSION}-alpine AS frontend
WORKDIR /src/frontend
ENV NEXT_TELEMETRY_DISABLED=1 \
    CI=1
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm \
    npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build \
    && test -f out/index.html


# ─── Stage 2: Python dependencies in an isolated venv ─────────
FROM python:${PYTHON_VERSION}-slim AS python-deps
ARG INSTALL_ML=true
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_INPUT=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH
RUN python -m venv /opt/venv
WORKDIR /build
COPY requirements.txt requirements-core.txt requirements-ml.txt ./
# torch/torchvision are installed alone from the CPU index (--index-url, not
# --extra-index-url), so application packages always resolve from PyPI.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip setuptools \
    && if [ "$INSTALL_ML" = "true" ]; then \
         pip install "torch>=2.13,<3" "torchvision>=0.28,<1" --index-url "$TORCH_INDEX_URL" \
         && pip install -r requirements.txt ; \
       else \
         pip install -r requirements-core.txt ; \
       fi \
    && pip check


# ─── Stage 3: runtime ─────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS runtime
ARG INSTALL_FFMPEG=true

LABEL org.opencontainers.image.title="TrustCheck" \
      org.opencontainers.image.description="Multi-axis media forensics API and dashboard" \
      org.opencontainers.image.source="https://github.com/anascherif/TrustCheck"

RUN if [ "$INSTALL_FFMPEG" = "true" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends ffmpeg \
        && rm -rf /var/lib/apt/lists/* ; \
    fi \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /home/app

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    HOME=/home/app \
    HF_HOME=/home/app/.cache/huggingface \
    TORCH_HOME=/home/app/.cache/huggingface/torch \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PORT=8000 \
    FORWARDED_ALLOW_IPS=127.0.0.1 \
    WEB_CONCURRENCY=1

COPY --from=python-deps /opt/venv /opt/venv

WORKDIR /app
# Application code (see .dockerignore for what is excluded).
COPY --chown=app:app . /app
COPY --from=frontend --chown=app:app /src/frontend/out /app/frontend/out

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'), timeout=4)" || exit 1

# Proxy headers are honoured only from FORWARDED_ALLOW_IPS (uvicorn reads the
# env var); set it to your reverse proxy's address when deploying behind one.
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port \"${PORT}\" --proxy-headers --no-server-header --timeout-keep-alive 30"]
