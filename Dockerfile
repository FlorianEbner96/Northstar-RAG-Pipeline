# syntax=docker/dockerfile:1

# ---- Builder: install dependencies with uv and bake the embedding model ----
FROM ghcr.io/astral-sh/uv:0.13.6-python3.13-trixie-slim AS builder
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/hf

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src/ src/
RUN uv sync --frozen --no-dev

# Download MiniLM at the pinned revision now, so the container never needs the internet.
RUN uv run --no-sync python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41')"

# ---- Runtime: plain Python, the venv, the model, the data ----
FROM python:3.13-slim-trixie
WORKDIR /app
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /opt/hf /opt/hf
COPY data/ data/
COPY reports/ reports/

ENV PATH=/app/.venv/bin:$PATH \
    NORTHSTAR_ROOT=/app \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    PYTHONUNBUFFERED=1

USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import json, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); raise SystemExit(0 if json.load(r)['status'] == 'ok' else 1)"]
CMD ["python", "-m", "northstar_rag", "serve"]
