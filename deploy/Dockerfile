# Build from the repo root: docker build -f deploy/Dockerfile .
# Lightsail instances are x86, so the platform is pinned (also correct when built on an ARM laptop).
FROM --platform=linux/amd64 python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 \
    PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
# --no-editable installs the package into site-packages, so the open-data directory below lives
# inside the installed package (the app's default export directory).
RUN uv sync --frozen --no-dev --no-editable

COPY alembic.ini ./
COPY migrations ./migrations

# Bake the embedding model into the image so the first scan never downloads anything.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5')"
# From here on the model loads from the cache only: no Hugging Face hub calls at runtime
# (FastEmbedder passes local_files_only=True when HF_HUB_OFFLINE=1).
ENV HF_HUB_OFFLINE=1

# Non-root user. /app/data holds CLI working files (compose mounts a volume there); the open-data
# directory is a compose volume too, so both are created and owned by this user in the image, as
# is the model cache (fastembed may write lock files there).
RUN useradd --create-home --uid 1000 ib \
    && OPEN_DATA="$(python -c 'import ingredientsbuddy.web.app as a, pathlib; print(pathlib.Path(a.__file__).parent / "static" / "open-data")')" \
    && mkdir -p "$OPEN_DATA" /app/data \
    && chown -R ib:ib "$OPEN_DATA" /app/data /opt/fastembed
USER ib

EXPOSE 8000
# Single worker: the admin CSRF token is per-process. --no-access-log: client IPs are never logged.
# create_app is a factory. --forwarded-allow-ips=* is safe only because Caddy is the sole way in.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn ingredientsbuddy.web.app:create_app --factory --host 0.0.0.0 --port 8000 --workers 1 --no-access-log --proxy-headers --forwarded-allow-ips='*'"]
