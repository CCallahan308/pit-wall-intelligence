# Pit Wall Intelligence API -- production-shaped container.
#
# Build:
#   docker build -t pitwall-api -f api/Dockerfile .
# Run:
#   docker run -p 8000:8000 -v $(pwd)/data/processed:/app/data/processed pitwall-api
# Healthcheck:
#   curl http://localhost:8000/health
#
# The container mounts data/processed/ for the joblib models. In production
# you'd publish those to S3/GCS and pull at start-time. For portfolio scale
# the volume mount is enough.

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_PYTHON=python3.11 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# uv.lock is revision 3, which uv 0.4.x cannot read; pin a uv that can.
RUN pip install --no-cache-dir uv==0.11.32

# Layer 1: third-party deps, installed exactly as locked in uv.lock
# (--locked fails the build if the lock is stale). Runtime deps only: no dev
# extras, no dev dependency group. Copying only the manifests keeps this layer
# cached until the lock changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Layer 2: the pitwall package. Installed editable on purpose:
# pitwall.config derives PROJECT_ROOT (and so data/processed, where the joblib
# models are mounted) from the source file location, so it must stay /app/src
# rather than be copied into site-packages.
COPY src/ ./src/
RUN uv sync --locked --no-dev

# Layer 3: the API code
COPY api/ ./api/

# Models live in data/processed (mounted at run-time). pitwall.config creates
# data/* and cache/ on import, so the runtime user must own them.
RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /app/data/raw /app/data/interim /app/data/processed /app/cache \
    && chown -R app:app /app/data /app/cache

# Do not run the service as root.
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health',timeout=3); sys.exit(0)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
