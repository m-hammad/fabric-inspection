# One image for the app's services (init-secrets, migrate, seed, web). It runs the finished model
# with ONNX Runtime; PyTorch and TensorFlow are only needed for training and are not in here.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_HTTP_TIMEOUT=300 \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

WORKDIR /app
# Dependencies first (cached unless one of these two files changes), then the code. The mount keeps
# uv's download cache out of the image, which would otherwise hold every package twice.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY README.md alembic.ini ./
COPY migrations ./migrations
COPY config ./config
COPY models ./models
COPY reports ./reports
COPY fabric ./fabric
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

RUN useradd --uid 10001 --create-home app \
    && mkdir -p /app/data/uploads /run/secrets \
    && chown -R app /app/data
USER app

CMD ["fabric", "--help"]
