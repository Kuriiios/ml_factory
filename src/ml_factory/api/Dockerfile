FROM python:3.12-slim

# Copy the uv binary
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Optimize for Docker
ENV UV_COMPILE_BYTECODE=1
ENV PYTHONUNBUFFERED=1
# Tell uv to create the virtual environment right in the app folder
ENV UV_PROJECT_ENVIRONMENT=/app/.venv

# 1. Install dependencies first (better caching)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# 2. Copy the code
COPY . .

# 3. Final sync
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# 6. Exposition du port (optionnel mais recommandé pour la clarté)
EXPOSE ${FASTAPI_PORT:-8000}


# 4. Use 'uv run' to execute. 
# This is much safer than relying on manual PATH manipulation.
CMD uv run uvicorn src.ml_factory.api.main:app --host 0.0.0.0 --port ${FASTAPI_PORT:-8000}