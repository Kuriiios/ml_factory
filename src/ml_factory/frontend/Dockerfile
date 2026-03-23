FROM python:3.12-slim

# 1. Get uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# 2. Environment setup
ENV UV_COMPILE_BYTECODE=1
ENV PYTHONUNBUFFERED=1
# Force uv to use a local venv in /app
ENV UV_PROJECT_ENVIRONMENT=/app/.venv

# 3. Install dependencies 
# (Make sure pyproject.toml is in the root context)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# 4. Copy the source code
COPY . .

# 5. Final sync to make sure the project and its scripts are ready
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# 6. Run Streamlit using uv run
# Note: Adjust the path 'src/ml_factory/frontend/app.py' to your actual entry point
CMD ["uv", "run", "streamlit", "run", "src/ml_factory/frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0"]