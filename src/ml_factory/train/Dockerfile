# --- Stage 1: Builder ---
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./

# Install dependencies into a virtual env
RUN uv sync --frozen --no-dev

# --- Stage 2: Final Image ---
FROM python:3.12-slim
WORKDIR /app

# 1. Copy the virtual environment from builder
COPY --from=builder /app/.venv /app/.venv

# 2. Copy BOTH the train script AND the services folder
# We copy the parent directory contents so 'services' and 'train' are siblings
COPY src/ml_factory/train/services /app/services
COPY src/ml_factory/train /app/train
COPY data/01_raw/iris_test.csv /app/train/iris_test.csv

# 3. Environment setup
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"
# This tells Python to look in /app when you type "from services..."
ENV PYTHONPATH=/app

# 4. Run from the directory where train.py lives
WORKDIR /app/train
CMD ["python", "train.py"]