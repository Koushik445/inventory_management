# =============================================================================
# Dockerfile — RL Inventory Training Container
# =============================================================================
# Builds a self-contained image with all training dependencies.
# The MLflow tracking server runs separately (see docker-compose.yml).
#
# Build:   docker build -t rl-inventory:latest .
# Run:     docker run --rm -v $(pwd)/results:/app/results rl-inventory:latest
# =============================================================================

FROM python:3.11-slim

# ── System deps ───────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies (layer-cached) ────────────────────────────────────────
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────────────────────────────────────
COPY . .

# ── Create output directories ─────────────────────────────────────────────────
RUN mkdir -p logs results models

# ── Environment variables ─────────────────────────────────────────────────────
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MLFLOW_TRACKING_URI=http://mlflow-server:5001

# ── Default command: train with DQN + MLflow ──────────────────────────────────
CMD ["python", "train.py", "--device", "cpu"]
