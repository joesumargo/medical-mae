# Training image for medical-mae. The CUDA 12.8 runtime comes with the PyTorch wheels, so a plain Python
# base image is enough; the host only needs the NVIDIA driver and the NVIDIA Container Toolkit.
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first (cached layer), exactly as pinned in uv.lock
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Code, configs and the split file (data, outputs and .env are excluded, see .dockerignore)
COPY . .

ENTRYPOINT ["python", "train.py"]
CMD ["--gpus", "0"]
