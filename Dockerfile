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
RUN uv sync --locked --no-dev --no-install-project --no-cache

# A C compiler for torch.compile (Triton builds its kernel launchers with it; ENGINE.compile)
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*

# Code, configs and the split file (data, outputs and .env are excluded, see .dockerignore)
COPY . .
# Readable by any user (the container runs as the host user; files keep their host modes, e.g. 600 under umask 077)
RUN find /app -path /app/.venv -prune -o -exec chmod a+rX {} +

# The host UID has no /etc/passwd entry in here: give it a writable home and a name (monai calls getpass.getuser())
ENV HOME=/tmp \
    USER=trainer \
    PATH_HTC_RESULTS=/app/outputs/htc_results

ENTRYPOINT ["python", "train.py"]
CMD ["--gpus", "0"]
