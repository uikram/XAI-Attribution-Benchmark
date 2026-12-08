# CPU image. For GPU, see the comment at the bottom of this file.
FROM python:3.12-slim

# Pillow, matplotlib and OpenCV-style image loading need these at runtime;
# build-essential is only needed while installing, so it is removed afterwards.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 libjpeg62-turbo libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    XAI_PROJECT_ROOT=/app \
    OMP_NUM_THREADS=4

WORKDIR /app

# Dependencies are installed before the source is copied so that editing code
# does not invalidate the (slow) PyTorch layer.
COPY requirements.txt requirements-lock.txt ./
RUN pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-lock.txt \
    && pip install --no-cache-dir "gradio>=4,<7"

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY tests ./tests
RUN pip install --no-cache-dir -e . --no-deps

# data/, artifacts/ and outputs/ are mount points: keeping them out of the
# image means the dataset is downloaded once on the host and model weights and
# figures survive a container rebuild.
RUN mkdir -p /app/data /app/artifacts /app/outputs
VOLUME ["/app/data", "/app/artifacts", "/app/outputs"]

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)" || exit 1

# 0.0.0.0 so the port is reachable from outside the container.
ENTRYPOINT ["xai"]
CMD ["app", "--host", "0.0.0.0", "--port", "7860"]

# ---------------------------------------------------------------------------
# GPU build: swap the base image and the torch install, then rebuild.
#   FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime
# and drop the "--index-url .../cpu" from the torch install line above.
# Run with:  docker run --gpus all ...
# ---------------------------------------------------------------------------
