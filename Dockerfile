# latest.yml builds a release with main's newer value of the same line (name, major, minor and suffix).
ARG PYTHON_IMAGE=python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
FROM ${PYTHON_IMAGE}

LABEL org.opencontainers.image.source="https://github.com/chodeus/lama-sidecar"
LABEL org.opencontainers.image.description="Full-resolution LaMa inpainting sidecar for CHUB retexting"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /app

# Unbuffered stdout so `docker logs` is immediate; no .pyc writes (code dir is
# root-owned and the runtime user is non-root).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# CPU-only torch — keeps the image ~1.5GB instead of ~5GB with CUDA.
# renovate: datasource=pypi depName=torch
ARG TORCH_VERSION=2.16.0
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
# Echoing BUILD_DAY, the day that CI passes, runs this layer and the next again when the day changes. Without it the build
# cache keeps their unpinned packages as they were first installed. The torch layer above does not depend on it.
ARG BUILD_DAY
RUN echo "python packages as of ${BUILD_DAY}" \
    && pip install --no-cache-dir -r requirements.txt

# Upgrade setuptools and pip LAST so no earlier pip step reinstalls the base image's older,
# vulnerable copies. Floors, not pins.
RUN pip install --no-cache-dir --upgrade 'setuptools>=82.0.1' 'pip>=26.3' \
    && python -c "import setuptools, sys; assert tuple(map(int, setuptools.__version__.split('.')[:2])) >= (78, 1), setuptools.__version__"

# curl for the model download in entrypoint.sh. Upgrade first: the pinned base lags trixie-security, which Trivy fails on.
# Below the pip layers, so a new BUILD_DATE does not run them again: echoing it runs this layer again on each build that passes a new one.
ARG BUILD_DATE
RUN echo "packages as of ${BUILD_DATE}" \
    && apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY app.py lama.py big_lama.py weights.py regions.py detect.py upscale.py entrypoint.sh ./
RUN chmod +x entrypoint.sh

# Run as non-root by default. 99:100 = nobody:users on Unraid; the IDs are
# numeric so the image stays portable. Pre-create /models owned by that user so
# the model download works even without a bind mount.
RUN mkdir -p /models && chown 99:100 /models
USER 99:100

ENV LAMA_MODEL_PATH=/models/big-lama.pt
# 8418 by default — 8080 collides with qBittorrent on most Unraid setups.
ENV PORT=8418
EXPOSE 8418

# 300s start period: first run downloads the ~200MB model, which can easily
# exceed 90s on slow links — don't mark the container unhealthy while it does.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT:-8418}/health" || exit 1

ENTRYPOINT ["./entrypoint.sh"]
