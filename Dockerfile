# syntax=docker/dockerfile:1.7
# Multi-target Dockerfile for pdf-to-csv-table-extractor:
#   docker build --target cpu  -t pdf2csv-tables:cpu  .   (default)
#   docker build --target cuda -t pdf2csv-tables:cuda .   (NVIDIA CUDA)
#   docker build --target rocm -t pdf2csv-tables:rocm .   (AMD ROCm)

ARG PYTHON_VERSION=3.14
ARG UV_VERSION=0.13.7
ARG PREWARM_LANGS=en
ARG PREWARM_LAYOUT=1

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------------------
# Target 1: CPU (default, lightweight, zero GPU drivers required)
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS cpu

ARG PREWARM_LANGS=en
ARG PREWARM_LAYOUT=1
COPY --from=uv /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_SYSTEM_PYTHON=1 \
    PDF2CSV_LANG_DIR=/opt/languages

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src ./src

RUN uv pip install --no-cache .

# Pre-warm RapidOCR and layout ONNX models into a world-readable directory so containers run
# cleanly offline AND under arbitrary non-root UIDs (`docker run -u $(id -u):$(id -g)`).
RUN mkdir -p /opt/languages \
    && if [ -n "$PREWARM_LANGS" ]; then pdf2csv-tables languages install $PREWARM_LANGS; fi \
    && if [ "$PREWARM_LAYOUT" = "1" ]; then pdf2csv-tables layout install --variant cpu; fi \
    && chmod -R a+rX /opt/languages

ENTRYPOINT ["pdf2csv-tables"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# Target 2: NVIDIA CUDA (onnxruntime-gpu + CUDA 12.x / cuDNN 9 runtime)
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 AS cuda

ARG PYTHON_VERSION=3.14
ARG PREWARM_LANGS=en
ARG PREWARM_LAYOUT=1
COPY --from=uv /uv /usr/local/bin/uv

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    PDF2CSV_LANG_DIR=/opt/languages

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src ./src

# Let uv provision the requested Python version into a world-readable directory so
# non-root container UIDs (`docker run -u $(id -u):$(id -g)`) can execute `/opt/venv/bin/python`.
RUN uv venv --python "${PYTHON_VERSION}" /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN uv pip install --no-cache . \
    && uv pip uninstall onnxruntime \
    && uv pip install --no-cache "onnxruntime-gpu>=1.18.0" \
    && mkdir -p /opt/languages \
    && if [ -n "$PREWARM_LANGS" ]; then pdf2csv-tables languages install $PREWARM_LANGS; fi \
    && if [ "$PREWARM_LAYOUT" = "1" ]; then pdf2csv-tables layout install --variant all; fi \
    && chmod -R a+rX /opt/python /opt/venv /opt/languages

ENTRYPOINT ["pdf2csv-tables"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# Target 3: AMD ROCm (Linux ROCm + PyTorch ROCm HIP)
# ---------------------------------------------------------------------------
FROM rocm/dev-ubuntu-24.04:7.1-complete AS rocm

ARG PYTHON_VERSION=3.14
ARG PREWARM_LANGS=en
ARG PREWARM_LAYOUT=1
COPY --from=uv /uv /usr/local/bin/uv

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    PDF2CSV_LANG_DIR=/opt/languages

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src ./src

RUN uv venv --python "${PYTHON_VERSION}" /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install core package and PyTorch ROCm 7.1 (powers RapidOCR's Torch HIP engine on AMD GPUs,
# with native Python 3.14 & RDNA 4 / gfx1201 support).
RUN uv pip install --no-cache . \
    && uv pip install --no-cache --index-url https://download.pytorch.org/whl/rocm7.1 torch \
    && mkdir -p /opt/languages \
    && if [ -n "$PREWARM_LANGS" ]; then pdf2csv-tables languages install --engine both $PREWARM_LANGS; fi \
    && if [ "$PREWARM_LAYOUT" = "1" ]; then pdf2csv-tables layout install --variant all; fi \
    && chmod -R a+rX /opt/python /opt/venv /opt/languages

ENTRYPOINT ["pdf2csv-tables"]
CMD ["--help"]
