FROM ghcr.io/astral-sh/uv:0.9.5 AS uv
FROM python:3.11-slim-bookworm

COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates g++ libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 jovyan

WORKDIR /opt/particleflow
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

COPY particleflow_spec.yaml ./
COPY mlpf ./mlpf
COPY deploy/cern-ml/smoke.py deploy/cern-ml/validation_report.py deploy/cern-ml/long_run.py deploy/cern-ml/full_comparison.py deploy/cern-ml/export_eos.py ./deploy/cern-ml/

ENV HOME=/home/jovyan \
    PATH="/opt/particleflow/.venv/bin:${PATH}" \
    PYTHONPATH=/opt/particleflow \
    PYTHONUNBUFFERED=1 \
    KERAS_BACKEND=torch
USER jovyan
