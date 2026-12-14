#!/bin/bash
set -euo pipefail

scenario=${1:?scenario required}
platform=${2:?platform required}
[[ ${3:-} == --repo-root ]]
cd "${4:?repository required}"
export PYTHONPATH="$PWD"
export KERAS_BACKEND=torch
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
# Use the existing Tallinn environment from this isolated checkout.
export UV_PROJECT_ENVIRONMENT="$(git rev-parse --path-format=absolute --git-common-dir)/../.venv"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
uv run --no-sync python3 scripts/tallinn/maia_attention_set.py "$scenario" "$platform" "${SLURM_ARRAY_TASK_ID:?array index required}"
