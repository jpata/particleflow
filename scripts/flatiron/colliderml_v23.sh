#!/bin/bash
#SBATCH --job-name=colliderml_v23
#SBATCH --partition=genx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-12:00:00
#SBATCH --output=logs_slurm/colliderml_v23_%j.out
#SBATCH --error=logs_slurm/colliderml_v23_%j.err
#SBATCH --export=NONE

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -x .venv/bin/python || ! -f scripts/flatiron/colliderml_v23.py ]]; then
    echo "Run from the particleflow checkout with an existing .venv." >&2
    exit 2
fi

export PYTHONPATH="$PWD"
export KERAS_BACKEND=torch
export PATH="/usr/bin:/bin:${PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    workspace="${1:?usage: sbatch --array=1-10%2 colliderml_v23.sh WORKSPACE [OPTIONS]}"
    shift
    set -- "$workspace" "$SLURM_ARRAY_TASK_ID" "$@"
fi

exec .venv/bin/python -u scripts/flatiron/colliderml_v23.py --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
