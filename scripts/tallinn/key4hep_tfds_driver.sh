#!/usr/bin/env bash
#SBATCH --account=hepusers
#SBATCH --partition=main9
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --job-name=key4hep-tfds-driver
#SBATCH --output=logs_slurm/key4hep_tfds_driver_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PATH="$PWD/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export KERAS_BACKEND=torch
exec python3 -m mlpf.snakemake.key4hep_tfds "$@"
