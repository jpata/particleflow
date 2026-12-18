#!/usr/bin/env bash
#SBATCH --account=hepusers
#SBATCH --partition=main
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --array=0-2
#SBATCH --job-name=clic380-tfds
#SBATCH --output=logs_slurm/clic380-tfds_%A_%a.log

set -euo pipefail

samples=(ttbar ww_fullhad qq)
index=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array with task IDs 0-2}
[[ $index =~ ^[0-2]$ ]]
sample=${samples[$index]}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 KERAS_BACKEND=torch
export X509_USER_PROXY="${X509_USER_PROXY:-$HOME/x509-cms-2048}"
python=${KEY4HEP_TFDS_PYTHON:-$PWD/.pixi/envs/default/bin/python}
exec "$python" scripts/tallinn/clic_380_tfds.py "$sample" "$@"
