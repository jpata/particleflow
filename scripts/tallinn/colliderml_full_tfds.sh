#!/bin/bash
#SBATCH --job-name=cml_full_tfds
#SBATCH --partition=main
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --output=logs_slurm/cml_full_tfds_%A_%a.out

# Build one configuration of a ColliderML full dataset (tracks, clusters, tracker and calorimeter hits)
# from converted Parquet. The array task ID is the TFDS configuration (1-10).
#
# Usage: sbatch --array=1-10 scripts/tallinn/colliderml_full_tfds.sh BUILDER POST_DIR TFDS_DIR
#   BUILDER   builder path, e.g. mlpf/heptfds/colliderml_full/ttbar
#   POST_DIR  directory with the converted Parquet files of one sample
#   TFDS_DIR  TFDS data root that receives <dataset>/<config>/<version>

set -euo pipefail

BUILDER="$1"
POST_DIR="$2"
TFDS_DIR="$3"
CONFIG="${SLURM_ARRAY_TASK_ID:?submit as a job array; the task ID is the TFDS configuration}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="$(pwd)/.venv/bin:${PATH}"
export PYTHONPATH="$(pwd)"
export PYTHONDONTWRITEBYTECODE=1
export KERAS_BACKEND=torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

WORK="/scratch/local/${USER}/cml_full_tfds_${SLURM_JOB_ID}_${CONFIG}"
mkdir -p "${WORK}" "${TFDS_DIR}"
trap 'rm -rf "${WORK}"' EXIT
export TMPDIR="${WORK}"

echo "$(date) $(hostname): building ${BUILDER} config ${CONFIG} from ${POST_DIR}"
tfds build "${BUILDER}" --config "${CONFIG}" --data_dir "${WORK}/tfds" --manual_dir "${POST_DIR}" --overwrite
python3 -c 'import shutil,sys; shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)' "${WORK}/tfds" "${TFDS_DIR}"
du -sh "${WORK}/tfds"
echo "$(date): done"
