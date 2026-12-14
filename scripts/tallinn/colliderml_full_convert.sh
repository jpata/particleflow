#!/bin/bash
#SBATCH --job-name=cml_full_convert
#SBATCH --partition=main
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=logs_slurm/cml_full_convert_%A_%a.out

# Convert one ColliderML shard without a local copy of the release: download the shard's four
# source tables from the Hugging Face Hub to node-local scratch, convert them to MLPF Parquet
# (PF targets and the full view), and delete the source tables.
#
# Usage: sbatch --array=0-999%100 scripts/tallinn/colliderml_full_convert.sh SAMPLE POST_DIR
#   SAMPLE    release sample, e.g. ttbar_pu0
#   POST_DIR  directory for the converted Parquet files
# The array task ID is the shard index. Current readable output shards are skipped.

set -euo pipefail

SAMPLE="$1"
POST_DIR="$2"
SHARD="${SLURM_ARRAY_TASK_ID:?submit as a job array; the task ID is the shard index}"
TOTAL="${COLLIDERML_SHARDS:-1000}"
REPO="CERN/ColliderML-Release-1"
# productions.colliderml.source_revision in particleflow_spec.yaml
REVISION="${COLLIDERML_REVISION:-64c3d2f112df3d5d20979d22da7cfdff13e10c4b}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON="$(pwd)/.venv/bin/python"
export PYTHONPATH="$(pwd)"
export PYTHONDONTWRITEBYTECODE=1
export KERAS_BACKEND=torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

NAME=$(printf 'train-%05d-of-%05d.parquet' "${SHARD}" "${TOTAL}")
# Keep the clustered columns compatible with existing shards in this full-view production.
if [ -s "${POST_DIR}/${NAME}" ] && "${PYTHON}" -c \
  'import sys; from mlpf.data.colliderml.postprocessing import _parquet_usable; sys.exit(not _parquet_usable(sys.argv[1], assignment="majority_energy", merge_policy="any"))' \
  "${POST_DIR}/${NAME}"; then
  echo "${POST_DIR}/${NAME} is current, nothing to do"
  exit 0
fi

WORK="/scratch/local/${USER}/cml_full_${SLURM_JOB_ID}_${SHARD}"
mkdir -p "${WORK}/src" "${POST_DIR}"
trap 'rm -rf "${WORK}"' EXIT
export TMPDIR="${WORK}"
export HF_TOKEN="${HF_TOKEN:-$(cat "${HOME}/.cache/huggingface/token" 2>/dev/null || true)}"
export HF_HOME="${WORK}/hf"

echo "$(date) $(hostname): downloading ${SAMPLE} shard ${SHARD} at revision ${REVISION}"
"${PYTHON}" - "${REPO}" "${REVISION}" "${SAMPLE}" "${NAME}" "${WORK}/src" <<'EOF'
import sys
import time

from huggingface_hub import hf_hub_download

repo, revision, sample, name, root = sys.argv[1:]
for obj in ("particles", "tracks", "calo_hits", "tracker_hits"):
    table = f"{sample}_{obj}"
    for attempt in range(1, 6):
        try:
            # The converter expects <root>/<table>/data/<table>/<shard>, the layout of the release download.
            path = hf_hub_download(repo, f"data/{table}/{name}", repo_type="dataset", revision=revision, local_dir=f"{root}/{table}")
            print(path, flush=True)
            break
        except Exception as exc:  # noqa: BLE001 - any network failure is retried, the last one is raised
            if attempt == 5:
                raise
            print(f"attempt {attempt} failed for {table}: {exc!r}; retrying", flush=True)
            time.sleep(60 * attempt)
EOF
du -sh "${WORK}/src"

echo "$(date): converting"
"${PYTHON}" -m mlpf.data.colliderml.postprocessing \
  --input "${WORK}/src" \
  --sample "${SAMPLE}" \
  --outpath "${POST_DIR}" \
  --shards 0:1 \
  --algorithm clue \
  --clue-preset "${SAMPLE##*_}" \
  --assignment majority_energy \
  --merge-policy any
ls -l "${POST_DIR}/${NAME}"
echo "$(date): done"
