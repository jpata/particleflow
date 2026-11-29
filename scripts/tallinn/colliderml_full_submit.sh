#!/bin/bash
# Produce a ColliderML full dataset at Tallinn without a local copy of the release:
#   1. one array task per shard streams the source tables from the Hugging Face Hub and converts them,
#   2. ten array tasks build the TFDS configurations once every shard is converted.
# The converted Parquet in POST_DIR is only an intermediate: delete it after checking the datasets.
#
# Usage: scripts/tallinn/colliderml_full_submit.sh [--shards A-B] [--concurrent N] [--configs LIST] SAMPLE BUILDER POST_DIR TFDS_DIR
# Example:
#   scripts/tallinn/colliderml_full_submit.sh ttbar_pu0 mlpf/heptfds/colliderml_full/ttbar \
#     /local/$USER/mlpf/colliderml/tmp_post/ttbar_pu0 /local/$USER/mlpf/colliderml/tfds
# Rerun the same command to retry failed shards; finished shards exit immediately.

set -euo pipefail

SHARDS="0-999"
CONCURRENT=100
CONFIGS="1-10"
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --shards) SHARDS="$2"; shift 2 ;;
    --concurrent) CONCURRENT="$2"; shift 2 ;;
    --configs) CONFIGS="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
if [ $# -ne 4 ]; then
  sed -n '2,11p' "$0" >&2
  exit 2
fi
SAMPLE="$1"; BUILDER="$2"; POST_DIR="$3"; TFDS_DIR="$4"

cd "$(dirname "$0")/../.."
mkdir -p logs_slurm
CONVERT=$(sbatch --parsable --array="${SHARDS}%${CONCURRENT}" scripts/tallinn/colliderml_full_convert.sh "${SAMPLE}" "${POST_DIR}")
TFDS=$(sbatch --parsable --array="${CONFIGS}" --dependency="afterok:${CONVERT}" --kill-on-invalid-dep=yes \
  scripts/tallinn/colliderml_full_tfds.sh "${BUILDER}" "${POST_DIR}" "${TFDS_DIR}")
echo "convert job ${CONVERT} (shards ${SHARDS}), tfds job ${TFDS} (configs ${CONFIGS})"
