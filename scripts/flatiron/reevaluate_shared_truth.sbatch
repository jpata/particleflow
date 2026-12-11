#!/bin/bash
set -euo pipefail

repo_root=$1
manifest_list=$2
step_interval=$3
gpus=$4
task_index=${SLURM_ARRAY_TASK_ID:?This script must run as a Slurm array}
mapfile -t manifests < "$manifest_list"
manifest=${manifests[task_index]:?No manifest for this array task}

export MLPF_REPO_ROOT="$repo_root"
exec bash "$repo_root/scripts/flatiron/batch_python.sh" scripts/training/reevaluate_manifest.py \
    "$manifest" --shared-truth --step-interval "$step_interval" --gpus "$gpus"
