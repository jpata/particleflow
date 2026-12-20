#!/bin/bash -l
set -euo pipefail

source_dir=$1
work=$2
driver_python=$3
action=$4
pack=${5:-}
module load cray-python/3.11.7
cd "$source_dir"
export PYTHONPATH=$source_dir PYTHONDONTWRITEBYTECODE=1
export X509_USER_PROXY="${X509_USER_PROXY:-$HOME/x509-cms-2048}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export KERAS_BACKEND=torch

# Keep the potentially very verbose detector output compressed with the job's logs.
options=()
log="$work/logs/physics-${SLURM_JOB_ID}.log.gz"
if [[ -n "$pack" ]]; then
    options=(--pack "$pack")
    log="$work/logs/physics-${SLURM_JOB_ID}-pack-$pack.log.gz"
fi
echo "Physics and receipt log: $log"
"$driver_python" -u lumi-gen/clic_380_chunks.py worker "$work" "$action" "${options[@]}" 2>&1 | gzip -1 > "$log"
