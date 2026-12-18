#!/bin/bash -l
set -euo pipefail

source_dir=$1
work=$2
driver_python=$3
module load cray-python/3.11.7
cd "$source_dir"
export PYTHONPATH=$source_dir PYTHONDONTWRITEBYTECODE=1
export X509_USER_PROXY="${X509_USER_PROXY:-$HOME/x509-cms-2048}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export KERAS_BACKEND=torch

mapfile -t packs < <("$driver_python" -c 'import json,sys; print(*json.load(open(sys.argv[1]))[int(sys.argv[2])], sep="\n")' \
    "$work/largemem-groups.json" "$SLURM_ARRAY_TASK_ID")
if [[ ${#packs[@]} -ne 8 ]]; then
    echo "Expected eight production packs in group $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi

# The transfer step overlaps the CPU allocation and shares the existing
# per-sample upload slots. Its failure leaves local chunks in the buffer.
srun --overlap --exact -N1 -n1 -c2 --mem=2G --hint=nomultithread \
    "$driver_python" -u lumi-gen/clic_380_chunks.py worker "$work" stageout --packs "${packs[@]}" \
    > "$work/logs/stageout-${SLURM_JOB_ID}.log" 2>&1 &
transfer_pid=$!
trap 'kill "$transfer_pid" 2>/dev/null || true' EXIT

pids=()
for pack in "${packs[@]}"; do
    srun --exclusive --exact -N1 -n1 -c16 --mem=96G --hint=nomultithread \
        bash -l "$source_dir/scripts/lumi/clic_chunks.sh" "$source_dir" "$work" "$driver_python" production "$pack" &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done

# Give healthy transfers a short grace period. A later combined stage-out
# allocation drains any chunks still buffered after production is finished.
for ((attempt=0; attempt<60; attempt++)); do
    if ! kill -0 "$transfer_pid" 2>/dev/null; then
        break
    fi
    sleep 15
done
kill "$transfer_pid" 2>/dev/null || true
wait "$transfer_pid" || true
trap - EXIT
exit "$failed"
