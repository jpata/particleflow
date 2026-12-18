#!/bin/bash -l
set -euo pipefail

source_dir=$1
work=$2
driver_python=$3
action=$4
module load cray-python/3.11.7
cd "$source_dir"
export PYTHONPATH=$source_dir PYTHONDONTWRITEBYTECODE=1
export X509_USER_PROXY="${X509_USER_PROXY:-$HOME/x509-cms-2048}"

report_memory() {
    local group path peak
    group=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
    for path in "/sys/fs/cgroup$group" "/sys/fs/cgroup${group%/*}"; do
        if [[ -r "$path/memory.peak" ]]; then
            read -r peak < "$path/memory.peak"
            echo "Cgroup memory peak ($path): $peak bytes"
        fi
    done
}
trap report_memory EXIT
if [[ $action == run ]]; then
    "$driver_python" -u lumi-gen/idea_handoff.py run "$work" "${SLURM_ARRAY_TASK_ID:-0}"
else
    "$driver_python" -u lumi-gen/idea_handoff.py finish "$work"
fi
