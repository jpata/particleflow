#!/bin/bash
# Submit the input normalization statistics of the 1M-event Key4hep datasets (docs/datasets/key4hep-1m.md):
# one Slurm job per detector and view. The track/cluster (*_pf) jobs read every train event. The general
# (*_full) jobs read 1000 evenly spaced train events per configuration and cover tracks, clusters, tracker
# hits and calorimeter hits.
#
#   bash scripts/tallinn/input_normalization_stats_key4hep_1m.sh            # all four detectors
#   bash scripts/tallinn/input_normalization_stats_key4hep_1m.sh cld idea   # a subset
#
# Each job writes mlpf/model/input_normalization_stats/<dataset>_<version>.yaml in this checkout.
# Set STORAGE_ROOT, or <DETECTOR>_TFDS for one detector, if the datasets are elsewhere.
# Set VIEWS=pf or VIEWS=full to submit one view only.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

STORAGE_ROOT=${STORAGE_ROOT:-/local/joosep/mlpf}
FULL_VERSION=1.2.0
VIEWS=${VIEWS:-pf full}
FULL_EVENTS_PER_BUILD=${FULL_EVENTS_PER_BUILD:-1000}
declare -A PF_VERSION=([cld]=3.5.0 [clic]=3.5.0 [ild]=0.4.0 [idea]=0.6.0)
declare -A TFDS=(
    [cld]=${CLD_TFDS:-$STORAGE_ROOT/cld/v1.4.0/events_1000000/tfds}
    [clic]=${CLIC_TFDS:-$STORAGE_ROOT/clic/v1.4.0/events_1000000_ecm365/tfds}
    [ild]=${ILD_TFDS:-$STORAGE_ROOT/ild/v1.4.0/events_1000000/tfds}
    [idea]=${IDEA_TFDS:-$STORAGE_ROOT/idea/v1.4.0/events_200000/tfds}
)

mkdir -p logs_slurm
job=scripts/tallinn/input_normalization_stats.sh
resources=(--nodes=1 --ntasks-per-node=32 --time=04:00:00)
detectors=("$@")
[[ $# -gt 0 ]] || detectors=(cld clic ild idea)
for detector in "${detectors[@]}"; do
    data=${TFDS[$detector]:?Unknown detector $detector}
    [[ -d $data ]] || { echo "No TFDS directory $data" >&2; exit 1; }
    if [[ " $VIEWS " == *" pf "* ]]; then
        sbatch "${resources[@]}" --job-name="norm_${detector}_pf" "$job" "$detector" "${PF_VERSION[$detector]}" "$data"
    fi
    if [[ " $VIEWS " == *" full "* ]]; then
        sbatch "${resources[@]}" --job-name="norm_${detector}_full" "$job" "${detector}_full" "$FULL_VERSION" "$data" \
            --max-events-per-build "$FULL_EVENTS_PER_BUILD"
    fi
done
