#!/usr/bin/env bash
# Use the shared 365 GeV event cards with the established CLIC detector chain.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
generator="$repo/mlpf/data/key4hep/gen"
config=${CONFIG_DIR:-$generator/clic}
sample=${1:?Usage: key4hep_clic_365.sh PROCESS SEED}
seed=${2:?Set a random seed}
events=${NEV:-10}
work=${WORKDIR:?Set an empty WORKDIR}
out=${OUTDIR:?Set OUTDIR}

case "$sample" in
    p8_ee_ttbar_ecm365|p8_ee_WW_fullhad_ecm365|p8_ee_qq_ecm365) ;;
    *) printf 'Unsupported CLIC 365 GeV sample: %s\n' "$sample" >&2; exit 2 ;;
esac

mkdir -p "$work" "$out/$sample/root"
work=$(realpath "$work")
out=$(realpath "$out")
config=$(realpath "$config")
cd "$work"
[[ -z $(ls -A) ]] || { echo 'WORKDIR must be empty' >&2; exit 1; }
source "$generator/setup.sh"
source "$generator/stage_logging.sh"
key4hep_write_manifest software.txt

cp -R "$config/CLICPerformance/clicConfig" "$work/clicConfig"
export PYTHONPATH="$config/CLICPerformance${PYTHONPATH:+:$PYTHONPATH}"
run_stage generation bash "$generator/generators/generate_events.sh" "$sample" "$seed" "$events" fccee
cat generation.software.txt >> software.txt
run_stage simulation ddsim -I out.hepmc -N "$events" -O out_SIM.root \
    --random.enableEventSeed --random.seed "$seed" \
    --compactFile "$K4GEO/CLIC/compact/CLIC_o3_v14/CLIC_o3_v14.xml" \
    --steeringFile "$work/clicConfig/clic_steer.py"
(
    cd "$work/clicConfig"
    run_stage reconstruction k4run "$config/clicRec_e4h_input.py" --gaudi-input "$work/out_SIM.root" \
        --gaudi-output "$work/out_RECO.root" --num-events -1
)

output="$out/$sample/root/reco_${sample}_${seed}.root"
cp "$work/out_RECO.root" "$output.partial"
mv "$output.partial" "$output"
cp "$work/software.txt" "${output%.root}.software.txt"
