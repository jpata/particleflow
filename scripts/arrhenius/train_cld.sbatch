#!/bin/bash
#SBATCH --job-name=cld-hit
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${ARRHENIUS_WORK_DIR:?Set ARRHENIUS_WORK_DIR to an absolute path on project storage}"
export ARRHENIUS_WORK_DIR
export MLPF_GH200_ENV="${MLPF_GH200_ENV:-$ARRHENIUS_WORK_DIR/venv}"
export MLPF_CLD_DATA_DIR="${MLPF_CLD_DATA_DIR:-$ARRHENIUS_WORK_DIR/tfds}"
source scripts/empireai/environment.sh
if [[ $(uname -m) != aarch64 || ! -x "$MLPF_GH200_ENV/bin/python3" ]]; then
  echo "Run on an Arrhenius GPU node after installing the ARM environment." >&2
  exit 1
fi

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$ARRHENIUS_WORK_DIR/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ARRHENIUS_WORK_DIR/triton}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ARRHENIUS_WORK_DIR/matplotlib}"
export COMET_MODE=${COMET_MODE:-DISABLED}
scenario=${ARRHENIUS_SCENARIO:-configs/training/scenarios/cld_gh200_tracker_calo_10k.yaml}

# A configuration-only dry run does not require the dataset.
dry_run=false
for arg in "$@"; do
  if [[ $arg == --dry-run ]]; then dry_run=true; fi
done
if ! "$dry_run" && [[ ! -r "$MLPF_CLD_DATA_DIR/cld_edm_ttbar_full/1/1.0.0/dataset_info.json" ]]; then
  echo "Missing CLD ttbar TFDS configuration 1 under $MLPF_CLD_DATA_DIR" >&2
  exit 1
fi

exec python3 scripts/training/run_scenario.py \
  --scenario "$scenario" --platform configs/training/platforms/arrhenius_gh200.yaml "$@"
