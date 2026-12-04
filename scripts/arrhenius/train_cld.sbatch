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
export MLPF_CLD_DATA_DIR="${MLPF_CLD_DATA_DIR:-$ARRHENIUS_WORK_DIR/tfds}"
image=${ARRHENIUS_IMAGE:-$ARRHENIUS_WORK_DIR/images/particleflow-gh200-cu128.sif}
if [[ $(uname -m) != aarch64 || ! -r "$image" ]]; then
  echo "Run on an Arrhenius GPU node with a readable ARM64 SIF: $image" >&2
  exit 1
fi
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

scratch=$(mktemp -d "${SLURM_TMPDIR:-/var/tmp}/mlpf-cld.XXXXXX")
energy_pid=
stop_energy() {
  if [[ -n $energy_pid ]]; then
    kill -TERM "$energy_pid" 2>/dev/null || true
    wait "$energy_pid" || echo "GPU energy logging did not exit cleanly." >&2
    energy_pid=
  fi
}
cleanup() {
  stop_energy
  rm -rf -- "$scratch"
}
trap cleanup EXIT

if ! "$dry_run"; then
  mkdir -p "$ARRHENIUS_WORK_DIR/energy"
  energy_csv="$ARRHENIUS_WORK_DIR/energy/gpu-energy-${SLURM_JOB_ID:-interactive}-$(date -u +%Y%m%dT%H%M%S)-$$.csv"
  /usr/bin/python3 scripts/arrhenius/gpu_energy.py --scope training "$energy_csv" &
  energy_pid=$!
  for ((attempt=0; attempt<100; attempt++)); do
    if [[ -s $energy_csv ]] || ! kill -0 "$energy_pid" 2>/dev/null; then break; fi
    sleep 0.1
  done
  if [[ -s $energy_csv ]]; then
    echo "GPU energy log: $energy_csv"
  else
    echo "GPU energy baseline was not recorded before training." >&2
    stop_energy
  fi
fi

# Preserve device selection and job metadata across --cleanenv.
for key in CUDA_VISIBLE_DEVICES SLURM_JOB_ID SLURM_JOB_NAME SLURM_ARRAY_JOB_ID SLURM_ARRAY_TASK_ID            SLURM_GPUS_PER_TASK SLURM_GPUS_ON_NODE SLURM_GPUS_PER_NODE SLURM_CPUS_PER_TASK; do
  if [[ -v $key ]]; then export "APPTAINERENV_$key=${!key}"; fi
done
export APPTAINERENV_PYTHONPATH="$PWD"
export APPTAINERENV_ARRHENIUS_WORK_DIR="$ARRHENIUS_WORK_DIR"
export APPTAINERENV_MLPF_CLD_DATA_DIR="$MLPF_CLD_DATA_DIR"
echo "ParticleFlow image: $image"
apptainer exec --nv --cleanenv --bind /nobackup/proj/disk:/nobackup/proj/disk \
  --bind "$scratch:/runtime" --pwd "$PWD" \
  --env "XDG_CACHE_HOME=/runtime/cache,TORCHINDUCTOR_CACHE_DIR=/runtime/inductor,TRITON_CACHE_DIR=/runtime/triton,MPLCONFIGDIR=/runtime/matplotlib" \
  --env "OMP_NUM_THREADS=${OMP_NUM_THREADS:-4},MKL_NUM_THREADS=${MKL_NUM_THREADS:-4},COMET_MODE=${COMET_MODE:-DISABLED}" \
  "$image" python3 scripts/training/run_scenario.py \
  --scenario "$scenario" --platform configs/training/platforms/arrhenius_gh200.yaml "$@"
