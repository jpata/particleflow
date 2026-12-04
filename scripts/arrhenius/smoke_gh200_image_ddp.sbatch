#!/bin/bash
#SBATCH --job-name=cld-arm-sif-ddp
#SBATCH --partition=gpu
#SBATCH --gpus=2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
test "$(uname -m)" = aarch64
: "${ARRHENIUS_WORK_DIR:?Set the project storage directory}"
work=$(realpath "$ARRHENIUS_WORK_DIR")
image="$work/images/particleflow-gh200-cu128.sif"
test -s "$image"
evidence="$work/images/ddp-smoke-${SLURM_JOB_ID:-interactive}"
mkdir -p "$evidence"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/var/tmp}/mlpf-sif-ddp.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
repo=$PWD
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Run in a two-GPU Slurm allocation}"
container=(apptainer exec --nv --cleanenv --bind /nobackup/proj/disk:/nobackup/proj/disk
  --bind "$scratch:/runtime" --pwd "$repo"
  --env "PYTHONPATH=$repo"
  --env "MLPF_CLD_DATA_DIR=${MLPF_CLD_DATA_DIR:-$work/tfds}"
  --env "ARRHENIUS_WORK_DIR=$work"
  --env "XDG_CACHE_HOME=/runtime/cache,TORCHINDUCTOR_CACHE_DIR=/runtime/inductor,TRITON_CACHE_DIR=/runtime/triton,MPLCONFIGDIR=/runtime/matplotlib"
  --env "OMP_NUM_THREADS=4,MKL_NUM_THREADS=4,COMET_MODE=DISABLED"
  "$image")
"${container[@]}" python3 -c 'import torch; assert torch.cuda.device_count() == 2; print("Visible CUDA devices:", torch.cuda.device_count())'
for variant in gh200_2 attention_gh200_2; do
  "${container[@]}" python3 scripts/training/run_scenario.py \
    --scenario configs/training/scenarios/cld_arrhenius_equal_events.yaml \
    --platform configs/training/platforms/arrhenius_gh200.yaml --variant "$variant" \
    --experiments-dir "$evidence/experiments" \
    --set num_steps=2 --set val_freq=2 --set checkpoint_freq=2 \
    --set ntrain=32 --set nvalid=8 --set task_loss_weights.calibration_steps=1 \
    --set benchmark.enabled=false 2>&1 | tee "$evidence/$variant.log"
  grep -q 'VALIDATION | Step=2/2' "$evidence/$variant.log"
  grep -q 'Starting training from step 1 to 2 on rank 1 of 2' "$evidence/$variant.log"
done
