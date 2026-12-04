#!/bin/bash
#SBATCH --job-name=cld-arm-sif
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
test "$(uname -m)" = aarch64
: "${ARRHENIUS_WORK_DIR:?Set the project storage directory}"
repo=$PWD
work=$(realpath "$ARRHENIUS_WORK_DIR")
image_dir="$work/images"
image="$image_dir/particleflow-gh200-cu128.sif"
test ! -e "$image"
mkdir -p "$image_dir"
evidence="$image_dir/build-${SLURM_JOB_ID:-interactive}"
mkdir -p "$evidence"
sha256sum scripts/arrhenius/gh200-training.def envs/empireai-gh200/{pyproject.toml,uv.lock} > "$evidence/inputs.sha256"

# Never unpack the image or wheel cache on quota-limited project storage.
scratch=$(mktemp -d "${SLURM_TMPDIR:-/var/tmp}/mlpf-sif.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch"/{apptainer-cache,apptainer-tmp,runtime}
export APPTAINER_CACHEDIR="$scratch/apptainer-cache" APPTAINER_TMPDIR="$scratch/apptainer-tmp"
df -hT "$scratch" "$image_dir"
apptainer --version
candidate="${ARRHENIUS_IMAGE_CANDIDATE:-$image_dir/.particleflow-gh200-cu128-${SLURM_JOB_ID:-$$}.sif}"
if [[ -n ${ARRHENIUS_IMAGE_CANDIDATE:-} ]]; then
  candidate=$(realpath "$candidate")
  test "$(dirname "$candidate")" = "$image_dir"
  test -s "$candidate"
  echo "Testing existing candidate: $candidate"
else
  test ! -e "$candidate"
  apptainer build "$candidate" scripts/arrhenius/gh200-training.def
fi

project=/nobackup/proj/disk
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
container=(apptainer exec --nv --cleanenv --bind "$project:$project" --bind "$scratch/runtime:/runtime"
  --pwd "$repo"
  --env "PYTHONPATH=$repo"
  --env "MLPF_CLD_DATA_DIR=${MLPF_CLD_DATA_DIR:-$work/tfds}"
  --env "ARRHENIUS_WORK_DIR=$work"
  --env "XDG_CACHE_HOME=/runtime/cache,TORCHINDUCTOR_CACHE_DIR=/runtime/inductor,TRITON_CACHE_DIR=/runtime/triton,MPLCONFIGDIR=/runtime/matplotlib"
  --env "OMP_NUM_THREADS=4,MKL_NUM_THREADS=4,COMET_MODE=DISABLED"
  "$candidate")
"${container[@]}" python3 -c '
import mlpf.pipeline
import torch
assert torch.cuda.device_count() == 1
assert torch.version.cuda == "12.8"
x = torch.randn(256, 256, device="cuda", requires_grad=True)
(x @ x).square().mean().backward()
assert torch.isfinite(x.grad).all()
torch.cuda.synchronize()
print("CUDA forward/backward OK:", torch.__version__, torch.cuda.get_device_name())
' | tee "$evidence/cuda-smoke.log"

for variant in gh200_1 attention_gh200_1; do
  "${container[@]}" python3 scripts/training/run_scenario.py \
    --scenario configs/training/scenarios/cld_arrhenius_equal_events.yaml \
    --platform configs/training/platforms/arrhenius_gh200.yaml --variant "$variant" \
    --experiments-dir "$evidence/experiments" \
    --set num_steps=2 --set val_freq=2 --set checkpoint_freq=2 \
    --set ntrain=32 --set nvalid=8 --set task_loss_weights.calibration_steps=1 \
    --set benchmark.enabled=false 2>&1 | tee "$evidence/$variant.log"
  grep -q 'VALIDATION | Step=2/2' "$evidence/$variant.log"
done
test ! -e "$image"
mv -T -- "$candidate" "$image"
(cd "$image_dir" && sha256sum "$(basename "$image")" > "$(basename "$image").sha256")
echo "Verified image: $image"
