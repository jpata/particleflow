# ParticleFlow on Arrhenius GH200

Run these commands from the repository root. Find your GPU allocation with
`projinfo` and use the exact account ending in `-gpu`. Choose a project-storage
directory visible to the login and compute nodes.

```bash
export ARRHENIUS_GPU_ACCOUNT='your-project-gpu-account'
export ARRHENIUS_WORK_DIR=/absolute/path/on/project/storage
mkdir -p "$ARRHENIUS_WORK_DIR"
interactive -A "$ARRHENIUS_GPU_ACCOUNT" -p gpu --gpus 1 -n 1 -c 8 -t 01:00:00
```

On the GPU node, confirm `uname -m` reports `aarch64` and `nvidia-smi` shows
the allocated GH200. The launcher uses the
[Apptainer image](#apptainer-image-for-the-locked-arm-environment) by default,
without a host virtual environment. Set `ARRHENIUS_IMAGE` to use a different
ARM64 SIF. The default image is
`$ARRHENIUS_WORK_DIR/images/particleflow-gh200-cu128.sif`.

Place the complete [CLD ttbar full TFDS configuration 1](https://huggingface.co/datasets/jpata/particleflow/tree/main/tensorflow_datasets/cld/cld_edm_ttbar_full/1/1.0.0)
under `$ARRHENIUS_WORK_DIR/tfds/cld_edm_ttbar_full/1/1.0.0/`, including train
and test shards and metadata. Set `MLPF_CLD_DATA_DIR` to reuse an existing
TFDS root. The [general dataset guide](../../docs/datasets/full.md) describes
the separate tracker-hit and calorimeter-hit inputs.

Run the 20-step smoke in the allocation before submitting a longer job:

```bash
ARRHENIUS_SCENARIO=configs/training/scenarios/cld_gh200_smoke.yaml \
  bash scripts/arrhenius/train_cld.sbatch
```

From the login node and repository root, submit the 10,000-step job. It trains
the HEPTv2 set model on tracker and calorimeter hits, with a global batch of two
and validation plus checkpoints every 2,000 steps. The batch script requests
one GPU without reserving the whole node. The same script accepts
`--continue` to resume a matching incomplete run.

```bash
sbatch -A "$ARRHENIUS_GPU_ACCOUNT" \
  --output="$ARRHENIUS_WORK_DIR/cld-%j.log" scripts/arrhenius/train_cld.sbatch
```

Experiments and checkpoints are stored under `$ARRHENIUS_WORK_DIR/experiments`.
See the [Arrhenius Quick Start](https://user.naiss.se/arrhenius_hpc/quickstart/)
for cluster access, storage and job management.

## ColliderML hit-based WebDAV learning-rate sweep

The `colliderml_pu0_hits_webdav_wsd_100k` scenario trains the ColliderML
tracker- and calorimeter-hit HEPTv2 set model on the archived
`colliderml_ttbar_full` 1.0.0 dataset from the original sweep. Version 1.1.0
has corrected truth azimuth and truth jets. [Dataset versions](../../docs/datasets/full.md)

Each array task runs one learning rate on one
four-GH200 node with one event per GPU. The schedule warms up for 5,000
updates, stays at the peak through update 80,000, and then applies
square-root decay to zero. Validation runs only at update 100,000 and writes
`best.pth`. A separate recovery checkpoint is saved every 1,000 updates.
Only the latest numbered checkpoint is retained, and the previous one is
kept until final validation completes. Pass `--continue` to resume a
compatible interrupted run.

Stage `dataset_info.json` and `features.json` for configurations 1–10
under `$MLPF_COLLIDERML_DATA_DIR/colliderml_ttbar_full/<config>/1.0.0/`.
Stage the first 27 test shards of configuration 1, which cover the
1,024 held-out validation events. The train shards are streamed over
HTTPS and do not need to be staged. Set `X509_USER_PROXY` to a readable
Grid proxy that will remain valid through the run. The default local TFDS
root is `$ARRHENIUS_WORK_DIR/tfds-colliderml`.

The 24-hour limit leaves room above the original runs, which took roughly
12 hours each. Submit the five learning rates as a Slurm array.

```bash
export ARRHENIUS_SCENARIO=configs/training/scenarios/colliderml_pu0_hits_webdav_wsd_100k.yaml
export ARRHENIUS_PLATFORM=configs/training/platforms/arrhenius_gh200_webdav_4gpu.yaml

sbatch -A "$ARRHENIUS_GPU_ACCOUNT" --partition=gpu --nodes=1 --ntasks-per-node=1 \
  --gpus=4 --cpus-per-task=32 --mem=128G --time=1-00:00:00 --array=0-4 \
  --job-name=colliderml-wsd --output="$ARRHENIUS_WORK_DIR/colliderml-wsd-%A_%a.log" \
  scripts/arrhenius/train_cld.sbatch
```

## GPU energy

The launcher records the allocated GPU's NVML cumulative energy counter before
training, every five seconds, and on normal exit. In
`$ARRHENIUS_WORK_DIR/energy/gpu-energy-*.csv`, the last
`cumulative_gpu_energy_j` value is the measured GPU energy in joules.
If the job is killed before cleanup, the last flushed row is a partial total.
This does not measure CPU or whole-node energy. An observer attached after
training starts uses scope `attached` and measures only from its first sample.

## Equal-exposure CLD hit benchmark

Stage configurations 1–10, version 1.0.0, for the three 365 GeV CLD
`*_full` samples (ttbar, inclusive qq, and fully hadronic WW). Use each
configuration's `train` shards for training and all 15,000 held-out
`test` events for the one final validation pass. The 91 GeV Z samples
are excluded from both training and validation. Keep the same data
revision for all variants. The submitter checks that all required shards
are present before submitting. Preview or submit from the login node:

```bash
bash scripts/arrhenius/submit_cld_benchmark.sh --dry-run
bash scripts/arrhenius/submit_cld_benchmark.sh --submit
```

The jobs use 1, 2, and 4 GPUs, eight events per GPU, and 20,000, 10,000, and
5,000 updates, respectively. Each sees 160,000 event presentations, about
1.19 passes over the 134,990-event training pool. Peak
learning rates are 0.001, 0.002, and 0.004. The submitter requests 64 GiB
of host RAM for two GPUs and 128 GiB for four GPUs, matching the successful
pilots. The one-GPU job uses the partition default. Requested wall times
are 12, 8, and 5 hours, respectively; these are limits, not runtime estimates.

Validation runs only at the end. Recovery checkpoints are written at
80,000 and 160,000 event presentations without adding a validation pass.
Particle-level metrics and the additional test-inference pass are disabled.
Report final unweighted validation loss as the main quality metric and
weighted loss as a secondary metric from `history/step_*.json`, since
task weights are calibrated separately in each run.

The benchmark recorder excludes the first 100 steps from steady-state
throughput. Report aggregate events/s and hits/s separately from end-to-end
wall time, which includes startup and final validation. For a multi-GPU energy log, the
last `all_gpus` row contains the sum across the allocated GPUs.

The equal-exposure scenario includes paired HEPTv2 and packed global attention
backbones. Both use six 512-wide layers (16 heads of width 32) and the same set decoder, hit features,
batch and learning-rate schedule. The HEPTv2 gated FFN uses a 1.33x hidden
width alongside its learned positional MLP, and Attention uses a 4x FFN.
The measured trainable backbone counts are 18,923,904 and 18,914,304,
respectively. The parameter-matched variants use a new `_matched512_full10_160k`
output namespace to preserve earlier runs. The submitter defaults to HEPTv2 for backward
compatibility; select `attention` to avoid resubmitting those jobs or `both`
for the complete comparison:

```bash
bash scripts/arrhenius/submit_cld_benchmark.sh --dry-run attention
```

Pilot the attention variants at eight events per GPU before a full run. Flash
attention avoids materializing dense attention scores, but global attention
still does quadratic work in the number of hits. HEPTv2 pilot results do not
establish attention throughput or memory fit.

## Apptainer image for the locked ARM environment

The [GH200 definition](gh200-training.def) packages the existing
`envs/empireai-gh200/uv.lock` with Python 3.11.18 and PyTorch 2.11.0+cu128.
Build on an Arrhenius GPU node and keep the output on project storage. The
build uses node-local scratch for unpacked files and the Apptainer cache.
The published image is `$ARRHENIUS_WORK_DIR/images/particleflow-gh200-cu128.sif`.

From the repository root, submit the build and the optional two-GPU check
with the same exported account and work directory used above:

```bash
mkdir -p "$ARRHENIUS_WORK_DIR/images"
image_build=$(sbatch --parsable -A "$ARRHENIUS_GPU_ACCOUNT" \
  --output="$ARRHENIUS_WORK_DIR/images/build-gh200-%j.log" \
  scripts/arrhenius/build_gh200_image.sbatch)
sbatch -A "$ARRHENIUS_GPU_ACCOUNT" --dependency="afterok:$image_build" \
  --kill-on-invalid-dep=yes --output="$ARRHENIUS_WORK_DIR/images/smoke-gh200-ddp-%j.log" \
  scripts/arrhenius/smoke_gh200_image_ddp.sbatch
```

The build script verifies CUDA and runs two real-data CLD training steps and
final validation with each backbone before publishing the image. The DDP
check repeats both recipes on two GH200s. The smoke jobs bind the checkout
and TFDS data from project storage, preserve Slurm's GPU visibility, and
place transient runtime caches on node-local disk. They do not use or
delete the host virtual environment. For a containerized execution example
with explicit GPU and cache settings, see the smoke scripts.
