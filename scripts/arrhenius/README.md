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
the allocated GH200. Install from the existing ARM lockfile. The validated
stack uses Python 3.11 and PyTorch 2.11.0+cu128; no host CUDA compiler was needed.

```bash
MLPF_GH200_ENV="$ARRHENIUS_WORK_DIR/venv" bash scripts/empireai/setup_env.sh
```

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
