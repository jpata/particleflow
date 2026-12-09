# CLD batch-sweep site setup

Use the [portable benchmark workflow](benchmark-portability.md) for the shared
recipe, submission, data preflight, evidence and interpretation. This page covers
LUMI and Flatiron environment setup; [EmpireAI setup](../../scripts/empireai/README.md)
covers ARM64 GH200. Site workers and historical recipes remain available for
reproducing old runs, but new comparisons use the generic profile-driven launcher.

## Source and data

Clone merged `main`, then record and use the same commit on every platform:

```bash
git clone --branch main https://github.com/jpata/particleflow.git
cd particleflow
git rev-parse HEAD
mkdir -p logs_slurm
```

Use `git switch --detach COMMIT` in each checkout to freeze that revision.
Environments are architecture-specific; do not copy an ARM virtual environment
to an x86 site.

Set `MLPF_CLD_DATA_DIR` to a compute-visible TFDS root containing the general
dataset `cld_edm_ttbar_full/1/1.0.0/` (tracks, clusters and hits; see
[general datasets](../datasets/full.md)). Transfer the complete config `1`,
including train/test shards and metadata, using your site's normal data-transfer
method. Write the inventory of the reference copy once, and check every site
against it:

```bash
python scripts/training/check_batch_data.py /path/to/reference/tfds \
  --manifest cld_ttbar_full_config1_1.0.0.json --write cld_edm_ttbar_full 1 1.0.0
python scripts/training/check_batch_data.py "$MLPF_CLD_DATA_DIR" --manifest cld_ttbar_full_config1_1.0.0.json
```

Matching a TFDS version label alone does not establish identical data. The former
`cld_edm_ttbar_hits` 3.2.2 inventory was removed with the old-style hit datasets.

## LUMI: one MI250X GCD

[`lumi_mi250x_single.yaml`](../../configs/training/platforms/lumi_mi250x_single.yaml)
requests one GCD on `small-g`, seven CPU cores and 60G host RAM. One GCD has
64 GB HBM; it is half of a physical MI250X module. Set the project, immutable
LAIF image and overlay before setup and execution:

```bash
export LUMI_PROJECT_ROOT=/scratch/project_465001293
export MLPF_CLD_DATA_DIR="$LUMI_PROJECT_ROOT/$USER/mlpf-benchmark/tfds"
export IMG=$(readlink -f /appl/local/laifs/containers/lumi-multitorch-latest.sif)
export LUMI_VENV="$PWD/particleflow-laif-env"
bash scripts/lumi/setup_env.sh
bash scripts/lumi/batch_python.sh -m pip freeze > logs_slurm/lumi-pip-freeze.txt
bash scripts/lumi/batch_python.sh -c '
import mlpf.pipeline
import torch
from mlpf.model.set_decoder import flash_attn_varlen_func
assert torch.version.hip is not None
assert flash_attn_varlen_func is not None
print(torch.__version__, torch.version.hip)
'
bash scripts/lumi/batch_python.sh scripts/training/check_batch_data.py "$MLPF_CLD_DATA_DIR"
bash scripts/lumi/batch_python.sh -m scripts.training.batch_sweep \
  --platform configs/training/platforms/lumi_mi250x_single.yaml --dry-run
```

The overlay preserves the LAIF PyTorch/ROCm/FlashAttention stack. Keep the same
resolved `IMG` for setup and jobs; recreate the overlay when changing images.
Do not install the root project's NVIDIA wheel sources into it. Consult the
[LAIF environment guide](https://docs.lumi-supercomputer.eu/laif/software/ai-environment/)
for site details.

For submission, use `scripts/lumi/batch_python.sh` as the environment adapter in
the [shared qualification command](benchmark-portability.md#qualification).
The profile uses two loader workers and `MLPF_SHARING_STRATEGY=file_descriptor`.
The adapter preserves Slurm's GPU visibility. Change the account/profile and
`LUMI_PROJECT_ROOT` together when using another project.

## Flatiron H100

[`flatiron_h100_benchmark.yaml`](../../configs/training/platforms/flatiron_h100_benchmark.yaml)
requests one PCIe or SXM H100, eight CPU cores, and 64 GiB of host RAM. Prepare
the CUDA environment once on the appropriate site host:

```bash
export MLPF_CLD_DATA_DIR=/mnt/ceph/users/$USER/mlpf/cld/v1.2.5_key4hep_2025-05-29/tfds
module --force purge
module load modules/2.4-20250724
module load slurm gcc cmake cuda/12.8.0 nccl openmpi apptainer
uv sync
uv pip freeze --python .venv/bin/python3 > logs_slurm/h100-pip-freeze.txt
bash scripts/flatiron/batch_python.sh -c 'import mlpf.pipeline; import torch; print(torch.__version__, torch.version.cuda)'
bash scripts/flatiron/batch_python.sh scripts/training/check_batch_data.py "$MLPF_CLD_DATA_DIR"
bash scripts/flatiron/batch_python.sh -m scripts.training.batch_sweep \
  --platform configs/training/platforms/flatiron_h100_benchmark.yaml --dry-run
```

Use `scripts/flatiron/batch_python.sh` as the environment adapter. It uses
`uv run --no-sync`, so case processes do not resolve dependencies repeatedly.
Leave cuDNN to the PyTorch wheel; the older site `cudnn/9.2` module conflicts with
its bundled libraries. Check the profile's partition, constraint and account
against your allocation before submission.

## Historical runs and current qualification

The [published v3.2.0 evidence and limitations](benchmark-portability.md#historical-evidence-and-remaining-limitations)
record the original GH200/H100/MI250X campaign. H100 used TFDS 3.2.1 while
GH200/LUMI used 3.2.2; source trees, attention backends and loader settings also
differed. The `cld_h100_backbone_benchmark_321` and `cld_gh200_backbone_benchmark`
scenarios that described those runs were removed with the attention hit recipes (see the
git history). New runs default to the HEPTv2-only `cld_hits_heptv2_benchmark`.

Local shell tests use stubs for Slurm, modules and containers. They verify argument
forwarding and visibility preservation, not remote runtime availability. Qualify
the HEPTv2 hit model on each site using the final source commit before a full sweep.

## Equal-exposure CLD hit scaling on LUMI and Flatiron

The [portable scenario](../../configs/training/scenarios/cld_hits_equal_exposure.yaml)
matches the Arrhenius run on the 365 GeV CLD ttbar, inclusive qq and fully hadronic
WW samples. All runs use BF16, tracker and calorimeter hits, eight events and
four loader workers **per rank**, prefetch factor two, and seed 12345. Each
variant processes 160,000 event presentations (about 1.19 passes over the
training pool), with a checkpoint halfway through
and validation only at the end. Stage configurations 1–10, version 1.0.0,
for all three samples. Configuration 1 is from the
[Arrhenius Hugging Face revision](https://huggingface.co/datasets/jpata/particleflow/tree/199a0e38fcf51bb364b9e8c6f161536a1173208e/tensorflow_datasets/cld);
configurations 2–10 are from the
[Grid WebDAV](../datasets/webdav.md) campaign `cld/v1.4.0_50k_full`.
Set `MLPF_CLD_DATA_DIR` to the local TFDS root containing the three sample
directories. Training reads only the `train` shards (134,990 available events).
Final validation reads all 15,000 held-out `test` events. See
[Source and data](#source-and-data) for inventory verification.

| Variant | GCDs or GPUs | Global batch | Updates | Peak LR |
| --- | ---: | ---: | ---: | ---: |
| `gpu_1` | 1 | 8 | 20,000 | 0.001 |
| `gpu_2` | 2 | 16 | 10,000 | 0.002 |
| `gpu_4` | 4 | 32 | 5,000 | 0.004 |
| `gpu_8` | 8 | 64 | 2,500 | 0.008 |

After preparing the site's Python environment, preview the Slurm commands:

```bash
bash scripts/lumi/train_scenario.sh cld_hits_equal_exposure \
  configs/training/platforms/lumi_mi250x_equal_exposure.yaml --dry-run

bash scripts/flatiron/train_scenario.sh cld_hits_equal_exposure \
  configs/training/platforms/flatiron_h100_equal_exposure.yaml \
  --variant gpu_1 --variant gpu_2 --variant gpu_4 \
  --variant attention_gpu_1 --variant attention_gpu_2 --variant attention_gpu_4 --dry-run
```

Each GPU count has a HEPTv2 variant (`gpu_N`) and a matched packed global
attention variant (`attention_gpu_N`). Both use six 512-wide layers (16 heads of width 32) and the
same set decoder and training schedule. Results use a separate
`_matched512_full10_160k` output namespace to preserve the earlier runs. Use the variant filters to preview
or run only one backbone. Global attention has a different cost as hit
multiplicity grows, so pilot it separately from HEPTv2.

On LUMI, the profile uses `small-g` for 1, 2 and 4 GCDs and `standard-g` for
a full 8-GCD node. Each GCD has 64 GB HBM. The 60 GB-per-GCD Slurm request on
`small-g` is **host RAM**, not HBM. On Flatiron, keep the explicit variant
filters so the shared scenario's eight-device run is not submitted there.
Both launchers start one Slurm task per node and let ParticleFlow spawn one
worker process per accelerator. Site-specific kernels and host CPU allocations
are intentionally retained.

Qualify batch 8 with short pilots on the target hardware before removing
`--dry-run` for the full benchmark. Arrhenius memory measurements do not
guarantee the ROCm path fits in 64 GB HBM. Collect aggregate steady-state
events/s and hits/s from the benchmark recorder; report unweighted final
validation loss as the main quality metric. Record wall time, device
memory peaks and the exact code and data revisions alongside each result.
