# Training scenarios

A scenario is a named, reproducible training campaign: one or more model variants, seeds, and shared training settings. Scenarios separate the scientific recipe from the machine it runs on:

| File | Contains |
|---|---|
| `configs/training/scenarios/<name>.yaml` | Model variants, seeds, requested per-platform training layouts, steps, validation cadence, and allowed differences |
| `configs/training/platforms/<profile>.yaml` | Available GPU capacity and type, data roots, loader workers, Slurm resources, and container or environment details |

The runner checks that variants differ only in the declared settings, converts the global batch size into a per-GPU batch for the platform, and writes a `scenario-manifest.json` into each experiment so a run can be resumed with the same command.

Use a scenario when you want a comparison that someone else can repeat. For a single exploratory run, call `mlpf/pipeline.py train` directly as in [Train a model](train.md).

## Run a scenario

Preview the resolved training commands without starting anything:

```bash
uv run python3 scripts/training/run_scenario.py \
  --scenario configs/training/scenarios/release_checkpoints.yaml \
  --platform configs/training/platforms/local.yaml \
  --variant cld_pf_attention \
  --dry-run
```

Useful options:

| Option | Effect |
|---|---|
| `--variant NAME` | Run one variant; omit to run all |
| `--seed N` | Replace the scenario's seed list |
| `--global-batch-size N` or `GROUP=N,...` | Override effective events per update for scenarios without explicit layouts |
| `--microbatch-size-per-gpu N` | Add a cap per device per pass for scenarios without explicit layouts |
| `--gpus N` | Override the GPU count for scenarios without explicit layouts, inside an existing allocation |
| `--data-dir PATH` or `PRODUCTION=PATH` | Override the platform's data roots |
| `--set KEY=VALUE` | Override one training or model field, e.g. `--set num_steps=200` |
| `--continue` | Resume an unfinished run of this scenario from its latest checkpoint |

A dry run resolves configurations but does not check that the data exist or fit in GPU memory.

### Request a fixed execution layout

Put a `layouts` entry under each variant for each supported platform profile name. The scenario requests a GPU count, an event batch per GPU, and optionally a minimum VRAM per GPU.

```yaml
variants:
  cld_hits:
    model_name: pyg-cld-hits-heptv2-set-v1
    layouts:
      flatiron_h100: {gpus: 4, batch_size_per_gpu: 8, min_vram_gib_per_gpu: 75}
      lumi_mi250x: {gpus: 8, batch_size_per_gpu: 4, min_vram_gib_per_gpu: 60}
```

Both rows give **32 events per optimizer update**. The default is one forward/backward pass per GPU. For an explicit accumulation experiment, set `accumulation_steps` in the layout. The effective batch is then GPU count × events per GPU × accumulation steps. All layouts for a variant must have the same effective batch. For a multi-group variant, `batch_size_per_gpu` can give one value per train group, using the same ratios as the dataset batches.

The platform advertises capacity with `gpus` and can describe its devices with `gpu_hardware`, for example `{backend: cuda, name_contains: H100, min_vram_gib: 79}`. The resolver rejects a request beyond the platform's capacity. At startup, the native trainer also checks the assigned GPU type and requested VRAM. It never changes the batch in response to hardware. If there is no layout for the chosen platform, add one or choose a supported platform. To experiment with a different GPU count or batch, edit the layout in a scenario copy.

Each optimizer update draws all its microbatches from the same dataset group. Training losses are normalized across the full effective batch, including matched-particle and weighted-hit counts. The optimizer, OneCycle schedule, and checkpoint/validation intervals are tied to whole updates. GPU memory holds one microbatch of activations at a time, but host memory buffers the update's inputs to compute denominators. DDP synchronizes gradients only on the final pass. Equal event counts and loss weighting do not guarantee identical input ordering or bitwise results across GPU counts or hardware. Validation keeps its existing batch-level loss averaging.

The accumulated path supports fixed task weights for both elementwise and set objectives, including ordinary hit grouping. FAMO's post-update loss measurement is not implemented for accumulation. Batch normalization, balanced hit grouping, and the optional tracker overlap/fit loss terms are also unsupported. The training sampler can resume the same accumulation layout. Changing rank count or microbatch layout requires a fresh sampler rather than reusing the previous batch offset.

### Reproduce an older microbatch sweep

Scenarios without explicit layouts still support the older `global_batch_size` and optional `microbatch_size_per_gpu` cap, including saved sweeps that opt into `microbatch_size_per_gpu_by_device`. An unmatched GPU still aborts a lookup-based job. These settings are not used by the default full-input layouts.

The resolved layout is recorded in the scenario manifest and the multiplier and accumulation count in `train-config.yaml`. Older lookup-based runs also write `runtime-microbatch.json`. Changing batch shape or GPU count on a checkpoint restart requires a fresh sampler (`--set sampler_from_scratch=true` for a new launch from that checkpoint).

### Measure a microbatch on a new GPU

1. In an existing GPU allocation, check what the training environment actually reports. On LUMI use the same LAIF Python as training. [Site environment setup](hpc-batch-sweep.md)

   ```bash
   python - <<'PY'
   import torch

   print("rocm" if torch.version.hip else "cuda", torch.__version__)
   for rank in range(torch.cuda.device_count()):
       gpu = torch.cuda.get_device_properties(rank)
       print(rank, gpu.name, f"{gpu.total_memory / 2**30:.2f} GiB")
   PY
   ```

2. Copy the scenario to a scratch YAML, give it a new name, and edit the relevant platform layout for each trial. Keep the model, precision, effective batch, data, and rank count the same. To compare different sizes on four GPUs at 32 effective events, try `batch_size_per_gpu` of 1, 2, 4, and 8 with `accumulation_steps` of 8, 4, 2, and 1 respectively. Start small. For other effective batches, use divisors of the per-rank batch.

3. Run a short pilot for each candidate, preferably including long events representative of production. This example uses the scratch copy for batch one inside an existing allocation. Repeat with a separate scenario copy and output directory for each size. Use the Python environment from step 1 and the profile for your site.

   ```bash
   python scripts/training/run_scenario.py \
     --scenario /path/to/microbatch_probe_cap1.yaml \
     --platform configs/training/platforms/flatiron_h100.yaml \
     --variant cld_hits \
     --experiments-dir experiments/microbatch_probe_cap1 \
     --set num_steps=200 --set val_freq=200 --set test_freq=200 \
     --set checkpoint_freq=200 --set nvalid=32 --set ntest=32 \
     --set benchmark.enabled=true --set benchmark.warmup_steps=20

   python -m mlpf.benchmark_report experiments/microbatch_probe_cap1
   ```

4. Check the scenario manifest to confirm the batch and accumulation count. Compare steady-state events/s and training GPU busy from the report. In each rank's `benchmark/*/summary.json`, check the peak PyTorch reserved bytes and the sampled device VRAM headroom (`memory_total_bytes - memory_used_bytes` under `device_metric_peaks`). Check all ranks, sampling coverage, and the sequence lengths recorded in `steps.jsonl`. Choose the fastest size that completes with room for longer events, validation, and normal memory variation. Rerun it with more events before using it in a production layout. A larger microbatch is not necessarily faster.

## Submit to a cluster

Site wrappers turn a scenario into Slurm array jobs:

```bash
scripts/flatiron/train_scenario.sh release_checkpoints h100 --dry-run
scripts/lumi/train_scenario.sh release_checkpoints mi250x --dry-run
scripts/flatiron/train_scenario.sh --list
```

Slurm wrappers exist for `flatiron`, `lumi`, `tallinn`, and `empireai`; the second argument names an accelerator profile for that site. `scripts/local/train_scenario.sh SCENARIO` runs on the local machine without Slurm and applies short-run overrides. Submission options:

- `--variant NAME` (repeatable) submits a subset. Array task indices stay those of the full scenario, so a later `--continue` or a resubmission still maps to the same experiment.
- `--continue` resubmits only runs whose latest checkpoint is below `num_steps`.
- `--seed N` replaces the seed list.

Variants that need different GPU counts (for example single-GPU track/cluster models and full-node hit models) are split into separate arrays automatically. On LUMI, profiles with `slurm.partial_node` send jobs that use fewer GPUs than a node to the `small-g` partition.

### Restart one LUMI component

On LUMI, the wrapper also writes one Slurm script per variant and seed under `logs_slurm/submissions/<scenario>_<timestamp>/`. To restart only one failed component:

```bash
sbatch logs_slurm/submissions/<scenario>_<timestamp>/heptv2_seed12345.sh
```

Each launch reads the run's saved `scenario-manifest.json`, resumes from the highest-numbered checkpoint, and exits immediately if `num_steps` is already reached. A run lock prevents two jobs from training in the same directory. The scripts keep the container, overlay, and spec copy from submission time; source code is still read from the working checkout. Keep the submission directory and experiment directory until the run is complete.

## Maintained scenarios

The scenario directory also holds historical and single-study recipes. These are the ones to start from:

| Scenario | Purpose |
|---|---|
| `release_checkpoints` | Reference checkpoints for each release: CLD, CLIC, ColliderML PU0 and CMS track/cluster models with attention and HEPTv2, and CLD and CLIC HEPTv2 hit models, 100k OneCycle steps. Train each release from its tag with the scenario unchanged. |
| `cms_backbone_comparison` | CMS attention vs HEPTv2 on TFDS 2.8.0 for 320k steps ([rationale](../studies/cms_training_exposure.md)) |
| `cms_input_normalization`, `colliderml_input_normalization` | Same model with and without [input normalization](train.md#input-normalization) |
| `pf_fm_experts`, `pf_fm_joint`, `pf_fm_finetuning` | Per-detector attention experts, one joint CLD+CLIC+ColliderML model, and fine-tuning of the joint model on IDEA or CLD granularity variants |
| `cld_clic_colliderml_feature_bag` | Joint training with and without the shared [feature bag](train.md#train-on-several-detectors) |
| `cld_pf_heptv2_default_50k` | Training recipe for the recommended CLD hit-set model `pyg-cld-hits-heptv2-set-v1` |
| `key4hep_full_inputs_100k`, `colliderml_full_inputs_100k` | Matched HEPTv2 and FlashAttention set models on hits, tracks + calorimeter hits, and tracks + clusters, with the same batches for both backbones. |
| `key4hep_full_inputs_10k` | HEPTv2 set model on the three input selections of the [general datasets](../datasets/full.md#input-comparison) for CLD, CLIC, IDEA and ILD |
| `cld_hits_heptv2_benchmark` | Fixed recipe for [portable GPU benchmarks](benchmark-portability.md) |

The [scenario README](https://github.com/jpata/particleflow/blob/main/configs/training/README.md) lists every scenario with its recipe, data versions, and platform requirements, including the study scenarios whose results are in the [research notes](../studies/index.md).

## Release checkpoints

`release_checkpoints` is trained from each release tag without changes, so that checkpoints of consecutive releases differ only in code. It covers CLD, CLIC, ColliderML PU0, and CMS track/cluster models, each with attention and HEPTv2, and CLD and CLIC hit models with HEPTv2 on the [general datasets](../datasets/full.md), for 100,000 OneCycle steps without early stopping. Track/cluster models use input normalization.

v3.3.0 is the first release with this recipe. Relative to the v3.2.0 checkpoints (CLD/CLIC 50k steps, CMS 100k, cosine decay), the schedule, the CLD/CLIC step count, the [CMS batches](../studies/cms_training_exposure.md), and input normalization changed, and ColliderML is new, so a v3.2.0 → v3.3.0 difference mixes code and recipe changes. Re-evaluate older checkpoints with the current evaluation code on the same test events before comparing physics metrics.

Before a full release run, smoke-test variants that have not been trained with the current recipe:

```bash
uv run python3 scripts/training/run_scenario.py \
  --scenario configs/training/scenarios/release_checkpoints.yaml \
  --platform configs/training/platforms/lumi_mi250x.yaml \
  --variant cld_hits_heptv2 --set num_steps=200 --set val_freq=100 \
  --experiments-dir /tmp/release_smoke
```

## Benchmark telemetry

Per-worker benchmark recording (throughput, latency, device telemetry, memory) is off by default. Enable it with `--set benchmark.enabled=true`; the release, `pf_fm_*`, and batch-sweep scenarios enable it themselves. Records are written under each experiment's `benchmark/` directory. See [Portable training benchmarks](benchmark-portability.md#recorder-artifacts-and-metric-scope) for the artifact definitions.
