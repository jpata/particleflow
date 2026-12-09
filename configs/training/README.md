# Training scenarios

A scenario (`scenarios/<name>.yaml`) defines a reproducible training campaign: variants, seeds, global batch size, and shared training settings. A platform profile (`platforms/<profile>.yaml`) supplies GPUs, data roots, loader settings, and Slurm resources. The user guide is [Training scenarios](../../docs/training/scenarios.md); this file is the reference for the runner and the individual scenarios. Study design and results live in [`docs/studies/`](../../docs/studies/index.md).

## Running

Preview locally with the generic runner:

```bash
uv run python3 scripts/training/run_scenario.py \
  --scenario configs/training/scenarios/release_checkpoints.yaml \
  --platform configs/training/platforms/local.yaml \
  --variant cld_pf_attention --dry-run
```

Site pickers discover the same scenarios and submit Slurm arrays. The second argument is an accelerator profile (`--list` shows them):

```bash
scripts/flatiron/train_scenario.sh SCENARIO h100 --dry-run   # a100, h100, h100_single, h200
scripts/lumi/train_scenario.sh SCENARIO mi250x               # mi250x, mi250x_single
scripts/tallinn/train_scenario.sh SCENARIO l40
scripts/empireai/train_scenario.sh SCENARIO gh200
scripts/local/train_scenario.sh SCENARIO                     # no Slurm, short-run overrides, global batch 1
```

Common options: `--variant NAME` (repeatable; array indices stay those of the full scenario), `--seed N` (replaces the seed list; `SEED` in the shell launchers), `--continue` (resubmit runs whose latest checkpoint is below `num_steps`), and, for the direct runner, `--global-batch-size`, `--data-dir`, and `--set KEY=VALUE`.

## How the runner resolves a scenario

- **Batch size.** A variant can request `layouts` keyed by platform name, each with `gpus` and `batch_size_per_gpu`. The product is the effective batch, unless the layout explicitly sets `accumulation_steps`. All layouts for the variant must give the same effective batch. Scenarios without layouts keep their existing `global_batch_size` behavior.
- **Controlled comparisons.** Every variant is resolved through `MLPFConfig`; variants may differ only in the fields listed under `allowed_variant_differences`.
- **Jobs.** Jobs are ordered by seed, then variant; `--task-index $SLURM_ARRAY_TASK_ID` selects one. Variants with different GPU counts are submitted as separate arrays.
- **Outputs.** Runs go to `<experiments_dir>/<scenario>/<variant>_seed<seed>_<timestamp>/` with a `scenario-manifest.json` holding the scenario, platform, seed, final configuration, command, and git revision. `--continue` and the LUMI per-component scripts resume from it.
- **Resources.** Flatiron H100 profiles request eight CPU cores and 64 GiB of host memory per GPU. `h100` defaults to four GPUs so jobs can run on either PCIe or SXM nodes. An eight-GPU request can run only on PCIe nodes. Profiles with `slurm.partial_node` (LUMI) send jobs using fewer GPUs than a node to a shared partition (`small-g`, 7 cores and 60 GB per GCD).
- **Data roots.** `data_dir` in a profile is a path or a map from production name to path; `--data-dir` overrides it. Variants can append a `data_subdir` (used for the CLD granularity scans).
- **LUMI environment.** Submitter and worker run inside the LAIF container (`IMG`) with the overlay `LUMI_VENV` created by `bash scripts/lumi/setup_env.sh`; even `--list` and `--dry-run` need it. For a configuration-only preview, use `run_scenario.py --dry-run`.
- **Benchmark telemetry.** Off unless `benchmark.enabled=true` (`--set` or a profile runtime override); written to each experiment's `benchmark/` directory. `python -m mlpf.benchmark_report experiments/<scenario>` exports JSON/CSV. See [benchmark portability](../../docs/training/benchmark-portability.md#recorder-artifacts-and-metric-scope).

## Hit-model recipes

The base hit-input recipes use HEPTv2 with the set output on the general `*_full` datasets (`full_elements` selects tracker hits, calorimeter hits, tracks and clusters): `pyg-cld-hits-heptv2-set-v1` (recommended CLD model), `pyg-cld-hits-heptv2-sector-set-v1`, `pyg-clic-hits-heptv2-set-v1`, `pyg-idea-hits-heptv2-set-v1`, `pyg-ild-hits-heptv2-set-v1`, `pyg-maia-hits-heptv2-set-v1`, and `pyg-colliderml-hits-heptv2-set-v1`. See [General datasets](../../docs/datasets/full.md). The 100k full-input scenarios reuse these recipes for their matched attention variants, overriding only the backbone. Earlier attention and elementwise hit recipes remain in Git history and their results in the dated study archives.

## Maintained scenarios

### `release_checkpoints`

Reference checkpoints published with each release under `{cld,clic,colliderml}/{clusters,hits}/vX.Y.Z/` and `cms/vX.Y.Z/` on the [model hub](https://huggingface.co/jpata/particleflow). Train each release from its tag with this file unchanged; a change starts a new comparison series and belongs in the release notes.

| Variants | Model | Data | Global batch | GPUs |
|---|---|---|---:|---|
| `{cld,clic}_pf_{attention,heptv2}` | `pyg-{cld,clic}-v1` | PF 3.3.0 | 128 | 1 |
| `{cld,clic}_hits_heptv2` | `pyg-{cld,clic}-hits-heptv2-set-v1` | full 1.0.0 (tracker and calorimeter hits) | 128 | platform |
| `colliderml_pf_{attention,heptv2}` | `pyg-colliderml-v1` | PU0 PF 1.5.0 | 128 | 1 |
| `cms_{attention,heptv2}` | `pyg-cms-v1` | PU and no-PU 2.8.0 | 96 PU / 768 no-PU | platform |

100,000 steps, OneCycle (30% warm-up), no early stopping. CLD, CLIC and ColliderML use LAMB, peak LR 0.001, six layers of width 256, and validation on 512 events every 1,000 steps. The hit variants apply the decoder settings described in [CLD hit-model campaigns](../../docs/studies/cld_hit_campaigns.md#hit-recipe-in-the-backbone-benchmark); the ColliderML hit variant is defined but commented out. CMS keeps the `cms_backbone_comparison` model (three layers of width 512, LR 0.0004, validation every 10,000 steps) with the [96/768 batches](../../docs/studies/cms_training_exposure.md). Track/cluster models use input normalization. Checkpoints are written every 1,000 steps (CMS 10,000) and all are kept; hit models need several 48-hour allocations, so resubmit them with `--continue`.

```bash
scripts/lumi/train_scenario.sh release_checkpoints mi250x --dry-run
```

### `colliderml_heptv2_position_embedding_10k`

ColliderML PU0 comparison at global batch 32 on one L40S per variant. The
`shared` variant uses the `pyg-colliderml-heptv2-v2` recipe with one learned
positional embedding across six layers, packed padding, and three hashes.
Select this variant to train the optimized model from scratch. The study
reports 10,000-step training and held-out jet metrics. [ColliderML HEPTv2 study](../../docs/studies/heptv2_colliderml_pu0.md#training-with-a-shared-positional-embedding-on-l40s)

```bash
export HEPTV2_FAST_INVERT_PERM=1 HEPTV2_COMBINED_UNSORT=0 HEPTV2_INDEXED_BUCKET_ATTENTION=0
uv run python3 scripts/training/run_scenario.py \
  --scenario configs/training/scenarios/colliderml_heptv2_position_embedding_10k.yaml \
  --platform configs/training/platforms/tallinn_l40.yaml --variant shared
```

### `cms_backbone_comparison` and `cms_input_normalization`

`cms_backbone_comparison` trains CMS attention or HEPTv2 (`--variant attention|heptv2`) on TFDS 2.8.0: three layers of width 512, 16 heads, global batches 96 (PU) / 768 (no-PU), 320,000 steps at LR 0.0004 with cosine decay, validation on 5,000 events per sample, task queries disabled. [CMS training exposure](../../docs/studies/cms_training_exposure.md) explains these choices. `cms_input_normalization` compares `norm` and `no_norm` with the HEPTv2 recipe at global batch 64 and 100k steps, using `mlpf/model/input_normalization_stats/cms_2.8.0.yaml`.

```bash
uv run python3 scripts/training/run_scenario.py \
  --scenario configs/training/scenarios/cms_backbone_comparison.yaml \
  --platform configs/training/platforms/local.yaml \
  --data-dir /path/to/cms/tfds --variant attention --dry-run
```

### `colliderml_input_normalization` and `cld_clic_colliderml_feature_bag`

`colliderml_input_normalization` trains the ColliderML PU0 track/cluster model with and without input normalization. `cld_clic_colliderml_feature_bag` trains the joint `pyg-cldcliccolliderml-v1` model (production `cld_clic_colliderml`, input-normalized) with and without the feature bag, for 2,000 steps at global batch 1,024.

### `pf_fm_experts`, `pf_fm_joint`, `pf_fm_finetuning`

| Scenario | Training data | Initialization |
|---|---|---|
| `pf_fm_experts` | Separate CLD, CLIC, IDEA 0.3.0 and ColliderML PU0 experts, plus CLD granularity variants | Fresh weights |
| `pf_fm_joint` | CLD, CLIC and ColliderML PU0 with `pyg-cldcliccolliderml-v1` | Fresh weights |
| `pf_fm_finetuning` | IDEA 0.3.0 and CLD granularity variants | A joint attention checkpoint |

All use six shared attention layers of width 256, native Flash attention, input normalization, LAMB with peak LR 0.0005, OneCycle with 30% warm-up, up to 500,000 updates at global batch 16, and benchmark telemetry. Joint training, fine-tuning, and CLD scan experts enable the feature bag; nominal experts use native inputs. On Flatiron, `h100_single` uses one GPU and `a100` and `h100` default to four GPUs at the same global batch.

| Scenario | Validation interval | Early stopping |
|---|---:|---|
| Experts | 10,000 | 3 validations without improvement |
| Joint | 10,000 | none |
| Fine-tuning | 1,000 | 30 validations without improvement |

Checkpoints are written every 2,000 updates, and the lowest-loss one is kept as `checkpoints/best.pth`. Fine-tuning loads network weights and starts with the new recipe's task weighting. Set `load` in the scenario or pass `--set load=/path/to/joint/checkpoint.pth` to the direct runner. All scenarios default to fixed unit weights. Pass `--set task_loss_weights.method=famo` to opt in to FAMO.

CLD granularity variants are `cld_ecal_{1p5mm,2mm,2p5mm,3mm,4mm,5p1mm}` (`cld_edm_z_tautau_pf`) and `cld_hcal_{10mm,12mm,15mm,20mm,25mm,30mm}` (`cld_edm_ttbar_pf`), all at 3.3.0 with configurations 1–10 and the nominal `cld_3.3.0` normalization statistics. Set the platform's `data_dir.cld_granularity` to the scan root; each variant appends its `data_subdir` (e.g. `ecal_3mm/tfds`).

```bash
uv run python3 scripts/training/run_scenario.py \
  --scenario configs/training/scenarios/pf_fm_finetuning.yaml \
  --platform configs/training/platforms/flatiron_h100_single.yaml \
  --variant cld_ecal_3mm --set load=/path/to/joint/checkpoint.pth --dry-run
```

Input normalization needs statistics for every selected dataset version; compute missing ones as described in [Train a model](../../docs/training/train.md#input-normalization).

### `cld_pf_heptv2_default_50k`

Training recipe for the recommended CLD hit model `pyg-cld-hits-heptv2-set-v1`: LR 0.001, global batch 64, seed 12345, 50k steps. See [CLD hit-model campaigns](../../docs/studies/cld_hit_campaigns.md).

```bash
scripts/lumi/train_scenario.sh cld_pf_heptv2_default_50k mi250x --dry-run
```

### `key4hep_full_inputs_10k`

Short check of the general `*_full` 1.0.0 datasets from the key4hep v1.4.0 campaign: the HEPTv2 set recipe on raw hits and on tracks + calorimeter hits (`full_elements: [track, hit_calo]`) for CLD, CLIC, IDEA and ILD, 10k steps each with validation every 1,000 steps. The batch sizes fit the 8 GB RTX cards of the Tallinn `gpu1` node (`tallinn_rtx_key4hep_v140_full`): three events per step, or one for IDEA and for ILD raw hits. Those cards predate Ampere, so the profile trains in float32 and the set decoder uses its chunked attention instead of FlashAttention. `tallinn_l40_key4hep_v140_full` is the L40 profile for the same datasets.

```bash
scripts/tallinn/train_scenario.sh key4hep_full_inputs_10k configs/training/platforms/tallinn_rtx_key4hep_v140_full.yaml --dry-run
```

### `key4hep_full_inputs_100k` and `colliderml_full_inputs_100k`

These scenarios run 100,000 OneCycle optimizer updates with HEPTv2 and global FlashAttention on each of three input selections per detector. The original variant names select HEPTv2. Append `_attention` to select the matched attention run. The two backbones use six layers, 16 heads of size 32, the same input encoder and set decoder, and about 26.24M trainable backbone parameters each.

Each pair shares its Flatiron H100 and LUMI MI250X layouts directly in the scenario YAML. All use one pass per optimizer update, so the effective batch is simply GPUs × events per GPU. The two platforms keep the same effective batch for each pair. For example, CLD raw hits uses 4 × 8 on H100 and 8 × 4 on MI250X for both backbones. Global attention still scales quadratically with event length, even with FlashAttention. The largest single-pass layouts need GPU memory and throughput validation. [Measurement guide](../../docs/training/scenarios.md#measure-a-microbatch-on-a-new-gpu)

Activation checkpointing is disabled for both backbones and the hit-grouping loss. Validation and training checkpoint saves run every 1,000 steps. Test inference and jet plots run every 5,000 steps and at the final scheduled step. ILD and ColliderML tracks + clusters use four data-loader workers. Results from the initial Key4HEP runs are in the [general dataset guide](../../docs/datasets/full.md#input-comparison).

```bash
scripts/lumi/train_scenario.sh key4hep_full_inputs_100k mi250x --dry-run
```

### Portable benchmarks

`cld_hits_heptv2_benchmark` (HEPTv2 set hit model) is the fixed recipe for GPU comparisons. Preview a sweep with `python -m scripts.training.submit_batch_sweep --platform <profile.yaml> --dry-run` (add `--python-wrapper` for a site environment adapter). See [benchmark portability](../../docs/training/benchmark-portability.md) and the [site setup](../../docs/training/hpc-batch-sweep.md). `cld_gh200_smoke` runs a short HEPTv2 hit-model smoke test on the EmpireAI GH200 node; see [`scripts/empireai/README.md`](../../scripts/empireai/README.md). The earlier attention/HEPTv2 benchmark scenarios were removed together with the attention hit recipes.

## Study scenarios

These scenarios define completed or historical studies. They stay unchanged so that results can be reproduced; design and outcomes are in the linked notes. Each file's header comment states what it compares.

| Scenario | Study |
|---|---|
| `cld_pf_heptv2_model_scaling_50k`, `cld_pf_heptv2_grouped_tracking_50k` | [CLD hit-model campaigns](../../docs/studies/cld_hit_campaigns.md) |
| `cld_pf_heptv2_tracker_readout_50k` | [Tracker momentum readout](../../docs/studies/tracker_momentum_readout.md) |
| `cld_pf_heptv2_tracker_momentum_50k` | [Tracker momentum features](../../docs/studies/tracker_momentum_features.md) |
| `cld_pf_heptv2_fit_loss_50k` | [Tracker-fit supervision](../../docs/studies/tracker_fit_loss_experiments.md) |
| `cld_pf_heptv2_fit_correction_50k` | [Charged fit correction](../../docs/studies/charged_fit_correction.md) |
| `cld_pf_heptv2_tracker_grouping_losses_50k` | [Tracker grouping losses](../../docs/studies/tracker_grouping_loss_experiments.md) |
| `cld_pf_heptv2_tracker_width_scaling_50k` | [Tracker width scaling](../../docs/studies/tracker_width_scaling.md) |
| `cld_pf_heptv2_batch512_50k`, `cld_pf_track_cluster_batch6144_{10k,50k}` | [HEPTv2 activation checkpointing](../../docs/studies/heptv2_checkpointing.md) and its large-batch track/cluster counterparts |
| `cld_pf_heptv2_hit_grouping_50k`, `cld_pf_heptv2_momentum_50k_comparison` | Earlier hit-grouping and momentum comparisons; see [CLD hit-model evidence](../../docs/studies/cld_hit_results.md) |
