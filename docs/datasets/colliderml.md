# ColliderML tracks and clusters

[ColliderML](https://huggingface.co/datasets/CERN/ColliderML-Release-1) Release 1 is an open proton-proton simulation with ACTS tracks and raw calorimeter hits. The MLPF converter clusters the calorimeter hits and builds particle targets from simulation truth. Production uses CLUE (`--algorithm clue`) and builds clustered TFDS version **1.6.0**.

## Physics samples

| Physics sample | Pileup | TFDS dataset | Used by |
|---|---|---|---|
| Top-quark pairs | None | `colliderml_ttbar_nopu_pf` | `pyg-colliderml-v1` and the joint multi-detector recipes |
| Di-Higgs, gluon-fusion Higgs, Z′, hidden valley, Higgs portal | None | `colliderml_{dihiggs,ggf,zprime,hidden_valley,higgs_portal}_nopu_pf` | Test samples of the joint multi-detector recipes |
| Pileup only | None | `colliderml_pileup_only_nopu_pf` | No recipe |
| Top-quark pairs | Approximately 200 interactions | `colliderml_ttbar_pu200_pf` | `pyg-colliderml-pu0pu200-groups-v1` |

`pyg-colliderml-pu0pu200-groups-v1` combines the two ttbar samples in separate groups with independent batch sizes and step weights; see [dataset mixing](../training/data-mixing.md).

Builders also exist for `dihiggs_pu200`, `ggf_pu200`, `zee_pu200` and `zmumu_pu200`, with the same schema. They have not been produced and no recipe uses them.

The recipes name version 1.5.0. All ten configurations of the no-pileup samples are on the Grid at that version, and configuration 1 is on the Hub. The pileup-200 ttbar sample is on the Hub only at 1.4.0, so 1.5.0 must be produced locally (see the [catalog](catalog.md#published-availability)).

## Event view

These views show the same simulated no-pileup `ttbar` event (index 0) in the transverse plane. Inputs are ACTS tracks and spatial calorimeter clusters. The particle panel shows visible primary-leaf truth; allocated training targets are defined by postprocessing.

| Tracks and clusters | Primary-leaf truth proxy |
|:---:|:---:|
| ![ColliderML: tracks and clusters for event 0.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_tracks_clusters.png) | ![ColliderML: primary-leaf truth proxy for the same event.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_particles.png) |

[All-component overlay](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_overlay.png),
[vector input view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_tracks_clusters.svg) and
[vector particle view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_particles.svg) are available for reuse.
See [event-view conventions](event-displays.md) for particle sources, sampling and scale.

## Production

`productions.colliderml` in `particleflow_spec.yaml` defines the source revision, download and workspace roots, and TFDS mappings. The pipeline is: download Release-1 shards → convert to MLPF Parquet with `mlpf/data/colliderml/postprocessing.py` → build TFDS with the builders under `mlpf/heptfds/colliderml_pf/`. Validate converted files with `tests/validate_parquet.py --detector colliderml`.

At Flatiron, `scripts/flatiron/colliderml_process_samples.sh` submits the whole chain as dependent Slurm jobs per sample (download, conversion of all 1,000 shards, one TFDS build per configuration). Every step is resumable; run it with `--dry-run` first. Downloads are deliberately bandwidth-limited.

The standard Flatiron conversion writes version 1.6.0 inputs under `mlpf_parquet/clue_majority_deposit_same_origin/<sample>`. To reproduce the 1.5.0 inputs, pass `majority_energy any` as arguments five and six to the conversion job and `1.5.0` as argument four to `colliderml_tfds.sh`. This uses the original `mlpf_parquet/clue/<sample>` directory. The full view can use the new Parquet to build version 1.1.0. Its targets and truth jets are independent of the clustered assignment and merge options.

For a local check, `scripts/local_test_colliderml.sh` converts an offline synthetic fixture and trains two CPU steps, and `scripts/local_test_colliderml_real.sh` converts and trains on 1,000 real events; see the [detector-comparison runbook](../validation/detector-comparison.md). The [general ColliderML datasets](full.md#colliderml) store the events of the six no-pileup physics samples in four element kinds: tracks, clusters, tracker hits and calorimeter hits, with per-element truth labels.

### Flatiron v23 ttbar without pileup

`scripts/flatiron/colliderml_v23.sh` builds `colliderml_ttbar_nopu_pf` and
`colliderml_ttbar_full` (TFDS 2.0.0) from the
[NERSC v23 Parquet](https://portal.nersc.gov/cfs/m4958/ColliderML/hard_scatter/ttbar/v23/parquet/).
Both views use one converted shard per range and carry the same event-level `ycand` from
`reco/pfos` alongside the MLPF training targets. The baseline particle list is independent of the
selected input elements. The converter uses the native digitized cell energies for the
reconstructed hits and CLUE PU0 clustering. The ODD sampling factors apply to Geant4 truth
deposits. It uses `majority_deposit` assignment and `same_origin` merging, and assigns tracker hit truth when the
contributing IDs agree and leaves shared hits unassigned. Tracker-hit time is set to zero
because the upstream reconstructed tracker-hit table has no time field.

The shared TFDS root is `/mnt/ceph/users/ewulff/shared/mlpf/colliderml/tfds`.
Pin `colliderml_ttbar_full/1:2.0.0` or `colliderml_ttbar_nopu_pf/1:2.0.0` for
configuration 1. Across configurations 1–10 each view contains 1,152,000 train
and 128,000 test events. The two views describe the same events. The source
release and manifest digest are in each configuration's `metadata.json`.

For normalized training, use `colliderml_full_2.0.0.yaml` with the full
view and `colliderml_2.0.0.yaml` with the clustered view. Each statistics
file uses 1,000 evenly spaced training events per configuration. To reproduce
them with `scripts/compute_input_normalization_stats.py`, run `map` with
`--max-events-per-build 1000` and then `reduce`. Select `colliderml_full 2.0.0`
with `--samples ttbar` or `colliderml 2.0.0` with `--samples ttbar_nopu`
during the map step.

To publish an existing production workspace containing the original
`*_v23/<config>/1.1.0` views, use the migration script on a compute node.
The destination must already have the standard sample and configuration
directories. The script refuses existing 2.0.0 destinations.

```bash
PYTHONPATH=. .venv/bin/python scripts/flatiron/migrate_colliderml_v23.py \
  "/mnt/ceph/users/$USER/colliderml/ttbar_pu0_v23" \
  /mnt/ceph/users/ewulff/shared/mlpf/colliderml/tfds --workers 8
```

The script checks the v23 manifest and build receipts, copies the ArrayRecords
under their canonical names and updates `dataset_info.json`. It verifies each
shard's SHA-256 and record count and compares decoded examples from each split
before publishing each version directory by rename. It leaves the source
and older shared versions in place.

#### Building from the NERSC inputs

Run from the repository root with its `.venv` installed. Pick a dedicated workspace on Ceph.

```bash
workspace="/mnt/ceph/users/$USER/colliderml/ttbar_pu0_v23"
mkdir -p logs_slurm
bash scripts/flatiron/colliderml_v23.sh "$workspace" 1 --pilot --dry-run
sbatch --cpus-per-task=4 --mem=24G --time=02:00:00 \
  scripts/flatiron/colliderml_v23.sh "$workspace" 1 --pilot --batch-ranges 3
```

The pilot samples two train ranges and one test range and converts the first 20 events in each.
It stages complete source files for those ranges and writes both TFDS views under `pilot/tfds/`.
Review its Parquet validation before launching the first production config.

```bash
.venv/bin/python tests/validate_parquet.py \
  --input "$workspace/pilot/build-2.0.0/parquet/1" --detector colliderml \
  --plots-dir "$workspace/pilot/build-2.0.0/validation"
sbatch --tmp=600G --array=1-10%2 scripts/flatiron/colliderml_v23.sh "$workspace" \
  --batch-ranges 16 --tfds-scratch /tmp --prune-parquet
```

Each production job builds one config, with up to two configs running at once. For a dependent
run, submit the pilot with `--validate-pilot`, then add `--dependency=afterok:<pilot-job-id>`
to the array submission. The wrapper requests one `genx` node with 16 CPUs, 96 GB RAM and a
60-hour limit. The array requests nodes with at least 600 GB of local scratch. The first
non-dry-run invocation saves the manifest for all 1,280 ranges and derives the same file-level
90/10 train/test split for both views. Each job keeps one download in flight at up to 110 MiB/s.
Sixteen active ranges are about 23 GB of raw input per config. With `--tfds-scratch /tmp`,
the `_full` shuffle runs on the compute node and the verified TFDS config is copied to Ceph.
Allow Ceph space for both final views, the active configs' converted Parquet and staged inputs.

Raw files are released as their converted shards pass validation, unless `--keep-raw` is set.
`--prune-parquet` removes the config's converted files after both TFDS builds pass and the
`config-N.json` receipt is written. Converted shards, receipts, and validation reports are stored
under `build-2.0.0/` within the production or pilot workspace. The pilot retains its Parquet
with the command above. To resume after a failed job, submit the failed config in the same
workspace. Partial downloads, validated converted shards, and completed TFDS views are reused.
A per-config lock prevents duplicate jobs from writing the same outputs.

The downloader retries temporary HTTP errors such as 504 and interrupted transfers within the
Slurm job. It makes up to 12 attempts per file, backs off from 5 seconds to at most 2 minutes,
and resumes from the saved byte offset. Partial downloads are retained if the retry budget
runs out.

## Target assignment

ColliderML assigns at most one track or calorimeter cluster per particle and at
most one particle per input. The clustered 1.6.0 settings are
`--assignment majority_deposit --merge-policy same_origin`.

1. Tracks: a track is eligible only for its majority owner, the particle holding
   more than half of **all** its hits (hits without selected truth ownership count
   in the denominator). A particle with several eligible tracks takes the purest.
2. Clusters: particles without a track are matched greedily to available
   clusters in descending order of calibrated energy deposit shared between the
   particle and the cluster.

After matching, an unmatched particle can merge into the target that owns its
largest-deposit cluster. The merge adds its truth four-vector and leaves the
host particle type and charge intact. The default `same_origin` policy requires
both particles to be hard scatter or both to be pileup, so `ispu` stays binary.
The allocator counts the energy of an unmatched particle as dropped when the
cluster lacks a host or the host has a different origin.

Version 1.5.0 uses `--assignment majority_energy --merge-policy any`. Its
cluster assignment maximizes `particle_energy + shared_deposit` across pairs,
which can redirect a particle to a cluster with less of its deposit. The
`any` policy allows a merge across origins and stores the pileup energy share
as `ispu`. `--assignment greedy` reproduces the earlier energy-ordered rule.
MAIA continues to use `majority_energy`.

Converted files record the settings in their `mlpf.target_assignment` Parquet
metadata (`majority_deposit+same_origin-v1` or `majority_energy-v1`). The 1.5.0
and 1.6.0 builders require the matching tag. The converter checks this tag
along with its pileup, forward-truth and full-view azimuth tags when resuming.
Version 1.6.0 uses the release event ID as the TFDS example key, so prepared
example order is independent of the Parquet directory. Use `event_id` to match
events when comparing versions.

## Out-of-acceptance particles

A particle beyond |eta| = 3.5 passes through the bore of the endcap
calorimeters and never enters them, but its Geant4 secondaries, born outside the
calorimeter, can still deposit in the endcap. Such a particle is not
a target, and the deposits of it and its secondaries stay unattributed. The cut
is `OUT_OF_ACCEPTANCE_ABS_ETA` in `mlpf/data/colliderml/truth.py`;
`drop_out_of_acceptance` switches it off.

## Pileup truth

Clustered TFDS version **1.4.0** adds the release `event_id`, `pufrac` in input
order (tracks, then clusters), and `genmet_withpu` / `genjets_withpu`. Track
pileup fractions count hits; cluster fractions weight calibrated deposited energy.
These fractions describe the input even when it has no assigned target.
`genmet` / `genjets` use only measurable hard-scatter truth; the `*_withpu`
fields retain all collisions. Training binarizes fractional `ispu` from
mixed-origin legacy targets at `>= 0.5`.

## Version history

TFDS **2.0.0** identifies the NERSC v23 ttbar PU0 inputs in both the clustered
and full views. Only the previously built `*_v23` 1.1.0 datasets contain the
same inputs and targets and can be migrated without rebuilding.

The following table covers the clustered views of Release 1.

| Version | Change |
|---|---|
| 1.6.0 | Deposit-greedy cluster assignment, same-origin merging, release event IDs as example keys |
| 1.5.0 | Particles beyond \|eta\| = 3.5 are no longer targets |
| 1.4.0 | Pileup truth: fractional `ispu`, `pufrac`, `genjets_withpu`, `genmet_withpu` |
| 1.3.0 | `majority_energy` target assignment |
| 1.2.0 | Surrogate ancestors in the truth, as for Key4HEP |
| 1.1.0 | CLUE clustering |

Regenerate the targets when changing between Release 1 versions.

## Comparing assignment rules

`scripts/studies/compare_colliderml_matching.py` rebuilds targets for the same events with the former greedy rule, majority-owned tracks with greedy clusters, and `majority_energy`, and reports track and cluster direction tails, cluster purity, merged and dropped energy, and target-jet recall against the truth jets. `scripts/studies/plot_colliderml_matching.py` makes the plots and paired event-bootstrap intervals. The comparison describes target construction, not a trained model. The [ColliderML target studies](../studies/index.md#colliderml-targets) record the results that led to the current rules.
