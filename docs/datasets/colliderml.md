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

| Version | Change |
|---|---|
| 1.6.0 | Deposit-greedy cluster assignment, same-origin merging, release event IDs as example keys |
| 1.5.0 | Particles beyond \|eta\| = 3.5 are no longer targets |
| 1.4.0 | Pileup truth: fractional `ispu`, `pufrac`, `genjets_withpu`, `genmet_withpu` |
| 1.3.0 | `majority_energy` target assignment |
| 1.2.0 | Surrogate ancestors in the truth, as for Key4HEP |
| 1.1.0 | CLUE clustering |

Versions change the targets, not just the metadata: regenerate rather than relabel.

## Comparing assignment rules

`scripts/studies/compare_colliderml_matching.py` rebuilds targets for the same events with the former greedy rule, majority-owned tracks with greedy clusters, and `majority_energy`, and reports track and cluster direction tails, cluster purity, merged and dropped energy, and target-jet recall against the truth jets. `scripts/studies/plot_colliderml_matching.py` makes the plots and paired event-bootstrap intervals. The comparison describes target construction, not a trained model. The [ColliderML target studies](../studies/index.md#colliderml-targets) record the results that led to the current rules.
