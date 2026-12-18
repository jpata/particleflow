# MAIA tracks and clusters

MAIA provides a track/cluster workflow for a muon-collider detector study. Conversion, TFDS building, and local CPU training are implemented, but data validation retains failed gates and incomplete detector metadata.

## Physics samples

| Physics sample | TFDS dataset | Schema version | Model recipe |
|---|---|---|---|
| Top-quark pairs | `maia_edm_ttbar_pf` | 1.4.0 | `pyg-maia-v1` |
| VBF Higgs, H → bb̄ | `maia_edm_vbf_hbb_pf` | 1.4.0 | None yet |
| Light- and b-quark pairs, m(qq̄) > 1 TeV | `maia_edm_qq_pf` | 1.4.0 | None yet |

All three are 10 TeV μ⁺μ⁻ samples of the [maia_mlpf_datasets](https://github.com/alexandertuna/maia_mlpf_datasets) production, which selects the process with `MAIA_MLPF_PROCESS` (`ttbar`, `vbf_hbb` or `qq`). `vbf_hbb` is μ⁺μ⁻ → H νν̄ through W⁺W⁻ fusion, the main Higgs production at 10 TeV, with jets of about 60 GeV. `qq` is s-channel γ*/Z → qq̄ (q = d u s c b); its m(qq̄) > 1 TeV cut removes the events that initial-state radiation returns to the Z, which leave almost nothing in the detector. Each has a general dataset with the same name ending in `_full`.

Versions 1.3.0 and later are converted from the MuColl v3.2 reconstruction (`--detector maia`); earlier versions came from MuColl v2.9, which `--detector maia_v29` still reads. The v3.2 reconstruction has no dQdx collection, so from 1.4.0 the track `dEdx` is computed from the track's tracker hits: the mean of the lowest 70% of the hits' energy deposits per path length through the sensor, in MeV/cm (about 2.6 for a minimum-ionizing track), and `dEdxError` is its standard error.

The builder defines ten configuration partitions; the recipe trains, validates, and tests on configuration 10 of the local smoke sample. The 20,000-event `ttbar` production described [below](#build-the-8a4c7740-parquet-production) is [published](catalog.md#published-availability): configuration 1 on the Hub and configurations 1–5 on the Grid, at 1.3.0 (tracks and clusters) and 1.0.0 (general).

## Event view

These views show the same simulated `ttbar` event (index 0) in the transverse plane. The particle panel shows the Pandora reference reconstruction from the local MAIA sample.

| Tracks and clusters | Pandora reconstructed particles |
|:---:|:---:|
| ![MAIA: tracks and clusters for event 0.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/maia/event_0_tracks_clusters.png) | ![MAIA: pandora reconstructed particles for the same event.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/maia/event_0_particles.png) |

[All-component overlay](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/maia/event_0_overlay.png),
[vector input view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/maia/event_0_tracks_clusters.svg) and
[vector particle view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/maia/event_0_particles.svg) are available for reuse.
See [event-view conventions](event-displays.md) for particle sources, sampling and scale.

## Detector-specific processing

MAIA differs from CLD and CLIC in four postprocessing choices, all enabled only for MAIA:

- **Muon-system truth.** MAIA's calorimeter truth links cover only ECAL and HCAL, so muon-system hits are linked to particles through `MuonBarrelHitsRelations` and `MuonEndcapHitsRelations` in v3.2 (`RelationMuonHit` in v2.9).
- **Track calorimeter entry.** Tracks carry `eta_ecal`/`phi_ecal`, the track state at the calorimeter seen from the origin, in otherwise unused columns; the input width stays 19.
- **Cluster direction.** Cluster eta, phi, and ET are taken from the centroid position rather than Pandora's shower axis.
- **Targets.** Tracks and clusters are assigned to particles with the `majority_energy` bipartite matching described for [ColliderML](colliderml.md#target-assignment).

All four were introduced in version 1.2.0.

## Production and validation

### Build the 8a4c7740 Parquet production

The [8a4c7740 source](https://uaf-3.t2.ucsd.edu/~atuna/muoncollider/data/mlpf/8a4c7740/) contains
20,000 `ttbar` events in 50 shards with both the track/cluster and general views.
Build `maia_edm_ttbar_pf` (1.3.0) and `maia_edm_ttbar_full` (1.0.0) together
without reprocessing ROOT files.

```bash
uv run python3 scripts/build_maia_tfds.py \
  --source /path/to/8a4c7740 \
  --output /path/to/8a4c7740_tfds
```

In source filename order, the first 40 shards go to train and the last ten to
test. Configs 1–5 each get eight train shards (3,200 events) and two test shards
(800 events), identical for both views. The output's `manifest.json` and each
config's TFDS metadata record the shard assignments. Use the campaign output
directory as `data_dir`. The usual config-10 smoke workflow is unchanged.
Use `--config 2 --config 4` to retry only those configs. A subsequent run with
no `--config` verifies completed pairs and writes the campaign-wide manifest.

### Convert EDM4hep inputs

Review `productions.maia` in `particleflow_spec.yaml` before following [dataset generation](generate.md). MAIA has no generator here: the production converts existing EDM4hep files placed as `<workspace_dir>/gen/ttbar/root/reco_ttbar_<seed>.root`, with `seed_range` set to the seeds present, and `PROD=maia pixi run tfds_full` builds the general dataset from at least two files. The builder is under `mlpf/heptfds/maia_pf_edm4hep/`. The [general dataset](full.md) `maia_edm_ttbar_full` (builder `mlpf/heptfds/maia_full/`) adds the raw tracker and calorimeter hits with truth labels for the `pyg-maia-hits-heptv2-set-v1` recipe. `scripts/local_test_maia.sh` converts the local sample, builds TFDS, and trains for two CPU steps. The script continues past failed Parquet checks; the sample still fails some gates (tracker-hit momentum, calorimeter-hit energy, baseline particle energy); the supplied ROOT file contains only 10 events. A passing smoke run does not resolve these data limitations; see the [detector-comparison runbook](../validation/detector-comparison.md).
