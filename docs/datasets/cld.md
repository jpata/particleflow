# CLD tracks and clusters

CLD track/cluster datasets use Key4HEP/EDM4hep production at 365 GeV. The standard model recipe is `pyg-cld-v1`, which trains on version **3.4.0** (50,000 events per sample). Version **3.5.0** has 1,000,000 events each of ttbar, WW and qq; see the [1M-event datasets](key4hep-1m.md).

## Physics samples

| Physics sample | TFDS dataset | Training selection |
|---|---|---|
| Top-quark pairs | `cld_edm_ttbar_pf` | Included in default recipe |
| Fully hadronic WW | `cld_edm_ww_fullhad_pf` | Included in default recipe |
| Inclusive quark pairs | `cld_edm_qq_pf` | Included in default recipe |
| Z→qq (91 GeV) | `cld_edm_z_qq_pf` | `pyg-cld-key4hep-v140` |
| Z→tautau (91 GeV) | `cld_edm_z_tautau_pf` | `pyg-cld-key4hep-v140` |
| ZZ | `cld_edm_zz_pf` | Additional builder, not produced by default; add to a custom recipe |

The recipes configure partitions 1--10. The Hub provides configuration 1 of all five samples (see the [catalog](catalog.md#published-availability)); the 3.4.0 datasets come from the [Key4hep v1.4.0 Snakemake campaign](key4hep-50k.md). For version 3.5.0, the Hub has configuration 1 of `ttbar`, `WW` and `qq`, and the Grid has all ten. Use `--data_config 1` for the download-based training path. The default recipe combines `ttbar`, `WW`, and `qq`; their ordering and relative exposure are described in [Dataset mixing](../training/data-mixing.md).

## Event view

These views show the same simulated `ttbar` event (index 0) at 365 GeV in the transverse plane. The particle panel shows the Pandora reference reconstruction.

| Tracks and clusters | Pandora reconstructed particles |
|:---:|:---:|
| ![CLD: tracks and clusters for event 0.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/cld/event_0_tracks_clusters.png) | ![CLD: pandora reconstructed particles for the same event.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/cld/event_0_particles.png) |

[All-component overlay](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/cld/event_0_overlay.png),
[vector input view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/cld/event_0_tracks_clusters.svg) and
[vector particle view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/cld/event_0_particles.svg) are available for reuse.
See [event-view conventions](event-displays.md) for particle sources, sampling and scale.

## Production and related inputs

Use [shared Key4HEP production](key4hep.md) with `PROD=cld` and build this representation with `pixi run tfds`. Calorimeter granularity scans (six ECAL and six HCAL cell sizes, `cld_edm_z_tautau_pf` and `cld_edm_ttbar_pf` at 3.3.0) have their own `cld_ecal_pitch_*` and `cld_hcal_pitch_*` productions; see the [scan runbook](https://github.com/jpata/particleflow/blob/main/scripts/cld_ecal_readout/GRANULARITY_SCAN.md). The [general datasets](full.md) (`cld_edm_<process>_full`) store the same events with tracker and calorimeter hits in addition to tracks and clusters.
