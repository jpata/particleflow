# CLICdet tracks and clusters

CLICdet track/cluster datasets use Key4HEP/EDM4hep production at 380 GeV. The standard model recipe is `pyg-clic-v1`, which trains on version **3.4.0** (50,000 events per sample). Version **3.5.0** has 1,000,000 events each of ttbar, WW and qq at **365 GeV**, the energy of the other detectors, under the names `clic_edm_{ttbar,ww_fullhad,qq}365_pf`; see the [1M-event datasets](key4hep-1m.md).

## Physics samples

| Physics sample | TFDS dataset | Training selection |
|---|---|---|
| Top-quark pairs | `clic_edm_ttbar_pf` | Included in default recipe |
| Fully hadronic WW | `clic_edm_ww_fullhad_pf` | Included in default recipe |
| Inclusive quark pairs | `clic_edm_qq_pf` | Included in default recipe |
| Z→qq (91 GeV) | `clic_edm_z_qq_pf` | `pyg-clic-key4hep-v140` |
| Z→tautau (91 GeV) | `clic_edm_z_tautau_pf` | `pyg-clic-key4hep-v140` |

The recipes configure partitions 1--10. The Hub provides configuration 1 of all five samples (see the [catalog](catalog.md#published-availability)); the 3.4.0 datasets come from the [Key4hep v1.4.0 Snakemake campaign](key4hep-50k.md). The 365 GeV datasets are on the Grid only. Use `--data_config 1` for the download-based training path. The default recipe combines `ttbar`, `WW`, and `qq`; their ordering and relative exposure are described in [Dataset mixing](../training/data-mixing.md).

## Event view

These views show the same simulated `ttbar` event (index 0) at 380 GeV in the transverse plane. The particle panel shows the Pandora reference reconstruction.

| Tracks and clusters | Pandora reconstructed particles |
|:---:|:---:|
| ![CLIC: tracks and clusters for event 0.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/clic/event_0_tracks_clusters.png) | ![CLIC: pandora reconstructed particles for the same event.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/clic/event_0_particles.png) |

[All-component overlay](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/clic/event_0_overlay.png),
[vector input view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/clic/event_0_tracks_clusters.svg) and
[vector particle view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/clic/event_0_particles.svg) are available for reuse.
See [event-view conventions](event-displays.md) for particle sources, sampling and scale.

## Production and related inputs

Use [shared Key4HEP production](key4hep.md) with `PROD=clic` and build this representation with `pixi run tfds`. The [general datasets](full.md) (`clic_edm_<process>_full`) store the same events with tracker and calorimeter hits in addition to tracks and clusters.
