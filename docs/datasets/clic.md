# CLICdet tracks and clusters

CLICdet track/cluster datasets use Key4HEP/EDM4hep production at 380 GeV. The standard model recipe is `pyg-clic-v1`, which trains on version **3.5.0**: 1,000,000 events each of ttbar, WW and qq, described with the [1M-event datasets](key4hep-1m.md). Version **3.4.0** is an earlier production with 50,000 events per sample.

## Physics samples

| Physics sample | TFDS dataset | Training selection |
|---|---|---|
| Top-quark pairs | `clic_edm_ttbar_pf` | Included in default recipe |
| Fully hadronic WW | `clic_edm_ww_fullhad_pf` | Included in default recipe |
| Inclusive quark pairs | `clic_edm_qq_pf` | Included in default recipe |
| Z→qq (91 GeV) | `clic_edm_z_qq_pf` | Not in a recipe; version 3.4.0 only |
| Z→tautau (91 GeV) | `clic_edm_z_tautau_pf` | Not in a recipe; version 3.4.0 only |

The recipes configure partitions 1--10. The 3.5.0 datasets are on the Grid; the Hub has only version 3.4.0 (see the [catalog](catalog.md#published-availability)). Use `--data_config 1` to train on one downloaded partition. The default recipe combines `ttbar`, `WW`, and `qq`; their ordering and relative exposure are described in [Dataset mixing](../training/data-mixing.md).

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
