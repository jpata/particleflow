# ColliderML hits

ColliderML raw tracker and calorimeter hits are part of the [general datasets](full.md) `colliderml_ttbar_full` and `colliderml_ttbar_pu200_full` (version **1.0.0**), together with tracks, clusters and per-element truth labels. They replace the former `colliderml_ttbar_hits` builders. Pileup membership is carried in the target particle's `ispu` feature.

## Physics samples

| Physics sample | Pileup | TFDS dataset | Model recipe |
|---|---|---|---|
| Top-quark pairs | None | `colliderml_ttbar_full` | `pyg-colliderml-hits-heptv2-set-v1` |
| Top-quark pairs | Approximately 200 interactions | `colliderml_ttbar_pu200_full` | Builder exists; no named training recipe |

The TFDS mappings configure partitions 1--10. `colliderml_ttbar_full` has 1,000,000 events, about 100 GB per configuration: configuration 1 is on the Hub and all ten are on the Grid ([WebDAV](webdav.md)); see the [catalog](catalog.md#published-availability). The pileup-200 dataset has not been produced, and a pileup-200 training recipe requires its own validation.

## Event view

These views show the same simulated no-pileup `ttbar` event (index 0) in the transverse plane. The particle panel shows visible primary-leaf truth; the hit dataset defines its training targets through postprocessing.

| Raw detector hits | Primary-leaf truth proxy |
|:---:|:---:|
| ![ColliderML: raw detector hits for event 0.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_hits.png) | ![ColliderML: primary-leaf truth proxy for the same event.](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_particles.png) |

[All-component overlay](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_overlay.png),
[vector input view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_hits.svg) and
[vector particle view](https://huggingface.co/jpata/particleflow/resolve/main/images/event_displays/colliderml/event_0_particles.svg) are available for reuse.
See [event-view conventions](event-displays.md) for particle sources, sampling and scale.

The dataset itself stores four element kinds per event, shown here with each element coloured by the class of its target particle ([description](full.md)):

![ColliderML: one ttbar event of the general dataset in its four element kinds.](https://huggingface.co/jpata/particleflow/resolve/main/images/full_datasets/colliderml_ttbar_event.png)

## Production and related inputs

`productions.colliderml.tfds_full_mapping` in `particleflow_spec.yaml` selects the builders under `mlpf/heptfds/colliderml_full/`; build them with `scripts/flatiron/colliderml_tfds.sh <sample> <parquet dir> full`, or on Tallinn with [`scripts/tallinn/colliderml_full_submit.sh`](full.md#colliderml), which converts the release without a local copy. Use the ColliderML converter and source/workspace configuration with [dataset generation](generate.md); the CLD/CLIC Key4HEP commands do not define ColliderML conversion.

Inspect input sizes and measure memory with a short dedicated hit-model run before scaling. For the clustered representation and its weighted two-group recipe, see [ColliderML tracks and clusters](colliderml.md).
