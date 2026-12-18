# Dataset catalog

Use this page to choose a detector, input representation, dataset name, and compatible model recipe. The [download guide](download.md) covers published data, while the [generation guide](generate.md) covers custom data production.

## Choose a representation, then a detector and sample

Start with the input representation. Each detector page lists its physics samples, exact TFDS names, schema versions, and compatible model recipes. Pileup conditions distinguish samples within a detector.

| Input representation | Detector or dataset family | Typical use |
|---|---|---|
| [Tracks and clusters](track-cluster.md) | [CMS](cms.md), [CLD](cld.md), [CLICdet](clic.md), [ColliderML](colliderml.md), [MAIA](maia.md), [IDEA](idea.md), [ILD@FCC-ee](ild.md) | Reconstructed tracks and calorimeter clusters; the default starting point for CMS, CLD, and CLIC. |
| [General: tracks, clusters and hits](full.md) | CLD, CLICdet, ILD@FCC-ee, IDEA, ColliderML and MAIA; see the [dataset list](full.md#datasets) and [detector specifics](full.md#detector-specifics) | Four element kinds per event (tracks, clusters, tracker hits, calorimeter hits) with per-element truth labels; for reconstruction from hits or from any combination of kinds. |

The catalog includes maintained recipes and explicitly identified partial workflows. A builder's existence does not imply a trained model, physics validation, or public download. Detector pages identify those boundaries. Dataset schema, Python package, and model artifact versions are independent.

After selecting a sample, [download and verify](download.md) published data or follow [dataset generation](generate.md). Full productions and unpublished versions are available to Grid users through [WebDAV](webdav.md). The shared [Key4HEP production guide](key4hep.md) covers both CLD/CLIC representations.

See [detector event views](event-displays.md) for reusable visualizations of the
input representations and reference particles, and the
[general datasets](full.md#event-sizes) for one event in each element kind and the
number of elements per event.

## Configuration partitions and event splits

CMS, CLD, CLIC, and ColliderML recipes use configuration partitions `1` through `10`; IDEA and ILD@FCC-ee use configuration `1`. In the [1M-event Key4hep datasets](key4hep-1m.md), ILD@FCC-ee also has ten. A configuration partition contains its own `train` and `test` event splits: the number identifies the partition, while `train` or `test` identifies the event split. The standard ten-partition model recipes combine all ten partitions. Configuration `1` provides a one-partition subset for a small experiment; the configured training corpus spans all ten.

The on-disk layout is:

```text
<data root>/<dataset name>/<configuration>/<version>/
```

For example:

```text
data/tfds/tensorflow_datasets/cld/cld_edm_ttbar_pf/1/3.4.0/
```

Pass the detector-level directory containing the dataset-name directories as `--data-dir`; for this example it is `data/tfds/tensorflow_datasets/cld`.

## Published availability

The [Hub](https://huggingface.co/datasets/jpata/particleflow/tree/main/tensorflow_datasets) publishes configuration 1 of each dataset. As checked on 1 December 2026 ([revision `aa3317c6`](https://huggingface.co/datasets/jpata/particleflow/tree/aa3317c6fac2c13f67f50917417073a6837e2710/tensorflow_datasets)), these recipe versions are published:

| Representation | Detector | Published datasets | Version | Events (train / test) |
|---|---|---|---|---|
| Tracks and clusters | CLD | `cld_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_pf` | 3.4.0 | about 4,500 / 500 per sample |
| Tracks and clusters | CLICdet | `clic_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_pf` | 3.4.0 | about 4,500 / 500 per sample |
| Tracks and clusters | IDEA | `idea_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_pf` | 0.5.0 | about 8,000 / 2,000 per sample |
| Tracks and clusters | ILD@FCC-ee | `ild_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_pf` | 0.2.0 | about 45,000 / 5,000 per sample |
| Tracks and clusters | ColliderML | `colliderml_{ttbar,dihiggs,ggf,hidden_valley,higgs_portal,zprime,pileup_only}_nopu_pf` | 1.5.0 | about 90,000 / 10,000 per sample; `pileup_only` 553,876 / 61,425 |
| General | ColliderML | `colliderml_ttbar_full` | 1.0.0 | 90,000 / 10,000 |

The CLD, CLICdet, IDEA and ILD datasets come from the [Key4hep v1.4.0 Snakemake campaign](key4hep-50k.md). For CLD and CLICdet, the production has ten configurations; only configuration 1 is on the Hub. Some samples have slightly fewer events than nominal, because postprocessing drops events it cannot convert.

On the Grid only ([WebDAV](webdav.md)):

| Detector | Datasets | Version | Events per sample | Campaign |
|---|---|---|---:|---|
| CLD | `cld_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 3.5.0 / 1.2.0 | 1,000,000 | `v1.4.0_1m` |
| CLICdet, 365 GeV | `clic_edm_{ttbar,ww_fullhad,qq}365_{pf,full}` | 3.5.0 / 1.2.0 | 1,000,000 | `v1.4.0_1m` |
| ILD@FCC-ee | `ild_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 0.4.0 / 1.2.0 | 1,000,000 | `v1.4.0_1m` |
| IDEA | `idea_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 0.6.0 / 1.2.0 | about 200,000 | `v1.4.0_200k` |

These are the [1M-event Key4hep datasets](key4hep-1m.md), the largest
available. The versions are given as track/cluster / general.

Not yet published at the recipe version:

| Selection | Recipe version | Newest on the Hub |
|---|---|---|
| General datasets of CLD, CLICdet, IDEA and ILD@FCC-ee (`*_full`) | 1.0.0 | Not on the Hub; all ten configurations are on the Grid ([WebDAV](webdav.md)), campaign `v1.4.0_50k_full`. The Hub still holds the retired CLD and CLICdet `*_hits` 3.2.2 datasets, which the current code does not read |
| `colliderml_ttbar_full`, configurations 2–10 | 1.0.0 | On the Grid only; each configuration is about 100 GB |
| ColliderML pileup-200 tracks and clusters | 1.5.0 | 1.4.0 |
| CMS, MAIA | | Not published |

The Hub also keeps older track/cluster versions, such as CLD and CLICdet 3.3.0 and IDEA 0.3.0, and CLD `ZZ` up to 3.3.0. The repository's `root/` and `parquet/` directories hold the reconstructed and postprocessed files of the v1.4.0 samples; `parquet/` also has the ColliderML ttbar samples. Use the version your recipe names, and do not rename a dataset directory to a different version.

The `tfds_mapping`, `tfds_full_mapping`, and model dataset entries in [`particleflow_spec.yaml`](https://github.com/jpata/particleflow/blob/main/particleflow_spec.yaml) define what the current code expects. For scientific provenance and citations, use the [publication map](../science/publications.md).
