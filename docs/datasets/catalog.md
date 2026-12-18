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

CMS, CLD, CLIC, and ColliderML recipes use configuration partitions `1` through `10`; the IDEA and ILD@FCC-ee track/cluster datasets have only configuration `1`. All general datasets have ten, and in the [1M-event Key4hep datasets](key4hep-1m.md) the ILD@FCC-ee track/cluster datasets do too. A configuration partition contains its own `train` and `test` event splits: the number identifies the partition, while `train` or `test` identifies the event split. The standard ten-partition model recipes combine all ten partitions. Configuration `1` provides a one-partition subset for a small experiment; the configured training corpus spans all ten.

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

Data are published in two places. The
[Hub](https://huggingface.co/datasets/jpata/particleflow/tree/main/tensorflow_datasets)
holds configuration 1 of each dataset and needs no account. The Tallinn Grid
storage holds all configurations and needs a Grid certificate; see
[WebDAV](webdav.md).

### On the Hub

Configuration 1 only, at [revision `8e2fe55f`](https://huggingface.co/datasets/jpata/particleflow/tree/8e2fe55f9bc40c5d66c469e673ca3f31722f4366/tensorflow_datasets):

| Detector | Datasets | Tracks and clusters | General |
|---|---|---|---|
| CLD | `cld_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 3.4.0, 3.5.0 | 1.0.0, 1.2.0 |
| CLD | `cld_edm_{z_qq,z_tautau}_{pf,full}` | 3.4.0 | 1.0.0 |
| CLICdet, 380 GeV | `clic_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_{pf,full}` | 3.4.0 | 1.0.0 |
| CLICdet, 365 GeV | `clic_edm_{ttbar,ww_fullhad,qq}365_full` | Not published | 1.2.0 |
| IDEA | `idea_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 0.5.0 | 1.0.0, 1.2.0 |
| IDEA | `idea_edm_{z_qq,z_tautau}_{pf,full}` | 0.5.0 | 1.0.0 |
| ILD@FCC-ee | `ild_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 0.2.0 | 1.0.0, 1.2.0 |
| ILD@FCC-ee | `ild_edm_{z_qq,z_tautau}_{pf,full}` | 0.2.0 | 1.0.0 |
| ColliderML | `colliderml_{ttbar,dihiggs,ggf,hidden_valley,higgs_portal,zprime,pileup_only}_nopu_pf` | 1.5.0 | |
| ColliderML | `colliderml_ttbar_full` | | 1.0.0 |
| MAIA | `maia_edm_ttbar_{pf,full}` | 1.3.0 | 1.0.0 |

Versions 3.4.0, 0.5.0, 0.2.0 and general 1.0.0 are the datasets of the
[Key4hep v1.4.0 Snakemake campaign](key4hep-50k.md), which the track/cluster
recipes train on. Versions 3.5.0 and general 1.2.0 are configuration 1 of the
[1M-event Key4hep datasets](key4hep-1m.md); the hit recipes train on general
1.2.0. The Hub also keeps older versions
that no current recipe uses. CMS datasets are not on the Hub.

One configuration holds a tenth of a dataset:

| Dataset family | Events in configuration 1 (train / test) |
|---|---|
| Snakemake campaign: CLD and CLICdet, and ILD general | about 4,500 / 500 per sample |
| Snakemake campaign: IDEA | tracks and clusters about 8,000 / 2,000 per sample; general about 900 / 100 |
| Snakemake campaign: ILD tracks and clusters | about 45,000 / 5,000 per sample |
| 1M-event datasets | about 90,000 / 10,000 per sample (IDEA general: about 18,000 / 2,000) |
| ColliderML | about 90,000 / 10,000 per sample; `pileup_only` 553,876 / 61,425 |

Some samples have slightly fewer events than nominal, because postprocessing
drops events it cannot convert.

### On the Grid

All configurations, under the Grid TFDS root:

| Detector | Datasets | Version (tracks and clusters / general) | Events per sample | Directory |
|---|---|---|---:|---|
| CLD | `cld_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 3.5.0 / 1.2.0 | 1,000,000 | `cld/v1.4.0_1m` |
| CLICdet, 365 GeV | `clic_edm_{ttbar,ww_fullhad,qq}365_{pf,full}` | 3.5.0 / 1.2.0 | 1,000,000 | `clic/v1.4.0_1m` |
| ILD@FCC-ee | `ild_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 0.4.0 / 1.2.0 | 1,000,000 | `ild/v1.4.0_1m` |
| IDEA | `idea_edm_{ttbar,ww_fullhad,qq}_{pf,full}` | 0.6.0 / 1.2.0 | about 200,000 | `idea/v1.4.0_200k` |
| ILD@FCC-ee | `ild_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_{pf,full}` | 0.2.0 / 1.0.0 | 50,000 | `ild/v1.4.0_50k`, `ild/v1.4.0_50k_full` |
| ColliderML | `colliderml_{ttbar,dihiggs,ggf,hidden_valley,higgs_portal,zprime}_full` | 1.1.0 | about 1,000,000 | `colliderml` |
| ColliderML | `colliderml_{ttbar,dihiggs,ggf,hidden_valley,higgs_portal,zprime,pileup_only}_nopu_pf` | 1.5.0 | about 1,000,000 | `colliderml` |
| CMS | `cms_pf_{ttbar,qcd,ztt}` and their `_nopu` versions | 2.8.0 | | `cms` |
| MAIA | `maia_edm_ttbar_{pf,full}`, configurations 1–5 | 1.3.0 / 1.0.0 | 20,000 | `maia/8a4c7740` |

The first four rows are the [1M-event Key4hep datasets](key4hep-1m.md), the
largest available. `colliderml_ttbar_full` is also there at 1.0.0. One
configuration of a ColliderML general dataset is 80–165 GB.

### Produce locally

These selections are neither on the Hub nor on the Grid at the version the
recipes name:

| Selection | Version | How to get it |
|---|---|---|
| Configurations 2–10 of the CLD, CLICdet and IDEA Snakemake-campaign datasets, which the track/cluster recipes use | 3.4.0, general 1.0.0 | Run the [Snakemake campaign](key4hep-50k.md), or train with `--data_config 1` on the Hub data |
| ColliderML pileup-200 tracks and clusters | 1.5.0 | [Convert the release](colliderml.md#production); the Hub has 1.4.0 |
| CMS Run 3 at the production version | 3.2.0 | [CMS production](cms.md) |

Use the version your recipe names, and do not rename a dataset directory to a
different version. The Hub repository's `root/` and `parquet/` directories hold
reconstructed and postprocessed files of the v1.4.0 samples; `parquet/` also has
the ColliderML ttbar samples.

The `tfds_mapping`, `tfds_full_mapping`, and model dataset entries in [`particleflow_spec.yaml`](https://github.com/jpata/particleflow/blob/main/particleflow_spec.yaml) define what the current code expects. For scientific provenance and citations, use the [publication map](../science/publications.md).
