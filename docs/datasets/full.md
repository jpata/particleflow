# General datasets: tracks, clusters and hits

A general (`*_full`) dataset stores every event in four **element kinds**. All
four describe the same event and share one set of target particles, so training
can use any combination of them.

| Element kind | Array | One row is | Features |
|---|---|---|---:|
| `track` | `X_track` | A reconstructed track: momentum, direction and helix parameters | 16 |
| `cluster` | `X_cluster` | A reconstructed calorimeter cluster: energy, position and shape | 19 |
| `hit_tracker` | `X_hit_tracker` | One tracker measurement: position, time and detector location | 15 |
| `hit_calo` | `X_hit_calo` | One calorimeter cell: energy, position, time and detector location | 15 |

ColliderML tracks and clusters have 17 features each. Every kind has a label
matrix `ylabel_<kind>` with one row per element, described under
"Per-element labels" below.

![One CLD ttbar event in the four element kinds, coloured by the class of the owning target particle.](https://huggingface.co/jpata/particleflow/resolve/main/images/full_datasets/cld_ttbar_event.png)

The figure shows one CLD ttbar event in the transverse plane. Each element is
coloured by the class of the target particle that owns it; grey elements have no
target. The same view exists for
[CLICdet](https://huggingface.co/jpata/particleflow/resolve/main/images/full_datasets/clic_ttbar_event.png),
[ILD@FCC-ee](https://huggingface.co/jpata/particleflow/resolve/main/images/full_datasets/ild_ttbar_event.png),
[IDEA](https://huggingface.co/jpata/particleflow/resolve/main/images/full_datasets/idea_ttbar_event.png) and
[ColliderML](https://huggingface.co/jpata/particleflow/resolve/main/images/full_datasets/colliderml_ttbar_event.png).

## Event sizes

![Elements per ttbar event for each element kind and detector.](https://huggingface.co/jpata/particleflow/resolve/main/images/full_datasets/elements_per_event.png)

Median number of elements in a ttbar event:

| Detector | Tracks | Clusters | Tracker hits | Calorimeter hits | Target particles |
|---|---:|---:|---:|---:|---:|
| CLD | 52 | 96 | 926 | 8,882 | 103 |
| CLICdet | 51 | 93 | 856 | 9,120 | 106 |
| ILD@FCC-ee | 69 | 96 | 10,579 | 7,548 | 104 |
| IDEA | 22 | 5,382 | 8,208 | 17,080 | 90 |
| ColliderML (no pileup) | 62 | 692 | 4,316 | 30,010 | 242 |

For CLD, CLICdet and ILD the two hit kinds together have about 100 times more
elements than tracks and clusters, which sets the memory and time needed for
training. Regenerate the figures and the numbers with:

```bash
PYTHONPATH=. uv run python3 scripts/plot_full_datasets.py \
  --dataset cld=/path/to/cld/tfds --dataset colliderml=/path/to/colliderml/tfds \
  --output-dir local_test_data/full_dataset_figures
```

## Datasets

| Detector | TFDS names | Events per sample | Version | Energy |
|---|---|---:|---|---|
| CLD, ILD@FCC-ee | `<det>_edm_{ttbar,ww_fullhad,qq}_full` | 1,000,000 | 1.2.0 | 365 GeV |
| CLICdet | `clic_edm_{ttbar,ww_fullhad,qq}365_full` | 1,000,000 | 1.2.0 | 365 GeV |
| IDEA | `idea_edm_{ttbar,ww_fullhad,qq}_full` | about 200,000 | 1.2.0 | 365 GeV |
| CLD, ILD@FCC-ee | `<det>_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_full` | 50,000 | 1.0.0 | 365 GeV; Z samples 91 GeV |
| CLICdet | `clic_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_full` | 50,000 | 1.0.0 | 380 GeV; Z samples 91 GeV |
| IDEA | `idea_edm_{ttbar,ww_fullhad,qq,z_qq,z_tautau}_full` | 10,000 | 1.0.0 | 365 GeV; Z samples 91 GeV |
| ColliderML, no pileup | `colliderml_{ttbar,dihiggs,ggf,hidden_valley,higgs_portal,zprime}_full` | about 1,000,000 | 1.1.0 | |
| ColliderML, pileup 200 | `colliderml_ttbar_pu200_full` | Builder only | 1.1.0 | |
| MAIA | `maia_edm_{ttbar,vbf_hbb,qq}_full` | Builder only | 1.0.0 | |

Every dataset has configurations 1–10. A configuration holds a tenth of the
events, split 90/10 into `train` and `test`. All builders write ArrayRecord
files, which are read with `as_data_source()`.

- **Version 1.2.0** is the [1M-event Key4hep release](key4hep-1m.md), which
  lists the sizes and the download commands. It adds the reference candidates
  `ycand`: one row per track and cluster, with all tracks before the clusters.
  CLD, CLICdet and ILD store the Pandora candidates; IDEA stores an oracle
  built from truth. The hit recipes in `particleflow_spec.yaml` train on its
  ttbar, WW and qq samples.
- **Version 1.0.0** of the Key4hep detectors is the
  [Snakemake campaign](key4hep-50k.md). It has no `ycand`, and it is the
  only version with the 91 GeV Z samples.
- **ColliderML.** Version 1.1.0 has the same inputs and labels as 1.0.0 and
  corrects the targets: the truth particles of 1.0.0 have no azimuth, and the
  truth jets are reclustered. Only `colliderml_ttbar_full` exists at 1.0.0;
  use it to reproduce existing runs and 1.1.0 otherwise. One configuration is
  80–165 GB.

Each Key4hep dataset has a track/cluster (`*_pf`) dataset with the same
events.

CLD has further builders that are not produced by default: `zz`, the 240 and
365 GeV `zh_tautau` and `zz_tautau` samples, and `ttbar` and `z_tautau` for the
[calorimeter granularity scans](https://github.com/jpata/particleflow/blob/main/scripts/cld_ecal_readout/GRANULARITY_SCAN.md).

The [catalog](catalog.md#published-availability) lists what is on the Hub. All
configurations of version 1.2.0 and of ColliderML are on the Grid
([WebDAV](webdav.md)), under `<detector>/v1.4.0_1m/` (IDEA:
`idea/v1.4.0_200k/`) and `colliderml/`. Of version 1.0.0, the Grid has only
ILD (`ild/v1.4.0_50k_full/`); the Hub has configuration 1 of every detector.

The track/cluster datasets (`*_pf`, [tracks and clusters](track-cluster.md))
remain the input of the standard MLPF recipes. The general datasets are the only
datasets with hits: the earlier `*_hits` datasets and their builders were
removed, and the current code does not read them.

## Targets

The target particles are the visible status-1 (or surrogate) generator particles,
with the same visibility rule as the track/cluster view. Unlike that view, no
reconstructed object is needed to represent a particle, and particles are not
merged. A visible particle is a target if at least one element of any kind is
labelled with it. `target_energy_accounting` records the source, invisible,
unlabelled and target energy (GeV) and closes per event.

`ytarget_particles` stores one row per target in the
[ParticleFeatures](../reference/configuration.md) layout. Column 0 is the class
index (`[0, 211, 130, 22, 11, 13]`), using the truth charge. When the training
selection contains no tracking element of a charged particle, the loader maps it
to its neutral counterpart. A tracking element is a track, or a tracker hit the
particle produced itself.

## Per-element labels

Each element kind has a label matrix `ylabel_<kind>` aligned with `X_<kind>`:

| Column | Meaning |
|---|---|
| `particle_number` | Owning target row (1-based, 0 = background). The target ancestor with the largest truth weight; descendant hits count for their ancestor. |
| `instance_number` | Row in `target_instances` of the simulated particle that produced the dominant part of the element |
| `origin` | How the element relates to its target (table below) |
| `purity` | Fraction of the element's truth weight contributed by its owning target |
| `true_px`, `true_py`, `true_pz` | Simulated momentum (GeV) of the producing particle at a tracker hit; zero for other elements |

| `origin` | Name | Meaning |
|---:|---|---|
| 0 | `none` | Background or no truth link |
| 1 | `primary` | Produced by the target particle itself (tracker hits: outgoing leg) |
| 2 | `primary_looping` | Tracker hit of the target itself on an inward-moving leg (p·r < 0) |
| 3 | `primary_unsaved_secondary` | Tracker hit attributed to the target but produced by a secondary not stored as an MC particle (SimTrackerHit quality bit 30, for example a delta ray) |
| 4 | `decay_product` | Produced by a descendant created in a decay of its parent: a long-lived species (π±, K, K0S/K0L, Λ, Σ, Ξ, Ω, μ, π0) whose products at that vertex are all allowed decay products (for example π→μν, K0S→ππ, Λ→pπ) |
| 5 | `secondary` | Produced by another descendant: interaction products, conversions, bremsstrahlung, delta rays |

The simulator's "decayed in tracker/calorimeter" status is set whenever a track ends
there, including inelastic interactions, so it is not used to identify decays.

Producers come from the direct truth links, before descendants are folded into
their status-1 ancestor (key4hep; IDEA and ColliderML are listed below):
- tracker hits: SimTrackerHit → MCParticle;
- calorimeter hits: the largest `CalohitMCTruthLink` contribution;
- tracks: the largest `SiTracksMCTruthLink` weight;
- clusters: their hits' truth energy.

`target_instances` has one row per producing particle:
`instance_number, particle_number, origin, PDG, charge, pt, eta, sin_phi, cos_phi, energy, vertex_x, vertex_y, vertex_z`.
The vertex is the production vertex in mm.

### Why the origin labels matter

`particle_number` alone is inclusive. It assigns the hits of decay products and
other secondaries to the status-1 ancestor. On 20 converted CLD ttbar events
(1,012 tracker hits per event on average), charged-particle circle fits from
truth-labelled tracker hits give these relative-pT 68% half-widths:

| Tracker hits used | Half-width | Within 5% |
|---|---:|---:|
| all hits with the particle's `particle_number` | 17.6% | 66% |
| hits with `origin == primary` | 0.9% | 92% |

Origin shares among labelled CLD tracker hits are:

| Origin | Share |
|---|---:|
| primary | 62% |
| primary looping | 3% |
| primary, unsaved secondary | 3.5% |
| decay product | 5% |
| other secondary | 20% |

Training selection:
- Supervise primary trajectories with the `primary` origin.
- Use `particle_number` for energy flow and particle-level targets.
- Use `instance_number` to supervise secondaries as separate instances.

## Training

Every hit recipe uses HEPTv2 with the set output on the latest general datasets: version 1.2.0 for CLD, CLICdet (365 GeV), ILD and IDEA, 1.1.0 for ColliderML and 1.0.0 for MAIA.

| Recipe | Model family | Notes |
|---|---|---|
| `pyg-cld-hits-heptv2-set-v1` | `cld_hits` | Recommended CLD model; base of the other recipes |
| `pyg-cld-hits-heptv2-sector-set-v1` | `cld_hits` | Phi-sectorized decoder attention |
| `pyg-clic-hits-heptv2-set-v1` | `clic_hits` | 4 T field for the optional fit readout |
| `pyg-idea-hits-heptv2-set-v1` | `idea_hits` | Drift-chamber events need activation checkpointing on small GPUs |
| `pyg-ild-hits-heptv2-set-v1` | `ild_hits` | TPC events have about 10⁴ tracker hits; use activation checkpointing on small GPUs |
| `pyg-maia-hits-heptv2-set-v1` | `maia_hits` | 512 slots, 5 T field; needs activation checkpointing |
| `pyg-colliderml-hits-heptv2-set-v1` | `colliderml_hits` | 512 slots, 3 T field |

Set mode requires a `*_full` dataset. There are no attention-backbone or
elementwise-output hit recipes.

| Option | Default | Meaning |
|---|---|---|
| `full_elements` | `[hit_tracker, hit_calo]` | Element kinds, in element-type order (type = position + 1). Kinds: `track`, `cluster`, `hit_tracker`, `hit_calo`. |
| `model.set_decoder.hit_grouping_origins` | `null` (inclusive) | Origin codes that count as members of a particle in the hit-grouping loss, e.g. `[1]` |
| `model.set_decoder.hit_grouping_excluded_as` | `ignore` | Excluded members get zero weight (`ignore`) or are supervised as background (`background`) |

The default selection reproduces the legacy hit input layout: tracker hits are
type 1, calorimeter hits type 2, 15 raw hit features, input type `hits`. Other selections pad each kind to the
widest kind's feature count (`input_dim` and `elemtypes_nonzero` follow the
selection), and the batch's `input_type_id` is `full`. In mixed selections the
hit feature engineering runs only on hit rows; tracks and clusters keep their raw
features. Batches expose the labels as `batch.ylabel`.

For example, train the CLD recipe on tracks and calorimeter hits, with only
primary hits as members of a particle in the hit-grouping loss:

```bash
python mlpf/pipeline.py --spec-file particleflow_spec.yaml \
  --model-name pyg-cld-hits-heptv2-set-v1 --production-name cld \
  --data-dir /path/to/tensorflow_datasets train --gpus 1 \
  --full_elements [track,hit_calo] \
  --model.set_decoder.hit_grouping_origins [1]
```

Hit events need far more memory than track/cluster events. Before a long run,
train a few hundred steps with the recipe for your detector, measure the peak
host and GPU memory, and set the batch size and number of workers from that
measurement.

### Tracks and clusters

`full_elements: [track, cluster]` gives the column layout of the detector's
track/cluster (`*_pf`) datasets: tracks are type 1 and clusters type 2. Engineered
hit features exist only on hit rows, so selections without hits must set
`--model.hit_feature_engineering.enabled false` (the configuration is rejected
otherwise). A hit recipe with `--full_elements [track,cluster]` then has the
input encoder and backbone of a `*_pf` model with the same model settings.
Input normalization and the feature bag apply, with the statistics of the
general dataset (`<detector>_full_<version>.yaml`). Checkpoints of these
selections that still have the all-zero hit-feature input columns load
unchanged: the columns are dropped on load.

### Categorical hit types

New model recipes default to `model.hit_type_encoding: categorical` whenever they select tracker or calorimeter hits, regardless of the backbone. The model decodes and zeros the original `type` column on hit rows, then appends 27 bounded features to the encoder input. Track and cluster rows in mixed selections get zeros in the new columns and keep every original feature. Track-and-cluster-only selections do not add any columns. The raw TFDS format, decoder inputs other than the masked column, and original `subdetector`, `system`, `side`, and `layer` features stay unchanged.

| Detector | What gets encoded |
|---|---|
| CLD, CLIC, ILD, MAIA | Packed calorimeter kind, subsystem, and layout as one-hot groups. Depth is `layer / (layer + 32)`, with a validity bit so that an absent depth differs from layer zero. Missing codes can use the calibrated view's ECAL/HCAL label, without inventing a layout or depth. ILD additionally decodes the tracker composite-space-point and one-dimensional flags. |
| IDEA | Cherenkov and scintillation channels, plus the drift-chamber wire flag. |
| ColliderML | ECAL or HCAL, barrel or endcap, and endcap side from the ODD region in `subdetector`. Its constant placeholder `type` does not provide a depth. |

Keep the raw input batch in FP32 before autocast. The categorical indicators are already 0/1 and do not need standardization. The packed tracker flags in ILD are defined in [LCIO](https://www.desy.de/~dudarboh/lcio_doc/html/structUTIL_1_1ILDTrkHitTypeBit.html).

Saved configurations without `hit_type_encoding` still use their original layout. Set `--model.hit_type_encoding raw` to opt out or load old weights through a current recipe. Set `--model.zero_hit_type true` for the legacy zero-only behavior without adding categorical columns, unless you explicitly select `categorical`.

### Input comparison

The `key4hep_full_inputs_100k` [scenario](../training/scenarios.md) trains the
HEPTv2 set recipe on three element selections per detector for 100,000 steps
(seed 12345). The table gives the validation particle F1, averaged over the
checkpoints from 96,000 to 100,000 steps. These runs used version 1.0.0
(50,000 events per sample; CLICdet at 380 GeV), before the recipes moved to
1.2.0:

| Detector | Tracker + calorimeter hits | Tracks + calorimeter hits | Tracks + clusters |
|---|---:|---:|---:|
| CLD | 0.801 | 0.868 | 0.876 |
| CLICdet | 0.850 | 0.867 | 0.887 |
| ILD@FCC-ee | 0.721 | 0.803 | 0.841 |
| IDEA | 0.667 | 0.719 | 0.692 |

The runs are not matched in every setting:
- The ILD and IDEA raw-hit runs used global batches of 16 and 8; all other runs
  used 32.
- Validation used 128 events for tracks + clusters and 1,024 for the other
  selections.
- On the test events of CLD, CLICdet and ILD, the tracks + clusters selection
  retains 10–13% fewer targets than raw hits, because a target needs a selected
  element.

`key4hep_full_inputs_10k` is a 10,000-step version of the hit and
tracks + calorimeter hits runs that fits 8 GB GPUs.

## Values repaired when read

The loader corrects three kinds of stored hit values when it reads an event
(`mlpf/model/full_view.py`). The stored arrays are unchanged, so code that
reads the TFDS files directly sees the stored values.

**Azimuth, every detector.** The stored hit `sin_phi` and `cos_phi` are `y / r`
and `x / r` with `r` the distance of the hit from the origin, not from the beam
axis, so they shrink towards the endcaps
([issue 629](https://github.com/jpata/particleflow/issues/629)). They are read
as the sine and cosine of the azimuth of the hit position. ColliderML tracker
hits store no direction (0 in both) and are left as they are.

**Hit time.** Times far outside the bunch crossing, or that are not
measurements, are replaced as `HIT_TIME_REPAIRS` says:

| Detector | Tracker hit time | Calorimeter hit time |
|---|---|---|
| IDEA | Clipped to 0–500 ns; vertex-detector hits read 0 | Outside 0–500 ns reads 0 |
| ILD@FCC-ee | Clipped to 0–500 ns | Clipped to 0–500 ns |
| ColliderML | Clipped to 0–500 ns | Not stored (0) |
| CLD, CLICdet, MAIA | Unchanged | Unchanged |

The reasons are given per detector under [Detector specifics](#detector-specifics).
The [input normalization statistics](../training/train.md#input-normalization)
of the general datasets describe the values as read.

## Produce

The key4hep (CLD, CLIC, MAIA, IDEA, ILD) and ColliderML postprocessors write the
full view into every Parquet file next to the track/cluster targets:
`ylabel_{track,cluster,hit_tracker,hit_calo}`, `target_particles`,
`target_instances`, `target_energy_accounting` and `targetjet_full`. Parquet
files written before version 1.0.0 lack these fields, and the builders reject
them; rerun postprocessing on the ROOT files to regenerate them.

```bash
PROD=cld pixi run snakefile
PROD=cld pixi run tfds_full
```

`pixi run tfds_full` builds the version named in the production's
`tfds_full_mapping`, which is 1.0.0 for the Key4hep detectors. Set it to
1.2.0 to include `ycand`; a manual `tfds build` of a CLD, CLICdet, ILD or
IDEA builder writes 1.2.0 by default. For a large sample, the
[direct runner](key4hep-1m.md#produce-paired-tfds-directly-on-tallinn)
produces both views at once without keeping ROOT or Parquet files.

Each `tfds_full` job reads one sample's `post/<process_name>/` directory and
writes to the production's `tfds/` directory, next to the `*_pf` datasets. It
uses the same deterministic file split as the track/cluster datasets: a sorted
90/10 train/test split, then ten configurations per split. Event-disjoint
`train/` and `test/` subdirectories override the split. For a manual build:

```bash
PYTHONPATH=. tfds build mlpf/heptfds/cld_full/ttbar.py --config 10 \
  --manual_dir /path/to/manual --data_dir /path/to/tensorflow_datasets
```

The v1.4.0 general datasets were built in a second workspace,
`<detector>/v1.4.0/50k_full/`, by postprocessing the ROOT files of the existing
`50k/` production again. The Grid campaign `v1.4.0_50k_full` has that layout.
A new production needs only one workspace.

The builder validates:
- input/label alignment;
- particle and instance references;
- that every element's instance belongs to its owning particle;
- origin codes;
- that each target labels at least one element;
- energy accounting.

After a build, read one event from the directory of the name, configuration and version you built:

```bash
uv run python - <<'PY'
import tensorflow_datasets as tfds

builder = tfds.builder_from_directory("/path/to/tensorflow_datasets/cld_edm_ttbar_full/1/1.0.0")
event = builder.as_data_source(split="train")[0]
for kind in ("track", "cluster", "hit_tracker", "hit_calo"):
    print(kind, event[f"X_{kind}"].shape, event[f"ylabel_{kind}"].shape)
print("targets", event["ytarget_particles"].shape)
PY
```

Every element kind must have the same number of input and label rows.

### ColliderML

The six no-pileup samples have about 1,000,000 events each. The pileup-200
dataset has a builder but has not been produced, and has no training recipe.
The repository has the builders of the two ttbar datasets only. ColliderML is converted
from the release on the Hugging Face Hub. On Tallinn,
one command submits a Slurm array that streams each shard's source tables to
node-local scratch and converts it, followed by ten jobs that build the TFDS
configurations. No local copy of the release is needed.

```bash
scripts/tallinn/colliderml_full_submit.sh ttbar_pu0 mlpf/heptfds/colliderml_full/ttbar \
  /path/to/converted/ttbar_pu0 /path/to/colliderml/tfds
```

At Flatiron, build from a local copy with
`sbatch --array=1-10 scripts/flatiron/colliderml_tfds.sh pu0 /path/to/parquet full`.

Rerun the Tallinn command to retry failed shards; finished shards are skipped. The
converted Parquet is an intermediate of about 1.5 GB per shard and can be deleted
once the datasets are built. Each TFDS job needs up to 40 hours and about 300 GB
of node-local scratch.

## Detector specifics

The strict Parquet validator applies the builder checks above to every event
(`full_view_labels` gate). It was run on converted events of CLD, CLIC, MAIA,
IDEA and ColliderML without pileup. ILD was checked by the builder during its
production. The remaining validator failures listed below concern the
track/cluster view or the source files, not the full-view labels.

**CLD.**
- Uses the shared key4hep path at 2 T. The label studies under
  [Why the origin labels matter](#why-the-origin-labels-matter) are from CLD.

**CLIC.**
- Uses the shared key4hep path and the CLD collection names.
- On converted ttbar events, fits to primary tracker hits give a 0.7% relative-pT half-width (6.6% with inclusive `particle_number`), at 4 T.
- The strict validator passes all gates on ttbar. On qq, the Pandora baseline energy and target-truth closure gates of the track/cluster view fail.

**MAIA.**
- Uses the shared key4hep path at 5 T. With MuColl v3.2 (`--detector maia`), the postprocessor decodes tracker `system`, `side` and `layer` using the simulated-hit collection’s CellIDEncoding. MuColl v2.9 (`--detector maia_v29`) has no encoding metadata, so those fields are zero.
- The event sizes and validation results below are from the MuColl v2.9 sample.
- ttbar events have about 10⁵ calorimeter hits (up to 1.4 × 10⁵) and up to about 400 targets, so the recipe uses 512 slots and activation checkpointing.
- Tracks are sparse (some events have none).
- On converted ttbar events, fits to primary tracker hits give a 0.35% relative-pT half-width (1.2% with inclusive `particle_number`).
- The strict validator fails the calorimeter hit energy, track target direction and Pandora baseline energy gates. The tracker hit momentum gate passes when it uses primary-origin hits.

**ILD.**
- Uses the shared key4hep path at 2 T with the `MarlinTrkTracks` and the ILD hit collections.
- Tracker hits come from the vertex detector, the inner tracker, the TPC and the SET, each linked through its digitization relation to the simulated hit. A ttbar event has about 10⁴ tracker hits, mostly from the TPC.
- `system`, `side` and `layer` are zero, because the reconstruction output carries no CellIDEncoding metadata.
- TPC hits store no time (0). Hits of late secondaries in the silicon trackers and the muon system reach 0.2 ms, so hit times are [clipped when read](#values-repaired-when-read).
- Tracks are labelled from their hits as in the [track/cluster view](ild.md#inputs-and-targets); tracks that match no target particle keep label 0.

**IDEA.**
- Tracker hits come from the vertex detector (`VTXB/VTXD`), the silicon wrapper (`SiWrB/SiWrD`) and the drift chamber (`DCHDigis`, or `DCH_DigiCollection` in files reconstructed with the older digitizer), each linked digi → SimTrackerHit → MCParticle.
- `system` codes are 1/2 for the vertex barrel/endcap, 3 for the drift chamber and 5/6 for the silicon wrapper barrel/endcap.
- `side` and `layer` are zero, because the files carry no CellIDEncoding metadata.
- Drift-chamber hits (`type` = 1) store the position on the sense wire without the drift distance, so they are not suitable for circle fits. An event has 1–4 × 10⁴ of them.
- Calorimeter hits are the separate Cherenkov (`type` 1) and scintillation (`type` 2) channels. Their signals are not calibrated particle energy.
- Hit times are [repaired when read](#values-repaired-when-read):
  - Vertex-detector times are smeared by 1,000 ns in the digitization and carry no information. They are read as 0.
  - About 0.04% of the calorimeter hits store an overflowed time of arrival near 4.3 × 10⁸ ns. They are read as 0, which no valid calorimeter hit has: valid times start at the 5 ns readout gate.
  - Other tracker times are clipped to 0–500 ns. Drift-chamber times (7–451 ns) include the drift and are unchanged; late silicon-wrapper hits of secondaries are clipped.
- Tracks are the fitted `FittedTracks`, labelled as in the [track/cluster view](idea.md#inputs-and-targets); `--idea-track-source truth_seeded` selects the truth-seeded `TracksFromGenParticles` of older files. Clusters use `ClusterMCParticleLinks`.
- On converted ttbar events, fits to primary silicon hits give a 0.6% relative-pT half-width (17% with inclusive `particle_number`).

**ColliderML.**
- Producers come from `tracker_hits.particle_id` and `calo_hits.contrib_particle_ids`. Target ownership uses the converter's leaf walk, so the owning target matches the existing attribution.
- ColliderML stores Geant4 shower particles. Deposits of particles produced beyond the tracker envelope (r > 1150 mm or |z| > 3100 mm) are credited to the ancestor that entered the calorimeter, as in key4hep.
- Tracker hits have no simulated momentum. `true_px/py/pz` stay zero, and inward legs are found from the time-ordered hit radius of each producer.
- There is no unsaved-secondary flag.
- Tracker hits store position and time only: `et`, `eta`, `sin_phi`, `cos_phi` and `energy` are 0. Their times reach 1 ms for late secondaries, and 3–4% are later than 500 ns, so they are [clipped when read](#values-repaired-when-read). Calorimeter hits store no time (0).
- Secondary electrons (delta rays, conversions) are stored as separate particles, so about half of the labelled tracker hits are `secondary`.
- Tracks and clusters use the 17-column union layout, and the pileup reference fields `genmet_withpu`/`genjets_withpu` are copied through.
- On 20 converted events, fits to primary tracker hits give a 5% relative-pT half-width (68% within 5%), at 3 T.
