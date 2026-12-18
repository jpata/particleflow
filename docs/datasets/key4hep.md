# Shared Key4HEP data production

CLD and CLICdet share the Key4HEP/EDM4hep production and postprocessing path for both the [track/cluster](track-cluster.md) and the [general](full.md) datasets. This page records the common workflow; use [Generate a dataset](generate.md) for the full execution procedure. IDEA, ILD@FCC-ee, MAIA, and the CLD granularity scans use the same postprocessor with detector-specific options; see their dataset pages. The [Key4hep v1.4.0 Snakemake campaign](key4hep-50k.md) runs CLD, CLICdet, IDEA and ILD together on Tallinn, and the [1M-event datasets](key4hep-1m.md) are produced one sample at a time.

## Requirements

Both recipes use the Key4HEP AlmaLinux 9 container configured in `particleflow_spec.yaml`. Initialize submodules before generating data:

```bash
git submodule update --init --recursive
```

CLD uses the detector configuration under `mlpf/data/key4hep/gen/cld/CLDConfig`. CLIC uses `mlpf/data/key4hep/gen/clic` and its detector software. Generate files with the EDM4hep collections expected by `mlpf/data/key4hep/postprocessing.py`.

## Training samples

| Production | Centre-of-mass energy | Configured TFDS samples |
|---|---:|---|
| CLD | 365 GeV; 91 GeV for Z samples | `ttbar`, fully hadronic `WW`, inclusive `qq`, `Z→qq`, and `Z→tautau` |
| CLICdet | 380 GeV; 91 GeV for Z samples | `ttbar`, fully hadronic `WW`, inclusive `qq`, `Z→qq`, and `Z→tautau` |
| CLICdet, [1M-event datasets](key4hep-1m.md) | 365 GeV | `ttbar`, fully hadronic `WW`, and inclusive `qq`, as `clic_edm_<sample>365_pf` |

CLD also configures particle-gun and additional 91/240/365 GeV samples for detector studies. The `tfds_mapping` and `tfds_full_mapping` entries restrict training-data production to the samples in the table.

In the productions of `particleflow_spec.yaml`, track/cluster datasets have version 3.4.0 and the [general datasets](full.md) version 1.0.0, both with configuration partitions 1--10. The [1M-event datasets](key4hep-1m.md) have versions 3.5.0 and 1.2.0. The default model recipes (`pyg-cld-v1`, `pyg-clic-v1` and the hit recipes) select `ttbar`, `WW`, and `qq`; the `pyg-cld-key4hep-v140` and `pyg-clic-key4hep-v140` recipes use all five samples. CLD also has a `ZZ` builder, which is not produced by default.

## Detector commands and paths

Use one production at a time:

```bash
PROD=cld pixi run gen -- --dry-run --printshellcmds
PROD=clic pixi run gen -- --dry-run --printshellcmds
```

For either detector, the path evolves as:

```text
<workspace>/gen/<EDM4hep-process>/root/*.root
    -> <workspace>/post/<EDM4hep-process>/*.parquet
    -> <workspace>/tfds/<dataset>/<configuration>/<version>/
```

The shared postprocessor writes the track/cluster view and the [general view](full.md) (tracks, clusters and hits with truth labels) to Parquet. `pixi run tfds` builds track/cluster datasets. `pixi run tfds_full` builds the general `*_full` datasets.

## Validate postprocessing

Run strict validation before either TFDS build. For CLD:

```bash
uv run python tests/validate_parquet.py \
  --input /path/to/cld-workspace/post/p8_ee_ttbar_ecm365 \
  --detector cld \
  --max-events 20 \
  --plots-dir validation_plots/cld
```

For CLIC, change the process to `p8_ee_ttbar_ecm380` and `--detector clic`. Passing a directory validates every `.parquet` file directly inside it and gives each file a separate plot/report directory.

The validator checks schema, detector-object relationships, energy accounting, target assignment, hit geometry, and baseline/truth consistency. A zero exit code is the gate for TFDS creation. Review `validation_report.json` and plots as well. A 20-event limit provides a quick gate; campaign-level closure uses a statistically representative sample.

## Build the representations

After validation:

```bash
PROD=cld pixi run tfds

# For studies requiring detector hits (general dataset)
PROD=cld pixi run tfds_full
```

Read one event from every resulting dataset/configuration using the method in [Download a dataset](download.md). Validate the training Parquet and TFDS artifacts at this stage. The standalone EDM4hep evaluator consumes ROOT files and checkpoints later for model evaluation.
