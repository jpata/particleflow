# Generate a dataset

Use this workflow to create a custom or unpublished dataset. New users should normally [download a prepared dataset](download.md), because detector production is site dependent and can require days, many batch jobs, and hundreds of GB or more.

This guide covers the shared Pixi/Snakemake procedure. Read [CMS data production](cms.md) or [CLD and CLIC production](key4hep.md) before launching a detector-specific campaign. For a two-file software check, use the [quickstart](../getting-started/quickstart.md).

The [1M-event datasets](key4hep-1m.md#produce-paired-tfds-directly-on-tallinn)
of CLD, CLICdet, IDEA and ILD have a dedicated workflow. It produces one
detector and sample at a time and keeps only the final track/cluster and
general TFDS datasets.

To budget a production, see [Estimate production cost](production-cost.md)
for the compute time and storage per event and how to convert them into a
funding estimate.

## Stages and gates

| Stage | Command | Input | Output | Gate before continuing |
|---|---|---|---|---|
| Simulation | `pixi run gen` | Production sample and detector configuration | ROOT/EDM files below `gen/` | Expected files exist and generation logs finish successfully |
| Postprocessing | `pixi run post` | Generated ROOT/EDM files | CMS pickle or Key4HEP Parquet below `post/` | Files open; for CLD/CLIC, strict Parquet validation passes |
| TFDS, track/cluster | `pixi run tfds` | Postprocessed files | Versioned TFDS directories below `tfds/` | Builder metadata and one event can be read |
| TFDS, general | `pixi run tfds_full` | Postprocessed Parquet for one physics sample | Versioned `*_full` TFDS below `tfds/` | Label alignment, references and energy accounting validate during the build |

Dataset-integrity gates establish the quality of upstream events before a long training run. Training and physics validation then answer downstream model and performance questions.

The resolved `productions.<name>.workspace_dir` contains:

```text
<workspace>/
├── gen/    # detector simulation ROOT/EDM output
├── post/   # postprocessed pickle or Parquet
└── tfds/   # dataset-name/configuration/version directories
```

Training reads `productions.<name>.tfds_dir` by default, which for the Key4hep
detectors is the [1M-event release](key4hep-1m.md). To train on your own
production, pass `--data-dir <workspace>/tfds`.

Workflow definitions, job scripts, logs, and `.done` markers are written under `snakemake_jobs/<production>/` in the repository. They are generated from `particleflow_spec.yaml` by `pixi run snakefile`, which every production task runs first, and are not tracked in git.

## Select and review a site

Install Pixi and Apptainer as described in [Installation](../getting-started/installation.md), then initialize the detector submodules:

```bash
git submodule update --init --recursive
```

`pixi.toml` is a tracked symbolic link. Point it explicitly at one profile with the replacement flag because the link already exists:

```bash
ln -sfn configs/local/pixi.toml pixi.toml
```

Select `configs/tallinn/pixi.toml` at Tallinn, `configs/lxplus/pixi.toml` at LXPlus, or the local profile for constrained work. Review its activation variables, scheduler profile, bind mounts, and storage paths. Tallinn is the reference full-production setup; LXPlus has partial test coverage.

Initialize the selected profile:

```bash
pixi run init
```

:::{warning}
Every production task depends on the profile's `setup` task. That task edits the active YAML merge key in `particleflow_spec.yaml` to select the site. Both the `pixi.toml` link and the specification can therefore appear modified in `git status`. Keep personal paths and site-only selections as reviewed local changes outside the documentation commit.
:::

Before running anything, review the selected entry under `productions` in `particleflow_spec.yaml`: workspace, sample list, seed ranges, events per job, containers, memory, runtime, and TFDS version. The checked-in paths are site examples that require adaptation in other environments.

## Generate and inspect the workflow

Choose exactly one production name from `productions` in `particleflow_spec.yaml`: `cms_run3`, `cld`, `clic`, `idea`, `ild`, `maia`, or one of the CLD granularity-scan productions (`cld_ecal_pitch_*`, `cld_hcal_pitch_*`). ColliderML is converted from the public release rather than simulated; see [ColliderML production](colliderml.md#production).

```bash
PROD=cld pixi run snakefile
```

This writes step-specific Snakefiles and job scripts below `snakemake_jobs/cld/`. Inspect the generated shell scripts before submission. Preview the simulation DAG and commands in Snakemake dry-run mode:

```bash
PROD=cld pixi run gen -- --dry-run --printshellcmds
```

For a small first production test, preview one Snakemake batch:

```bash
BATCH=1/100 PROD=cld pixi run gen -- --dry-run --printshellcmds
```

After checking the selected jobs, resource requests, output paths, and container mounts, remove `--dry-run`. `BATCH=1/100` partitions the top-level `all` input set. The dry-run output shows the exact event and job selection for the limited launch.

## Generate and postprocess data

```bash
PROD=cld pixi run gen
PROD=cld pixi run post
```

Assign one production per command and validate each campaign separately. Brace syntax such as `PROD={cms_run3,cld,clic}` creates one literal, invalid production value.

Generated scripts skip final data files that already exist, and Snakemake records completion with `.done` sentinels below `snakemake_jobs/<production>/`. A failed invocation can normally be rerun. Before deleting a sentinel, compare it with the corresponding data file and log; removing markers indiscriminately can repeat expensive work.

## Validate postprocessed data

For a CLD or CLIC Parquet file:

```bash
uv run python tests/validate_parquet.py \
  --input /path/to/workspace/post/p8_ee_ttbar_ecm365/reco_p8_ee_ttbar_ecm365_300000.parquet \
  --detector cld \
  --max-events 20 \
  --plots-dir validation_plots/cld
```

The validator runs every check, writes `validation_report.json` and plots, and exits nonzero if a check fails. Use the matching `clic` detector and process path for CLIC. CMS postprocessing emits compressed pickle and uses the [CMS-specific checks](cms.md).

## Build and verify TFDS

Build the track-and-cluster representation after the intermediate-data checks pass:

```bash
PROD=cld pixi run tfds
```

The same validated Parquet files supply the general representation, which adds tracker and calorimeter hits:

```bash
PROD=cld pixi run tfds_full
```

This builds the [general datasets](full.md) (tracks, clusters and hits with truth
labels) for every sample in the production's `tfds_full_mapping` (CLD, CLIC,
ILD, IDEA and MAIA). The generated jobs read each sample's `post/<process_name>/` directory and
split its Parquet files by source file, with separate train and test events.
ColliderML uses its Flatiron launcher with the `full` view, for example
`sbatch --array=1-10 scripts/flatiron/colliderml_tfds.sh pu0 /path/to/parquet full`.

Run `PROD=<production> pixi run snakefile` after changing a production workspace
or merging generator changes, then review the generated scripts before launch.

Adapt the metadata and single-event checks in [Download a dataset](download.md) to the workspace's `tfds/` directory and exact configured version. A successful read is the final dataset-production gate.

To make a completed version available from the Tallinn Grid storage endpoint,
follow the [WebDAV transfer guide](webdav.md).

## Publish selected outputs

Publishing changes a shared external repository. Authenticate with a Hugging Face account that has write access, and always preview the exact selection:

```bash
# One TFDS configuration and version
uv run python scripts/upload_hf.py tfds clic 1 \
  --version 3.5.0 \
  --dry-run

# At most two ROOT files from each configured CLIC sample
uv run python scripts/upload_hf.py root clic \
  --num-files 2 \
  --dry-run

# Parquet files corresponding to ROOT files already published on the Hub
uv run python scripts/upload_hf.py parquet clic \
  --dry-run
```

Use repeatable `--sample NAME` or `--dataset NAME` filters to reduce the selection. Verify the destination paths, version, file count, and total size before removing `--dry-run`. Existing files with the same path and size are skipped; `--force` explicitly authorizes replacement when the size differs.

For a campaign outside `particleflow_spec.yaml`, pass a reviewed `--workspace-dir`. Use portable variables or placeholders in committed documentation and automation.
