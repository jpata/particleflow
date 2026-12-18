# Key4hep v1.4.0 datasets: 1M events per sample

These are the largest Key4hep datasets: ttbar, fully hadronic WW and inclusive
qq events at 365 GeV in CLD, CLICdet, ILD@FCC-ee and IDEA, simulated and
reconstructed with key4hep-sim v1.4.0. Every event is stored in two views:

- `*_pf`: [tracks and clusters](track-cluster.md), the input of the standard
  MLPF recipes;
- `*_full`: the [general view](full.md) with tracks, clusters, tracker hits
  and calorimeter hits.

Both views of a sample hold the same events with the same configuration and
`train`/`test` assignment, so a model trained on one view can be compared
event by event with a model trained on the other.

## Datasets

| Detector | Events per sample | `_pf` datasets | `_pf` version | `_full` datasets | `_full` version |
|---|---:|---|---|---|---|
| CLD | 1,000,000 | `cld_edm_{ttbar,ww_fullhad,qq}_pf` | 3.5.0 | `cld_edm_{ttbar,ww_fullhad,qq}_full` | 1.2.0 |
| CLICdet | 1,000,000 | `clic_edm_{ttbar,ww_fullhad,qq}365_pf` | 3.5.0 | `clic_edm_{ttbar,ww_fullhad,qq}365_full` | 1.2.0 |
| ILD@FCC-ee | 1,000,000 | `ild_edm_{ttbar,ww_fullhad,qq}_pf` | 0.4.0 | `ild_edm_{ttbar,ww_fullhad,qq}_full` | 1.2.0 |
| IDEA | about 200,000 | `idea_edm_{ttbar,ww_fullhad,qq}_pf` | 0.6.0 | `idea_edm_{ttbar,ww_fullhad,qq}_full` | 1.2.0 |

- **Energy.** All four detectors use the same 365 GeV Pythia cards
  (`p8_ee_ttbar_ecm365`, `p8_ee_WW_fullhad_ecm365`, `p8_ee_qq_ecm365`). The
  CLICdet dataset names carry `365` to distinguish them from the 380 GeV
  CLICdet datasets.
- **Configurations and splits.** Each dataset has configurations 1–10. A
  configuration holds a tenth of the events, split 90/10 into `train` and
  `test`: about 90,000 / 10,000 events for CLD, CLICdet and ILD, and about
  18,000 / 2,000 for IDEA `_full`. IDEA `_pf` has a single configuration with
  about 160,000 / 40,000 events.
- **Reference candidates.** Both views store `ycand`, with one row per track
  and cluster and all tracks before the clusters. CLD, CLICdet and ILD use the
  Pandora particle-flow candidates. IDEA has no particle-flow reconstruction,
  so its `ycand` is an oracle built from truth and is not a physics baseline.
- **Format.** All datasets are ArrayRecord files, read with
  `as_data_source()`.

The inputs and targets are described on the [track/cluster](track-cluster.md)
and [general dataset](full.md) pages, and the detector-specific choices on the
[CLD and CLICdet](key4hep.md), [ILD](ild.md) and [IDEA](idea.md) pages.

The datasets have passed software and workflow checks, not physics
validation. The ILD and IDEA reconstruction in particular is still being
qualified; see the limitations on their pages.

## Sizes

| Detector | Sample | `_pf` | `_full` |
|---|---|---:|---:|
| CLD | ttbar | 13 GB | 344 GB |
| CLD | WW | 10 GB | 335 GB |
| CLD | qq | 7 GB | 221 GB |
| CLICdet | ttbar | 13 GB | 338 GB |
| CLICdet | WW | 10 GB | 333 GB |
| CLICdet | qq | 6 GB | 223 GB |
| ILD@FCC-ee | ttbar | 14 GB | 730 GB |
| ILD@FCC-ee | WW | 11 GB | 570 GB |
| ILD@FCC-ee | qq | 7 GB | 378 GB |
| IDEA | ttbar | 53 GB | 240 GB |
| IDEA | WW | 48 GB | 220 GB |
| IDEA | qq | 30 GB | 140 GB |

The sizes are sums over all configurations; one configuration of a ten-part
dataset is a tenth of its row. Everything together is 4.3 TB.

## Download

The datasets are on the Tallinn Grid storage, which needs a Grid proxy as
described in [Transfer datasets with Grid WebDAV](webdav.md). Configuration
1 of some of them is also on the Hugging Face Hub; see the
[catalog](catalog.md#published-availability).

| Detector | Campaign |
|---|---|
| CLD, CLICdet, ILD@FCC-ee | `v1.4.0_1m` |
| IDEA | `v1.4.0_200k` |

List what a campaign holds, then preview and run a download. This example
fetches configuration 1 of both views of CLD ttbar, about 36 GB:

```bash
python scripts/tfds_webdav.py list remote --detector cld --campaign v1.4.0_1m

python scripts/tfds_webdav.py download \
  --detector cld --campaign v1.4.0_1m --local-root /path/to/tfds/cld \
  --dataset cld_edm_ttbar_pf --config 1 --version 3.5.0 \
  --resume --dry-run
python scripts/tfds_webdav.py download \
  --detector cld --campaign v1.4.0_1m --local-root /path/to/tfds/cld \
  --dataset cld_edm_ttbar_full --config 1 --version 1.2.0 \
  --resume --dry-run
```

Remove `--dry-run` to download. Always pass `--version`: it keeps the
selection to the versions in the table above. Then read one event from each
view:

```bash
uv run python - <<'PY'
import tensorflow_datasets as tfds

root = "/path/to/tfds/cld"
for name, version in (("cld_edm_ttbar_pf", "3.5.0"), ("cld_edm_ttbar_full", "1.2.0")):
    builder = tfds.builder_from_directory(f"{root}/{name}/1/{version}")
    event = builder.as_data_source(split="test")[0]
    print(builder.info.full_name, {split: info.num_examples for split, info in builder.info.splits.items()})
    print({key: value.shape for key, value in event.items() if getattr(value, "ndim", 0) == 2})
PY
```

Both views report 90,000 training and 10,000 test events. In the `_full`
event, `ycand` has as many rows as `X_track` and `X_cluster` together.

## Train

The hit recipes (`pyg-<detector>-hits-heptv2-set-v1`) train on the general
datasets of this page, version 1.2.0; the CLICdet recipe uses the 365 GeV
`clic_edm_*365_full` names. Pass the directory above the dataset names as
`--data-dir`. On Tallinn, the platform profiles `tallinn_l40_key4hep_1m` and
`tallinn_rtx_key4hep_1m` point at them.

The track/cluster recipes (`pyg-cld-v1`, `pyg-clic-v1` and the others) still
select the 50,000-event datasets of the
[Key4hep v1.4.0 Snakemake campaign](key4hep-50k.md), which also has the
91 GeV Z samples. To train them on the datasets of this page instead:

1. Set the names and versions in the `train_datasets`,
   `validation_datasets` and `test_datasets` entries of the recipe.
2. With `model.input_normalization`, the model reads the statistics of the
   selected versions from `mlpf/model/input_normalization_stats/`. They are
   there for all versions on this page: `<detector>_<version>.yaml` for
   tracks and clusters and `<detector>_full_1.2.0.yaml` for the general
   view, which also lists the statistics of the tracker and calorimeter hit
   columns. To recompute them on Tallinn:

   ```bash
   bash scripts/tallinn/input_normalization_stats_key4hep_1m.sh
   ```

Do not mix CLD events from the two releases: their seeds overlap.

## Random seeds

Each generation job simulates 10 events from one seed. Every detector and
sample has its own block of 100,000 seeds, so no two datasets share a seed.

| Detector | ttbar | WW | qq |
|---|---|---|---|
| CLD | 300,000–399,999 | 400,000–499,999 | 500,000–599,999 |
| CLICdet | 20,500,000–20,599,999 | 20,600,000–20,699,999 | 20,700,000–20,799,999 |
| ILD@FCC-ee | 30,000,000–30,099,999 | 30,100,000–30,199,999 | 30,200,000–30,299,999 |
| IDEA | 40,000,000–40,019,999 | 40,100,000–40,119,999 | 40,200,000–40,219,999 |

A seed whose job fails, or whose events cannot be converted, is replaced by a
seed from a reserve block that starts one million above the start of the
sample's block. The CLD datasets contain a few hundred such seeds.

(produce-paired-tfds-directly-on-tallinn)=
## Produce a sample

The datasets were made with the direct runner,
[`mlpf/snakemake/key4hep_tfds.py`](../../mlpf/snakemake/key4hep_tfds.py). It
handles **one detector and sample at a time**: Slurm workers simulate and
reconstruct events on node-local scratch and encode each event into both
views, and a final job repacks the result into TFDS configurations. ROOT and
Parquet files are not kept. The event target counts events that are present in
both views, so `--events 1000000` gives one million events in `_pf` and the
same one million in `_full`.

A run you start draws its seeds from the allocation in `key4hep_tfds.py`. For
CLICdet, ILD and IDEA these are the blocks in the table above, so the run
regenerates the published events. For CLD the runner starts at seed
10,000,000 and produces events that are independent of the published ones.

### Prepare

Follow the [Tallinn setup](key4hep-50k.md#running-on-tallinn): the Pixi
environment, the simulation software build and the pinned `key4hep-dev.sif`
generation image. Check that the active site in `particleflow_spec.yaml` is
`tallinn` and that its analysis container, shared storage and scratch paths
are available on the compute nodes. If the generation image is not at the
configured path, pass `--generation-image /path/to/key4hep-dev.sif` to every
command. Keep the checkout and the images unchanged while jobs run.

The runner writes to `<storage_root>/<detector>/v1.4.0/events_<N>/tfds/`,
where `storage_root` comes from the active site. Pass `--output-root` to write
elsewhere, for example to keep a new run apart from an existing one with the
same versions. Its work directory is
`<storage_root>/.key4hep_tfds/<detector>/<sample>/<N>/`
(`clic_365` in place of the detector with `--clic-365`). The encoded chunks
stay there until both views are repacked and verified, so budget shared
storage for the chunks and the final datasets together.

### Launch

The example produces CLD inclusive qq. From the repository root, preview the
job graph:

```bash
detector=cld
sample=qq
events=1000000
sample_args=("$detector" "$sample" --events "$events")
run_args=("${sample_args[@]}" --jobs 500 --chunk-runtime 480)
pixi run python3 -m mlpf.snakemake.key4hep_tfds "${run_args[@]}" \
  --wave-seeds 5000 --dry-run
```

In the same shell, submit a one-seed canary and then the production driver,
which starts only if the canary succeeds:

```bash
mkdir -p logs_slurm
canary=$(sbatch --parsable --partition=main --time=02:00:00 \
  --job-name="$detector-$sample-tfds-canary" scripts/tallinn/key4hep_tfds_driver.sh \
  "${sample_args[@]}" --canary)
canary=${canary%%;*}

driver=$(sbatch --parsable --partition=main --time=2-00:00:00 \
  --dependency="afterok:$canary" --kill-on-invalid-dep=yes \
  --job-name="$detector-$sample-tfds-1m" scripts/tallinn/key4hep_tfds_driver.sh \
  "${run_args[@]}")
driver=${driver%%;*}
printf 'Canary %s, driver %s\n' "$canary" "$driver"
```

The canary simulates one seed and reports `Generation canary passed` with 10
paired records. The driver is a small job that runs Snakemake:

- `--jobs 500` keeps up to 500 workers queued or running on the detector's
  partition. `--jobs unlimited` queues every unfinished chunk as Slurm arrays
  and leaves the limit to Slurm.
- Each worker simulates 10 seeds of 10 events (2 seeds for IDEA), with the
  time limit given by `--chunk-runtime` in minutes.
- Work proceeds in waves. The first wave covers the event target; later waves
  make up for failed seeds and dropped events from the reserve block.
  `--wave-seeds N` caps a wave at N seeds, which is useful for a preview or a
  first test.

### Monitor and resume

```bash
squeue --jobs="$canary,$driver"
sacct -X --jobs="$canary,$driver" --format=JobID,State,Elapsed,ExitCode
tail -n 40 "logs_slurm/key4hep_tfds_driver_${driver}.log"
```

The driver log reports the accepted events after each wave and names the
worker logs under `.snakemake/slurm_logs/` in the work directory. Between
waves, count the events in the finished chunks:

```bash
storage_root=/local/YOUR_ACCOUNT/mlpf  # Replace with the configured path.
work="$storage_root/.key4hep_tfds/$detector/$sample/$events"
python3 - "$work" <<'PY'
import json
import sys
from pathlib import Path

work = Path(sys.argv[1])
plan = json.loads((work / "plan.json").read_text())
published = work / "published.json"
if published.is_file():
    result = json.loads(published.read_text())
    for view, dataset in plan["datasets"].items():
        counts = [
            sum(splits.values()) for path, splits in result["datasets"].items()
            if Path(path).parents[1].name.endswith(f"_{view}")
            and Path(path).name == dataset["version"]
        ]
        assert len(counts) == len(dataset["config_ids"]), (view, counts)
        assert sum(counts) == plan["events"], (view, counts)
        print(f"{view} {dataset['version']}: {sum(counts):,} published events")
else:
    accepted = sum(
        len(json.loads(path.read_text())["events"])
        for path in work.glob("chunks/*/receipt.json")
    )
    print(f"{accepted:,} / {plan['events']:,} paired events in completed chunks")
print("TFDS root:", plan["output_root"])
PY
```

If the driver fails or reaches its time limit, read its log, wait for its
remaining workers to exit, and submit the same production command again
without the canary dependency. Finished chunks are reused as long as the work
directory is intact. Do not run two drivers for the same sample.

One work root runs one sample at a time. To run samples concurrently, give
each driver its own `--work-root` and budget shared storage for all of them.

### Verify

The run is complete when the driver exits successfully and `published.json`
exists in the work directory. The publisher has then checked the event count
and read a record from every `train` and `test` split. The script above
confirms that both views hold the requested number of events and prints the
TFDS root; for the example this is
`<storage_root>/cld/v1.4.0/events_1000000/tfds/`, with ten configurations
under `cld_edm_qq_pf/<config>/3.5.0/` and `cld_edm_qq_full/<config>/1.2.0/`.

Keep `plan.json`, `published.json` and `chunk-receipts.tar.gz` from the work
directory: they record the software versions, the split counts and the seed
and ROOT entry of every published event. To make the datasets available to
others, [upload them to the Grid](webdav.md#upload-a-campaign).

### CLICdet at 365 GeV

Add `--clic-365` to the preview, canary and driver commands. This selects the
365 GeV cards used for the other detectors, with the CLIC_o3_v14 geometry and
the standard CLICdet reconstruction, and is available for `ttbar`,
`ww_fullhad` and `qq`:

```bash
pixi run python3 -m mlpf.snakemake.key4hep_tfds clic qq \
  --clic-365 --events 1000000 --jobs unlimited --chunk-runtime 480 --dry-run
```

The output root is `<storage_root>/clic/v1.4.0/events_1000000_ecm365/tfds/`,
with datasets such as `clic_edm_qq365_pf/<config>/3.5.0/`. Without
`--clic-365`, the runner produces the 380 GeV CLICdet samples under their
usual names.

### IDEA

IDEA jobs need far more memory and time per event than the other detectors,
so IDEA has its own [200,000-event preset](idea.md#produce-200000-events-per-sample).

### Continue a run staged from LUMI

Events can also be generated on LUMI and uploaded to the Grid as encoded
chunks; see the [LUMI workflow](../../lumi-gen/README.md). To finish such a
run on Tallinn, append `--import-grid-run "$grid_run_url"` to the production
arguments, not to the canary. `grid_run_url` is the run-ID collection above
the numbered chunk directories. Use the same detector, sample and
`--seeds-per-job` as the LUMI run, and a valid
[Grid proxy](webdav.md#setup).

The importer checks the size, MD5 and record count of both files of every
chunk and reuses the complete ones. Snakemake then generates what is missing.
`grid_import.json` in the work directory reports what was imported. Keep the
same URL when resuming.
