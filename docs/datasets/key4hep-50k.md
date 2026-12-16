# Key4hep v1.4.0 production

The `key4hep_50k` campaign in `particleflow_spec.yaml` produces the
track/cluster datasets for CLD, CLICdet, IDEA and ILD@FCC-ee, and the
[general datasets](full.md) with hits for the same detectors, from a single
Snakemake graph. It runs
generation, simulation, reconstruction, postprocessing and TFDS building; it
does not train models.

## Samples

Every generation job produces **10 events**. CLD, CLICdet and ILD use 5,000
jobs (**50,000 events**) per sample; IDEA uses 1,000 jobs (**10,000 events**)
per sample. In total the campaign produces 800,000 events.

| Sample | Energy (CLD, IDEA, ILD) | Energy (CLICdet) | Seeds (CLD, CLICdet, ILD) | Seeds (IDEA) |
|---|---|---|---|---|
| ttbar | 365 GeV | 380 GeV | 300000–304999 | 300000–300999 |
| Fully hadronic WW | 365 GeV | 380 GeV | 400000–404999 | 400000–400999 |
| Inclusive qq | 365 GeV | 380 GeV | 500000–504999 | 500000–500999 |
| Z→qq | 91 GeV | 91 GeV | 600000–604999 | 600000–600999 |
| Z→tautau | 91 GeV | 91 GeV | 700000–704999 | 700000–700999 |

All detectors share the seed ranges; output paths, scratch directories and
rule names are separated by detector. The FCC-ee generator cards are shared,
including for the CLICdet Z samples; CLICdet keeps its own 380 GeV cards for
the other three samples. Particle guns and the additional ZZ and ZH samples
can still be generated manually but are not part of the campaign.

## Datasets

| Dataset | TFDS version | Configurations | Train / test events |
|---|---|---|---|
| CLD and CLICdet tracks and clusters | 3.4.0 | 1–10 | 4,500 / 500 per configuration |
| CLD, CLICdet and ILD general (tracks, clusters, hits) | 1.0.0 | 1–10 | 4,500 / 500 per configuration |
| IDEA general (tracks, clusters, hits) | 1.0.0 | 1–10 | 900 / 100 per configuration |
| IDEA tracks and clusters | 0.5.0 | 1 | 8,000 / 2,000 |
| ILD tracks and clusters | 0.2.0 | 1 | 45,000 / 5,000 |

Configuration 1 of every track/cluster dataset is [published](catalog.md#published-availability) on the Hub. The general datasets are on the Grid ([WebDAV](webdav.md), campaign `v1.4.0_50k_full`); their [event sizes](full.md#event-sizes) are listed with the element kinds. All datasets are written in ArrayRecord format. CLD, CLICdet and ILD split
train and test by ROOT file; IDEA uses a deterministic per-event split.
Detector-specific inputs and targets are described on the [IDEA](idea.md) and
[ILD](ild.md) pages and in [CLD and CLIC production](key4hep.md).

These datasets have passed software and workflow checks, not physics
validation. In particular, IDEA's fitted-track efficiency and the 91 GeV
samples for all detectors still need to be qualified.

(running-on-tallinn)=
## Running on Tallinn

The four detectors share the development image at
`mlpf/data/key4hep/gen/.local/key4hep-dev.sif`. Follow the
[simulation build instructions](../../mlpf/data/key4hep/gen/README.md)
with this image path and the pinned submodule's `idea/AlmaLinux9.def` recipe.
Build the overlays and tracking model once for the pinned runtime. The jobs
load the patched ILD refitter and the IDEA tracking model from that installation.
Schedule any rebuild between production runs.

From the repository root:

```bash
git pull --ff-only
git submodule update --init --recursive
ln -sfn configs/tallinn/pixi.toml pixi.toml
pixi run init
bash scripts/check_ild_runtime.sh

# Show the full job graph without submitting anything.
pixi run datasets_key4hep --jobs 20 --dry-run

# Submit, with at most 20 concurrent Slurm jobs across all detectors.
pixi run datasets_key4hep --jobs 20
```

`datasets_key4hep` writes `snakemake_jobs/key4hep_v1.4.0_50k/Snakefile`, with
one module per detector, and runs it with the Tallinn Slurm profile inside
Apptainer. Each dataset waits for all of its generation and postprocessing
jobs, but different samples and detectors proceed independently. Jobs have a
48-hour time limit.

| Detector | Generation and reconstruction memory | CPUs | Postprocessing memory |
|---|---:|---:|---:|
| CLD | 2,800 MiB | 1 | 2,000 MiB |
| CLICdet | 2,800 MiB | 1 | 2,000 MiB |
| IDEA | 36,000 MiB | 1 | 2,700 MiB |
| ILD | 2,900 MiB | 1 | 2,000 MiB |

The generation and reconstruction requests are the highest measured peak plus
20%, rounded up to the next 100 MiB. The IDEA request was raised from
28,400 MiB after ttbar jobs exceeded it. TFDS jobs request 16,000 MiB
(IDEA: 8,000 MiB).

To resume after a failure, rerun the same command. A failed job blocks the
datasets that depend on it; datasets are never built from a partial set of
shards. Every ROOT file must contain 10 events. Events that postprocessing
cannot convert, for example events without any visible particle, are dropped
and reported without failing the file.

Other entry points:

- `pixi run snakefile_key4hep` only writes the Snakefile.
- The graph has `gen`, `post`, `tfds` and `tfds_full` targets in addition to
  `all`.
- For a subset of detectors, run
  `PYTHONPATH=. python3 mlpf/snakemake/produce_key4hep_snakemake.py --productions cld ild`
  and call Snakemake directly with the same profile, Apptainer arguments and
  Snakefile.

## Outputs

Each detector writes to `/local/joosep/mlpf/<detector>/v1.4.0/50k/` with
`gen/`, `post/` and `tfds/` subdirectories. The `*_pf` and `*_full` datasets
share `tfds/`. The published v1.4.0 general datasets are in a second workspace,
`50k_full/`, because they were [postprocessed later](full.md#produce) from the
same ROOT files. Completion markers are kept under
`snakemake_jobs/key4hep_v1.4.0_50k/`, separate from earlier productions; keep
that directory when resuming. Plan storage for the simulation intermediates,
the ROOT and Parquet files, the TFDS datasets and the per-job scratch space;
[Estimate production cost](production-cost.md) gives the compute time and
storage per event and shows how to price a larger production.

Generating the Snakefile or running a dry run does not start any simulation
or batch jobs.

## Smoke test

Before a full production, run ten jobs per detector and sample (200 jobs in
total) with the same setup:

```bash
pixi run gen_key4hep_smoke --dry-run
pixi run gen_key4hep_smoke
```

The smoke test runs 40 concurrent jobs by default; pass `--jobs N` to change
this. It applies the same ROOT event-count checks as the production. Outputs go
to `smoke_10ev/gen/` in each detector's workspace, and completion markers to
`snakemake_jobs/key4hep_v1.4.0_50k_smoke_10ev/`.

Each job attempt writes its logs to
`/local/joosep/mlpf/<detector>/v1.4.0/50k/smoke_10ev/logs/<process>/<seed>/<job-id>-<restart>/`:
`generation.log`, `simulation.log` and `reconstruction.log`. A missing log
means that stage did not start. The Slurm output names the log directory and
contains wrapper and output-validation errors. Jobs remove their node-local
scratch directory on exit.

(produce-paired-tfds-directly-on-tallinn)=
## Produce paired TFDS directly on Tallinn

Use the direct Snakemake runner to extend **one detector and sample at a time**
when the only new data you need to keep are the final `_pf` and `_full` TFDS
datasets. The target counts the same accepted events in both views, summed
over configurations and splits. One million events means one million in each
view.

Fresh direct runs generate all events. CLD, CLICdet, ILD and IDEA start at
10, 20, 30 and 40 million respectively. Each sample has its own 100,000-seed
block, with separate reserve and canary seeds. The historical 50k campaign
above is unchanged. To explicitly continue an old shared-seed production,
pass `--reuse-legacy-seeds`. That mode can read the original ROOT files in
place and preserve their legacy train/test assignments. `--legacy-only` and
`--legacy-dir` also select historical seeds. Use a fresh `--work-root` for a
fresh production if the existing work directory has a historical plan.

The runner converts simulated events on job scratch directly to paired
ArrayRecord chunks without writing new Parquet. It retries failures and uses
reserve seeds if needed. The chunks stay on shared storage until
both views are repacked and verified, then the runner removes them. Budget for
the chunks and the TFDS shards to coexist during repacking.

### Prepare and launch

Use the [Tallinn setup](#running-on-tallinn), including the pinned
`key4hep-dev.sif` generation image and the Pixi environment. Check that the
active site is `tallinn` in `particleflow_spec.yaml`, and that its analysis
container, shared storage and scratch paths are
available from compute nodes. Pass `--generation-image /path/to/key4hep-dev.sif`
to both the canary and production if the image is not at the configured path.
Keep the checkout and images available and unchanged while the jobs run.

The example below produces **CLD inclusive qq at 365 GeV**
(`p8_ee_qq_ecm365`). Use the detector and sample keys in
`particleflow_spec.yaml` for another run. All 1M CLD samples, including qq and
ttbar, use **3.5.0 for `_pf` and 1.2.0 for `_full`**. The direct encoder writes
`ycand` into each `_full` chunk alongside its paired `_pf` record. Increment each view
once per release, not once per sample. The runner sets the versions in
[`key4hep_tfds.py`](../../mlpf/snakemake/key4hep_tfds.py), independently of
the legacy 50k versions. Keep the 100k and 1M outputs in separate TFDS roots
even though they share version numbers. If running a fresh campaign for a
version that already exists, choose a separate `--output-root`.

From the repository root, preview a 500-job slice of the graph:

```bash
detector=cld
sample=qq
events=1000000
sample_args=("$detector" "$sample" --events "$events")
run_args=("${sample_args[@]}" --jobs 500 --chunk-runtime 480)
pixi run python3 -m mlpf.snakemake.key4hep_tfds "${run_args[@]}" \
  --wave-seeds 5000 --dry-run
```

In the same shell, submit a one-seed canary and then the production driver.
Both use `main`. Specify the partition and time explicitly because the
driver wrapper has different defaults.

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

The canary should report `Generation canary passed` with 10 paired records
for this CLD sample. The driver starts only after the canary succeeds.
Snakemake keeps up to 500 workers queued or running on the detector's
configured partition (`main` for CLD). Each CLD worker handles 10 seeds of
10 events, with an eight-hour time limit in this example. The production
command omits `--wave-seeds` so Snakemake can keep the worker slots filled
until the initial wave drains. Later waves make up the shortfall.
Use `--wave-seeds N` to cap a wave at N seeds if needed. Smaller waves
drain before the next starts and do not reduce the final repacking footprint.

### Monitor, resume, and verify

```bash
squeue --jobs="$canary,$driver"
squeue --user="$USER" --partition=main
sacct -X --jobs="$canary,$driver" --format=JobID,State,Elapsed,ExitCode
tail -n 40 "logs_slurm/key4hep_tfds_driver_${driver}.log"
```

The work directory is
`<storage_root>/.key4hep_tfds/<detector>/<sample>/<events>/`, where
`storage_root` comes from the active site in `particleflow_spec.yaml`.
`plan.json` records the release versions, paths and resources. The driver
log names the individual Slurm logs under `.snakemake/slurm_logs/`. Between
wave summaries in the driver log, sum the accepted events from
`chunks/*/receipt.json` to measure progress:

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

Estimate events per hour from two readings during steady-state generation.
Reusing old ROOT files is faster than simulating new seeds. Allow additional
time for the last workers, top-ups and repacking after generation.

Keep `plan.json`, `committed.json`, `published.json` and
`chunk-receipts.tar.gz` with the production work directory after publication.
The publisher archives the chunk receipts before cleanup removes the temporary
ArrayRecords. For CLD, CLIC and ILD, `published.json` records each view's
`seed_routing` from seed to (configuration, split). Filtering its ordered
`events` list by that routing gives the record order within each split, so
Pandora candidates can be joined from `_pf` to `_full` by (seed, ROOT entry).

If the driver fails or reaches its time limit, check its log and wait for any
remaining workers from that attempt to exit. Resubmit the same production
command without the canary dependency. Keep the work directory, plan and
chunk receipts intact so completed chunks can be reused. Resume the active
sample before starting a different one in the same work root. To run samples
concurrently, give each driver its own `--work-root` and budget shared
storage for all active samples.

On Tallinn Slurm, `--jobs unlimited` queues all unfinished chunks in a wave
using small Slurm arrays. Slurm still decides how many tasks can run at once.
For a handoff, save the old first-wave `snakemake.json` before stopping its
driver. After its workers exit, pass that copy as `--frozen-wave <path>` on
the replacement command. The new driver checks the original seed ranges,
skips chunks with receipts and stores a separate immutable manifest for each
wave so queued workers keep the same task assignments even after a restart.

For 1M CLD, the final root is
`<storage_root>/cld/v1.4.0/events_1000000/tfds/`. Expect ten configurations
each under `cld_edm_qq_pf/<config>/3.5.0/` and
`cld_edm_qq_full/<config>/1.2.0/`. A successful driver exit and
`published.json` mean the publisher checked the count and read a record from
each train and test split. Verify that both views total the requested event
count with the command above. Run `du -sh` on the two dataset directories to
check their disk use.

For a 100k run, set `events=100000` before building the argument arrays.
Its default TFDS root ends in `v1.4.0/100k/tfds/`. For a small integration
test without simulation, pass `--legacy-only --events 100 --configs 1
--legacy-dir /path/to/legacy/root` and use separate `--work-root` and
`--output-root` directories.

### CLIC at 365 GeV

For `ttbar`, `ww_fullhad` and `qq`, use `--clic-365` on the preview, canary and
production driver. This selects the same 365 GeV Pythia cards as CLD and ILD,
with the established CLIC o3 v14 geometry and CLIC reconstruction settings.
It does not reuse any 380 GeV CLIC files or change the historical campaign.
The first production seeds are `20500000`, `20600000` and `20700000`, in that
order. Reserve seeds start one million higher, and canary seeds two million
higher. These allocations also exclude the direct 380 GeV CLIC seeds.

```bash
for sample in ttbar ww_fullhad qq; do
  pixi run python3 -m mlpf.snakemake.key4hep_tfds clic "$sample" \
    --clic-365 --events 1000000 --jobs unlimited --chunk-runtime 480 --dry-run
done
```

Use the canary dependency and `main` partition from the Tallinn launch example.
Run samples sequentially under one work root, or give each its own root if
they run in parallel. The 1M outputs go under
`<storage_root>/clic/v1.4.0/events_1000000_ecm365/tfds/` in energy-qualified
datasets such as `clic_edm_qq365_pf/<config>/3.5.0/` and
`clic_edm_qq365_full/<config>/1.2.0/`.

For IDEA at 200k per sample, use the [IDEA Tallinn preset](idea.md#direct-200k-production-on-tallinn).

### Continue a run staged to Grid WebDAV

For a run staged by the [LUMI direct workflow](../../lumi-gen/README.md),
append `--import-grid-run "$grid_run_url"` to the Tallinn production
arguments, not to the canary. Set `grid_run_url` to the run-ID collection
itself, above the numbered chunk directories. Use the same detector, sample,
seed scheme and seeds per worker as the source, keep the default wave size,
and use a valid [Grid proxy](webdav.md#setup). For a historical Grid run that
used the shared seed ranges, add `--reuse-legacy-seeds`.

The importer verifies the size, MD5 and record count for both files in each
pair. Without the source receipts, it only reuses chunks with every expected
entry, whose seed and entry IDs can be recovered in writer order. In historical
mode only, the original local ROOT files supply the legacy seed range.
Snakemake schedules any remaining gaps and uses reserve seeds to reach the full target.
`grid_import.json` reports the import result. Keep the same import URL when
resuming. Allow shared space for the imported chunks and the TFDS repack.
