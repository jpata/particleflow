# Key4hep v1.4.0 offline image

`key4hep-v1.4.0-offline.sif` is an x86-64 Apptainer image for the CLD, CLIC, ILD and IDEA v1.4.0 campaign. It includes the pinned Key4hep 2026-04-08 stack, the production generator and local overlays, detector and Geant4 data, and the Python environment for ROOT postprocessing and track/cluster TFDS exports. The `/cvmfs` paths inside the image are regular files supplied by the image.

Verify the transfer in the directory containing the image and its checksum.

```bash
sha256sum -c key4hep-v1.4.0-offline.sif.sha256
```

Use a writable directory for data and temporary simulation files. The example generates two small CLD shards, postprocesses them and builds a test dataset.

The bundled `/opt/particleflow` analysis directory has root-only permissions in this SIF. The `check`, `post`, and `tfds` examples depend on that directory. The LUMI ROOT staging workflow below uses the separate `/opt/key4hep-sim` generator.

```bash
image=$PWD/key4hep-v1.4.0-offline.sif
work=$PWD/key4hep-work
mkdir -p "$work"

run() {
    apptainer run --cleanenv --containall --no-mount hostfs,bind-paths,cwd \
        --pwd / --bind "$work:/job" --env WORK_ROOT=/job/work "$image" "$@"
}

run check
process=p8_ee_Z_qq_ecm91
for seed in 600000 600001; do
    run generate cld "$process" "$seed" /job/gen 2
    run post cld "/job/gen/$process/root/reco_${process}_${seed}.root" "/job/post/$process"
done
run tfds cld z_qq 10 /job/post /job/tfds-smoke
```

Supply the full postprocessed shard set under `post/<process>/` for a production dataset export. Use a fresh output directory, the sample key (`ttbar`, `ww_fullhad`, `qq`, `z_qq`, or `z_tautau`) and the production config ID. CLD and CLIC use configs 1–10. ILD and IDEA use config 1.

```bash
run tfds cld z_qq 10 /job/post /job/tfds
```

The detector and process list is bundled at `/opt/key4hep-offline/campaign.tsv` inside the SIF. The postprocessing and TFDS sources are pinned to the production branch before its rebase (`3e4e041d`). Provenance for both exported catalogs, the Git revisions, model checksum and installed Python packages is stored under `/opt/key4hep-offline/`.

## Generate and stage ROOT files on LUMI

From the repository root, use Python 3.11 with PyYAML and Requests for planning and staging. The transfer host also needs `curl`, which handles the storage redirect before sending each upload. The Slurm worker uses the system `python3.11` and `singularity` with the offline image. Verify the image against its SHA-256 sidecar before planning.

```bash
python3.11 -m venv "$HOME/.venvs/key4hep-lumi"
source "$HOME/.venvs/key4hep-lumi/bin/activate"
python -m pip install pyyaml requests
(cd lumi-gen && sha256sum -c key4hep-v1.4.0-offline.sif.sha256)

run_dir="/scratch/project_465001293/$USER/key4hep-runs/cld-smoke-$(date -u +%Y%m%dT%H%M%SZ)"
python lumi-gen/lumi_key4hep.py plan "$run_dir" --mode smoke
python lumi-gen/lumi_key4hep.py submit "$run_dir" cld-0000 --partition debug --time 00:20:00 --dry-run
job_id=$(python lumi-gen/lumi_key4hep.py submit "$run_dir" cld-0000 --partition debug --time 00:20:00)
sacct -j "$job_id" --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

After the job succeeds, stage the shard using the CMS VOMS X.509 proxy described in the [Grid WebDAV guide](../docs/datasets/webdav.md). The uploader reads `$X509_USER_PROXY` or `~/x509-cms-2048`. Use `--proxy`, `--capath`, or `--redirect-host` if needed for the transfer host.

```bash
python lumi-gen/lumi_key4hep.py stage "$run_dir" cld-0000
```

- The default destination is `https://xrootd.hep.kbfi.ee:1094/store/user/jpata/mlpf/root/key4hep/v1.4.0/<run-id>/`. Set `--remote-url` when planning to use a different collection. Give each workspace its own remote collection.
- Ready files and software provenance are under `shards/<detector>/<process>/<seed>/`. Slurm logs are in `slurm/`, and separate physics-stage logs are in `logs/`. The worker runs `generate`, which opens the output ROOT file and checks the event count before the worker publishes it to `shards/`.
- Staging sends ROOT files to `<detector>/<process>/`. It publishes `manifests/<wave>.json` after every shard in that wave is verified. The manifest records the ROOT URLs, event counts, sizes, SHA-256 checksums, and software provenance.
- Keep the workspace and its `staging/` receipts when retrying. `submit` selects unfinished shards. `stage` selects ready shards and reuses verified receipts. An interrupted upload can resume from its local receipt. A conflicting file already present before the upload stops staging. The default verification streams a SHA-256 readback. Use `--verify-mode md5-server` after confirming that the endpoint returns the expected digest and size.

Use a new workspace for `--mode pilot` (one 10-event shard per detector and sample) or `--mode production` (the [80,000-shard campaign](../docs/datasets/key4hep-50k.md)). See `manifest.json` for the available waves. Submit each wave by name on `small`, the default CPU partition. `--concurrency` caps running tasks within each wave. Use `--time` and `--memory-mib` to apply pilot measurements. Staging runs independently and can be retried from a Grid-connected host with access to the checkout and workspace.

## Top up CLD, CLIC, and ILD to 100k events per sample

Use the Python 3.11 environment above. The top-up assumes the old 50k ROOT events per sample are available and creates 5,000 new 10-event shards for each detector/sample. `manifest.json` records the baseline assumption and the new seed plan. The new workspace and its WebDAV prefix have the same run name. The controller stages only the 75,000 new ROOT files.

```bash
run_dir="/scratch/project_465001293/$USER/key4hep-runs/key4hep-topup-100k-$(date -u +%Y%m%dT%H%M%SZ)"
controller=(python -u lumi-gen/topup_100k.py)
"${controller[@]}" plan "$run_dir"
"${controller[@]}" submit "$run_dir"  # Preview using the live queue and quota.
"${controller[@]}" drive "$run_dir" --execute --watch
```

The controller uses LUMI-C `small`, one CPU per task, and the memory configured for each detector. It runs up to five independent shards sequentially in a two-hour allocation. Each cycle can submit one array. The defaults allow at most **20 live tasks in the project’s `small` queue** and **four submitted waves without verified manifests**. A submission also requires **256 GiB and 100,000 file slots** free in the Lustre project quota and filesystem. The default 50-shard wave needs ten task slots when first submitted. Plan a smaller `--wave-size` if the project needs a lower cap.

To watch from a second terminal or advance by hand, use these commands with the same `run_dir` and `controller` values.

```bash
"${controller[@]}" status "$run_dir" --watch
"${controller[@]}" submit "$run_dir" --execute
"${controller[@]}" stage "$run_dir"
```

- `drive` stages ready files before admitting new work. It polls every 120 seconds by default and exits when all wave manifests are verified. Staging uses the CMS VOMS proxy and Tallinn’s server-side MD5 verification. `--verify-mode sha256-readback` selects a full readback instead. Renew the proxy on the transfer host if it expires.
- Stop `drive` with Ctrl-C to pause new submissions. Submitted Slurm tasks can finish. Restart the same command to resume. The controller keeps array IDs and submission attempts in `dispatch/`, Slurm logs in `slurm/`, and transfer checkpoints in `staging/`.
- A retry waits for Slurm to account for every task in the previous array, then submits only groups with missing shards. Task slots stay reserved while accounting catches up. After two attempts the controller stops on an unfinished wave. Inspect the Slurm and physics-stage logs before increasing `--max-attempts`. If `sbatch` loses its acknowledgement, the controller uses the recorded job name to reconcile with Slurm and pauses new admissions while the submission remains unconfirmed.
- Keep the checkout and SIF accessible from compute nodes. The planner hashes the SIF once and workers check that it has stayed in place. Local ROOT copies, logs, and receipts are retained after WebDAV verification. Budget scratch files as well as bytes and keep the run directory intact when resuming.

## Direct CLD WW TFDS on LUMI

This is the LUMI variant of the direct runner that produced the
[1M-event datasets](../docs/datasets/key4hep-1m.md); the example makes CLD
fully hadronic WW. The direct workflow uses the offline SIF for generation and analysis. Singularity
binds the branch's Python source read-only for the encoder and publisher. Each
chunk encodes both PF and full ArrayRecords, then removes its temporary ROOT files.
The publisher validates both final TFDS views before removing the chunk records.
The event target applies to each view, summed over its configurations and splits.

Prepare the Snakemake driver environment once per checkout.

```bash
module load cray-python/3.11.7
mkdir -p lumi-gen/.runs
python3 -m venv lumi-gen/.runs/direct-driver-venv
lumi-gen/.runs/direct-driver-venv/bin/python -m pip install \
  'snakemake>=9,<10' snakemake-executor-plugin-slurm comet-ml
(cd lumi-gen && sha256sum -c key4hep-v1.4.0-offline.sif.sha256)
```

From the repository root, choose a new project-scratch run directory. Reuse the
same paths, wave size, and seed count when resuming a run. Keep the source used by
the driver stable while its child jobs are running.

```bash
run="$PWD/lumi-gen/.runs/cld-ww-direct-1m"
mkdir -p "$run"
sbatch --output="$run/driver-%j.log" scripts/lumi/key4hep_tfds_driver.sh \
  cld ww_fullhad --events 1000000 --jobs 256 --partition standard \
  --seeds-per-job 10 --wave-seeds 25000 --chunk-runtime 120 \
  --generation-image "$PWD/lumi-gen/key4hep-v1.4.0-offline.sif" \
  --work-root "$run/work" --scratch-dir "$run/scratch" --output-root "$run/tfds"
```

`--jobs 256 --partition standard` packs up to 50 independent chunk workers into
each of five single-node Slurm jobs, for up to 250 simultaneous workers. Each
worker requests 4,000 MiB. The final repack runs on `small`. For individual
chunk submissions, use `--partition small --jobs 200` or a lower cap. Each
detector and sample has its own seed block: for CLD WW, seeds
10,100,000–10,199,999, with a reserve block starting at 11,100,000.

Inspect the driver log for the accepted event count, failures and child Slurm IDs.
Per-chunk logs under `work/cld/ww_fullhad/1000000/.snakemake/slurm_logs/` record
generation and encoding times and output bytes. The completed `published.json`
lists the final TFDS directories and split counts. A hard Slurm kill can leave
temporary files under the run's `scratch/` directory.

The 100-event CLD WW LUMI pilot measured about 29 worker-seconds per paired
event. This gives about 8,000 worker-hours for 1M events and 32 hours at 250
continuously occupied worker slots. Budget extra time for queueing, wave drains,
retries and the final repack. The two final pilot views project to about 340 GB
total. Chunk records and final shards overlap during repacking, so budget about
1 TB of free scratch including in-flight ROOT and simulation files.

### Upload chunks as they finish

Check the project's CPU and storage billing balances with `lumi-allocations`
and its Lustre byte and file quotas with `lumi-quota`. At 1M events, budget
about 0.5 TB of free LUMI scratch and about 0.7 TB of available Tallinn storage.
Use a Grid proxy valid through the run. Replace it atomically at the same path
before the finalizer starts if it needs renewal. A finalizer already running
with an expired proxy needs to be restarted. Confirm the full-size pack's
memory and elapsed time with a small test run before increasing the worker
count.

```bash
run="$PWD/lumi-gen/.runs/cld-ww-direct-1m-webdav"
endpoint=https://xrootd.hep.kbfi.ee:1094/store/user/jpata/mlpf
mkdir -p "$run"
sbatch --output="$run/driver-%j.log" scripts/lumi/key4hep_tfds_driver.sh \
  cld ww_fullhad --events 1000000 --jobs 200 --partition small \
  --seeds-per-job 10 --wave-seeds 25000 --chunk-runtime 120 \
  --generation-image "$PWD/lumi-gen/key4hep-v1.4.0-offline.sif" \
  --work-root "$run/work" --scratch-dir "$run/scratch" --output-root "$run/tfds" \
  --webdav-chunks "$endpoint/key4hep-chunks/cld-ww" \
  --webdav-tfds "$endpoint/tfds/cld/v1.4.0_direct_1m" --evict-local-tfds
```

In this mode, `--partition small --jobs 200` allows eight concurrent Slurm
allocations with up to 25 workers each. The first wave runs one pack whose
events count toward the target. Each full pack requests 100,000 MB.
The driver checks Slurm every 60 seconds. Four campaign-wide upload slots each
limit the PUT body rate to 16 MiB/s. The worker verifies each remote checksum
and saves its receipt before deleting the local ArrayRecords. A persistent
transfer error stops new chunks and keeps pending records. Resume with the
same command after resolving the error.

The finalizer reads back one chunk file at a time, verifies its SHA-256, and
builds the canonical TFDS shards locally. It uploads those shards and writes
`webdav_datasets` in `published.json` after verification. Both remote paths
include a run ID and remain available after publication. `--evict-local-tfds`
then removes the run's local TFDS directories. Keep `published.json` for the
verified URLs and split counts.

Expect about 40 hours of generation and encoding at full worker occupancy,
plus queueing, transfer and finalization. The estimated 1.0 TB total network
traffic includes the intermediate upload and readback and the completed TFDS
upload. A completed local TFDS tree of 340 GB consumes about 8 TB-hours each
day it remains on LUMI.

## CLIC 1M events at 380 GeV

`clic_380_chunks.py` generates the CLIC `ttbar`, `ww_fullhad` and `qq`
samples at 380 GeV as PF and full ArrayRecord chunks on WebDAV. The dataset
builder on Tallinn then turns the chunks into the final TFDS datasets.

| Sample | Primary seeds (exclusive end) | Reserve seeds (exclusive end) |
| --- | --- | --- |
| `ttbar` | [20000000, 20010000) | [21000000, 21100000) |
| `ww_fullhad` | [20100000, 20110000) | [21100000, 21200000) |
| `qq` | [20200000, 20210000) | [21200000, 21300000) |

Each sample has 10,000 chunks of one 100-event seed. A job runs 16 chunk
workers on 16 cores and processes a pack of 64 chunks. Set
`--events-per-seed` when planning to use a smaller value between 10 and 100.

These seeds are used by the existing datasets. A new run with the same
settings reproduces their events and does not add statistics.

### Plan and submit

Use the direct driver environment from the CLD section. The planner verifies
the image, snapshots the source, and gives each sample its own WebDAV run ID.
Keep the run directory and image in place during the campaign.

```bash
module load cray-python/3.11.7
driver="$PWD/lumi-gen/.runs/direct-driver-venv/bin/python"
image="$PWD/lumi-gen/key4hep-v1.4.0-offline.sif"
run="$PWD/lumi-gen/.runs/clic-380-1m"
export PYTHONPATH="$PWD"
"$driver" lumi-gen/clic_380_chunks.py plan "$run" --image "$image"
```

Use the snapshot for the remaining commands. `submit` prints the Slurm
commands, and `--execute` submits them. Start with one pilot pack per sample.

```bash
controller="$run/source/lumi-gen/clic_380_chunks.py"
export PYTHONPATH="$run/source"
"$driver" "$controller" submit "$run" --driver "$driver" --pilot
"$driver" "$controller" submit "$run" --driver "$driver" --pilot --execute
```

Pilot events count toward the target. Production jobs request 1.5 times the
pilot's peak memory. If a pilot fails, fix the cause and retry, with a larger
`--memory-gib` if needed.

Once the pilots succeed, submit production. Repeat the command after each wave
drains. It submits only packs with unfinished chunks and skips samples with
active jobs.

```bash
"$driver" "$controller" submit "$run" --driver "$driver" --execute
"$driver" "$controller" status "$run"
```

Use `--sample` to select a sample, and `--concurrent-packs`, `--wave-packs`,
`--time` and `--memory-gib` to adjust the resources.

### Stage-out and final inventory

Production jobs write finished chunks to `<sample>/webdav-pending/` in the run
directory. A separate job per sample uploads them, verifies the checksums and
removes the local copies. Generation continues if the endpoint is unavailable,
and the upload retries until it succeeds. `submit` starts these jobs
automatically. To restart only the stage-out jobs, use:

```bash
"$driver" "$controller" submit "$run" --driver "$driver" --stageout --execute
```

Upload errors are in `<sample>/stageout-error.json` and the physics logs in
`<sample>/logs/`. Chunks go to
`key4hep-chunks/clic-380-1m/<sample>/<run-id>/` on the Tallinn WebDAV instance.
Keep the Grid proxy valid throughout the campaign.

When every primary chunk is verified, run `submit` once more. The final job
generates reserve seeds until the sample has at least 1M accepted events, then
uploads `completed.json` with the plan, event IDs and checksums.

### Build the TFDS datasets on Tallinn

`scripts/tallinn/clic_380_1m_campaign.json` holds the WebDAV run URLs of the
existing datasets. For a new run, pass its `campaign.json` with `--campaign`.
Check the completed inventories, then submit one build job per sample.

```bash
export X509_USER_PROXY="$HOME/x509-cms-2048"
for sample in ttbar ww_fullhad qq; do
    PYTHONPATH="$PWD" .venv/bin/python scripts/tallinn/clic_380_tfds.py "$sample" --check
done
mkdir -p logs_slurm
sbatch scripts/tallinn/key4hep_clic_380_tfds.sh
```

Array tasks 0, 1 and 2 build `ttbar`, `ww_fullhad` and `qq`. Use `--array=0`,
for example, to build one sample. The job uses the checkout's `.venv`, or the
interpreter in `KEY4HEP_TFDS_PYTHON`.

The builder writes `clic_edm_<sample>_pf` 3.5.0 and `clic_edm_<sample>_full`
1.2.0 to `/local/joosep/mlpf/clic/v1.4.0/events_1000000/tfds`, with ten
configurations and exactly 1M events in each view. Set `--output-root`,
`--work-root` and `--scratch-root` to use other paths.

### Resources

| Sample | PF and full datasets |
| --- | ---: |
| `ttbar` | 360 GB |
| `ww_fullhad` | 351 GB |
| `qq` | 234 GB |

The chunks on WebDAV need about the same space again. A 100-event chunk takes
40–50 minutes on a dedicated core. A build job takes 4–8 hours.
