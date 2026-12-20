# CLIC 380 GeV continuation handover

This bundle continues the stopped CLIC 380 GeV production campaign
`1260bcaed57c` using the original independent seeds, software image and
WebDAV run IDs. Each sample targets 1,000,000 accepted paired events.

| Sample | Verified events | Missing primary chunks | Remaining event target |
| --- | ---: | ---: | ---: |
| ttbar | 669,100 | 3,309 | 330,900 |
| ww_fullhad | 614,600 | 3,854 | 385,400 |
| qq | 749,582 | 2,420 | 250,418 |
| Total | 2,033,282 | 9,583 | 966,718 |

Each missing primary chunk generates 100 events. The QQ sample requires at
least another 8,418 accepted events beyond its remaining primary chunks.
The finalizer uses the allocated reserve seed block to cover all
accepted-event shortfalls. It leaves the original verified chunks in place
and publishes the complete, merged inventory under the existing run URL.

## Prepare at the new site

Extract the archive into a shared directory accessible to the site's
compute nodes. Obtain the matching x86-64 offline SIF
`key4hep-v1.4.0-offline.sif` separately. Its expected SHA-256 is included in
the bundle. Use a valid CMS Grid proxy with access to the existing WebDAV
collections, Apptainer or Singularity, curl, and Python 3.11 with the
driver dependencies below. A site-specific Python environment with these
packages works as well.

```bash
bundle="$PWD/clic-380-1m-handoff"
image="/path/to/key4hep-v1.4.0-offline.sif"
work="/path/to/shared-scratch/clic-380-1m-continuation"

python3.11 -m venv "$bundle/driver-venv"
"$bundle/driver-venv/bin/python" -m pip install pyyaml requests comet-ml
driver="$bundle/driver-venv/bin/python"
handoff="$bundle/source/lumi-gen/clic_380_handoff.py"
export X509_USER_PROXY="${X509_USER_PROXY:-$HOME/x509-cms-2048}"

"$driver" "$handoff" prepare "$bundle" "$work" --image "$image"
"$driver" "$handoff" status "$work"
```

`prepare` checks the image digest, all saved inventory checksums and
the corresponding authenticated WebDAV inventories. It relocates the
generation plans, restores the existing verified receipt directories
and creates batches containing only the missing primary chunks.
The completed event files themselves remain on WebDAV. It is safe to
repeat `prepare` with the same bundle, image, runtime and pack size.
Use `--chunks-per-pack` when preparing a fresh workspace if a different
allocation duration is preferable. The default is 64 chunks per pack.
Use `--runtime` to specify an Apptainer or Singularity executable if needed.
Generation scratch is kept below the workspace by default. Use `--scratch`
to place it elsewhere, for example on node-local disk. Each job creates its
sample directory there, so the path does not need to exist beforehand.

The compact handover manifest is also tracked in Git at
`lumi-gen/clic_380_1m_handoff.json`. From the matching repository checkout,
prepare the continuation directly by fetching the three checksum-pinned
partial inventories from WebDAV.

```bash
handoff="$PWD/lumi-gen/clic_380_handoff.py"
manifest="$PWD/lumi-gen/clic_380_1m_handoff.json"
"$driver" "$handoff" prepare "$manifest" "$work" --image "$image"
```

In this case the downloaded inventories are cached in
`$work/handoff-input/`. The rest of the production and stage-out commands
are identical.

## Submit production and stage-out

Set the appropriate account and partition for the remote Slurm site.
The following values are for Tallinn and are examples to adapt elsewhere.
The command previews the submission by default. Add `--execute` to
submit jobs for all three samples. The default generation pack uses
16 workers, 96 GiB and an eight-hour wall limit. Stage-out uses two workers
and 2 GiB per sample.

```bash
account=hepusers
partition=main

"$driver" "$handoff" submit "$work" --account "$account" \
    --partition "$partition"
"$driver" "$handoff" submit "$work" --account "$account" \
    --partition "$partition" --execute
"$driver" "$handoff" submit "$work" --account "$account" \
    --partition "$partition" --phase stage --execute
```

All generation jobs write their PF/full pairs into the local buffer. The
independent stage-out jobs verify both remote file checksums and release
the buffer after success. Transfer errors are retried with backoff while
generation continues. If an array fails, rerun `submit` for that sample
once its active array has exited. Already generated or transferred chunks
are reused. Options `--sample`, `--max-packs`, `--concurrent-packs`,
`--workers`, `--memory-gib` and `--time` allow site-specific tuning.

On a busy cluster, small jobs are easier to schedule than whole packs. Use
`--chunks-per-job` with a matching worker count and memory request to
submit slices of the packs instead, for example two workers and 8 GiB.
Chunks of whole packs that are still queued or running are left to them.

```bash
"$driver" "$handoff" submit "$work" --account "$account" \
    --partition "$partition" --chunks-per-job 8 --workers 2 \
    --memory-gib 8 --time 12:00:00 --execute
```

For a non-Slurm site, run individual batches within allocated compute
resources using the explicit zero-based pack index. Run stage-out
independently on a Grid-connected transfer host with access to the work
directory.

```bash
"$driver" "$handoff" run "$work" ttbar 0 --workers 16
"$driver" "$handoff" stage "$work" ttbar
```

Use `stage --available-only` to drain just the chunks currently buffered.
Use `status "$work"` to check verified, buffered and missing primary
chunks.

## Finalize and build the TFDS datasets

After primary generation and preferably stage-out finish, submit the
finalizer jobs on the remote compute site.

```bash
"$driver" "$handoff" submit "$work" --account "$account" \
    --partition "$partition" --phase finish --execute
```

The finalizer verifies every primary receipt, generates reserve chunks
as needed to reach the target, and uploads a checksum-verified
`completed.json` containing the old and new receipts. If a finalizer
fails, its verified reserve chunks are reused when it is restarted.

The included source snapshot contains the Tallinn TFDS builder and the
matching campaign settings. On Tallinn, use the site's Python
environment with the analysis dependencies installed. The builder
downloads the completed inventory, validates all seeds and checksums,
and produces exactly 1,000,000 events in each of the PF and full views.

```bash
cd "$bundle/source"
export PYTHONPATH="$PWD"
tfds_python=/path/to/analysis/python
"$tfds_python" scripts/tallinn/clic_380_tfds.py ttbar \
    --campaign "$bundle/manifest.json" --check
mkdir -p logs_slurm
export KEY4HEP_TFDS_PYTHON="$tfds_python"
sbatch scripts/tallinn/key4hep_clic_380_tfds.sh \
    --campaign "$bundle/manifest.json"
```

For another site, set `--output-root`, `--work-root` and
`--scratch-root` to the site-specific writable paths and adjust the
Slurm account and partition. The finalizer and TFDS build can run
independently for each sample.
