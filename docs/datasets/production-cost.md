# Estimate production cost

Use this page to estimate the compute time, storage and funding needed for a
Key4hep dataset production before requesting an allocation. The reference
figures come from the Slurm accounting and output directories of the
[Key4hep v1.4.0 Snakemake campaign](key4hep-50k.md) on Tallinn; re-measure them after
any change to the detector geometry, reconstruction, events per job or
hardware.

## Reference cost per event

All jobs use one CPU core, so core-seconds equal wall-seconds per job. The
compute figures are allocated time of completed jobs, averaged over the five
physics samples (ttbar, WW, qq at 365 or 380 GeV; Z→qq and Z→tautau at
91 GeV) with 10 events per job.

| Detector | Generation, simulation, reconstruction | Postprocessing, track/cluster | Postprocessing, general | Total | Core-hours per 1M events |
|---|---:|---:|---:|---:|---:|
| CLD | 41 s | 12 s | 7 s | 60 s | 17,000 |
| CLICdet | 51 s | 12 s | 7 s | 71 s | 20,000 |
| ILD | 68 s | 19 s | 13 s | 101 s | 28,000 |
| IDEA | 319 s | 12 s | 12 s | 344 s | 96,000 |

TFDS building costs less than 0.2 s per event for every detector and is
included in the totals. In the reference production, the track/cluster and
[general](full.md) datasets were postprocessed in two passes over the same ROOT
files, and the two postprocessing columns give the cost of each pass. The
current postprocessor writes both views in one pass, so measure postprocessing
again for a new production.

| Detector | ROOT | Track/cluster Parquet and TFDS | General Parquet and TFDS | Total |
|---|---:|---:|---:|---:|
| CLD | 2.1 MB | 0.24 MB | 0.45 MB | 2.8 MB |
| CLICdet | 2.3 MB | 0.25 MB | 0.45 MB | 3.0 MB |
| ILD | 4.4 MB | 0.52 MB | 0.95 MB | 5.9 MB |
| IDEA | 21.3 MB | 0.34 MB | 1.54 MB | 23.2 MB |

The storage figures are per event, so 1 MB per event is 1 TB per million
events. The ROOT files are needed only to rerun postprocessing; training reads
the TFDS datasets.

## Estimate a production

1. Multiply the number of events per detector by the per-event figures above
   to obtain core-hours and storage.
2. Add 5% to the core-hours for failed and cancelled jobs, and the cost of a
   [smoke test](key4hep-50k.md#smoke-test) per detector.
3. Decide which outputs are kept, and for how long: everything, or only the
   Parquet and TFDS files with the ROOT files deleted or moved to tape.
4. Divide the core-hours by the number of cores you expect to hold on average
   to obtain the elapsed time. Memory limits this for IDEA: its jobs request
   about ten times the memory of the other detectors (see the
   [memory requests](key4hep-50k.md#running-on-tallinn)).

For example, 10 million events divided equally between the four detectors
need about 400,000 core-hours (46 core-years) and 87 TB, of which 75 TB are
ROOT files. IDEA accounts for 60% of the compute and two thirds of the
storage.

IDEA jobs spend a large part of their time starting the simulation rather
than processing events, so its per-event cost depends on the number of events
per job. Measure it again if `events_per_job` changes.

## Estimate funding

Sites that bill for computing usually charge per core-hour, per unit of
requested memory and per TB of storage per year. Take the rates from the
provider's current price list; for the Estonian scientific computing
infrastructure this is the [ETAIS price list](https://etais.ee/hinnakiri/).

| Resource | Quantity to price | ETAIS HPC rate when this page was written |
|---|---|---|
| CPU | Core-hours | €0.012 per core-hour |
| Memory | Core-hours × requested memory / 6 GB | €0.012 per 6 GB-hour |
| Disk storage | TB kept × years | €80 per TB per year |
| Tape copy | TB kept × years | €30 per TB per year |

Prices exclude VAT, which is added for users outside the hosting university.
Confirm with the provider whether CPU and memory are both charged or only the
larger of the two; the examples below assume the larger.

Memory decides the price of IDEA. A job that requests more than 6 GB per core
is billed for its memory instead of its core: an IDEA job requesting
36,000 MiB counts as about 6 billing units per core-hour, whereas CLD,
CLICdet and ILD jobs count as one. Before a paid production, check whether the
IDEA request can be lowered.

For the 10-million-event example at these rates:

| Item | Quantity | Cost without VAT |
|---|---:|---:|
| CLD, CLICdet and ILD compute | 161,000 core-hours | €1,900 |
| IDEA generation, billed by memory | 222,000 core-hours × 6 | €16,000 |
| IDEA postprocessing | 17,000 core-hours | €200 |
| All outputs on disk for one year | 87 TB | €7,000 |
| Only Parquet and TFDS on disk for one year | 12 TB | €1,000 |
| ROOT files on tape for one year | 75 TB | €2,300 |

Compute is paid once; storage recurs every year the data are kept.

## Measure a finished production

Slurm accounting gives the allocated time per workflow rule. Set the dates
(`YYYY-MM-DD`) to cover the production:

```bash
sacct -u "$USER" -S <start-date> -E <end-date> -X -n -P --delimiter='§' \
  -o State,CPUTimeRAW,SubmitLine%400 |
awk -F'§' 'match($3, /--target-jobs .[a-z0-9_]+:/) {
    rule = substr($3, RSTART + 15, RLENGTH - 16); split($1, state, " ")
    key = rule " " state[1]; jobs[key]++; seconds[key] += $2
  } END {
    for (key in jobs)
      printf "%-36s %7d jobs %9.1f core-h\n", key, jobs[key], seconds[key] / 3600
  }' | sort
```

The output has one line per rule and job state, such as `idea_gen_task
COMPLETED`. Divide the core-hours of the completed `gen_task` and `post_task`
rules by the number of events produced to update the per-event figures. If
several productions ran in the same period, the Snakefile path in the
`SubmitLine` field distinguishes them.

Use the allocated time (`CPUTimeRAW`), not `TotalCPU`: the work runs inside a
container step whose CPU usage Slurm does not record. The simulation uses its
core fully, so the allocated time is also what a provider bills.

Measure storage per stage with:

```bash
du -sh /local/joosep/mlpf/<detector>/v1.4.0/50k/{gen,post,tfds}
du -sh /local/joosep/mlpf/<detector>/v1.4.0/50k_full/{post,tfds}
```
