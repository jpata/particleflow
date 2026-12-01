"""Reduce the per-rank benchmark telemetry of each run to one-minute bins (run once).

The raw `benchmark/<host>_rank<r>_*/telemetry.jsonl` files sample each rank's own GCD about every 1.3 s
(about 4 GB for the nine runs). This keeps, per rank and per 60 s of worker wall time:

- samples: number of telemetry samples in the bin
- step: highest training step seen in the bin (empty before the first step)
- training_fraction: fraction of samples taken in the `training_loop` phase (validation, testing,
  plotting and checkpointing are other phases)
- busy_mean / busy_training_mean: mean `gpu_busy_percent` over all samples / training-loop samples
- vram_used_max_gib / vram_used_mean_gib: device VRAM in use (`memory_used_bytes`, as reported by the driver,
  which includes the PyTorch caching allocator), max and mean
- power_mean_w, temperature_max_c, host_rss_max_gib

The rank's `phases.jsonl` is copied unchanged next to the bins. The per-step records in `steps.jsonl` are reduced
to the same bins (steps_1min.csv.gz): number of training steps, mean and median step duration, mean data-loader
wait per step, and mean hits per step on that rank.
"""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
from statistics import median

from collect_inputs import write_checksums

STUDY = Path(__file__).resolve().parent
BIN_SECONDS = 60.0
GIB = 1024**3
FIELDS = ["rank", "bin_start_s", "samples", "step", "training_fraction", "busy_mean", "busy_training_mean",
          "vram_used_max_gib", "vram_used_mean_gib", "power_mean_w", "temperature_max_c", "host_rss_max_gib"]


def reduce_rank(directory):
    bins = {}
    rank = None
    total = None
    with open(directory / "telemetry.jsonl") as stream:
        for line in stream:
            sample = json.loads(line)
            rank = sample["rank"]
            metrics = (sample.get("gpu") or {}).get("metrics") or {}
            if metrics.get("memory_used_bytes") is None:
                continue
            total = metrics.get("memory_total_bytes") or total
            index = int(sample["elapsed_seconds"] // BIN_SECONDS)
            b = bins.setdefault(index, {"n": 0, "step": None, "train": 0, "busy": [], "busy_train": [], "mem": [],
                                        "power": [], "temp": [], "rss": []})
            b["n"] += 1
            if sample.get("step") is not None:
                b["step"] = max(b["step"] or 0, int(sample["step"]))
            busy = metrics.get("gpu_busy_percent")
            if busy is not None:
                b["busy"].append(busy)
            if sample.get("phase") == "training_loop":
                b["train"] += 1
                if busy is not None:
                    b["busy_train"].append(busy)
            b["mem"].append(metrics["memory_used_bytes"])
            for key, name in (("power", "power_watts"), ("temp", "temperature_celsius")):
                if metrics.get(name) is not None:
                    b[key].append(metrics[name])
            rss = (sample.get("host") or {}).get("rss_bytes")
            if rss is not None:
                b["rss"].append(rss)

    def mean(values):
        return sum(values) / len(values) if values else ""

    rows = []
    for index in sorted(bins):
        b = bins[index]
        rows.append({
            "rank": rank, "bin_start_s": index * BIN_SECONDS, "samples": b["n"],
            "step": "" if b["step"] is None else b["step"], "training_fraction": b["train"] / b["n"],
            "busy_mean": mean(b["busy"]), "busy_training_mean": mean(b["busy_train"]),
            "vram_used_max_gib": max(b["mem"]) / GIB, "vram_used_mean_gib": mean(b["mem"]) / GIB,
            "power_mean_w": mean(b["power"]), "temperature_max_c": max(b["temp"]) if b["temp"] else "",
            "host_rss_max_gib": max(b["rss"]) / GIB if b["rss"] else "",
        })
    return rank, total, rows


STEP_FIELDS = ["rank", "bin_start_s", "steps", "last_step", "duration_mean_s", "duration_median_s",
               "data_wait_mean_s", "hits_mean"]


def reduce_steps(directory, warmup_steps=None):
    bins = {}
    rank = None
    first_step = None
    steady_durations = []
    with open(directory / "steps.jsonl") as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            rank = record["rank"]
            if first_step is None:
                first_step = record["step"]
            if rank == 0 and warmup_steps is not None and index >= warmup_steps:
                steady_durations.append(record["duration_seconds"])
            b = bins.setdefault(int(record["elapsed_seconds"] // BIN_SECONDS), {"d": [], "w": [], "h": [], "s": 0})
            b["d"].append(record["duration_seconds"])
            b["w"].append(record["data_wait_seconds"])
            b["h"].append(record["hits"])
            b["s"] = max(b["s"], record["step"])
    rows = []
    for index in sorted(bins):
        b = bins[index]
        durations = sorted(b["d"])
        rows.append({"rank": rank, "bin_start_s": index * BIN_SECONDS, "steps": len(durations), "last_step": b["s"],
                     "duration_mean_s": sum(durations) / len(durations),
                     "duration_median_s": durations[len(durations) // 2],
                     "data_wait_mean_s": sum(b["w"]) / len(b["w"]), "hits_mean": sum(b["h"]) / len(b["h"])})
    return rank, first_step, rows, steady_durations


def collect_idea_telemetry(source, archive):
    runs = json.loads((archive / "runs.json").read_text())
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = {}
        for modality, info in runs.items():
            path = archive / modality
            manifest = json.loads((path / "scenario-manifest.json").read_text())
            config = manifest["resolved_config"]
            rank_dirs = sorted((source / info["run_id"] / "benchmark").glob("*_rank*_*"))
            jobs[modality] = (config["gpus"], [
                (directory, pool.submit(reduce_rank, directory),
                 pool.submit(reduce_steps, directory, config["benchmark"]["warmup_steps"]))
                for directory in rank_dirs
            ])
        for modality, (ranks, futures) in jobs.items():
            segments = {}
            for directory, sampled, measured in futures:
                rank, first_step, step_rows, steady = measured.result()
                telemetry_rank, total, telemetry_rows = sampled.result()
                if telemetry_rank != rank or not step_rows or not telemetry_rows:
                    raise ValueError(f"Incomplete benchmark data in {directory}")
                segments.setdefault(first_step, []).append((rank, total, telemetry_rows, step_rows, steady, directory))
            archive_idea_segments(archive / modality / "benchmark", segments, ranks)
            print(f"IDEA {modality}: {ranks} ranks, {len(segments)} segments", flush=True)
    write_checksums(archive)


def archive_idea_segments(target, segments, ranks):
    """Concatenate worker sessions by optimizer step, excluding time between jobs."""
    target.mkdir(exist_ok=True)
    offset, steady_durations, timings, totals = 0, [], [], set()
    with (gzip.open(target / "telemetry_1min.csv.gz", "wt", newline="") as telemetry_stream,
          gzip.open(target / "steps_1min.csv.gz", "wt", newline="") as step_stream):
        telemetry = csv.DictWriter(telemetry_stream, fieldnames=FIELDS)
        steps = csv.DictWriter(step_stream, fieldnames=STEP_FIELDS)
        telemetry.writeheader()
        steps.writeheader()
        for first_step, items in sorted(segments.items()):
            if sorted(item[0] for item in items) != list(range(ranks)):
                raise ValueError(f"Expected {ranks} ranks in {target}, starting at step {first_step}")
            end = 0
            for rank, total, telemetry_rows, step_rows, steady, directory in sorted(items):
                totals.add(total)
                end = max(end, telemetry_rows[-1]["bin_start_s"], step_rows[-1]["bin_start_s"])
                for writer, rows in ((telemetry, telemetry_rows), (steps, step_rows)):
                    writer.writerows(row | {"bin_start_s": row["bin_start_s"] + offset} for row in rows)
                steady_durations.extend(steady)
                shutil.copy2(directory / "phases.jsonl", target / f"phases_step{first_step}_rank{rank}.jsonl")
            duration = end + BIN_SECONDS
            timings.append({"first_step": first_step, "start_seconds": offset, "duration_seconds": duration,
                            "source_dirs": [item[-1].name for item in items]})
            offset += duration
    (target / "telemetry_1min.json").write_text(json.dumps({
        "bin_seconds": BIN_SECONDS, "ranks": ranks, "vram_total_gib": [t / GIB for t in sorted(totals)],
        "segments": timings, "step_p50_s": median(steady_durations), "description": __doc__}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="results/experiments/key4hep_full_inputs_100k")
    parser.add_argument("--idea", action="store_true", help="Reduce the IDEA runs in inputs/idea")
    args = parser.parse_args()
    if args.idea:
        collect_idea_telemetry(args.source, STUDY / "inputs" / "idea")
        return
    runs = json.loads((STUDY / "inputs" / "runs.json").read_text())
    jobs, step_jobs = {}, {}
    with ProcessPoolExecutor() as pool:
        for key, info in runs.items():
            for rank_dir in sorted((args.source / info["run_id"] / "benchmark").glob("*_rank*_*")):
                jobs[pool.submit(reduce_rank, rank_dir)] = (key, rank_dir)
                step_jobs[pool.submit(reduce_steps, rank_dir)] = key
        results = {}
        for future, (key, rank_dir) in jobs.items():
            results.setdefault(key, []).append((future.result(), rank_dir))
        step_results = {}
        for future, key in step_jobs.items():
            rank, _, rows, _ = future.result()
            step_results.setdefault(key, []).append((rank, rows))
    for key, items in results.items():
        target = STUDY / "inputs" / key / "benchmark"
        totals = set()
        with gzip.open(target / "telemetry_1min.csv.gz", "wt", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for (rank, total, rows), rank_dir in sorted(items, key=lambda item: item[0][0]):
                totals.add(total)
                writer.writerows(rows)
                shutil.copy2(rank_dir / "phases.jsonl", target / f"phases_rank{rank}.jsonl")
        with gzip.open(target / "steps_1min.csv.gz", "wt", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=STEP_FIELDS)
            writer.writeheader()
            for rank, rows in sorted(step_results[key], key=lambda item: item[0]):
                writer.writerows(rows)
        (target / "telemetry_1min.json").write_text(json.dumps({
            "bin_seconds": BIN_SECONDS, "ranks": len(items), "vram_total_gib": [t / GIB for t in sorted(totals)],
            "source_dirs": sorted(rank_dir.name for _, rank_dir in items), "description": __doc__}, indent=2) + "\n")
        print(f"{key}: {len(items)} ranks", flush=True)


if __name__ == "__main__":
    main()
