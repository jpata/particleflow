"""Tune each MAIA view on its allocated L40, then launch the 20k-step scenario."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from mlpf.training_scenarios import load_platform_profile, load_training_scenario
from scripts.training.batch_sweep import classify, execute

CANDIDATES = {"tracks_clusters": (8, 16, 32, 64), "tracks_calohits": (1, 2, 4), "raw_hits": (1, 2, 4)}


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def record_pilot(state_path, records, base, batch, area, steps):
    case = area / f"batch{batch}"
    case.mkdir()
    options = [
        f"num_steps={steps}",
        f"val_freq={steps}",
        f"checkpoint_freq={steps}",
        "nvalid=16",
        "validation_particle_metrics=false",
        "benchmark.warmup_steps=8",
    ]
    command = base + ["--global-batch-size", str(batch), "--experiments-dir", str(case)]
    for option in options:
        command.extend(["--set", option])
    log = case / "train.log"
    print(f"Testing batch {batch} for {steps} steps ({log})", flush=True)
    code, timed_out = execute(command, log, timeout=1200)
    status = classify(code, log.read_text(errors="replace"), timed_out)
    record = {"batch": batch, "status": status, "log": str(log)}
    if status == "completed":
        (summary_path,) = case.glob("**/benchmark/**/summary.json")
        summary = json.loads(summary_path.read_text())
        (history_path,) = case.glob(f"**/history/step_{steps}.json")
        history = json.loads(history_path.read_text())
        record.update(
            events_per_second=summary["steady_events_per_training_second"],
            peak_reserved_bytes=summary["framework_memory_bytes"]["process_peak_reserved_bytes"],
            train_loss=history["train"]["Total"],
            validation_loss=history["valid"]["Total"],
        )
        if not all(math.isfinite(record[k]) for k in ("events_per_second", "train_loss", "validation_loss")):
            record["status"] = "nonfinite"
    records.append(record)
    write_json(state_path, records)
    print(json.dumps(record), flush=True)
    if record["status"] not in ("completed", "oom", "timeout"):
        raise RuntimeError(f"Pilot failed for a reason other than batch capacity: {log}")
    return record


def report_training(run_dir, report_path):
    histories = []
    for path in run_dir.glob("history/step_*.json"):
        data = json.loads(path.read_text())
        histories.append(
            {
                "step": int(path.stem.split("_")[1]),
                "train_loss": data["train"]["Total"],
                "validation_loss": data["valid"]["Total"],
                "validation_metrics": {name: value for name, value in data["valid"].items() if name.startswith("metrics/")},
            }
        )
    histories.sort(key=lambda item: item["step"])
    write_json(report_path, {"run_dir": str(run_dir), "validation_history": histories})


def select_batch(records, capacity, steps, hours):
    viable = [r for r in records if r["status"] == "completed" and r["peak_reserved_bytes"] <= 0.85 * capacity]
    if not viable:
        raise RuntimeError("No measured batch with 15% L40 memory headroom")
    for record in viable:
        record["estimated_training_hours"] = steps * record["batch"] / record["events_per_second"] / 3600
    on_budget = [r for r in viable if r["estimated_training_hours"] <= 0.85 * hours]
    if on_budget:
        return max(on_budget, key=lambda record: record["events_per_second"])
    return min(viable, key=lambda record: record["estimated_training_hours"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("platform", type=Path)
    parser.add_argument("task_index", type=int)
    args = parser.parse_args()
    scenario = load_training_scenario(args.scenario)
    platform = load_platform_profile(args.platform)
    variant = list(scenario.variants)[args.task_index]
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    experiments = Path(platform.experiments_dir) / f"{scenario.name}_slurm{job}" / variant
    experiments.mkdir(parents=True, exist_ok=False)
    base = [
        sys.executable,
        "scripts/training/run_scenario.py",
        "--scenario",
        str(args.scenario),
        "--platform",
        str(args.platform),
        "--variant",
        variant,
    ]
    # Query capacity without creating a CUDA context in the launcher.
    memory_mib = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).splitlines()
    capacity = min(map(int, memory_mib)) * 1024**2
    steps = scenario.training.parameters["num_steps"]
    h, m, s = map(int, platform.slurm.time.split(":"))
    hours = h + m / 60 + s / 3600
    sweep = experiments / "batch-sweep.json"
    if previous := os.environ.get("MAIA_BATCH_SWEEP"):
        records = json.loads(Path(previous).read_text())
    else:
        records = []
        for batch in CANDIDATES[variant]:
            record = record_pilot(sweep, records, base, batch, experiments, steps=48)
            if record["status"] != "completed" or record["peak_reserved_bytes"] > 0.85 * capacity:
                break
            estimate = steps * batch / record["events_per_second"] / 3600
            if estimate > 0.85 * hours and len(records) > 1:
                break
    selected = select_batch(records, capacity, steps, hours)
    write_json(sweep, records)
    write_json(experiments / "selected-batch.json", selected)
    print(f"Selected {variant} batch {selected['batch']} ({selected['estimated_training_hours']:.1f}h train-only estimate)", flush=True)
    output = experiments / "production"
    command = base + ["--global-batch-size", str(selected["batch"]), "--experiments-dir", str(output)]
    try:
        subprocess.run(command, check=True)
    finally:
        runs = list((output / scenario.name).glob(f"{variant}_seed*"))
        if runs:
            (run_dir,) = runs
            report_training(run_dir, experiments / "validation-history.json")


if __name__ == "__main__":
    main()
