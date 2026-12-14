#!/usr/bin/env python3
"""Make GPU-count-specific manifest lists for finished full-input training runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def completed_runs(experiments, scenarios, interval, gpus_override=None):
    if interval <= 0:
        raise ValueError("Step interval must be positive")
    if gpus_override is not None and gpus_override < 1:
        raise ValueError("Replay jobs require at least one GPU")
    groups = defaultdict(list)
    for scenario in scenarios:
        folder = experiments / scenario
        for run in sorted(folder.iterdir()):
            if run.is_symlink() or not run.is_dir():
                continue
            manifest_path = run / "scenario-manifest.json"
            if not manifest_path.is_file():
                continue
            config = json.loads(manifest_path.read_text())["resolved_config"]
            final = config["num_steps"]
            if not (run / "checkpoints" / f"checkpoint-{final}.pth").is_file() or not (run / "history" / f"step_{final}.json").is_file():
                continue
            if final < interval:
                raise ValueError(f"No requested steps for completed run {run}")
            steps = range(interval, final + 1, interval)
            missing = [step for step in steps if not (run / "checkpoints" / f"checkpoint-{step}.pth").is_file()]
            if missing:
                raise FileNotFoundError(f"{run} is missing requested checkpoints {missing}")
            gpus = config["gpus"] if gpus_override is None else gpus_override
            if gpus <= 0:
                raise ValueError(f"{run} does not specify a GPU allocation")
            groups[gpus].append((manifest_path.resolve(), len(steps)))
    if not groups:
        raise ValueError(f"No completed runs found under {experiments}")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("plan", type=Path, help="New directory for task lists and Slurm logs")
    parser.add_argument("--scenario", action="append", required=True, help="Scenario directory name under experiments")
    parser.add_argument("--step-interval", type=int, default=10000)
    parser.add_argument("--gpus", type=int, help="Plan each run for this GPU count instead of its saved training count")
    args = parser.parse_args()
    groups = completed_runs(args.experiments.resolve(), args.scenario, args.step_interval, gpus_override=args.gpus)
    args.plan.mkdir(parents=True, exist_ok=False)
    (args.plan / "logs").mkdir()
    for gpus, runs in sorted(groups.items()):
        path = args.plan / f"manifests-{gpus}gpu.txt"
        path.write_text("".join(f"{manifest}\n" for manifest, _ in runs))
        print(f"{gpus} GPUs: {len(runs)} runs, {sum(steps for _, steps in runs)} checkpoints, array 0-{len(runs) - 1}, {path}")


if __name__ == "__main__":
    main()
