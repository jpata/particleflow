"""Calibrate CLD batch throughput, then train with the remaining GPU time budget."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from smoke import REPO_ROOT, finish_training
from validation_report import JET_METRICS, SAMPLES, jet_key, read_history, write_json


def train_command(
    data, config, experiment, batch, steps, seconds, validation_interval, *, trial=False
):
    settings = {
        "data_config": config,
        "gpus": 1,
        "dtype": "bfloat16",
        "model.attention.attention_type": "flash",
        "gpu_batch_multiplier": batch,
        "num_workers": 2,
        "prefetch_factor": 1,
        "nvalid": 16 if trial else 64,
        "ntest": 32,
        "validation_test_mode": "disabled"
        if trial
        else ("all" if seconds is None else "final"),
        "validation_particle_metrics": "false" if trial else "true",
        "num_steps": steps,
        "val_freq": validation_interval,
        "checkpoint_freq": steps
        if seconds is None and steps % validation_interval
        else validation_interval,
        "benchmark.enabled": "true",
        "benchmark.warmup_steps": 3,
        "benchmark.sample_interval_seconds": 1.0,
        "benchmark.gpu_timing_interval": 10 if trial else 50,
    }
    if seconds is not None:
        settings["max_training_seconds"] = round(seconds, 3)
    return [
        sys.executable,
        "-m",
        "mlpf.pipeline",
        "--spec-file",
        str(REPO_ROOT / "particleflow_spec.yaml"),
        "--model-name",
        "pyg-cld-v1",
        "--production-name",
        "cld",
        "--data-dir",
        str(data),
        "--experiment-dir",
        str(experiment),
        "train",
        *(arg for key, value in settings.items() for arg in (f"--{key}", str(value))),
    ]


def benchmark_summary(experiment):
    (summary,) = (experiment / "benchmark").glob("*/summary.json")
    return json.loads(summary.read_text())


def performance(summary):
    phases = summary.get("device_phase_metrics", {})
    # Each reading belongs to one active phase. Combine only phases inside training,
    # rather than treating peak utilization or validation as steady GPU utilization.
    included = {
        phase: sample
        for phase, sample in phases.items()
        if phase in ("training_loop", "train_step")
        and sample["time_weighted_gpu_busy_percent"] is not None
    }
    coverage = sum(s["gpu_busy_covered_seconds"] for s in included.values())
    return {
        "events_per_second": summary["steady_events_per_training_second"],
        "events_processed": summary["events"],
        "optimizer_steps": summary["steps"],
        "peak_reserved_bytes": (summary["framework_memory_bytes"] or {}).get(
            "process_peak_reserved_bytes"
        ),
        "gpu_busy_percent": (
            sum(
                s["time_weighted_gpu_busy_percent"] * s["gpu_busy_covered_seconds"]
                for s in included.values()
            )
            / coverage
            if coverage
            else None
        ),
        "gpu_busy_covered_seconds": coverage,
    }


def calibrate(args, data, config, calibration, gpu_memory):
    calibration.mkdir()
    trials = []
    expires = time.monotonic() + args.calibration_max_seconds
    for batch in args.batch_sizes:
        remaining = expires - time.monotonic()
        if remaining < args.trial_seconds:
            break
        experiment = calibration / f"batch-{batch}"
        experiment.mkdir()
        log = calibration / f"batch-{batch}.log"
        print(f"Calibrating batch {batch}", flush=True)
        with log.open("w") as stream:
            status = subprocess.run(
                train_command(
                    data,
                    config,
                    experiment,
                    batch,
                    64,
                    args.trial_seconds,
                    64,
                    trial=True,
                ),
                cwd=REPO_ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
            ).returncode
        if status:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 12000))
                tail = stream.read().decode(errors="replace")
            if "CUDA out of memory" in tail or "torch.OutOfMemoryError" in tail:
                trials.append({"batch": batch, "status": "cuda_oom"})
                print(f"Batch {batch} reached the GPU memory limit", flush=True)
                break
            print(tail, flush=True)
            raise RuntimeError(f"Batch {batch} calibration failed (exit {status})")
        trial = {
            "batch": batch,
            "status": "measured",
            **performance(benchmark_summary(experiment)),
        }
        # Calibration weights are discarded. Keep the timing and memory evidence.
        shutil.rmtree(experiment / "checkpoints")
        print(json.dumps({"calibration": trial}), flush=True)
        trials.append(trial)
        reserved = trial["peak_reserved_bytes"]
        if reserved is not None and reserved > 0.82 * gpu_memory:
            break
    eligible = [
        t
        for t in trials
        if t["status"] == "measured"
        and t["events_per_second"]
        and math.isfinite(t["events_per_second"])
        and t["peak_reserved_bytes"] is not None
        and t["peak_reserved_bytes"] <= 0.82 * gpu_memory
    ]
    if not eligible:
        raise RuntimeError(f"No measured batch fit with GPU headroom: {trials}")
    best_rate = max(t["events_per_second"] for t in eligible)
    # Prefer the smaller footprint when throughput is within 5% of the maximum.
    selected = min(
        (t for t in eligible if t["events_per_second"] >= 0.95 * best_rate),
        key=lambda t: t["batch"],
    )
    return selected, trials


def verify_fixed_history(history, steps, interval):
    expected = sorted({*range(interval, steps + 1, interval), steps})
    if [step for step, _ in history] != expected:
        raise RuntimeError(
            f"Expected validation at steps {expected}, found {[step for step, _ in history]}"
        )
    for step, row in history:
        missing = [
            jet_key(sample, key)
            for sample in SAMPLES.values()
            for _, key in JET_METRICS
            if jet_key(sample, key) not in row
        ]
        if missing:
            raise RuntimeError(
                f"Step {step} is missing jet evaluation metrics: {missing}"
            )


def run(args, workdir):
    import torch

    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("The A100 task cannot see CUDA")
    gpu = torch.cuda.get_device_properties(0)
    print(f"Training device: {gpu.name} (PyTorch {torch.__version__})", flush=True)
    with tarfile.open(args.dataset_input) as archive:
        archive.extractall(workdir, filter="data")
    manifest = workdir / "dataset.json"
    dataset = json.loads(manifest.read_text())
    data = workdir / dataset["data_root"]
    config = dataset["config"]
    fixed = args.batch_size is not None
    if fixed:
        batch, steps, val_interval = (
            args.batch_size,
            args.steps,
            args.validation_interval,
        )
        remaining, trials, calibration_elapsed = None, [], 0.0
    else:
        chosen, trials = calibrate(
            args, data, config, workdir / "calibration", gpu.total_memory
        )
        calibration_elapsed = time.monotonic() - started
        remaining = (
            args.budget_seconds - calibration_elapsed - args.finalize_reserve_seconds
        )
        if remaining <= 1:
            raise RuntimeError(
                "Not enough time remains after calibration and the final evaluation reserve"
            )
        batch = chosen["batch"]
        steps_per_second = chosen["events_per_second"] / batch
        steps = max(1, math.ceil(remaining * steps_per_second * 1.2))
        val_interval = max(1, round(args.validation_seconds * steps_per_second))
    print(
        json.dumps(
            {
                "selected_batch": batch,
                "training_budget_seconds": round(remaining, 1)
                if remaining is not None
                else None,
                "steps": steps,
                "validation_interval": val_interval,
            }
        ),
        flush=True,
    )
    experiment = workdir / "training"
    experiment.mkdir()
    subprocess.run(
        train_command(data, config, experiment, batch, steps, remaining, val_interval),
        cwd=REPO_ROOT,
        check=True,
    )
    history = read_history(experiment / "history")
    if fixed:
        verify_fixed_history(history, steps, val_interval)
    final_step = history[-1][0]
    telemetry = {
        "gpu": gpu.name,
        "gpu_total_bytes": gpu.total_memory,
        "selected_batch": batch,
        "requested_budget_seconds": None if fixed else args.budget_seconds,
        "requested_steps": steps if fixed else None,
        "calibration_wall_seconds": calibration_elapsed,
        "elapsed_through_final_validation_seconds": time.monotonic() - started,
        "validation_interval": val_interval,
        "calibration": trials,
        "training": performance(benchmark_summary(experiment)),
    }
    write_json(workdir / "performance.json", telemetry)
    print(json.dumps({"performance": telemetry}), flush=True)
    args.report_output = None
    finish_training(
        args,
        manifest,
        experiment,
        gpu.name,
        final_step,
        ("performance.json",) if fixed else ("calibration", "performance.json"),
        checkpoint_output=args.checkpoint_output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-input", required=True, type=Path)
    parser.add_argument("--result-output", required=True, type=Path)
    parser.add_argument(
        "--checkpoint-output",
        type=Path,
        help="Publish the verified final checkpoint separately.",
    )
    parser.add_argument("--validation-plots-output", type=Path)
    parser.add_argument("--kfp-executor-input", type=json.loads)
    parser.add_argument("--budget-seconds", type=int, default=1800)
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Skip calibration and use this fixed training batch.",
    )
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--validation-interval", type=int, default=2000)
    parser.add_argument(
        "--batch-sizes",
        type=lambda s: [int(n) for n in s.split(",")],
        default=[64, 128, 256, 512, 768],
    )
    parser.add_argument("--trial-seconds", type=int, default=20)
    parser.add_argument("--calibration-max-seconds", type=int, default=150)
    parser.add_argument("--finalize-reserve-seconds", type=int, default=65)
    parser.add_argument("--validation-seconds", type=int, default=240)
    args = parser.parse_args()
    if (
        args.batch_size is not None
        and min(args.batch_size, args.steps, args.validation_interval) <= 0
    ):
        parser.error("--batch-size, --steps and --validation-interval must be positive")
    if min(args.batch_sizes) < 1 or args.batch_sizes != sorted(set(args.batch_sizes)):
        parser.error("--batch-sizes must be positive, unique and increasing")
    if (
        min(args.trial_seconds, args.finalize_reserve_seconds, args.validation_seconds)
        < 1
        or args.calibration_max_seconds < args.trial_seconds
    ):
        parser.error(
            "time intervals must be positive and calibration must allow one trial"
        )
    if args.budget_seconds <= args.trial_seconds + args.finalize_reserve_seconds:
        parser.error(
            "--budget-seconds must allow a calibration trial and final evaluation"
        )
    with tempfile.TemporaryDirectory(prefix="cld-a100-") as workdir:
        run(args, Path(workdir))


if __name__ == "__main__":
    main()
