"""Prepare HF CLD full data, train one input view, or compare the three views."""

import argparse
import base64
from datetime import datetime, timezone
from hashlib import sha256
import html
import io
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
import shutil
import subprocess
import sys
import tarfile
import tempfile
from uuid import UUID

from smoke import DATA_SUBDIR, HF_REPO, REPO_ROOT, pack
from validation_report import (
    JET_METRICS,
    PARTICLE,
    finite_value,
    jet_key,
    jet_value,
    read_history,
    write_json,
    write_kfp_metrics,
)

HF_REVISION = "83a2cc383204f88c4cc7a8b6db293db36c6f8494"
CONFIG = "1"
VERSION = "1.0.0"
MODEL = "pyg-cld-hits-heptv2-set-v1"
SAMPLES = {
    "ttbar": "cld_edm_ttbar_full",
    "WW → hadrons": "cld_edm_ww_fullhad_full",
    "qq": "cld_edm_qq_full",
}
MODES = {
    "tracks-clusters": (("track", "cluster"), "Tracks + clusters"),
    "tracks-calo-hits": (("track", "hit_calo"), "Tracks + calorimeter hits"),
    "tracker-calo-hits": (
        ("hit_tracker", "hit_calo"),
        "Tracker hits + calorimeter hits",
    ),
}
SEED = 12345
BATCH_SIZE = 2
VALIDATION_EVENTS = 32
TEST_EVENTS = 32
TARGET_COUNT = "metrics/particle/count/target_mean"
GPU_SAMPLE_SECONDS = 1.0
GPU_BIN_SECONDS = 15
GIB = 1024**3
MODE_COLORS = ("#2458a6", "#a64b13", "#197054")


def verify_dataset(data_dir):
    import tensorflow_datasets as tfds

    counts = {}
    for sample in SAMPLES.values():
        builder = tfds.builder_from_directory(str(data_dir / sample / CONFIG / VERSION))
        counts[sample] = {}
        for split in ("train", "test"):
            events = builder.as_data_source(split=split)
            event = events[0]
            if not len(event["ytarget_particles"]) or not all(
                len(event[f"X_{kind}"])
                for elements, _ in MODES.values()
                for kind in elements
            ):
                raise ValueError(
                    f"{sample}/{split} did not decode all four detector input kinds"
                )
            counts[sample][split] = len(events)
    return {
        "hub_repo": HF_REPO,
        "hub_revision": HF_REVISION,
        "config": CONFIG,
        "version": VERSION,
        "split_counts": counts,
    }


def prepare(args):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory(prefix="cld-full-hub-") as temp:
        root = Path(temp)
        snapshot_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            revision=HF_REVISION,
            token=False,
            local_dir=root,
            max_workers=4,
            allow_patterns=[
                f"{DATA_SUBDIR}/{sample}/{CONFIG}/{VERSION}/*"
                for sample in SAMPLES.values()
            ],
        )
        manifest = verify_dataset(root / DATA_SUBDIR)
        write_json(root / "dataset.json", manifest)
        print(json.dumps(manifest), flush=True)
        pack(args.dataset_output, root, ("dataset.json", DATA_SUBDIR))


def train_command(args, data_dir, experiment, extra=None):
    elements, _ = MODES[args.mode]
    settings = {
        "data_config": CONFIG,
        "full_elements": json.dumps(elements),
        "gpus": 1,
        "seed": SEED,
        "dtype": "bfloat16",
        "gpu_batch_multiplier": args.batch_size,
        "num_workers": getattr(args, "num_workers", 2),
        "prefetch_factor": 1,
        "num_steps": args.steps,
        "val_freq": args.validation_interval,
        "checkpoint_freq": args.steps,
        "nvalid": args.validation_events,
        "ntest": args.test_events,
        "validation_test_mode": "all",
        "validation_particle_metrics_max_events": 0,
        "sampler_mode": "interleaved-shards",
        "make_plots": "true",
        "benchmark.enabled": "true",
        "benchmark.warmup_steps": 2,
        "benchmark.sample_interval_seconds": GPU_SAMPLE_SECONDS,
    }
    settings.update(extra or {})
    return [
        sys.executable,
        "-m",
        "mlpf.pipeline",
        "--spec-file",
        str(REPO_ROOT / "particleflow_spec.yaml"),
        "--model-name",
        MODEL,
        "--production-name",
        "cld",
        "--data-dir",
        str(data_dir),
        "--experiment-dir",
        str(experiment),
        "train",
        *(x for key, value in settings.items() for x in (f"--{key}", str(value))),
    ]


def extract_measurements(history, steps, interval):
    expected = sorted({*range(interval, steps + 1, interval), steps})
    if [step for step, _ in history] != expected:
        raise ValueError(
            f"Expected validation at steps {expected}, found {[step for step, _ in history]}"
        )
    compact = []
    for step, row in history:
        valid = row["valid"]
        point = {
            "step": step,
            "validation_loss": valid["Total"],
            "particle_f1": valid[PARTICLE + "f1"],
            "target_count": valid[TARGET_COUNT],
        }
        if not all(finite_value(v) == v for v in point.values()):
            raise ValueError(
                f"Missing or non-finite validation metric at step {step}: {point}"
            )
        jets = {}
        for sample in SAMPLES.values():
            values = {}
            for label, key in JET_METRICS:
                if jet_key(sample, key) not in row:
                    raise ValueError(
                        f"Missing jet evaluation for {sample} at step {step}: {key}"
                    )
                value = jet_value(row, sample, key)
                values[label] = (
                    value
                    if value is not None and finite_value(value) == value
                    else None
                )
            jets[sample] = values
        compact.append({**point, "jets": jets})
    return compact


def summarize_gpu(samples, summary, device):
    """Reduce GPU readings to report-sized bins plus wall-time-weighted utilization."""
    buckets = {}
    previous = None
    covered = busy_area = 0.0
    sampled_peak = None
    capacity = device.get("total_memory_bytes")
    for row in samples:
        elapsed = finite_value(row.get("elapsed_seconds"))
        if not math.isfinite(elapsed) or elapsed < 0:
            previous = None
            continue
        gpu = row.get("gpu") or {}
        metrics = gpu.get("metrics") or {}
        busy = finite_value(metrics.get("gpu_busy_percent"))
        vram = finite_value(metrics.get("memory_used_bytes"))
        if 0 <= finite_value(metrics.get("memory_total_bytes")) and capacity is None:
            capacity = metrics["memory_total_bytes"]
        bucket = buckets.setdefault(int(elapsed // GPU_BIN_SECONDS), [[], []])
        if 0 <= busy <= 100:
            bucket[0].append(busy)
            gpu_id = gpu.get("device_id")
            if previous:
                previous_time, previous_busy, previous_id = previous
                duration = elapsed - previous_time
                if 0 < duration <= 3 * GPU_SAMPLE_SECONDS and previous_id == gpu_id:
                    busy_area += (previous_busy + busy) * 0.5 * duration
                    covered += duration
            previous = (elapsed, busy, gpu_id)
        else:
            previous = None
        if vram >= 0:
            bucket[1].append(vram)
            sampled_peak = vram if sampled_peak is None else max(sampled_peak, vram)

    duration = summary.get("worker_elapsed_seconds")
    reserved = (summary.get("framework_memory_bytes") or {}).get(
        "process_peak_reserved_bytes"
    )
    bins = []
    if buckets:
        for index in range(max(buckets) + 1):
            busy, vram = buckets.get(index, ([], []))
            right = (index + 1) * GPU_BIN_SECONDS
            bins.append(
                {
                    "elapsed_seconds": min(right, duration) if duration else right,
                    "busy_percent": sum(busy) / len(busy) if busy else None,
                    "vram_peak_gib": max(vram) / GIB if vram else None,
                }
            )
    return {
        "device": device.get("name"),
        "capacity_gib": capacity / GIB if capacity else None,
        "sampled_vram_peak_gib": sampled_peak / GIB
        if sampled_peak is not None
        else None,
        "pytorch_reserved_peak_gib": reserved / GIB if reserved is not None else None,
        "overall_busy_percent": busy_area / covered if covered else None,
        "busy_covered_seconds": covered,
        "profiled_seconds": duration,
        "bin_seconds": GPU_BIN_SECONDS,
        "bins": bins,
    }


def _read_gpu_attempt(directory):
    metadata = directory / "metadata.json"
    device = (
        (json.loads(metadata.read_text()).get("device") or {})
        if metadata.is_file()
        else {}
    )
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    telemetry = directory / "telemetry.jsonl"
    # An interrupted pod may leave a partially written final line.
    samples = (
        [
            json.loads(line)
            for line in telemetry.read_text().splitlines(keepends=True)
            if line.endswith("\n") and line.strip()
        ]
        if telemetry.is_file()
        else []
    )
    if samples and not summary:
        summary = {"worker_elapsed_seconds": samples[-1]["elapsed_seconds"]}
    return summarize_gpu(samples, summary, device)


def read_gpu_measurements(experiment):
    def started_at(path):
        metadata = path / "metadata.json"
        return (metadata if metadata.is_file() else path).stat().st_mtime_ns

    attempts = sorted(
        (path for path in (experiment / "benchmark").glob("*") if path.is_dir()),
        key=started_at,
    )
    if not attempts:
        return None
    all_gpu = [_read_gpu_attempt(path) for path in attempts]
    offset = covered = weighted = 0.0
    bins = []
    for gpu in all_gpu:
        duration = gpu["profiled_seconds"] or 0
        if bins and gpu["bins"]:
            bins.append(
                {"elapsed_seconds": offset, "busy_percent": None, "vram_peak_gib": None}
            )
        bins.extend(
            {**row, "elapsed_seconds": offset + row["elapsed_seconds"]}
            for row in gpu["bins"]
        )
        offset += duration
        if gpu["overall_busy_percent"] is not None:
            covered += gpu["busy_covered_seconds"]
            weighted += gpu["busy_covered_seconds"] * gpu["overall_busy_percent"]
    result = dict(all_gpu[-1])
    for key in ("sampled_vram_peak_gib", "pytorch_reserved_peak_gib"):
        result[key] = max(
            (gpu[key] for gpu in all_gpu if gpu[key] is not None), default=None
        )
    return {
        **result,
        "bins": bins,
        "profiled_seconds": offset,
        "busy_covered_seconds": covered,
        "overall_busy_percent": weighted / covered if covered else None,
        "attempts": len(all_gpu),
    }


def latest_checkpoint(state, validation_interval):
    import torch

    for checkpoint in sorted(
        (state / "checkpoints").glob("checkpoint-*.pth"), reverse=True
    ):
        try:
            extra = torch.load(checkpoint, map_location="cpu", weights_only=True)[
                "extra_state"
            ]
            step = int(checkpoint.stem.split("-")[-1])
            if step != extra["step"]:
                raise ValueError("step in checkpoint differs from its filename")
            for expected in range(validation_interval, step + 1, validation_interval):
                json.loads((state / "history" / f"step_{expected}.json").read_text())
            return step, checkpoint
        except (
            OSError,
            EOFError,
            KeyError,
            ValueError,
            RuntimeError,
            UnpicklingError,
        ) as exc:
            print(f"Ignoring incomplete checkpoint {checkpoint}: {exc}", flush=True)
    if list((state / "checkpoints").glob("checkpoint-*.pth")):
        raise RuntimeError(f"No usable checkpoint in {state}")
    return 0, None


def training_protocol(args):
    return {
        "model": MODEL,
        "seed": SEED,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "validation_interval": args.validation_interval,
        "validation_events_per_sample": args.validation_events,
        "test_events_per_sample": args.test_events,
        "precision": "bfloat16",
        "num_workers": args.num_workers,
    }


def scoped_checkpoint_directory(root, run_id, mountinfo=Path("/proc/self/mountinfo")):
    if root.is_relative_to("/shared"):
        if not any(
            row.split()[4] == "/shared" for row in mountinfo.read_text().splitlines()
        ):
            raise RuntimeError("The CERN /shared mount is not available")
    elif root.is_relative_to("/eos"):
        if not Path("/eos").is_dir():
            raise RuntimeError("The CERN EOS mount is not available")
    else:
        raise ValueError(
            "Run-scoped checkpoints require a directory below /shared or /eos"
        )
    return root / str(UUID(run_id))


def train(args):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The full CLD training task requires a GPU")
    if args.scope_state_to_run:
        args.state_dir = scoped_checkpoint_directory(
            args.state_dir, args.resume_state_run_id or os.environ["CLD_KFP_RUN_ID"]
        )
        args.state_dir.mkdir(parents=True, exist_ok=True)
        # Leave HOME to admission while the pod is being configured, but keep
        # plotting and library caches off the checkpoint filesystem.
        os.environ["HOME"] = "/tmp"
    with tempfile.TemporaryDirectory(prefix="cld-full-training-") as temp:
        root = Path(temp)
        if args.dataset_input:
            with tarfile.open(args.dataset_input) as archive:
                archive.extractall(root, filter="data")
            dataset = json.loads((root / "dataset.json").read_text())
            data_dir = root / DATA_SUBDIR
        else:
            data_dir = args.data_dir.resolve()
            dataset = verify_dataset(data_dir)
        if (dataset["hub_revision"], dataset["config"], dataset["version"]) != (
            HF_REVISION,
            CONFIG,
            VERSION,
        ) or set(dataset["split_counts"]) != set(SAMPLES.values()):
            raise ValueError(f"Unexpected CLD training manifest: {dataset}")
        experiment = root / "training"
        experiment.mkdir()
        source = experiment
        protocol = training_protocol(args)
        if args.state_dir:
            source = args.state_dir.resolve() / args.mode
            manifest = source / "run.json"
            identity = {
                "dataset": dataset,
                "mode": args.mode,
                "protocol": protocol,
                "recipe_sha256": sha256(
                    (REPO_ROOT / "particleflow_spec.yaml").read_bytes()
                ).hexdigest(),
            }
            if manifest.is_file():
                if json.loads(manifest.read_text()) != identity:
                    raise ValueError(f"Cannot resume an incompatible run in {source}")
            else:
                source.mkdir(parents=True, exist_ok=True)
                pending = manifest.with_suffix(".tmp")
                write_json(pending, identity)
                pending.replace(manifest)
            stop = args.stop_at or args.steps
            if args.segments:
                if (
                    args.steps % args.segments
                    or (args.steps // args.segments) % args.validation_interval
                ):
                    raise ValueError(
                        "Segments must divide total steps and end on validation boundaries"
                    )
                stop = args.steps // args.segments * args.segment_index
            if stop > args.steps:
                raise ValueError("Segment cannot exceed scheduled training steps")
            step, checkpoint = latest_checkpoint(source, args.validation_interval)
            extra = {
                "durable_training_dir": str(source),
                "stop_after_step": stop,
                "checkpoint_freq": args.checkpoint_every,
            }
            if checkpoint:
                extra["load"] = str(checkpoint)
            if step < stop:
                subprocess.run(
                    train_command(args, data_dir, experiment, extra),
                    cwd=REPO_ROOT,
                    check=True,
                )
                step, checkpoint = latest_checkpoint(source, args.validation_interval)
            if step < stop:
                raise RuntimeError(f"Segment stopped at {step}, expected {stop}")
            if stop < args.steps:
                print(f"Durable segment complete at step {step}", flush=True)
                return
        else:
            subprocess.run(
                train_command(args, data_dir, experiment), cwd=REPO_ROOT, check=True
            )
            checkpoint = experiment / "checkpoints" / f"checkpoint-{args.steps:02d}.pth"
        points = extract_measurements(
            read_history(source / "history"), args.steps, args.validation_interval
        )
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["extra_state"]["step"] != args.steps or not saved["model_state_dict"]:
            raise ValueError("Invalid final checkpoint")
        args.checkpoint_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpoint, args.checkpoint_output)
        payload = {
            "mode": args.mode,
            "elements": list(MODES[args.mode][0]),
            "dataset": dataset,
            "protocol": protocol,
            "points": points,
            "gpu": read_gpu_measurements(source),
        }
        write_json(args.history_output, payload)
        # Keep a lightweight recovery record in the pod log as well as the history artifact.
        print(
            json.dumps(
                {
                    **payload,
                    "gpu": {
                        k: v for k, v in (payload["gpu"] or {}).items() if k != "bins"
                    },
                }
            ),
            flush=True,
        )
        if args.kfp_executor_input:
            write_kfp_metrics(args.kfp_executor_input, final_scalars(payload))


def final_scalars(payload):
    row = payload["points"][-1]
    metrics = {k: v for k, v in row.items() if k != "jets"}
    for sample, values in row["jets"].items():
        short = sample.removeprefix("cld_edm_").removesuffix("_full")
        metrics.update(
            {
                f"{short}_{key}": value
                for key, value in values.items()
                if value is not None
            }
        )
    gpu = payload.get("gpu") or {}
    for key in (
        "capacity_gib",
        "sampled_vram_peak_gib",
        "pytorch_reserved_peak_gib",
        "overall_busy_percent",
        "busy_covered_seconds",
        "profiled_seconds",
    ):
        if math.isfinite(finite_value(gpu.get(key))):
            metrics[f"gpu_{key}"] = gpu[key]
    if gpu.get("profiled_seconds") and gpu.get("busy_covered_seconds") is not None:
        metrics["gpu_busy_coverage_percent"] = min(
            100.0, 100 * gpu["busy_covered_seconds"] / gpu["profiled_seconds"]
        )
    return metrics


def check_comparability(histories):
    if set(histories) != set(MODES):
        raise ValueError(
            f"Expected exactly the three CLD input modes, got {sorted(histories)}"
        )
    all_runs = list(histories.values())
    reference = all_runs[0]
    settings = reference["protocol"]
    steps = sorted(
        {
            *range(
                settings["validation_interval"],
                settings["steps"] + 1,
                settings["validation_interval"],
            ),
            settings["steps"],
        }
    )
    for mode, payload in histories.items():
        if (
            payload["dataset"] != reference["dataset"]
            or payload["protocol"] != settings
            or payload["elements"] != list(MODES[mode][0])
            or [p["step"] for p in payload["points"]] != steps
        ):
            raise ValueError(
                f"Cannot compare {mode}: dataset, protocol, input kind or validation schedule differs"
            )
    return steps, settings


def comparison_figure(histories, steps):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(13, 9.5), layout="constrained", facecolor="white")
    axes = fig.subplots(3, 3, sharex=True)

    def panel(ax, title, getter, *, fraction=False, response=False):
        for (mode, (_, label)), color, marker in zip(
            MODES.items(), MODE_COLORS, ("o", "s", "^")
        ):
            ys = [finite_value(getter(row)) for row in histories[mode]["points"]]
            ax.plot(
                steps,
                ys,
                color=color,
                marker=marker,
                label=label,
                linewidth=1.6,
                markersize=4,
                clip_on=False,
            )
        if fraction:
            ax.set_ylim(0, 1)
        if response:
            ax.axhline(1, color="#627181", linewidth=0.8, linestyle="--")
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.grid(axis="y", color="#dce4ec")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    panel(axes[0, 0], "Validation loss", lambda p: p["validation_loss"])
    panel(
        axes[0, 1], "Validation particle F1", lambda p: p["particle_f1"], fraction=True
    )
    panel(axes[0, 2], "Target particles per event", lambda p: p["target_count"])
    for index, (label, sample) in enumerate(SAMPLES.items()):
        panel(
            axes[1, index],
            f"{label} jet F1",
            lambda p, s=sample: p["jets"][s]["response_qualified_f1"],
            fraction=True,
        )
        panel(
            axes[2, index],
            f"{label} median jet response",
            lambda p, s=sample: p["jets"][s]["pt_ratio_median"],
            response=True,
        )
        axes[-1, index].set_xlabel("Optimizer step")
    if len(steps) <= 6:
        axes[0, 0].set_xticks([0, *steps])
    else:
        axes[0, 0].xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axes[0, 0].set_xlim(0, steps[-1])
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=3,
        frameon=False,
    )
    return fig


def gpu_figure(histories):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 3.8), layout="constrained", facecolor="white")
    axes = fig.subplots(1, 2, sharex=True)
    legend = {}
    for ax, title, label, key in zip(
        axes,
        ("GPU VRAM in use", "GPU utilization"),
        ("Device memory used (GiB)", "GPU busy (%)"),
        ("vram_peak_gib", "busy_percent"),
    ):
        for (mode, (_, mode_label)), color in zip(MODES.items(), MODE_COLORS):
            bins = (histories[mode].get("gpu") or {}).get("bins", [])
            ys = [finite_value(row[key]) for row in bins]
            if any(math.isfinite(value) for value in ys):
                (line,) = ax.plot(
                    [row["elapsed_seconds"] / 60 for row in bins],
                    ys,
                    label=mode_label,
                    color=color,
                    linewidth=1.5,
                    marker=".",
                    markersize=3,
                )
                legend[mode_label] = line
        if not ax.lines:
            ax.text(
                0.5,
                0.5,
                "No device samples available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set(xlabel="Elapsed worker time (min)", ylabel=label)
        ax.set_ylim(bottom=0, top=100 if key == "busy_percent" else None)
        ax.grid(axis="y", color="#dce4ec")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_xlim(left=0)
    if legend:
        fig.legend(
            legend.values(),
            legend.keys(),
            loc="outside upper center",
            ncols=3,
            frameon=False,
        )
    return fig


def figure_png(figure):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    with io.BytesIO() as buffer:
        FigureCanvasAgg(figure)
        figure.savefig(buffer, format="png", dpi=140)
        return buffer.getvalue()


def gpu_html(histories, gpu_png):
    def display(value, suffix=""):
        return f"{value:.1f}{suffix}" if math.isfinite(finite_value(value)) else "—"

    if not any(payload.get("gpu") for payload in histories.values()):
        return (
            "<h2>GPU telemetry</h2><p>No GPU telemetry was retained for this run.</p>"
        )
    rows = []
    for mode, (_, label) in MODES.items():
        values = final_scalars(histories[mode])
        cells = (
            display(values.get("gpu_overall_busy_percent"), "%"),
            display(values.get("gpu_busy_coverage_percent"), "%"),
            display(values.get("gpu_sampled_vram_peak_gib")),
            display(values.get("gpu_pytorch_reserved_peak_gib")),
            display(values.get("gpu_capacity_gib")),
        )
        rows.append(
            f"<tr><th scope='row'>{html.escape(label)}</th>"
            + "".join(f"<td>{cell}</td>" for cell in cells)
            + "</tr>"
        )
    plot = (
        ""
        if gpu_png is None
        else (
            f'<img src="data:image/png;base64,{base64.b64encode(gpu_png).decode("ascii")}" '
            'alt="Device VRAM use and GPU busy percentage over worker elapsed time for the three CLD modes.">'
        )
    )
    return f"""<h2>GPU telemetry</h2>
<p>Device readings are sampled about once a second. Each {GPU_BIN_SECONDS}-second plot bin shows the maximum sampled device VRAM and mean GPU busy percentage.
Overall GPU busy is time-weighted over valid readings across the profiled worker lifetime, including train, validation and inference, but not queuing or dataset staging.
Coverage shows the fraction of that lifetime with valid adjacent readings. PyTorch reserved memory is a separate process peak, not device-wide memory use.</p>
<table><thead><tr><th>Mode</th><th>Overall GPU busy</th><th>Coverage</th><th>Sampled VRAM peak (GiB)</th>
<th>PyTorch reserved peak (GiB)</th><th>Device capacity (GiB)</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
{plot}"""


def compare(args):
    from matplotlib import rc_context, rcParamsDefault

    entries = [json.loads(path.read_text()) for path in args.histories]
    histories = {entry["mode"]: entry for entry in entries}
    steps, settings = check_comparability(histories)
    with rc_context(rc=rcParamsDefault):
        png = figure_png(comparison_figure(histories, steps))
        gpu_png = (
            figure_png(gpu_figure(histories))
            if any((entry.get("gpu") or {}).get("bins") for entry in entries)
            else None
        )
    encoded = base64.b64encode(png).decode("ascii")
    revision = next(iter(histories.values()))["dataset"]["hub_revision"]
    report = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CLD full input comparison</title><style>
body{{font:16px/1.5 system-ui,sans-serif;color:#233348;margin:20px auto;padding:0 16px;max-width:1250px}}
img{{width:100%;height:auto}}
table{{border-collapse:collapse;width:100%;font-size:0.92rem}}
td,th{{border-bottom:1px solid #dce4ec;padding:0.4em 0.55em;text-align:right}}
th:first-child{{text-align:left}}
</style><h1>CLD full input comparison</h1>
<p>HEPTv2 set model, seed {settings["seed"]}, batch {settings["batch_size"]}. Evaluated at steps
{", ".join(f"{step:,}" for step in steps)} on CLD TFDS {VERSION}, configuration {CONFIG}, Hugging Face revision <code>{html.escape(revision)}</code>.</p>
<p>Each mode uses the same event selection. Validation loss and particle F1 use targets visible to that mode.
Jet F1 is response-qualified; jet response is the median predicted-to-target transverse-momentum ratio, omitted when no jets match.
Both evaluations use the TFDS test split, with per-sample limits of {settings["validation_events_per_sample"]} validation
and {settings["test_events_per_sample"]} jet inference events. They are training diagnostics, not independent test estimates.</p>
<img src="data:image/png;base64,{encoded}" alt="Aligned optimizer-step curves for three input views, comparing validation loss, particle F1, target count and per-sample jet F1 and response.">
{gpu_html(histories, gpu_png)}
</html>"""
    args.comparison_plots.parent.mkdir(parents=True, exist_ok=True)
    args.comparison_plots.write_text(report, encoding="utf-8")
    write_json(
        args.comparison_history,
        {
            "validation_steps": steps,
            "modes": histories,
            "report_created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        args.png.write_bytes(png)
    if args.gpu_png and gpu_png is not None:
        args.gpu_png.parent.mkdir(parents=True, exist_ok=True)
        args.gpu_png.write_bytes(gpu_png)
    if args.kfp_executor_input:
        write_kfp_metrics(
            args.kfp_executor_input,
            {
                f"{mode.replace('-', '_')}_{key}": value
                for mode, payload in histories.items()
                for key, value in final_scalars(payload).items()
            },
        )


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cli = commands.add_parser("prepare")
    prepare_cli.add_argument("--dataset-output", type=Path, required=True)
    prepare_cli.set_defaults(action=prepare)
    train_cli = commands.add_parser("train")
    source = train_cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-input", type=Path)
    source.add_argument("--data-dir", type=Path)
    train_cli.add_argument("--mode", choices=MODES, required=True)
    train_cli.add_argument("--steps", type=positive_int, default=10000)
    train_cli.add_argument("--validation-interval", type=positive_int, default=2000)
    train_cli.add_argument("--batch-size", type=positive_int, default=BATCH_SIZE)
    train_cli.add_argument(
        "--validation-events", type=positive_int, default=VALIDATION_EVENTS
    )
    train_cli.add_argument("--test-events", type=positive_int, default=TEST_EVENTS)
    train_cli.add_argument("--history-output", type=Path)
    train_cli.add_argument("--checkpoint-output", type=Path)
    train_cli.add_argument("--state-dir", type=Path)
    train_cli.add_argument("--scope-state-to-run", action="store_true")
    train_cli.add_argument("--resume-state-run-id", default="")
    train_cli.add_argument("--stop-at", type=positive_int)
    train_cli.add_argument("--checkpoint-every", type=positive_int, default=500)
    train_cli.add_argument("--segments", type=positive_int)
    train_cli.add_argument("--segment-index", type=positive_int)
    train_cli.add_argument("--num-workers", type=int, default=2)
    train_cli.add_argument("--kfp-executor-input", type=json.loads)
    train_cli.set_defaults(action=train)
    compare_cli = commands.add_parser("compare")
    compare_cli.add_argument("--histories", type=Path, nargs=3, required=True)
    compare_cli.add_argument("--comparison-plots", type=Path, required=True)
    compare_cli.add_argument("--comparison-history", type=Path, required=True)
    compare_cli.add_argument("--png", type=Path)
    compare_cli.add_argument("--gpu-png", type=Path)
    compare_cli.add_argument("--kfp-executor-input", type=json.loads)
    compare_cli.set_defaults(action=compare)
    args = parser.parse_args()
    if args.command == "train":
        if bool(args.segments) != bool(args.segment_index) or (
            args.segments and (args.stop_at or args.segment_index > args.segments)
        ):
            parser.error("Set a segment index within --segments, or use --stop-at")
        if (
            args.stop_at or args.segments or args.scope_state_to_run
        ) and not args.state_dir:
            parser.error("Segment training requires --state-dir")
        if args.resume_state_run_id and not args.scope_state_to_run:
            parser.error("--resume-state-run-id requires --scope-state-to-run")
        intermediate = (args.stop_at and args.stop_at < args.steps) or (
            args.segments and args.segment_index < args.segments
        )
        if not intermediate and (not args.history_output or not args.checkpoint_output):
            parser.error(
                "Final training requires --history-output and --checkpoint-output"
            )
    args.action(args)


if __name__ == "__main__":
    main()
