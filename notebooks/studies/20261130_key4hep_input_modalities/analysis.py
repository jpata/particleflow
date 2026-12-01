"""Load the archived input-modality runs and build figures, tables and slide HTML."""

import csv
import gzip
from html import escape
import json
from math import exp2
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullFormatter, ScalarFormatter  # noqa: E402
import numpy as np  # noqa: E402

PANDORA_DETECTORS = ("cld", "clic", "ild")
DETECTORS = (*PANDORA_DETECTORS, "idea")
DETECTOR_NAMES = {"cld": "CLD", "clic": "CLIC", "ild": "ILD", "idea": "IDEA"}
MODALITIES = ("hits", "track_calohit", "track_cluster")
MODALITY_NAMES = {"hits": "Tracker + calo hits", "track_calohit": "Tracks + calo hits",
                  "track_cluster": "Tracks + clusters"}
# Validated categorical slots 1-3 (blue, orange, aqua); line style is the secondary encoding.
COLORS = {"hits": "#257de0", "track_calohit": "#f47230", "track_cluster": "#00b894"}
STYLES = {"hits": "-", "track_calohit": "--", "track_cluster": ":"}
MARKERS = {"hits": "o", "track_calohit": "s", "track_cluster": "D"}
INK, MUTED = "#152538", "#607286"
PROCESSES = ("ttbar", "qq", "ww_fullhad")
HALF_LIFE = 3000
PF_STYLE = (0, (7, 2, 1.5, 2))
PF_COLOR = "#3d4b5c"
PF_SELECTION = "hits"  # Most inclusive target set: every visible particle with any element.
ENDPOINT_STEPS = tuple(range(96000, 100001, 1000))

P = "valid/metrics/particle/"
METRICS = {
    "loss": ("valid/Total_unweighted", "Unweighted validation loss", False),
    "f1": (P + "matching/f1", "Particle matching F1", True),
    "efficiency": (P + "matching/efficiency", "Particle efficiency", True),
    "purity": (P + "matching/purity", "Particle purity", True),
    "eff_ch": (P + "class_1/efficiency", "Charged hadron efficiency", True),
    "eff_nh": (P + "class_2/efficiency", "Neutral hadron efficiency", True),
    "eff_gamma": (P + "class_3/efficiency", "Photon efficiency", True),
    "pid": (P + "matched/pid_accuracy", "Matched PID accuracy", True),
    "count_mae": (P + "count/mae", "Particle count MAE / event", False),
    "matched_e": (P + "matched/energy_relative_abs_mean", "Matched |ΔE|/E (mean)", False),
    "met": (P + "event/met_abs_error", "MET |Δ| [GeV]", False),
    "event_e": (P + "event/energy_relative_abs_error", "Event |ΔE|/E", False),
    "jet_f1": (None, "Jet F1 (resp.-qualified)", True),
    "jet_iqr": (None, "Jet response IQR", False),
    "jet_med": (None, "Jet response median", None),
}
JET_KEYS = {"jet_f1": "response_qualified_f1", "jet_iqr": "iqr", "jet_med": "med"}


def flatten(tree, prefix=""):
    out = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, path + "/"))
        else:
            out[path] = value
    return out


def read_history(directory):
    return {int(path.stem.split("_")[1]): flatten(json.loads(path.read_text()))
            for path in directory.glob("step_*.json")}


def read_writer(directory):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    files = list(directory.glob("events.out.tfevents.*"))
    if not files or any(file.stat().st_size == 0 for file in files):
        raise ValueError(f"Missing or empty TensorBoard event files in {directory}")
    accumulator = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    return {tag: {event.step: float(event.value) for event in accumulator.Scalars(tag)}
            for tag in accumulator.Tags()["scalars"]}


def load_run(directory, detector):
    """Training-time history, with held-out jet metrics replaced by the checkpoint re-evaluation if present."""
    original = read_history(directory / "history")
    reevaluated_dir = directory / "history_reevaluated"
    replayed = read_history(reevaluated_dir)
    if replayed.keys() - original.keys():
        raise ValueError(f"Re-evaluated steps are missing from the original history in {directory}")
    for step, values in replayed.items():
        for key, value in original[step].items():
            if not key.startswith("step/") and values.get(key) != value:
                raise ValueError(f"Re-evaluation changed non-jet metric {key} at {step} in {directory}")
    history = original | replayed
    series = {}
    for name, (key, _, _) in METRICS.items():
        if key is not None:
            series[name] = {s: v[key] for s, v in history.items() if key in v}
        else:
            per_process = [{s: v[f"step/{detector}_edm_{proc}_full/jet_ratio/jet_ratio_target_to_pred_pt/{JET_KEYS[name]}"]
                            for s, v in history.items()} for proc in PROCESSES]
            series[name] = {s: float(np.mean([p[s] for p in per_process])) for s in per_process[0]}
    for proc in PROCESSES:
        for short, key in (("f1", "response_qualified_f1"), ("iqr", "iqr"), ("med", "med")):
            series[f"jet_{short}_{proc}"] = {
                s: v[f"step/{detector}_edm_{proc}_full/jet_ratio/jet_ratio_target_to_pred_pt/{key}"] for s, v in history.items()}
    return {"history": history, "series": series, "reevaluated_steps": sorted(replayed)}


def cross_check(directory, history):
    """Compare validation loss and particle F1 between history JSON and the validation TensorBoard writer."""
    writer = read_writer(directory / "tensorboard" / "valid")
    checked = 0
    for json_key, tb_key in (("valid/Total_unweighted", "step/loss_Total_unweighted"),
                             (P + "matching/f1", "validation/particle/matching/f1")):
        for step, value in writer[tb_key].items():
            if not np.isclose(history[step][json_key], value, rtol=3e-6, atol=1e-7):
                raise ValueError(f"History/TensorBoard mismatch for {json_key} at {step} in {directory}")
            checked += 1
    return checked


def load_pf_baseline(inputs):
    """Pandora PF scores per selection (see compute_pf_baseline.py); plots use only PF_SELECTION."""
    baseline = json.loads((inputs / "pf_baseline" / "pf_baseline.json").read_text())
    values = {}
    for detector in PANDORA_DETECTORS:
        for modality in MODALITIES:
            result = baseline["detectors"][detector]["selections"][modality]
            entry = {}
            for metric, (key, _, _) in METRICS.items():
                if key is not None and key.startswith(P):
                    entry[metric] = result["particle"][key[len(P):]]
                elif metric in JET_KEYS:
                    entry[metric] = float(np.mean([result["jets"][proc][JET_KEYS[metric]] for proc in PROCESSES]))
            entry["target_mean"] = result["particle"]["count/target_mean"]
            entry["events"] = result["particle"]["event_samples"]
            values[f"{detector}_{modality}"] = entry
    return values, baseline


def run_facts(directory):
    manifest = json.loads((directory / "scenario-manifest.json").read_text())
    summary = json.loads((directory / "benchmark" / "summary.json").read_text())
    metadata = json.loads((directory / "benchmark" / "metadata.json").read_text())
    job = manifest["job"]
    hours = summary["worker_elapsed_seconds"] / 3600
    return {
        "git_revision": manifest["git_revision"], "seed": job["seed"],
        "global_batch_size": job["global_batch_size"], "gpus": metadata["world_size"],
        "device": metadata["device"]["name"], "status": summary["status"], "steps": summary["steps"],
        "events_seen": job["global_batch_size"] * summary["steps"], "wall_hours": hours, "gpu_hours": hours * metadata["world_size"],
        "step_p50_s": summary["steady_training_step_seconds"]["p50"],
        "full_elements": manifest["resolved_config"]["full_elements"],
        "model_name": job["model_name"],
    }


def load_idea(inputs):
    idea = inputs / "idea"
    provenance = json.loads((idea / "runs.json").read_text())
    runs = {}
    for modality in MODALITIES:
        directory = idea / modality
        run = load_run(directory, "idea")
        manifest = json.loads((directory / "scenario-manifest.json").read_text())
        job = manifest["job"]
        telemetry = json.loads((directory / "benchmark" / "telemetry_1min.json").read_text())
        run["gpu"] = load_gpu(directory)
        hours = run["gpu"]["summary"]["wall_hours"]
        gpus = manifest["resolved_config"]["gpus"]
        steps = sorted(run["history"])
        if steps != list(range(1000, 100001, 1000)):
            raise ValueError(f"Unexpected validation steps for {directory}")
        run["facts"] = {
            "run_id": provenance[modality]["run_id"],
            "git_revision": manifest["git_revision"], "seed": job["seed"],
            "full_elements": manifest["resolved_config"]["full_elements"],
            "gpus": gpus, "global_batch_size": job["global_batch_size"],
            "steps": steps[-1], "events_seen": steps[-1] * job["global_batch_size"],
            "wall_hours": hours, "gpu_hours": hours * gpus, "step_p50_s": telemetry["step_p50_s"],
            "reevaluated_steps": run["reevaluated_steps"],
        }
        run["pf"] = {}
        runs[f"idea_{modality}"] = run
    return runs


def read_gz_csv(path):
    with gzip.open(path, "rt") as stream:
        return [{key: (float(value) if value != "" else np.nan) for key, value in row.items()} for row in csv.DictReader(stream)]


def load_gpu(directory):
    """Per-minute device telemetry and step timing, combined over ranks."""
    telemetry = read_gz_csv(directory / "benchmark" / "telemetry_1min.csv.gz")
    steps = read_gz_csv(directory / "benchmark" / "steps_1min.csv.gz")
    bins = sorted({row["bin_start_s"] for row in telemetry})
    by_bin = {b: [] for b in bins}
    for row in telemetry:
        by_bin[row["bin_start_s"]].append(row)
    hours = np.array(bins) / 3600
    training = np.array([np.mean([r["training_fraction"] for r in by_bin[b]]) >= 0.9 for b in bins])
    vram_mean = np.array([np.mean([r["vram_used_mean_gib"] for r in by_bin[b]]) for b in bins])
    vram_peak = np.array([np.max([r["vram_used_max_gib"] for r in by_bin[b]]) for b in bins])
    busy_train = np.array([np.nanmean([r["busy_training_mean"] for r in by_bin[b]]) if training[i] else np.nan
                           for i, b in enumerate(bins)])
    step_bins = {}
    for row in steps:
        step_bins.setdefault(row["bin_start_s"], []).append(row)
    step_hours = np.array(sorted(step_bins)) / 3600
    wait = np.array([np.mean([r["data_wait_mean_s"] for r in step_bins[b]]) for b in sorted(step_bins)])
    duration = np.array([np.mean([r["duration_mean_s"] for r in step_bins[b]]) for b in sorted(step_bins)])
    step_weights = np.array([np.sum([r["steps"] for r in step_bins[b]]) for b in sorted(step_bins)])
    total_wait = sum(r["data_wait_mean_s"] * r["steps"] for r in steps)
    total_duration = sum(r["duration_mean_s"] * r["steps"] for r in steps)
    ranks = len({row["rank"] for row in telemetry})
    summary = {
        "ranks": ranks,
        "wall_hours": float((bins[-1] + 60) / 3600),
        "training_wall_fraction": float(np.mean(training)),
        "train_vram_median_gib": float(np.median(vram_mean[training])),
        "train_vram_p95_gib": float(np.percentile(vram_peak[training], 95)),
        "peak_vram_gib": float(vram_peak.max()),
        "busy_train_mean": float(np.nanmean(busy_train)),
        "data_wait_fraction": float(total_wait / total_duration),
        "step_duration_mean_s": float(total_duration / sum(r["steps"] for r in steps)),
    }
    return {"hours": hours, "training": training, "vram_mean": vram_mean, "vram_peak": vram_peak,
            "busy_train": busy_train, "step_hours": step_hours, "wait": wait, "duration": duration,
            "step_weights": step_weights, "summary": summary}


def rolling(hours, values, window_hours):
    """Trailing mean over a wall-clock window, ignoring NaN bins."""
    out = np.full(len(values), np.nan)
    for i, h in enumerate(hours):
        sel = (hours > h - window_hours) & (hours <= h) & np.isfinite(values)
        if sel.any():
            out[i] = values[sel].mean()
    return out


def update_ema(values, half_life=HALF_LIFE):
    points = iter(sorted(values.items()))
    previous_step, average = next(points)
    smoothed = {previous_step: average}
    for step, value in points:
        weight = 1 - exp2(-(step - previous_step) / half_life)
        average += weight * (value - average)
        smoothed[step] = average
        previous_step = step
    return smoothed


def endpoint(values):
    window = [values[s] for s in ENDPOINT_STEPS]
    return float(np.mean(window)), float(np.std(window))


def setup_plotting():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 14,
        "axes.titleweight": "bold", "axes.labelsize": 11, "legend.fontsize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bcc9d4",
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "svg.fonttype": "none",
    })


def canvas(rows, cols=3, height=4.65):
    fig, axes = plt.subplots(rows, cols, figsize=(11.6, height), squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.06, hspace=0.06, wspace=0.06)
    for axis in axes.flat:
        axis.grid(axis="y", color="#e4ebf0", linewidth=0.9)
        axis.set_axisbelow(True)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    return fig, axes


def save(fig, figures, name):
    fig.savefig(figures / f"{name}.svg")
    fig.savefig(figures / f"{name}.pdf")
    plt.close(fig)


def plot_trajectory(axis, runs, detector, metric):
    for modality in MODALITIES:
        raw = runs[f"{detector}_{modality}"]["series"][metric]
        steps = sorted(raw)
        axis.plot([s / 1000 for s in steps], [raw[s] for s in steps], color=COLORS[modality],
                  lw=0.8, alpha=0.22)
        smooth = update_ema(raw)
        axis.plot([s / 1000 for s in steps], [smooth[s] for s in steps], color=COLORS[modality],
                  ls=STYLES[modality], lw=2)
    axis.set_xlim(0, 101)


def trajectory_figure(runs, figures, name, metrics, log_ticks=None):
    fig, axes = canvas(len(metrics), cols=len(DETECTORS))
    for row, metric in enumerate(metrics):
        ticks = log_ticks.get(metric) if log_ticks else None
        for col, detector in enumerate(DETECTORS):
            axis = axes[row, col]
            plot_trajectory(axis, runs, detector, metric)
            pf = runs[f"{detector}_{PF_SELECTION}"]["pf"].get(metric)
            if pf is not None:
                axis.axhline(pf, color=PF_COLOR, ls=PF_STYLE, lw=1.6, zorder=3)
            if ticks is not None:
                axis.set_yscale("log")
                axis.yaxis.set_major_formatter(ScalarFormatter())
                axis.yaxis.set_minor_formatter(NullFormatter())
                axis.set_yticks(ticks)
            axis.set_xticks([0, 25, 50, 75, 100])
            if row == 0:
                axis.set_title(DETECTOR_NAMES[detector])
            if col == 0:
                axis.set_ylabel(METRICS[metric][1], fontsize=10.5)
            if row == len(metrics) - 1:
                axis.set_xlabel("Optimizer step [k]")
            else:
                axis.tick_params(labelbottom=False)
        # Shared y-range per row so detectors are directly comparable.
        lows, highs = zip(*(axis.get_ylim() for axis in axes[row]))
        for axis in axes[row]:
            axis.set_ylim(min(lows), max(highs))
    save(fig, figures, name)


def endpoint_figure(runs, figures, metrics):
    fig, axes = canvas(2, 3, height=4.75)
    offsets = dict(zip(MODALITIES, (-0.2, 0.0, 0.2)))
    for axis, metric in zip(axes.flat, metrics):
        for modality in MODALITIES:
            for x, detector in enumerate(DETECTORS):
                mean, _ = endpoint(runs[f"{detector}_{modality}"]["series"][metric])
                axis.plot(x + offsets[modality], mean, color=COLORS[modality], marker=MARKERS[modality],
                          ms=9, ls="none", mec="white", mew=1.5)
        for x, detector in enumerate(DETECTORS):
            pf = runs[f"{detector}_{PF_SELECTION}"]["pf"].get(metric)
            if pf is not None:
                axis.hlines(pf, x - 0.36, x + 0.36, color=PF_COLOR, ls=PF_STYLE, lw=1.8, zorder=1)
        axis.set_xticks(range(len(DETECTORS)), [DETECTOR_NAMES[d] for d in DETECTORS])
        axis.set_xlim(-0.5, len(DETECTORS) - 0.5)
        better = METRICS[metric][2]
        arrow = " ↑" if better else " ↓"
        axis.set_title(METRICS[metric][1] + arrow, fontsize=12)
    save(fig, figures, "endpoint_summary")


def gpu_figure(runs, figures):
    fig, axes = canvas(3, cols=len(DETECTORS), height=4.95)
    max_hours = max(run["gpu"]["summary"]["wall_hours"] for run in runs.values())
    end_hour = 10 * np.ceil(max_hours / 10)
    for col, detector in enumerate(DETECTORS):
        for modality in MODALITIES:
            gpu = runs[f"{detector}_{modality}"]["gpu"]
            color, style = COLORS[modality], STYLES[modality]
            hourly = np.floor(gpu["hours"])
            peak_hours = np.unique(hourly)
            peaks = [gpu["vram_peak"][hourly == h].max() for h in peak_hours]
            axes[0, col].plot(peak_hours + 0.5, peaks, color=color, lw=1.0, alpha=0.55, marker=MARKERS[modality], ms=2.5)
            train_vram = np.where(gpu["training"], gpu["vram_mean"], np.nan)
            axes[0, col].plot(gpu["hours"], rolling(gpu["hours"], train_vram, 0.25), color=color, ls=style, lw=2)
            axes[1, col].plot(gpu["hours"], rolling(gpu["hours"], gpu["busy_train"], 0.5), color=color, ls=style, lw=2)
            axes[2, col].plot(gpu["step_hours"], rolling(gpu["step_hours"], gpu["wait"], 0.5), color=color, ls=style, lw=2)
        axes[0, col].set_title(DETECTOR_NAMES[detector])
        axes[2, col].set_xlabel("Wall-clock time [h]")
        for row in range(3):
            axes[row, col].set_xlim(0, end_hour)
            axes[row, col].xaxis.set_major_locator(MaxNLocator(nbins=4))
            if row < 2:
                axes[row, col].tick_params(labelbottom=False)
    labels = ("VRAM [GiB]", "Busy, training [%]", "Data wait [s/step]")
    for row, label in enumerate(labels):
        axes[row, 0].set_ylabel(label, fontsize=10.5)
        lows, highs = zip(*(axis.get_ylim() for axis in axes[row]))
        for axis in axes[row]:
            axis.set_ylim(0 if row != 1 else max(0, min(lows)), max(highs) if row != 1 else 100)
    save(fig, figures, "gpu_timeline")


def gpu_html(runs):
    body = []
    for detector in DETECTORS:
        for modality in MODALITIES:
            run = runs[f"{detector}_{modality}"]
            g = run["gpu"]["summary"]
            first = f'<td rowspan="3" class="det">{DETECTOR_NAMES[detector]}</td>' if modality == MODALITIES[0] else ""
            body.append(
                f'<tr class="{modality}">{first}<td class="mod">{escape(MODALITY_NAMES[modality])}</td>'
                f'<td>{g["ranks"]} × {run["facts"]["global_batch_size"] // g["ranks"]}</td>'
                f'<td>{g["train_vram_median_gib"]:.1f}</td><td>{g["peak_vram_gib"]:.1f}</td>'
                f'<td>{g["busy_train_mean"]:.0f}</td><td>{100 * g["data_wait_fraction"]:.0f}</td>'
                f'<td>{100 * g["training_wall_fraction"]:.0f}</td><td>{g["wall_hours"]:.1f}</td></tr>')
    return ('<table class="data compact"><thead><tr><th></th><th>Inputs</th><th>GCDs × events</th>'
            '<th>Training VRAM, median [GiB]</th><th>Peak VRAM, any phase [GiB]</th><th>GPU busy in training [%]</th>'
            '<th>Data wait / step time [%]</th><th>Wall time in training loop [%]</th><th>Wall [h]</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


PCA_FIGURES = ("hit_pca", "track_calohit_pca", "track_cluster_pca")


def oblique_basis():
    """Orthographic camera basis (horizontal, vertical, depth) in detector coordinates."""
    azimuth, elevation = np.deg2rad([40, 18])
    c, s = np.cos(azimuth), np.sin(azimuth)
    tilt, pitch = np.sin(elevation), np.cos(elevation)
    # The vertical basis has no z component, so the projected beam axis is exactly horizontal.
    return np.array([[-tilt * c, -tilt * s, pitch],
                     [-s, c, 0],
                     [pitch * c, pitch * s, tilt]])


def event_pca_figures(inputs, figures):
    views = {}
    basis = oblique_basis()
    for name in PCA_FIGURES:
        events = {}
        for detector in DETECTORS:
            with np.load(inputs / name / f"{detector}.npz") as event:
                events[detector] = dict(event)
        views[name] = events
    limits = event_pca_limits(views.values(), basis)
    for name, events in views.items():
        event_pca_figure(events, figures / f"{name}.png", basis, limits)


def event_pca_limits(views, basis):
    """Keep the viewport fixed for each detector across a series of event displays."""
    bounds = {detector: [] for detector in DETECTORS}
    for events in views:
        for detector, event in events.items():
            bounds[detector].append(event["position_mm"] / 1000)
            if "track_paths_mm" in event:
                bounds[detector].append(event["track_paths_mm"].reshape(-1, 3) / 1000)
    limits = {}
    # Half-metre limits with at least 0.1 m padding keep every point in view.
    for detector, arrays in bounds.items():
        points = np.concatenate(arrays)
        xy_limit = np.ceil((np.abs(points[:, :2]).max() + 0.1) * 2) / 2
        projected_limit = np.ceil((np.abs(points @ basis[:2].T).max(axis=0) + 0.1) * 2) / 2
        limits[detector] = xy_limit, projected_limit
    return limits


def event_pca_figure(events, output, basis, limits, *, show_view_names=True):
    fig = plt.figure(figsize=(11.6, 5.38))
    grid = fig.add_gridspec(2, 2, left=0.036, right=0.988, bottom=0.073, top=0.95, hspace=0.32, wspace=0.105)
    for index, (detector, event) in enumerate(events.items()):
        xy_limit, projected_limit = limits[detector]
        panel = grid[index // 2, index % 2].subgridspec(1, 2, width_ratios=(1.68, 1), wspace=0.13)
        oblique = fig.add_subplot(panel[0])
        transverse = fig.add_subplot(panel[1])
        positions = event["position_mm"] / 1000
        scores = event["scores"]
        low, high = np.percentile(scores, [2, 98], axis=0)
        rgb = np.clip((scores - low) / (high - low), 0, 1)
        tracker = event["kind"] == 1
        has_tracks = "track_paths_mm" in event
        scatter = ~tracker if has_tracks else np.ones(len(positions), dtype=bool)
        rgba = np.column_stack((rgb, np.where(tracker, 0.92, 0.65)))[scatter]
        size = np.where(tracker, 3.2, 1.7)[scatter]
        if output.stem == "track_cluster_pca":
            size.fill(7.5)
            rgba[:, 3] = 0.88

        projected = positions[scatter] @ basis.T
        order = np.argsort(projected[:, 2], kind="stable")
        oblique.scatter(*projected[order, :2].T, s=size[order], c=rgba[order], linewidths=0)
        transverse.scatter(*positions[scatter, :2].T, s=size, c=rgba, linewidths=0)
        title = DETECTOR_NAMES[detector]
        if has_tracks:
            paths = event["track_paths_mm"] / 1000
            track_colors = rgb[tracker]
            oblique.add_collection(LineCollection(paths @ basis[:2].T, colors=track_colors, linewidths=1))
            transverse.add_collection(LineCollection(paths[:, :, :2], colors=track_colors, linewidths=1))
            title += f' ({event["magnetic_field_tesla"]:g} T)'

        beam_max = 2 * int(projected_limit[0] / (2 * basis[0, 2]))
        beam_ticks = np.arange(-beam_max, beam_max + 1, 2)
        oblique.set(xlim=(-projected_limit[0], projected_limit[0]), ylim=(-projected_limit[1], projected_limit[1]),
                    aspect="equal", xticks=beam_ticks * basis[0, 2], xticklabels=beam_ticks, yticks=[],
                    xlabel="z [m]")
        oblique.set_title(title, loc="left", fontsize=14, pad=5)
        oblique.axhline(0, color="#e4ebf0", linewidth=0.85, zorder=0)
        oblique.spines["left"].set_visible(False)
        if index == 0:
            origin = projected_limit * [0.72, 0.70]
            for label, direction in zip("xyz", basis[:2].T):
                endpoint = origin + 0.6 * direction
                oblique.annotate("", xy=endpoint, xytext=origin, arrowprops={"arrowstyle": "->", "color": MUTED})
                oblique.text(*(endpoint + 0.15 * direction), label, ha="center", va="center", color=MUTED, fontsize=8)
        xy_max = 2 * int(xy_limit / 2)
        xy_ticks = np.arange(-xy_max, xy_max + 1, 2)
        transverse.set(xlim=(-xy_limit, xy_limit), ylim=(-xy_limit, xy_limit), aspect="equal",
                       xticks=xy_ticks, yticks=xy_ticks, xlabel="x [m]", ylabel="y [m]")
        if show_view_names:
            oblique.set_title("Oblique 3D", loc="right", fontsize=9, color=MUTED, pad=5)
            transverse.set_title("Transverse", loc="right", fontsize=9, color=MUTED, pad=9)
        for axis in (oblique, transverse):
            axis.set_axisbelow(True)
            axis.grid(color="#e4ebf0", linewidth=0.85)
            axis.tick_params(labelsize=9, length=3)
            axis.xaxis.labelpad = 1
            axis.yaxis.labelpad = 1
    fig.savefig(output, dpi=210)
    plt.close(fig)


PAIRS = (("hits", "track_calohit"), ("hits", "track_cluster"), ("track_calohit", "track_cluster"))
LEVELS = ("encoder", "decoder")
SHORT = {"hits": "Hits", "track_calohit": "Trk+calo", "track_cluster": "Trk+clus"}
BOOTSTRAP = 20


def load_representations(inputs):
    """Per-particle encoder and decoder vectors of the nine final checkpoints (see compute_representations.py)."""
    data = {}
    for detector in ("cld", "clic", "ild"):
        with np.load(inputs / "representations" / f"{detector}.npz") as stream:
            data[detector] = {key: stream[key] for key in stream.files}
    return data


def linear_cka(a, b):
    """Linear centered kernel alignment between two (particles x features) matrices."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return float(np.linalg.norm(a.T @ b) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def truth_basis(data, selection):
    """Target-level truth: class one-hot, charge, log pT, log E, eta, phi direction, plus squares and products."""
    cls = data["true_cls"][selection].astype(int)
    log_pt, log_e = np.log(data["true_pt"][selection]), np.log(data["true_energy"][selection])
    eta, phi = data["true_eta"][selection], data["true_phi"][selection]
    kinematics = np.column_stack([log_pt, log_e, eta, np.sin(phi), np.cos(phi)])
    products = np.column_stack([kinematics[:, i] * kinematics[:, j] for i in range(5) for j in range(i, 5)])
    return np.column_stack([np.ones(len(cls)), np.eye(6)[cls][:, 1:], data["true_charge"][selection], kinematics, products])


def residualize(values, basis):
    beta, *_ = np.linalg.lstsq(basis, values, rcond=None)
    return values - basis @ beta


def ridge_r2(x_train, y_train, x_test, y_test):
    """Held-out, variance-weighted R^2 of a ridge map x -> y (inputs standardized on the training events)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score

    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    model = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit((x_train - mean) / std, y_train)
    return float(r2_score(y_test, model.predict((x_test - mean) / std), multioutput="variance_weighted"))


def class_probe(x_train, y_train, x_test, y_test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    model = LogisticRegression(max_iter=3000, C=0.1).fit((x_train - mean) / std, y_train)
    return float(balanced_accuracy_score(y_test, model.predict((x_test - mean) / std)))


def representation_metrics(data):
    """Compare the three input selections on the particles that every model reconstructs (matched in all three).

    - CKA: linear CKA between two models' vectors for the same particles, with an event bootstrap; "beyond
      kinematics" repeats it after the truth basis is regressed out of both.
    - cross-prediction: held-out R^2 of a ridge map from model A's vectors to model B's (even/odd event folds).
    - truth R^2: share of a model's vector variance that is linear in the truth basis.
    - class probe: balanced accuracy of a logistic regression for the true class.
    """
    from threadpoolctl import threadpool_limits

    with threadpool_limits(8):
        return _representation_metrics(data)


def _representation_metrics(data):
    common = np.all([data[f"{m}/matched"] for m in MODALITIES], axis=0)
    events = data["event"][common]
    basis = truth_basis(data, common)
    cls = data["true_cls"][common].astype(int)
    folds = [(events % 2 == 0, events % 2 == 1), (events % 2 == 1, events % 2 == 0)]
    rng = np.random.default_rng(12345)
    unique_events = np.unique(events)
    rows_by_event = {e: np.flatnonzero(events == e) for e in unique_events}
    samples = [np.concatenate([rows_by_event[e] for e in rng.choice(unique_events, len(unique_events))])
               for _ in range(BOOTSTRAP)]
    out = {"particles": int(common.sum()), "events": int(len(unique_events)), "union_particles": int(len(common))}
    for level in LEVELS:
        vectors = {m: data[f"{m}/{level}"][common].astype(np.float64) for m in MODALITIES}
        residuals = {m: residualize(v, basis) for m, v in vectors.items()}
        for a, b in PAIRS:
            for name, source in (("cka", vectors), ("cka_beyond", residuals)):
                values = [linear_cka(source[a][s], source[b][s]) for s in samples]
                out[f"{level}/{name}/{a}/{b}"] = (linear_cka(source[a], source[b]), float(np.std(values)))
        for a in MODALITIES:
            out[f"{level}/truth_r2/{a}"] = float(np.mean([ridge_r2(basis[tr], vectors[a][tr], basis[te], vectors[a][te])
                                                          for tr, te in folds]))
            out[f"{level}/class_probe/{a}"] = float(np.mean([class_probe(vectors[a][tr], cls[tr], vectors[a][te], cls[te])
                                                             for tr, te in folds]))
            for b in MODALITIES:
                if a != b:
                    out[f"{level}/cross_r2/{a}/{b}"] = float(np.mean(
                        [ridge_r2(vectors[a][tr], vectors[b][tr], vectors[a][te], vectors[b][te]) for tr, te in folds]))
    # Which particles each model misses, among all particles every selection can see (owned in all three).
    visible = np.all([data[f"{m}/owned"] for m in MODALITIES], axis=0)
    missed = {m: ~data[f"{m}/matched"][visible] for m in MODALITIES}
    out["visible_particles"] = int(visible.sum())
    for m in MODALITIES:
        out[f"missed/{m}"] = float(missed[m].mean())
    out["missed/all"] = float(np.all(list(missed.values()), axis=0).mean())
    count = np.sum(list(missed.values()), axis=0)
    for m in MODALITIES:
        out[f"missed/only/{m}"] = float((missed[m] & (count == 1)).mean())
    out["missed/two"] = float((count == 2).mean())
    out["missed/any"] = float(np.any(list(missed.values()), axis=0).mean())
    for a, b in PAIRS:
        both = (missed[a] & missed[b]).sum()
        out[f"missed/jaccard/{a}/{b}"] = float(both / (missed[a] | missed[b]).sum())
    return out


ENCODER_COLOR, DECODER_COLOR = "#3d4b5c", "#a9b6c3"


def representation_figure(metrics, figures):
    fig, axes = canvas(2, 3, height=4.9)
    x = np.arange(len(PAIRS))
    for col, detector in enumerate(metrics):
        m = metrics[detector]
        axis = axes[0, col]
        for offset, level, color in ((-0.18, "encoder", ENCODER_COLOR), (0.18, "decoder", DECODER_COLOR)):
            raw = [m[f"{level}/cka/{a}/{b}"][0] for a, b in PAIRS]
            beyond = [m[f"{level}/cka_beyond/{a}/{b}"][0] for a, b in PAIRS]
            axis.bar(x + offset, raw, width=0.34, color=color, edgecolor="white", linewidth=1.5)
            axis.plot(x + offset, beyond, ls="none", marker="D", ms=7, mfc="white", mec=INK, mew=1.4)
        axis.set_xticks(x, [f"{SHORT[a]}\nvs {SHORT[b]}" for a, b in PAIRS], fontsize=10)
        axis.set_ylim(0, 1)
        axis.set_title(DETECTOR_NAMES[detector])
        axis = axes[1, col]
        # Missed particles among those visible to all three selections, split by how many models miss them.
        labels = [SHORT[mod] + "\nonly" for mod in MODALITIES] + ["Two\nmodels", "All\nthree"]
        values = [100 * m[f"missed/only/{mod}"] for mod in MODALITIES] + [100 * m["missed/two"], 100 * m["missed/all"]]
        colors = [COLORS[mod] for mod in MODALITIES] + [DECODER_COLOR, ENCODER_COLOR]
        bars = axis.bar(np.arange(5), values, width=0.7, color=colors, edgecolor="white", linewidth=1.5)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.3, f"{value:.1f}", ha="center", va="bottom",
                      fontsize=9.5, color=INK)
        axis.set_xticks(np.arange(5), labels, fontsize=9.5)
        axis.tick_params(axis="x", length=0)
    axes[0, 0].set_ylabel("Linear CKA", fontsize=10.5)
    axes[1, 0].set_ylabel("Missed particles [%]", fontsize=10.5)
    highs = [axis.get_ylim()[1] for axis in axes[1]]
    for axis in axes[1]:
        axis.set_ylim(0, max(highs) * 1.08)
    save(fig, figures, "representations")


CLASS_SYMBOLS = {1: "h±", 2: "h0", 3: "γ", 4: "e", 5: "μ"}


def aligned_event(data, level, background=False):
    """Put the three models' vectors in one frame and project one event to two dimensions.

    Each model's vectors are centred and scaled to unit mean squared norm, the track-input models are rotated onto the
    hits model with orthogonal Procrustes (rotation only, so distances are kept), and the three aligned sets are
    projected on their two leading principal components. Centring, rotations and components are fitted on the other
    events; the shown event is the qq event with the median number of particles that all three models reconstruct.
    """
    from scipy.linalg import orthogonal_procrustes

    common = np.all([data[f"{m}/matched"] for m in MODALITIES], axis=0)
    events, process = data["event"][common], data["process"][common]
    counts = {e: int((events == e).sum()) for e in np.unique(events[process == PROCESSES.index("qq")])}
    median = np.median(list(counts.values()))
    shown = min(counts, key=lambda e: (abs(counts[e] - median), e))
    fit = events != shown
    vectors = {}
    for m in MODALITIES:
        x = data[f"{m}/{level}"][common].astype(np.float64)
        x = x - x[fit].mean(0)
        vectors[m] = x / np.sqrt((x[fit] ** 2).sum(1).mean())
    for m in MODALITIES[1:]:
        rotation, _ = orthogonal_procrustes(vectors[m][fit], vectors[MODALITIES[0]][fit])
        vectors[m] = vectors[m] @ rotation
    stacked = np.concatenate([vectors[m][fit] for m in MODALITIES])
    _, _, components = np.linalg.svd(stacked - stacked.mean(0), full_matrices=False)
    center = stacked.mean(0)
    # Orient the axes the same way for every level: charged hadrons at negative PC1, higher energy at positive PC2.
    projected = (stacked - center) @ components[:2].T
    cls_fit = np.tile(data["true_cls"][common][fit], len(MODALITIES))
    log_e_fit = np.tile(np.log(data["true_energy"][common][fit]), len(MODALITIES))
    if projected[cls_fit == 1, 0].mean() > projected[cls_fit == 3, 0].mean():
        components[0] *= -1
    if np.corrcoef(projected[:, 1], log_e_fit)[0, 1] < 0:
        components[1] *= -1
    sel = ~fit
    same = np.mean([np.linalg.norm(vectors[a][sel] - vectors[b][sel], axis=1).mean() for a, b in PAIRS])
    other = vectors[MODALITIES[0]][sel]
    between = np.linalg.norm(other[:, None] - other[None], axis=2)[~np.eye(len(other), dtype=bool)].mean()
    background_points = (stacked - center) @ components[:2].T
    extra = {"background": background_points,
             "lobes": {name: background_points[cls_fit == k].mean(0) for name, k in (("charged hadrons", 1), ("photons", 3))},
             "energy_correlation": float(np.corrcoef(background_points[:, 1], log_e_fit)[0, 1])} if background else {}
    return {**extra, "event": int(shown), "particles": int(sel.sum()),
            "points": {m: (vectors[m][sel] - center) @ components[:2].T for m in MODALITIES},
            "cls": data["true_cls"][common][sel].astype(int), "energy": data["true_energy"][common][sel],
            "same_particle_distance": float(same), "between_particle_distance": float(between)}


EVENT_DETECTOR = "cld"
HIGHLIGHT = 10


def event_embedding_figure(data, figures):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), layout="constrained")
    info = {}
    for axis, level in zip(axes, LEVELS):
        event = aligned_event(data[EVENT_DETECTOR], level, background=True)
        info[level] = {k: v for k, v in event.items() if k not in ("points", "cls", "energy", "background", "lobes")}
        for name, (x, y) in event["lobes"].items():
            axis.text(x, event["background"][:, 1].min(), name, ha="center", va="bottom", fontsize=10.5,
                      color=MUTED, style="italic")
        axis.hexbin(*event["background"].T, gridsize=45, cmap="Greys", bins="log", mincnt=1, alpha=0.35, linewidths=0)
        pts = event["points"]
        order = np.argsort(-event["energy"])
        top = set(order[:HIGHLIGHT].tolist())
        for i in range(event["particles"]):
            tri = np.array([pts[m][i] for m in MODALITIES] + [pts[MODALITIES[0]][i]])
            highlighted = i in top
            axis.fill(tri[:-1, 0], tri[:-1, 1], color="#5b6b7c", alpha=0.10 if highlighted else 0.0, lw=0, zorder=1)
            axis.plot(tri[:, 0], tri[:, 1], color="#5b6b7c" if highlighted else "#c9d3dc", lw=1.0 if highlighted else 0.6, zorder=1)
            for m in MODALITIES:
                axis.plot(*pts[m][i], ls="none", marker=MARKERS[m], ms=8 if highlighted else 4, color=COLORS[m],
                          mec="white", mew=0.9, alpha=1.0 if highlighted else 0.45, zorder=3 if highlighted else 2)
        axis.autoscale_view()
        placed = []
        for rank, i in enumerate(order[:HIGHLIGHT], start=1):
            x, y = np.mean([pts[m][i] for m in MODALITIES], axis=0)
            # Fan out labels whose particles sit on top of each other, keeping a leader line to the centroid.
            anchor = axis.transData.transform((x, y))
            offset = np.zeros(2)
            while any(np.hypot(*(anchor + offset - q)) < 17 for q in placed):
                offset += (14, 9)
            placed.append(anchor + offset)
            axis.annotate(str(rank), (x, y), xytext=tuple(offset), textcoords="offset points", ha="center", va="center",
                          fontsize=9, fontweight="bold", color=INK, zorder=4,
                          bbox={"boxstyle": "circle,pad=0.18", "fc": "white", "ec": "#5b6b7c", "lw": 0.8},
                          arrowprops={"arrowstyle": "-", "color": "#5b6b7c", "lw": 0.7} if offset.any() else None)
        axis.set_xticks([])
        axis.set_yticks([])
        for side in ("left", "bottom"):
            axis.spines[side].set_color("#bcc9d4")
        axis.set_xlabel("Aligned PC1 (particle type)", fontsize=10.5)
        axis.set_ylabel("Aligned PC2 (higher energy ↑)", fontsize=10.5)
        axis.set_title({"encoder": "Encoder (backbone output per particle)",
                        "decoder": "Decoder (matched set slot)"}[level], fontsize=13)
        info["highlighted"] = [{"rank": r, "class": CLASS_SYMBOLS.get(int(event["cls"][i]), "?"),
                                "energy_gev": float(event["energy"][i])} for r, i in enumerate(order[:HIGHLIGHT], start=1)]
    save(fig, figures, "event_embeddings")
    return info


def event_particles_html(info):
    items = "".join(f"<li><b>{p['rank']}</b> {escape(p['class'])} {p['energy_gev']:.0f} GeV</li>" for p in info["highlighted"])
    return f'<ol class="particles">{items}</ol>'


def representation_rows(metrics):
    rows = []
    for detector in metrics:
        for key, value in metrics[detector].items():
            if isinstance(value, tuple):
                rows.append((detector, key, value[0], value[1]))
            else:
                rows.append((detector, key, value, ""))
    return "detector,metric,value,bootstrap_std\n" + "".join(f"{d},{k},{v},{e}\n" for d, k, v, e in rows)


def endpoint_table(runs, detectors=DETECTORS):
    rows = []
    for detector in detectors:
        for modality in MODALITIES:
            series = runs[f"{detector}_{modality}"]["series"]
            row = {"detector": detector, "modality": modality}
            for metric in METRICS:
                mean, std = endpoint(series[metric])
                row[metric], row[metric + "_std"] = mean, std
                row[metric + "_100k"] = series[metric][100000]
                row["pf_" + metric] = runs[f"{detector}_{modality}"]["pf"].get(metric, float("nan"))
            rows.append(row)
    return rows


def first_reach(values, threshold, higher=True):
    smooth = update_ema(values)
    for step in sorted(smooth):
        if (smooth[step] >= threshold) if higher else (smooth[step] <= threshold):
            return step
    return None


def generate(study):
    inputs = study / "inputs"
    output = study / "output"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((inputs / "runs.json").read_text())
    runs, checked = {}, 0
    pf_values, pf_baseline = load_pf_baseline(inputs)
    for key, info in provenance.items():
        detector = key.split("_")[0]
        directory = inputs / key
        run = load_run(directory, detector)
        checked += cross_check(directory, run["history"])
        run["facts"] = run_facts(directory) | {"run_id": info["run_id"]}
        run["gpu"] = load_gpu(directory)
        runs[key] = run
        run["pf"] = pf_values[f"{detector}_{PF_SELECTION}"]
        run["split1_target_mean"] = pf_values[key]["target_mean"]
        steps = sorted(run["history"])
        if steps[0] != 1000 or steps[-1] != 100000 or len(steps) != 100:
            raise ValueError(f"Unexpected validation steps for {key}")

    idea_runs = load_idea(inputs)
    checked += sum(cross_check(inputs / "idea" / modality, idea_runs[f"idea_{modality}"]["history"])
                   for modality in MODALITIES)
    runs.update(idea_runs)
    setup_plotting()
    trajectory_figure(runs, figures, "loss", ["loss"], log_ticks={"loss": [0.3, 0.5, 1, 2, 3]})
    trajectory_figure(runs, figures, "particle_f1", ["f1"])
    trajectory_figure(runs, figures, "efficiency_purity", ["efficiency", "purity"])
    trajectory_figure(runs, figures, "hadrons", ["eff_ch", "eff_nh"])
    trajectory_figure(runs, figures, "photons_pid", ["eff_gamma", "pid"])
    trajectory_figure(runs, figures, "count_energy", ["count_mae", "matched_e"])
    trajectory_figure(runs, figures, "event", ["met", "event_e"],
                      log_ticks={"met": [4, 8, 16, 32, 64, 128], "event_e": [0.05, 0.1, 0.2, 0.4, 0.8]})
    trajectory_figure(runs, figures, "jets", ["jet_f1", "jet_iqr"])
    endpoint_figure(runs, figures, ["f1", "eff_nh", "eff_gamma", "matched_e", "met", "jet_iqr"])
    gpu_figure(runs, figures)
    event_pca_figures(inputs, figures)
    representations = load_representations(inputs)
    rep_metrics = {d: representation_metrics(data) for d, data in representations.items()}
    representation_figure(rep_metrics, figures)
    rep_events = event_embedding_figure(representations, figures)
    (output / "representation_metrics.csv").write_text(representation_rows(rep_metrics))

    table = endpoint_table(runs)
    columns = list(table[0])
    (output / "endpoint_metrics.csv").write_text(
        ",".join(columns) + "\n" + "".join(",".join(str(row[c]) for c in columns) + "\n" for row in table))
    trajectories = ["run,step," + ",".join(METRICS)]
    for key, run in runs.items():
        for step in sorted(run["history"]):
            trajectories.append(f"{key},{step}," + ",".join(str(run["series"][m][step]) for m in METRICS))
    (output / "trajectories.csv").write_text("\n".join(trajectories) + "\n")
    reach = {key: {"f1_0p80": first_reach(run["series"]["f1"], 0.80),
                   "jet_iqr_0p10": first_reach(run["series"]["jet_iqr"], 0.10, higher=False)}
             for key, run in runs.items()}
    summary = {"tensorboard_values_checked": checked, "endpoint_steps": list(ENDPOINT_STEPS),
               "ema_half_life_steps": HALF_LIFE, "first_reach_smoothed": reach,
               "pf_baseline_selection": PF_SELECTION,
               "pf_baseline": {d: pf_values[f"{d}_{PF_SELECTION}"] for d in PANDORA_DETECTORS},
               "pf_baseline_sources": {d: pf_baseline["detectors"][d]["sources"] for d in PANDORA_DETECTORS},
               "representations": {d: {k: (list(v) if isinstance(v, tuple) else v) for k, v in rep_metrics[d].items()}
                                   for d in rep_metrics},
               "event_embeddings": rep_events,
               "runs": {key: run["facts"] | {"gpu": run["gpu"]["summary"]} for key, run in runs.items()}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    gpu_columns = list(next(iter(runs.values()))["gpu"]["summary"])
    (output / "gpu_summary.csv").write_text("run," + ",".join(gpu_columns) + "\n" + "".join(
        f"{key}," + ",".join(str(run["gpu"]["summary"][c]) for c in gpu_columns) + "\n"
        for key, run in runs.items()))
    return runs, table, summary


def plot_legend(kind=True):
    items = "".join(f'<span class="{m}">{escape(MODALITY_NAMES[m])}</span>' for m in MODALITIES)
    pandora_label = "Pandora PF (CLD, CLIC, ILD)"
    if kind == "gpu":
        return (f'<div class="plot-key">{items}<span class="raw">thin with markers: hourly peak VRAM, any phase</span>'
                '</div>')
    if kind == "event":
        marks = "".join(f'<span class="{m}">{escape(MODALITY_NAMES[m])}</span>' for m in MODALITIES)
        return (f'<div class="plot-key markers">{marks}<span class="tri">one particle: its three model vectors</span>'
                '<span class="cloud">all particles of the other events</span></div>')
    if kind == "repr":
        return ('<div class="plot-key">'
                '<span class="enc">Encoder: backbone output, mean over the particle\'s elements</span>'
                '<span class="dec">Decoder: matched set slot</span>'
                '<span class="beyond">CKA beyond truth kinematics</span></div>')
    if kind == "markers":
        extra = f'<span class="pfbar">{pandora_label}</span>'
    else:
        pf = f'<span class="pf">{pandora_label}</span>' if kind != "nopf" else ""
        extra = pf + '<span class="raw">faint: raw, bold: EMA 3k</span>'
    return f'<div class="plot-key{" markers" if kind == "markers" else ""}">{items}{extra}</div>'


def slide(title, body=None, note="", *, key=False, cover=False):
    heading = "h1" if cover else "h2"
    parts = [f'<section class="slide{" cover" if cover else ""}"><{heading}>{escape(title)}</{heading}>']
    if key:
        parts.append(plot_legend(key))
    if body is not None:
        parts.append(body)
    if note:
        parts.append(f'<p class="{"subtitle" if cover else "note"}">{escape(note)}</p>')
    parts.append("</section>")
    return "".join(parts)


def fmt(value, std=None, digits=3):
    text = f"{value:.{digits}f}"
    return text if std is None else f"{text}<small> ± {std:.{digits}f}</small>"


def endpoint_html(table, metrics):
    labels = {"loss": "Val. loss", "f1": "Particle F1", "jet_f1": "Jet F1 (resp. cut)"}
    head = "".join(f"<th>{escape(labels.get(m, METRICS[m][1]))}{' ↑' if METRICS[m][2] else ' ↓'}</th>"
                   for m in metrics)
    body = []
    for row in table:
        better = []
        for metric in metrics:
            peers = [r[metric] for r in table if r["detector"] == row["detector"]]  # ML runs only
            best = max(peers) if METRICS[metric][2] else min(peers)
            digits = 2 if metric in ("met", "count_mae") else 3
            cell = fmt(row[metric], None, digits)
            better.append(f'<td class="best">{cell}</td>' if row[metric] == best else f"<td>{cell}</td>")
        has_pf = row["detector"] in PANDORA_DETECTORS
        first = (f'<td rowspan="{len(MODALITIES) + has_pf}" class="det">{DETECTOR_NAMES[row["detector"]]}</td>'
                 if row["modality"] == MODALITIES[0] else "")
        body.append(f'<tr class="{row["modality"]}">{first}<td class="mod">'
                    f'{escape(MODALITY_NAMES[row["modality"]])}</td>{"".join(better)}</tr>')
        if has_pf and row["modality"] == MODALITIES[-1]:
            cells = "".join(
                f"<td>{fmt(row['pf_' + m], None, 2 if m in ('met', 'count_mae') else 3)}</td>"
                if np.isfinite(row["pf_" + m]) else "<td>—</td>" for m in metrics)
            body.append(f'<tr class="pf"><td class="mod">Pandora PF, all targets</td>{cells}</tr>')
    return (f'<table class="data compact"><thead><tr><th></th><th>Inputs</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


def runs_html(runs):
    body = []
    for detector in DETECTORS:
        for modality in MODALITIES:
            f = runs[f"{detector}_{modality}"]["facts"]
            first = f'<td rowspan="3" class="det">{DETECTOR_NAMES[detector]}</td>' if modality == MODALITIES[0] else ""
            body.append(
                f'<tr class="{modality}">{first}<td class="mod">{escape(MODALITY_NAMES[modality])}</td>'
                f'<td><code>{escape(", ".join(f["full_elements"]))}</code></td>'
                f'<td>{f["gpus"]}</td><td>{f["global_batch_size"]}</td><td>{f["events_seen"] / 1e6:.1f} M</td>'
                f'<td>{f["step_p50_s"]:.2f}</td><td>{f["wall_hours"]:.1f}</td><td>{f["gpu_hours"]:.0f}</td></tr>')
    return ('<table class="data runs"><thead><tr><th></th><th>Inputs</th><th><code>full_elements</code></th>'
            '<th>GCDs</th><th>Batch</th><th>Events seen</th><th>Step p50 [s]</th><th>Wall [h]</th>'
            f'<th>GCD-h</th></tr></thead><tbody>{"".join(body)}</tbody></table>')


def targets_html(runs):
    body = []
    for detector in DETECTORS:
        for modality in MODALITIES:
            run = runs[f"{detector}_{modality}"]
            valid = run["history"][100000]
            test_mean = run.get("split1_target_mean")
            test_cell = f"{test_mean:.1f}" if test_mean is not None else "—"
            first = f'<td rowspan="3" class="det">{DETECTOR_NAMES[detector]}</td>' if modality == MODALITIES[0] else ""
            body.append(
                f'<tr class="{modality}">{first}<td class="mod">{escape(MODALITY_NAMES[modality])}</td>'
                f'<td>{valid[P + "count/target_mean"]:.1f}</td><td>{valid[P + "event_samples"]:.0f}</td>'
                f'<td>{test_cell}</td></tr>')
    return ('<table class="data runs"><thead><tr><th></th><th>Inputs</th><th>Targets / event (validation)</th>'
            '<th>Validation events</th><th>Targets / event (split-1 test)</th>'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table>')
