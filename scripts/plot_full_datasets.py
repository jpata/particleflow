#!/usr/bin/env python3
"""Figures for the general (``*_full``) datasets: one event in its four element kinds, and elements per event.

Example:
    PYTHONPATH=. python3 scripts/plot_full_datasets.py \
        --dataset cld=/path/to/cld/tfds --dataset colliderml=/path/to/colliderml/tfds \
        --output-dir local_test_data/full_dataset_figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow_datasets as tfds  # noqa: E402

from mlpf.heptfds.full_utils.utils import CLASS_LABELS, LABEL_FEATURES, x_features  # noqa: E402

# name -> (title, ttbar dataset, solenoid field in T used to draw the track arcs)
DETECTORS = {
    "cld": ("CLD", "cld_edm_ttbar_full", 2.0),
    "clic": ("CLICdet", "clic_edm_ttbar_full", 4.0),
    "ild": ("ILD@FCC-ee", "ild_edm_ttbar_full", 2.0),
    "idea": ("IDEA", "idea_edm_ttbar_full", 2.0),
    "maia": ("MAIA", "maia_edm_ttbar_full", 5.0),
    "colliderml": ("ColliderML", "colliderml_ttbar_full", 3.0),
}
KINDS = {"track": "Tracks", "cluster": "Clusters", "hit_tracker": "Tracker hits", "hit_calo": "Calorimeter hits"}
CLASS_NAMES = {211: "Charged hadron", 130: "Neutral hadron", 22: "Photon", 11: "Electron", 13: "Muon"}
# Categorical slots in fixed order; grey marks elements without a target particle.
CLASS_COLORS = {211: "#257de0", 130: "#f47230", 22: "#00b894", 11: "#f2a600", 13: "#ee7fac"}
KIND_COLORS = {"track": "#257de0", "cluster": "#f47230", "hit_tracker": "#00b894", "hit_calo": "#f2a600"}
UNLABELLED = "#b5b5b5"
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.titlesize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def element_colors(labels, targets):
    """Colour of each element: the class of its owning target particle, grey when it has none."""
    owner = labels[:, LABEL_FEATURES.index("particle_number")].astype(int)
    classes = np.array(CLASS_LABELS)[targets[:, 0].astype(int)] if len(targets) else np.zeros(0, dtype=int)
    colors = np.full(len(owner), UNLABELLED, dtype=object)
    for row in np.flatnonzero(owner > 0):
        colors[row] = CLASS_COLORS.get(int(classes[owner[row] - 1]), UNLABELLED)
    return colors


def track_arcs(tracks, names, field, radius):
    """Transverse-plane arcs from the origin out to ``radius`` (mm) for each track."""
    pt = tracks[:, names.index("pt")]
    phi = np.arctan2(tracks[:, names.index("sin_phi")], tracks[:, names.index("cos_phi")])
    # Positive omega bends clockwise in the transverse plane for every detector here.
    sign = -np.sign(tracks[:, names.index("omega")])
    arcs = []
    for pt_i, phi_i, sign_i in zip(pt, phi, sign):
        bend = 1000.0 * pt_i / (0.3 * field)  # mm
        if not np.isfinite(bend) or bend <= 0:
            arcs.append(None)
            continue
        # A circle through the origin leaves the tracker when the chord equals the tracker radius.
        turn = 2 * np.arcsin(min(1.0, radius / (2 * bend)))
        angle = np.linspace(0, turn, 40) * (sign_i if sign_i != 0 else 1)
        cx, cy = -bend * np.sin(phi_i) * np.sign(angle[-1] or 1), bend * np.cos(phi_i) * np.sign(angle[-1] or 1)
        start = np.arctan2(-cy, -cx)
        arcs.append((cx + bend * np.cos(start + angle), cy + bend * np.sin(start + angle)))
    return arcs


def plot_event(detector, event, path):
    title, dataset, field = DETECTORS[detector]
    features = x_features(detector)
    targets = np.asarray(event["ytarget_particles"])
    tracker = np.asarray(event["X_hit_tracker"])
    names = features["hit_tracker"]
    tracker_radius = np.percentile(np.hypot(tracker[:, names.index("position.x")], tracker[:, names.index("position.y")]), 99)
    extent = 0.0
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.3), sharex=True, sharey=True)
    for ax, (kind, label) in zip(axes, KINDS.items()):
        x = np.asarray(event[f"X_{kind}"])
        colors = element_colors(np.asarray(event[f"ylabel_{kind}"]), targets)
        names = features[kind]
        if kind == "track":
            for arc, color in zip(track_arcs(x, names, field, tracker_radius), colors):
                if arc is not None:
                    ax.plot(*arc, color=color, linewidth=0.9, alpha=0.9)
        else:
            px, py = x[:, names.index("position.x")], x[:, names.index("position.y")]
            extent = max(extent, np.percentile(np.hypot(px, py), 99.5) if len(px) else 0.0)
            if kind == "hit_tracker":
                size = 1.5
            else:
                energy = np.clip(x[:, names.index("energy")], 0, None)
                size = (40 if kind == "cluster" else 6) * np.sqrt(energy / max(energy.max(), 1e-9)) + (4 if kind == "cluster" else 0.3)
            order = np.argsort(colors != UNLABELLED, kind="stable")  # labelled elements on top
            ax.scatter(px[order], py[order], s=np.broadcast_to(size, len(px))[order], c=list(colors[order]), linewidths=0, alpha=0.85)
        ax.set_title(f"{label}: {len(x):,}", loc="left")
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_color(GRID)
    axes[0].set_ylabel("y (mm)")
    extent *= 1.05
    axes[0].set_xlim(-extent, extent)
    axes[0].set_ylim(-extent, extent)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=color, label=CLASS_NAMES[pdg]) for pdg, color in CLASS_COLORS.items()]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=UNLABELLED, label="No target particle"))
    fig.legend(
        handles=handles, loc="lower center", ncol=len(handles), frameon=False, title="Class of the owning target particle", bbox_to_anchor=(0.5, 0.0)
    )
    fig.suptitle(f"{title}: one ttbar event ({dataset}), {len(targets)} target particles, transverse plane", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def element_counts(source, num_events):
    counts = {kind: [] for kind in (*KINDS, "target")}
    for index in range(min(num_events, len(source))):
        event = source[index]
        for kind in KINDS:
            counts[kind].append(len(event[f"X_{kind}"]))
        counts["target"].append(len(event["ytarget_particles"]))
    return {kind: [float(v) for v in np.percentile(values, [10, 50, 90])] for kind, values in counts.items()}


def plot_counts(stats, path):
    detectors = list(stats)
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(detectors) + 1.6))
    offsets = np.linspace(-0.27, 0.27, len(KINDS))
    for offset, (kind, label) in zip(offsets, KINDS.items()):
        for row, detector in enumerate(detectors):
            low, median, high = stats[detector][kind]
            ax.plot([max(low, 0.5), max(high, 0.5)], [row + offset] * 2, color=KIND_COLORS[kind], linewidth=2, solid_capstyle="round")
            ax.plot(max(median, 0.5), row + offset, "o", color=KIND_COLORS[kind], markersize=7, markeredgecolor="white", markeredgewidth=1)
            ax.annotate(f"{median:,.0f}", (max(high, 0.5), row + offset), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
        ax.plot([], [], "o-", color=KIND_COLORS[kind], linewidth=2, markersize=7, label=label)
    ax.set_xscale("log")
    ax.set_yticks(range(len(detectors)), [DETECTORS[d][0] for d in detectors])
    ax.invert_yaxis()
    ax.set_xlabel("Elements per ttbar event (median, with the 10–90% range)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset", action="append", required=True, metavar="DETECTOR=TFDS_DIR", help=f"one of {', '.join(DETECTORS)}; repeat per detector"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", default="1")
    parser.add_argument("--event", type=int, default=0, help="index of the displayed test event")
    parser.add_argument("--num-events", type=int, default=200, help="events used for the element counts")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for item in args.dataset:
        detector, _, data_dir = item.partition("=")
        if detector not in DETECTORS or not data_dir:
            parser.error(f"--dataset must be DETECTOR=TFDS_DIR with a detector from {sorted(DETECTORS)}")
        source = tfds.builder(f"{DETECTORS[detector][1]}/{args.config}", data_dir=data_dir).as_data_source(split="test")
        plot_event(detector, source[args.event], args.output_dir / f"{detector}_ttbar_event.png")
        stats[detector] = element_counts(source, args.num_events)
        print(detector, {kind: values[1] for kind, values in stats[detector].items()}, flush=True)
    plot_counts(stats, args.output_dir / "elements_per_event.png")
    (args.output_dir / "elements_per_event.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
