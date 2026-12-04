#!/usr/bin/env python3
"""Plot validation history for the IDEA 0.2.1 versus 0.3.0 experiment."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/idea_021_vs_030_expert"
OUTPUT = ROOT / "plots/idea_021_vs_030_expert/comparison.png"
VERSIONS = {"0.2.1": "v021_*", "0.3.0": "v030_*"}
COLORS = {"0.2.1": "#0072B2", "0.3.0": "#D55E00"}
PANELS = (
    ("Validation total loss", "valid", "Total", None),
    ("Validation pT loss", "valid", "Regression_pt", None),
    ("Validation η loss", "valid", "Regression_eta", None),
    ("Validation energy loss", "valid", "Regression_energy", None),
    ("Particle matching F1", "valid", "metrics/particle/matching/f1", None),
    ("Matched particle mean ΔR", "valid", "metrics/particle/matched/delta_r_mean", None),
    ("Event energy response", "valid", "metrics/particle/event/energy_response_mean", 1.0),
    ("Event MET absolute error", "valid", "metrics/particle/event/met_abs_error", None),
)
JET_KEY = "step/idea_edm_{}_pf/jet_ratio/jet_ratio_target_to_pred_pt/med"
JET_SAMPLES = {"qq": "-", "ttbar": "--", "ww_fullhad": ":"}


def load_history(version):
    runs = list(EXPERIMENT.glob(VERSIONS[version]))
    if len(runs) != 1:
        raise ValueError(f"Expected one run for {version}, found {len(runs)}")
    history = []
    for path in runs[0].glob("history/step_*.json"):
        step = int(re.fullmatch(r"step_(\d+)\.json", path.name).group(1))
        history.append((step, json.loads(path.read_text())))
    if not history:
        raise ValueError(f"No validation history for {version}")
    return sorted(history)


def main():
    histories = {version: load_history(version) for version in VERSIONS}
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)

    for ax, (title, section, key, ideal) in zip(axes.flat, PANELS):
        for version, history in histories.items():
            ax.plot(
                [step / 1000 for step, _ in history],
                [record[section][key] for _, record in history],
                color=COLORS[version],
                marker="o",
                markersize=2.5,
                linewidth=1.8,
                label=version,
            )
        if ideal is not None:
            ax.axhline(ideal, color="0.45", linestyle=":", linewidth=1)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25)

    ax = axes.flat[-1]
    for version, history in histories.items():
        for sample, linestyle in JET_SAMPLES.items():
            ax.plot(
                [step / 1000 for step, _ in history],
                [record[JET_KEY.format(sample)] for _, record in history],
                color=COLORS[version],
                linestyle=linestyle,
                linewidth=1.8,
                label=f"{version} {sample}",
            )
    ax.axhline(1, color="0.45", linestyle=":", linewidth=1)
    ax.set_title("Jet pT response median (target / prediction)", fontsize=11)
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="lower right")
    ax.grid(alpha=0.25)

    for ax in axes[-1]:
        ax.set_xlabel("Training step (×1,000)")
    axes[0, 0].legend(title="IDEA TFDS", frameon=False)
    fig.suptitle("IDEA 0.2.1 vs 0.3.0 · seed 12345 · validation", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=160)
    print(OUTPUT)


if __name__ == "__main__":
    main()
