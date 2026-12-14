#!/usr/bin/env python3
"""Rebuild the December 7 Flatiron grids from a shared-truth replay manifest list.

The particle and jet grids retain the layout of the recovered scratch renderers
render_flatiron_validation_20261207.py and render_flatiron_jet_grids_with_pandora.py.
The old loss is included as view-specific context. No response histogram or Pandora
overlay is inferred from shared-truth summary statistics.
"""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

STEPS = tuple(range(10_000, 100_001, 10_000))
DETECTORS = {"cld": "CLD", "clic": "CLIC", "idea": "IDEA", "ild": "ILD", "colliderml": "ColliderML"}
MODALITIES = {"hits": "Raw hits", "track_calohit": "Tracks + calo hits", "track_cluster": "Tracks + clusters"}
PROCESSES = {"ttbar": "Top pair", "ww": "Fully hadronic WW", "qq": "Quark pair"}
SAMPLE_SUFFIX = {"ttbar": "_ttbar_full", "ww": "_ww_fullhad_full", "qq": "_qq_full"}
COLORS = {"HEPTv2": "#006789", "FlashAttention": "#b34a1b"}
STYLES = {"HEPTv2": "-", "FlashAttention": (0, (3.6, 1.6))}
MARKERS = {"HEPTv2": "o", "FlashAttention": "s"}
INK, SOFT, MUTED, GRID = "#142b39", "#46616c", "#607783", "#dce6eb"
PARTICLE_PREFIX = "metrics/shared_truth/particle/"
JET_PREFIX = "validation/shared_truth/sample/{sample}/jet/"

PARTICLE_FIELDS = {
    "matching_f1": "matching/f1",
    "matching_efficiency": "matching/efficiency",
    "matching_purity": "matching/purity",
    "particle_id_accuracy": "matched/pid_accuracy",
    "duplicate_fraction": "matching/duplicate_fraction",
    "event_energy_relative_abs_error": "event/energy_relative_abs_error",
    "event_scalar_pt_relative_abs_error": "event/scalar_pt_relative_abs_error",
    "met_abs_error": "event/met_abs_error",
    "particle_validation_events": "event_samples",
}
VALIDATION_PAGES = (
    ("unweighted_loss", "Unweighted validation loss", "Original modality-specific training targets · lower is better", "loss"),
    ("matching_f1", "Particle matching F1", "Harmonic mean of matching efficiency and purity · higher is better", "percent"),
    (
        "matching_efficiency",
        "Particle matching efficiency",
        "Fraction of shared-truth particles with an accepted match · higher is better",
        "percent",
    ),
    ("matching_purity", "Particle matching purity", "Fraction of predicted particles with an accepted match · higher is better", "percent"),
    ("particle_id_accuracy", "Matched-particle ID accuracy", "Class accuracy among accepted particle matches · higher is better", "percent"),
    (
        "duplicate_fraction",
        "Duplicate prediction fraction",
        "Prediction fraction within the matching cuts beyond the accepted matches · lower is better",
        "percent",
    ),
    (
        "event_energy_relative_abs_error",
        "Event energy error",
        "Mean absolute relative error on total visible-particle energy · lower is better",
        "relative",
    ),
    (
        "event_scalar_pt_relative_abs_error",
        "Event scalar pT error",
        "Mean absolute relative error on the scalar sum of visible-particle pT · lower is better",
        "relative",
    ),
    ("met_abs_error", "Event MET error", "Mean absolute difference in reconstructed and truth MET magnitudes · lower is better", "gev"),
)
JET_PAGES = (
    ("angular_f1", "Jet angular matching F1", "One-to-one matches with ΔR < 0.1 · higher is better", "percent"),
    ("response_qualified_f1", "Response-qualified jet F1", "One-to-one matches with ΔR < 0.1 and |response − 1| < 0.5 · higher is better", "percent"),
    ("med", "Median jet pT response", "Median predicted-to-shared-truth jet pT ratio for angular matches · ideal response is 1", "ratio"),
    ("iqr", "Jet pT response IQR", "75th minus 25th percentile of the response for angular matches · lower is narrower", "ratio"),
    ("summary", "Final jet pT response", "100k checkpoints · median on the x-axis, IQR on the y-axis · angular matches only", "summary"),
)


def process_for_sample(sample):
    return next(name for name, suffix in SAMPLE_SUFFIX.items() if sample.endswith(suffix))


def read_json(path):
    return json.loads(path.read_text())


def identity(manifest):
    variant = manifest["job"]["variant_name"]
    detector, tail = variant.split("_", 1)
    is_attention = tail.endswith("_attention")
    modality = tail.removesuffix("_attention")
    return detector, modality, "FlashAttention" if is_attention else "HEPTv2"


def verify_constant(records, key, value):
    if records.setdefault(key, value) != value:
        raise ValueError(f"Common selection/support differs at {key}")


def read_curves(manifest_list):
    """Read the exact checkpoint grid and validate common truth across views."""
    validation, jets = defaultdict(list), defaultdict(list)
    selection, jet_support = {}, {}
    for entry in manifest_list.read_text().splitlines():
        path = Path(entry)
        run = path.parent
        manifest = read_json(path)
        detector, modality, backbone = key = identity(manifest)
        if key in validation:
            raise ValueError(f"Duplicate run for {key}")
        config = manifest["resolved_config"]
        if config["num_steps"] != STEPS[-1]:
            raise ValueError(f"Unexpected final step for {run}")
        samples = config["enabled_test_datasets"]
        for step in STEPS:
            header = {"detector": detector, "inputs": modality, "backbone": backbone, "run": run.name, "step": step}
            shared = read_json(run / "history_shared_truth_10k" / f"step_{step}.json")
            replay = shared["checkpoint_reevaluation"]
            if replay["checkpoint"] != f"checkpoint-{step}.pth":
                raise ValueError(f"Unexpected checkpoint provenance in {run} at {step}")
            normal_test = sorted((sample, info["version"], tuple(info["splits"])) for sample, info in replay["test_selection"].items())
            valid_support = shared["valid"][PARTICLE_PREFIX + "event_samples"]
            if valid_support <= 0 or valid_support != sum(item["events"] for item in replay["validation_selection"]):
                raise ValueError(f"Unexpected validation event count in {run} at {step}")
            verify_constant(selection, detector, (replay["validation_selection"], normal_test, replay["ntest"], valid_support))
            old_path = run / "history" / f"step_{step}.json"
            original_loss = read_json(old_path).get("valid", {}).get("Total_unweighted") if old_path.is_file() else None
            validation[key].append(
                {
                    **header,
                    "unweighted_loss": original_loss,
                    **{field: shared["valid"].get(PARTICLE_PREFIX + suffix) for field, suffix in PARTICLE_FIELDS.items()},
                }
            )
            for sample in samples:
                prefix = JET_PREFIX.format(sample=sample)
                metrics = {k[len(prefix) :]: v for k, v in shared.items() if k.startswith(prefix)}
                if metrics["event_samples"] <= 0 or metrics["num_reference_jets"] <= 0 or metrics["response_rel_pt_cut"] != 0.5:
                    raise ValueError(f"Unexpected jet support or response cut for {sample} in {run} at {step}")
                verify_constant(jet_support, (detector, sample), (metrics["event_samples"], metrics["num_reference_jets"]))
                jets[process_for_sample(sample), *key].append({**header, "sample": sample, **metrics})
    expected = {(d, m, b) for d in DETECTORS for m in MODALITIES for b in COLORS}
    if set(validation) != expected:
        raise ValueError(f"Unexpected validation coverage: {set(validation) ^ expected}")
    expected_jets = {(p, *key) for key in expected for p in PROCESSES if p == "ttbar" or key[0] != "colliderml"}
    if set(jets) != expected_jets or any(tuple(r["step"] for r in rows) != STEPS for rows in jets.values()):
        raise ValueError("Unexpected jet campaign or checkpoint coverage")
    return validation, jets


def export_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def canvas(dets, section, page, total, title, subtitle):
    fig, axes = plt.subplots(len(dets), 3, figsize=(13.4, 12), sharex="row", sharey="row")
    fig.subplots_adjust(left=0.151, right=0.967, top=0.849, bottom=0.108, hspace=0.37, wspace=0.09)
    fig.text(0.043, 0.967, f"PARTICLE FLOW   /   {section}", fontsize=10, fontweight="bold", color=SOFT)
    fig.text(0.963, 0.967, f"{page:02d} / {total:02d}", fontsize=10, color=SOFT, ha="right")
    fig.text(0.043, 0.922, title, fontsize=29, fontweight="bold", color=INK)
    fig.text(0.044, 0.891, subtitle, fontsize=10.5, color=SOFT)
    handles = [Line2D([], [], color=c, linestyle=STYLES[b], marker=MARKERS[b], markersize=4, lw=1.7, label=b) for b, c in COLORS.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.938), frameon=False, ncol=2, labelcolor=INK)
    for i, detector in enumerate(dets):
        for j, modality in enumerate(MODALITIES):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(MODALITIES[modality], fontsize=12.5, fontweight="bold", color=INK, pad=10)
            if j == 0:
                pos = ax.get_position()
                fig.text(0.038, (pos.y0 + pos.y1) / 2, DETECTORS[detector], color=INK, fontsize=11, fontweight="bold", va="center")
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.tick_params(axis="y", length=0, pad=5, labelleft=j == 0)
            ax.tick_params(axis="x", length=0, pad=4, labelbottom=i == len(dets) - 1)
            ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
    return fig, axes


def row_limits(values, minimum_margin, clip_percent=False):
    finite = [x for x in values if math.isfinite(x)]
    if not finite:
        raise ValueError("An entire detector row has no finite data")
    lo, hi = min(finite), max(finite)
    margin = max((hi - lo) * 0.065, minimum_margin)
    return max(0, lo - margin), min(100, hi + margin) if clip_percent else hi + margin


def draw_curves(axes, dets, series, key_prefix, metric, unit):
    percent = unit in {"percent", "relative"}
    scale = 100 if percent else 1
    for i, detector in enumerate(dets):
        values = [1.0] if metric == "med" else []
        for j, modality in enumerate(MODALITIES):
            ax = axes[i, j]
            if metric == "med":
                ax.axhline(1, lw=1, color="#8296a0", ls=(0, (2, 3)))
            for backbone, color in COLORS.items():
                rows = series[key_prefix + (detector, modality, backbone)]
                y = [
                    (
                        float(row[metric]) * scale
                        if row[metric] is not None and (metric not in {"med", "iqr"} or row["num_angular_matches"] > 0)
                        else math.nan
                    )
                    for row in rows
                ]
                values.extend(y)
                ax.plot(
                    [row["step"] / 1000 for row in rows],
                    y,
                    color=color,
                    ls=STYLES[backbone],
                    lw=1.55,
                    marker=MARKERS[backbone],
                    ms=3.2,
                )
            ax.set_xlim(0, 102)
            ax.xaxis.set_major_locator(MultipleLocator(25))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}k" if x else "0"))
        axes[i, 0].set_ylim(*row_limits(values, 0.6 if percent else 0.012, clip_percent=unit == "percent"))
        if percent:
            axes[i, 0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))


def draw_final_summary(axes, dets, jets, process):
    for i, detector in enumerate(dets):
        medians, widths = [1.0], []
        for j, modality in enumerate(MODALITIES):
            ax = axes[i, j]
            ax.axvline(1, lw=1, color="#8296a0", ls=(0, (2, 3)))
            counts = []
            for backbone, color in COLORS.items():
                row = jets[process, detector, modality, backbone][-1]
                if row["num_angular_matches"] == 0:
                    continue
                medians.append(row["med"])
                widths.append(row["iqr"])
                ax.plot(row["med"], row["iqr"], color=color, marker=MARKERS[backbone], ms=7, ls="none")
                counts.append(f"{'HEPT' if backbone == 'HEPTv2' else 'Flash'} n={row['num_angular_matches']:,}")
            ax.text(
                0.97,
                0.97,
                "  ·  ".join(counts),
                fontsize=7.2,
                transform=ax.transAxes,
                ha="right",
                va="top",
                color=SOFT,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.95, "pad": 1.4},
            )
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            # Display each row's independently set x scale on every panel.
            ax.tick_params(axis="x", labelbottom=True)
        axes[i, 0].set_xlim(*row_limits(medians, 0.018))
        axes[i, 0].set_ylim(0, max(widths) * 1.18 if widths and max(widths) > 0 else 0.1)


def footers(fig, xlabel, note, origin):
    fig.text(0.55, 0.072, xlabel, fontsize=10.5, fontweight="bold", color=INK, ha="center")
    fig.text(0.043, 0.043, note, fontsize=8.2, color=SOFT)
    fig.text(0.043, 0.023, origin, fontsize=8.2, color=MUTED)


def render(validation, jets, out, job):
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.edgecolor": GRID,
            "axes.axisbelow": True,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    origin = f"Flatiron shared-truth replay · Slurm {job}  |  Equal optimizer steps do not imply equal training-event exposure"
    with PdfPages(out / "validation-and-jet-grids.pdf", metadata={"Title": "Flatiron shared-truth particle and jet evaluation"}) as combined:
        with PdfPages(out / "validation-grids.pdf", metadata={"Title": "Flatiron shared-truth particle validation"}) as pdf:
            dets = tuple(DETECTORS)
            for i, (metric, title, subtitle, unit) in enumerate(VALIDATION_PAGES, 1):
                section = "ORIGINAL VALIDATION HISTORY" if metric == "unweighted_loss" else "SHARED-TRUTH PARTICLE VALIDATION"
                fig, axes = canvas(dets, section, i, len(VALIDATION_PAGES), title, subtitle)
                draw_curves(axes, dets, validation, (), metric, unit)
                note = (
                    "Original logged loss at the replay steps, provided for context. This is not a common-truth loss."
                    if metric == "unweighted_loss"
                    else "Common visible-particle truth. Same validation event selection within each detector, with shared y scales per row."
                )
                if unit == "gev":
                    fig.text(0.964, 0.891, "GeV", ha="right", fontsize=10.5, color=SOFT)
                footers(fig, "Optimizer steps", note, origin)
                pdf.savefig(fig)
                combined.savefig(fig)
                if metric in {"unweighted_loss", "matching_f1"}:
                    fig.savefig(out / f"{metric.replace('_', '-')}-grid.png", dpi=145)
                plt.close(fig)
        with PdfPages(out / "jet-grids.pdf", metadata={"Title": "Flatiron shared-truth jet evaluation"}) as pdf:
            for proc_index, (process, process_name) in enumerate(PROCESSES.items()):
                dets = tuple(d for d in DETECTORS if process == "ttbar" or d != "colliderml")
                for i, (metric, title, subtitle, unit) in enumerate(JET_PAGES, 1):
                    section = f"SHARED-TRUTH JET EVALUATION   /   {process_name.upper()}"
                    fig, axes = canvas(dets, section, proc_index * len(JET_PAGES) + i, len(PROCESSES) * len(JET_PAGES), title, subtitle)
                    if unit == "summary":
                        draw_final_summary(axes, dets, jets, process)
                        xlabel = "Median jet pT response (predicted / shared truth)"
                        note = "Axes are shared within each detector row. Replay files contain medians and IQRs, not per-jet response histograms."
                    else:
                        draw_curves(axes, dets, jets, (process,), metric, unit)
                        xlabel = "Optimizer steps"
                        note = "Every 10k steps against common visible-particle jets. No Pandora baseline was rescored against this truth."
                    footers(fig, xlabel, note, origin)
                    pdf.savefig(fig)
                    combined.savefig(fig)
                    if process == "ttbar" and metric in {"response_qualified_f1", "summary"}:
                        stem = "final-jet-response-ttbar" if metric == "summary" else "jet-response-qualified-f1-ttbar"
                        fig.savefig(out / f"{stem}.png", dpi=145)
                    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_list", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--job", default="7648007", help="Replay job ID for the figure footers")
    args = parser.parse_args()
    validation, jets = read_curves(args.manifest_list)
    args.output.mkdir(parents=True, exist_ok=True)
    validation_rows = [r for key in sorted(validation) for r in validation[key]]
    jet_rows = [r for key in sorted(jets) for r in jets[key]]
    export_csv(args.output / "validation-curves.csv", validation_rows)
    export_csv(args.output / "jet-metric-curves.csv", jet_rows)
    render(validation, jets, args.output, args.job)
    print(f"Rendered {len(validation_rows)} validation rows and {len(jet_rows)} jet rows into {args.output}")


if __name__ == "__main__":
    main()
