"""Render ParticleFlow validation history and publish Kubeflow scalar metadata."""

import argparse
import base64
import html
import io
import json
import math
from pathlib import Path

SAMPLES = {
    "ttbar": "cld_edm_ttbar_pf",
    "WW → hadrons": "cld_edm_ww_fullhad_pf",
    "qq": "cld_edm_qq_pf",
}
PARTICLE = "metrics/particle/matching/"
JET = "jet_ratio/jet_ratio_target_to_pred_pt"
QUALITY = ("efficiency", "purity", "f1")
JET_METRICS = (
    ("pt_ratio_median", "med"),
    ("pt_ratio_iqr", "iqr"),
    ("angular_matches", "num_angular_matches"),
    ("response_qualified_f1", "response_qualified_f1"),
)


def finite_value(value):
    return value if type(value) in (int, float) and math.isfinite(value) else math.nan


def jet_key(sample, name):
    return f"step/{sample}/{JET}/{name}"


def jet_value(row, sample, name):
    # The upstream response helper returns zero median and IQR for an empty match sample.
    if name in ("med", "iqr") and row.get(jet_key(sample, "num_angular_matches")) == 0:
        return None
    return row.get(jet_key(sample, name))


def read_history(history_dir):
    paths = {
        int(p.stem[5:]): p
        for p in history_dir.glob("step_*.json")
        if p.stem[5:].isdigit()
    }
    if not paths:
        raise ValueError(f"No validation history under {history_dir}")
    return [
        (step, json.loads(path.read_text())) for step, path in sorted(paths.items())
    ]


def latest_metrics(history):
    step, row = history[-1]
    valid = row["valid"]
    metrics = {
        "validation_step": step,
        "validation_loss": valid["Total"],
        "training_loss": row["train"]["Total"],
        "validation_particle_events": valid.get("metrics/particle/event_samples"),
        "validation_matched_pid_accuracy": valid.get(
            "metrics/particle/matched/pid_accuracy"
        ),
        **{f"validation_particle_{k}": valid.get(PARTICLE + k) for k in QUALITY},
    }
    for sample in SAMPLES.values():
        name = sample.removeprefix("cld_edm_").removesuffix("_pf")
        for label, key in JET_METRICS:
            metrics[f"test_{name}_jet_{label}"] = jet_value(row, sample, key)
    return {k: v for k, v in metrics.items() if math.isfinite(finite_value(v))}


def build_figure(history, max_step=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(10.5, 6.4), layout="constrained", facecolor="#ffffff")
    FigureCanvasAgg(fig)
    steps = [step for step, _ in history]
    max_step = steps[-1] if max_step is None else max_step
    if max_step < max(steps[-1], 1):
        raise ValueError("The x-axis end must include every validation step")
    axes = fig.subplots(2, 2, sharex=True).ravel()
    ax_loss, ax_particle, ax_response, ax_jet_f1 = axes
    ticks = sorted({0, max_step, *steps})
    if len(ticks) <= 7:
        ax_loss.set_xticks(ticks)
    else:
        ax_loss.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax_loss.set_xlim(0, max_step)

    def chart(ax, title, ylabel, series, legend="best"):
        axes_color = "#233348"
        for (label, getter), color, marker in zip(
            series, ("#2458a6", "#a64b13", "#197054"), ("o", "s", "^")
        ):
            values = [finite_value(getter(row)) for _, row in history]
            if any(math.isfinite(v) for v in values):
                ax.plot(
                    steps,
                    values,
                    label=label,
                    color=color,
                    marker=marker,
                    linewidth=1.8,
                    clip_on=False,
                )
        ax.set_title(title, loc="left", fontweight="bold", color=axes_color)
        ax.set(xlabel="Optimizer step", ylabel=ylabel)
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(axis="y", color="#dce4ec")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        if ax.lines:
            ax.legend(loc=legend, frameon=False, fontsize=9)
        else:
            ax.text(
                0.5,
                0.5,
                "No finite values recorded",
                transform=ax.transAxes,
                ha="center",
                color=axes_color,
            )

    chart(
        ax_loss,
        "Total loss",
        "Loss",
        [
            (label, lambda row, key=key: row.get(key, {}).get("Total"))
            for label, key in (("Training", "train"), ("Validation", "valid"))
        ],
    )
    chart(
        ax_particle,
        "Particle matching on validation events",
        "Fraction",
        [
            (name, lambda row, k=k: row["valid"].get(PARTICLE + k))
            for name, k in zip(("Efficiency", "Purity", "F1"), QUALITY)
        ],
        legend="lower right",
    )
    chart(
        ax_response,
        "Matched jet response on test events",
        "Median predicted / target jet $p_T$",
        [
            (name, lambda row, sample=sample: jet_value(row, sample, "med"))
            for name, sample in SAMPLES.items()
        ],
    )
    ax_response.axhline(1, color="#627181", linewidth=1, linestyle="--")
    chart(
        ax_jet_f1,
        "Response-qualified jet F1 on test events",
        "F1",
        [
            (
                name,
                lambda row, sample=sample: row.get(
                    jet_key(sample, "response_qualified_f1")
                ),
            )
            for name, sample in SAMPLES.items()
        ],
    )
    for ax in (ax_particle, ax_jet_f1):
        ax.set_ylim(0, 1)
    return fig


def render_charts(history, max_step=None):
    from matplotlib import rc_context, rcParamsDefault

    # Inference's standalone physics plots change the global matplotlib style.
    with rc_context(rc=rcParamsDefault), io.BytesIO() as buffer:
        fig = build_figure(history, max_step)
        fig.savefig(buffer, format="png", dpi=145)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def write_report(history_dir, html_path, metrics_path, *, max_step=None):
    history = read_history(history_dir)
    metrics = latest_metrics(history)
    charts = render_charts(history, max_step)
    jet_steps = [
        step
        for step, row in history
        if all(
            jet_key(sample, "num_angular_matches") in row for sample in SAMPLES.values()
        )
    ]
    jet_coverage = (
        f"Jet metrics from the separate test samples are available at steps {', '.join(f'{step:,}' for step in jet_steps)}."
        if jet_steps
        else "No jet evaluation was recorded for all three test samples."
    )
    rows = "".join(
        f'<tr><th scope="row">{html.escape(key.replace("_", " "))}</th><td>{value:.6g}</td></tr>'
        for key, value in metrics.items()
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(
        f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ParticleFlow CLD validation</title>
<style>
body{{font:16px/1.45 system-ui,sans-serif;color:#233348;margin:20px auto;padding:0 16px;max-width:1060px}}
h1{{font-size:1.55rem;margin:0}} p{{margin:8px 0 16px}} img{{width:100%;height:auto}}
table{{border-collapse:collapse;min-width:min(100%,520px)}} th,td{{padding:5px 12px;border-bottom:1px solid #dce4ec}}
th{{text-align:left;font-weight:500}} td{{text-align:right;font-variant-numeric:tabular-nums}}
</style>
<h1>ParticleFlow CLD validation</h1>
<p>{len(history)} validation {"check" if len(history) == 1 else "checks"}. {jet_coverage}
Missing values and jet response without matches are not plotted. The dashed line marks unit jet response.</p>
<img src="data:image/png;base64,{charts}" alt="Training and validation loss, validation particle matching, and test jet response and F1 versus optimizer step">
<h2>Latest recorded metrics</h2><table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{rows}</tbody></table>
</html>""",
        encoding="utf-8",
    )
    write_json(metrics_path, metrics)
    return metrics


def write_kfp_metrics(executor_input, metrics):
    """Write the same artifact metadata envelope as the KFP Python executor."""
    outputs = executor_input["outputs"]
    port = "validation_metrics"
    declared = outputs["artifacts"][port]["artifacts"][0]
    artifact = {key: declared[key] for key in ("name", "uri") if key in declared}
    artifact["metadata"] = metrics
    write_json(
        Path(outputs["outputFile"]), {"artifacts": {port: {"artifacts": [artifact]}}}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument(
        "--max-step",
        type=int,
        help="Right edge of the shared x-axis; defaults to the last validation step.",
    )
    args = parser.parse_args()
    write_report(args.history, args.html, args.metrics, max_step=args.max_step)


if __name__ == "__main__":
    main()
