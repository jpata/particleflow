"""Event-level MET distributions and paired uncertainty for ColliderML merges."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.studies.colliderml_merge_jet_response import RULES, VIEWS
from scripts.studies.plot_colliderml_merge_jet_response import COLORS, LABELS, VIEW_LABELS


def width(values):
    return float(np.diff(np.quantile(values, [0.16, 0.84]))[0] / 2)


def summarize(frame):
    rows = []
    for (view, rule), g in frame.groupby(["view", "rule"], sort=False):
        valid = g.truth_met >= 20
        rows.append(
            dict(
                view=view,
                rule=rule,
                events=len(g),
                mean_truth_met=g.truth_met.mean(),
                median_truth_met=g.truth_met.median(),
                mean_target_met=g.target_met.mean(),
                median_target_met=g.target_met.median(),
                magnitude_bias=g.delta_met.mean(),
                magnitude_sigma68=width(g.delta_met),
                magnitude_mae=g.delta_met.abs().mean(),
                magnitude_rmse=np.sqrt(np.mean(g.delta_met**2)),
                component_bias_x=g.delta_x.mean(),
                component_bias_y=g.delta_y.mean(),
                component_sigma68_x=width(g.delta_x),
                component_sigma68_y=width(g.delta_y),
                vector_mean=g.vector_error.mean(),
                vector_rms=np.sqrt(np.mean(g.vector_error**2)),
                vector_median=g.vector_error.median(),
                vector_q90=g.vector_error.quantile(0.9),
                vector_gt20=(g.vector_error > 20).mean(),
                vector_gt50=(g.vector_error > 50).mean(),
                truth_met20_events=int(valid.sum()),
                magnitude_response_median=g.loc[valid, "magnitude_response"].median(),
                parallel_response_mean=g.loc[valid, "parallel_response"].mean(),
                parallel_sigma68=width(g.loc[valid, "parallel_residual"]),
                perpendicular_sigma68=width(g.loc[valid, "perpendicular_residual"]),
                median_abs_delta_phi=g.loc[valid, "delta_phi"].abs().median(),
            )
        )
    return pd.DataFrame(rows)


def bootstrap(frame, output):
    rng = np.random.default_rng(12345)
    ids = np.sort(frame.event_id.unique())
    indices = rng.integers(0, len(ids), (3000, len(ids)))
    intervals, paired = [], []
    for view in VIEWS:
        selected = frame[frame.view == view]
        baseline = selected[selected.rule == "current"].set_index("event_id").reindex(ids)
        for rule in RULES:
            g = selected[selected.rule == rule].set_index("event_id").reindex(ids)
            for metric, values in (
                ("magnitude_bias", g.delta_met.to_numpy()),
                ("magnitude_mae", g.delta_met.abs().to_numpy()),
                ("vector_mean", g.vector_error.to_numpy()),
                ("vector_rms", g.vector_error.to_numpy() ** 2),
            ):
                means = values[indices].mean(axis=1)
                if metric == "vector_rms":
                    means = np.sqrt(means)
                lo, hi = np.quantile(means, [0.025, 0.975])
                intervals.append(dict(view=view, rule=rule, metric=metric, low95=float(lo), high95=float(hi)))
            if rule == "current":
                continue
            for metric, difference in (
                ("absolute_magnitude_error", g.delta_met.abs() - baseline.delta_met.abs()),
                ("vector_error", g.vector_error - baseline.vector_error),
            ):
                samples = difference.to_numpy()[indices].mean(axis=1)
                lo, hi = np.quantile(samples, [0.025, 0.975])
                paired.append(
                    dict(
                        view=view,
                        rule=rule,
                        metric=metric,
                        mean_change=float(difference.mean()),
                        low95=float(lo),
                        high95=float(hi),
                        improved_events=int((difference < -1e-6).sum()),
                        worsened_events=int((difference > 1e-6).sum()),
                    )
                )
    pd.DataFrame(intervals).to_csv(output / "bootstrap.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_comparison.csv", index=False)


def decompose(frame, output):
    """Separate original target/truth mismatch from newly rejected momentum."""
    keys = ["view", "event_id"]
    baseline = frame[frame.rule == "current"].set_index(keys).reindex(pd.MultiIndex.from_frame(frame[keys]))
    frame = frame.copy()
    for axis in ("x", "y"):
        frame[f"change_{axis}"] = frame[f"target_met_{axis}"].to_numpy() - baseline[f"target_met_{axis}"].to_numpy()
    rows = []
    for (view, rule), g in frame.groupby(["view", "rule"], sort=False):
        x, y = g.delta_x - g.change_x, g.delta_y - g.change_y
        original = np.mean(x**2 + y**2)
        rejected = np.mean(g.change_x**2 + g.change_y**2)
        cross = 2 * np.mean(x * g.change_x + y * g.change_y)
        result = np.mean(g.vector_error**2)
        np.testing.assert_allclose(result, original + rejected + cross, rtol=1e-10, atol=1e-8)
        rows.append(
            dict(
                view=view,
                rule=rule,
                baseline_vector_mse=original,
                rejection_vector_mse=rejected,
                cross_term=cross,
                resulting_vector_mse=result,
                median_met_vector_change=float(np.median(np.hypot(g.change_x, g.change_y))),
            )
        )
    pd.DataFrame(rows).to_csv(output / "met_mse_decomposition.csv", index=False)
    return frame


def draw(frame, output):
    count = frame.event_id.nunique()
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    for i, view in enumerate(VIEWS):
        f = frame[frame.view == view]
        ref = f[f.rule == "current"]
        upper = max(200, float(np.ceil(max(f.target_met.max(), ref.truth_met.max()) / 20) * 20))
        bins = np.linspace(0, upper, 61)
        residual_limit = max(30, float(np.ceil(f.delta_met.abs().max() / 10) * 10))
        residual_bins = np.linspace(-residual_limit, residual_limit, 81)
        hist, _ = np.histogram(ref.truth_met, bins=bins)
        axes[i, 0].stairs(hist / len(ref) / np.diff(bins), bins, color="black", linestyle="--", label="Truth MET")
        for rule in RULES:
            g = f[f.rule == rule]
            hist, _ = np.histogram(g.target_met, bins=bins)
            axes[i, 0].stairs(hist / len(g) / np.diff(bins), bins, color=COLORS[rule], label=LABELS[rule])
            hist, _ = np.histogram(g.delta_met, bins=residual_bins)
            axes[i, 1].stairs(
                hist / len(g) / np.diff(residual_bins),
                residual_bins,
                color=COLORS[rule],
                label=f"{LABELS[rule]}: MAE {g.delta_met.abs().mean():.2f} GeV",
            )
            errors = np.sort(g.vector_error.to_numpy())
            axes[i, 2].step(
                errors,
                (len(errors) - np.arange(len(errors))) / len(errors),
                where="post",
                color=COLORS[rule],
                label=f"{LABELS[rule]}: RMS {np.sqrt(np.mean(errors**2)):.2f} GeV",
            )
        axes[i, 0].set(xlabel="MET magnitude [GeV]", ylabel="Probability density", title=VIEW_LABELS[view], xlim=(0, upper))
        axes[i, 1].set(xlabel="MET(target) - MET(truth) [GeV]", ylabel="Probability density", title="Signed magnitude residual")
        axes[i, 1].axvline(0, color="gray", linestyle="--", linewidth=1)
        axes[i, 2].set(
            xlabel="|MET vector(target) - MET vector(truth)| [GeV]",
            ylabel="Fraction of events above threshold",
            title="Vector residual tail",
            yscale="log",
            ylim=(0.5 / count, 1.1),
        )
        for ax in axes[i]:
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.suptitle(f"{count} ttbar PU200 events: exact all-particle MET, no jet or eta cuts")
    fig.tight_layout()
    fig.savefig(output / "met_distributions.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(14, 13))
    for i, view in enumerate(VIEWS):
        f = frame[frame.view == view]
        lim = max(200, np.ceil(max(f.target_met.max(), f.truth_met.max()) / 20) * 20)
        for j, rule in enumerate(RULES):
            g = f[f.rule == rule]
            ax = axes[i, j]
            ax.hexbin(g.truth_met, g.target_met, gridsize=45, bins="log", mincnt=1, extent=(0, lim, 0, lim), cmap="viridis")
            ax.plot([0, lim], [0, lim], "k--", linewidth=1)
            ax.set(xlabel="Truth MET [GeV]", ylabel="Target MET [GeV]", title=f"{VIEW_LABELS[view]}\n{LABELS[rule]}", xlim=(0, lim), ylim=(0, lim))
    fig.suptitle(f"Event-by-event MET magnitude: {count} events, every event under every rule")
    fig.tight_layout()
    fig.savefig(output / "met_target_vs_truth.png", dpi=170)
    plt.close(fig)

    bins = (20, 40, 60, 100, 150, 250, 500)
    rows = []
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    for i, view in enumerate(VIEWS):
        for rule in RULES:
            g = frame[(frame.view == view) & (frame.rule == rule)]
            by_bin = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                r = g[(g.truth_met >= lo) & (g.truth_met < hi)]
                if not len(r):
                    continue
                row = dict(
                    view=view,
                    rule=rule,
                    truth_met_min=lo,
                    truth_met_max=hi,
                    events=len(r),
                    x=(lo + hi) / 2,
                    parallel_response=r.parallel_response.mean(),
                    magnitude_response=r.magnitude_response.median(),
                    vector_rms=np.sqrt(np.mean(r.vector_error**2)),
                    magnitude_sigma68=width(r.delta_met),
                )
                rows.append(row)
                by_bin.append(row)
            b = pd.DataFrame(by_bin)
            axes[i, 0].plot(b.x, b.parallel_response, "o-", color=COLORS[rule], label=LABELS[rule])
            axes[i, 1].plot(b.x, b.vector_rms, "o-", color=COLORS[rule], label=LABELS[rule])
        axes[i, 0].set(title=VIEW_LABELS[view], xlabel="Truth MET bin center [GeV]", ylabel="Mean signed parallel response")
        axes[i, 0].axhline(1, color="gray", linestyle="--", linewidth=1)
        axes[i, 1].set(title=VIEW_LABELS[view], xlabel="Truth MET bin center [GeV]", ylabel="RMS vector residual [GeV]")
        for ax in axes[i]:
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.suptitle(f"MET response and vector error vs truth MET: {count} events; response shown only above 20 GeV")
    fig.tight_layout()
    fig.savefig(output / "met_response_vs_truth.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / "met_binned.csv", index=False)


def stored_magnitudes(jet_output, output):
    """Immediate exact full-sample magnitude check using the existing accounting."""
    f = pd.read_parquet(jet_output / "accounting.parquet")
    f["residual"] = f.target_met - f.truth_met
    f.to_parquet(output / "stored_magnitudes.parquet", index=False)
    rows = []
    upper = float(np.ceil(max(f.target_met.max(), f.truth_met.max()) / 25) * 25)
    limit = float(np.ceil(f.residual.abs().max() / 10) * 10)
    bins, rbins = np.linspace(0, upper, 81), np.linspace(-limit, limit, 101)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    truth = f[f.rule == "current"].truth_met
    counts, _ = np.histogram(truth, bins=bins)
    axes[0].stairs(counts / len(truth) / np.diff(bins), bins, color="black", ls="--", label="Truth incl. pileup")
    for rule in RULES:
        g = f[f.rule == rule]
        counts, _ = np.histogram(g.target_met, bins=bins)
        axes[0].stairs(counts / len(g) / np.diff(bins), bins, color=COLORS[rule], label=LABELS[rule])
        counts, _ = np.histogram(g.residual, bins=rbins)
        axes[1].stairs(counts / len(g) / np.diff(rbins), rbins, color=COLORS[rule], label=LABELS[rule])
        errors = np.sort(g.residual.abs())
        axes[2].step(errors, (len(errors) - np.arange(len(errors))) / len(errors), where="post", color=COLORS[rule], label=LABELS[rule])
        rows.append(
            dict(
                rule=rule,
                events=len(g),
                magnitude_bias=g.residual.mean(),
                sigma68=width(g.residual),
                mae=g.residual.abs().mean(),
                rmse=np.sqrt(np.mean(g.residual**2)),
            )
        )
    axes[0].set(xlabel="MET magnitude [GeV]", ylabel="Probability density", title="Target and pileup-inclusive truth MET")
    axes[1].set(xlabel="MET(target) - MET(truth) [GeV]", ylabel="Probability density", title="Signed magnitude residual")
    axes[1].axvline(0, color="gray", linestyle="--", linewidth=1)
    axes[2].set(
        xlabel="Absolute MET magnitude residual [GeV]", ylabel="Fraction of events above threshold", yscale="log", title="Magnitude residual tail"
    )
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle(f"{f.event_id.nunique()} ttbar PU200 events; exact stored all-particle MET; no jet cuts")
    fig.tight_layout()
    fig.savefig(output / "met_magnitudes_inclusive.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / "stored_magnitude_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("experiments/colliderml_merge_met"))
    parser.add_argument("--min-events", type=int, default=1000)
    parser.add_argument("--stored-magnitudes", action="store_true")
    parser.add_argument("--jet-output", type=Path, default=Path("experiments/colliderml_merge_jet_response"))
    args = parser.parse_args()
    if args.stored_magnitudes:
        args.input.mkdir(parents=True, exist_ok=True)
        stored_magnitudes(args.jet_output, args.input)
        return
    frame = pd.concat([pd.read_parquet(p.with_suffix(".parquet")) for p in sorted(args.input.glob("shard_*.json"))], ignore_index=True)
    assert frame.event_id.nunique() >= args.min_events
    assert not frame.duplicated(["event_id", "rule", "view"]).any()
    assert frame.groupby(["view", "rule"]).event_id.nunique().nunique() == 1
    frame = decompose(frame, args.input)
    frame.to_parquet(args.input / "events.parquet", index=False)
    summary = summarize(frame)
    summary.to_csv(args.input / "met_summary.csv", index=False)
    bootstrap(frame, args.input)
    draw(frame, args.input)
    print(
        summary[["view", "rule", "events", "magnitude_bias", "magnitude_sigma68", "magnitude_mae", "vector_rms", "vector_q90"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
