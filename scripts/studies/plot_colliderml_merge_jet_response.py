"""Summarize paired target/truth jet response, including unmatched references."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.studies.colliderml_merge_jet_response import RULES, VIEWS

LABELS = {"current": "Current merge", "momentum_dr03": "Momentum dR <0.3", "never_merge": "Never merge"}
VIEW_LABELS = {
    "inclusive": "Inclusive targets / inclusive truth",
    "hardscatter_reference": "Inclusive targets / hard-scatter truth",
    "oracle_hardscatter": "Oracle HS targets / hard-scatter truth",
}
COLORS = dict(zip(RULES, ("#2864b7", "#d65a21", "#398449")))
PT_BINS = (20, 30, 50, 100, 200, np.inf)


def stats(values):
    if not len(values):
        return dict(
            q025=np.nan,
            q975=np.nan,
            outside10=np.nan,
            mean=np.nan,
            median=np.nan,
            sigma68=np.nan,
            q16=np.nan,
            q84=np.nan,
            low_tail=np.nan,
            high_tail=np.nan,
            mae=np.nan,
        )
    q025, q16, median, q84, q975 = np.quantile(values, [0.025, 0.16, 0.5, 0.84, 0.975])
    return dict(
        q025=float(q025),
        q975=float(q975),
        outside10=float(np.mean(np.abs(values - 1) > 0.1)),
        mean=float(np.mean(values)),
        median=float(median),
        sigma68=float((q84 - q16) / 2),
        q16=float(q16),
        q84=float(q84),
        low_tail=float(np.mean(values < 0.5)),
        high_tail=float(np.mean(values > 1.5)),
        mae=float(np.mean(np.abs(values - 1))),
    )


def summarize(frame):
    rows = []
    for (view, match_dr), f in frame.groupby(["view", "match_dr"], sort=False):
        for region, lo, hi in (("central", 0, 2.5), ("forward", 2.5, 4.5), ("all", 0, 4.5)):
            for low, high in ((20, np.inf), (50, np.inf), (100, np.inf), *zip(PT_BINS[:-1], PT_BINS[1:])):
                selected = f[(f.truth_eta.abs() >= lo) & (f.truth_eta.abs() < hi) & (f.truth_pt >= low) & (f.truth_pt < high)]
                for scope in ("independent", "common"):
                    for rule, r in selected.groupby("rule", sort=False):
                        accepted = r[r.matched & (r.common if scope == "common" else True)]
                        for quantity in ("response", "momentum_response", "energy_response"):
                            values = accepted[quantity].to_numpy()
                            rows.append(
                                dict(
                                    view=view,
                                    match_dr=match_dr,
                                    region=region,
                                    pt_min=low,
                                    pt_max=high,
                                    scope=scope,
                                    rule=rule,
                                    quantity=quantity,
                                    references=len(r),
                                    matched=len(accepted),
                                    efficiency=len(accepted) / max(len(r), 1),
                                    qualified_efficiency=float(((values > 0.5) & (values < 1.5)).sum() / max(len(r), 1)),
                                    **stats(values),
                                )
                            )
    return pd.DataFrame(rows)


def bootstrap(frame, output, resamples=2000):
    rng = np.random.default_rng(12345)
    ids = np.sort(frame.event_id.unique())
    ix = rng.integers(0, len(ids), (resamples, len(ids)))
    rows, paired = [], []
    for view in VIEWS:
        for pt_min in (20, 50):
            selected = frame[(frame.view == view) & (frame.match_dr == 0.1) & (frame.truth_eta.abs() < 2.5) & (frame.truth_pt >= pt_min)]
            for rule in RULES:
                r = selected[selected.rule == rule].copy()
                r["sum_response"] = r.response.fillna(0)
                r["abs_error"] = (r.response - 1).abs().fillna(0)
                e = (
                    r.groupby("event_id")
                    .agg(refs=("matched", "size"), matches=("matched", "sum"), response=("sum_response", "sum"), error=("abs_error", "sum"))
                    .reindex(ids, fill_value=0)
                )
                den, matches = e.refs.to_numpy()[ix].sum(axis=1), e.matches.to_numpy()[ix].sum(axis=1)
                for metric, values in (
                    ("efficiency", matches / np.maximum(den, 1)),
                    ("mean_response", e.response.to_numpy()[ix].sum(axis=1) / np.maximum(matches, 1)),
                    ("mean_abs_error", e.error.to_numpy()[ix].sum(axis=1) / np.maximum(matches, 1)),
                ):
                    lo, hi = np.quantile(values, [0.025, 0.975])
                    rows.append(dict(view=view, pt_min=pt_min, rule=rule, metric=metric, low95=float(lo), high95=float(hi)))
            common = selected[selected.common]
            pivot = common.pivot(index=["event_id", "truth_jet"], columns="rule", values="response")
            for rule in RULES[1:]:
                diff = (pivot[rule] - 1).abs() - (pivot.current - 1).abs()
                sums = diff.groupby(level="event_id").sum().reindex(ids, fill_value=0).to_numpy()
                counts = diff.groupby(level="event_id").size().reindex(ids, fill_value=0).to_numpy()
                samples = sums[ix].sum(axis=1) / np.maximum(counts[ix].sum(axis=1), 1)
                lo, hi = np.quantile(samples, [0.025, 0.975])
                paired.append(
                    dict(
                        view=view,
                        pt_min=pt_min,
                        rule=rule,
                        common_jets=len(pivot),
                        mean_delta_absolute_error=float(diff.mean()),
                        low95=float(lo),
                        high95=float(hi),
                        improved_fraction=float((diff < 0).mean()),
                        worsened_fraction=float((diff > 0).mean()),
                        mean_response_delta=float((pivot[rule] - pivot.current).mean()),
                    )
                )
    pd.DataFrame(rows).to_csv(output / "bootstrap.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_comparison.csv", index=False)


def plot_distributions(frame, output, events, region="central", quantity="response"):
    fig, axes = plt.subplots(3, 2, figsize=(13, 13))
    eta_mask = frame.truth_eta.abs() < 2.5 if region == "central" else (frame.truth_eta.abs() >= 2.5) & (frame.truth_eta.abs() < 4.5)
    eta_label = "|eta|<2.5" if region == "central" else "2.5<=|eta|<4.5"
    selected = frame[(frame.match_dr == 0.1) & (frame.truth_pt >= 20) & eta_mask]
    for i, view in enumerate(VIEWS):
        upper = {"inclusive": 2.5, "hardscatter_reference": 6.0, "oracle_hardscatter": 1.1}[view]
        bins = np.linspace(0, upper, 221 if view == "oracle_hardscatter" else 151)
        for j, scope in enumerate(("independent", "common")):
            ax = axes[i, j]
            for rule in RULES:
                r = selected[(selected.view == view) & (selected.rule == rule)]
                values = r.loc[r.matched & (r.common if scope == "common" else True), quantity].to_numpy()
                counts, _ = np.histogram(values, bins=bins)
                tail = float(np.mean(values > bins[-1])) if len(values) else 0
                label = f"{LABELS[rule]}: median {np.median(values):.3f}" if len(values) else f"{LABELS[rule]}: no matches"
                label += f", matched {100 * r.matched.mean():.1f}%" if scope == "independent" else f", N={len(values)}"
                ax.stairs(counts / max(len(values), 1) / np.diff(bins), bins, color=COLORS[rule], label=label)
                if tail > 0.01:
                    ax.text(
                        0.98,
                        0.9 - 0.07 * list(RULES).index(rule),
                        f"{LABELS[rule]} overflow {100 * tail:.1f}%",
                        color=COLORS[rule],
                        ha="right",
                        transform=ax.transAxes,
                        fontsize=8,
                    )
            ax.axvline(1, color="gray", ls="--", lw=1)
            ax.set(
                title=f"{VIEW_LABELS[view]}\n{'All angular matches' if scope == 'independent' else 'Truth jets matched under all three rules'}",
                ylabel="Probability density",
                xlim=(0, upper),
                yscale="log",
                ylim=(1e-3, 400 if view == "oracle_hardscatter" else 100),
            )
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel(
            {
                "response": "Jet pT(target) / pT(truth)",
                "momentum_response": "Jet |p|(target) / |p|(truth)",
                "energy_response": "Jet E(target) / E(truth)",
            }[quantity]
        )
    fig.suptitle(f"{events} ttbar PU200 events; anti-kt R=0.4; truth pT>=20 GeV, {eta_label}; match dR<0.1")
    fig.tight_layout()
    filename = "response_distributions" if quantity == "response" else quantity + "_distributions"
    if region != "central":
        filename += "_forward"
    fig.savefig(output / (filename + ".png"), dpi=170)
    plt.close(fig)


def plot_pt(summary, output, events):
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)
    for i, view in enumerate(VIEWS):
        for rule in RULES:
            r = summary[
                (summary.view == view)
                & (summary.match_dr == 0.1)
                & (summary.region == "central")
                & (summary.scope == "independent")
                & (summary.rule == rule)
                & (summary.quantity == "response")
                & np.isfinite(summary.pt_max)
            ].sort_values("pt_min")
            x = (r.pt_min + r.pt_max) / 2
            for j, metric in enumerate(("median", "sigma68", "efficiency")):
                axes[i, j].plot(x, r[metric], "o-", color=COLORS[rule], label=LABELS[rule])
        for j, name in enumerate(("Median pT response", "Half central 68% response interval", "Angular matching efficiency")):
            ax = axes[i, j]
            ax.set(title=VIEW_LABELS[view] if j == 1 else None, ylabel=name)
            ax.grid(alpha=0.2)
            if j == 0:
                ax.axhline(1, color="gray", ls="--", lw=1)
            if j == 2:
                ax.set_ylim(0, 1.02)
            if i == 0:
                ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Truth jet pT bin center [GeV]")
    fig.suptitle(f"{events} PU200 events, |eta(truth)|<2.5, matching dR<0.1 (finite bins 20–200 GeV)")
    fig.tight_layout()
    fig.savefig(output / "response_vs_pt.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    for i, view in enumerate(VIEWS):
        for j, quantity in enumerate(("momentum_response", "energy_response")):
            rows = summary[
                (summary.view == view)
                & (summary.match_dr == 0.1)
                & (summary.region == "central")
                & (summary.scope == "common")
                & (summary.pt_min == 20)
                & ~np.isfinite(summary.pt_max)
                & (summary.quantity == quantity)
            ]
            for rule in RULES:
                r = rows[rows.rule == rule].iloc[0]
                axes[i, j].errorbar(
                    list(RULES).index(rule), r["median"], yerr=[[r["median"] - r.q16], [r.q84 - r["median"]]], fmt="o", color=COLORS[rule], capsize=5
                )
            axes[i, j].set(
                xticks=range(3),
                xticklabels=[LABELS[r] for r in RULES],
                ylabel="Median and central 68% interval",
                title=f"{VIEW_LABELS[view]}\n{'|p|' if j == 0 else 'Energy'} target/truth response",
            )
            axes[i, j].axhline(1, color="gray", ls="--", lw=1)
            axes[i, j].grid(alpha=0.2)
    fig.suptitle(f"Common angular matches, {events} PU200 events; truth pT>=20 GeV, |eta|<2.5")
    fig.tight_layout()
    fig.savefig(output / "momentum_energy_response.png", dpi=170)
    plt.close(fig)


def plot_error_tails(frame, output, events):
    selected = frame[(frame.match_dr == 0.1) & (frame.truth_pt >= 20) & (frame.truth_eta.abs() < 2.5) & frame.common]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    thresholds = np.geomspace(1e-5, 3, 250)
    for ax, view in zip(axes, VIEWS):
        for rule in RULES:
            values = np.sort(np.abs(selected.loc[(selected.view == view) & (selected.rule == rule), "response"].to_numpy() - 1))
            survival = (len(values) - np.searchsorted(values, thresholds, side="right")) / max(len(values), 1)
            ax.plot(thresholds, survival, label=LABELS[rule], color=COLORS[rule])
        ax.set(
            xscale="log",
            yscale="log",
            ylim=(1e-4, 1),
            xlabel="Absolute pT response error |response - 1|",
            ylabel="Fraction of common matched jets above threshold",
            title=VIEW_LABELS[view],
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"{events} PU200 events; truth pT>=20 GeV, |eta|<2.5; common matches dR<0.1")
    fig.tight_layout()
    fig.savefig(output / "response_error_tails.png", dpi=170)
    plt.close(fig)


def candidate_counts(frame, folders, output):
    """Candidate-side matches, kept separate from truth-side efficiency."""
    rows = []
    matched_ids_by_key = {
        key: part.loc[part.matched, "target_jet"].to_numpy() for key, part in frame[frame.match_dr == 0.1].groupby(["event_id", "view", "rule"])
    }
    for path in folders:
        values = pd.read_parquet(path.parent / "jets.parquet")
        for event_id, event in values.groupby("event_id"):
            for view in VIEWS:
                for rule in RULES:
                    collection = f"oracle_hs_{rule}" if view == "oracle_hardscatter" else f"target_{rule}"
                    candidates = event[event.collection == collection]
                    matched_ids = matched_ids_by_key.get((event_id, view, rule), np.empty(0, dtype=int))
                    for pt_min in (20, 50):
                        selected = candidates[(candidates.pt >= pt_min) & (candidates.eta.abs() < 2.5)]
                        rows.append(
                            dict(
                                event_id=int(event_id),
                                view=view,
                                rule=rule,
                                pt_min=pt_min,
                                candidates=len(selected),
                                matched=int(selected.jet.isin(matched_ids).sum()),
                            )
                        )
    pd.DataFrame(rows).to_csv(output / "candidate_matching.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("experiments/colliderml_merge_jet_response"))
    parser.add_argument("--min-events", type=int, default=1000)
    args = parser.parse_args()
    folders = sorted(args.input.glob("shard_*/done.json"))
    done = [json.loads(p.read_text()) for p in folders]
    ids = [eid for d in done for eid in d["event_ids"]]
    assert len(set(ids)) == len(ids) and len(ids) >= args.min_events, f"Only {len(ids)} completed distinct events"
    frame = pd.concat([pd.read_parquet(p.parent / "matches.parquet") for p in folders], ignore_index=True)
    key = ["event_id", "view", "match_dr", "truth_jet"]
    assert frame.groupby(key).size().eq(3).all()
    frame["common"] = frame.groupby(key).matched.transform("all")
    summary = summarize(frame)
    summary.to_csv(args.input / "response_summary.csv", index=False)
    bootstrap(frame, args.input)
    candidate_counts(frame, folders, args.input)
    plot_distributions(frame, args.input, len(ids))
    plot_distributions(frame, args.input, len(ids), region="forward")
    plot_distributions(frame, args.input, len(ids), quantity="momentum_response")
    plot_distributions(frame, args.input, len(ids), quantity="energy_response")
    plot_error_tails(frame, args.input, len(ids))
    plot_pt(summary, args.input, len(ids))
    accounting = pd.concat([pd.read_parquet(p.parent / "accounting.parquet") for p in folders], ignore_index=True)
    accounting.to_parquet(args.input / "accounting.parquet", index=False)
    main_rows = summary[
        (summary.match_dr == 0.1)
        & (summary.region == "central")
        & (summary.scope == "independent")
        & (summary.pt_min == 20)
        & ~np.isfinite(summary.pt_max)
        & (summary.quantity == "response")
    ]
    print(
        main_rows[["view", "rule", "references", "matched", "efficiency", "median", "sigma68", "low_tail", "high_tail", "mae"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
