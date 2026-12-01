"""PU0/PU200 stage controls, exact jet constituent flows and causal plots."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.studies.colliderml_jet_spread_causes import STAGES, cluster
from scripts.studies.colliderml_merge_jet_response import p4, response_rows
from scripts.studies.plot_colliderml_merge_jet_response import stats

LABELS = {
    "truth_identity": "Truth identity",
    "visible_atoms": "After visibility, unmerged",
    "represented_atoms": "Represented particles, unmerged",
    "current": "Current merged targets",
    "current_massless_composites": "Composite-mass diagnostic",
    "current_split_truthjets": "Split groups by truth jet",
}
COLORS = {
    "truth_identity": "black",
    "visible_atoms": "#df7a23",
    "represented_atoms": "#398449",
    "current": "#2864b7",
    "current_massless_composites": "#9b5eb0",
    "current_split_truthjets": "#bd4e77",
}


def split_truthjet_control(atoms, group, truth_owner):
    """Oracle diagnostic: split target groups at original truth-jet boundaries.

    Soft atoms outside stored >=3 GeV truth jets are kept individually. This
    preserves every represented original four-vector; it adds target slots.
    """
    keep = group >= 0
    njet = int(truth_owner.max(initial=-1)) + 1
    category = np.where(truth_owner >= 0, truth_owner, njet + np.arange(len(atoms)))
    keys = group[keep].astype(np.int64) * (njet + len(atoms) + 1) + category[keep]
    _, inverse = np.unique(keys, return_inverse=True)
    result = np.zeros((int(inverse.max(initial=-1)) + 1, 4))
    np.add.at(result, inverse, atoms[keep])
    np.testing.assert_allclose(
        result.sum(axis=0), atoms[keep].sum(axis=0), atol=1e-6, rtol=1e-9
    )
    return result


def add_controls(folders, output):
    destination = output / "oracle_split_matches.parquet"
    if destination.exists():
        return pd.read_parquet(destination)
    rows = []
    for path in folders:
        atoms = pd.read_parquet(path.parent / "atoms.parquet")
        for event_id, f in atoms.groupby("event_id"):
            if (f.target_group == -2).any():
                continue
            values = p4(f)
            reference, owner = cluster(values)
            np.testing.assert_array_equal(owner, f.truth_jet)
            targets = split_truthjet_control(
                values, f.target_group.to_numpy(dtype=int), owner
            )
            candidate, _ = cluster(targets)
            rows.append(
                response_rows(reference, candidate, 0.1).assign(
                    sample=f["sample"].iloc[0],
                    event_id=int(event_id),
                    stage="current_split_truthjets",
                    view="inclusive",
                    match_dr=0.1,
                )
            )
    result = pd.concat(rows, ignore_index=True)
    result.to_parquet(destination, index=False)
    return result


def summarize(frame, stages=STAGES):
    rows = []
    for (sample, view, cut), f in frame.groupby(
        ["sample", "view", "match_dr"], sort=False
    ):
        for region, lower, upper in (("central", 0, 2.5), ("forward", 2.5, 4.5)):
            for pt in (20, 50):
                selected = f[
                    (f.truth_eta.abs() >= lower)
                    & (f.truth_eta.abs() < upper)
                    & (f.truth_pt >= pt)
                ]
                for stage, r in selected.groupby("stage", sort=False):
                    if stage not in stages:
                        continue
                    for scope in ("independent", "common"):
                        matched = r[
                            r.matched & (r.common if scope == "common" else True)
                        ]
                        for quantity in ("response", "momentum_response"):
                            values = matched[quantity].to_numpy()
                            rows.append(
                                dict(
                                    sample=sample,
                                    view=view,
                                    match_dr=cut,
                                    region=region,
                                    pt_min=pt,
                                    stage=stage,
                                    scope=scope,
                                    quantity=quantity,
                                    references=len(r),
                                    matched=len(matched),
                                    efficiency=len(matched) / max(len(r), 1),
                                    near_delta=float(np.mean(np.abs(values - 1) < 1e-4))
                                    if len(values)
                                    else np.nan,
                                    outside5=float(np.mean(np.abs(values - 1) > 0.05))
                                    if len(values)
                                    else np.nan,
                                    outside20=float(np.mean(np.abs(values - 1) > 0.2))
                                    if len(values)
                                    else np.nan,
                                    **stats(values),
                                )
                            )
    return pd.DataFrame(rows)


def summarize_flows(flows, output, filename="flow_summary.csv"):
    rows = []
    for (sample, view, stage), f in flows.groupby(
        ["sample", "view", "stage"], sort=False
    ):
        for region, low, high in (("central", 0, 2.5), ("forward", 2.5, 4.5)):
            g = f[
                (f.truth_eta.abs() >= low)
                & (f.truth_eta.abs() < high)
                & (f.truth_pt >= 20)
            ]
            if not len(g):
                continue
            migration = g.inflow_parallel - g.outflow_parallel
            rows.append(
                dict(
                    sample=sample,
                    view=view,
                    stage=stage,
                    region=region,
                    events=g.event_id.nunique(),
                    jets=len(g),
                    response_mean=g.response.mean(),
                    visibility_loss=g.visibility_parallel.mean(),
                    allocation_loss=g.allocation_parallel.mean(),
                    outflow=g.outflow_parallel.mean(),
                    inflow=g.inflow_parallel.mean(),
                    net_migration=migration.mean(),
                    axis_term=g.axis_term.mean(),
                    migration_mae=np.abs(migration).mean(),
                    migration_rms=np.sqrt(np.mean(migration**2)),
                    best_overlap_agreement=g.geometric_match_is_best_overlap.mean(),
                    completeness=g.shared_completeness.mean(),
                    purity=g.shared_purity.mean(),
                    pileup_inflow=g.pileup_inflow_parallel.mean(),
                    bad_without_selection_loss=int(
                        (
                            (np.abs(g.response - 1) > 0.05)
                            & (g.visibility_parallel.abs() < 1e-6)
                            & (g.allocation_parallel.abs() < 1e-6)
                        ).sum()
                    ),
                )
            )
    pd.DataFrame(rows).to_csv(output / filename, index=False)


def paired(frame, output):
    rows = []
    rng = np.random.default_rng(12345)
    for (sample, view), f in frame[
        (frame.match_dr == 0.1)
        & (frame.truth_eta.abs() < 2.5)
        & (frame.truth_pt >= 20)
        & frame.common
    ].groupby(["sample", "view"]):
        pivot = f.pivot(
            index=["event_id", "truth_jet"], columns="stage", values="response"
        )
        ids = np.sort(frame.loc[frame["sample"] == sample, "event_id"].unique())
        ix = rng.integers(0, len(ids), (2000, len(ids)))
        for first, second in (
            ("truth_identity", "visible_atoms"),
            ("visible_atoms", "represented_atoms"),
            ("represented_atoms", "current"),
        ):
            diff = (pivot[second] - 1).abs() - (pivot[first] - 1).abs()
            n = (
                diff.groupby(level="event_id")
                .size()
                .reindex(ids, fill_value=0)
                .to_numpy()
            )
            total = (
                diff.groupby(level="event_id")
                .sum()
                .reindex(ids, fill_value=0)
                .to_numpy()
            )
            boot = total[ix].sum(axis=1) / np.maximum(n[ix].sum(axis=1), 1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    sample=sample,
                    view=view,
                    first=first,
                    second=second,
                    jets=len(diff),
                    delta_mae=diff.mean(),
                    low95=lo,
                    high95=hi,
                )
            )
    pd.DataFrame(rows).to_csv(output / "paired_stage_changes.csv", index=False)


def plot(frame, output):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    bins = np.linspace(0, 2, 201)
    thresholds = np.geomspace(1e-6, 2, 250)
    for row, sample in enumerate(("pu0", "pu200")):
        for col, view in enumerate(("inclusive", "oracle_hardscatter")):
            f = frame[
                (frame["sample"] == sample)
                & (frame.view == view)
                & (frame.match_dr == 0.1)
                & (frame.truth_pt >= 20)
                & (frame.truth_eta.abs() < 2.5)
            ]
            ax = axes[row, col]
            for stage in STAGES:
                g = f[(f.stage == stage) & f.matched & f.common]
                v = g.response.to_numpy()
                counts, _ = np.histogram(v, bins=bins)
                ax.stairs(
                    counts / max(len(v), 1) / np.diff(bins),
                    bins,
                    color=COLORS[stage],
                    label=f"{LABELS[stage]} (N={len(v)})",
                )
            ax.set(
                xlabel="Jet pT(stage) / pT(truth)",
                ylabel="Probability density",
                yscale="log",
                ylim=(1e-3, 200),
                title=f"{sample.upper()}: {'inclusive truth' if view == 'inclusive' else 'oracle hard-scatter truth'}",
                xlim=(0, 2),
            )
            ax.axvline(1, color="gray", ls="--", lw=1)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        ax = axes[row, 2]
        f = frame[
            (frame["sample"] == sample)
            & (frame.view == "inclusive")
            & (frame.match_dr == 0.1)
            & (frame.truth_pt >= 20)
            & (frame.truth_eta.abs() < 2.5)
            & frame.common
        ]
        for stage in STAGES:
            errors = np.sort(np.abs(f.loc[f.stage == stage, "response"].to_numpy() - 1))
            fraction = (
                len(errors) - np.searchsorted(errors, thresholds, side="right")
            ) / max(len(errors), 1)
            ax.plot(thresholds, fraction, color=COLORS[stage], label=LABELS[stage])
        ax.set(
            xlabel="Absolute response error",
            ylabel="Fraction above threshold",
            xscale="log",
            yscale="log",
            ylim=(1e-4, 1),
            title=f"{sample.upper()}: inclusive response tails",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Stage decomposition: common truth jets matched at every stage; pT>=20 GeV, |eta|<2.5, dRmatch<0.1"
    )
    fig.tight_layout()
    fig.savefig(output / "stage_responses.png", dpi=170)
    plt.close(fig)


def plot_examples(flows, output):
    g = flows[
        (flows["sample"] == "pu200")
        & (flows.view == "inclusive")
        & (flows.stage == "current")
        & (flows.truth_pt >= 50)
        & (flows.truth_eta.abs() < 2.5)
        & (flows.visibility_parallel < 0.03)
        & flows.geometric_match_is_best_overlap
    ]
    if not len(g):
        return
    selected = pd.concat([g.nsmallest(1, "response"), g.nlargest(1, "response")]).copy()
    selected.to_csv(output / "example_jet_flows.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = ["Truth", "Visibility", "Allocation", "Outflow", "Inflow", "Axis", "Target"]
    for ax, (_, row) in zip(axes, selected.iterrows()):
        changes = [
            1,
            -row.visibility_parallel,
            -row.allocation_parallel,
            -row.outflow_parallel,
            row.inflow_parallel,
            row.axis_term,
        ]
        running = 0.0
        for j, delta in enumerate(changes):
            bottom = min(running, running + delta)
            ax.bar(
                j,
                abs(delta),
                bottom=bottom,
                color="gray" if j == 0 else ("#cf6a4c" if delta < 0 else "#4d9c73"),
                width=0.7,
            )
            running += delta
            ax.annotate(
                f"{delta:+.3f}" if j else "1.000",
                (j, bottom + abs(delta)),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.bar(6, row.response, color=COLORS["current"], width=0.7)
        ax.annotate(
            f"{row.response:.3f}",
            (6, row.response),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
        )
        ax.axhline(1, color="gray", ls="--", lw=1)
        ax.set(
            xticks=range(7),
            xticklabels=names,
            ylabel="Jet pT response / normalized projected contribution",
            title=f"Event {int(row.event_id)}, truth jet {int(row.truth_jet)}\nTruth pT={row.truth_pt:.2f} GeV, target pT={row.truth_pt * row.response:.2f} GeV",
            ylim=(0, max(1.2, row.response * 1.2)),
        )
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Exact constituent accounting: migration between jets can dominate selection loss"
    )
    fig.tight_layout()
    fig.savefig(output / "example_jet_flows.png", dpi=170)
    plt.close(fig)


def plot_controls(control, output):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    stages = (
        "represented_atoms",
        "current",
        "current_massless_composites",
        "current_split_truthjets",
    )
    bins = np.linspace(0, 2, 201)
    for i, sample in enumerate(("pu0", "pu200")):
        f = control[
            (control["sample"] == sample)
            & (control.truth_pt >= 20)
            & (control.truth_eta.abs() < 2.5)
        ]
        for j, scope in enumerate(("independent", "common")):
            for stage in stages:
                g = f[
                    (f.stage == stage)
                    & f.matched
                    & (f.common if scope == "common" else True)
                ]
                v = g.response.to_numpy()
                counts, _ = np.histogram(v, bins=bins)
                axes[i, j].stairs(
                    counts / max(len(v), 1) / np.diff(bins),
                    bins,
                    color=COLORS[stage],
                    label=f"{LABELS[stage]}: N={len(v)}",
                )
            axes[i, j].set(
                title=f"{sample.upper()}, {f.event_id.nunique()} detailed events: {scope} matches",
                xlabel="Jet pT response",
                ylabel="Probability density",
                yscale="log",
                ylim=(1e-3, 150),
            )
            axes[i, j].axvline(1, color="gray", ls="--", lw=1)
            axes[i, j].grid(alpha=0.2)
            axes[i, j].legend(fontsize=8)
    fig.suptitle(
        "Diagnostic controls: truth-jet splitting conserves p4; composite-mass removal changes energy"
    )
    fig.tight_layout()
    fig.savefig(output / "granularity_controls.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("experiments/colliderml_jet_spread_causes")
    )
    parser.add_argument("--min-events", type=int, default=1000)
    args = parser.parse_args()
    root = args.input
    folders = sorted(root.glob("*/*/done.json"))
    done = [json.loads(p.read_text()) for p in folders]
    for sample in ("pu0", "pu200"):
        ids = [i for d in done if d["sample"] == sample for i in d["event_ids"]]
        assert len(set(ids)) == len(ids) and len(ids) >= args.min_events
    frames = {}
    for name in ("matches", "fixed_content", "flows", "losses", "groups", "accounting"):
        frames[name] = pd.concat(
            [
                pd.read_parquet(p.parent / f"{name}.parquet")
                for p in folders
                if (p.parent / f"{name}.parquet").exists()
            ],
            ignore_index=True,
        )
    main = frames["matches"][frames["matches"].stage.isin(STAGES)].copy()
    keys = ["sample", "event_id", "view", "match_dr", "truth_jet"]
    assert main.groupby(keys).size().eq(4).all()
    main["common"] = main.groupby(keys).matched.transform("all")
    main.to_parquet(root / "stage_matches.parquet", index=False)
    summary = summarize(main)
    summary.to_csv(root / "stage_summary.csv", index=False)
    paired(main, root)
    plot(main, root)
    summarize_flows(frames["flows"], root)
    flow_keys = ["sample", "event_id", "view", "truth_jet"]
    detailed = frames["flows"][frames["flows"].stage == "current"][
        flow_keys
    ].drop_duplicates()
    common_keys = main[(main.match_dr == 0.1) & main.common][
        flow_keys
    ].drop_duplicates()
    paired_flows = frames["flows"].merge(
        detailed.merge(common_keys, on=flow_keys), on=flow_keys, validate="many_to_one"
    )
    summarize_flows(paired_flows, root, "flow_summary_common.csv")
    paired_flows.to_parquet(root / "flows_common.parquet", index=False)
    plot_examples(paired_flows, root)
    frames["flows"].to_parquet(root / "flows.parquet", index=False)
    frames["losses"].groupby(["sample", "view", "category"])[
        ["count", "scalar_pt", "parallel_pt", "energy", "pu_count"]
    ].sum().to_csv(root / "visibility_losses_by_species.csv")
    frames["accounting"].to_csv(root / "events.csv", index=False)
    fixed = frames["fixed_content"]
    rows = []
    for (sample, view, stage), f in fixed.groupby(["sample", "view", "stage"]):
        for region, lo, hi in (("central", 0, 2.5), ("forward", 2.5, 4.5)):
            g = f[
                (f.truth_eta.abs() >= lo)
                & (f.truth_eta.abs() < hi)
                & (f.truth_pt >= 20)
            ]
            rows.append(
                dict(
                    sample=sample,
                    view=view,
                    stage=stage,
                    region=region,
                    jets=len(g),
                    **stats(g.response.to_numpy()),
                )
            )
    pd.DataFrame(rows).to_csv(root / "fixed_membership_summary.csv", index=False)
    extra = add_controls(folders, root)
    extras = frames["matches"][frames["matches"].stage == "current_massless_composites"]
    event_keys = extra[["sample", "event_id"]].drop_duplicates()
    control = pd.concat(
        [
            main[(main.view == "inclusive") & (main.match_dr == 0.1)].merge(
                event_keys, on=["sample", "event_id"]
            ),
            extras,
            extra,
        ],
        ignore_index=True,
    )
    assert control.groupby(keys).size().eq(6).all()
    control["common"] = control.groupby(keys).matched.transform("all")
    plot_controls(control, root)
    summarize(
        control,
        stages=(*STAGES, "current_massless_composites", "current_split_truthjets"),
    ).to_csv(root / "oracle_control_summary.csv", index=False)
    pd.DataFrame(
        [
            dict(
                sample=s,
                events=g.event_id.nunique(),
                merged_groups=len(g),
                material_cross_jet_fraction=g.multiple_material_truth_jets.mean(),
                mixed_hs_pu_fraction=g.mixed_hs_pu.mean(),
                median_abs_eta_y=g.eta_minus_rapidity.abs().median(),
                p90_abs_eta_y=g.eta_minus_rapidity.abs().quantile(0.9),
            )
            for s, g in frames["groups"].groupby("sample")
        ]
    ).to_csv(root / "merged_group_summary.csv", index=False)
    print(
        summary[
            (summary.view == "inclusive")
            & (summary.match_dr == 0.1)
            & (summary.region == "central")
            & (summary.pt_min == 20)
            & (summary.scope == "independent")
            & (summary.quantity == "response")
        ][
            [
                "sample",
                "stage",
                "references",
                "matched",
                "efficiency",
                "median",
                "sigma68",
                "near_delta",
                "mae",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
