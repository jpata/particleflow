"""Aggregate the updated-branch jet/MET audit and draw stage comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.studies.colliderml_updated_chain import STAGES
from scripts.studies.plot_colliderml_jet_spread_causes import plot_examples
from scripts.studies.plot_colliderml_merge_jet_response import stats

LABELS = dict(
    truth="Accepted truth",
    visible="After visibility",
    represented="Represented, separate",
    merged_exact="Exact merged groups",
    targets="Final clustered targets",
    hit_targets="Final hits-view targets",
)
COLORS = dict(
    zip(STAGES, ("black", "#e68613", "#2c9b51", "#7e57c2", "#2166ac", "#cc4778"))
)
PLOT_STAGES = ("truth", "visible", "represented", "targets", "hit_targets")
KEYS = ["sample", "event_id", "reference", "view", "match_dr", "truth_jet"]


def collect(root, name):
    paths = sorted(root.glob(f"pu*/part_*/{name}.parquet"))
    return (
        pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        if paths
        else pd.DataFrame()
    )


def width(x):
    return (
        float((np.quantile(x, 0.84) - np.quantile(x, 0.16)) / 2) if len(x) else np.nan
    )


def summarize_jets(matches):
    output = []
    for region, selected in (
        ("central", matches.truth_eta.abs() < 2.5),
        ("forward", (matches.truth_eta.abs() >= 2.5) & (matches.truth_eta.abs() < 4.5)),
    ):
        for pt in (20, 50, 100, 200):
            f = matches[selected & (matches.truth_pt >= pt)]
            for keys, g in f.groupby(
                ["sample", "reference", "view", "match_dr", "stage"], sort=False
            ):
                for scope, mask in (("independent", g.matched), ("common", g.common)):
                    m = g[mask]
                    for quantity in (
                        "response",
                        "momentum_response",
                        "energy_response",
                    ):
                        output.append(
                            dict(
                                zip(
                                    (
                                        "sample",
                                        "reference",
                                        "view",
                                        "match_dr",
                                        "stage",
                                    ),
                                    keys,
                                )
                            )
                            | dict(
                                region=region,
                                pt_min=pt,
                                scope=scope,
                                quantity=quantity,
                                references=len(g),
                                matched=len(m),
                                efficiency=len(m) / len(g),
                                near_delta=float(
                                    (np.abs(m[quantity] - 1) < 1e-4).mean()
                                ),
                                outside5=float((np.abs(m[quantity] - 1) > 0.05).mean()),
                                **stats(m[quantity].to_numpy()),
                            )
                        )
    return pd.DataFrame(output)


def summarize_met(met):
    rows = []
    for keys, g in met.groupby(["sample", "reference", "view", "stage"], sort=False):
        valid = g.truth_met >= 20
        rows.append(
            dict(zip(("sample", "reference", "view", "stage"), keys))
            | dict(
                events=len(g),
                truth_met_median=g.truth_met.median(),
                target_met_median=g.target_met.median(),
                magnitude_bias=g.delta_met.mean(),
                magnitude_median_error=g.delta_met.median(),
                magnitude_sigma68=width(g.delta_met),
                magnitude_mae=g.delta_met.abs().mean(),
                vector_rms=np.sqrt(np.mean(g.vector_error**2)),
                vector_median=g.vector_error.median(),
                vector_q90=g.vector_error.quantile(0.9),
                met20_events=int(valid.sum()),
                response_median=g.loc[valid, "response"].median(),
                response_sigma68=width(g.loc[valid, "response"]),
                parallel_bias=g.parallel_error.mean(),
                perpendicular_bias=g.perpendicular_error.mean(),
            )
        )
    return pd.DataFrame(rows)


def paired_changes(matches, met, output):
    rng = np.random.default_rng(565)
    rows = []
    for (sample, view), g in matches.query(
        "reference == 'accepted' and match_dr == 0.1"
    ).groupby(["sample", "view"]):
        g = g[(g.truth_eta.abs() < 2.5) & g.common]
        table = g.pivot(
            index=["event_id", "truth_jet"], columns="stage", values="response"
        )
        for before, after in zip(STAGES[:-1], STAGES[1:]):
            d = (table[after] - 1).abs() - (table[before] - 1).abs()
            event = pd.DataFrame(
                dict(total=d.groupby(level=0).sum(), count=d.groupby(level=0).size())
            )
            index = rng.integers(0, len(event), (2000, len(event)))
            boot = event.total.to_numpy()[index].sum(axis=1) / event[
                "count"
            ].to_numpy()[index].sum(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    sample=sample,
                    view=view,
                    before=before,
                    after=after,
                    common_jets=len(table),
                    delta_mae=d.mean(),
                    low95=lo,
                    high95=hi,
                    median_paired_response_change=(
                        table[after] - table[before]
                    ).median(),
                )
            )
    pd.DataFrame(rows).to_csv(output / "paired_jet_changes.csv", index=False)
    rows = []
    for keys, g in met.groupby(["sample", "reference", "view"]):
        table = g.pivot(
            index="event_id",
            columns="stage",
            values=["vector_error", "target_x", "target_y"],
        )
        for before, after in zip(STAGES[:-1], STAGES[1:]):
            a, b = table["vector_error"][before], table["vector_error"][after]
            d = b * b - a * a
            index = rng.integers(0, len(d), (2000, len(d)))
            lo, hi = np.quantile(d.to_numpy()[index].mean(axis=1), [0.025, 0.975])
            shift = np.hypot(
                table["target_x"][after] - table["target_x"][before],
                table["target_y"][after] - table["target_y"][before],
            )
            rows.append(
                dict(zip(("sample", "reference", "view"), keys))
                | dict(
                    before=before,
                    after=after,
                    vector_mse_change=d.mean(),
                    low95=lo,
                    high95=hi,
                    max_vector_shift=shift.max(),
                    mean_vector_shift=shift.mean(),
                )
            )
    pd.DataFrame(rows).to_csv(output / "paired_met_changes.csv", index=False)
    rows = []
    for keys, g in met.groupby(["sample", "reference", "view"]):
        t = g.pivot(
            index="event_id",
            columns="stage",
            values=["target_x", "target_y", "truth_x", "truth_y"],
        )

        def xy(stage, prefix="target"):
            return np.column_stack([t[f"{prefix}_x"][stage], t[f"{prefix}_y"][stage]])

        acceptance = xy("truth") - xy("truth", "truth")
        visibility = xy("visible") - xy("truth")
        allocation = xy("represented") - xy("visible")
        rounding = xy("targets") - xy("represented")
        hit_loss = xy("hit_targets") - xy("targets")
        terms = dict(
            acceptance=acceptance,
            visibility=visibility,
            allocation=allocation,
            rounding=rounding,
            hit_loss=hit_loss,
        )
        total = sum(terms.values())
        np.testing.assert_allclose(
            total, xy("hit_targets") - xy("truth", "truth"), atol=1e-9
        )
        mse = np.mean(np.sum(total**2, axis=1))
        result = dict(zip(("sample", "reference", "view"), keys)) | dict(
            total_vector_mse=mse
        )
        for name, value in terms.items():
            result[name + "_vector_mse"] = np.mean(np.sum(value**2, axis=1))
        result["cross_terms"] = mse - sum(
            result[name + "_vector_mse"] for name in terms
        )
        rows.append(result)
    pd.DataFrame(rows).to_csv(output / "met_mse_components.csv", index=False)


def hist(ax, values, bins, label, color, style="-"):
    values = np.asarray(values)
    counts, edges = np.histogram(values[np.isfinite(values)], bins=bins)
    ax.stairs(
        counts / max(len(values), 1) / np.diff(edges),
        edges,
        label=label,
        color=color,
        linestyle=style,
    )


def draw_jets(matches, output):
    for scope in ("independent", "common"):
        fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
        for i, sample in enumerate(("pu0", "pu200")):
            for j, view in enumerate(("inclusive", "oracle_hardscatter")):
                f = matches[
                    (matches["sample"] == sample)
                    & (matches.reference == "accepted")
                    & (matches.view == view)
                    & (matches.match_dr == 0.1)
                    & (matches.truth_eta.abs() < 2.5)
                ]
                for stage in PLOT_STAGES:
                    g = f[
                        (f.stage == stage)
                        & (f.common if scope == "common" else f.matched)
                    ]
                    hist(
                        axes[i, j],
                        g.response,
                        np.linspace(0, 2, 241),
                        f"{LABELS[stage]} (N={len(g)})",
                        COLORS[stage],
                    )
                axes[i, j].set(
                    xlabel="Jet pT(target) / pT(truth)",
                    ylabel="Probability density",
                    yscale="log",
                    ylim=(1e-3, 200),
                    xlim=(0, 2),
                    title=f"{sample.upper()}: {view.replace('_', ' ')}",
                )
                axes[i, j].axvline(1, color="gray", linestyle=":")
                axes[i, j].legend(fontsize=8)
                if j == 0:
                    for stage in PLOT_STAGES:
                        g = f[
                            (f.stage == stage)
                            & (f.common if scope == "common" else f.matched)
                        ]
                        errors = np.abs(g.response.to_numpy() - 1)
                        cuts = np.geomspace(1e-6, 1, 140)
                        axes[i, 2].plot(
                            cuts,
                            [(errors > c).mean() for c in cuts],
                            label=LABELS[stage],
                            color=COLORS[stage],
                        )
            axes[i, 2].set(
                xscale="log",
                yscale="log",
                ylim=(1e-4, 1),
                xlabel="Absolute pT response error",
                ylabel="Fraction above threshold",
                title=f"{sample.upper()}: inclusive tails",
            )
            axes[i, 2].legend(fontsize=8)
        for ax in axes.flat:
            ax.grid(alpha=0.2)
        fig.suptitle(
            f"Updated branch; {scope} matches; truth pT≥20 GeV, |η|<2.5, matching ΔR<0.1"
        )
        fig.savefig(output / f"jet_stages_{scope}.png", dpi=160)
        plt.close(fig)


def draw_kinematics(matches, output):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    bins = [20, 30, 50, 100, 200, 500, 2000]
    for i, sample in enumerate(("pu0", "pu200")):
        f = matches[
            (matches["sample"] == sample)
            & (matches.reference == "accepted")
            & (matches.view == "inclusive")
            & (matches.match_dr == 0.1)
            & (matches.truth_eta.abs() < 2.5)
        ]
        for stage in PLOT_STAGES:
            g = f[f.stage == stage]
            for j, metric in enumerate(("median", "sigma68", "efficiency")):
                xs, ys = [], []
                for low, high in zip(bins[:-1], bins[1:]):
                    h = g[(g.truth_pt >= low) & (g.truth_pt < high)]
                    v = h.loc[h.matched, "response"]
                    xs.append(np.sqrt(low * high))
                    ys.append(
                        v.median()
                        if metric == "median"
                        else width(v)
                        if metric == "sigma68"
                        else h.matched.mean()
                    )
                axes[i, j].plot(
                    xs, ys, marker="o", color=COLORS[stage], label=LABELS[stage]
                )
                axes[i, j].set(
                    xscale="log",
                    xlabel="Truth jet pT bin (GeV)",
                    ylabel=metric,
                    title=sample.upper(),
                )
                axes[i, j].grid(alpha=0.2)
                axes[i, j].legend(fontsize=8)
    fig.savefig(output / "jet_response_vs_pt.png", dpi=160)
    plt.close(fig)


def draw_met(met, output):
    for view in ("inclusive", "oracle_hardscatter", "inclusive_vs_hardscatter"):
        fig, axes = plt.subplots(2, 4, figsize=(20, 9), constrained_layout=True)
        for i, sample in enumerate(("pu0", "pu200")):
            f = met[
                (met["sample"] == sample)
                & (met.reference == "accepted")
                & (met.view == view)
            ]
            limit = max(
                150,
                f.truth_met.quantile(0.995) * 1.2,
                f.target_met.quantile(0.995) * 1.2,
            )
            residual = max(10, f.delta_met.abs().quantile(0.995) * 1.2)
            truth = f[f.stage == "truth"]
            hist(
                axes[i, 0],
                truth.truth_met,
                np.linspace(0, limit, 70),
                "Truth MET",
                "black",
                "--",
            )
            for stage in PLOT_STAGES[1:]:
                g = f[f.stage == stage]
                hist(
                    axes[i, 0],
                    g.target_met,
                    np.linspace(0, limit, 70),
                    LABELS[stage],
                    COLORS[stage],
                )
                hist(
                    axes[i, 1],
                    g.delta_met,
                    np.linspace(-residual, residual, 100),
                    LABELS[stage],
                    COLORS[stage],
                )
                valid = g[g.truth_met >= 20]
                hist(
                    axes[i, 2],
                    valid.response,
                    np.linspace(0, 2, 121),
                    LABELS[stage],
                    COLORS[stage],
                )
                errors = np.sort(g.vector_error.to_numpy())
                axes[i, 3].plot(
                    errors,
                    np.arange(1, len(errors) + 1) / len(errors),
                    color=COLORS[stage],
                    label=LABELS[stage],
                )
            labels = [
                ("MET (GeV)", "Probability density"),
                ("MET(target) − MET(truth) (GeV)", "Probability density"),
                ("MET(target)/MET(truth), truth MET≥20 GeV", "Probability density"),
                ("MET vector residual (GeV)", "Cumulative fraction"),
            ]
            for j, (x, y) in enumerate(labels):
                axes[i, j].set(xlabel=x, ylabel=y, title=sample.upper())
                if j != 3:
                    axes[i, j].set_yscale("log")
                axes[i, j].grid(alpha=0.2)
                axes[i, j].legend(fontsize=7)
        fig.suptitle(
            f"Updated branch MET: {view.replace('_', ' ')}; 1,000 events/sample"
        )
        fig.savefig(output / f"met_{view}.png", dpi=160)
        plt.close(fig)


def draw_eta(matches, output, legacy_root):
    old = pd.read_parquet(legacy_root / "stage_matches.parquet")
    old = old[
        (old.event_id < 1000)
        & (old.view == "inclusive")
        & (old.match_dr == 0.1)
        & (old.stage == "current")
    ]
    f = matches[(matches.view == "inclusive") & (matches.match_dr == 0.1)]
    edges = (0, 1.5, 2.5, 3, 3.5, 4.5)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    rows = []
    for i, sample in enumerate(("pu0", "pu200")):
        collections = [
            (
                LABELS[stage],
                f[
                    (f["sample"] == sample)
                    & (f.reference == "accepted")
                    & (f.stage == stage)
                ],
                COLORS[stage],
                "-",
            )
            for stage in ("truth", "visible", "represented", "targets")
        ]
        collections += [
            (
                "Updated targets / previous truth",
                f[
                    (f["sample"] == sample)
                    & (f.reference == "pre_acceptance")
                    & (f.stage == "targets")
                ],
                "#7e57c2",
                "--",
            ),
            (
                "Previous targets / previous truth",
                old[old["sample"] == sample],
                "#777777",
                ":",
            ),
        ]
        for label, g, color, style in collections:
            stats_bins = []
            for low, high in zip(edges[:-1], edges[1:]):
                t = g[(g.truth_eta.abs() >= low) & (g.truth_eta.abs() < high)]
                v = t.loc[t.matched, "response"]
                value = dict(
                    sample=sample,
                    collection=label,
                    eta_min=low,
                    eta_max=high,
                    references=len(t),
                    matched=len(v),
                    efficiency=len(v) / len(t) if len(t) else np.nan,
                    **stats(v.to_numpy()),
                )
                stats_bins.append(value)
                rows.append(value)
            for j, metric in enumerate(("median", "sigma68", "efficiency")):
                axes[i, j].plot(
                    (np.array(edges[:-1]) + edges[1:]) / 2,
                    [s[metric] for s in stats_bins],
                    marker="o",
                    color=color,
                    linestyle=style,
                    label=label,
                )
                axes[i, j].axvline(3.5, color="gray", linestyle="--", alpha=0.5)
                axes[i, j].set(
                    xlabel="Absolute truth jet η", ylabel=metric, title=sample.upper()
                )
                axes[i, j].legend(fontsize=7)
                axes[i, j].grid(alpha=0.2)
    pd.DataFrame(rows).to_csv(output / "jet_response_vs_eta.csv", index=False)
    fig.suptitle(
        "Acceptance and postprocessing versus η; truth pT≥20 GeV, matching ΔR<0.1"
    )
    fig.savefig(output / "jet_response_vs_eta.png", dpi=160)
    plt.close(fig)


def compare_previous(matches, met, root, legacy_root):
    old = pd.read_parquet(legacy_root / "stage_matches.parquet")
    old = old[
        (old.event_id < 1000)
        & (old.view == "inclusive")
        & (old.match_dr == 0.1)
        & (old.truth_eta.abs() < 2.5)
    ]
    new = matches[
        (matches.view == "inclusive")
        & (matches.match_dr == 0.1)
        & (matches.truth_eta.abs() < 2.5)
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    rows = []
    met_comparison = []
    for i, sample in enumerate(("pu0", "pu200")):
        event_ids = new.loc[new["sample"] == sample, "event_id"].unique()
        collections = [
            (
                "Previous targets / previous truth",
                old[
                    (old["sample"] == sample)
                    & (old.stage == "current")
                    & old.event_id.isin(event_ids)
                ],
                "#777777",
            ),
            (
                "Updated accepted truth / previous truth",
                new[
                    (new["sample"] == sample)
                    & (new.reference == "pre_acceptance")
                    & (new.stage == "truth")
                ],
                "#e68613",
            ),
            (
                "Updated targets / previous truth",
                new[
                    (new["sample"] == sample)
                    & (new.reference == "pre_acceptance")
                    & (new.stage == "targets")
                ],
                "#7e57c2",
            ),
            (
                "Updated targets / updated truth",
                new[
                    (new["sample"] == sample)
                    & (new.reference == "accepted")
                    & (new.stage == "targets")
                ],
                "#2166ac",
            ),
        ]
        for label, g, color in collections:
            v = g.loc[g.matched, "response"]
            hist(axes[i, 0], v, np.linspace(0, 2, 241), label, color)
            rows.append(
                dict(
                    sample=sample,
                    comparison=label,
                    references=len(g),
                    matched=len(v),
                    efficiency=len(v) / len(g),
                    **stats(v.to_numpy()),
                )
            )
        axes[i, 0].set(
            xlabel="Jet pT response",
            ylabel="Probability density",
            yscale="log",
            ylim=(1e-3, 200),
            title=sample.upper(),
        )
        axes[i, 0].legend(fontsize=7)
        # This panel holds the previous reference fixed and isolates acceptance at event level.
        f = met[
            (met["sample"] == sample)
            & (met.reference == "pre_acceptance")
            & (met.view == "inclusive")
        ]
        old_parts = []
        for path in sorted((legacy_root / sample).glob("part_*/atoms.parquet")):
            a = pd.read_parquet(path, columns=["event_id", "pt", "phi", "represented"])
            a = a[a.event_id.isin(event_ids)]
            for axis, fn in (("x", np.cos), ("y", np.sin)):
                a["truth_" + axis] = -a.pt.to_numpy(dtype=float) * fn(
                    a.phi.to_numpy(dtype=float)
                )
                a["target_" + axis] = a["truth_" + axis] * a.represented
            old_parts.append(
                a.groupby("event_id")[
                    ["truth_x", "truth_y", "target_x", "target_y"]
                ].sum()
            )
        old_met = pd.concat(old_parts).sort_index()
        old_met["truth_met"] = np.hypot(old_met.truth_x, old_met.truth_y)
        old_met["target_met"] = np.hypot(old_met.target_x, old_met.target_y)
        old_met["delta_met"] = old_met.target_met - old_met.truth_met
        old_met["response"] = old_met.target_met / old_met.truth_met
        old_met["vector_error"] = np.hypot(
            old_met.target_x - old_met.truth_x, old_met.target_y - old_met.truth_y
        )
        frozen = f[f.stage == "truth"].set_index("event_id").sort_index()
        np.testing.assert_allclose(
            old_met.truth_met, frozen.truth_met, atol=1e-8, rtol=0
        )
        comparisons = [
            ("Previous targets / previous truth", old_met),
            ("Updated accepted truth / previous truth", f[f.stage == "truth"]),
            ("Updated targets / previous truth", f[f.stage == "targets"]),
            (
                "Updated targets / updated truth",
                met[
                    (met["sample"] == sample)
                    & (met.reference == "accepted")
                    & (met.view == "inclusive")
                    & (met.stage == "targets")
                ],
            ),
        ]
        for label, g in comparisons:
            met_comparison.append(
                dict(
                    sample=sample,
                    comparison=label,
                    events=len(g),
                    magnitude_bias=g.delta_met.mean(),
                    magnitude_sigma68=width(g.delta_met),
                    response_median=g.loc[g.truth_met >= 20, "response"].median(),
                    vector_rms=np.sqrt(np.mean(g.vector_error**2)),
                    vector_median=g.vector_error.median(),
                )
            )
        limit = max(20, f.delta_met.abs().quantile(0.995) * 1.2)
        hist(
            axes[i, 1],
            old_met.delta_met,
            np.linspace(-limit, limit, 101),
            "Previous targets",
            "#777777",
        )
        for stage in ("truth", "visible", "targets"):
            hist(
                axes[i, 1],
                f.loc[f.stage == stage, "delta_met"],
                np.linspace(-limit, limit, 101),
                LABELS[stage],
                COLORS[stage],
            )
        axes[i, 1].set(
            xlabel="MET(stage) − MET(previous truth) (GeV)",
            ylabel="Probability density",
            yscale="log",
            title=sample.upper(),
        )
        axes[i, 1].legend(fontsize=8)
    fig.suptitle(
        "Acceptance update: distinguish changed targets from changed reference"
    )
    fig.savefig(root / "acceptance_and_previous_branch.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(root / "previous_branch_comparison.csv", index=False)
    pd.DataFrame(met_comparison).to_csv(
        root / "previous_branch_met_comparison.csv", index=False
    )


def attribution(matches, flows, atoms, output):
    common = matches[
        (matches.reference == "accepted")
        & (matches.match_dr == 0.1)
        & (matches.stage == "targets")
    ]
    flow = flows.merge(
        common[["sample", "event_id", "view", "truth_jet", "common"]],
        on=["sample", "event_id", "view", "truth_jet"],
        validate="many_to_one",
    )
    flow.to_parquet(output / "flows.parquet", index=False)
    plot_examples(
        flow.assign(stage=flow.stage.replace({"merged_exact": "current"})), output
    )
    rows = []
    for scope, chosen in (("independent", flow), ("common", flow[flow.common])):
        for keys, g in chosen[chosen.truth_eta.abs() < 2.5].groupby(
            ["sample", "view", "stage"]
        ):
            for tail, t in (
                ("all", g),
                ("low", g[g.response < 0.9]),
                ("high", g[g.response > 1.1]),
            ):
                rows.append(
                    dict(zip(("sample", "view", "stage"), keys))
                    | dict(
                        scope=scope,
                        tail=tail,
                        jets=len(t),
                        mean_response=t.response.mean(),
                        median_response=t.response.median(),
                        **{
                            c: t[c].mean()
                            for c in (
                                "visibility_parallel",
                                "allocation_parallel",
                                "outflow_parallel",
                                "inflow_parallel",
                                "axis_term",
                                "geometric_match_is_best_overlap",
                                "shared_completeness",
                                "shared_purity",
                            )
                        },
                    )
                )
    pd.DataFrame(rows).to_csv(output / "jet_flow_summary.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    terms = (
        "visibility_parallel",
        "allocation_parallel",
        "outflow_parallel",
        "inflow_parallel",
        "axis_term",
    )
    names = ("Visibility", "Allocator", "Outflow", "Inflow", "Axis")
    signs = np.array([-1, -1, -1, 1, 1])
    for i, sample in enumerate(("pu0", "pu200")):
        f = flow[
            (flow["sample"] == sample)
            & (flow.view == "inclusive")
            & flow.common
            & (flow.truth_eta.abs() < 2.5)
        ]
        for j, tail in enumerate(("all", "low")):
            for offset, stage in enumerate(("visible", "represented", "merged_exact")):
                g = f[f.stage == stage]
                if tail == "low":
                    # Select by final exact-merged response, then keep the same jets at every stage.
                    selected = f[(f.stage == "merged_exact") & (f.response < 0.9)][
                        ["event_id", "truth_jet"]
                    ]
                    g = g.merge(
                        selected, on=["event_id", "truth_jet"], validate="one_to_one"
                    )
                value = np.array([g[k].mean() for k in terms]) * signs
                axes[i, j].bar(
                    np.arange(len(terms)) + (offset - 1) * 0.25,
                    value,
                    width=0.24,
                    label=f"{LABELS[stage]} (N={len(g)})",
                    color=COLORS[stage],
                )
            axes[i, j].axhline(0, color="black", linewidth=0.7)
            axes[i, j].set(
                xticks=np.arange(len(names)),
                xticklabels=names,
                ylabel="Mean signed contribution to response − 1",
                title=f"{sample.upper()}: {'all common jets' if tail == 'all' else 'same jets with merged response<0.9'}",
            )
            axes[i, j].legend(fontsize=8)
            axes[i, j].grid(axis="y", alpha=0.2)
    fig.savefig(output / "jet_flow_breakdown.png", dpi=160)
    plt.close(fig)
    # Truth-jet HS fraction uses scalar constituent pT, independent of target labels.
    a = atoms[atoms.truth_jet >= 0].copy()
    a["hs_pt"] = a.pt * (1 - a.ispu)
    composition = a.groupby(["sample", "event_id", "truth_jet"])[["pt", "hs_pt"]].sum()
    composition["hs_fraction"] = composition.hs_pt / composition.pt
    composition["truth_origin"] = pd.cut(
        composition.hs_fraction,
        [-1, 0.05, 0.5, 1.00001],
        labels=["pileup_dominated", "mixed", "hardscatter_dominated"],
    )
    g = matches[
        (matches.reference == "accepted")
        & (matches.view == "inclusive")
        & (matches.match_dr == 0.1)
        & (matches.truth_eta.abs() < 2.5)
    ]
    g = g.merge(
        composition.reset_index()[["sample", "event_id", "truth_jet", "truth_origin"]],
        on=["sample", "event_id", "truth_jet"],
        validate="many_to_one",
    )
    rows = []
    for keys, t in g.groupby(["sample", "stage", "truth_origin"], observed=True):
        v = t.loc[t.matched, "response"]
        rows.append(
            dict(zip(("sample", "stage", "truth_origin"), keys))
            | dict(
                references=len(t),
                matched=len(v),
                efficiency=len(v) / len(t),
                **stats(v.to_numpy()),
            )
        )
    pd.DataFrame(rows).to_csv(output / "jet_response_by_truth_origin.csv", index=False)


def compare_previous_common(matches, output, legacy_root):
    """Keep both the old truth reference and the matched jet population fixed."""
    old = pd.read_parquet(legacy_root / "stage_matches.parquet")
    old = old[
        (old.event_id < 1000)
        & (old.view == "inclusive")
        & (old.match_dr == 0.1)
        & (old.stage == "current")
    ]
    new = matches[
        (matches.reference == "pre_acceptance")
        & (matches.view == "inclusive")
        & (matches.match_dr == 0.1)
        & (matches.stage == "targets")
    ]
    keys = ["sample", "event_id", "truth_jet"]
    cols = keys + ["truth_pt", "truth_eta", "matched", "response"]
    both = old[cols].merge(
        new[cols], on=keys, suffixes=("_old", "_new"), validate="one_to_one"
    )
    assert len(both) == len(new)
    np.testing.assert_allclose(both.truth_pt_old, both.truth_pt_new, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        both.truth_eta_old, both.truth_eta_new, atol=1e-10, rtol=0
    )
    rng = np.random.default_rng(565)
    rows = []
    for sample in ("pu0", "pu200"):
        for region, lo, hi in (
            ("central", 0, 2.5),
            ("forward", 2.5, 3.5),
            ("edge", 3, 3.5),
        ):
            f = both[
                (both["sample"] == sample)
                & (both.truth_eta_old.abs() >= lo)
                & (both.truth_eta_old.abs() < hi)
            ]
            g = f[f.matched_old & f.matched_new]
            d = (g.response_new - 1).abs() - (g.response_old - 1).abs()
            event = pd.DataFrame(
                dict(
                    total=d.groupby(g.event_id).sum(),
                    count=d.groupby(g.event_id).size(),
                )
            )
            index = rng.integers(0, len(event), (2000, len(event)))
            boot = event.total.to_numpy()[index].sum(axis=1) / event[
                "count"
            ].to_numpy()[index].sum(axis=1)
            low, high = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    sample=sample,
                    region=region,
                    references=len(f),
                    common_matched=len(g),
                    old_matched=int(f.matched_old.sum()),
                    new_matched=int(f.matched_new.sum()),
                    old_median=g.response_old.median(),
                    new_median=g.response_new.median(),
                    old_sigma68=width(g.response_old),
                    new_sigma68=width(g.response_new),
                    delta_mae=d.mean(),
                    low95=low,
                    high95=high,
                )
            )
    pd.DataFrame(rows).to_csv(
        output / "previous_branch_common_matches.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/colliderml_updated_chain_f490a6e8"),
    )
    parser.add_argument(
        "--legacy-root",
        type=Path,
        default=Path("experiments/colliderml_jet_spread_causes"),
    )
    parser.add_argument("--min-events", type=int, default=1000)
    args = parser.parse_args()
    root = args.output
    jobs = [json.loads(p.read_text()) for p in root.glob("pu*/part_*/done.json")]
    expected = json.loads((root / "inputs.json").read_text())
    assert all(j["fingerprint"] == expected["fingerprint"] for j in jobs)
    for sample in ("pu0", "pu200"):
        ids = [i for j in jobs if j["sample"] == sample for i in j["event_ids"]]
        assert len(ids) == len(set(ids)) and len(ids) >= args.min_events
    matches = collect(root, "matches")
    assert matches.groupby(KEYS).size().eq(len(STAGES)).all()
    matches["common"] = matches.groupby(KEYS).matched.transform("all")
    matches.to_parquet(root / "matches.parquet", index=False)
    summary = summarize_jets(matches)
    summary.to_csv(root / "jet_summary.csv", index=False)
    met = collect(root, "met")
    met.to_parquet(root / "met.parquet", index=False)
    met_summary = summarize_met(met)
    met_summary.to_csv(root / "met_summary.csv", index=False)
    paired_changes(matches, met, root)
    draw_jets(matches, root)
    draw_kinematics(matches, root)
    draw_eta(matches, root, args.legacy_root)
    draw_met(met, root)
    compare_previous(matches, met, root, args.legacy_root)
    compare_previous_common(matches, root, args.legacy_root)
    attribution(matches, collect(root, "flows"), collect(root, "atoms"), root)
    fixed = collect(root, "fixed")
    rows = []
    for keys, g in fixed[fixed.truth_eta.abs() < 2.5].groupby(
        ["sample", "view", "stage"]
    ):
        rows.append(
            dict(zip(("sample", "view", "stage"), keys))
            | dict(jets=len(g), **stats(g.response.to_numpy()))
        )
    pd.DataFrame(rows).to_csv(root / "fixed_membership_summary.csv", index=False)
    collect(root, "losses").groupby(["sample", "cause", "species"])[
        ["count", "pu_count", "scalar_pt", "projected_pt"]
    ].sum().to_csv(root / "lost_species.csv")
    groups = collect(root, "groups")
    groups.groupby("sample").agg(
        merged_groups=("group", "size"),
        material_cross_jet_fraction=("material_cross_jet", "mean"),
        mixed_hs_pu_fraction=("mixed_hs_pu", "mean"),
    ).to_csv(root / "group_summary.csv")
    accounting = collect(root, "accounting")
    accounting.to_csv(root / "accounting.csv", index=False)
    print(
        summary.query(
            "reference == 'accepted' and view == 'inclusive' and match_dr == 0.1 and region == 'central' and pt_min == 20 and scope == 'independent' and quantity == 'response'"
        )[
            [
                "sample",
                "stage",
                "references",
                "matched",
                "efficiency",
                "median",
                "sigma68",
                "mae",
            ]
        ].to_string(index=False)
    )
    print(
        met_summary.query("reference == 'accepted' and view == 'inclusive'")[
            ["sample", "stage", "magnitude_bias", "response_median", "vector_rms"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
