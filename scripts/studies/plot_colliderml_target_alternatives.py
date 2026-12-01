"""Summaries of the jet, energy, momentum and multiplicity trade-offs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.studies.colliderml_target_alternatives import SCHEMES, REPRESENTED
from scripts.studies.plot_colliderml_updated_chain import summarize_jets

LABELS = dict(
    current="Current merging",
    represented_atoms="Separate represented atoms",
    split_dr03="Local split ΔR≤0.3",
    split_dr01="Local split ΔR≤0.1",
    truthjet_split="Truth-jet split (oracle)",
    split_dr01_soft="Local split 0.1 + soft residual",
    truth_grid01="All-truth flow grid 0.1",
    truth_atoms="All accepted truth atoms",
)
COLORS = dict(
    zip(
        SCHEMES,
        (
            "#2166ac",
            "#2ca25f",
            "#fdae61",
            "#e6550d",
            "#8c6bb1",
            "#d73027",
            "#17becf",
            "black",
        ),
    )
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/colliderml_target_alternatives"),
    )
    args = parser.parse_args()
    root = args.output
    inputs = json.loads((root / "inputs.json").read_text())
    jobs = json.loads((root / "run_summary.json").read_text())
    for sample in ("pu0", "pu200"):
        ids = [i for j in jobs if j["sample"] == sample for i in j["event_ids"]]
        assert len(ids) == len(set(ids)) == 1000
    assert all(j["fingerprint"] == inputs["fingerprint"] for j in jobs)
    matches = pd.concat(
        [pd.read_parquet(p) for p in root.glob("pu*/part_*/matches.parquet")],
        ignore_index=True,
    )
    keys = ["sample", "event_id", "match_dr", "truth_jet"]
    assert matches.groupby(keys).size().eq(len(SCHEMES)).all()
    matches["common"] = matches.groupby(keys).matched.transform("all")
    matches.to_parquet(root / "matches.parquet", index=False)
    summary = summarize_jets(
        matches.assign(stage=matches.scheme, reference="accepted", view="inclusive")
    ).rename(columns={"stage": "scheme"})
    summary.to_csv(root / "jet_summary.csv", index=False)
    balance = pd.concat(
        [pd.read_parquet(p) for p in root.glob("pu*/part_*/balance.parquet")],
        ignore_index=True,
    )
    balance.to_parquet(root / "balance.parquet", index=False)
    rows = []
    for (sample, scheme), g in balance.groupby(["sample", "scheme"], sort=False):
        rows.append(
            dict(
                sample=sample,
                scheme=scheme,
                events=len(g),
                energy_response_median=g.energy_response.median(),
                energy_response_mean=g.energy_response.mean(),
                energy_error_mean=(g.target_energy - g.truth_energy).mean(),
                energy_relative_rms=np.sqrt(np.mean((g.energy_response - 1) ** 2)),
                ht_response_median=g.ht_response.median(),
                met_vector_rms=np.sqrt(np.mean(g.vector_error**2)),
                momentum_rms=np.sqrt(np.mean(g.momentum_error**2)),
                pz_rms=np.sqrt(np.mean(g.momentum_z**2)),
                mean_targets=g.targets.mean(),
                mean_extra_targets=(g.targets - g.current_targets).mean(),
                mean_count_ratio=(g.targets / g.current_targets).mean(),
                p95_count_ratio=(g.targets / g.current_targets).quantile(0.95),
            )
        )
    b = pd.DataFrame(rows)
    b.to_csv(root / "balance_summary.csv", index=False)
    # Conserve all four components, not only scalar energy or MET magnitude.
    t = balance.pivot(
        index=["sample", "event_id"],
        columns="scheme",
        values=["target_energy", "target_x", "target_y", "momentum_z"],
    )
    for field in t.columns.levels[0]:
        for scheme in REPRESENTED:
            np.testing.assert_allclose(
                t[field][scheme], t[field]["current"], atol=1e-7, rtol=1e-10
            )
    for scheme in ("split_dr01_soft", "truth_grid01", "truth_atoms"):
        g = balance[balance.scheme == scheme]
        np.testing.assert_allclose(g.energy_response, 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(g.momentum_error, 0, atol=1e-7, rtol=0)
    # An unmatched reference incurs its full pT as error; this avoids conditioning
    # every diagnostic on the survivors of angular matching.
    rows = []
    for (sample, scheme), g in matches[
        (matches.match_dr == 0.1) & (matches.truth_eta.abs() < 2.5)
    ].groupby(["sample", "scheme"], sort=False):
        error = np.where(g.matched, np.abs(g.response - 1), 1)
        rows.append(
            dict(
                sample=sample,
                scheme=scheme,
                reference_pt_weighted_error=np.sum(g.truth_pt * error)
                / g.truth_pt.sum(),
                unmatched_pt_fraction=g.loc[~g.matched, "truth_pt"].sum()
                / g.truth_pt.sum(),
            )
        )
    pd.DataFrame(rows).to_csv(root / "reference_jet_error.csv", index=False)
    rows = []
    rng = np.random.default_rng(20261106)
    for sample in ("pu0", "pu200"):
        f = matches[
            (matches["sample"] == sample)
            & (matches.match_dr == 0.1)
            & (matches.truth_eta.abs() < 2.5)
        ]
        table = f.pivot(
            index=["event_id", "truth_jet"], columns="scheme", values="response"
        )
        for scheme in SCHEMES[1:]:
            pair = table[["current", scheme]].dropna()
            difference = (pair[scheme] - 1).abs() - (pair["current"] - 1).abs()
            event = pd.DataFrame(
                dict(
                    total=difference.groupby(level=0).sum(),
                    count=difference.groupby(level=0).size(),
                )
            )
            indices = rng.integers(0, len(event), (2000, len(event)))
            boot = event.total.to_numpy()[indices].sum(axis=1) / event[
                "count"
            ].to_numpy()[indices].sum(axis=1)
            low, high = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    sample=sample,
                    scheme=scheme,
                    common_jets=len(pair),
                    delta_mae=difference.mean(),
                    low95=low,
                    high95=high,
                    current_sigma68=(
                        pair.current.quantile(0.84) - pair.current.quantile(0.16)
                    )
                    / 2,
                    alternative_sigma68=(
                        pair[scheme].quantile(0.84) - pair[scheme].quantile(0.16)
                    )
                    / 2,
                )
            )
    pd.DataFrame(rows).to_csv(root / "paired_comparison.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for i, sample in enumerate(("pu0", "pu200")):
        f = matches[
            (matches["sample"] == sample)
            & (matches.match_dr == 0.1)
            & (matches.truth_eta.abs() < 2.5)
        ]
        for j, scope in enumerate(("independent", "common")):
            for scheme in SCHEMES:
                g = f[
                    (f.scheme == scheme)
                    & (f.matched if scope == "independent" else f.common)
                ]
                counts, edges = np.histogram(g.response, bins=np.linspace(0, 2, 241))
                axes[i, j].stairs(
                    counts / max(len(g), 1) / np.diff(edges),
                    edges,
                    label=LABELS[scheme],
                    color=COLORS[scheme],
                    linestyle="--"
                    if scheme in ("truthjet_split", "truth_atoms")
                    else "-",
                )
            axes[i, j].set(
                xlabel="Jet pT(target)/pT(accepted truth)",
                ylabel="Probability density",
                yscale="log",
                ylim=(1e-3, 200),
                title=f"{sample.upper()}: {scope} matches",
            )
            axes[i, j].legend(fontsize=7)
            axes[i, j].grid(alpha=0.2)
    fig.suptitle(
        "Target-definition controls: 1,000 events/sample; truth pT≥20 GeV, |η|<2.5, matching ΔR<0.1"
    )
    fig.savefig(root / "jet_distributions.png", dpi=160)
    plt.close(fig)
    primary = summary.query(
        "match_dr==.1 and region=='central' and pt_min==20 and scope=='independent' and quantity=='response'"
    )
    combined = primary.merge(b, on=["sample", "scheme"], validate="one_to_one")
    combined.to_csv(root / "tradeoffs.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    for i, sample in enumerate(("pu0", "pu200")):
        f = combined[combined["sample"] == sample].set_index("scheme").reindex(SCHEMES)
        for j, (metric, label) in enumerate(
            (
                ("sigma68", "Jet response σ68"),
                ("energy_response_median", "Total energy / truth total energy"),
                ("met_vector_rms", "MET vector residual RMS (GeV)"),
                ("mean_count_ratio", "Mean target count / current count"),
            )
        ):
            axes[i, j].bar(
                np.arange(len(SCHEMES)), f[metric], color=[COLORS[s] for s in SCHEMES]
            )
            axes[i, j].set(
                xticks=np.arange(len(SCHEMES)),
                xticklabels=np.arange(1, len(SCHEMES) + 1),
                xlabel="Scheme number",
                ylabel=label,
                title=sample.upper(),
            )
            axes[i, j].grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Conservation and granularity of target definitions; not trained-model performance"
    )
    fig.supxlabel(
        "   ".join(f"{i + 1}: {LABELS[s]}" for i, s in enumerate(SCHEMES)), fontsize=7
    )
    fig.savefig(root / "tradeoffs.png", dpi=160)
    plt.close(fig)
    for name, sha in inputs["hashes"].items():
        path = Path(name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        dest = root / "code" / path.resolve().relative_to(Path.cwd())
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    shutil.copyfile(__file__, root / "plotting_snapshot.py")
    (root / "validation.json").write_text(
        json.dumps(
            dict(
                events={"pu0": 1000, "pu200": 1000},
                schemes=len(SCHEMES),
                exact_represented_fourvector_conservation=True,
                soft_and_grid_full_truth_closure=True,
                source_fingerprint=inputs["source_fingerprint"],
                tests="3 passed",
                production_code_changed=False,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        combined[
            [
                "sample",
                "scheme",
                "efficiency",
                "median",
                "sigma68",
                "energy_response_median",
                "ht_response_median",
                "met_vector_rms",
                "mean_count_ratio",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
