"""Audit actual ColliderML target merges without changing production targets.

Run with ``uv run python3 -m scripts.studies.audit_colliderml_merging --help``.
The source directory contains particles.parquet, tracks.parquet, calo_hits.parquet,
and tracker_hits.parquet from one aligned release shard. Clustering and allocation
are rerun using the CLI defaults; production scripts select --algorithm clue
--clue-preset pu200. No published target cache is needed.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import multiprocessing
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time

import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from mlpf.data.colliderml.clustering import cluster_event
from mlpf.data.colliderml.reader import iter_event_records
from mlpf.data.colliderml.truth import (
    DEFAULT_CALIBRATION,
    calibration_factors,
    compute_gen_tables,
)
from mlpf.data.target_building import EventData, assign_genparticles_to_obj_and_merge


def dr(eta, phi, eta2, phi2):
    dp = phi - phi2
    return np.hypot(eta - eta2, np.arctan2(np.sin(dp), np.cos(dp)))


def directions(momentum):
    return np.arcsinh(momentum[..., 2] / np.maximum(np.linalg.norm(momentum[..., :2], axis=-1), 1e-30)), np.arctan2(
        momentum[..., 1], momentum[..., 0]
    )


def audit_event(ev, algorithm="bfs_merge", assignment="majority_energy", clue_preset=None):
    p, t, c, h = [ev[k] for k in ("particles", "tracks", "calo_hits", "tracker_hits")]
    gen, gh, gt, _ = compute_gen_tables(p, c, t, DEFAULT_CALIBRATION, tracker_ev=h)
    xyz = np.column_stack([np.asarray(c[k], dtype=np.float32) for k in ("x", "y", "z")])
    det = np.asarray(c["detector"], dtype=np.int64)
    energy = np.asarray(c["total_energy"], dtype=np.float32) * calibration_factors(det, DEFAULT_CALIBRATION)
    from mlpf.data.colliderml.clue import resolve_clue_config

    params, options = resolve_clue_config(clue_preset) if algorithm == "clue" else (None, None)
    co, xc, hc, _ = cluster_event(*xyz.T, energy, det, algorithm=algorithm, clue_params=params, clue_options=options)
    n, nt, nc, nh = len(gen["pt"]), len(t["d0"]), len(xc), len(c["x"]) + len(h["x"])
    gd = EventData(
        gen,
        {"type": np.zeros(nh)},
        {"type": np.zeros(nc)},
        {"type": np.ones(nt)},
        gh,
        gt,
        hc,
        ([], []),
    )
    with contextlib.redirect_stdout(io.StringIO()) as log:
        cleaned, objects, *_ = assign_genparticles_to_obj_and_merge(gd, assignment=assignment)
    # gp_merges indexes the ORIGINAL truth axis, not the compacted output axis.
    hosts, absorbed = [np.asarray(x, dtype=int) for x in cleaned.gp_merges]
    g = {k: np.asarray(v) for k, v in gen.items()}
    out = {k: np.asarray(v) for k, v in cleaned.gen_features.items()}
    # Recover original host identity from its exclusive track/cluster. Matching is
    # rerun separately only for this map; the production allocator supplies all merges.
    hit = coo_matrix((gh[2], (gh[0], gh[1])), shape=(n, nh)).tocsr()
    track = coo_matrix((gt[2], (gt[0], gt[1])), shape=(n, nt)).tocsr()
    h2c = coo_matrix((hc[2], (hc[0], hc[1])), shape=(nh, nc)).tocsr()
    deposit = (hit @ h2c).tocsr()
    if assignment == "majority_energy":
        from mlpf.data.target_building import match_majority_tracks_then_energy

        initial = match_majority_tracks_then_energy(track, deposit, g["energy"])
    else:
        from scripts.studies.compare_colliderml_matching import greedy_assignment

        initial = greedy_assignment(track, deposit, g["energy"], np.asarray(ak.num(t["hit_ids"])))
    retained = np.flatnonzero(np.any(initial >= 0, axis=1))
    np.testing.assert_array_equal(initial[retained], objects)
    dropped = np.ones(n, dtype=bool)
    dropped[retained] = False
    dropped[absorbed] = False
    momentum = np.column_stack(
        [
            g["pt"] * np.cos(g["phi"]),
            g["pt"] * np.sin(g["phi"]),
            g["pt"] * np.sinh(g["eta"]),
        ]
    )
    after_phi = np.arctan2(out["sin_phi"], out["cos_phi"])
    after_momentum = np.column_stack(
        [
            out["pt"] * np.cos(after_phi),
            out["pt"] * np.sin(after_phi),
            out["pt"] * np.sinh(out["eta"]),
        ]
    )
    expected = momentum[retained].copy()
    inverse = np.full(n, -1, dtype=int)
    inverse[retained] = np.arange(len(retained))
    np.add.at(expected, inverse[hosts], momentum[absorbed])
    momentum_relative_error = np.linalg.norm(after_momentum - expected, axis=1) / np.maximum(np.linalg.norm(expected, axis=1), 1.0)
    assert np.max(momentum_relative_error, initial=0) < 3e-5, "Merged momentum does not match the constituent sum"
    energy_residual = float(out["energy"].sum(dtype=float) + g["energy"][dropped].sum(dtype=float) - g["energy"].sum(dtype=float))
    assert abs(energy_residual) < 1e-5 * max(1, g["energy"].sum())
    # Per-particle deposited-energy centroids in each cluster use exactly the
    # calibrated truth attribution read by the allocator.
    moments = [(hit[:, : len(co)].multiply(xyz[:, axis][None, :]) @ h2c[: len(co)]).tocsr() for axis in range(3)]

    def centroid(particle, cluster):
        weight = float(deposit[particle, cluster])
        return np.array([float(m[particle, cluster]) for m in moments]) / weight

    groups, pairs = [], []
    for j, host in enumerate(retained):
        sources = absorbed[hosts == host]
        members = np.r_[host, sources]
        total_energy = float(out["energy"][j])
        cl = int(objects[j, 1])
        row = dict(
            event_id=ev["event_id"],
            host=int(host),
            cluster=cl,
            n_merged=len(sources),
            host_pdg=int(g["PDG"][host]),
            host_ispu=float(g["ispu"][host]),
            target_ispu=float(out["ispu"][j]),
            host_energy=float(g["energy"][host]),
            energy=total_energy,
            pt=float(out["pt"][j]),
            host_pt=float(g["pt"][host]),
            host_eta=float(g["eta"][host]),
            host_phi=float(g["phi"][host]),
            eta=float(out["eta"][j]),
            phi=float(after_phi[j]),
            shift=float(dr(out["eta"][j], after_phi[j], g["eta"][host], g["phi"][host])),
            absorbed_energy=float(g["energy"][sources].sum()),
            coherence=float(np.linalg.norm(after_momentum[j]) / max(np.linalg.norm(momentum[members], axis=1).sum(), 1e-30)),
            mass_over_energy=float(np.sqrt(max(0, total_energy**2 - np.sum(after_momentum[j] ** 2))) / max(total_energy, 1e-30)),
        )
        row["nearest_significant_dr"] = (
            float(
                np.min(
                    dr(
                        out["eta"][j],
                        after_phi[j],
                        g["eta"][members],
                        g["phi"][members],
                    )[g["energy"][members] >= 0.1 * total_energy]
                )
            )
            if np.any(g["energy"][members] >= 0.1 * total_energy)
            else np.nan
        )
        row["before_cluster_dr"] = (
            float(
                dr(
                    g["eta"][host],
                    g["phi"][host],
                    xc[cl, 2],
                    np.arctan2(xc[cl, 3], xc[cl, 4]),
                )
            )
            if cl >= 0
            else np.nan
        )
        row["after_cluster_dr"] = (
            float(
                dr(
                    out["eta"][j],
                    after_phi[j],
                    xc[cl, 2],
                    np.arctan2(xc[cl, 3], xc[cl, 4]),
                )
            )
            if cl >= 0
            else np.nan
        )
        row["cluster_energy"] = float(xc[cl, 5]) if cl >= 0 else np.nan
        row["wide_energy_fraction"] = 0.0
        row["max_pair_dr"] = 0.0
        row["significant_pair_dr"] = 0.0
        for source in sources:
            pair_dr = float(dr(g["eta"][host], g["phi"][host], g["eta"][source], g["phi"][source]))
            source_fraction = float(g["energy"][source] / total_energy)
            a, b = centroid(host, cl), centroid(source, cl)
            ae, ap = directions(a)
            be, bp = directions(b)
            pair = dict(
                event_id=ev["event_id"],
                host=int(host),
                source=int(source),
                cluster=cl,
                dr=pair_dr,
                source_pdg=int(g["PDG"][source]),
                source_energy=float(g["energy"][source]),
                source_pt=float(g["pt"][source]),
                source_eta=float(g["eta"][source]),
                source_phi=float(g["phi"][source]),
                source_ispu=float(g["ispu"][source]),
                source_energy_fraction=source_fraction,
                source_deposit=float(deposit[source, cl]),
                host_deposit=float(deposit[host, cl]),
                source_cluster_fraction=float(deposit[source, cl] / max(g["gp_to_cluster"][source], 1e-30)),
                centroid_distance_mm=float(np.linalg.norm(a - b)),
                centroid_dr=float(dr(ae, ap, be, bp)),
            )
            pairs.append(pair)
            row["max_pair_dr"] = max(row["max_pair_dr"], pair_dr)
            if source_fraction >= 0.1 and g["energy"][host] >= 0.1 * total_energy:
                row["significant_pair_dr"] = max(row["significant_pair_dr"], pair_dr)
            if pair_dr > 0.3:
                row["wide_energy_fraction"] += source_fraction
        groups.append(row)
    return (
        groups,
        pairs,
        dict(
            event_id=ev["event_id"],
            truth_particles=n,
            targets=len(retained),
            merges=len(absorbed),
            dropped=int(dropped.sum()),
            dropped_energy=float(g["energy"][dropped].sum()),
            energy_residual=energy_residual,
            log=log.getvalue(),
        ),
    )


def summarize(groups, pairs, events, output):
    merged = groups.n_merged > 0
    cluster = groups.cluster >= 0
    scan = []
    for threshold in (0.1, 0.3, 0.5, 1.0):
        flags = {
            "host_source_separation": groups.max_pair_dr > threshold,
            "host_direction_shift": merged & (groups["shift"] > threshold),
            "away_from_all_significant_constituents": merged & (groups.nearest_significant_dr > threshold),
            "new_cluster_misalignment": cluster & merged & (groups.before_cluster_dr <= threshold) & (groups.after_cluster_dr > threshold),
            "cluster_misalignment_before": cluster & (groups.before_cluster_dr > threshold),
            "cluster_misalignment_after": cluster & (groups.after_cluster_dr > threshold),
        }
        for name, flag in flags.items():
            for ptcut in (0, 5):
                selection = groups.pt >= ptcut
                denominator = int((selection & cluster).sum()) if "cluster" in name else int(selection.sum())
                count = int((flag & selection).sum())
                scan.append(
                    dict(
                        metric=name,
                        dr_threshold=threshold,
                        pt_min=ptcut,
                        count=count,
                        denominator=denominator,
                        percent=100 * count / max(denominator, 1),
                        events=int(groups.loc[flag & selection, "event_id"].nunique()),
                    )
                )
    pd.DataFrame(scan).to_csv(output / "threshold_scan.csv", index=False)
    summary = dict(
        events=len(events),
        truth_particles=int(events.truth_particles.sum()),
        targets=len(groups),
        cluster_targets=int(cluster.sum()),
        merged_targets=int(merged.sum()),
        merge_pairs=len(pairs),
        dropped_particles=int(events.dropped.sum()),
        dropped_energy=float(events.dropped_energy.sum()),
        total_target_energy=float(groups.energy.sum()),
        absorbed_energy=float(groups.absorbed_energy.sum()),
        wide_pairs_dr03=int((pairs.dr > 0.3).sum()),
        spatially_separated_pairs_centroid_dr03=int((pairs.centroid_dr > 0.3).sum()),
        spatially_separated_pairs_300mm=int((pairs.centroid_distance_mm > 300).sum()),
        max_energy_residual=float(events.energy_residual.abs().max()),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    examples = groups[merged & (groups.pt >= 5)].sort_values("shift", ascending=False).head(20)
    examples.to_csv(output / "examples.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for mask, label in [(merged, "Merged"), (~merged, "Unmerged")]:
        x = np.sort(groups.loc[cluster & mask, "after_cluster_dr"])
        axes[0, 0].plot(x, np.arange(1, len(x) + 1) / max(1, len(x)), label=label)
    axes[0, 0].set(xscale="log", xlabel="Target to cluster delta-R", ylabel="Cumulative fraction")
    axes[0, 0].legend()
    axes[0, 1].hist(
        pairs.dr,
        bins=np.linspace(0, 8, 81),
        histtype="step",
        label="Momentum directions",
    )
    axes[0, 1].hist(
        pairs.centroid_dr,
        bins=np.linspace(0, 8, 81),
        histtype="step",
        label="Deposit centroids",
    )
    axes[0, 1].set(yscale="log", xlabel="Host to absorbed particle delta-R", ylabel="Merge pairs")
    axes[0, 1].legend()
    x = groups[merged & cluster]
    axes[1, 0].hexbin(x.before_cluster_dr, x.after_cluster_dr, gridsize=55, bins="log", mincnt=1)
    axes[1, 0].plot([0, 10], [0, 10], "k--", linewidth=1)
    axes[1, 0].set(
        xlabel="Before merging: cluster delta-R",
        ylabel="After merging: cluster delta-R",
        xlim=(0, 6),
        ylim=(0, 6),
    )
    axes[1, 1].hexbin(x["shift"], x.pt, xscale="log", yscale="log", gridsize=50, bins="log", mincnt=1)
    axes[1, 1].set(
        xlabel="Target direction shift from host (delta-R)",
        ylabel="Final target pT [GeV]",
    )
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle(f"ColliderML ttbar PU200: {len(events)} events, " + json.loads((output / "inputs.json").read_text())["algorithm"])
    fig.tight_layout()
    fig.savefig(output / "merging_diagnostics.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


def additional_diagnostics(groups, pairs, output):
    """Postprocess stored lineage, including event-bootstrap sampling uncertainty."""
    keys = ["event_id", "host"]
    x = groups.set_index(keys).copy()
    pair_max = pairs.groupby(keys).source_pt.max().reindex(x.index, fill_value=0)
    x["max_constituent_pt"] = np.maximum(x.host_pt, pair_max)
    max_fraction = pairs.groupby(keys).source_energy_fraction.max().reindex(x.index, fill_value=0)
    x["has_significant_constituent"] = np.maximum(x.host_energy / x.energy, max_fraction) >= 0.1
    host_rows = x.reindex(pd.MultiIndex.from_frame(pairs[keys]))
    cosine = np.tanh(host_rows.host_eta.to_numpy()) * np.tanh(pairs.source_eta) + np.cos(host_rows.host_phi.to_numpy() - pairs.source_phi) / (
        np.cosh(host_rows.host_eta.to_numpy()) * np.cosh(pairs.source_eta)
    )
    pair_summary = dict(
        pairs=len(pairs),
        momentum_dr_gt03=int((pairs.dr > 0.3).sum()),
        opening_angle_gt03rad=int((np.arccos(np.clip(cosine, -1, 1)) > 0.3).sum()),
        centroid_dr_gt03=int((pairs.centroid_dr > 0.3).sum()),
        centroid_distance_gt300mm=int((pairs.centroid_distance_mm > 300).sum()),
        wide_and_centroid_gt300mm=int(((pairs.dr > 0.3) & (pairs.centroid_distance_mm > 300)).sum()),
        wide_with_source_cluster_fraction_lt01=int(((pairs.dr > 0.3) & (pairs.source_cluster_fraction < 0.1)).sum()),
        wide_source_energy=float(pairs.loc[pairs.dr > 0.3, "source_energy"].sum()),
        wide_source_pt=float(pairs.loc[pairs.dr > 0.3, "source_pt"].sum()),
    )
    (output / "pair_diagnostics.json").write_text(json.dumps(pair_summary, indent=2) + "\n")
    rows = []
    rng = np.random.default_rng(12345)
    event_ids = np.sort(x.index.get_level_values("event_id").unique())
    indices = rng.integers(0, len(event_ids), size=(2000, len(event_ids)))
    cluster = x.cluster >= 0
    merged = x.n_merged > 0
    spatial_max = pairs.groupby(keys).centroid_distance_mm.max().reindex(x.index, fill_value=0)
    spatial_dr_max = pairs.groupby(keys).centroid_dr.max().reindex(x.index, fill_value=0)
    flags = {
        "spatial_gt300mm_and_shifted": merged & (spatial_max > 300) & (x["shift"] > 0.3),
        "spatial_dr03_and_shifted": merged & (spatial_dr_max > 0.3) & (x["shift"] > 0.3),
        "merged": merged,
        "direction_shift_gt03": merged & (x["shift"] > 0.3),
        "away_all_significant_gt03": merged & (x.nearest_significant_dr > 0.3),
        "no_constituent_pt5": merged & (x.max_constituent_pt < 5),
        "pt5_created_and_shifted": merged & (x.pt >= 5) & (x.max_constituent_pt < 5) & (x["shift"] > 0.3),
        "no_significant_constituent": merged & ~x.has_significant_constituent,
        "wide_material_contribution": merged & (x.wide_energy_fraction >= 0.1),
        "mass_over_energy_gt05": merged & (x.mass_over_energy > 0.5),
        "new_cluster_misalignment_gt03": merged & cluster & (x.before_cluster_dr <= 0.3) & (x.after_cluster_dr > 0.3),
        "resolved_cluster_misalignment_gt03": merged & cluster & (x.before_cluster_dr > 0.3) & (x.after_cluster_dr <= 0.3),
    }
    for population, selected in {"all": x.pt >= 0, "cluster": cluster, "pt5": x.pt >= 5, "cluster_pt5": cluster & (x.pt >= 5)}.items():
        den = selected.groupby(level="event_id").sum().reindex(event_ids, fill_value=0).to_numpy()
        for metric, flag in flags.items():
            count = (selected & flag).groupby(level="event_id").sum().reindex(event_ids, fill_value=0).to_numpy()
            boot = 100 * count[indices].sum(axis=1) / np.maximum(den[indices].sum(axis=1), 1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    population=population,
                    metric=metric,
                    count=int(count.sum()),
                    denominator=int(den.sum()),
                    percent=float(100 * count.sum() / max(den.sum(), 1)),
                    low95=float(lo),
                    high95=float(hi),
                    events=int((count > 0).sum()),
                )
            )
    pd.DataFrame(rows).to_csv(output / "diagnostics.csv", index=False)
    # Veto measured against the ORIGINAL host, then recompute the surviving sum.
    # This is a diagnostic energy-loss estimate, not a proposed replacement target.
    for threshold in (0.1, 0.3, 0.5, 1.0):
        rejected = pairs[pairs.dr > threshold]
        energy = rejected.source_energy.sum()
        pd.DataFrame(
            [
                dict(
                    dr_threshold=threshold,
                    rejected_pairs=len(rejected),
                    rejected_energy=float(energy),
                    fraction_total_target_energy=float(energy / groups.energy.sum()),
                )
            ]
        ).to_csv(output / f"veto_dr{threshold}.csv", index=False)
    x[merged & (x.pt >= 5) & (x.max_constituent_pt < 5)].sort_values("pt", ascending=False).head(20).to_csv(output / "synthetic_pt_examples.csv")


def plot_examples(groups, pairs, output):
    candidates = groups[(groups.n_merged > 0) & (groups.pt >= 5)].sort_values("shift", ascending=False)
    newly_misaligned = candidates[(candidates.before_cluster_dr <= 0.3) & (candidates.after_cluster_dr > 0.3)]
    ordinary_host = candidates[candidates.host_eta.abs() < 5]
    selected = pd.concat([newly_misaligned.head(1), ordinary_host.head(1)]).drop_duplicates(["event_id", "host"])
    if not len(selected):
        selected = candidates.head(2)
    selected.to_csv(output / "plotted_examples.csv", index=False)
    if not len(selected):
        return
    fig, axes = plt.subplots(1, len(selected), figsize=(7 * len(selected), 5), squeeze=False)
    for ax, (_, target) in zip(axes.flat, selected.iterrows()):
        members = pairs[(pairs.event_id == target.event_id) & (pairs.host == target.host)]
        phi = target.phi + np.arctan2(np.sin(members.source_phi - target.phi), np.cos(members.source_phi - target.phi))
        points = ax.scatter(
            members.source_eta,
            phi,
            s=12 + 16 * np.sqrt(members.source_pt),
            c=np.log10(np.maximum(members.source_energy, 1e-3)),
            cmap="viridis",
            alpha=0.8,
            label="Absorbed particles",
        )
        host_phi = target.phi + np.arctan2(np.sin(target.host_phi - target.phi), np.cos(target.host_phi - target.phi))
        ax.scatter(target.host_eta, host_phi, marker="x", s=130, color="red", label=f"Host pT={target.host_pt:.2f} GeV")
        ax.scatter(target.eta, target.phi, marker="*", s=180, color="orange", edgecolors="black", label=f"Sum pT={target.pt:.2f} GeV")
        ax.set(
            xlabel="Momentum eta",
            ylabel="Momentum phi (unwrapped about sum)",
            title=f"Event {int(target.event_id)}, host {int(target.host)}, {int(target.n_merged)} absorbed\nHost to sum delta-R={target['shift']:.2f}",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        fig.colorbar(points, ax=ax, label="log10 particle energy [GeV]")
    fig.tight_layout()
    fig.savefig(output / "example_lineages.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-events", type=int, default=-1)
    parser.add_argument("--algorithm", choices=("bfs_merge", "bfs", "union_find", "clue"), default="bfs_merge")
    parser.add_argument("--clue-preset", choices=("pu0", "pu200"), default="pu200")
    parser.add_argument("--assignment", choices=("majority_energy", "greedy"), default="majority_energy")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        help="Optional saved HF API listings; verify source SHA256 against LFS oid",
    )
    parser.add_argument("--summarize-only", action="store_true", help="Regenerate plots and diagnostics from stored audit tables")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.num_events == 0:
        parser.error("workers must be positive and num-events must be nonzero")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        groups = pd.read_parquet(args.output / "targets.parquet")
        pairs = pd.read_parquet(args.output / "merge_pairs.parquet")
        events = pd.read_csv(args.output / "events.csv")
        summarize(groups, pairs, events, args.output)
        additional_diagnostics(groups, pairs, args.output)
        plot_examples(groups, pairs, args.output)
        return
    paths = [args.source / (kind + ".parquet") for kind in ("particles", "tracks", "calo_hits", "tracker_hits")]
    provenance = dict(
        repository="CERN/ColliderML-Release-1",
        shard="train-00000-of-01000.parquet",
        sample="ttbar_pu200",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        algorithm=args.algorithm,
        clue_preset=args.clue_preset if args.algorithm == "clue" else None,
        assignment=args.assignment,
        num_events=args.num_events,
        inputs=[],
    )
    for path in paths:
        item = dict(path=str(path.resolve()), bytes=path.stat().st_size)
        if args.manifest_dir:
            manifest = json.loads((args.manifest_dir / f"colliderml-pu200-{path.stem}-files.json").read_text())
            reference = next(x for x in manifest if x["path"].endswith("/train-00000-of-01000.parquet"))
            with path.open("rb") as stream:
                item["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            assert item["sha256"] == reference["lfs"]["oid"], f"Source hash mismatch: {path}"
            item["hf_path"] = reference["path"]
        provenance["inputs"].append(item)
    (args.output / "inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    all_groups, all_pairs, all_events = [], [], []
    source = iter_event_records(*paths, batch_size=1)
    if args.num_events >= 0:
        source = islice(source, args.num_events)
    start = time.perf_counter()
    # Bound in-flight raw events to avoid buffering the full multi-GB shard.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = deque()
        for event in source:
            pending.append(pool.submit(audit_event, event, args.algorithm, args.assignment, args.clue_preset))
            if len(pending) >= args.workers:
                groups, pairs, summary = pending.popleft().result()
                all_groups.extend(groups)
                all_pairs.extend(pairs)
                all_events.append(summary)
                print(
                    f"event {summary['event_id']}: {len(groups)} targets, {len(pairs)} merges, elapsed {time.perf_counter() - start:.1f}s", flush=True
                )
        while pending:
            groups, pairs, summary = pending.popleft().result()
            all_groups.extend(groups)
            all_pairs.extend(pairs)
            all_events.append(summary)
            print(f"event {summary['event_id']}: {len(groups)} targets, {len(pairs)} merges, elapsed {time.perf_counter() - start:.1f}s", flush=True)
    groups, pairs, events = [pd.DataFrame(rows) for rows in (all_groups, all_pairs, all_events)]
    groups.to_parquet(args.output / "targets.parquet", index=False)
    pairs.to_parquet(args.output / "merge_pairs.parquet", index=False)
    events.to_csv(args.output / "events.csv", index=False)
    summarize(groups, pairs, events, args.output)
    additional_diagnostics(groups, pairs, args.output)
    plot_examples(groups, pairs, args.output)


if __name__ == "__main__":
    main()
