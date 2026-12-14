"""Compare merge compatibility rules at fixed ColliderML clustering and assignment.

Requires the lineage tables from audit_colliderml_merging. Reconstructs targets
after accepting/rejecting each original host/source merge. Rejected particles
are explicitly counted as lost energy; they are not reassigned to other hosts.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
import multiprocessing
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from mlpf.data.colliderml.clue import resolve_clue_config
from mlpf.data.colliderml.clustering import cluster_event
from mlpf.data.colliderml.reader import iter_event_records
from mlpf.data.colliderml.truth import DEFAULT_CALIBRATION, calibration_factors, compute_gen_tables
from scripts.studies.audit_colliderml_merging import directions, dr


def overlap_coefficient(ids_a, weights_a, ids_b, weights_b):
    """Overlap of unit-normalized energy distributions on exact shared hit IDs.

    Returns the sum of minima (0 disjoint, 1 identical) and the smaller of the
    two fractions deposited on hits that both particles contribute to.
    """
    _, ia, ib = np.intersect1d(ids_a, ids_b, assume_unique=True, return_indices=True)
    if not len(ia):
        return 0.0, 0.0
    a = weights_a[ia] / weights_a.sum()
    b = weights_b[ib] / weights_b.sum()
    return float(np.minimum(a, b).sum()), float(min(a.sum(), b.sum()))


def extract_event(event, pairs, algorithm, preset):
    """Rebuild only the information missing from the original merge audit."""
    g, gh, _, _ = compute_gen_tables(event["particles"], event["calo_hits"], event["tracks"], DEFAULT_CALIBRATION, tracker_ev=event["tracker_hits"])
    c = event["calo_hits"]
    xyz = np.column_stack([np.asarray(c[k], dtype=np.float32) for k in ("x", "y", "z")])
    det = np.asarray(c["detector"], dtype=np.int64)
    energy = np.asarray(c["total_energy"], dtype=np.float32) * calibration_factors(det, DEFAULT_CALIBRATION)
    params, options = resolve_clue_config(preset) if algorithm == "clue" else (None, None)
    cluster_of, xc, _, _ = cluster_event(*xyz.T, energy, det, algorithm=algorithm, clue_params=params, clue_options=options)
    n_hits = len(c["x"]) + len(event["tracker_hits"]["x"])
    hit = coo_matrix((gh[2], (gh[0], gh[1])), shape=(len(g["pt"]), n_hits)).tocsr()
    hit.eliminate_zeros()
    hit.sort_indices()
    # Assert the original lineage indexes the same selected truth and clusters.
    np.testing.assert_allclose(np.asarray(g["pt"])[pairs.source], pairs.source_pt, rtol=1e-6)
    cache = {}

    def distribution(particle, cluster):
        key = (particle, cluster)
        if key not in cache:
            lo, hi = hit.indptr[particle : particle + 2]
            ids, weights = hit.indices[lo:hi], hit.data[lo:hi]
            mask = ids < len(cluster_of)
            ids, weights = ids[mask], weights[mask]
            mask = cluster_of[ids] == cluster
            cache[key] = ids[mask], weights[mask].astype(float)
        return cache[key]

    result = []
    for pair in pairs.itertuples(index=False):
        hi, hw = distribution(pair.host, pair.cluster)
        si, sw = distribution(pair.source, pair.cluster)
        np.testing.assert_allclose([hw.sum(), sw.sum()], [pair.host_deposit, pair.source_deposit], rtol=2e-5, atol=1e-6)
        overlap, coverage = overlap_coefficient(hi, hw, si, sw)
        result.append(
            dict(
                event_id=event["event_id"],
                host=pair.host,
                source=pair.source,
                overlap=overlap,
                shared_support=coverage,
                host_cluster_fraction=float(hw.sum() / np.asarray(g["gp_to_cluster"])[pair.host]),
                host_cluster_share=float(hw.sum() / xc[pair.cluster, 5]),
                source_cluster_share=float(sw.sum() / xc[pair.cluster, 5]),
                cluster_eta=float(xc[pair.cluster, 2]),
                cluster_phi=float(np.arctan2(xc[pair.cluster, 3], xc[pair.cluster, 4])),
            )
        )
    return pd.DataFrame(result)


def extract(source, audit, output, workers):
    provenance = json.loads((audit / "inputs.json").read_text())
    pairs = pd.read_parquet(audit / "merge_pairs.parquet")
    by_event = dict(tuple(pairs.groupby("event_id")))
    paths = [source / (kind + ".parquet") for kind in ("particles", "tracks", "calo_hits", "tracker_hits")]
    pending, results = deque(), []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for event in iter_event_records(*paths, batch_size=1):
            if event["event_id"] not in by_event:
                continue
            pending.append(pool.submit(extract_event, event, by_event[event["event_id"]], provenance["algorithm"], provenance["clue_preset"]))
            if len(pending) >= workers:
                result = pending.popleft().result()
                results.append(result)
                print(f"Overlap event {result.event_id.iloc[0]}: {len(result)} pairs; elapsed {time.perf_counter() - start:.1f}s", flush=True)
        while pending:
            results.append(pending.popleft().result())
    pd.concat(results, ignore_index=True).to_parquet(output / "overlaps.parquet", index=False)


def rules(p):
    """All decisions refer to the original exclusive host; no transitive chaining."""
    result = {"unconditional": np.ones(len(p), dtype=bool), "no_merges": np.zeros(len(p), dtype=bool)}
    for threshold in (0.1, 0.25, 0.5):
        result[f"hit_overlap_ge{threshold}"] = p.overlap >= threshold
    result["shared_support_ge0.25"] = p.shared_support >= 0.25
    result["both_contained_ge0.5"] = (p.source_cluster_fraction >= 0.5) & (p.host_cluster_fraction >= 0.5)
    result["both_cluster_share_ge0.1"] = (p.source_cluster_share >= 0.1) & (p.host_cluster_share >= 0.1)
    for threshold in (0.1, 0.2, 0.3):
        result[f"centroid_dr_lt{threshold}"] = p.centroid_dr < threshold
    for threshold in (100, 200, 300):
        result[f"centroid_mm_lt{threshold}"] = p.centroid_distance_mm < threshold
    for threshold in (0.1, 0.3):
        result[f"momentum_dr_lt{threshold}"] = p.dr < threshold
    result["overlap25_or_centroid01"] = (p.overlap >= 0.25) | (p.centroid_dr < 0.1)
    result["overlap25_and_momentum03"] = (p.overlap >= 0.25) & (p.dr < 0.3)
    result["centroid01_and_momentum03"] = (p.centroid_dr < 0.1) & (p.dr < 0.3)
    return {k: np.asarray(v, dtype=bool) for k, v in result.items()}


def compare(audit, output):
    groups = pd.read_parquet(audit / "targets.parquet").sort_values(["event_id", "host"]).reset_index(drop=True)
    pairs = pd.read_parquet(audit / "merge_pairs.parquet").merge(
        pd.read_parquet(output / "overlaps.parquet"), on=["event_id", "host", "source"], validate="one_to_one"
    )
    assert len(pairs) == int(groups.n_merged.sum())
    idx = pd.MultiIndex.from_frame(groups[["event_id", "host"]]).get_indexer(pd.MultiIndex.from_frame(pairs[["event_id", "host"]]))
    assert (idx >= 0).all()
    hpt, heta, hphi, he = [groups[k].to_numpy(dtype=float) for k in ("host_pt", "host_eta", "host_phi", "host_energy")]
    spt, seta, sphi, se = [pairs[k].to_numpy(dtype=float) for k in ("source_pt", "source_eta", "source_phi", "source_energy")]
    hp = np.column_stack([hpt * np.cos(hphi), hpt * np.sin(hphi), hpt * np.sinh(heta)])
    sp = np.column_stack([spt * np.cos(sphi), spt * np.sin(sphi), spt * np.sinh(seta)])
    cluster_eta, cluster_phi = np.full(len(groups), np.nan), np.full(len(groups), np.nan)
    cluster_eta[idx], cluster_phi[idx] = pairs.cluster_eta, pairs.cluster_phi
    baseline_high = groups.pt.to_numpy() >= 5
    baseline_good = pairs.dr.to_numpy() < 0.1
    pair_event_idx = np.searchsorted(np.unique(groups.event_id), pairs.event_id.to_numpy())
    total_scalar_pt = hpt.sum() + spt.sum()
    total_energy = groups.energy.sum()
    total_hs_energy = float((he * (1 - groups.host_ispu)).sum() + (se * (1 - pairs.source_ispu)).sum())
    event_ids, event_idx = np.unique(groups.event_id, return_inverse=True)
    rows, event_rows = [], []
    diagnostic_targets = []
    for name, accept in rules(pairs).items():
        momentum, e = hp.copy(), he.copy()
        np.add.at(momentum, idx[accept], sp[accept])
        np.add.at(e, idx[accept], se[accept])
        eta, phi = directions(momentum)
        pt = np.linalg.norm(momentum[:, :2], axis=1)
        shift = dr(eta, phi, heta, hphi)
        near = np.where(he >= 0.1 * e, shift, np.inf)
        significant = accept & (se >= 0.1 * e[idx])
        np.minimum.at(near, idx[significant], dr(eta[idx[significant]], phi[idx[significant]], seta[significant], sphi[significant]))
        away = np.isfinite(near) & (near > 0.3)
        post_cluster = dr(eta, phi, cluster_eta, cluster_phi)
        post_cluster = np.where(np.isfinite(post_cluster), post_cluster, groups.before_cluster_dr.to_numpy())
        newly_bad = (groups.before_cluster_dr.to_numpy() <= 0.3) & (post_cluster > 0.3)
        lost = se[~accept].sum()
        assert abs(e.sum() + lost - total_energy) < 1e-6 * total_energy
        if name == "unconditional":
            np.testing.assert_allclose(pt, groups.pt, rtol=3e-5, atol=1e-4)
            np.testing.assert_allclose(shift, groups["shift"], rtol=1e-3, atol=1e-4)
        counts = np.bincount(idx[accept], minlength=len(groups))
        rejected_px = np.bincount(pair_event_idx[~accept], weights=sp[~accept, 0], minlength=len(event_ids))
        rejected_py = np.bincount(pair_event_idx[~accept], weights=sp[~accept, 1], minlength=len(event_ids))
        missing_pt = np.hypot(rejected_px, rejected_py)
        row = dict(
            rule=name,
            rejected_scalar_pt_pct=float(100 * spt[~accept].sum() / total_scalar_pt),
            event_vector_pt_loss_median=float(np.median(missing_pt)),
            event_vector_pt_loss_p90=float(np.quantile(missing_pt, 0.9)),
            accepted_pairs=int(accept.sum()),
            accepted_pair_pct=100 * accept.mean(),
            rejected_energy=float(lost),
            rejected_energy_pct=100 * lost / total_energy,
            rejected_hs_energy_pct=100 * float((se[~accept] * (1 - pairs.source_ispu.to_numpy()[~accept])).sum()) / total_hs_energy,
            good_pair_retention_pct=100 * (accept & baseline_good).sum() / baseline_good.sum(),
            misaligned_fixed_pt5=int(((post_cluster > 0.3) & baseline_high).sum()),
            shifted_all=int((shift > 0.3).sum()),
            shifted_fixed_pt5=int(((shift > 0.3) & baseline_high).sum()),
            away_fixed_pt5=int((away & baseline_high).sum()),
            newly_bad_fixed_pt5=int((newly_bad & baseline_high).sum()),
            final_pt5=int((pt >= 5).sum()),
            shifted_own_pt5=int(((shift > 0.3) & (pt >= 5)).sum()),
            remaining_pt5_baseline=int(((pt >= 5) & baseline_high).sum()),
            merged_targets=int((counts > 0).sum()),
            median_shift_fixed_pt5=float(np.median(shift[baseline_high])),
        )
        rows.append(row)
        for j, event_id in enumerate(event_ids):
            mask = event_idx == j
            pair_mask = pairs.event_id.to_numpy() == event_id
            event_rows.append(
                dict(
                    rule=name,
                    event_id=int(event_id),
                    shifted_fixed_pt5=int(((shift > 0.3) & baseline_high & mask).sum()),
                    baseline_pt5=int((baseline_high & mask).sum()),
                    rejected_energy=float(se[pair_mask & ~accept].sum()),
                    baseline_energy=float(groups.energy.to_numpy()[mask].sum()),
                )
            )
        examples = ((groups.event_id == 14) & (groups.host == 7822)) | ((groups.event_id == 98) & (groups.host == 11646))
        for j in np.flatnonzero(examples):
            diagnostic_targets.append(
                dict(
                    rule=name,
                    event_id=int(groups.event_id.iloc[j]),
                    host=int(groups.host.iloc[j]),
                    pt=float(pt[j]),
                    energy=float(e[j]),
                    shift=float(shift[j]),
                    cluster_dr=float(post_cluster[j]),
                    accepted=int(counts[j]),
                )
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "comparison.csv", index=False)
    events = pd.DataFrame(event_rows)
    events.to_csv(output / "events.csv", index=False)
    rng = np.random.default_rng(12345)
    resamples = rng.integers(0, len(event_ids), (2000, len(event_ids)))
    baseline = events[events.rule == "unconditional"].sort_values("event_id")
    ci = []
    for name, ev in events.groupby("rule", sort=False):
        ev = ev.sort_values("event_id")
        den = ev.baseline_pt5.to_numpy()[resamples].sum(axis=1)
        rate = 100 * ev.shifted_fixed_pt5.to_numpy()[resamples].sum(axis=1) / den
        delta = 100 * (ev.shifted_fixed_pt5.to_numpy() - baseline.shifted_fixed_pt5.to_numpy())[resamples].sum(axis=1) / den
        energy = 100 * ev.rejected_energy.to_numpy()[resamples].sum(axis=1) / ev.baseline_energy.to_numpy()[resamples].sum(axis=1)
        lo, hi = np.quantile(rate, [0.025, 0.975])
        dlo, dhi = np.quantile(delta, [0.025, 0.975])
        elo, ehi = np.quantile(energy, [0.025, 0.975])
        ci.append(
            dict(
                rule=name,
                shifted_pct=100 * ev.shifted_fixed_pt5.sum() / ev.baseline_pt5.sum(),
                shifted_low95=float(lo),
                shifted_high95=float(hi),
                paired_delta_low95=float(dlo),
                paired_delta_high95=float(dhi),
                energy_low95=float(elo),
                energy_high95=float(ehi),
            )
        )
    pd.DataFrame(ci).to_csv(output / "bootstrap.csv", index=False)
    pd.DataFrame(diagnostic_targets).to_csv(output / "examples.csv", index=False)
    pairs.to_parquet(output / "pair_metrics.parquet", index=False)
    print(summary.to_string(index=False), flush=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    labels = {
        "unconditional": "Unconditional",
        "no_merges": "No merges",
        "hit_overlap_ge0.25": "Hit overlap >=25%",
        "hit_overlap_ge0.1": "Hit overlap >=10%",
        "both_contained_ge0.5": "Both contained >=50%",
        "centroid_dr_lt0.1": "Centroid dR <0.1",
        "centroid_mm_lt200": "Centroid distance <200mm",
        "momentum_dr_lt0.3": "Momentum dR <0.3",
    }
    for row in summary.itertuples(index=False):
        if row.rule not in labels:
            continue
        ax.scatter(row.rejected_energy_pct, row.shifted_fixed_pt5, s=55, label=labels[row.rule])
    ax.set(
        xlabel="Rejected truth energy [% of original target energy]",
        ylabel="Targets shifted by delta-R >0.3 (fixed original pT >=5 GeV cohort)",
        title=f"Merge gates: {len(event_ids)} ttbar PU200 events, CLUE PU200, fixed input assignment",
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "tradeoff.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/tmp/colliderml-original-pu200"))
    parser.add_argument("--audit", type=Path, default=Path("experiments/colliderml_merging_pu200_clue"))
    parser.add_argument("--output", type=Path, default=Path("experiments/colliderml_merge_gates"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "inputs.json").write_text(
        json.dumps(
            dict(
                audit=str(args.audit.resolve()),
                source=str(args.source.resolve()),
                audit_inputs=json.loads((args.audit / "inputs.json").read_text()),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                fixed_assignment=True,
                rejected_particle_policy="drop with explicit energy accounting; no rematching",
            ),
            indent=2,
        )
        + "\n"
    )
    if not args.compare_only:
        extract(args.source, args.audit, args.output, args.workers)
    compare(args.audit, args.output)


if __name__ == "__main__":
    main()
