"""Exact particle-sum MET for the completed ColliderML merge/jet sample.

Rebuild only truth, clustering and exclusive matching. Infer merge lineage with
the allocator's largest-deposit rule, validating against saved accounting for
every event; fall back to the production allocator if a numerical tie differs.
No jet pT or eta selection is applied to the MET sum.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from mlpf.data.colliderml.clue import resolve_clue_config
from mlpf.data.colliderml.clustering import cluster_event
from mlpf.data.colliderml.reader import iter_event_records
from mlpf.data.colliderml.truth import DEFAULT_CALIBRATION, calibration_factors, compute_gen_tables
from mlpf.data.target_building import EventData, _segment_argmax_first, assign_genparticles_to_obj_and_merge, match_majority_tracks_then_energy
from scripts.studies.colliderml_merge_jet_response import RULES, p4, reconstruct_targets


def infer_merges(assignment, deposit):
    """Original-axis host/source indices; ties choose the lowest cluster ID."""
    deposit = deposit.tocsr(copy=True)
    deposit.eliminate_zeros()
    deposit.sort_indices()
    owner = np.full(deposit.shape[1], -1, dtype=int)
    assigned = np.flatnonzero(assignment[:, 1] >= 0)
    owner[assignment[assigned, 1]] = assigned
    best = np.full(deposit.shape[0], -1, dtype=np.int32)
    _segment_argmax_first(deposit.indptr, deposit.indices, deposit.data, deposit.shape[1], best)
    sources = np.flatnonzero(~np.any(assignment >= 0, axis=1) & (best >= 0))
    hosts = owner[best[sources]]
    valid = hosts >= 0
    return hosts[valid], sources[valid]


def met_metrics(target, truth):
    """Missing transverse vectors, magnitude residual, and truth-axis projections."""
    target, truth = np.asarray(target, dtype=float), np.asarray(truth, dtype=float)
    tm, gm = float(np.linalg.norm(target)), float(np.linalg.norm(truth))
    residual = target - truth
    parallel = float(residual @ truth / gm) if gm > 0 else np.nan
    perpendicular = float((-residual[0] * truth[1] + residual[1] * truth[0]) / gm) if gm > 0 else np.nan
    dphi = float(np.arctan2(target[1], target[0]) - np.arctan2(truth[1], truth[0]))
    dphi = float(np.arctan2(np.sin(dphi), np.cos(dphi)))
    return dict(
        target_met_x=float(target[0]),
        target_met_y=float(target[1]),
        target_met=tm,
        truth_met_x=float(truth[0]),
        truth_met_y=float(truth[1]),
        truth_met=gm,
        delta_x=float(residual[0]),
        delta_y=float(residual[1]),
        delta_met=tm - gm,
        vector_error=float(np.linalg.norm(residual)),
        parallel_residual=parallel,
        perpendicular_residual=perpendicular,
        magnitude_response=tm / gm if gm >= 20 else np.nan,
        parallel_response=1 + parallel / gm if gm >= 20 else np.nan,
        delta_phi=dphi if gm >= 20 and tm > 0 else np.nan,
    )


def process_event(event, accounting, expected_lineage=None):
    gen, gh, gt, ref = compute_gen_tables(
        event["particles"], event["calo_hits"], event["tracks"], DEFAULT_CALIBRATION, tracker_ev=event["tracker_hits"]
    )
    c = event["calo_hits"]
    xyz = [np.asarray(c[k], dtype=np.float32) for k in ("x", "y", "z")]
    det = np.asarray(c["detector"], dtype=np.int64)
    energy = np.asarray(c["total_energy"], dtype=np.float32) * calibration_factors(det, DEFAULT_CALIBRATION)
    params, options = resolve_clue_config("pu200")
    _, xc, hc, _ = cluster_event(*xyz, energy, det, algorithm="clue", clue_params=params, clue_options=options)
    n, nt, nh, nc = len(gen["pt"]), len(event["tracks"]["d0"]), len(c["x"]) + len(event["tracker_hits"]["x"]), len(xc)
    hit = coo_matrix((gh[2], (gh[0], gh[1])), shape=(n, nh)).tocsr()
    track = coo_matrix((gt[2], (gt[0], gt[1])), shape=(n, nt)).tocsr()
    h2c = coo_matrix((hc[2], (hc[0], hc[1])), shape=(nh, nc)).tocsr()
    deposit = hit @ h2c
    assignment = match_majority_tracks_then_energy(track, deposit, np.asarray(gen["energy"]))
    retained = np.flatnonzero(np.any(assignment >= 0, axis=1))
    hosts, sources = infer_merges(assignment, deposit)
    original, truth = p4(gen), p4(ref)
    ispu, ref_ispu = np.asarray(gen["ispu"], dtype=float), np.asarray(ref["ispu"], dtype=float)
    old = accounting.set_index("rule")

    def rebuild(hosts, sources):
        eta, phi = np.asarray(gen["eta"], dtype=float), np.asarray(gen["phi"], dtype=float)
        dp = phi[sources] - phi[hosts]
        close = np.hypot(eta[sources] - eta[hosts], np.arctan2(np.sin(dp), np.cos(dp))) < 0.3
        masks = (np.ones(len(sources), dtype=bool), close, np.zeros(len(sources), dtype=bool))
        rows = []
        for rule, mask in zip(RULES, masks):
            targets, hs, rejected = reconstruct_targets(original, retained, hosts, sources, mask, ispu)
            target_met = -targets[:, :2].sum(axis=0)
            np.testing.assert_allclose(np.linalg.norm(target_met), old.loc[rule, "target_met"], rtol=1e-8, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(rejected[:, :2].sum(axis=0)), old.loc[rule, "rejected_vector_pt"], rtol=1e-8, atol=1e-6)
            assert int(mask.sum()) == old.loc[rule, "accepted_merges"]
            np.testing.assert_allclose(targets[:, 3].sum(), old.loc[rule, "target_energy"], rtol=1e-10, atol=1e-6)
            for view, target, reference in (
                ("inclusive", target_met, -truth[:, :2].sum(axis=0)),
                ("hardscatter_reference", target_met, -truth[ref_ispu == 0, :2].sum(axis=0)),
                ("oracle_hardscatter", -hs[:, :2].sum(axis=0), -truth[ref_ispu == 0, :2].sum(axis=0)),
            ):
                rows.append(dict(event_id=int(event["event_id"]), rule=rule, view=view, **met_metrics(target, reference)))
        return rows

    fallback = False
    try:
        if expected_lineage is not None:
            np.testing.assert_array_equal(np.column_stack([hosts, sources]), expected_lineage)
        rows = rebuild(hosts, sources)
    except AssertionError:
        # Sparse float32 accumulation can occasionally change the largest-deposit
        # tie. The production allocator is authoritative in that case.
        gd = EventData(gen, {"type": np.zeros(nh)}, {"type": np.zeros(nc)}, {"type": np.ones(nt)}, gh, gt, hc, ([], []))
        with contextlib.redirect_stdout(io.StringIO()):
            cleaned, *_ = assign_genparticles_to_obj_and_merge(gd, input_assignment=assignment)
        hosts, sources = [np.asarray(a, dtype=int) for a in cleaned.gp_merges]
        if expected_lineage is not None:
            np.testing.assert_array_equal(np.column_stack([hosts, sources]), expected_lineage)
        rows = rebuild(hosts, sources)
        fallback = True
    np.testing.assert_allclose(np.linalg.norm(truth[:, :2].sum(axis=0)), old.loc["current", "truth_met"], rtol=1e-10, atol=1e-6)
    # A merger changes grouping but cannot change the global vector sum.
    removed = np.ones(n, dtype=bool)
    removed[retained] = False
    removed[sources] = False
    current = next(r for r in rows if r["view"] == "inclusive" and r["rule"] == "current")
    expected = -original[~removed, :2].sum(axis=0)
    np.testing.assert_allclose([current["target_met_x"], current["target_met_y"]], expected, atol=1e-8, rtol=1e-9)
    return rows, fallback


def process_shard(task):
    source, jet_output, output, shard, code_hash, cap = task
    out = Path(output) / f"shard_{shard:05d}.parquet"
    done = out.with_suffix(".json")
    if out.exists() and done.exists() and json.loads(done.read_text()).get("code_hash") == code_hash:
        return json.loads(done.read_text())
    accounting = pd.read_parquet(Path(jet_output) / f"shard_{shard:05d}" / "accounting.parquet")
    by_event = dict(tuple(accounting.groupby("event_id")))
    lineage = None
    audit = Path("experiments/colliderml_merging_pu200_clue/merge_pairs.parquet")
    if shard == 0 and audit.exists():
        lineage = {int(e): g[["host", "source"]].sort_values("source").to_numpy() for e, g in pd.read_parquet(audit).groupby("event_id")}
    paths = [Path(source) / f"shard_{shard:05d}" / f"{obj}.parquet" for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    all_rows, fallbacks, event_ids = [], 0, []
    start = time.perf_counter()
    for index, event in enumerate(iter_event_records(*paths, batch_size=1)):
        if cap > 0 and index >= cap:
            break
        rows, fallback = process_event(event, by_event[event["event_id"]], lineage.get(event["event_id"]) if lineage is not None else None)
        all_rows.extend(rows)
        fallbacks += int(fallback)
        event_ids.append(int(event["event_id"]))
        if index % 20 == 0 or index == 99:
            print(f"MET shard {shard:02d}: {index + 1} events; elapsed {time.perf_counter() - start:.1f}s", flush=True)
    pd.DataFrame(all_rows).assign(shard=shard).to_parquet(out, index=False)
    result = dict(
        shard=shard,
        events=len(event_ids),
        event_ids=event_ids,
        code_hash=code_hash,
        production_fallbacks=fallbacks,
        elapsed_seconds=time.perf_counter() - start,
    )
    done.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/tmp/colliderml-jet-response-source"))
    parser.add_argument("--jet-output", type=Path, default=Path("experiments/colliderml_merge_jet_response"))
    parser.add_argument("--output", type=Path, default=Path("experiments/colliderml_merge_met"))
    parser.add_argument("--shards", type=int, default=11)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--events-per-shard", type=int, default=-1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output / "inputs.json").write_text(
        json.dumps(
            dict(
                code_hash=code_hash,
                jet_study=str(args.jet_output.resolve()),
                source=str(args.source.resolve()),
                shards=args.shards,
                workers=args.workers,
                met_definition="negative sum of all selected particle transverse momenta; no jet cuts",
                source_provenance=json.loads((args.jet_output / "inputs.json").read_text()),
            ),
            indent=2,
        )
        + "\n"
    )
    tasks = [(str(args.source), str(args.jet_output), str(args.output), shard, code_hash, args.events_per_shard) for shard in range(args.shards)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(process_shard, task) for task in tasks]):
            results.append(future.result())
            print(f"MET completed {sum(r['events'] for r in results)} events", flush=True)
    ids = [i for r in results for i in r["event_ids"]]
    assert len(set(ids)) == len(ids)
    (args.output / "run_summary.json").write_text(json.dumps(dict(events=len(ids), shards=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
