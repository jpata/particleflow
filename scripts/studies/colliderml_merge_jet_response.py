"""Paired jet-response study of three ColliderML target merge definitions.

One CPU process per aligned source shard; CLUE PU200 and exclusive assignment
are fixed. All references use the converter's pre-visibility measurable truth.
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

import awkward as ak
import fastjet
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
import vector

from mlpf.data.colliderml.clue import resolve_clue_config
from mlpf.data.colliderml.clustering import cluster_event
from mlpf.data.colliderml.reader import iter_event_records
from mlpf.data.colliderml.truth import DEFAULT_CALIBRATION, calibration_factors, compute_gen_tables
from mlpf.data.target_building import EventData, assign_genparticles_to_obj_and_merge, match_majority_tracks_then_energy
from mlpf.jet_utils import _match_jets_event

RULES = ("current", "momentum_dr03", "never_merge")
VIEWS = ("inclusive", "hardscatter_reference", "oracle_hardscatter")
JET_COLUMNS = ("pt", "eta", "phi", "energy", "px", "py", "pz", "p")


def p4(features):
    pt, eta, phi, energy = [np.asarray(features[k], dtype=float) for k in ("pt", "eta", "phi", "energy")]
    return np.column_stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), energy])


def jets(vectors, min_pt=3.0):
    """Anti-kt R=0.4, E-scheme; return jets sorted by decreasing pT."""
    if not len(vectors):
        return np.empty((0, len(JET_COLUMNS)))
    valid = vectors[:, 3] > 0
    v = vectors[valid]
    if not len(v):
        return np.empty((0, len(JET_COLUMNS)))
    a = ak.zip(dict(px=v[:, 0], py=v[:, 1], pz=v[:, 2], E=v[:, 3]))
    sequence = fastjet.ClusterSequence(a, fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4))
    j = vector.awk(sequence.inclusive_jets(min_pt=min_pt))
    values = np.column_stack(
        [
            np.asarray(j.pt),
            np.asarray(j.eta),
            np.asarray(j.phi),
            np.asarray(j.energy),
            np.asarray(j.px),
            np.asarray(j.py),
            np.asarray(j.pz),
            np.asarray(j.p),
        ]
    )
    return values[np.argsort(-values[:, 0], kind="stable")]


def reconstruct_targets(original, retained, hosts, sources, accept, ispu):
    """Fixed host grouping; rejected sources are lost, without rematching."""
    inverse = np.full(len(original), -1, dtype=int)
    inverse[retained] = np.arange(len(retained))
    assert np.all(inverse[hosts] >= 0)
    target = original[retained].copy()
    hs = original[retained] * (1 - ispu[retained, None])
    np.add.at(target, inverse[hosts[accept]], original[sources[accept]])
    np.add.at(hs, inverse[hosts[accept]], original[sources[accept]] * (1 - ispu[sources[accept], None]))
    rejected = original[sources[~accept]]
    return target, hs, rejected


def response_rows(reference, candidate, match_dr):
    """Keep an explicit unmatched row for every fiducial reference jet."""
    selected = np.flatnonzero((reference[:, 0] >= 20) & (np.abs(reference[:, 1]) < 4.5))
    ref = reference[selected]
    r, c = _match_jets_event(ref[:, 1], ref[:, 2], candidate[:, 1], candidate[:, 2], match_dr)
    rows = pd.DataFrame(
        dict(
            truth_jet=selected,
            truth_pt=ref[:, 0],
            truth_eta=ref[:, 1],
            truth_phi=ref[:, 2],
            truth_energy=ref[:, 3],
            truth_p=ref[:, 7],
            matched=False,
            target_jet=-1,
            target_pt=np.nan,
            target_eta=np.nan,
            target_energy=np.nan,
            target_p=np.nan,
            response=np.nan,
            energy_response=np.nan,
            momentum_response=np.nan,
            delta_r=np.nan,
        )
    )
    rows.loc[r, "matched"] = True
    rows.loc[r, "target_jet"] = c
    for column, index in (("target_pt", 0), ("target_eta", 1), ("target_energy", 3), ("target_p", 7)):
        rows.loc[r, column] = candidate[c, index]
    rows.loc[r, "response"] = candidate[c, 0] / ref[r, 0]
    rows.loc[r, "energy_response"] = candidate[c, 3] / ref[r, 3]
    rows.loc[r, "momentum_response"] = candidate[c, 7] / ref[r, 7]
    dp = candidate[c, 2] - ref[r, 2]
    rows.loc[r, "delta_r"] = np.hypot(candidate[c, 1] - ref[r, 1], np.arctan2(np.sin(dp), np.cos(dp)))
    return rows


def process_event(event, shard):
    started = time.perf_counter()
    p, t, c, h = [event[k] for k in ("particles", "tracks", "calo_hits", "tracker_hits")]
    gen, gh, gt, genref = compute_gen_tables(p, c, t, DEFAULT_CALIBRATION, tracker_ev=h)
    xyz = [np.asarray(c[k], dtype=np.float32) for k in ("x", "y", "z")]
    det = np.asarray(c["detector"], dtype=np.int64)
    energy = np.asarray(c["total_energy"], dtype=np.float32) * calibration_factors(det, DEFAULT_CALIBRATION)
    params, options = resolve_clue_config("pu200")
    _, xc, hc, _ = cluster_event(*xyz, energy, det, algorithm="clue", clue_params=params, clue_options=options)
    n, nt, nh, nc = len(gen["pt"]), len(t["d0"]), len(c["x"]) + len(h["x"]), len(xc)
    hit = coo_matrix((gh[2], (gh[0], gh[1])), shape=(n, nh)).tocsr()
    track = coo_matrix((gt[2], (gt[0], gt[1])), shape=(n, nt)).tocsr()
    h2c = coo_matrix((hc[2], (hc[0], hc[1])), shape=(nh, nc)).tocsr()
    assignment = match_majority_tracks_then_energy(track, hit @ h2c, np.asarray(gen["energy"]))
    gd = EventData(gen, {"type": np.zeros(nh)}, {"type": np.zeros(nc)}, {"type": np.ones(nt)}, gh, gt, hc, ([], []))
    with contextlib.redirect_stdout(io.StringIO()):
        cleaned, objects, *_ = assign_genparticles_to_obj_and_merge(gd, input_assignment=assignment)
    retained = np.flatnonzero(np.any(assignment >= 0, axis=1))
    np.testing.assert_array_equal(assignment[retained], objects)
    hosts, sources = [np.asarray(a, dtype=int) for a in cleaned.gp_merges]
    original, reference_vectors = p4(gen), p4(genref)
    ispu, ref_ispu = np.asarray(gen["ispu"], dtype=float), np.asarray(genref["ispu"], dtype=float)
    eta, phi = np.asarray(gen["eta"], dtype=float), np.asarray(gen["phi"], dtype=float)
    dp = phi[sources] - phi[hosts]
    separation = np.hypot(eta[sources] - eta[hosts], np.arctan2(np.sin(dp), np.cos(dp)))
    masks = dict(current=np.ones(len(sources), dtype=bool), momentum_dr03=separation < 0.3, never_merge=np.zeros(len(sources), dtype=bool))
    reference_all = jets(reference_vectors)
    reference_hs = jets(reference_vectors[ref_ispu == 0])
    references = dict(inclusive=reference_all, hardscatter_reference=reference_hs, oracle_hardscatter=reference_hs)
    matched, collections, accounting = [], [], []
    for reference_name, values in (("truth_inclusive", reference_all), ("truth_hardscatter", reference_hs)):
        collections.append(pd.DataFrame(values, columns=JET_COLUMNS).assign(collection=reference_name, jet=np.arange(len(values))))
    represented = original[retained, 3].sum() + original[sources, 3].sum()
    original_dropped_energy = original[:, 3].sum() - represented
    for rule, accept in masks.items():
        target, hs, rejected = reconstruct_targets(original, retained, hosts, sources, accept, ispu)
        assert abs(target[:, 3].sum() + rejected[:, 3].sum() - represented) < 1e-7 * max(represented, 1)
        if rule == "current":
            production = dict(cleaned.gen_features)
            production["phi"] = np.arctan2(np.asarray(production["sin_phi"]), np.asarray(production["cos_phi"]))
            expected = p4(production)
            error = np.linalg.norm(target[:, :3] - expected[:, :3], axis=1) / np.maximum(np.linalg.norm(target[:, :3], axis=1), 1)
            assert np.max(error, initial=0) < 3e-5
            np.testing.assert_allclose(target[:, 3], expected[:, 3], rtol=3e-6, atol=1e-4)
        target_all, target_hs = jets(target), jets(hs)
        for name, values in ((f"target_{rule}", target_all), (f"oracle_hs_{rule}", target_hs)):
            collections.append(pd.DataFrame(values, columns=JET_COLUMNS).assign(collection=name, jet=np.arange(len(values))))
        for view in VIEWS:
            candidate = target_hs if view == "oracle_hardscatter" else target_all
            for match_dr in (0.1, 0.2):
                rows = response_rows(references[view], candidate, match_dr)
                rows["rule"], rows["view"], rows["match_dr"] = rule, view, match_dr
                matched.append(rows)
        hs_rejected = original[sources[~accept]] * (1 - ispu[sources[~accept], None])
        accounting.append(
            dict(
                rule=rule,
                targets=len(target),
                accepted_merges=int(accept.sum()),
                rejected_merges=int((~accept).sum()),
                rejected_energy=float(rejected[:, 3].sum()),
                rejected_hs_energy=float(hs_rejected[:, 3].sum()),
                target_energy=float(target[:, 3].sum()),
                target_hs_energy=float(hs[:, 3].sum()),
                original_dropped_energy=float(original_dropped_energy),
                rejected_vector_pt=float(np.linalg.norm(rejected[:, :2].sum(axis=0))),
                target_met=float(np.linalg.norm(target[:, :2].sum(axis=0))),
                truth_met=float(np.linalg.norm(reference_vectors[:, :2].sum(axis=0))),
            )
        )

    def tag(frame):
        return frame.assign(event_id=int(event["event_id"]), shard=shard)

    return (
        tag(pd.concat(matched, ignore_index=True)),
        tag(pd.concat(collections, ignore_index=True)),
        tag(pd.DataFrame(accounting)),
        time.perf_counter() - started,
    )


def process_shard(task):
    source, output, shard, code_hash, wait_input, cap = task
    destination = Path(output) / f"shard_{shard:05d}"
    done = destination / "done.json"
    if done.exists() and json.loads(done.read_text()).get("code_hash") == code_hash:
        return json.loads(done.read_text())
    paths = [Path(source) / f"shard_{shard:05d}" / f"{obj}.parquet" for obj in ("particles", "tracks", "calo_hits", "tracker_hits")]
    start = time.perf_counter()
    while not all(path.exists() for path in paths):
        if not wait_input or time.perf_counter() - start > 7200:
            raise FileNotFoundError(f"Incomplete shard {shard}: {paths}")
        time.sleep(5)
    destination.mkdir(parents=True, exist_ok=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    writers, event_ids, timings = {}, [], []
    try:
        for index, event in enumerate(iter_event_records(*paths, batch_size=1)):
            if cap > 0 and index >= cap:
                break
            matches, collections, accounting, elapsed = process_event(event, shard)
            for name, frame in (("matches", matches), ("jets", collections), ("accounting", accounting)):
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if name not in writers:
                    writers[name] = pq.ParquetWriter(destination / f"{name}.parquet.inflight", table.schema, compression="snappy")
                writers[name].write_table(table)
            event_ids.append(int(event["event_id"]))
            timings.append(elapsed)
            if index % 10 == 0 or index == 99:
                print(f"shard {shard:02d}: {index + 1} events; last {elapsed:.2f}s; elapsed {time.perf_counter() - start:.1f}s", flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    for name in writers:
        (destination / f"{name}.parquet.inflight").replace(destination / f"{name}.parquet")
    result = dict(
        shard=shard,
        events=len(event_ids),
        event_ids=event_ids,
        code_hash=code_hash,
        cpu_event_seconds=float(sum(timings)),
        elapsed_seconds=time.perf_counter() - start,
        event_cap=cap,
    )
    done.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/tmp/colliderml-jet-response-source"))
    parser.add_argument("--output", type=Path, default=Path("experiments/colliderml_merge_jet_response"))
    parser.add_argument("--shards", type=int, default=11)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wait-for-input", action="store_true")
    parser.add_argument("--events-per-shard", type=int, default=-1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    provenance = dict(
        code_hash=code_hash,
        source=str(args.source.resolve()),
        shards=args.shards,
        workers=args.workers,
        clustering="CLUE PU200",
        assignment="majority_energy",
        rules=RULES,
        views=VIEWS,
        jet_algorithm="anti-kt R=0.4, E-scheme, min target pT=3 GeV",
        truth_selection="pre-visibility measurable truth, matching postprocessing genjet conventions",
        reference_cuts="pT>=20 GeV, abs(eta)<4.5",
        match_dr=[0.1, 0.2],
        source_manifest=json.loads((args.source / "manifest.json").read_text()),
    )
    (args.output / "inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    tasks = [(str(args.source), str(args.output), shard, code_hash, args.wait_for_input, args.events_per_shard) for shard in range(args.shards)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(process_shard, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"Completed shard {result['shard']}: {result['events']} events; total {sum(r['events'] for r in results)}", flush=True)
    ids = [event_id for result in results for event_id in result["event_ids"]]
    assert len(set(ids)) == len(ids), "Duplicate physical event IDs across shards"
    (args.output / "run_summary.json").write_text(json.dumps(dict(events=len(ids), unique_event_ids=len(set(ids)), shards=results), indent=2) + "\n")
    print(f"Complete: {len(ids)} distinct events", flush=True)


if __name__ == "__main__":
    main()
