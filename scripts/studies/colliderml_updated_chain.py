"""Fresh production-converter jet/MET stage audit, with a frozen pre-acceptance reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import subprocess
import time
import traceback

import awkward as ak
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import vector

from mlpf.data.colliderml import postprocessing as production
from mlpf.data.colliderml.clue import resolve_clue_config
from mlpf.data.colliderml.reader import iter_event_records
from scripts.studies.colliderml_jet_spread_causes import (
    cluster,
    flow_terms,
    pdg_class,
    visible_mapping,
)
from scripts.studies.colliderml_merge_jet_response import (
    p4,
    reconstruct_targets,
    response_rows,
)

STAGES = ("truth", "visible", "represented", "merged_exact", "targets", "hit_targets")
VIEWS = ("inclusive", "oracle_hardscatter", "inclusive_vs_hardscatter")


def rows_p4(rows):
    """Decode actual float32 target rows with double precision arithmetic."""
    a = np.asarray(rows, dtype=float)
    phi = np.arctan2(a[:, 4], a[:, 5])
    return p4(dict(pt=a[:, 2], eta=a[:, 3], phi=phi, energy=a[:, 6]))


def stored_jets(rows):
    """Extend production's stored pt/eta/phi/E jets to the study's eight columns."""
    a = np.asarray(rows, dtype=float)
    v = p4(dict(pt=a[:, 0], eta=a[:, 1], phi=a[:, 2], energy=a[:, 3]))
    result = np.column_stack([a, v[:, :3], np.linalg.norm(v[:, :3], axis=1)])
    return result[np.argsort(-result[:, 0], kind="stable")]


def production_row_jets(rows):
    """Use the converter's original float32 p4 arithmetic and input order."""
    a = np.asarray(rows, dtype=np.float32)
    if not len(a):
        return np.empty((0, 8))
    vectors = vector.awk(
        ak.zip(
            dict(
                pt=a[:, 2],
                eta=a[:, 3],
                phi=np.arctan2(a[:, 4], a[:, 5]),
                energy=a[:, 6],
            )
        )
    )
    j = production.compute_jets(
        vectors, min_pt=production.jet_ptcut, jetdef=production.jetdef
    )
    return stored_jets(
        np.column_stack(
            [np.asarray(j[k]) for k in ("pt", "eta", "phi", "energy")]
        ).astype(np.float32)
    )


def extract(event, sample):
    """Run the actual converter once; observe its truth tables and allocator result."""
    captured = {}
    truth_fn = production.compute_gen_tables
    allocator_fn = production.assign_genparticles_to_obj_and_merge

    def truth(*args, **kwargs):
        values = truth_fn(*args, **kwargs)
        captured["truth"] = values
        return values

    def allocator(*args, **kwargs):
        values = allocator_fn(*args, **kwargs)
        captured["allocation"] = values
        return values

    params, options = resolve_clue_config(sample)
    production.compute_gen_tables = truth
    production.assign_genparticles_to_obj_and_merge = allocator
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            record = production._event_record_one(
                event["event_id"],
                event["particles"],
                event["tracks"],
                event["calo_hits"],
                event["tracker_hits"],
                algorithm="clue",
                clue_params=params,
                clue_options=options,
                assignment="majority_energy",
            )
    finally:
        production.compute_gen_tables = truth_fn
        production.assign_genparticles_to_obj_and_merge = allocator_fn
    return record, captured["truth"], captured["allocation"]


def met_row(candidate, reference):
    t, r = -candidate[:, :2].sum(axis=0), -reference[:, :2].sum(axis=0)
    tm, rm = np.linalg.norm(t), np.linalg.norm(r)
    delta = t - r
    unit = r / rm if rm > 0 else np.zeros(2)
    return dict(
        truth_met=rm,
        target_met=tm,
        truth_x=r[0],
        truth_y=r[1],
        target_x=t[0],
        target_y=t[1],
        delta_met=tm - rm,
        response=tm / rm if rm > 1e-9 else np.nan,
        residual_x=delta[0],
        residual_y=delta[1],
        vector_error=np.linalg.norm(delta),
        parallel_error=delta @ unit,
        perpendicular_error=delta @ np.array([-unit[1], unit[0]]),
    )


def process_event(event, sample, legacy):
    record, tables, allocation = extract(event, sample)
    gen, _, _, ref = tables
    cleaned, assignment, *_ = allocation
    atoms, gv = p4(ref), p4(gen)
    visible_indices, fallback = visible_mapping(gen, ref)
    visible = np.zeros(len(atoms), bool)
    visible[visible_indices] = True
    hosts, sources = [np.asarray(x, dtype=int) for x in cleaned.gp_merges]
    # Match compacted outputs to original rows using the immutable labels/links.
    # Every removed row is either a merge source or a drop; majority track
    # ownership is >0.5 and every calo-supported row has a cluster host in CLUE.
    dropped = (np.asarray(gen["gp_to_cluster"]) <= 0) & (
        np.asarray(gen["gp_to_track"]) <= 0.5
    )
    retained = np.flatnonzero(~dropped & ~np.isin(np.arange(len(gv)), sources))
    assert len(retained) == len(assignment)
    for key in ("charge", "generatorStatus", "gp_to_track", "gp_to_cluster"):
        np.testing.assert_array_equal(
            np.asarray(cleaned.gen_features[key]), np.asarray(gen[key])[retained]
        )
    exact, exact_hs, _ = reconstruct_targets(
        gv,
        retained,
        hosts,
        sources,
        np.ones(len(sources), bool),
        np.asarray(gen["ispu"]),
    )
    represented = visible.copy()
    represented[visible_indices[dropped]] = False
    group = np.full(len(atoms), -1, int)
    inverse = np.full(len(gv), -1, int)
    inverse[retained] = np.arange(len(retained))
    group[visible_indices[retained]] = np.arange(len(retained))
    group[visible_indices[sources]] = inverse[hosts]
    np.testing.assert_allclose(
        exact.sum(axis=0), atoms[represented].sum(axis=0), atol=2e-5, rtol=1e-9
    )
    np.testing.assert_allclose(
        exact[:, 3], np.asarray(cleaned.gen_features["energy"]), atol=0.01, rtol=3e-6
    )

    y = np.concatenate([record["ytarget_track"], record["ytarget_cluster"]])
    y = y[y[:, 0] != 0]
    final_jets = stored_jets(record["targetjet"])
    np.testing.assert_array_equal(production_row_jets(y), final_jets)
    y = y[np.argsort(y[:, 13])]
    np.testing.assert_array_equal(y[:, 13], np.arange(len(exact)) + 1)
    final = rows_p4(y)
    hit_y = np.concatenate([record["ytarget_hit_tracker"], record["ytarget_hit_calo"]])
    hit_y = hit_y[hit_y[:, 0] != 0]
    hit_jets = production_row_jets(hit_y)
    hit_y = hit_y[np.argsort(hit_y[:, 13])]
    hit_ids = hit_y[:, 13].astype(int) - 1
    assert len(hit_ids) == len(np.unique(hit_ids))
    np.testing.assert_allclose(rows_p4(hit_y), final[hit_ids], atol=1e-10, rtol=1e-10)

    hs = np.asarray(ref["ispu"]) == 0
    old_atoms = p4(legacy)
    old_hs = legacy.ispu.to_numpy() == 0
    jets, owners = cluster(atoms)
    hs_jets, hs_owners = cluster(atoms * hs[:, None])
    old_jets, _ = cluster(old_atoms)
    old_hs_jets, _ = cluster(old_atoms * old_hs[:, None])
    refs = {
        "accepted": {"inclusive": jets, "hs": hs_jets},
        "pre_acceptance": {"inclusive": old_jets, "hs": old_hs_jets},
    }
    selections = dict(visible=visible, represented=represented)
    matched_rows, met_rows, flows, fixed_rows = [], [], [], []
    for view in VIEWS:
        oracle = view == "oracle_hardscatter"
        mask = hs if oracle else np.ones(len(atoms), bool)
        stages = dict(
            truth=atoms * (hs[:, None] if view != "inclusive" else 1),
            visible=atoms * (visible & mask)[:, None],
            represented=atoms * (represented & mask)[:, None],
            merged_exact=exact_hs if oracle else exact,
            targets=exact_hs if oracle else final,
            hit_targets=exact_hs[hit_ids] if oracle else final[hit_ids],
        )
        for stage, values in stages.items():
            stage_jets, stage_owner = cluster(values)
            if not oracle and stage in ("targets", "hit_targets"):
                stage_jets = final_jets if stage == "targets" else hit_jets
            reference = hs_jets if view != "inclusive" else jets
            truth_owner = hs_owners if view != "inclusive" else owners
            for ref_name in refs:
                r = refs[ref_name]["hs" if view != "inclusive" else "inclusive"]
                for cut in (0.1, 0.2):
                    matched = response_rows(r, stage_jets, cut)
                    matched["truth_jet"] = matched.truth_jet.astype("int64")
                    matched["target_jet"] = matched.target_jet.astype("int64")
                    matched_rows.append(
                        matched.assign(
                            stage=stage, view=view, reference=ref_name, match_dr=cut
                        )
                    )
                    if (
                        ref_name == "accepted"
                        and cut == 0.1
                        and stage in ("visible", "represented", "merged_exact")
                    ):
                        effective_visible = visible & mask
                        effective_repr = (
                            effective_visible
                            if stage == "visible"
                            else represented & mask
                        )
                        final_owner = stage_owner
                        if stage == "merged_exact":
                            final_owner = np.full(len(atoms), -1, int)
                            final_owner[group >= 0] = stage_owner[group[group >= 0]]
                        # No PU atoms are members of an oracle HS-only group.
                        if oracle:
                            final_owner = final_owner.copy()
                            final_owner[~hs] = -1
                        flow = flow_terms(
                            atoms,
                            reference,
                            truth_owner,
                            effective_visible,
                            effective_repr,
                            final_owner,
                            stage_jets,
                            matched,
                            np.asarray(ref["ispu"]),
                        )
                        if len(flow):
                            flow["truth_jet"] = flow.truth_jet.astype("int64")
                            flow["target_jet"] = flow.target_jet.astype("int64")
                            flow["geometric_match_is_best_overlap"] = (
                                flow.geometric_match_is_best_overlap.astype(bool)
                            )
                            flows.append(flow.assign(stage=stage, view=view))
                r_atoms = atoms if ref_name == "accepted" else old_atoms
                r_hs = hs if ref_name == "accepted" else old_hs
                met_rows.append(
                    dict(
                        stage=stage,
                        view=view,
                        reference=ref_name,
                        **met_row(
                            values,
                            r_atoms * (r_hs[:, None] if view != "inclusive" else 1),
                        ),
                    )
                )
            if (
                stage in ("visible", "represented")
                and view != "inclusive_vs_hardscatter"
            ):
                keep = selections[stage] & mask
                for k in np.flatnonzero(
                    (reference[:, 0] >= 20) & (np.abs(reference[:, 1]) < 4.5)
                ):
                    value = atoms[keep & (truth_owner == k)].sum(axis=0)
                    fixed_rows.append(
                        dict(
                            view=view,
                            stage=stage,
                            truth_jet=k,
                            truth_pt=reference[k, 0],
                            truth_eta=reference[k, 1],
                            response=np.linalg.norm(value[:2]) / reference[k, 0],
                            parallel_response=value[:2]
                            @ reference[k, 4:6]
                            / reference[k, 0] ** 2,
                        )
                    )

    # Floating-point perturbations can change discrete anti-kt boundaries. Measure
    # this separately rather than asserting approximate per-jet equivalence.
    double_jets, _ = cluster(final)
    numeric_matches = response_rows(final_jets, double_jets, 0.001)
    numeric_changed = (~numeric_matches.matched) | (
        np.abs(numeric_matches.response - 1) > 1e-4
    )
    np.testing.assert_allclose(
        np.linalg.norm(atoms[:, :2].sum(axis=0)),
        record["genmet_withpu"],
        atol=0.003,
        rtol=2e-5,
    )

    species_rows = []
    selected = (jets[:, 0] >= 20) & (np.abs(jets[:, 1]) < 2.5)
    belongs = (
        (owners >= 0) & selected[np.maximum(owners, 0)]
        if len(jets)
        else np.zeros(len(atoms), bool)
    )
    classes = pdg_class(np.asarray(ref["PDG"]), np.asarray(ref["charge"]))
    for cause, removed in (
        ("visibility", ~visible),
        ("allocator", visible & ~represented),
    ):
        for species in np.unique(classes[removed & belongs]):
            take = removed & belongs & (classes == species)
            contribution = (
                atoms[take, :2] * jets[owners[take], 4:6] / jets[owners[take], 0, None]
            ).sum(axis=1)
            species_rows.append(
                dict(
                    cause=cause,
                    species=species,
                    count=int(take.sum()),
                    pu_count=int((take & ~hs).sum()),
                    scalar_pt=float(np.linalg.norm(atoms[take, :2], axis=1).sum()),
                    projected_pt=float(contribution.sum()),
                )
            )
    # Store minimal reusable generator atoms and group lineage, not the large hit arrays.
    atom_rows = pd.DataFrame({k: np.asarray(v) for k, v in ref.items()}).assign(
        visible=visible,
        represented=represented,
        group=group,
        truth_jet=owners,
        truth_hs_jet=hs_owners,
    )
    group_rows = []
    for g in np.unique(inverse[hosts]):
        take = group == g
        pt = np.linalg.norm(atoms[take, :2], axis=1)
        js = owners[take]
        total = pt.sum()
        material = sum(pt[js == j].sum() >= 0.1 * total for j in np.unique(js[js >= 0]))
        group_rows.append(
            dict(
                group=g,
                constituents=int(take.sum()),
                material_cross_jet=material >= 2,
                mixed_hs_pu=bool(hs[take].any() and (~hs[take]).any()),
            )
        )
    accounting = dict(
        ref_particles=len(atoms),
        legacy_ref_particles=len(old_atoms),
        visible_particles=len(gv),
        represented_particles=int(represented.sum()),
        merged_sources=len(sources),
        allocator_drops=int(dropped.sum()),
        targets=len(final),
        hit_targets=len(hit_ids),
        visibility_fallback=fallback,
        rounding_max_p4_error=float(np.max(np.abs(final - exact))) if len(final) else 0,
        rounding_met_vector_error=float(
            np.linalg.norm((final - exact)[:, :2].sum(axis=0))
        ),
        merge_met_vector_error=float(
            np.linalg.norm((exact.sum(axis=0) - atoms[represented].sum(axis=0))[:2])
        ),
        numeric_checked_jets=len(numeric_matches),
        numeric_changed_jets=int(numeric_changed.sum()),
        numeric_changed_central_jets=int(
            (numeric_changed & (numeric_matches.truth_eta.abs() < 2.5)).sum()
        ),
    )
    return dict(
        matches=pd.concat(matched_rows, ignore_index=True),
        met=pd.DataFrame(met_rows),
        flows=pd.concat(flows, ignore_index=True) if flows else pd.DataFrame(),
        fixed=pd.DataFrame(fixed_rows),
        losses=pd.DataFrame(species_rows),
        atoms=atom_rows,
        groups=pd.DataFrame(group_rows),
        accounting=pd.DataFrame([accounting]),
    )


def process_job(task):
    sample, shard, start, stop, root, fingerprint, legacy_root = task
    out = Path(root) / sample / f"part_{shard:05d}_{start:04d}"
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done.json"
    if done.exists() and json.loads(done.read_text())["fingerprint"] == fingerprint:
        return json.loads(done.read_text())
    if sample == "pu0":
        base = Path("local_test_data/detector_comparison/colliderml_source")
        paths = [
            base
            / f"ttbar_pu0_{obj}"
            / "data"
            / f"ttbar_pu0_{obj}"
            / "train-00000-of-01000.parquet"
            for obj in ("particles", "tracks", "calo_hits", "tracker_hits")
        ]
        cache = pd.concat(
            [
                pd.read_parquet(p)
                for p in (Path(legacy_root) / sample).glob("part_*/atoms.parquet")
            ]
        )
    else:
        paths = [
            Path("/tmp/colliderml-jet-response-source")
            / f"shard_{shard:05d}"
            / f"{obj}.parquet"
            for obj in ("particles", "tracks", "calo_hits", "tracker_hits")
        ]
        cache = pd.read_parquet(
            Path(legacy_root) / sample / f"part_{shard:05d}_0000/atoms.parquet"
        )
    legacy = dict(tuple(cache.groupby("event_id", sort=False)))
    writers, ids = {}, []
    begin = time.perf_counter()
    try:
        for index, event in enumerate(iter_event_records(*paths)):
            if index < start:
                continue
            if index >= stop:
                break
            values = process_event(event, sample, legacy[event["event_id"]])
            for name, frame in values.items():
                if frame.empty:
                    continue
                frame = frame.assign(sample=sample, event_id=int(event["event_id"]))
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if name not in writers:
                    writers[name] = pq.ParquetWriter(
                        out / f"{name}.parquet.inflight",
                        table.schema,
                        compression="snappy",
                    )
                writers[name].write_table(table.cast(writers[name].schema))
            ids.append(int(event["event_id"]))
            if len(ids) == 1 or len(ids) % 25 == 0:
                print(
                    f"{sample} shard {shard} start {start}: {len(ids)} events, {time.perf_counter() - begin:.1f}s",
                    flush=True,
                )
    finally:
        for writer in writers.values():
            writer.close()
    for name in writers:
        (out / f"{name}.parquet.inflight").replace(out / f"{name}.parquet")
    result = dict(
        sample=sample,
        shard=shard,
        events=len(ids),
        event_ids=ids,
        fingerprint=fingerprint,
        elapsed=time.perf_counter() - begin,
    )
    done.write_text(json.dumps(result, indent=2) + "\n")
    return result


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
    parser.add_argument("--pu0-events", type=int, default=1000)
    parser.add_argument("--pu200-shards", type=int, default=10)
    parser.add_argument("--pu200-events", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = [
        Path(__file__),
        *Path("mlpf/data/colliderml").glob("*.py"),
        Path("mlpf/data/target_building.py"),
        Path("mlpf/jet_utils.py"),
        Path("scripts/studies/colliderml_jet_spread_causes.py"),
        Path("scripts/studies/colliderml_merge_jet_response.py"),
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    fingerprint = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        fingerprint=fingerprint,
        hashes=hashes,
        stages=STAGES,
        views=VIEWS,
        workers=args.workers,
        pu0_events=args.pu0_events,
        pu200_events=args.pu200_shards * args.pu200_events,
        legacy_root=str(args.legacy_root.resolve()),
        reference="current accepted measurable truth; frozen pre-acceptance measurable truth",
        fresh="all production truth, clustering, allocation and serialization rerun; only pre-acceptance reference cached",
    )
    (args.output / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    tasks = [
        (
            "pu0",
            0,
            start,
            min(start + 125, args.pu0_events),
            str(args.output),
            fingerprint,
            str(args.legacy_root),
        )
        for start in range(0, args.pu0_events, 125)
    ]
    tasks += [
        (
            "pu200",
            shard,
            0,
            args.pu200_events,
            str(args.output),
            fingerprint,
            str(args.legacy_root),
        )
        for shard in range(args.pu200_shards)
    ]
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for future in as_completed([pool.submit(process_job, task) for task in tasks]):
            try:
                results.append(future.result())
            except BaseException:
                traceback.print_exc()
                raise
            print(f"Completed {sum(r['events'] for r in results)} events", flush=True)
    for sample in ("pu0", "pu200"):
        ids = [i for r in results if r["sample"] == sample for i in r["event_ids"]]
        assert len(ids) == len(set(ids))
    (args.output / "run_summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
