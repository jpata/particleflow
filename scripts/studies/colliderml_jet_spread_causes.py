"""Decompose target/truth jet differences in PU0 and PU200.

Controls: identical truth; visible particles; represented particles kept atomic;
actual merged targets. Cache truth atoms and trace constituent migration where
the target lineage is available (all PU0, first 100 PU200 events).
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
import pyarrow as pa
import pyarrow.parquet as pq
import vector

from mlpf.data.colliderml.clue import resolve_clue_config
from mlpf.data.colliderml.clustering import cluster_event
from mlpf.data.colliderml.reader import iter_event_records
from mlpf.data.colliderml.truth import (
    DEFAULT_CALIBRATION,
    TRACK_HIT_FRACTION_MIN,
    calibration_factors,
    compute_gen_tables,
)
from mlpf.data.target_building import (
    EventData,
    assign_genparticles_to_obj_and_merge,
    visibility_mask,
)
from scripts.studies.colliderml_merge_jet_response import (
    JET_COLUMNS,
    p4,
    reconstruct_targets,
    response_rows,
)

STAGES = ("truth_identity", "visible_atoms", "represented_atoms", "current")
VIEWS = ("inclusive", "hardscatter_reference", "oracle_hardscatter")


def cluster(vectors, min_pt=3):
    """Return sorted jets and original-input constituent ownership."""
    valid = np.flatnonzero(vectors[:, 3] > 0)
    ownership = np.full(len(vectors), -1, dtype=int)
    if not len(valid):
        return np.empty((0, 8)), ownership
    v = vectors[valid]
    sequence = fastjet.ClusterSequence(
        ak.zip(dict(px=v[:, 0], py=v[:, 1], pz=v[:, 2], E=v[:, 3])),
        fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4),
    )
    j = vector.awk(sequence.inclusive_jets(min_pt=min_pt))
    raw = np.column_stack(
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
    order = np.argsort(-raw[:, 0], kind="stable")
    members = ak.to_list(sequence.constituent_index(min_pt=min_pt))
    for new_index, old_index in enumerate(order):
        ownership[valid[np.asarray(members[old_index], dtype=int)]] = new_index
    return raw[order], ownership


def visible_mapping(gen, ref):
    mask = visibility_mask(
        ref["gp_to_cluster"],
        ref["energy"],
        np.abs(ref["charge"]) > 0,
        in_tracker=np.asarray(ref["gp_to_track"]) >= TRACK_HIT_FRACTION_MIN,
    )
    keys = tuple(gen.keys())
    if len(np.flatnonzero(mask)) == len(gen["pt"]) and all(
        np.array_equal(np.asarray(ref[k])[mask], gen[k]) for k in keys
    ):
        return np.flatnonzero(mask), False
    # Rare float32 threshold rounding: gen is an ordered subsequence of ref.
    a = np.column_stack([ref[k] for k in keys])
    b = np.column_stack([gen[k] for k in keys])
    selected, cursor = [], 0
    for i, row in enumerate(a):
        if cursor < len(b) and np.array_equal(row, b[cursor]):
            selected.append(i)
            cursor += 1
    assert cursor == len(b), "Visible targets must be a subsequence of measurable truth"
    return np.asarray(selected, dtype=int), True


def pdg_class(pdg, charge):
    result = np.where(np.abs(charge) > 0, "charged_hadron", "neutral_hadron").astype(
        object
    )
    for code, name in ((11, "electron"), (13, "muon"), (22, "photon"), (111, "pi0")):
        result[np.abs(pdg) == code] = name
    return result


def flow_terms(
    atoms,
    reference,
    truth_owner,
    visible,
    represented,
    final_owner,
    target,
    matched,
    ispu,
):
    """Exact per-jet momentum identity, including selection loss and migration."""
    rows = []
    scalar_pt = np.linalg.norm(atoms[:, :2], axis=1)
    for row in matched[matched.matched].itertuples(index=False):
        k, j = row.truth_jet, row.target_jet
        belongs = truth_owner == k
        entering = represented & (final_owner == j)
        masks = dict(
            visibility=belongs & ~visible,
            allocation=belongs & visible & ~represented,
            outflow=belongs & represented & ~entering,
            inflow=entering & ~belongs,
        )
        pieces = {name: atoms[mask].sum(axis=0) for name, mask in masks.items()}
        expected = (
            reference[k, [4, 5, 6, 3]]
            - pieces["visibility"]
            - pieces["allocation"]
            - pieces["outflow"]
            + pieces["inflow"]
        )
        np.testing.assert_allclose(
            expected, target[j, [4, 5, 6, 3]], atol=2e-5, rtol=1e-7
        )
        unit = reference[k, 4:6] / reference[k, 0]
        values = {
            name + "_parallel": float(piece[:2] @ unit / reference[k, 0])
            for name, piece in pieces.items()
        }
        parallel = float(target[j, 4:6] @ unit / reference[k, 0])
        axis = float(target[j, 0] / reference[k, 0] - parallel)
        np.testing.assert_allclose(
            row.response - 1,
            -values["visibility_parallel"]
            - values["allocation_parallel"]
            - values["outflow_parallel"]
            + values["inflow_parallel"]
            + axis,
            atol=1e-7,
        )
        shared = belongs & entering
        candidates = np.unique(final_owner[belongs & represented])
        candidates = candidates[candidates >= 0]
        best = (
            max(
                candidates,
                key=lambda c: float(
                    scalar_pt[belongs & represented & (final_owner == c)].sum()
                ),
            )
            if len(candidates)
            else -1
        )
        rows.append(
            dict(
                truth_jet=k,
                target_jet=j,
                truth_pt=row.truth_pt,
                truth_eta=row.truth_eta,
                response=row.response,
                parallel_response=parallel,
                axis_term=axis,
                **values,
                shared_completeness=float(
                    scalar_pt[shared].sum() / max(scalar_pt[belongs].sum(), 1e-20)
                ),
                shared_purity=float(
                    scalar_pt[shared].sum() / max(scalar_pt[entering].sum(), 1e-20)
                ),
                geometric_match_is_best_overlap=bool(j == best),
                pileup_inflow_parallel=float(
                    atoms[masks["inflow"] & (ispu == 1), :2].sum(axis=0)
                    @ unit
                    / reference[k, 0]
                ),
            )
        )
    return pd.DataFrame(rows)


def process_event(event, sample, cached=None, audit=None):
    gen, gh, gt, ref = compute_gen_tables(
        event["particles"],
        event["calo_hits"],
        event["tracks"],
        DEFAULT_CALIBRATION,
        tracker_ev=event["tracker_hits"],
    )
    g_to_ref, fallback = visible_mapping(gen, ref)
    atoms, gv = p4(ref), p4(gen)
    nref = len(atoms)
    visible = np.zeros(nref, dtype=bool)
    visible[g_to_ref] = True
    dropped = (np.asarray(gen["gp_to_cluster"]) <= 0) & (
        np.asarray(gen["gp_to_track"]) <= 0.5
    )
    represented = visible.copy()
    represented[g_to_ref[dropped]] = False
    ispu = np.asarray(ref["ispu"])
    hs = ispu == 0
    current, current_hs, group_of, retained, sources, hosts = (
        None,
        None,
        None,
        None,
        None,
        None,
    )
    if sample == "pu0":
        c = event["calo_hits"]
        det = np.asarray(c["detector"], dtype=np.int64)
        params, options = resolve_clue_config("pu0")
        _, xc, hc, _ = cluster_event(
            *[np.asarray(c[k], dtype=np.float32) for k in ("x", "y", "z")],
            np.asarray(c["total_energy"], dtype=np.float32)
            * calibration_factors(det, DEFAULT_CALIBRATION),
            det,
            algorithm="clue",
            clue_params=params,
            clue_options=options,
        )
        gd = EventData(
            gen,
            {"type": np.zeros(len(c["x"]) + len(event["tracker_hits"]["x"]))},
            {"type": np.zeros(len(xc))},
            {"type": np.ones(len(event["tracks"]["d0"]))},
            gh,
            gt,
            hc,
            ([], []),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            cleaned, assignment, *_ = assign_genparticles_to_obj_and_merge(
                gd, assignment="majority_energy"
            )
        hosts, sources = [np.asarray(x, dtype=int) for x in cleaned.gp_merges]
        # The compacted allocator output follows the original retained index order.
        removed = np.ones(len(gv), dtype=bool)
        removed[sources] = False
        removed[dropped] = False
        retained = np.flatnonzero(removed)
        assert len(retained) == len(assignment)
        actual_represented = np.zeros(len(gv), dtype=bool)
        actual_represented[retained] = True
        actual_represented[sources] = True
        np.testing.assert_array_equal(actual_represented, ~dropped)
        current, current_hs, _ = reconstruct_targets(
            gv,
            retained,
            hosts,
            sources,
            np.ones(len(sources), dtype=bool),
            np.asarray(gen["ispu"]),
        )
        np.testing.assert_allclose(
            current[:, 3],
            np.asarray(cleaned.gen_features["energy"]),
            rtol=3e-6,
            atol=1e-4,
        )
    else:
        ledger = cached["accounting"]
        old = ledger[ledger.rule == "current"].iloc[0]
        np.testing.assert_allclose(
            gv[~dropped, 3].sum(), old.target_energy, rtol=1e-10, atol=1e-6
        )
        np.testing.assert_allclose(
            np.linalg.norm(gv[~dropped, :2].sum(axis=0)),
            old.target_met,
            rtol=1e-8,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            gv[dropped, 3].sum(), old.original_dropped_energy, rtol=1e-8, atol=1e-6
        )
        assert (~dropped).sum() == old.targets + old.accepted_merges
        if audit is not None:
            retained = audit["targets"].sort_values("host").host.to_numpy(dtype=int)
            pairs = audit["pairs"].sort_values("source")
            hosts, sources = (
                pairs.host.to_numpy(dtype=int),
                pairs.source.to_numpy(dtype=int),
            )
            current, current_hs, _ = reconstruct_targets(
                gv,
                retained,
                hosts,
                sources,
                np.ones(len(sources), dtype=bool),
                np.asarray(gen["ispu"]),
            )
    if current is not None:
        group_of = np.full(nref, -1, dtype=int)
        inverse = np.full(len(gv), -1, dtype=int)
        inverse[retained] = np.arange(len(retained))
        group_of[g_to_ref[retained]] = np.arange(len(retained))
        group_of[g_to_ref[sources]] = inverse[hosts]
        np.testing.assert_allclose(
            current.sum(axis=0), atoms[represented].sum(axis=0), rtol=1e-8, atol=1e-5
        )

    refs, ref_owner = {}, {}
    refs["inclusive"], ref_owner["inclusive"] = cluster(atoms)
    refs["hs"], ref_owner["hs"] = cluster(atoms * hs[:, None])
    atom_table = pd.DataFrame(
        {
            k: np.asarray(ref[k])
            for k in (
                "PDG",
                "charge",
                "pt",
                "eta",
                "phi",
                "energy",
                "ispu",
                "gp_to_track",
                "gp_to_cluster",
                "generatorStatus",
            )
        }
    )
    atom_table = atom_table.assign(
        atom=np.arange(nref),
        visible=visible,
        represented=represented,
        truth_jet=ref_owner["inclusive"],
        truth_hs_jet=ref_owner["hs"],
        target_group=group_of if group_of is not None else -2,
    )
    records, fixed, flows, losses, groups = [], [], [], [], []
    for view in VIEWS:
        ref_name = "inclusive" if view == "inclusive" else "hs"
        reference, ownership = refs[ref_name], ref_owner[ref_name]
        ref_visible = visible & (hs if view == "oracle_hardscatter" else True)
        ref_represented = represented & (hs if view == "oracle_hardscatter" else True)
        # For the HS reference, only truth-HS atoms belong to a reference jet;
        # inclusive targets may still contain pileup, which is counted as inflow.
        stage_inputs = dict(
            truth_identity=atoms * (hs[:, None] if ref_name == "hs" else 1),
            visible_atoms=atoms * ref_visible[:, None],
            represented_atoms=atoms * ref_represented[:, None],
        )
        stage_jets = {}
        stage_owners = {}
        for stage, values in stage_inputs.items():
            stage_jets[stage], stage_owners[stage] = cluster(values)
        if current is not None:
            values = current_hs if view == "oracle_hardscatter" else current
            stage_jets["current"], owner = cluster(values)
            final_owner = np.full(nref, -1, dtype=int)
            included = group_of >= 0
            final_owner[included] = owner[group_of[included]]
            stage_owners["current"] = final_owner
        else:
            name = (
                "oracle_hs_current"
                if view == "oracle_hardscatter"
                else "target_current"
            )
            stage_jets["current"] = (
                cached["jets"][cached["jets"].collection == name]
                .sort_values("jet")[list(JET_COLUMNS)]
                .to_numpy()
            )
        if cached is not None:
            truth_name = (
                "truth_inclusive" if ref_name == "inclusive" else "truth_hardscatter"
            )
            old = (
                cached["jets"][cached["jets"].collection == truth_name]
                .sort_values("jet")[list(JET_COLUMNS)]
                .to_numpy()
            )
            np.testing.assert_allclose(reference, old, rtol=1e-8, atol=1e-6)
            if current is not None:
                name = (
                    "oracle_hs_current"
                    if view == "oracle_hardscatter"
                    else "target_current"
                )
                old = (
                    cached["jets"][cached["jets"].collection == name]
                    .sort_values("jet")[list(JET_COLUMNS)]
                    .to_numpy()
                )
                np.testing.assert_allclose(
                    stage_jets["current"], old, rtol=1e-7, atol=2e-5
                )
        selected = np.flatnonzero(
            (reference[:, 0] >= 20) & (np.abs(reference[:, 1]) < 4.5)
        )
        for stage in STAGES:
            for cut in (0.1, 0.2):
                matched = response_rows(reference, stage_jets[stage], cut).assign(
                    stage=stage, view=view, match_dr=cut
                )
                if stage == "truth_identity":
                    assert matched.matched.all()
                    np.testing.assert_allclose(matched.response, 1, atol=1e-10)
                records.append(matched)
                if cut == 0.1 and stage in stage_owners:
                    flow_visible = (
                        (hs if ref_name == "hs" else np.ones(nref, dtype=bool))
                        if stage == "truth_identity"
                        else ref_visible
                    )
                    flow_represented = (
                        flow_visible
                        if stage in ("truth_identity", "visible_atoms")
                        else ref_represented
                    )
                    flows.append(
                        flow_terms(
                            atoms,
                            reference,
                            ownership,
                            flow_visible,
                            flow_represented,
                            stage_owners[stage],
                            stage_jets[stage],
                            matched,
                            ispu,
                        ).assign(stage=stage, view=view)
                    )
            if stage in ("visible_atoms", "represented_atoms"):
                mask = ref_visible if stage == "visible_atoms" else ref_represented
                for k in selected:
                    original = atoms[(ownership == k) & mask].sum(axis=0)
                    fixed.append(
                        dict(
                            view=view,
                            stage=stage,
                            truth_jet=k,
                            truth_pt=reference[k, 0],
                            truth_eta=reference[k, 1],
                            response=float(
                                np.linalg.norm(original[:2]) / reference[k, 0]
                            ),
                            parallel_response=float(
                                original[:2] @ reference[k, 4:6] / reference[k, 0] ** 2
                            ),
                        )
                    )
        # Visibility loss by truth particle species, without matching selection.
        missing = ~visible & np.isin(ownership, selected)
        classes = pdg_class(np.asarray(ref["PDG"]), np.asarray(ref["charge"]))
        for kind in np.unique(classes[missing]):
            mask = missing & (classes == kind)
            valid_ids = np.flatnonzero(mask)
            projection = np.sum(
                atoms[mask, :2]
                * reference[ownership[mask], 4:6]
                / reference[ownership[mask], 0, None],
                axis=1,
            )
            losses.append(
                dict(
                    view=view,
                    category=kind,
                    count=len(valid_ids),
                    scalar_pt=float(np.linalg.norm(atoms[mask, :2], axis=1).sum()),
                    parallel_pt=float(projection.sum()),
                    energy=float(atoms[mask, 3].sum()),
                    pu_count=int((ispu[mask] == 1).sum()),
                )
            )
    if current is not None:
        merged = np.bincount(np.searchsorted(retained, hosts), minlength=len(retained))
        for group in np.flatnonzero(merged > 0):
            members = group_of == group
            pt = np.linalg.norm(current[group, :2])
            pz, energy = current[group, 2], current[group, 3]
            mass2 = max(0.0, energy**2 - np.sum(current[group, :3] ** 2))
            eta = np.arcsinh(pz / max(pt, 1e-20))
            rapidity = np.arcsinh(pz / np.sqrt(max(pt**2 + mass2, 1e-40)))
            origins = np.unique(ref_owner["inclusive"][members])
            origins = origins[origins >= 0]
            scalar_pt = np.linalg.norm(atoms[members, :2], axis=1)
            sums = np.array(
                [scalar_pt[ref_owner["inclusive"][members] == k].sum() for k in origins]
            )
            fractions = np.sort(sums / max(scalar_pt.sum(), 1e-20))[::-1]
            groups.append(
                dict(
                    target_group=group,
                    merges=int(merged[group]),
                    pt=pt,
                    eta=eta,
                    energy=energy,
                    mass=np.sqrt(mass2),
                    eta_minus_rapidity=eta - rapidity,
                    multiple_material_truth_jets=bool(
                        len(fractions) > 1 and fractions[1] >= 0.1
                    ),
                    mixed_hs_pu=bool(
                        np.any(ispu[members] == 0) and np.any(ispu[members] == 1)
                    ),
                )
            )
        # Diagnostic only: remove composite masses, keeping p3 and singleton E.
        control = current.copy()
        control[merged > 0, 3] = np.linalg.norm(control[merged > 0, :3], axis=1)
        control_jets, _ = cluster(control)
        records.append(
            response_rows(refs["inclusive"], control_jets, 0.1).assign(
                stage="current_massless_composites", view="inclusive", match_dr=0.1
            )
        )
    accounting = pd.DataFrame(
        [
            dict(
                ref_atoms=nref,
                visible_atoms=len(gv),
                represented_atoms=int(represented.sum()),
                visibility_energy_loss=float(atoms[~visible, 3].sum()),
                allocation_energy_loss=float(atoms[visible & ~represented, 3].sum()),
                mapping_fallback=fallback,
                detailed_lineage=current is not None,
                zero_pt_ref=int((np.asarray(ref["pt"]) == 0).sum()),
            )
        ]
    )

    def tag(frame):
        # Empty per-view match frames can promote these IDs to float in concat.
        # Normalize output dtypes; no index values or physics quantities change.
        for column in ("truth_jet", "target_jet"):
            if column in frame:
                frame[column] = frame[column].astype(np.int64)
        if "geometric_match_is_best_overlap" in frame:
            frame["geometric_match_is_best_overlap"] = frame[
                "geometric_match_is_best_overlap"
            ].astype(bool)
        return frame.assign(sample=sample, event_id=int(event["event_id"]))

    return {
        "matches": tag(pd.concat(records, ignore_index=True)),
        "fixed_content": tag(pd.DataFrame(fixed)),
        "flows": tag(pd.concat(flows, ignore_index=True)),
        "losses": tag(pd.DataFrame(losses)),
        "groups": tag(pd.DataFrame(groups)),
        "atoms": tag(atom_table),
        "accounting": tag(accounting),
    }


def pu0_paths(root):
    if (root / "particles.parquet").exists():
        return [
            root / f"{obj}.parquet"
            for obj in ("particles", "tracks", "calo_hits", "tracker_hits")
        ]
    return [
        next(root.glob(f"ttbar_pu0_{obj}/data/*/train-00000-of-01000.parquet"))
        for obj in ("particles", "tracks", "calo_hits", "tracker_hits")
    ]


def process_job(task):
    sample, paths, shard, start, stop, output, code_hash, compatible_hashes = task
    out = Path(output) / sample / f"part_{shard:05d}_{start:04d}"
    done = out / "done.json"
    if done.exists() and json.loads(done.read_text()).get("code_hash") in (
        code_hash,
        *compatible_hashes,
    ):
        return json.loads(done.read_text())
    out.mkdir(parents=True, exist_ok=True)
    cached, audit = {}, {}
    if sample == "pu200":
        root = Path("experiments/colliderml_merge_jet_response") / f"shard_{shard:05d}"
        cached = {
            k: dict(tuple(pd.read_parquet(root / f"{k}.parquet").groupby("event_id")))
            for k in ("jets", "accounting")
        }
        if shard == 0:
            root = Path("experiments/colliderml_merging_pu200_clue")
            audit = {
                k: dict(
                    tuple(pd.read_parquet(root / f"{k}.parquet").groupby("event_id"))
                )
                for k in ("targets", "merge_pairs")
            }
    writers, ids = {}, []
    begin = time.perf_counter()
    try:
        for index, event in enumerate(iter_event_records(*paths, batch_size=1)):
            if index < start:
                continue
            if index >= stop:
                break
            eid = event["event_id"]
            old = {k: v[eid] for k, v in cached.items()} if cached else None
            detailed = (
                dict(targets=audit["targets"][eid], pairs=audit["merge_pairs"][eid])
                if audit
                else None
            )
            values = process_event(event, sample, old, detailed)
            for name, frame in values.items():
                if not len(frame):
                    continue
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if name not in writers:
                    writers[name] = pq.ParquetWriter(
                        out / f"{name}.parquet.inflight",
                        table.schema,
                        compression="snappy",
                    )
                writers[name].write_table(table.cast(writers[name].schema))
            ids.append(int(eid))
            if len(ids) % 25 == 0 or len(ids) == 1:
                print(
                    f"{sample} part {shard}:{start} {len(ids)} events, {time.perf_counter() - begin:.1f}s",
                    flush=True,
                )
    finally:
        for writer in writers.values():
            writer.close()
    for name in writers:
        (out / f"{name}.parquet.inflight").replace(out / f"{name}.parquet")
    result = dict(
        sample=sample,
        events=len(ids),
        event_ids=ids,
        code_hash=code_hash,
        elapsed=time.perf_counter() - begin,
    )
    done.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pu0-source",
        type=Path,
        default=Path("local_test_data/detector_comparison/colliderml_source"),
    )
    parser.add_argument(
        "--pu200-source", type=Path, default=Path("/tmp/colliderml-jet-response-source")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/colliderml_jet_spread_causes")
    )
    parser.add_argument("--pu0-events", type=int, default=1000)
    parser.add_argument("--pu200-shards", type=int, default=11)
    parser.add_argument("--pu200-events", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--reuse-code-hash",
        action="append",
        default=[],
        help="Explicitly reuse outputs of a verified physics-equivalent revision",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    chunk = max(1, int(np.ceil(args.pu0_events / args.workers)))
    tasks = [
        (
            "pu0",
            pu0_paths(args.pu0_source),
            0,
            start,
            min(start + chunk, args.pu0_events),
            str(args.output),
            code_hash,
            args.reuse_code_hash,
        )
        for start in range(0, args.pu0_events, chunk)
    ]
    for shard in range(args.pu200_shards):
        paths = [
            args.pu200_source / f"shard_{shard:05d}" / f"{obj}.parquet"
            for obj in ("particles", "tracks", "calo_hits", "tracker_hits")
        ]
        tasks.append(
            (
                "pu200",
                paths,
                shard,
                0,
                args.pu200_events,
                str(args.output),
                code_hash,
                args.reuse_code_hash,
            )
        )
    (args.output / "inputs.json").write_text(
        json.dumps(
            dict(
                code_hash=code_hash,
                compatible_previous_hashes=args.reuse_code_hash,
                compatibility_note="Reused revision differs only by output index/bool dtype normalization"
                if args.reuse_code_hash
                else None,
                pu0_source=str(args.pu0_source.resolve()),
                pu200_source=str(args.pu200_source.resolve()),
                workers=args.workers,
                pu0_events=args.pu0_events,
                pu200_events=args.pu200_shards * args.pu200_events,
                references="measurable truth; same definitions as preceding jet study",
                pu0_clustering="CLUE pu0 preset",
                pu200_clustering="cached CLUE pu200 preset; no clustering rerun",
            ),
            indent=2,
        )
        + "\n"
    )
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for future in as_completed([pool.submit(process_job, t) for t in tasks]):
            results.append(future.result())
            print(f"Completed {sum(r['events'] for r in results)} events", flush=True)
    for sample in ("pu0", "pu200"):
        ids = [i for r in results if r["sample"] == sample for i in r["event_ids"]]
        assert len(ids) == len(set(ids))
    (args.output / "run_summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
