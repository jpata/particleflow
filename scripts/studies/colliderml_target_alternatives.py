"""Compare conservative target partitions using the audited generator-atom caches."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from scripts.studies.colliderml_jet_spread_causes import cluster
from scripts.studies.colliderml_merge_jet_response import p4, response_rows
from scripts.studies.colliderml_updated_chain import met_row
from scripts.studies.plot_colliderml_jet_spread_causes import split_truthjet_control

SCHEMES = (
    "current",
    "represented_atoms",
    "split_dr03",
    "split_dr01",
    "truthjet_split",
    "split_dr01_soft",
    "truth_grid01",
    "truth_atoms",
)
REPRESENTED = SCHEMES[:5]


def aggregate(vectors, keys):
    if not len(vectors):
        return np.empty((0, 4))
    _, inverse = np.unique(keys, return_inverse=True, axis=0)
    output = np.zeros((inverse.max() + 1, 4))
    np.add.at(output, inverse, vectors)
    return output


def angular_grid(vectors, eta, phi, width=0.1):
    """Local full-four-vector flow cells, not massless energies at cell centers."""
    nphi = int(np.ceil(2 * np.pi / width))
    keys = np.column_stack(
        [
            np.floor(eta / width).astype(int),
            np.floor((phi + np.pi) % (2 * np.pi) / (2 * np.pi / nphi)).astype(int),
        ]
    )
    return aggregate(vectors, keys)


def local_split(vectors, groups, eta, phi, energy, threshold):
    """Split each old group into deterministic subgroups of bounded pairwise ΔR.

    Process descending-energy atoms. Add to the first subgroup compatible with
    every member, or create a new subgroup. No chains bridge the angular cut.
    """
    keep = np.flatnonzero(groups >= 0)
    order = keep[np.argsort(groups[keep], kind="stable")]
    boundaries = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1, len(order)]
    outputs = []
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        members = order[begin:end]
        if len(members) == 1:
            outputs.append(vectors[members[0]])
            continue
        members = members[np.argsort(-energy[members], kind="stable")]
        dp = phi[members, None] - phi[members][None, :]
        distance2 = (eta[members, None] - eta[members][None, :]) ** 2 + np.arctan2(
            np.sin(dp), np.cos(dp)
        ) ** 2
        if np.max(distance2) <= threshold**2:
            outputs.append(vectors[members].sum(axis=0))
            continue
        subgroups = []
        for i in range(len(members)):
            for indices in subgroups:
                if np.all(distance2[i, indices] <= threshold**2):
                    indices.append(i)
                    break
            else:
                subgroups.append([i])
        outputs.extend(vectors[members[indices]].sum(axis=0) for indices in subgroups)
    return np.asarray(outputs).reshape(-1, 4)


def candidate_sets(frame):
    atoms = p4(frame)
    groups = frame.group.to_numpy(dtype=int)
    represented = frame.represented.to_numpy(dtype=bool)
    np.testing.assert_array_equal(groups >= 0, represented)
    eta, phi, energy = [
        frame[k].to_numpy(dtype=float) for k in ("eta", "phi", "energy")
    ]
    local01 = local_split(atoms, groups, eta, phi, energy, 0.1)
    soft = angular_grid(atoms[~represented], eta[~represented], phi[~represented])
    choices = dict(
        current=aggregate(atoms[represented], groups[represented]),
        represented_atoms=atoms[represented],
        split_dr03=local_split(atoms, groups, eta, phi, energy, 0.3),
        split_dr01=local01,
        truthjet_split=split_truthjet_control(
            atoms, groups, frame.truth_jet.to_numpy(dtype=int)
        ),
        split_dr01_soft=np.vstack([local01, soft]),
        truth_grid01=angular_grid(atoms, eta, phi),
        truth_atoms=atoms,
    )
    for scheme, values in choices.items():
        reference = atoms[represented] if scheme in REPRESENTED else atoms
        np.testing.assert_allclose(
            values.sum(axis=0), reference.sum(axis=0), rtol=1e-10, atol=2e-7
        )
    return atoms, choices


def process_part(task):
    path, output, fingerprint = task
    path, output = Path(path), Path(output)
    sample = path.parent.parent.name
    out = output / sample / path.parent.name
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done.json"
    if done.exists() and json.loads(done.read_text())["fingerprint"] == fingerprint:
        return json.loads(done.read_text())
    frame = pd.read_parquet(path)
    responses, balances, ids = [], [], []
    started = time.perf_counter()
    for event_id, atoms_frame in frame.groupby("event_id", sort=False):
        original, choices = candidate_sets(atoms_frame)
        reference, _ = cluster(original)
        energy_ref = original[:, 3].sum()
        ht_ref = np.linalg.norm(original[:, :2], axis=1).sum()
        current_count = len(choices["current"])
        for scheme in SCHEMES:
            values = choices[scheme]
            jets, _ = cluster(values)
            for cut in (0.1, 0.2):
                rows = response_rows(reference, jets, cut).assign(
                    scheme=scheme, match_dr=cut, event_id=event_id, sample=sample
                )
                responses.append(rows)
            momentum = values[:, :3].sum(axis=0) - original[:, :3].sum(axis=0)
            balances.append(
                dict(
                    scheme=scheme,
                    event_id=event_id,
                    sample=sample,
                    targets=len(values),
                    current_targets=current_count,
                    **met_row(values, original),
                    truth_energy=energy_ref,
                    target_energy=values[:, 3].sum(),
                    energy_response=values[:, 3].sum() / energy_ref,
                    ht_response=np.linalg.norm(values[:, :2], axis=1).sum() / ht_ref,
                    momentum_x=momentum[0],
                    momentum_y=momentum[1],
                    momentum_z=momentum[2],
                    momentum_error=np.linalg.norm(momentum),
                )
            )
        ids.append(int(event_id))
    pd.concat(responses, ignore_index=True).to_parquet(
        out / "matches.parquet", index=False
    )
    pd.DataFrame(balances).to_parquet(out / "balance.parquet", index=False)
    result = dict(
        sample=sample,
        events=len(ids),
        event_ids=ids,
        fingerprint=fingerprint,
        elapsed=time.perf_counter() - started,
    )
    done.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{sample} {path.parent.name}: {len(ids)} events in {result['elapsed']:.1f}s",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("experiments/colliderml_updated_chain_f490a6e8"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/colliderml_target_alternatives"),
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dependencies = [
        Path(__file__),
        Path("scripts/studies/colliderml_jet_spread_causes.py"),
        Path("scripts/studies/colliderml_merge_jet_response.py"),
        Path("scripts/studies/colliderml_updated_chain.py"),
        Path("scripts/studies/plot_colliderml_jet_spread_causes.py"),
        Path("mlpf/jet_utils.py"),
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies}
    fingerprint = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest()
    source_inputs = json.loads((args.source / "inputs.json").read_text())
    parts = sorted(args.source.glob("pu*/part_*/atoms.parquet"))
    manifests = [json.loads(p.with_name("done.json").read_text()) for p in parts]
    assert all(m["fingerprint"] == source_inputs["fingerprint"] for m in manifests)
    for sample in ("pu0", "pu200"):
        ids = [i for m in manifests if m["sample"] == sample for i in m["event_ids"]]
        assert len(ids) == len(set(ids)) == 1000
    (args.output / "inputs.json").write_text(
        json.dumps(
            dict(
                source=str(args.source.resolve()),
                source_fingerprint=source_inputs["fingerprint"],
                fingerprint=fingerprint,
                hashes=hashes,
                schemes=SCHEMES,
                workers=args.workers,
                reference="fixed accepted measurable truth",
            ),
            indent=2,
        )
        + "\n"
    )
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for future in as_completed(
            [
                pool.submit(process_part, (str(p), str(args.output), fingerprint))
                for p in parts
            ]
        ):
            results.append(future.result())
            print(f"Completed {sum(r['events'] for r in results)} events", flush=True)
    (args.output / "run_summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
