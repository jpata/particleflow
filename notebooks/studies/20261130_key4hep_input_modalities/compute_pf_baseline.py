"""Score the Pandora PF candidates against the full-view targets with the training-time metric code (run once).

For each detector and physics process, the PF view (`<det>_edm_<proc>_pf`, which carries the Pandora
candidates as `ycand`) and the full view (`<det>_edm_<proc>_full`, which carries the target table used by the
models) are read from the same local TFDS split. The full-view test events are a subset of the PF-view test events, in a different
order; events are paired by generator MET, generator jets and track pT.

Targets are rebuilt for each input selection with the logic of `materialize_full_example` in
`mlpf/model/full_view.py` (PR #544): only particles that own at least one selected element are kept, and a
charged particle without a selected tracking element becomes its neutral counterpart. Particle metrics come from
`mlpf.model.validation_metrics.compute_validation_particle_metrics`, and jet metrics use the detector jet
configuration, `match_jets` and `jet_matching_metrics`, as in the test step of training.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import awkward
import numpy as np
import torch

STUDY = Path(__file__).resolve().parent
REPO = STUDY.parents[2]
sys.path.insert(0, str(REPO))

from mlpf.jet_utils import jet_matching_metrics, match_two_jet_collections  # noqa: E402
from mlpf.model.validation_metrics import compute_validation_particle_metrics  # noqa: E402
from mlpf.plotting.plot_utils import med_iqr  # noqa: E402

DETECTORS = ("cld", "clic", "ild")
PROCESSES = ("ttbar", "qq", "ww_fullhad")
SELECTIONS = {
    "hits": ("hit_tracker", "hit_calo"),
    "track_calohit": ("track", "hit_calo"),
    "track_cluster": ("track", "cluster"),
}
FULL_VERSION = "1.0.0"
PF_VERSIONS = {"cld": "3.4.0", "clic": "3.4.0", "ild": "0.2.0"}
SPLIT = "1"
NUM_CLASSES = 6
# ParticleFeatures columns and label columns used by the PR #544 loader.
CLS, CHARGE, PT, ETA, SIN_PHI, COS_PHI, ENERGY, PN = 0, 1, 2, 3, 4, 5, 6, 13
LABEL_PN, LABEL_ORIGIN = 0, 2
PRIMARY_ORIGINS = (1, 2, 3)
CHARGED_TO_NEUTRAL = {1: 2, 4: 3, 5: 2}
JET = {"radius": 0.4, "p": -1.0, "pt_cut": 5.0, "match_dr": 0.1, "response_rel_pt_cut": 0.5}


def builder_dir(root, detector, process, view, version):
    return root / detector / f"{detector}_edm_{process}_{view}" / SPLIT / version


def read_split(path):
    import tensorflow_datasets as tfds

    source = tfds.builder_from_directory(str(path)).as_data_source("test")
    return [source[i] for i in range(len(source))]


def targets_for(example, elements):
    """Target rows for one input selection, following materialize_full_example in PR #544."""
    particles = np.asarray(example["ytarget_particles"], dtype=np.float32).copy()
    present = np.zeros(len(particles) + 1, dtype=bool)
    tracking = np.zeros(len(particles) + 1, dtype=bool)
    for kind in elements:
        labels = np.asarray(example[f"ylabel_{kind}"], dtype=np.float32)
        owners = labels[:, LABEL_PN].astype(np.int64)
        present[owners] = True
        if kind == "track":
            tracking[owners] = True
        elif kind == "hit_tracker":
            primary = np.isin(labels[:, LABEL_ORIGIN].astype(np.int64), PRIMARY_ORIGINS)
            tracking[owners[primary]] = True
    rows = particles[:, PN].astype(np.int64)
    neutralize = ~tracking[rows]
    for charged, neutral in CHARGED_TO_NEUTRAL.items():
        change = neutralize & (particles[:, CLS] == charged)
        particles[change, CLS] = neutral
        particles[change, CHARGE] = 0
    return particles[present[rows]]


def as_collection(rows):
    tensor = torch.as_tensor(rows, dtype=torch.float32)[None]
    collection = {"cls_id": tensor[..., CLS].long(), "pt": tensor[..., PT], "eta": tensor[..., ETA],
                  "sin_phi": tensor[..., SIN_PHI], "cos_phi": tensor[..., COS_PHI], "energy": tensor[..., ENERGY]}
    return collection, torch.ones(tensor.shape[:2], dtype=torch.bool)


def particle_metrics(pairs):
    totals = {}
    for target_rows, cand_rows in pairs:
        targets, target_mask = as_collection(target_rows)
        cands, cand_mask = as_collection(cand_rows)
        metrics = compute_validation_particle_metrics(targets, target_mask, cands, cand_mask, NUM_CLASSES)
        for name, (total, count) in metrics.items():
            accumulated = totals.setdefault(name, [0.0, 0.0])
            accumulated[0] += total
            accumulated[1] += count
    values = {name: (total / count if count else float("nan")) for name, (total, count) in totals.items()}
    values["event_samples"] = len(pairs)
    return values


def jets(collections):
    import fastjet
    import vector

    jetdef = fastjet.JetDefinition(fastjet.ee_genkt_algorithm, JET["radius"], JET["p"])
    clustered = {}
    for name, rows in collections.items():
        phi = [np.arctan2(r[:, SIN_PHI], r[:, COS_PHI]) for r in rows]
        particles = awkward.Array([
            {"px": r[:, PT] * np.cos(p), "py": r[:, PT] * np.sin(p), "pz": r[:, PT] * np.sinh(r[:, ETA]), "E": r[:, ENERGY]}
            for r, p in zip(rows, phi)])
        particles = awkward.zip({key: particles[key] for key in ("px", "py", "pz", "E")})
        found = fastjet.ClusterSequence(particles, jetdef).inclusive_jets(min_pt=JET["pt_cut"])
        clustered[name] = vector.awk(awkward.zip({"px": found.px, "py": found.py, "pz": found.pz, "E": found.E}))
    matched = match_two_jet_collections(clustered, "target", "cand", JET["match_dr"])
    target_pt = awkward.flatten(clustered["target"].pt[matched["target"]], axis=1)
    cand_pt = awkward.flatten(clustered["cand"].pt[matched["cand"]], axis=1)
    ratios = awkward.to_numpy(cand_pt / target_pt)
    median, iqr = med_iqr(ratios)
    return {"med": float(median), "iqr": float(iqr), **jet_matching_metrics(
        ratios, awkward.count(clustered["target"].pt, axis=None), awkward.count(clustered["cand"].pt, axis=None),
        response_rel_pt_cut=JET["response_rel_pt_cut"])}


def event_key(event):
    """Generator MET, generator jets and the reconstructed track pT values identify an event in both views."""
    tracks = event["X_track"] if "X_track" in event else event["X"][event["X"][:, 0] == 1]
    track_pt = np.round(np.sort(np.asarray(tracks[:, 1], dtype=np.float64)), 3)
    return float(event["genmet"]), np.asarray(event["genjets"], dtype=np.float32).tobytes(), track_pt.tobytes()


def pair_events(full, pf):
    by_key = {}
    for index, event in enumerate(pf):
        by_key.setdefault(event_key(event), []).append(index)
    pairs = []
    for event in full:
        matches = by_key.get(event_key(event), [])
        if len(matches) != 1:
            raise ValueError(f"Expected one PF-view event with genmet={float(event['genmet'])}, found {len(matches)}")
        pairs.append((event, pf[matches[0]]))
    # Every full-view event must map to a distinct PF-view event. The ILD PF view (v0.2.0) keeps about ten
    # times more test events in this split, so it may contain additional events.
    if len({id(p) for _, p in pairs}) != len(full):
        raise ValueError("Full-view events do not map to distinct PF-view events")
    return pairs


def checksum(path):
    digest = hashlib.sha256()
    for file in sorted(path.glob("*")):
        if file.is_file():
            digest.update(file.name.encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tfds_root", type=Path, help="Directory with <detector>/<dataset>/<split>/<version> TFDS builders")
    args = parser.parse_args()
    result = {"description": __doc__, "split": SPLIT, "tfds_split": "test", "jet": JET, "detectors": {}}
    for detector in DETECTORS:
        per_process = {}
        sources = {}
        for process in PROCESSES:
            full_dir = builder_dir(args.tfds_root, detector, process, "full", FULL_VERSION)
            pf_dir = builder_dir(args.tfds_root, detector, process, "pf", PF_VERSIONS[detector])
            pf_events = read_split(pf_dir)
            pairs = pair_events(read_split(full_dir), pf_events)
            sources[process] = {"full": {"dir": str(full_dir.relative_to(args.tfds_root)), "sha256": checksum(full_dir)},
                                "pf": {"dir": str(pf_dir.relative_to(args.tfds_root)), "sha256": checksum(pf_dir)},
                                "events": len(pairs), "pf_view_events": len(pf_events)}
            cand = [np.asarray(p["ycand"])[np.asarray(p["ycand"])[:, CLS] != 0] for _, p in pairs]
            per_process[process] = {name: ([targets_for(f, elements) for f, _ in pairs], cand)
                                    for name, elements in SELECTIONS.items()}
            print(f"{detector} {process}: paired {len(pairs)} events", flush=True)
        detector_result = {"sources": sources, "selections": {}}
        for name in SELECTIONS:
            pooled = [pair for process in PROCESSES for pair in zip(*per_process[process][name])]
            detector_result["selections"][name] = {
                "particle": particle_metrics(pooled),
                "jets": {process: jets({"target": per_process[process][name][0], "cand": per_process[process][name][1]})
                         for process in PROCESSES},
            }
            p = detector_result["selections"][name]["particle"]
            print(f"  {name}: targets/event {p['count/target_mean']:.2f} F1 {p['matching/f1']:.3f} "
                  f"MET {p['event/met_abs_error']:.2f}", flush=True)
        result["detectors"][detector] = detector_result
    out = STUDY / "inputs" / "pf_baseline"
    out.mkdir(exist_ok=True)
    (out / "pf_baseline.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {out / 'pf_baseline.json'}")


if __name__ == "__main__":
    main()
