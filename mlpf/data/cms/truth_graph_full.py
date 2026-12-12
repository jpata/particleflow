"""Write CMS truth-graph events in the general ("full") layout read by the set-output models.

Input: pickles from ``postprocessing_truth.py``, one per production chunk. Output:
``<output>/train/*.parquet`` and ``<output>/test/*.parquet`` for
``mlpf/heptfds/cms_full``. The last ``--test-chunks`` chunks form the test split.

The target particles are exactly the truth-graph targets of the element-wise
datasets, one per anchoring element. Only the anchoring element is labelled
with its target; tracker and calorimeter hits are not stored, so the two hit
kinds are empty.
"""

import argparse
import pickle
from pathlib import Path

import awkward as ak
import fastjet
import numpy as np

from mlpf.conf import ParticleFeatures
from mlpf.data.full_targets import INSTANCE_FEATURES, LABEL_FEATURES, ORIGIN_PRIMARY

Y_FEATURES = ParticleFeatures.get_names()
TRACK_FEATURES = ["elemtype", "pt", "eta", "sin_phi", "cos_phi", "p", "charge", "is_gsf"]
CLUSTER_FEATURES = ["elemtype", "et", "eta", "sin_phi", "cos_phi", "energy", "is_ecal", "is_hcal", "is_hgcal", "is_hf"]
HIT_WIDTH = 15
TRACK_TYPES = {1: 0, 6: 1}  # local element code -> is_gsf
CLUSTER_TYPES = {4: 0, 5: 1, 12: 2, 8: 3}  # ECAL, HCAL, HGCal, HF
JET_PTCUT = 3.0
JETDEF = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4)


def _ptetaphie(p4):
    p4 = np.asarray(p4, dtype=np.float64).reshape(-1, 4)
    pt = np.hypot(p4[:, 0], p4[:, 1])
    return np.column_stack((pt, np.arcsinh(p4[:, 2] / np.maximum(pt, 1e-30)), np.arctan2(p4[:, 1], p4[:, 0]), p4[:, 3]))


def _jets(p4):
    index = -np.ones(len(p4), dtype=np.int64)
    if not len(p4):
        return np.zeros((0, 4), dtype=np.float32), index
    inputs = []
    for i, p in enumerate(p4):
        pseudojet = fastjet.PseudoJet(*map(float, p))
        pseudojet.set_user_index(i)
        inputs.append(pseudojet)
    sequence = fastjet.ClusterSequence(inputs, JETDEF)
    jets = fastjet.sorted_by_pt(sequence.inclusive_jets(JET_PTCUT))
    for ijet, jet in enumerate(jets):
        index[[c.user_index() for c in jet.constituents()]] = ijet
    return _ptetaphie([[j.px(), j.py(), j.pz(), j.E()] for j in jets]).astype(np.float32), index


def _class_pdg(pdg, charge):
    pdg = abs(int(pdg))
    return pdg if pdg in (22, 11, 13) else (211 if abs(charge) > 0 else 130)


def convert_event(event):
    xelem, y = event["Xelem"], event["ytarget"]
    typ = xelem["typ"].astype(np.int64)
    is_track = np.isin(typ, list(TRACK_TYPES))
    rows = np.flatnonzero(event["target_id"] > 0)
    number = np.zeros(len(xelem), dtype=np.int64)
    number[rows] = np.arange(1, len(rows) + 1)

    targetjets, jet_idx = _jets(event["target_p4"][rows])
    targets = np.zeros((len(rows), len(Y_FEATURES)), dtype=np.float32)
    for name in ("pt", "eta", "sin_phi", "cos_phi", "energy", "ispu", "generatorStatus", "simulatorStatus"):
        targets[:, Y_FEATURES.index(name)] = y[name][rows]
    targets[:, Y_FEATURES.index("gp_to_track")] = y["cp_to_track"][rows]
    targets[:, Y_FEATURES.index("gp_to_cluster")] = y["cp_to_cluster"][rows]
    charge = y["charge"][rows].astype(np.float32)
    pdg = np.array([_class_pdg(p, q) for p, q in zip(y["pid"][rows], charge)], dtype=np.float32).reshape(-1)
    # As in the element-wise loader: a neutral label on a track becomes a charged hadron of the track's charge.
    # (The loader in turn makes charged labels without a track neutral.)
    on_track = is_track[rows] & np.isin(pdg, (130, 22))
    pdg[on_track] = 211
    charge[on_track] = xelem["charge"][rows][on_track]
    targets[:, 0] = pdg
    targets[:, Y_FEATURES.index("charge")] = charge
    targets[:, Y_FEATURES.index("jet_idx")] = jet_idx
    targets[:, Y_FEATURES.index("particle_number")] = np.arange(1, len(rows) + 1)

    instances = np.zeros((len(rows), len(INSTANCE_FEATURES)), dtype=np.float32)
    instances[:, 0] = instances[:, 1] = np.arange(1, len(rows) + 1)
    instances[:, 2] = ORIGIN_PRIMARY
    instances[:, 3] = pdg
    instances[:, 4] = charge
    for column, name in enumerate(("pt", "eta", "sin_phi", "cos_phi", "energy"), start=5):
        instances[:, column] = targets[:, Y_FEATURES.index(name)]

    labels = np.zeros((len(xelem), len(LABEL_FEATURES)), dtype=np.float32)
    labels[rows, 0] = labels[rows, 1] = number[rows]
    labels[rows, 2] = ORIGIN_PRIMARY
    labels[rows, 3] = 1.0

    common = np.column_stack((np.zeros(len(xelem)), xelem["pt"], xelem["eta"], np.sin(xelem["phi"]), np.cos(xelem["phi"]), xelem["energy"]))
    track_extra = np.column_stack((xelem["charge"], [TRACK_TYPES.get(t, 0) for t in typ]))
    cluster_extra = np.eye(4)[[CLUSTER_TYPES.get(t, 0) for t in typ]]
    x_track = np.column_stack((common, track_extra))[is_track].astype(np.float32)
    x_cluster = np.column_stack((common, cluster_extra))[~is_track].astype(np.float32)

    gen = np.array([p.p4 for p in event["gen"] if abs(p.pdg_id) not in (12, 14, 16)], dtype=np.float64).reshape(-1, 4)
    target_energy = float(targets[:, Y_FEATURES.index("energy")].astype(np.float64).sum())
    unlabelled = float(sum(event["truth"][i].p4[3] for i in event["unmatched_truth"]))
    empty_hits = np.zeros((0, HIT_WIDTH), dtype=np.float32)
    empty_labels = np.zeros((0, len(LABEL_FEATURES)), dtype=np.float32)
    return {
        "X_track": x_track,
        "X_cluster": x_cluster,
        "X_hit_tracker": empty_hits,
        "X_hit_calo": empty_hits,
        "ylabel_track": labels[is_track],
        "ylabel_cluster": labels[~is_track],
        "ylabel_hit_tracker": empty_labels,
        "ylabel_hit_calo": empty_labels,
        "target_particles": targets,
        "target_instances": instances,
        "target_energy_accounting": np.array([target_energy + unlabelled, 0.0, unlabelled, target_energy]),
        "targetjet_full": targetjets,
        "genmet": np.array([np.hypot(*gen[:, :2].sum(axis=0))], dtype=np.float32),
        "genjet": _jets(gen)[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Directory of chunkNNN.pkl from postprocessing_truth.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-chunks", type=int, default=2)
    args = parser.parse_args()
    files = sorted(args.input.glob("*.pkl"))
    assert len(files) > args.test_chunks > 0
    for split, selected in (("train", files[: -args.test_chunks]), ("test", files[-args.test_chunks :])):
        events = []
        for path in selected:
            with path.open("rb") as handle:
                events += [convert_event(event) for event in pickle.load(handle)]
        columns = {}
        for name in events[0]:
            values = [event[name] for event in events]
            if values[0].ndim == 1:
                columns[name] = ak.from_numpy(np.stack(values))
            else:
                flat = ak.from_numpy(np.concatenate(values).astype(np.float32), regulararray=True)
                columns[name] = ak.unflatten(flat, [len(v) for v in values])
        (args.output / split).mkdir(parents=True, exist_ok=True)
        ak.to_parquet(ak.Array(columns), args.output / split / f"{split}.parquet")
        counts = [len(event["target_particles"]) for event in events]
        print(f"{args.input.name} {split}: {len(events)} events, targets per event mean {np.mean(counts):.0f}, max {max(counts)}")


if __name__ == "__main__":
    main()
