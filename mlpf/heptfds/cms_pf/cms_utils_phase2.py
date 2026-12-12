"""Phase-2 CMS truth-graph samples in the layout of the Run-3 ``cms_pf`` datasets.

Input: pickles written by ``mlpf/data/cms/postprocessing_truth.py`` (schema
``cms_truth_graph_v1``), one file per production chunk. The element table of
that postprocessing has only kinematics, so every other Run-3 input column is
zero. There are no PF candidates: ``ycand`` is all zeros.

Element types use the Run-3 codes so that ``pyg-cms-v1`` reads them unchanged:
track 1, GSF 6, barrel ECAL 4, barrel HCAL 5, HF 8, and HGCal tracksters 10
(the otherwise unused supercluster code). Targets anchored on calorimeter
elements are labelled photon or neutral hadron.
"""

import datetime
import pickle

import cms_utils
import fastjet
import numpy as np

X_FEATURES = cms_utils.X_FEATURES
Y_FEATURES = cms_utils.Y_FEATURES
HGCAL_TYPE_LOCAL, HGCAL_TYPE = 12, 10
JET_PTCUT = 3.0
CALO_CLASS = {11: 22, 211: 130, 13: 130}
JETDEF = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4)


def _ptetaphie(p4):
    p4 = np.asarray(p4, dtype=np.float64).reshape(-1, 4)
    pt = np.hypot(p4[:, 0], p4[:, 1])
    return np.column_stack((pt, np.arcsinh(p4[:, 2] / np.maximum(pt, 1e-30)), np.arctan2(p4[:, 1], p4[:, 0]), p4[:, 3]))


def _jets(p4):
    """anti-kT R=0.4 jets above 3 GeV, sorted by pT, with the jet index of every input (-1: none)."""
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


def convert_event(event):
    xelem, y = event["Xelem"], event["ytarget"]
    typ = xelem["typ"].astype(np.int64)
    typ[typ == HGCAL_TYPE_LOCAL] = HGCAL_TYPE
    columns = dict(
        typ_idx=[cms_utils.ELEM_LABELS_CMS.index(t) for t in typ],
        pt=xelem["pt"],
        eta=xelem["eta"],
        sin_phi=np.sin(xelem["phi"]),
        cos_phi=np.cos(xelem["phi"]),
        energy=xelem["energy"],
        charge=xelem["charge"],
        px=xelem["px"],
        py=xelem["py"],
        pz=xelem["pz"],
    )
    X = np.zeros((len(xelem), len(X_FEATURES)), dtype=np.float32)
    for name, values in columns.items():
        X[:, X_FEATURES.index(name)] = values

    valid = event["target_id"] > 0
    targetjets, jet_idx = _jets(event["target_p4"][valid])
    ytarget = np.zeros((len(y), len(Y_FEATURES)), dtype=np.float32)
    for name in Y_FEATURES[1:]:
        ytarget[:, Y_FEATURES.index(name)] = y[name]
    classes = [cms_utils.map_pdgid_to_candid(abs(int(pid)), charge) for pid, charge in zip(y["pid"], y["charge"])]
    # A target anchored on a calorimeter element has no track to carry a charged label:
    # electrons become photons, charged hadrons and muons become neutral hadrons.
    calo = ~np.isin(typ, (1, 6))
    classes = [CALO_CLASS.get(c, c) if is_calo else c for c, is_calo in zip(classes, calo)]
    ytarget[:, 0] = [cms_utils.CLASS_LABELS_CMS.index(c) for c in classes]
    ytarget[:, Y_FEATURES.index("jet_idx")] = -1
    ytarget[valid, Y_FEATURES.index("jet_idx")] = jet_idx

    gen = [p for p in event["gen"] if abs(p.pdg_id) not in (12, 14, 16)]
    gen_p4 = np.array([p.p4 for p in gen], dtype=np.float64).reshape(-1, 4)
    genjets, _ = _jets(gen_p4)
    pythia = np.column_stack(([p.pdg_id for p in gen], _ptetaphie(gen_p4))).astype(np.float32).reshape(-1, 5)
    return {
        "X": X,
        "ytarget": ytarget,
        "ycand": np.zeros_like(ytarget),
        "genmet": np.float32(np.hypot(*gen_p4[:, :2].sum(axis=0))),
        "genjets": genjets,
        "targetjets": targetjets,
        "pythia": pythia,
    }


def split_sample(path, train_frac=0.9):
    files = sorted(path.glob("*.pkl"))
    print("Found {} files in {}".format(len(files), path))
    split = int(train_frac * len(files))
    assert 0 < split < len(files)
    return {"train": generate_examples(files[:split]), "test": generate_examples(files[split:])}


def generate_examples(files):
    for fi in files:
        print(datetime.datetime.now(), "started reading file", fi)
        with open(fi, "rb") as handle:
            events = pickle.load(handle)
        for event in events:
            assert event["schema"] == "cms_truth_graph_v1"
            yield "{}_{}".format(fi.name, "_".join(map(str, event["event_id"]))), convert_event(event)
