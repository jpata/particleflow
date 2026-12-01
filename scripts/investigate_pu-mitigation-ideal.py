"""
investigate_pu-mitigation-ideal.py -- the IDEAL jet-energy ceiling of a perfect per-element PU regression.

Before training a soft isPU-fraction regression we want its ceiling: if the per-element pileup estimate
were perfect, how well would the reconstructed jets track the hard-scatter (gen) jets? This runs a priori
to the tfds conversion on the postprocessed ColliderML MLPF parquet, which carries BOTH

  * the per-element TRUTH pileup fraction  (pufrac_track / pufrac_cluster -- fractional, hit-level), and
  * the target particle label              (ytarget ispu -- the binarized/merging-based flag the current
                                             head regresses; ~binary, only ~0.4% of cluster targets merge)

It clusters AK4 jets from the RECO elements that carry a target particle (PDG!=0, i.e. perfect element
CLASSIFICATION -- so the comparison isolates the pileup/energy question) using the elements' RECO
4-vectors (cluster et/energy, track pt/p), under four pileup schemes:

  no cut            keep every element at full reco energy            (raw PU contamination)
  ispu < 0.5        drop elements whose target is pileup              (the current binary-label cut)
  pufrac < 0.5      drop elements >50% pileup energy                  (binary, hit-level truth)
  1 - pufrac        scale each element's energy by its hard fraction  (IDEAL soft regression)

and compares the matched jet response (reco pT / gen pT) and its spectrum to the hard-scatter genjet.
The gap between "ispu<0.5" and "1-pufrac" is the headroom a soft pufrac regression could recover: for a
partially contaminated cluster the binary cut keeps its full reco energy (PU included) or drops it whole,
while (1-pufrac) removes exactly the pileup fraction -> response ~1 with a tighter core.

Reads <data-dir>/*.parquet. numpy / awkward / fastjet / matplotlib. Runs locally (no torch, no model).

Usage:
  python scripts/investigate_pu-mitigation-ideal.py \
      --data-dir ~/projects/mlpf-pu/data/hf_v140/parquet/colliderml/ttbar_pu200 \
      --out plots/pu-mitigation/colliderml --exp ColliderML --rlabel "pp->ttbar 200 PU (13 TeV)"
"""

import argparse
import glob
import os

import awkward as ak
import fastjet
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep  # noqa: E402
import numpy as np  # noqa: E402

mplhep.style.use("CMS")
PLOT_EXP, PLOT_RLABEL = "ColliderML", None

# postprocessing.py column layouts
PDG, PT, ETA, SINP, COSP, ENE, ISPU = 0, 2, 3, 4, 5, 6, 7       # ytarget particle_feature_order
X_ET, X_ETA, X_SINP, X_COSP, X_ENE = 1, 2, 3, 4, 5             # X_cluster / X_track reco layout

# scheme key -> (label, color, ls). All but target_clean cluster RECO element energies (what MLPF sees
# as input); each applies an energy scale s(element) in [0,1]. target_clean clusters the TARGET particle
# energies (already the clean hard-scatter truth) with the binary ispu cut -> the true (b) ceiling, and
# isolates what the momentum regression must recover from the reco contamination.
SCHEMES = [
    ("nocut", "reco energy, no PU cut", "C7", "-"),
    ("ispu", "reco energy + perfect PU ID  (energy still PU-contaminated)", "C0", "-"),
    ("pufrac_cut", "reco energy, pufrac < 0.5 cut  (binary, hit-level)", "C1", "-"),
    ("ideal", "reco energy x (1 - pufrac)  (ideal soft regression)", "C3", "-"),
    ("target_clean", "target particles, PU removed  (acceptance-only ceiling)", "k", "--"),
]


def _label(ax):
    if PLOT_EXP == "CMS":
        mplhep.cms.label("Work in progress", data=False, rlabel=PLOT_RLABEL, ax=ax, fontsize=13)
    else:
        mplhep.label.exp_label(exp=PLOT_EXP, data=False, llabel="Simulation", rlabel=PLOT_RLABEL, ax=ax, fontsize=13)


def _match_response(gpt, geta, gphi, jpt, jeta, jphi, dr):
    """Greedy nearest-neighbour gen->reco match; return reco_pt/gen_pt for matched gen jets."""
    if len(gpt) == 0 or len(jpt) == 0:
        return []
    used, out = set(), []
    for i in range(len(gpt)):
        best, bj = dr, -1
        for j in range(len(jpt)):
            if j in used:
                continue
            dphi = np.arctan2(np.sin(gphi[i] - jphi[j]), np.cos(gphi[i] - jphi[j]))
            d = np.hypot(geta[i] - jeta[j], dphi)
            if d < best:
                best, bj = d, j
        if bj >= 0:
            used.add(bj)
            out.append(jpt[bj] / gpt[i])
    return out


def _to2d(x, k):
    """per-event awkward (var * [k floats], with inner/outer options) -> dense (n, k) numpy."""
    x = ak.drop_none(ak.fill_none(x, 0.0, axis=-1))
    arr = ak.to_numpy(x)
    return arr.reshape(-1, k) if arr.size else np.zeros((0, k))


def _event(gen, pt, eta, phi, ene, pu, ispu, tpt, teta, tphi, tene, jetdef, jet_ptcut, match_dr, resp, jetpt, genpt_all):
    """Cluster/match one event for every scheme. `gen` is (gpt, geta, gphi); the element arrays are all
    pre-masked to real particles (target PDG!=0). Accumulates into resp / jetpt / genpt_all in place.

    Reco schemes use the element's RECO kinematics (direction + energy) -- what the detector/MLPF sees.
    target_clean uses the TARGET particle's own kinematics (gen direction + clean energy) -- the true
    reconstructable-truth ceiling, so its only departure from the gen jets is detector acceptance."""
    gpt, geta, gphi = gen
    keep = gpt > jet_ptcut
    gpt, geta, gphi = gpt[keep], geta[keep], gphi[keep]
    genpt_all.append(gpt)
    if len(pt) == 0:
        return
    pu = np.clip(pu, 0.0, 1.0)
    # (key, pt, eta, phi, energy, scale)
    jobs = [("nocut", pt, eta, phi, ene, np.ones_like(pu)),
            ("ispu", pt, eta, phi, ene, (ispu < 0.5).astype(float)),
            ("pufrac_cut", pt, eta, phi, ene, (pu < 0.5).astype(float)),
            ("ideal", pt, eta, phi, ene, 1.0 - pu),
            ("target_clean", tpt, teta, tphi, tene, (ispu < 0.5).astype(float))]
    for key, cpt, ceta, cphi, cene, s in jobs:
        sel = s > 0
        if not sel.any():
            continue
        spt, se = cpt[sel] * s[sel], cene[sel] * s[sel]
        vec = ak.zip({"px": spt * np.cos(cphi[sel]), "py": spt * np.sin(cphi[sel]),
                      "pz": spt * np.sinh(ceta[sel]), "E": se})
        jets = fastjet.ClusterSequence(vec, jetdef).inclusive_jets(min_pt=jet_ptcut)
        jpt = ak.to_numpy(np.hypot(jets["px"], jets["py"]))
        jeta = ak.to_numpy(np.arcsinh(jets["pz"] / np.where(jpt > 0, jpt, 1.0)))
        jphi = ak.to_numpy(np.arctan2(jets["py"], jets["px"]))
        jetpt[key].append(jpt[jpt > jet_ptcut])
        resp[key] += _match_response(gpt, geta, gphi, jpt, jeta, jphi, match_dr)


def _finalize(resp, jetpt, genpt_all):
    out = {"gen_pt": np.concatenate(genpt_all) if genpt_all else np.array([])}
    for k, *_ in SCHEMES:
        out[f"resp_{k}"] = np.array(resp[k])
        out[f"jetpt_{k}"] = np.concatenate(jetpt[k]) if jetpt[k] else np.array([])
    return out


def load(data_dir, nfiles, jet_ptcut, match_dr):
    """Read the postprocessed MLPF parquet (X_cluster/X_track + ytarget_* + pufrac_* + genjet)."""
    jetdef = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4)
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.parquet"), recursive=True))[:nfiles]
    if not files:
        raise FileNotFoundError(f"no parquet under {data_dir}")
    resp = {k: [] for k, *_ in SCHEMES}; jetpt = {k: [] for k, *_ in SCHEMES}; genpt_all = []
    for f in files:
        a = ak.from_parquet(f)
        for ev in range(len(a["genjet"])):
            g = _to2d(a["genjet"][ev], 4)                          # genjet layout [pt, eta, phi, E]
            cols = {k: [] for k in ("pt", "eta", "phi", "ene", "pu", "ispu", "tpt", "teta", "tphi", "tene")}
            for xk, yk, pk in [("X_cluster", "ytarget_cluster", "pufrac_cluster"), ("X_track", "ytarget_track", "pufrac_track")]:
                X = _to2d(a[xk][ev], 17); Y = _to2d(a[yk][ev], 14)
                pf = ak.to_numpy(ak.drop_none(ak.fill_none(a[pk][ev], 0.0)))
                if X.shape[0] == 0:
                    continue
                m = Y[:, PDG] != 0                                  # real particle on this element
                cols["pt"].append(X[m, X_ET]); cols["eta"].append(X[m, X_ETA])
                cols["phi"].append(np.arctan2(X[m, X_SINP], X[m, X_COSP]))
                cols["ene"].append(X[m, X_ENE]); cols["pu"].append(pf[m]); cols["ispu"].append(Y[m, ISPU])
                cols["tpt"].append(Y[m, PT]); cols["teta"].append(Y[m, ETA])
                cols["tphi"].append(np.arctan2(Y[m, SINP], Y[m, COSP])); cols["tene"].append(Y[m, ENE])
            c = {k: (np.concatenate(v) if v else np.array([])) for k, v in cols.items()}
            _event((g[:, 0], g[:, 1], g[:, 2]), c["pt"], c["eta"], c["phi"], c["ene"], c["pu"], c["ispu"],
                   c["tpt"], c["teta"], c["tphi"], c["tene"], jetdef, jet_ptcut, match_dr, resp, jetpt, genpt_all)
    return _finalize(resp, jetpt, genpt_all), len(files)


def load_tfds(tfds_dir, nev, split, jet_ptcut, match_dr):
    """Read the full TFDS 1.4.0 on the cluster (combined X / ytarget / pufrac per element + genjets)."""
    import tensorflow_datasets as tfds
    jetdef = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4)
    ds = tfds.builder_from_directory(tfds_dir).as_data_source(split=split)  # ArrayRecord -> random access
    resp = {k: [] for k, *_ in SCHEMES}; jetpt = {k: [] for k, *_ in SCHEMES}; genpt_all = []
    nev = min(nev, len(ds))
    for i in range(nev):
        rec = ds[i]
        X = np.asarray(rec["X"]); Y = np.asarray(rec["ytarget"]); pf = np.asarray(rec["pufrac"]); g = np.asarray(rec["genjets"])
        m = Y[:, PDG] != 0                                          # real particle on this element
        pt = X[m, X_ET]; eta = X[m, X_ETA]; phi = np.arctan2(X[m, X_SINP], X[m, X_COSP])
        teta = Y[m, ETA]; tphi = np.arctan2(Y[m, SINP], Y[m, COSP])
        _event((g[:, 0], g[:, 1], g[:, 2]), pt, eta, phi, X[m, X_ENE], pf[m], Y[m, ISPU],
               Y[m, PT], teta, tphi, Y[m, ENE], jetdef, jet_ptcut, match_dr, resp, jetpt, genpt_all)
    return _finalize(resp, jetpt, genpt_all), nev


PLOT_KEYS = None  # None -> all SCHEMES; else a set of scheme keys to draw


def _schemes():
    return [s for s in SCHEMES if PLOT_KEYS is None or s[0] in PLOT_KEYS]


def _iqr(x):
    if len(x) < 2:
        return np.nan, np.nan
    q16, q50, q84 = np.percentile(x, [16, 50, 84])
    return q50, (q84 - q16) / 2


def plot_response(d, out):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    bins = np.linspace(0, 2.5, 60)
    for key, lab, color, ls in _schemes():
        r = d[f"resp_{key}"]
        if len(r) == 0:
            continue
        M, iqr = _iqr(r)
        ax.hist(r, bins=bins, histtype="step", lw=2, color=color, ls=ls, density=True,
                label=f"{lab}   M={M:.2f}, IQR={iqr:.2f}")
    ax.axvline(1.0, color="gray", lw=1, ls=":")
    ax.set_xlabel("jet response  (reco pT / gen pT)"); ax.set_ylabel("normalised matched jets")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    _label(ax)
    fig.tight_layout()
    path = os.path.join(out, "ideal_jet_response.pdf")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {path}")


def plot_spectrum(d, out, jet_ptcut):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    bins = np.logspace(np.log10(jet_ptcut), 2.7, 40)
    ax.hist(d["gen_pt"], bins=bins, histtype="step", lw=2.5, color="k", ls="--", label="gen jets (hard scatter)")
    for key, lab, color, ls in _schemes():
        pt = d[f"jetpt_{key}"]
        if len(pt) == 0:
            continue
        ax.hist(pt, bins=bins, histtype="step", lw=2, color=color, ls=ls, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("jet pT [GeV]"); ax.set_ylabel("jets")
    ax.legend(fontsize=8.5, frameon=False)
    _label(ax)
    fig.tight_layout()
    path = os.path.join(out, "ideal_jet_pt.pdf")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", help="dir of postprocessed MLPF parquet (with pufrac_* and genjet)")
    ap.add_argument("--tfds-dir", help="TFDS 1.4.0 directory (combined X/ytarget/pufrac/genjets); full-stats alternative")
    ap.add_argument("--split", default="test", help="TFDS split to read")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nfiles", type=int, default=20, help="parquet shards (--data-dir mode)")
    ap.add_argument("--nev", type=int, default=2000, help="events (--tfds-dir mode)")
    ap.add_argument("--jet-ptcut", type=float, default=10.0)
    ap.add_argument("--match-dr", type=float, default=0.2)
    ap.add_argument("--exp", default="ColliderML")
    ap.add_argument("--rlabel", default=None)
    ap.add_argument("--schemes", default=None,
                    help="comma-separated scheme keys to plot (default all): " + ",".join(k for k, *_ in SCHEMES))
    args = ap.parse_args()
    if not args.data_dir and not args.tfds_dir:
        ap.error("give --data-dir (parquet) or --tfds-dir (TFDS)")

    global PLOT_EXP, PLOT_RLABEL, PLOT_KEYS
    PLOT_EXP, PLOT_RLABEL = args.exp, args.rlabel
    if args.schemes:
        PLOT_KEYS = set(args.schemes.split(","))
    os.makedirs(args.out, exist_ok=True)
    if args.tfds_dir:
        d, n = load_tfds(args.tfds_dir, args.nev, args.split, args.jet_ptcut, args.match_dr)
        print(f"{n} events (TFDS {args.split}) -> {args.out}")
    else:
        d, n = load(args.data_dir, args.nfiles, args.jet_ptcut, args.match_dr)
        print(f"{n} files -> {args.out}")
    for k, lab, *_ in SCHEMES:
        M, iqr = _iqr(d[f"resp_{k}"])
        print(f"  {lab:40s} matched={len(d[f'resp_{k}']):6d}  response M={M:.3f}  IQR={iqr:.3f}")
    plot_response(d, args.out)
    plot_spectrum(d, args.out, args.jet_ptcut)
    print("done.")


if __name__ == "__main__":
    main()
