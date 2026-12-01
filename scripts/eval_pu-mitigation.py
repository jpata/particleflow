"""
pu_eval.py -- evaluate the MLPF per-element pileup head (robustness + performance).

The pileup head (model.use_pu_head) predicts, for every input element, P(pileup): the
probability that the element belongs to a pileup interaction rather than the hard scatter.
This script takes a finished training's run directory and produces a standard set of plots
so the PU head can be judged the same way across detectors (ColliderML, CMS Phase-2) and runs.

It reads only the prediction parquets the training already wrote (preds_step_<N>/) and the
per-step history jsons -- no model, no GPU, no torch. Pure numpy / awkward / matplotlib / mplhep.

Plots written to --out:
  loss_curves.pdf        Total loss and the pileup loss (Classification_pu) vs step, train + valid.
  pu_prob.pdf            P(pileup) distribution, hard scatter vs pileup, as two curves.
  puscore_vs_pt.pdf      median P(pileup) vs truth pT, hard scatter vs pileup separately, IQR band.
  roc_by_type.pdf        ROC (pileup vs hard scatter) split by truth particle type, AUC in legend.
  pu_prob_vs_pt_2d.pdf   2D map of P(pileup) vs truth pT (each pT column normalised to 1).

Physics performance AFTER applying the PU mitigation (cut P(pileup) < 0.5 on the head output,
the same 0.5 used as the training label threshold):
  particle_pt.pdf        particle pT: gen (hard scatter) vs predicted, before and after the PU cut.
  jet_pt.pdf             jet pT (AK4): gen jets, target jets (truth PU cut), pred jets (learned PU cut).
  jet_response.pdf       jet pT response (pred_nopu / gen) vs gen-jet pT, median with IQR band.
  jet_response_inclusive.pdf  inclusive response distribution (the peak), median & IQR in the legend.
  jet_resolution.pdf     jet pT resolution = IQR / median of the response, vs gen-jet pT.
  jet_efficiency.pdf     fraction of gen jets matched to a reco jet, vs gen-jet pT.
  jet_purity.pdf         fraction of reco jets matched to a gen jet, vs reco-jet pT (1 - fake rate).
  jet_pt_2d.pdf          2D gen-jet pT vs reco-jet pT per collection (tests the pT, not just counts).

Jets are anti-kt R=0.4 (AK4); gen jets are the hard-scatter, final-state, neutrino-removed
measurable-truth reference from the postprocessing. The pred_nopu jets apply the learned flag.

Scope: elements that carry a truth particle (target cls_id != 0). The truth label is the
per-element `ispu` (pileup energy share of the matched target), binarised at 0.5; the score is
the head's P(pileup). Truth pT (target.pt) is used for the pT dependence.

Usage:
  python scripts/pu_eval.py --run-dir /shared/mlpf-pu/runs/cms-phase2-pu200-puhead \
      --out plots/pu-mitigation/phase2 --title "CMS Phase-2 ttbar 200PU"
  python scripts/pu_eval.py --run-dir /shared/mlpf-pu/runs/pu200-puhead-v1 \
      --out plots/pu-mitigation/colliderml --title "ColliderML ttbar PU200"
"""

import argparse
import glob
import json
import os

import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import mplhep  # noqa: E402
import numpy as np  # noqa: E402

mplhep.style.use("CMS")

# cls_id is the class INDEX into CLASS_LABELS. Both colliderml and cms_phase2 use
# [0, 211, 130, 22, 11, 13], i.e. index -> particle below. Index 0 ("none") = no target.
CLASS_NAMES = ["none", "charged hadron", "neutral hadron", "photon", "electron", "muon"]
PT_BINS = np.logspace(0, 2.2, 16)   # truth pT profile bins (1 .. ~160 GeV)
PT_2D = np.logspace(0, 2.2, 25)     # 2D map pT bins
SCORE_BINS = np.linspace(0, 1, 41)  # P(pileup) bins


# experiment label (top-left) and sample label (top-right); set from CLI in main().
PLOT_EXP = "CMS"
PLOT_LLABEL = "Work in progress"   # drawn after "<exp> Simulation"; "" -> just "<exp> Simulation"
PLOT_RLABEL = None                 # top-right, e.g. "pp->ttbar 200 PU (13 TeV)"


def _cms_label(ax, note=None):  # `note` accepted for back-compat but no longer drawn on-plot
    if PLOT_EXP == "CMS":  # keep the official CMS styling
        mplhep.cms.label(PLOT_LLABEL, data=False, rlabel=PLOT_RLABEL, ax=ax, fontsize=14)
    else:
        mplhep.label.exp_label(exp=PLOT_EXP, data=False, llabel=PLOT_LLABEL, rlabel=PLOT_RLABEL, ax=ax, fontsize=14)


def _save(fig, out, name):
    fig.tight_layout()
    path = os.path.join(out, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", path)


# ----------------------------------------------------------------------------- data
def load_predictions(run_dir, preds_step):
    """Flatten (score, label, pt, pid) over all prediction parquets of one step.

    score = P(pileup) from the head; label = truth ispu binarised to {0 hard scatter, 1 pileup};
    pt = truth pT; pid = truth class index. Only elements with a truth particle are kept.
    """
    pdir = os.path.join(run_dir, f"preds_step_{preds_step}")
    files = sorted(glob.glob(os.path.join(pdir, "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no prediction parquets under {pdir}")
    score, label, ispu_raw, pt, pid = [], [], [], [], []
    for f in files:
        p = ak.from_parquet(f)["particles"]
        tgt, pred = p["target"], p["pred"]
        cls = ak.to_numpy(ak.flatten(tgt["cls_id"]))
        real = cls != 0  # elements with a truth particle
        tpu = ak.to_numpy(ak.flatten(tgt["ispu"]))[real]
        score.append(ak.to_numpy(ak.flatten(pred["ispu"]))[real])
        ispu_raw.append(tpu)                        # fractional pileup energy share (truth)
        label.append((tpu >= 0.5).astype(int))      # binarised label used in training / here
        pt.append(ak.to_numpy(ak.flatten(tgt["pt"]))[real])
        pid.append(cls[real].astype(int))
    d = dict(score=np.concatenate(score), label=np.concatenate(label), ispu_raw=np.concatenate(ispu_raw),
             pt=np.concatenate(pt), pid=np.concatenate(pid))
    print(f"  {len(files)} files, {len(d['score'])} target particles, pileup fraction {d['label'].mean():.3f}")
    return d


PU_THRESHOLDS = [0.1, 0.5, 0.9]  # MLPF PU-prob cut points: KEEP predicted particles with PUprob < X


# jet series drawn on the physics plots: key -> (label, color, linestyle). The jets are built from
# the KEPT (hard-scatter-like) particles, i.e. those with PUprob < X -- hence the "PUprob<X" label.
# References: target jets (truth particles, truth PU cut) = gen-level ideal; MLPF jets (truth PU cut)
# = predicted particles with the TRUTH isPU flag = what a perfect pileup head would give.
JET_SERIES = [
    ("target_nopu", "target jets, PU removed (acceptance ceiling)", "C2", ":"),
    ("mlpf_truthcut", "MLPF jets (truth PU cut)", "C4", "-."),
] + [
    (f"pred_{x}", f"MLPF jets (PUprob<{x})", c, "-") for x, c in zip(PU_THRESHOLDS, ["C0", "C1", "C3"])
] + [
    # PUPPI-style: no cut, scale each particle's 4-momentum by (1 - PUprob) instead of keep/drop
    ("mlpf_soft", "MLPF jets (PUPPI-weighted)", "C5", "-"),
]


def _ep(px, py, pz):
    """(pt, eta, phi) from cartesian momentum components (awkward or numpy)."""
    pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.where(pt > 0, pt, 1.0)), np.arctan2(py, px)


def _cluster(pt, eta, phi, e, jetdef, ptcut):
    """anti-kt jets of per-event particle lists; returns per-event (pt, eta, phi) jagged arrays."""
    import fastjet
    vec = ak.zip({"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta), "E": e})
    jets = fastjet.ClusterSequence(vec, jetdef).inclusive_jets(min_pt=ptcut)
    return _ep(jets.px, jets.py, jets.pz)


def _match(gen, reco, dr):
    """Match each gen jet to the nearest reco jet within dR<dr; return matched (gen_pt, reco_pt)."""
    (gpt, geta, gphi), (rpt, reta, rphi) = gen, reco
    mg, mr = [], []
    for i in range(len(gpt)):
        ge, ga, gp = ak.to_numpy(gpt[i]), ak.to_numpy(geta[i]), ak.to_numpy(gphi[i])
        re, ra, rp = ak.to_numpy(rpt[i]), ak.to_numpy(reta[i]), ak.to_numpy(rphi[i])
        if len(ge) == 0 or len(re) == 0:
            continue
        for k in range(len(ge)):
            dphi = np.arctan2(np.sin(gp[k] - rp), np.cos(gp[k] - rp))
            d = np.hypot(ga[k] - ra, dphi)
            j = int(np.argmin(d))
            if d[j] < dr:
                mg.append(ge[k]); mr.append(re[j])
    return np.array(mg), np.array(mr)


def load_physics(run_dir, preds_step, jet_ptcut=10.0, match_dr=0.1):
    """Particle- and jet-level quantities for the post-PU-mitigation physics plots.

    Jets are anti-kt R=0.4 (AK4) with pT > jet_ptcut. `gen` jets are the hard-scatter,
    neutrino-removed measurable-truth reference (from the dataset). For each PU-prob threshold X we
    cluster the PREDICTED particles that survive the cut (remove PUprob>X), and we also cluster the
    target particles with the TRUTH flag (ideal PU removal). Each clustered collection is matched to
    the gen jets (dR<match_dr) for the response/resolution. Returns flat arrays per collection.
    """
    import fastjet
    jetdef = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4)
    files = sorted(glob.glob(os.path.join(run_dir, f"preds_step_{preds_step}", "**", "*.parquet"), recursive=True))
    coll = ["gen"] + [k for k, *_ in JET_SERIES]
    parts = {k: [] for k in ["part_gen", "part_pred_all", "part_pred_truthcut"] + [f"part_pred_{x}" for x in PU_THRESHOLDS]}
    jag = {c: ([], [], []) for c in coll}   # per-event (pt, eta, phi) jagged, concatenated at the end
    for f in files:
        a = ak.from_parquet(f)
        tgt, pred = a["particles"]["target"], a["particles"]["pred"]
        t_cls = ak.to_numpy(ak.flatten(tgt["cls_id"])); t_pt = ak.to_numpy(ak.flatten(tgt["pt"]))
        t_pu = ak.to_numpy(ak.flatten(tgt["ispu"]))
        p_cls = ak.to_numpy(ak.flatten(pred["cls_id"])); p_pt = ak.to_numpy(ak.flatten(pred["pt"]))
        p_pu = ak.to_numpy(ak.flatten(pred["ispu"]))
        parts["part_gen"].append(t_pt[(t_cls != 0) & (t_pu < 0.5)])
        parts["part_pred_all"].append(p_pt[p_cls != 0])
        # pred particles with the TRUTH isPU flag = perfect pileup head: keep a prediction only where
        # the element is truly hard scatter (has a target with ispu<0.5); pileup/no-target -> removed.
        parts["part_pred_truthcut"].append(p_pt[(p_cls != 0) & (t_cls != 0) & (t_pu < 0.5)])
        for x in PU_THRESHOLDS:
            parts[f"part_pred_{x}"].append(p_pt[(p_cls != 0) & (p_pu < x)])

        def _add(c, triple):
            if c not in jag:        # series filtered out via --jet-schemes
                return
            for lst, arr in zip(jag[c], triple):
                lst.append(arr)
        g = a["jets"]["gen"]
        _add("gen", _ep(g["x"], g["y"], g["z"]))
        tm = (tgt["cls_id"] != 0) & (tgt["ispu"] < 0.5)
        _add("target_nopu", _cluster(tgt["pt"][tm], tgt["eta"][tm], tgt["phi"][tm], tgt["energy"][tm], jetdef, jet_ptcut))
        # perfect pileup head: keep a prediction only where the element is truly hard scatter
        ptm = (pred["cls_id"] != 0) & (tgt["cls_id"] != 0) & (tgt["ispu"] < 0.5)
        _add("mlpf_truthcut", _cluster(pred["pt"][ptm], pred["eta"][ptm], pred["phi"][ptm], pred["energy"][ptm], jetdef, jet_ptcut))
        for x in PU_THRESHOLDS:
            pm = (pred["cls_id"] != 0) & (pred["ispu"] < x)
            _add(f"pred_{x}", _cluster(pred["pt"][pm], pred["eta"][pm], pred["phi"][pm], pred["energy"][pm], jetdef, jet_ptcut))
        # PUPPI-style soft weighting: keep every predicted particle but scale its pT/energy by (1-PUprob)
        sm = pred["cls_id"] != 0
        w = 1.0 - pred["ispu"]
        _add("mlpf_soft", _cluster(pred["pt"][sm] * w[sm], pred["eta"][sm], pred["phi"][sm], pred["energy"][sm] * w[sm], jetdef, jet_ptcut))

    out = {k: np.concatenate(v) if v else np.array([]) for k, v in parts.items()}
    jag = {c: tuple(ak.concatenate(x) for x in trip) for c, trip in jag.items()}
    gen_pt = ak.to_numpy(ak.flatten(jag["gen"][0]))
    out["jet_gen"] = gen_pt[gen_pt > jet_ptcut]
    for c, *_ in JET_SERIES:
        cpt = ak.to_numpy(ak.flatten(jag[c][0]))
        out[f"jet_{c}"] = cpt[cpt > jet_ptcut]
        mg, mr = _match(jag["gen"], jag[c], match_dr)      # gen -> reco: response, 2D, efficiency
        ok = mg > jet_ptcut
        out[f"mgen_{c}"], out[f"mreco_{c}"] = mg[ok], mr[ok]
        rm, _ = _match(jag[c], jag["gen"], match_dr)       # reco -> gen: purity (fraction of reco with a gen match)
        out[f"rmatched_{c}"] = rm[rm > jet_ptcut]
    return out


def latest_preds_step(run_dir):
    steps = [int(os.path.basename(p).split("_")[-1]) for p in glob.glob(os.path.join(run_dir, "preds_step_*"))]
    if not steps:
        raise FileNotFoundError(f"no preds_step_* under {run_dir}")
    return max(steps)


# ------------------------------------------------------------------------- metrics
def roc(score, label):
    """Manual ROC for a binary score (positive class = pileup, label==1). Returns fpr, tpr, auc."""
    order = np.argsort(-score, kind="mergesort")
    label = label[order]
    tp = np.cumsum(label == 1)
    fp = np.cumsum(label == 0)
    P, N = max(int((label == 1).sum()), 1), max(int((label == 0).sum()), 1)
    tpr, fpr = tp / P, fp / N
    fpr = np.concatenate([[0], fpr])
    tpr = np.concatenate([[0], tpr])
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))  # trapezoid, numpy-version-proof
    return fpr, tpr, auc


def profile(x, y, bins):
    """Median y (+ IQR q25/q75) of y in log-x bins; returns centres, median, q25, q75."""
    idx = np.digitize(x, bins) - 1
    cx, md, lo, hi = [], [], [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() < 10:
            continue
        cx.append(np.sqrt(bins[b] * bins[b + 1]))
        md.append(np.median(y[m]))
        lo.append(np.percentile(y[m], 25))
        hi.append(np.percentile(y[m], 75))
    return np.array(cx), np.array(md), np.array(lo), np.array(hi)


# --------------------------------------------------------------------------- plots
def plot_loss_curves(run_dir, out, title):
    files = sorted(glob.glob(os.path.join(run_dir, "history", "step_*.json")),
                   key=lambda p: int(os.path.basename(p).split("_")[-1].split(".")[0]))
    # x-axis in epochs, read from the per-checkpoint `epoch` the trainer logs (= step * batch / n_train)
    epochs, tr_tot, va_tot, tr_pu, va_pu = [], [], [], [], []
    for f in files:
        d = json.load(open(f))
        epochs.append(d["epoch"])
        tr_tot.append(d["train"]["Total_unweighted"]); va_tot.append(d["valid"]["Total_unweighted"])
        tr_pu.append(d["train"]["Classification_pu"]); va_pu.append(d["valid"]["Classification_pu"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    a1.plot(epochs, tr_tot, label="train"); a1.plot(epochs, va_tot, label="valid")
    a1.set_xlabel("epoch"); a1.set_ylabel("total loss (unweighted)"); a1.legend()
    a2.plot(epochs, tr_pu, label="train"); a2.plot(epochs, va_pu, label="valid")
    a2.set_xlabel("epoch"); a2.set_ylabel(r"pileup loss  $\mathrm{Classification\_pu}$"); a2.legend()
    for a in (a1, a2):
        _cms_label(a)
    _save(fig, out, "loss_curves.pdf")


def plot_target_ispu(d, out, title):
    """Truth target distribution: how the per-element isPU flag looks, signal vs pileup counts, and
    how often targets are 'merged' (0 < ispu < 1, from calo overlap) -- i.e. whether the 0.5 label
    threshold is representative and whether the target definition is well posed."""
    v = d["ispu_raw"]
    n = len(v)
    nsig = int((v < 0.5).sum()); npu = n - nsig
    merged = float(((v > 1e-6) & (v < 1 - 1e-6)).mean())
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(v, bins=np.linspace(0, 1, 51), histtype="stepfilled", color="C2", alpha=0.3, lw=0)
    ax.hist(v, bins=np.linspace(0, 1, 51), histtype="step", color="C2", lw=2)
    ax.axvline(0.5, ls="--", color="k", lw=1, label="label threshold 0.5")
    ax.set_xlabel("target ispu  (pileup energy share)"); ax.set_ylabel("target particles"); ax.set_yscale("log")
    ax.text(0.5, 0.80,
            f"signal (<0.5): {nsig:,}  ({nsig / n:.1%})\n"
            f"pileup (≥0.5): {npu:,}  ({npu / n:.1%})\n"
            f"merged 0<ispu<1: {merged:.2%}",
            transform=ax.transAxes, ha="center", va="top", fontsize=11)
    ax.legend(loc="upper left")
    _cms_label(ax, note=title)
    _save(fig, out, "target_ispu.pdf")


def plot_pu_prob(d, out, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    for lab, name, color in [(0, "hard scatter", "C0"), (1, "pileup", "C3")]:
        sel = d["label"] == lab
        ax.hist(d["score"][sel], bins=SCORE_BINS, histtype="step", density=True, lw=2, color=color, label=name)
    ax.set_xlabel("P(pileup)"); ax.set_ylabel("normalised elements"); ax.set_yscale("log"); ax.legend()
    _cms_label(ax, note=title)
    _save(fig, out, "pu_prob.pdf")


def plot_score_vs_pt(d, out, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    for lab, name, color in [(0, "hard scatter", "C0"), (1, "pileup", "C3")]:
        sel = d["label"] == lab
        cx, md, lo, hi = profile(d["pt"][sel], d["score"][sel], PT_BINS)
        ax.plot(cx, md, "-o", ms=4, color=color, label=name)
        ax.fill_between(cx, lo, hi, color=color, alpha=0.2)
    ax.set_xscale("log"); ax.set_xlabel("truth pT [GeV]"); ax.set_ylabel("median P(pileup)  (IQR band)")
    ax.set_ylim(-0.02, 1.02); ax.legend()
    _cms_label(ax, note=title)
    _save(fig, out, "puscore_vs_pt.pdf")


def plot_roc_by_type(d, out, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    _, _, auc_all = roc(d["score"], d["label"])
    ax.plot(*roc(d["score"], d["label"])[:2], color="k", lw=2, label=f"all (AUC {auc_all:.3f})")
    for pid in sorted(np.unique(d["pid"])):
        if pid == 0:
            continue
        sel = d["pid"] == pid
        if sel.sum() < 50 or len(np.unique(d["label"][sel])) < 2:
            continue
        fpr, tpr, auc = roc(d["score"][sel], d["label"][sel])
        name = CLASS_NAMES[pid] if pid < len(CLASS_NAMES) else f"pid {pid}"
        ax.plot(fpr, tpr, lw=1.5, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("hard-scatter mis-tag rate (FPR)"); ax.set_ylabel("pileup efficiency (TPR)"); ax.legend(fontsize=11)
    _cms_label(ax, note=title)
    _save(fig, out, "roc_by_type.pdf")


def plot_pu_prob_vs_pt_2d(d, out, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    H, xe, ye = np.histogram2d(d["pt"], d["score"], bins=[PT_2D, SCORE_BINS])
    Hn = H / np.clip(H.sum(axis=1, keepdims=True), 1, None)  # normalise each pT column
    im = ax.pcolormesh(xe, ye, Hn.T, cmap="viridis")
    ax.set_xscale("log"); ax.set_xlabel("truth pT [GeV]"); ax.set_ylabel("P(pileup)")
    fig.colorbar(im, ax=ax, label="fraction per pT column")
    _cms_label(ax, note=title)
    _save(fig, out, "pu_prob_vs_pt_2d.pdf")


JET_PT_BINS = np.logspace(1, 3, 24)     # 10 .. 1000 GeV (jet pT cut >= 10 GeV)
PART_PT_BINS = np.logspace(-0.5, 2.5, 40)
LEG_FS = 9                               # compact legend font for the multi-curve jet plots


def plot_particle_pt(ph, out, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(ph["part_gen"], bins=PART_PT_BINS, histtype="step", lw=2, color="C2", ls=":", label="target (truth PU cut)")
    ax.hist(ph["part_pred_all"], bins=PART_PT_BINS, histtype="step", lw=1.5, color="gray", label="MLPF (no cut)")
    ax.hist(ph["part_pred_truthcut"], bins=PART_PT_BINS, histtype="step", lw=2, color="C4", ls="-.", label="MLPF (truth PU cut)")
    for x, c in zip(PU_THRESHOLDS, ["C0", "C1", "C3"]):
        ax.hist(ph[f"part_pred_{x}"], bins=PART_PT_BINS, histtype="step", lw=2, color=c, label=f"MLPF (PUprob<{x})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("particle pT [GeV]"); ax.set_ylabel("particles")
    ax.set_xlim(left=1.0)  # floor the x-axis at 1 GeV
    ax.legend(fontsize=LEG_FS, frameon=False)
    _cms_label(ax, note=title)
    _save(fig, out, "particle_pt.pdf")


def plot_jet_pt(ph, out, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(ph["jet_gen"], bins=JET_PT_BINS, histtype="step", lw=2, color="k", ls="--", label="gen jets")
    for key, lab, color, ls in JET_SERIES:
        ax.hist(ph[f"jet_{key}"], bins=JET_PT_BINS, histtype="step", lw=2, color=color, ls=ls, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("jet pT [GeV]"); ax.set_ylabel("jets")
    ax.legend(fontsize=LEG_FS, frameon=False)
    _cms_label(ax, note=title)
    _save(fig, out, "jet_pt.pdf")


def plot_jet_response(ph, out, title):
    """Median jet pT response (reco/gen) vs gen-jet pT, per PU-removal collection, with IQR band."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for key, lab, color, ls in JET_SERIES:
        g, p = ph[f"mgen_{key}"], ph[f"mreco_{key}"]
        if len(g) < 10:
            continue
        cx, md, lo, hi = profile(g, p / g, JET_PT_BINS)
        ax.plot(cx, md, "-o", ms=3, color=color, ls=ls, label=lab)
        ax.fill_between(cx, lo, hi, color=color, alpha=0.12)
    ax.axhline(1.0, ls="--", color="gray", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("gen-jet pT [GeV]"); ax.set_ylabel("jet pT response  (reco / gen)")
    ax.set_ylim(0, 2.5); ax.legend(fontsize=LEG_FS, frameon=False)
    _cms_label(ax, note=title)
    _save(fig, out, "jet_response.pdf")


def plot_jet_response_inclusive(ph, out, title):
    """Inclusive jet pT response distribution per collection; median (M) and IQR in the legend."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for key, lab, color, ls in JET_SERIES:
        g, p = ph[f"mgen_{key}"], ph[f"mreco_{key}"]
        if len(g) < 10:
            continue
        r = p / g
        med = np.median(r); iqr = np.percentile(r, 75) - np.percentile(r, 25)
        ax.hist(r, bins=np.linspace(0, 3, 61), histtype="step", lw=2, color=color, ls=ls,
                label=f"{lab}  (M={med:.2f}, IQR={iqr:.2f})")
    ax.axvline(1.0, ls="--", color="gray", lw=1)
    ax.set_xlabel("jet pT response  (reco / gen)"); ax.set_ylabel("matched jets")
    ax.legend(fontsize=LEG_FS - 1, frameon=False)
    _cms_label(ax, note=title)
    _save(fig, out, "jet_response_inclusive.pdf")


def plot_jet_resolution(ph, out, title):
    """Jet pT resolution = IQR/median of the response, vs gen-jet pT, per collection."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for key, lab, color, ls in JET_SERIES:
        g, p = ph[f"mgen_{key}"], ph[f"mreco_{key}"]
        if len(g) < 10:
            continue
        cx, md, lo, hi = profile(g, p / g, JET_PT_BINS)
        ax.plot(cx, (hi - lo) / md, "-o", ms=3, color=color, ls=ls, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("gen-jet pT [GeV]"); ax.set_ylabel("jet pT resolution  (IQR / median)")
    ax.set_ylim(0, None); ax.legend(fontsize=LEG_FS, frameon=False)
    _cms_label(ax, note=title)
    _save(fig, out, "jet_resolution.pdf")


def _binned_ratio(num_pt, den_pt, bins):
    hn, _ = np.histogram(num_pt, bins=bins)
    hd, _ = np.histogram(den_pt, bins=bins)
    cx = np.sqrt(bins[:-1] * bins[1:])
    return cx, np.where(hd > 0, hn / np.maximum(hd, 1), np.nan)


def plot_jet_efficiency(ph, out, title):
    """Jet efficiency: fraction of gen jets matched to a reco jet, vs gen-jet pT."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for key, lab, color, ls in JET_SERIES:
        cx, eff = _binned_ratio(ph[f"mgen_{key}"], ph["jet_gen"], JET_PT_BINS)
        ax.plot(cx, eff, "-o", ms=3, color=color, ls=ls, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("gen-jet pT [GeV]"); ax.set_ylabel("jet efficiency  (matched gen / gen)")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=LEG_FS, frameon=False)
    _cms_label(ax, note=title)
    _save(fig, out, "jet_efficiency.pdf")


def plot_jet_purity(ph, out, title):
    """Jet purity: fraction of reco jets matched to a gen jet, vs reco-jet pT (1 - fake rate)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for key, lab, color, ls in JET_SERIES:
        cx, pur = _binned_ratio(ph[f"rmatched_{key}"], ph[f"jet_{key}"], JET_PT_BINS)
        ax.plot(cx, pur, "-o", ms=3, color=color, ls=ls, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("reco-jet pT [GeV]"); ax.set_ylabel("jet purity  (matched reco / reco)")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=LEG_FS, frameon=False)
    _cms_label(ax, note=title)
    _save(fig, out, "jet_purity.pdf")


def plot_jet_pt_2d(ph, out, title):
    """2D gen-jet pT vs reco-jet pT for each PU-removal collection (tests the pT, not just counts)."""
    bins = np.logspace(1, 3, 22)
    n = len(JET_SERIES)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.3 * nrows),
                             constrained_layout=True, sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    im = None
    for i, (key, lab, color, ls) in enumerate(JET_SERIES):
        ax = axes[i]
        g, r = ph[f"mgen_{key}"], ph[f"mreco_{key}"]
        h = ax.hist2d(g, r, bins=[bins, bins], cmap="viridis", cmin=1, norm=LogNorm())
        im = h[3]
        ax.plot([bins[0], bins[-1]], [bins[0], bins[-1]], "w--", lw=1.3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(lab, fontsize=12)
        if i % ncols == 0:
            ax.set_ylabel("reco-jet pT [GeV]")
        if i // ncols == nrows - 1:
            ax.set_xlabel("gen-jet pT [GeV]")
    for j in range(n, nrows * ncols):     # bottom row x-labels for the panels above an empty cell
        if j - ncols >= 0:
            axes[j - ncols].set_xlabel("gen-jet pT [GeV]")
        axes[j].axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.tolist(), label="matched jets", shrink=0.85)
    sup = f"{PLOT_EXP} Simulation" + (f"    {PLOT_RLABEL}" if PLOT_RLABEL else "")
    fig.suptitle(sup, fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(out, "jet_pt_2d.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote", os.path.join(out, "jet_pt_2d.pdf"))


def main():
    global PLOT_EXP, PLOT_LLABEL, PLOT_RLABEL, JET_SERIES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="training experiment dir (has preds_step_*/ and history/)")
    ap.add_argument("--out", required=True, help="output directory for the PDFs")
    ap.add_argument("--preds-step", type=int, default=None, help="which preds_step_<N> to use (default: latest)")
    ap.add_argument("--title", default="", help="title drawn above the loss-curve figure")
    ap.add_argument("--exp", default="CMS", help='experiment name, top-left (e.g. "ColliderML")')
    ap.add_argument("--llabel", default="Work in progress", help='text after "<exp> Simulation"; "" to drop it')
    ap.add_argument("--rlabel", default=None, help='sample label, top-right (e.g. "pp->ttbar 200 PU (13 TeV)")')
    ap.add_argument("--jet-ptcut", type=float, default=10.0, help="jet pT cut [GeV] for the physics plots")
    ap.add_argument("--match-dr", type=float, default=0.1, help="gen<->reco jet matching dR (production value: ColliderML 0.1, CMS 0.2)")
    ap.add_argument("--jet-schemes", default=None,
                    help="comma-separated JET_SERIES keys to keep on the jet plots (default all): "
                         + ",".join(k for k, *_ in JET_SERIES))
    args = ap.parse_args()

    PLOT_EXP, PLOT_LLABEL, PLOT_RLABEL = args.exp, args.llabel, args.rlabel
    if args.jet_schemes:
        keep = args.jet_schemes.split(",")
        JET_SERIES = [s for s in JET_SERIES if s[0] in keep]

    os.makedirs(args.out, exist_ok=True)
    step = args.preds_step or latest_preds_step(args.run_dir)
    print(f"run={args.run_dir} preds_step={step} -> {args.out}")
    d = load_predictions(args.run_dir, step)
    ph = load_physics(args.run_dir, step, jet_ptcut=args.jet_ptcut, match_dr=args.match_dr)

    plot_loss_curves(args.run_dir, args.out, args.title)
    plot_target_ispu(d, args.out, args.title)
    plot_pu_prob(d, args.out, args.title)
    plot_score_vs_pt(d, args.out, args.title)
    plot_roc_by_type(d, args.out, args.title)
    plot_pu_prob_vs_pt_2d(d, args.out, args.title)
    plot_particle_pt(ph, args.out, args.title)
    plot_jet_pt(ph, args.out, args.title)
    plot_jet_response(ph, args.out, args.title)
    plot_jet_response_inclusive(ph, args.out, args.title)
    plot_jet_resolution(ph, args.out, args.title)
    plot_jet_efficiency(ph, args.out, args.title)
    plot_jet_purity(ph, args.out, args.title)
    plot_jet_pt_2d(ph, args.out, args.title)
    print("done.")


if __name__ == "__main__":
    main()
