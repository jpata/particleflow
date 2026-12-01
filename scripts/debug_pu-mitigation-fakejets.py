"""
debug_pu-mitigation-fakejets.py -- are the residual-pileup FAKE jets separable from real jets?

After the per-element pileup cut (keep PUprob < threshold, default 0.5) the reco jet collection
still contains many fake jets at low pT (see jet_purity in eval_pu-mitigation). This script asks
whether those fakes carry a distinctive signature -- so a cheap post-hoc jet-level cut (e.g. on
constituent multiplicity) could remove them without retraining.

For the nominal cut it clusters the surviving predicted particles into AK4 jets WITH their
constituents, labels each reco jet real (matched to a gen jet, dR<match_dr) or fake (unmatched =
fails the purity test), and compares their distributions of:
  n_constituents   particles per jet          (the multiplicity hypothesis)
  pt, |eta|        jet kinematics
  lead_frac        leading-constituent pT / jet pT
  mean/max PUprob  the predicted pileup prob of the jet's constituents (how borderline they are)

Reads only the prediction parquets (pred particles + gen jets). numpy / awkward / fastjet.

Usage:
  python scripts/debug_pu-mitigation-fakejets.py --run-dir /shared/mlpf-pu/runs/pu200-puhead-v1 \
      --out plots/pu-mitigation/debug-fakejets --exp ColliderML --rlabel "pp->ttbar 200 PU (13 TeV)"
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
PLOT_EXP, PLOT_RLABEL = "CMS", None


def _label(ax):
    if PLOT_EXP == "CMS":
        mplhep.cms.label("Work in progress", data=False, rlabel=PLOT_RLABEL, ax=ax, fontsize=13)
    else:
        mplhep.label.exp_label(exp=PLOT_EXP, data=False, llabel="Simulation", rlabel=PLOT_RLABEL, ax=ax, fontsize=13)


def collect_jets(run_dir, preds_step, threshold, jet_ptcut, match_dr):
    """Cluster MLPF (PUprob<threshold) jets with constituents; return per-reco-jet features + a
    `real` flag (matched to a gen jet within match_dr)."""
    jetdef = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4)
    files = sorted(glob.glob(os.path.join(run_dir, f"preds_step_{preds_step}", "**", "*.parquet"), recursive=True))
    feat = {k: [] for k in ("n", "pt", "abseta", "lead", "mean_pu", "max_pu", "real")}
    for f in files:
        a = ak.from_parquet(f)
        g = a["jets"]["gen"]
        gpt = np.hypot(g["x"], g["y"]); geta = np.arcsinh(g["z"] / np.where(gpt > 0, gpt, 1.0)); gphi = np.arctan2(g["y"], g["x"])
        pred = a["particles"]["pred"]
        sel = (pred["cls_id"] != 0) & (pred["ispu"] < threshold)
        spt, seta, sphi, se, spu = pred["pt"][sel], pred["eta"][sel], pred["phi"][sel], pred["energy"][sel], pred["ispu"][sel]
        vec = ak.zip({"px": spt * np.cos(sphi), "py": spt * np.sin(sphi), "pz": spt * np.sinh(seta), "E": se})
        cs = fastjet.ClusterSequence(vec, jetdef)
        jets = cs.inclusive_jets(min_pt=jet_ptcut)
        cidx = cs.constituent_index(min_pt=jet_ptcut)
        jpt = np.hypot(jets["px"], jets["py"]); jeta = np.arcsinh(jets["pz"] / np.where(jpt > 0, jpt, 1.0)); jphi = np.arctan2(jets["py"], jets["px"])
        for e in range(len(jpt)):
            je, ja, jf = ak.to_numpy(jpt[e]), ak.to_numpy(jeta[e]), ak.to_numpy(jphi[e])
            spt_e, spu_e = ak.to_numpy(spt[e]), ak.to_numpy(spu[e])
            ga, gp, gpt_e = ak.to_numpy(geta[e]), ak.to_numpy(gphi[e]), ak.to_numpy(gpt[e])
            for j in range(len(je)):
                idx = ak.to_numpy(cidx[e][j])
                if len(idx) == 0:
                    continue
                feat["n"].append(len(idx))
                feat["pt"].append(je[j])
                feat["abseta"].append(abs(ja[j]))
                feat["lead"].append(spt_e[idx].max() / je[j])
                feat["mean_pu"].append(spu_e[idx].mean())
                feat["max_pu"].append(spu_e[idx].max())
                if len(gpt_e):
                    dphi = np.arctan2(np.sin(jf[j] - gp), np.cos(jf[j] - gp))
                    real = np.hypot(ja[j] - ga, dphi).min() < match_dr
                else:
                    real = False
                feat["real"].append(bool(real))
    return {k: np.array(v) for k, v in feat.items()}


def plot_features(d, out, title):
    real = d["real"].astype(bool)
    nreal, nfake = int(real.sum()), int((~real).sum())
    panels = [
        ("n", np.arange(0.5, 20.5, 1), "n constituents"),
        ("pt", np.logspace(1, 2.6, 30), "jet pT [GeV]"),
        ("abseta", np.linspace(0, 4, 30), "|jet eta|"),
        ("lead", np.linspace(0, 1, 30), "leading-constituent pT / jet pT"),
        ("mean_pu", np.linspace(0, 0.5, 30), "mean constituent PUprob"),
        ("max_pu", np.linspace(0, 0.5, 30), "max constituent PUprob"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for ax, (key, bins, xlab) in zip(axes.ravel(), panels):
        ax.hist(d[key][real], bins=bins, histtype="step", lw=2, density=True, color="C0", label=f"real (matched)  n={nreal}")
        ax.hist(d[key][~real], bins=bins, histtype="step", lw=2, density=True, color="C3", label=f"fake (unmatched)  n={nfake}")
        ax.set_xlabel(xlab); ax.set_ylabel("normalised jets")
        if key in ("pt",):
            ax.set_xscale("log")
        ax.legend(fontsize=9, frameon=False)
    fig.suptitle(f"{PLOT_EXP} Simulation   MLPF PUprob<0.5 jets  (fake fraction {nfake / (nfake + nreal):.1%})"
                 + (f"    {PLOT_RLABEL}" if PLOT_RLABEL else ""), fontsize=13, fontweight="bold")
    fig.savefig(os.path.join(out, "fakejet_features.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote", os.path.join(out, "fakejet_features.pdf"))


def plot_fake_rejection(d, out, title):
    """How well a jet-level cut separates fake from real jets: fake-rejection vs real-efficiency as
    each feature's cut is swept. Upper-right = good; diagonal = no discrimination."""
    real = d["real"].astype(bool)
    nreal, nfake = int(real.sum()), int((~real).sum())
    base_purity = nreal / (nreal + nfake)
    # candidate jet-cut variables, with the two cut directions ("keep low"/"keep high"). The sweep
    # auto-orients each (keeps whichever side holds the real jets) so the curve shows the achievable
    # separation and the legend states which tail is cut.
    feats = [("n constituents", d["n"].astype(float), "keep high-n", "keep low-n"),
             ("constituent PUprob", d["mean_pu"], "keep low-PUprob", "keep high-PUprob"),
             ("leading fraction", d["lead"], "keep high lead-frac", "keep low lead-frac"),
             ("jet pT", d["pt"], "keep high-pT", "keep low-pT")]
    fig, ax = plt.subplots(figsize=(8, 6))

    def _curve(fakeness):
        order = np.argsort(fakeness, kind="mergesort")   # most real-like first
        rs = real[order].astype(float)
        reff = np.cumsum(rs) / max(nreal, 1)             # real-jet efficiency (kept)
        frej = 1 - np.cumsum(1 - rs) / max(nfake, 1)     # fake-jet rejection (removed)
        auc = float(np.sum(np.diff(reff) * (frej[1:] + frej[:-1]) / 2))
        return reff, frej, auc

    for name, x, hi_lab, lo_lab in feats:
        up, dn = _curve(x), _curve(-x)                   # "keep low x" vs "keep high x"
        (reff, frej, auc), dirlab = (up, lo_lab) if up[2] >= dn[2] else (dn, hi_lab)
        k = np.searchsorted(reff, 0.90)
        pur90 = (reff[k] * nreal) / (reff[k] * nreal + (1 - frej[k]) * nfake) if k < len(reff) else np.nan
        ax.plot(reff, frej, lw=2, label=f"{name} ({dirlab})  AUC {auc:.2f}, purity@90%eff {pur90:.0%}")
    ax.plot([0, 1], [1, 0], "--", color="gray", lw=1, label="no discrimination")
    ax.set_xlabel("real-jet efficiency (fraction of real jets kept)")
    ax.set_ylabel("fake-jet rejection (fraction of fakes removed)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=9, frameon=False, loc="lower left")
    _label(ax)
    fig.suptitle(f"{PLOT_EXP} Simulation   jet-level fake rejection  (baseline purity {base_purity:.0%})"
                 + (f"    {PLOT_RLABEL}" if PLOT_RLABEL else ""), fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(out, "fakejet_rejection.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.join(out, 'fakejet_rejection.pdf')}  (baseline purity {base_purity:.1%})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preds-step", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.5, help="keep predicted particles with PUprob < threshold")
    ap.add_argument("--jet-ptcut", type=float, default=10.0)
    ap.add_argument("--match-dr", type=float, default=0.1)
    ap.add_argument("--exp", default="CMS")
    ap.add_argument("--rlabel", default=None)
    args = ap.parse_args()

    global PLOT_EXP, PLOT_RLABEL
    PLOT_EXP, PLOT_RLABEL = args.exp, args.rlabel
    os.makedirs(args.out, exist_ok=True)
    step = args.preds_step or max(int(os.path.basename(p).split("_")[-1]) for p in glob.glob(os.path.join(args.run_dir, "preds_step_*")))
    print(f"run={args.run_dir} preds_step={step} threshold={args.threshold} -> {args.out}")
    d = collect_jets(args.run_dir, step, args.threshold, args.jet_ptcut, args.match_dr)
    print(f"  reco jets: {len(d['real'])}  real {int(d['real'].sum())}  fake {int((~d['real'].astype(bool)).sum())}")
    plot_features(d, args.out, args.rlabel)
    plot_fake_rejection(d, args.out, args.rlabel)
    print("done.")


if __name__ == "__main__":
    main()
