"""
investigate_pu-mitigation-merging.py -- how much do signal and pileup merge within detector elements?

A priori to the tfds conversion: the postprocessed ColliderML MLPF parquet carries the per-element
TRUTH pileup fraction (computed hit-by-hit from the release vertex_primary labels -- for a track,
the share of its hits left by pileup particles; for a calo cluster, the pileup share of its
calibrated energy; see mlpf/data/colliderml/postprocessing.py:_element_pu_fraction). This script
plots that fraction for tracks and clusters.

Elements with 0 < pufrac < 1 are physically MERGED: a single track or cluster carrying energy/hits
from BOTH the hard scatter and pileup. No per-element pileup flag (nor the binarized target) can
cleanly separate those, so they set a floor on how well pileup mitigation can work and hinder the
reconstruction. The binarized target hides this (it rounds to 0/1); here we see the raw mixing.

Reads <data-dir>/*.parquet with fields pufrac_track, pufrac_cluster. numpy / awkward / matplotlib.

Usage:
  python scripts/investigate_pu-mitigation-merging.py \
      --data-dir ~/projects/mlpf-pu/data/hf_v140/parquet/colliderml/ttbar_pu200 \
      --out plots/pu-mitigation/merging --exp ColliderML --rlabel "pp->ttbar 200 PU (13 TeV)"
"""

import argparse
import glob
import os

import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep  # noqa: E402
import numpy as np  # noqa: E402

mplhep.style.use("CMS")
PLOT_EXP, PLOT_RLABEL = "ColliderML", None


def _label(ax):
    if PLOT_EXP == "CMS":
        mplhep.cms.label("Work in progress", data=False, rlabel=PLOT_RLABEL, ax=ax, fontsize=13)
    else:
        mplhep.label.exp_label(exp=PLOT_EXP, data=False, llabel="Simulation", rlabel=PLOT_RLABEL, ax=ax, fontsize=13)


def load(data_dir, nfiles, source):
    """Return the per-element pileup quantity for clusters/tracksters.

    source='pufrac' : pufrac_cluster from the postprocessed MLPF parquet (ColliderML, FRACTIONAL).
    source='ispu'   : per-target-particle ispu from the prediction parquet (CMS, BINARY trackster flag).
    """
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.parquet"), recursive=True))[:nfiles]
    if not files:
        raise FileNotFoundError(f"no parquet under {data_dir}")
    vals = []
    for f in files:
        a = ak.from_parquet(f)
        if source == "pufrac":
            vals.append(ak.to_numpy(ak.flatten(a["pufrac_cluster"])))
        else:
            tgt = a["particles"]["target"]
            cls = ak.to_numpy(ak.flatten(tgt["cls_id"]))
            vals.append(ak.to_numpy(ak.flatten(tgt["ispu"]))[cls != 0])
    return np.concatenate(vals), len(files)


def _summary(v, eps=1e-4):
    n = len(v)
    return n, float((v <= eps).mean()), float((v >= 1 - eps).mean()), float(((v > eps) & (v < 1 - eps)).mean())


def plot_merging(v, out, element):
    n, pure_s, pure_p, merged = _summary(v)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(v, bins=np.linspace(0, 1, 51), histtype="stepfilled", color="C0", alpha=0.25, lw=0)
    ax.hist(v, bins=np.linspace(0, 1, 51), histtype="step", color="C0", lw=2)
    ax.set_yscale("log")
    ax.set_xlabel(f"{element}: truth pileup fraction  (0 = hard scatter, 1 = pileup)")
    ax.set_ylabel("elements")
    ax.text(0.5, 0.92,
            f"pure signal (=0): {pure_s:.1%}\n"
            f"pure pileup (=1): {pure_p:.1%}\n"
            f"MERGED (0<f<1): {merged:.1%}\n"
            f"N = {n:,}",
            transform=ax.transAxes, ha="center", va="top", fontsize=12)
    _label(ax)
    fig.tight_layout()
    path = os.path.join(out, "target_merging.pdf")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {path}   ({element}: merged {merged:.2%})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="dir of parquet (postprocessed MLPF, or a preds_step_* dir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=["pufrac", "ispu"], default="pufrac",
                    help="pufrac=fractional pufrac_cluster (ColliderML); ispu=binary target ispu from preds (CMS)")
    ap.add_argument("--element", default="calo clusters", help="x-axis element label (e.g. 'tracksters')")
    ap.add_argument("--nfiles", type=int, default=20, help="number of parquet shards to read")
    ap.add_argument("--exp", default="ColliderML")
    ap.add_argument("--rlabel", default=None)
    args = ap.parse_args()

    global PLOT_EXP, PLOT_RLABEL
    PLOT_EXP, PLOT_RLABEL = args.exp, args.rlabel
    os.makedirs(args.out, exist_ok=True)
    v, nfiles = load(args.data_dir, args.nfiles, args.source)
    print(f"{nfiles} files, {len(v)} {args.element} -> {args.out}")
    plot_merging(v, args.out, args.element)
    print("done.")


if __name__ == "__main__":
    main()
