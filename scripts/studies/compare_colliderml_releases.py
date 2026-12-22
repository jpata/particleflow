"""Overlay Release-1 and v23 ColliderML ttbar PU0 on the same MLPF feature definitions."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq

from mlpf.data.colliderml.clue import resolve_clue_config
from mlpf.data.colliderml.postprocessing import process_one_file
from mlpf.data.colliderml.release_v23 import CALO_CELL_ENERGY, TABLES
from scripts.flatiron.colliderml_v23 import convert, converted_ok, download, download_parquet, range_name, read_manifest

HF_REPO = "CERN/ColliderML-Release-1"
LEGACY_TABLES = ("particles", "tracks", "calo_hits", "tracker_hits")
SHARD = "train-00000-of-01000.parquet"
COLS = (
    "event_id",
    "X_track",
    "X_cluster",
    "X_hit_calo",
    "ylabel_hit_calo",
    "ylabel_cluster",
    "target_particles",
    "ytarget_cluster",
    "ytarget_track",
    "genmet",
    "genjet",
    "targetjet",
    "target_energy_accounting",
)


def release1_source_ok(path):
    try:
        parquet = pq.ParquetFile(path)
        return parquet.metadata.num_rows == 1000 and "event_id" in parquet.schema_arrow.names
    except (OSError, ValueError):
        return False


def prepare_release1(workspace, revision):
    directory = workspace / "release1" / revision
    urls = {name: f"https://huggingface.co/datasets/{HF_REPO}/resolve/{revision}/data/ttbar_pu0_{name}/{SHARD}" for name in LEGACY_TABLES}
    paths = {name: directory / name / SHARD for name in urls}
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_parquet(urls[name], path, release1_source_ok)
    output = directory / "mlpf-clue-pu0-majority-deposit-same-origin.parquet"
    params, options = resolve_clue_config("pu0")
    process_one_file(
        *(paths[name] for name in LEGACY_TABLES),
        output,
        algorithm="clue",
        clue_params=params,
        clue_options=options,
        assignment="majority_deposit",
        merge_policy="same_origin",
    )
    return output, {"revision": revision, "source_files": urls}


def prepare_v23(workspace, manifest_path):
    key = range_name(0)
    urls = read_manifest(manifest_path)["ranges"][key]
    directory = workspace / "v23" / CALO_CELL_ENERGY
    output = directory / f"events{key}.parquet"
    metadata = {b"mlpf.v23_calo_cell_energy": CALO_CELL_ENERGY.encode()}
    if not converted_ok(output, key, 1000, metadata):
        paths = {name: directory / url.rsplit("/", 1)[-1] for name, url in urls.items()}
        directory.mkdir(parents=True, exist_ok=True)
        for name, path in paths.items():
            download(urls[name], path, TABLES[name])
        convert(key, paths, output, 1000, metadata)
    return output, {"cell_energy": CALO_CELL_ENERGY, "source_files": urls}


def position_residuals(cells, cell_pn, hit_counts, clusters, cluster_labels):
    if not len(clusters):
        return np.empty(0)
    representative = {}
    for index in np.argsort(clusters[:, 5]):
        pn = int(cluster_labels[index, 0])
        if pn > 0 and pn < len(hit_counts) and hit_counts[pn] >= 5:
            representative[pn] = index
    pns = list(representative)
    positions = np.column_stack([np.bincount(cell_pn, weights=cells[:, col], minlength=len(hit_counts)) for col in (6, 7, 8)])
    cluster_rows = list(representative.values())
    return np.linalg.norm(positions[pns] / hit_counts[pns, None] - clusters[cluster_rows, 6:9], axis=1)


def collect_metrics(path):
    metrics = defaultdict(list)
    event_ids = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=COLS):
        for event in ak.from_arrow(batch):
            event_ids.append(int(event["event_id"]))
            tracks, clusters, calo, hit_labels, cluster_labels, truth, track_y, cluster_y = (
                ak.to_numpy(event[name])
                for name in (
                    "X_track",
                    "X_cluster",
                    "X_hit_calo",
                    "ylabel_hit_calo",
                    "ylabel_cluster",
                    "target_particles",
                    "ytarget_track",
                    "ytarget_cluster",
                )
            )
            calo_pn = hit_labels[:, 0].astype(np.int64)
            truth_pn = truth[:, 13].astype(np.int64)
            count = np.bincount(calo_pn, minlength=len(truth) + 1)
            energy = np.bincount(calo_pn, weights=calo[:, 5], minlength=len(count))
            relevant = (count[truth_pn] > 0) & (truth[:, 6] > 0)
            response = energy[truth_pn[relevant]] / truth[relevant, 6]
            pdg = truth[relevant, 0]
            assigned = cluster_y[:, 0] > 0
            x, y, z = clusters[assigned, 6:9].T
            target = cluster_y[assigned]
            eta = np.arcsinh(z / np.maximum(np.hypot(x, y), 1e-12))
            dphi = np.arctan2(y, x) - np.arctan2(target[:, 4], target[:, 5])
            dr = np.hypot(eta - target[:, 3], np.arctan2(np.sin(dphi), np.cos(dphi)))
            source_energy = float(event["target_energy_accounting"][0])
            assigned_energy = float(track_y[:, 6].sum(dtype=float) + cluster_y[:, 6].sum(dtype=float))
            jet = np.asarray(ak.to_numpy(event["genjet"]))
            target_jet = np.asarray(ak.to_numpy(event["targetjet"]))
            values = {
                "tracks": len(tracks),
                "cells": len(calo),
                "clusters": len(clusters),
                "track_pt": tracks[:, 1],
                "cell_energy": calo[:, 5],
                "cluster_energy": clusters[:, 5],
                "truth_particles": len(truth),
                "assigned_particles": int(assigned.sum() + np.count_nonzero(track_y[:, 0])),
                "target_pt": np.concatenate((track_y[track_y[:, 0] > 0, 2], target[:, 2])),
                "genmet": float(event["genmet"]),
                "leading_gen_jet": jet[:, 0].max(initial=0),
                "leading_target_jet": target_jet[:, 0].max(initial=0),
                "response": response,
                "response_em": response[np.isin(pdg, [11, 22])],
                "response_charged": response[pdg == 211],
                "response_neutral": response[pdg == 130],
                "dr": dr,
                "dr_pt1": dr[target[:, 2] >= 1],
                "dr_pt5": dr[target[:, 2] >= 5],
                "hit_cluster_distance": position_residuals(calo, calo_pn, count, clusters, cluster_labels),
                "event_energy_deviation": abs(assigned_energy - source_energy) / source_energy if source_energy > 0 else np.nan,
            }
            for name, value in values.items():
                metrics[name].append(np.array(value, dtype=np.float32, ndmin=1, copy=True))
    if not event_ids or len(set(event_ids)) != len(event_ids):
        raise ValueError(f"{path}: expected distinct source event IDs")
    result = {}
    for name, values in metrics.items():
        values = np.concatenate(values)
        result[name] = values[np.isfinite(values)]
    return result, {"events": len(event_ids), "first_event_id": min(event_ids), "last_event_id": max(event_ids)}


def log_bins(low, high):
    return np.geomspace(low, high, 37)


def linear_bins(low, high):
    return np.linspace(low, high, 35)


def write_plots(releases, output_dir):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    response_bins = log_bins(0.04, 4)
    direction_bins = log_bins(0.001, 5)
    figures = [
        (
            "detector_inputs",
            "Detector inputs",
            3,
            (
                ("tracks", "Reconstructed tracks per event", linear_bins(0, 240), ()),
                ("cells", "Calorimeter cells per event", log_bins(2000, 120000), ()),
                ("clusters", "CLUE clusters per event", log_bins(60, 12000), ()),
                ("track_pt", "Track transverse momentum [GeV]", log_bins(0.02, 200), ()),
                ("cell_energy", "Reconstructed cell energy [GeV]", log_bins(0.00001, 50), ()),
                ("cluster_energy", "CLUE cluster energy [GeV]", log_bins(0.001, 300), ()),
            ),
        ),
        (
            "targets_jets_met",
            "Targets, jets and MET",
            3,
            (
                ("truth_particles", "Full-view truth particles per event", linear_bins(0, 650), ()),
                ("assigned_particles", "Assigned PF targets per event", linear_bins(0, 650), ()),
                ("target_pt", "Assigned target transverse momentum [GeV]", log_bins(0.02, 200), ()),
                ("genmet", "Generator-reference MET [GeV]", log_bins(1, 600), ()),
                ("leading_gen_jet", "Leading generator jet transverse momentum [GeV]", log_bins(5, 1000), ()),
                ("leading_target_jet", "Leading target jet transverse momentum [GeV]", log_bins(5, 1000), ()),
            ),
        ),
        (
            "validation_distributions",
            "Validation distributions",
            4,
            (
                ("response", "All particles · hit energy / truth energy", response_bins, (0.5, 2.0)),
                ("response_em", "Electrons and photons · hit energy / truth energy", response_bins, (0.5, 2.0)),
                ("response_charged", "Charged hadrons · hit energy / truth energy", response_bins, (0.5, 2.0)),
                ("response_neutral", "Neutral hadrons · hit energy / truth energy", response_bins, (0.5, 2.0)),
                ("dr", r"All PF targets · cluster-to-target $\Delta R$", direction_bins, (0.3,)),
                ("dr_pt1", r"PF targets with $p_T\geq1$ GeV · cluster-to-target $\Delta R$", direction_bins, (0.3,)),
                ("hit_cluster_distance", "Mean truth-owned hits to leading cluster [mm]", log_bins(1, 9000), (500.0,)),
                ("event_energy_deviation", "Absolute PF energy difference / measurable truth", log_bins(0.0001, 0.8), (0.1,)),
            ),
        ),
    ]
    palette = (("#126782", "-"), ("#bd5425", "--"))
    output_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_dir / "colliderml_ttbar_pu0_release_comparison.pdf") as pdf:
        for filename, title, ncols, panels in figures:
            fig, axes = plt.subplots(2, ncols, figsize=(4.1 * ncols, 6.1), layout="constrained")
            fig.suptitle(f"ColliderML ttbar PU0 · {title}", fontsize=15, fontweight="bold")
            for ax, (name, label, bins, cuts) in zip(axes.flat, panels, strict=True):
                for (release, (series, provenance)), (color, style) in zip(releases.items(), palette, strict=True):
                    values = series.get(name, np.empty(0))
                    counts = np.histogram(np.clip(values, bins[0], bins[-1]), bins=bins)[0]
                    ax.stairs(
                        counts / counts.sum() if counts.sum() else counts,
                        bins,
                        color=color,
                        linestyle=style,
                        linewidth=1.8,
                        label=f"{release} ({provenance['events']:,} events)",
                    )
                if bins[0] > 0 and np.allclose(bins[1:] / bins[:-1], bins[1] / bins[0]):
                    ax.set_xscale("log")
                for cut in cuts:
                    ax.axvline(cut, color="0.48", linewidth=0.8, linestyle=":")
                ax.set_xlabel(label, fontsize=9)
                ax.set_ylabel("Fraction of entries / bin")
                ax.set_xlim(bins[0], bins[-1])
                ax.grid(axis="y", color="0.92")
            axes.flat[0].legend(frameon=False, fontsize=8, loc="upper right")
            fig.supxlabel("Common bins with underflow and overflow included at the edges", fontsize=9, color="0.36")
            fig.savefig(output_dir / f"{filename}.png", dpi=170)
            pdf.savefig(fig)
            plt.close(fig)


def summarize(metrics):
    summary = {
        name: {"entries": len(values), "median": float(np.median(values)), "p90": float(np.quantile(values, 0.9))}
        for name, values in metrics.items()
        if len(values)
    }
    for name in summary:
        values = metrics[name]
        if name.startswith("response"):
            summary[name]["fraction_in_0.5_to_2"] = float(np.mean((values >= 0.5) & (values <= 2)))
        if name.startswith("dr"):
            summary[name]["fraction_below_0.3"] = float(np.mean(values < 0.3))
    if "hit_cluster_distance" in summary:
        summary["hit_cluster_distance"]["fraction_below_500_mm"] = float(np.mean(metrics["hit_cluster_distance"] < 500))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--revision", required=True, help="Immutable Release-1 Hugging Face revision")
    parser.add_argument("--v23-manifest", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a 40-character Hugging Face commit")
    releases = {}
    for label, prepare, source in (("Release 1", prepare_release1, args.revision), ("v23", prepare_v23, args.v23_manifest)):
        print(f"Preparing {label}", flush=True)
        path, provenance = prepare(args.workspace, source)
        metrics, counts = collect_metrics(path)
        releases[label] = (metrics, {**provenance, **counts, "converted_parquet": str(path)})
        print(f"{label}: {counts}", flush=True)
    write_plots(releases, args.output_dir)
    summary = {label: {**provenance, "metrics": summarize(metrics)} for label, (metrics, provenance) in releases.items()}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Plots and summary in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
