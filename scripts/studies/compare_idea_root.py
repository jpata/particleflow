"""Compare small IDEA EDM4hep ROOT samples, including native truth/energy invariants."""

import argparse
import json
from pathlib import Path

import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot


class EventReader:
    def __init__(self, path, n_events):
        self.path = str(path)
        self.file = uproot.open(path, handler=uproot.source.file.MemmapSource)
        self.tree = self.file["events"]
        self.n_events = min(n_events, self.tree.num_entries)
        self.cache = {}
        metadata = self.file["podio_metadata"]
        prefix = "events___CollectionTypeInfo/events___CollectionTypeInfo."
        self.collection_ids = dict(zip(metadata[prefix + "name"].array()[0], metadata[prefix + "collectionID"].array()[0]))

    def has(self, key):
        return key in self.tree

    def array(self, key, event):
        if key not in self.cache:
            self.cache[key] = self.tree[key].array(entry_stop=self.n_events)
        return ak.to_numpy(self.cache[key][event])

    def count(self, collection, event, field="type"):
        key = f"{collection}.{field}"
        return len(self.array(key, event)) if self.has(key) else None


def fitted_track_diagnostics(reader, event):
    """Majority-hit truth matching for diagnostics, without claiming an efficiency."""
    if not reader.has("FittedTracks.type"):
        return None

    def a(key):
        return reader.array(key, event)

    names = {int(value): name for name, value in reader.collection_ids.items()}
    hit_truth = {}
    for collection in ["VTXBSimDigiLinks", "VTXDSimDigiLinks", "SiWrBSimDigiLinks", "SiWrDSimDigiLinks", "DCHDigisSimAssociationCollection"]:
        from_prefix = f"_{collection}_from/_{collection}_from."
        to_prefix = f"_{collection}_to/_{collection}_to."
        if not reader.has(from_prefix + "index"):
            continue
        for fi, fc, ti, tc in zip(a(from_prefix + "index"), a(from_prefix + "collectionID"), a(to_prefix + "index"), a(to_prefix + "collectionID")):
            sim_collection = names[int(tc)]
            mc_index = int(a(f"_{sim_collection}_particle/_{sim_collection}_particle.index")[ti])
            if 0 <= mc_index < len(a("MCParticles.PDG")):
                hit_truth.setdefault((int(fc), int(fi)), []).append(mc_index)
    hit_indices = a("_FittedTracks_trackerHits/_FittedTracks_trackerHits.index")
    hit_collections = a("_FittedTracks_trackerHits/_FittedTracks_trackerHits.collectionID")
    starts = a("FittedTracks.trackStates_begin")
    omega = a("_FittedTracks_trackStates.omega")[starts]
    tanlambda = a("_FittedTracks_trackStates.tanLambda")[starts]
    location = a("_FittedTracks_trackStates.location")[starts]
    pt = np.divide(0.000299792458 * 2.0, np.abs(omega), out=np.full(len(omega), np.nan), where=omega != 0)
    momentum = pt * np.sqrt(1.0 + tanlambda**2)
    rows = []
    for i, (begin, end) in enumerate(zip(a("FittedTracks.trackerHits_begin"), a("FittedTracks.trackerHits_end"))):
        votes = {}
        known_hits = 0
        for hi, hc in zip(hit_indices[begin:end], hit_collections[begin:end]):
            particles = hit_truth.get((int(hc), int(hi)), [])
            if particles:
                known_hits += 1
                for particle in particles:
                    votes[particle] = votes.get(particle, 0.0) + 1.0 / len(particles)
        best = max(votes, key=votes.get) if votes else None
        purity = votes[best] / (end - begin) if best is not None and end > begin else 0.0
        row = {
            "track": i,
            "chi2": float(a("FittedTracks.chi2")[i]),
            "ndf": int(a("FittedTracks.ndf")[i]),
            "hits": int(end - begin),
            "known_hits": known_hits,
            "majority_mc": best,
            "majority_hit_purity": float(purity),
            "first_state_location": int(location[i]),
            "pt_gev": float(pt[i]) if np.isfinite(pt[i]) else None,
            "p_gev": float(momentum[i]) if np.isfinite(momentum[i]) else None,
        }
        if best is not None:
            row["majority_pdg"] = int(a("MCParticles.PDG")[best])
            row["majority_generator_status"] = int(a("MCParticles.generatorStatus")[best])
            truth_pt = np.hypot(a("MCParticles.momentum.x")[best], a("MCParticles.momentum.y")[best])
            row["pt_response"] = float(pt[i] / truth_pt) if truth_pt > 0 and np.isfinite(pt[i]) else None
        rows.append(row)
    primary_pure = [r for r in rows if r.get("majority_generator_status") == 1 and r["majority_hit_purity"] >= 0.75]
    responses = [r["pt_response"] for r in primary_pure if r.get("pt_response") is not None]
    return {
        "tracks": rows,
        "tracks_with_hit_purity_ge_0p75": sum(r["majority_hit_purity"] >= 0.75 for r in rows),
        "primary_tracks_with_hit_purity_ge_0p75": len(primary_pure),
        "median_primary_pure_pt_response": float(np.median(responses)) if responses else None,
        "tracks_p_above_ecm": sum(r["p_gev"] is not None and r["p_gev"] > 365.0 for r in rows),
        "nonfinite_momenta": int((~np.isfinite(momentum)).sum()),
    }


def event_metrics(reader, event):
    def a(key):
        return reader.array(key, event)

    pdg = a("MCParticles.PDG")
    status = a("MCParticles.generatorStatus")
    mass = a("MCParticles.mass")
    momentum = np.stack([a(f"MCParticles.momentum.{axis}") for axis in "xyz"], axis=1)
    stable = status == 1
    visible = stable & ~np.isin(np.abs(pdg), [12, 14, 16, 18])
    energy = np.sqrt((momentum**2).sum(axis=1) + mass**2)
    result = {
        "event": event,
        "mc_particles": len(pdg),
        "stable_particles": int(stable.sum()),
        "visible_particles": int(visible.sum()),
        "visible_charged_particles": int((visible & (a("MCParticles.charge") != 0)).sum()),
        "visible_energy_gev": float(energy[visible].sum()),
    }
    truth = {"pdg": pdg[stable].tolist(), "momentum": momentum[stable].tolist(), "mass": mass[stable].tolist()}
    for collection in ["TracksFromGenParticles", "PrefitTracks", "FittedTracks", "FittedTracksWithFilteredHits"]:
        count = reader.count(collection, event)
        result[collection] = count
        if count is not None:
            chi2, ndf = a(f"{collection}.chi2"), a(f"{collection}.ndf")
            result[collection + "_invalid_fit_quality"] = (
                int((~np.isfinite(chi2) | (chi2 < 0) | (ndf <= 0)).sum()) if collection.startswith("Fitted") else None
            )
            result[collection + "_empty_track_states"] = int((a(f"{collection}.trackStates_end") == a(f"{collection}.trackStates_begin")).sum())
    result["tracker_hits"] = {
        coll: reader.count(coll, event, "cellID")
        for coll in [
            "VertexBarrelCollection",
            "VertexEndcapCollection",
            "DCHCollection",
            "SiWrBCollection",
            "SiWrDCollection",
            "VTXBDigis",
            "VTXDDigis",
            "SiWrBDigis",
            "SiWrDDigis",
            "DCH_DigiCollection",
            "DCHDigis",
        ]
    }
    channels = {}
    for label, coll in [("C", "DRcaloSiPMreadoutDigiHit"), ("S", "DRcaloSiPMreadoutDigiHit_scint")]:
        values = a(f"{coll}.energy")
        channels[label] = {
            "hits": len(values),
            "positive_hits": int((values > 0).sum()),
            "energy_gev": float(values.sum()),
            "nonfinite": int((~np.isfinite(values)).sum()),
            "negative": int((values < 0).sum()),
        }
    result["channels"] = channels
    sim = "DRcaloSiPMreadoutSimHit"
    contributions = a(f"{sim}.contributions_end") - a(f"{sim}.contributions_begin")
    photons = a(f"{sim}.energy")
    result["cherenkov_sim"] = {
        "hits": len(photons),
        "photons": float(photons.sum()),
        "contributions": int(contributions.sum()),
        "positive_hits_without_truth": int(((photons > 0) & (contributions == 0)).sum()),
    }

    e = a("TopoClusterAll.energy")
    shape_counts = a("TopoClusterAll.shapeParameters_end") - a("TopoClusterAll.shapeParameters_begin")
    assert np.all(shape_counts == 3), f"Unexpected channel shape parameters: {np.unique(shape_counts)}"
    shape = a("_TopoClusterAll_shapeParameters").reshape(-1, 3)
    cells = a("TopoClusterAllCells.energy")
    indices = a("_TopoClusterAll_hits/_TopoClusterAll_hits.index")
    ids = a("_TopoClusterAll_hits/_TopoClusterAll_hits.collectionID")
    begin, end = a("TopoClusterAll.hits_begin"), a("TopoClusterAll.hits_end")
    valid_indices = (indices >= 0) & (indices < len(cells))
    assert valid_indices.all(), "Invalid cluster/cell indices"
    sums = np.r_[0.0, np.cumsum(cells[indices], dtype=np.float64)]
    cell_sums = sums[end] - sums[begin]
    weights = a("ClusterMCParticleLinks.weight")
    ci = a("_ClusterMCParticleLinks_from/_ClusterMCParticleLinks_from.index")
    mi = a("_ClusterMCParticleLinks_to/_ClusterMCParticleLinks_to.index")
    valid_links = (ci >= 0) & (ci < len(e)) & (mi >= 0) & (mi < len(pdg))
    assert valid_links.all(), "Invalid cluster/MC indices"
    sums_w = np.bincount(ci, weights=weights, minlength=len(e))
    result["clusters"] = {
        "count": len(e),
        "count_above_0p1gev": int((e > 0.1).sum()),
        "count_above_1gev": int((e > 1.0).sum()),
        "median_energy_gev": float(np.median(e)),
        "median_angular_width": float(np.median(shape[:, 0])),
        "nonfinite_shape_values": int((~np.isfinite(shape)).sum()),
        "energy_gev": float(e.sum()),
        "energy_C_gev": float(shape[:, 1].sum()),
        "energy_S_gev": float(shape[:, 2].sum()),
        "nonfinite": int((~np.isfinite(e)).sum()),
        "negative": int((e < 0).sum()),
        "max_channel_closure_abs_gev": float(np.max(np.abs(e - shape[:, 1:].sum(axis=1)), initial=0)),
        "max_cell_closure_abs_gev": float(np.max(np.abs(e - cell_sums), initial=0)),
        "wrong_cell_collection_ids": int((ids != reader.collection_ids["TopoClusterAllCells"]).sum()),
        "truth_links": len(weights),
        "duplicate_truth_pairs": len(weights) - len(set(zip(ci.tolist(), mi.tolist()))),
        "nonfinite_truth_weights": int((~np.isfinite(weights)).sum()),
        "negative_truth_weights": int((weights < 0).sum()),
        "clusters_weight_above_one": int((sums_w > 1.0001).sum()),
        "max_truth_weight_sum": float(sums_w.max(initial=0)),
        "unlabelled": int((sums_w == 0).sum()),
        "unlabelled_energy_gev": float(e[sums_w == 0].sum()),
        "truth_energy_coverage": float(np.sum(e * sums_w) / e.sum()),
    }
    result["proxy_track_truth_links"] = len(a("TracksFromGenParticlesAssociation.weight"))
    result["fitted_track_diagnostics"] = fitted_track_diagnostics(reader, event)
    return result, truth, e.tolist()


def inspect_file(path, n_events):
    reader = EventReader(path, n_events)
    records, truth, energies = [], [], []
    for event in range(reader.n_events):
        record, stable, e = event_metrics(reader, event)
        records.append(record)
        truth.append(stable)
        energies.extend(e)
    return (
        {
            "path": str(Path(path).resolve()),
            "file_events": reader.tree.num_entries,
            "analysed_events": reader.n_events,
            "collections": sorted(reader.collection_ids),
            "events": records,
        },
        truth,
        energies,
    )


def summary(records):
    keys = ["TracksFromGenParticles", "PrefitTracks", "FittedTracks", "visible_particles", "visible_energy_gev"]
    output = {key: None if records[0][key] is None else float(np.mean([r[key] for r in records])) for key in keys}
    for key in [
        "count",
        "count_above_0p1gev",
        "count_above_1gev",
        "energy_C_gev",
        "energy_S_gev",
        "truth_energy_coverage",
        "unlabelled",
        "unlabelled_energy_gev",
    ]:
        output["cluster_" + key] = float(np.mean([r["clusters"][key] for r in records]))
    return output


def plot_tracking(events, outdir):
    tracks = [track for event in events for track in event["fitted_track_diagnostics"]["tracks"]]
    good = [track for track in tracks if track["chi2"] >= 0 and track["ndf"] > 0]
    matched = [
        track
        for track in good
        if track.get("majority_generator_status") == 1 and track["majority_hit_purity"] >= 0.75 and track.get("pt_response") is not None
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    axes[0].hist(
        [track["majority_hit_purity"] for track in tracks], bins=np.linspace(0, 1.00001, 21), histtype="step", label="All stored fitted tracks"
    )
    axes[0].set(xlabel="Majority-hit truth purity", ylabel="Tracks")
    axes[0].axvline(0.75, color="gray", linestyle="--")
    axes[0].legend()
    for track in matched:
        truth_pt = track["pt_gev"] / track["pt_response"]
        label = "electron" if abs(track["majority_pdg"]) == 11 else "other"
        axes[1].scatter(truth_pt, track["pt_gev"], c="tab:orange" if label == "electron" else "tab:blue", s=20)
        axes[2].scatter(track["hits"], track["pt_response"], c="tab:orange" if label == "electron" else "tab:blue", s=20)
    axes[1].plot([1e-4, 200], [1e-4, 200], "k--", linewidth=0.8)
    axes[1].set(xscale="log", yscale="log", xlabel="Majority MC true pT [GeV]", ylabel="Fitted pT at IP [GeV]")
    axes[2].axhline(1, color="black", linestyle="--", linewidth=0.8)
    axes[2].set(yscale="log", xlabel="Tracker hits", ylabel="Fitted / true pT")
    axes[1].set_title("Positive NDF, primary truth, purity >= 0.75")
    axes[2].set_title("Blue: other particles; orange: electrons")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(f"GGTF/GenFit: {len(tracks)} stored tracks, {len(tracks) - len(good)} invalid NDF/chi2; {len(matched)} selected truth matches")
    fig.savefig(outdir / "tracking.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--updated", required=True)
    parser.add_argument("--events", type=int, default=3)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    ref, ref_truth, ref_energy = inspect_file(args.reference, args.events)
    new, new_truth, new_energy = inspect_file(args.updated, args.events)
    matches = []
    for old, updated in zip(ref_truth, new_truth):
        same_pdg = old["pdg"] == updated["pdg"]
        matches.append(
            {
                "same_stable_pdg_order": same_pdg,
                "same_stable_fourmomenta": bool(
                    same_pdg
                    and np.allclose(old["momentum"], updated["momentum"], rtol=1e-6, atol=1e-7)
                    and np.allclose(old["mass"], updated["mass"], rtol=1e-6, atol=1e-7)
                ),
            }
        )
    result = {
        "reference": ref,
        "updated": new,
        "generator_matching": matches,
        "collections_added": sorted(set(new["collections"]) - set(ref["collections"])),
        "collections_removed": sorted(set(ref["collections"]) - set(new["collections"])),
        "reference_mean": summary(ref["events"]),
        "updated_mean": summary(new["events"]),
        "interpretation": "Three-event integration/physics sanity check; not a resolution or efficiency measurement. Compare event-by-event only where generator_matching confirms matching truth.",
    }
    result["checks"] = {}
    for label, data in [("reference", ref), ("updated", new)]:
        events = data["events"]
        calo_good = all(
            e["clusters"]["nonfinite"] == 0
            and e["clusters"]["negative"] == 0
            and e["clusters"]["nonfinite_shape_values"] == 0
            and e["clusters"]["nonfinite_truth_weights"] == 0
            and e["clusters"]["negative_truth_weights"] == 0
            and e["clusters"]["clusters_weight_above_one"] == 0
            and e["clusters"]["wrong_cell_collection_ids"] == 0
            and e["clusters"]["max_cell_closure_abs_gev"] < 1e-4
            and e["clusters"]["max_channel_closure_abs_gev"] < 1e-4
            for e in events
        )
        result["checks"][label] = {
            "calorimeter_and_truth_invariants_pass": calo_good,
            "invalid_fitted_track_quality": None if events[0]["FittedTracks"] is None else sum(e["FittedTracks_invalid_fit_quality"] for e in events),
        }
    plot_tracking(new["events"], args.outdir)
    (args.outdir / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    series = [
        ("TracksFromGenParticles", "Proxy tracks"),
        ("count", "Calorimeter clusters"),
        ("truth_energy_coverage", "Energy-weighted truth coverage"),
        ("energy_C_gev", "Cluster Cherenkov energy [GeV]"),
        ("energy_S_gev", "Cluster scintillation energy [GeV]"),
    ]
    for ax, (key, title) in zip(axes.flat, series):
        for data, label in [(ref, "Published"), (new, "Updated")]:
            values = [r[key] if key == "TracksFromGenParticles" else r["clusters"][key] for r in data["events"]]
            ax.plot(range(len(values)), values, "o-", label=label)
        ax.set(title=title, xlabel="Event index")
        ax.set_xticks(range(args.events))
        ax.grid(alpha=0.25)
        ax.legend()
    ax = axes.flat[-1]
    bins = np.geomspace(0.001, max(ref_energy + new_energy) * 1.01, 60)
    ax.hist(ref_energy, bins=bins, histtype="step", label="Published")
    ax.hist(new_energy, bins=bins, histtype="step", label="Updated")
    ax.set(xscale="log", yscale="log", xlabel="Cluster energy [GeV]", ylabel="Clusters", title="Cluster energy distribution")
    ax.legend()
    pairing = "matched generator records" if all(item["same_stable_fourmomenta"] for item in matches) else "independent generator records"
    fig.suptitle(f"IDEA ttbar at 365 GeV: {args.events} events per sample; {pairing}")
    fig.savefig(args.outdir / "comparison.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"generator_matching": matches, "reference_mean": result["reference_mean"], "updated_mean": result["updated_mean"]}, indent=2))


if __name__ == "__main__":
    main()
