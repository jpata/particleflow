#!/usr/bin/env python3
"""Compare CLD TFDS releases using published seed provenance and event observables."""

import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

SAMPLES = ("qq", "ttbar", "ww_fullhad")
VIEWS = ("pf", "full")
NAMES = ("charged", "neutral_hadron", "photon", "electron", "muon")
KINDS = ("track", "cluster", "hit_tracker", "hit_calo")
VERSIONS = {"pf": ("3.4.0", "3.5.0"), "full": ("1.0.0", "1.1.0")}
GEV = np.float64
LEGACY, FRESH, GRID, TALLINN = 1, 2, 4, 8
PREFERRED = (
    "gen_met",
    "gen_lead_pt",
    "gen_dijet_mass",
    "n_track",
    "n_cluster",
    "target_energy",
    "target_met",
    "lead_jet_response",
    "n_hit_tracker",
    "n_hit_calo",
    "hit_calo_energy",
    "candidate_energy",
    "target_n_charged",
    "target_n_photon",
)


def read_json(path):
    return json.loads(path.read_text())


def jet_features(jets, label, values):
    jets = jets[np.argsort(-jets[:, 0])].astype(GEV)
    values.update(
        {
            f"{label}_njet": len(jets),
            f"{label}_ht": jets[:, 0].sum(),
            f"{label}_lead_pt": jets[0, 0] if len(jets) else np.nan,
            f"{label}_lead_abs_eta": abs(jets[0, 1]) if len(jets) else np.nan,
            f"{label}_dijet_mass": np.nan,
        }
    )
    if len(jets) >= 2:
        pt, eta, phi, energy = jets[:2].T
        mass2 = energy.sum() ** 2 - (pt @ np.cos(phi)) ** 2 - (pt @ np.sin(phi)) ** 2 - (pt @ np.sinh(eta)) ** 2
        values[f"{label}_dijet_mass"] = np.sqrt(max(mass2, 0))
    return jets


def particles(y, prefix, values):
    y = y[(y[:, 0] > 0) & (y[:, 0] <= len(NAMES))]
    pt, eta, sin_phi, cos_phi, energy = y[:, 2:7].T
    classes = y[:, 0].astype(int)
    counts = np.bincount(classes, minlength=6)
    energies = np.bincount(classes, weights=energy, minlength=6)
    values.update(
        {
            f"{prefix}_n": len(y),
            f"{prefix}_energy": energy.sum(dtype=GEV),
            f"{prefix}_met": np.hypot(pt @ sin_phi, pt @ cos_phi),
            f"{prefix}_sumpt": pt.sum(dtype=GEV),
            f"{prefix}_n_pt_gt1": (pt > 1).sum(),
            f"{prefix}_n_pt_gt5": (pt > 5).sum(),
            f"{prefix}_n_forward": (abs(eta) > 2).sum(),
        }
    )
    for i, name in enumerate(NAMES, 1):
        values[f"{prefix}_n_{name}"] = counts[i]
        values[f"{prefix}_energy_{name}"] = energies[i]


def observed(event, view):
    values = {"gen_met": float(event["genmet"])}
    checks = {"nonfinite_payload": not all(np.isfinite(v).all() for v in event.values())}
    gen = jet_features(event["genjets"], "gen", values)
    target = jet_features(event["targetjets"], "target", values)
    values["lead_jet_matched"] = 0 if len(gen) else np.nan
    values["lead_jet_response"] = np.nan
    if len(gen) and len(target):
        delta_phi = (target[:, 2] - gen[0, 2] + np.pi) % (2 * np.pi) - np.pi
        delta_r = np.hypot(target[:, 1] - gen[0, 1], delta_phi)
        closest = np.argmin(delta_r)
        if delta_r[closest] < 0.1:
            values["lead_jet_matched"] = 1
            values["lead_jet_response"] = target[closest, 0] / gen[0, 0]

    if view == "pf":
        x, y, cand = (event[k] for k in ("X", "ytarget", "ycand"))
        track, cluster = x[x[:, 0] == 1], x[x[:, 0] == 2]
        checks["input_alignment"] = len(x) != len(y) or len(x) != len(cand) or len(track) + len(cluster) != len(x)
        checks["candidate_class"] = not np.isin(cand[:, 0], np.arange(6)).all()
        particles(cand, "candidate", values)
    else:
        track, cluster, hits_trk, hits_calo = (event[f"X_{key}"] for key in KINDS)
        y = event["ytarget_particles"]
        instances = event["target_instances"]
        checks["target_ids"] = not np.array_equal(y[:, -1], np.arange(1, len(y) + 1))
        checks["instance_ids"] = not np.array_equal(instances[:, 0], np.arange(1, len(instances) + 1))
        values["n_hit_tracker"] = len(hits_trk)
        values["n_hit_calo"] = len(hits_calo)
        values["hit_calo_energy"] = hits_calo[:, 5].sum(dtype=GEV)
        values["hit_calo_energy_forward"] = hits_calo[abs(hits_calo[:, 2]) > 2, 5].sum(dtype=GEV)
        values["n_target_instances"] = len(instances)
        checks["label_alignment"] = any(len(event[f"X_{k}"]) != len(event[f"ylabel_{k}"]) for k in KINDS)
        checks["label_refs_or_origin"] = False
        for kind in KINDS:
            labels = event[f"ylabel_{kind}"]
            particle, instance, origin, purity = labels[:, :4].T
            for ids, bound in ((particle, len(y)), (instance, len(instances)), (origin, 5)):
                checks["label_refs_or_origin"] |= bool(((ids < 0) | (ids > bound) | (ids != ids.astype(int))).any())
            assigned = origin > 0
            values[f"{kind}_labelled_fraction"] = assigned.mean() if len(labels) else np.nan
            values[f"{kind}_secondary_fraction"] = (origin == 5).mean() if len(labels) else np.nan
            if kind.startswith("hit_"):
                values[f"{kind}_purity"] = purity[assigned].mean() if assigned.any() else np.nan
        source, invisible, unlabelled, target_energy = event["energy_accounting"].astype(GEV)
        values.update(source_energy=source, invisible_energy=invisible, unlabelled_energy=unlabelled)
        checks["energy_closure"] = not (
            np.isclose(source, invisible + unlabelled + target_energy, rtol=1e-6, atol=1e-4)
            and np.isclose(target_energy, y[:, 6].sum(dtype=GEV), rtol=1e-5, atol=1e-3)
        )
    checks["target_class"] = not np.isin(y[:, 0], np.arange(6)).all()
    particles(y, "target", values)
    values.update(
        n_track=len(track),
        n_cluster=len(cluster),
        track_sumpt=track[:, 1].sum(dtype=GEV),
        track_n_forward=(abs(track[:, 2]) > 2).sum(),
        track_n_pt_gt1=(track[:, 1] > 1).sum(),
        track_n_pt_gt5=(track[:, 1] > 5).sum(),
        cluster_energy=cluster[:, 5].sum(dtype=GEV),
        cluster_ecal_energy=cluster[:, 10].sum(dtype=GEV),
        cluster_hcal_energy=cluster[:, 11].sum(dtype=GEV),
        cluster_n_forward=(abs(cluster[:, 2]) > 2).sum(),
    )
    return values, checks


def hash_arrays(*arrays):
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        a = np.asarray(a, dtype="<f4")
        h.update(np.asarray((a.ndim, *a.shape), dtype="<i4").tobytes())
        h.update(a.tobytes())
    return h.digest()


def read_config(task, view):
    from array_record.python.array_record_module import ArrayRecordReader
    import tensorflow_datasets as tfds

    release, config, folder, requested = task
    builder = tfds.builder_from_directory(folder)
    features = builder.info.features
    rows = []
    for split, keys in requested.items():
        file_instructions = builder.info.splits[split].file_instructions
        assert all(fi.skip == 0 and fi.take == fi.examples_in_shard for fi in file_instructions)
        assert sum(fi.take for fi in file_instructions) == len(keys)
        offset = 0
        for fi in file_instructions:
            region = keys[offset : offset + fi.take]
            offset += fi.take
            local = np.flatnonzero(region[:, 2])
            if not len(local):
                continue
            sequential = len(local) == fi.take
            options = "max_parallelism:1" if sequential else "readahead_buffer_size:0,max_parallelism:0"
            reader = ArrayRecordReader(fi.filename, options, file_reader_buffer_size=(1 << 20) if sequential else (1 << 16))
            try:
                assert reader.num_records() == fi.take, fi.filename
                for pos in range(0, len(local), 64):
                    indices = local[pos : pos + 64]
                    records = reader.read(int(indices[0]), int(indices[-1]) + 1) if sequential else reader.read(indices.tolist())
                    for i, record in zip(indices, records, strict=True):
                        event = features.deserialize_example_np(record)
                        v, flags = observed(event, view)
                        gen = hash_arrays(event["genmet"], event["genjets"])
                        physics = hash_arrays(event["genmet"], event["genjets"], event["targetjets"])
                        raw = hashlib.blake2b(record, digest_size=16).digest()
                        rows.append((split, *region[i], gen, physics, raw, tuple(v.values()), tuple(flags.values())))
            finally:
                reader.close()
    print(f"{release} {view} config {config}: {len(rows):,} records", flush=True)
    return (list(v), list(flags), rows) if rows else (None, None, [])


def make_selection(args, sample, view):
    from mlpf.heptfds.key4hep_direct import assign_splits, legacy_splits

    work = args.work_root / "cld" / sample / "1000000"
    plan = read_json(work / "plan.json")
    receipt = read_json(work / "published.json")
    ids = np.asarray(receipt["events"], dtype=np.int32)
    assert ids.shape == (1_000_000, 2)
    assert len(set(ids[:, 0].astype(np.int64) * 100 + ids[:, 1])) == len(ids)
    legacy = legacy_splits(plan, view)
    configs = plan["datasets"][view]["config_ids"]
    keys = list(map(tuple, receipt["events"]))
    assigned = assign_splits(keys, configs, legacy)
    flags = np.zeros(len(ids), dtype=np.int32)
    rng = np.random.default_rng(20261207)
    old = np.flatnonzero(ids[:, 0] < plan["seed_range"][1])
    fresh = np.flatnonzero(ids[:, 0] >= plan["seed_range"][1])
    flags[rng.choice(old, size=min(args.legacy_sample, len(old)), replace=False)] |= LEGACY
    flags[rng.choice(fresh, size=min(args.fresh_sample, len(fresh)), replace=False)] |= FRESH
    if sample == "ww_fullhad":
        stage = read_json(work / "grid_import.json")
        starts = np.asarray(read_json(args.grid_starts))
        starts = starts[starts >= plan["seed_range"][1]]
        grid = np.isin(ids[:, 0] // plan["seeds_per_job"] * plan["seeds_per_job"], starts)
        assert int(grid.sum()) == 820_000 and len(starts) == stage["imported"] == 8200
        flags[grid & (flags != 0)] |= GRID
        flags[~grid & (flags & FRESH != 0)] |= TALLINN
        eligible = np.flatnonzero(~grid & (flags == 0) & (ids[:, 0] >= plan["seed_range"][1]))
        extra = min(len(eligible), max(0, args.tallinn_sample - int((flags & TALLINN != 0).sum())))
        flags[rng.choice(eligible, size=extra, replace=False)] |= TALLINN
    positions = {(config, split): [] for config in configs for split in ("train", "test")}
    packed = np.c_[ids, flags]
    for index, key in enumerate(keys):
        positions[assigned[key]].append(index)
    dataset = f"cld_edm_{sample}_{view}"
    old_version, new_version = VERSIONS[view]
    old_root = args.root / ("50k" if view == "pf" else "50k_full") / "tfds" / dataset
    new_root = args.root / "events_1000000" / "tfds" / dataset
    tasks = []
    for config in configs:
        old_path, new_path = old_root / str(config) / old_version, new_root / str(config) / new_version
        assert read_json(old_path / "features.json") == read_json(new_path / "features.json"), config
        old_counts = {d["name"]: sum(map(int, d["shardLengths"])) for d in read_json(old_path / "dataset_info.json")["splits"]}
        old_keys = {split: np.c_[np.full((size, 2), -1), np.ones(size, dtype=int)] for split, size in old_counts.items()}
        if args.reference_limit_per_split:
            for k, entries in old_keys.items():
                entries[args.reference_limit_per_split :, 2] = 0
        new_keys = {split: packed[positions[config, split]] for split in ("train", "test")}
        assert {k: len(v) for k, v in new_keys.items()} == receipt["datasets"][str(new_path)]
        tasks.extend([("50k", config, old_path, old_keys), ("1M", config, new_path, new_keys)])
    return tasks


def collect(args):
    sample, view = args.sample, args.view
    tasks = make_selection(args, sample, view)
    if args.config is not None:
        tasks = [task for task in tasks if task[1] == args.config]
    args.output.mkdir(parents=True, exist_ok=True)
    fields = flags = None
    data = {"release": [], "config": [], "rows": []}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task, (names, checks, rows) in zip(tasks, pool.map(partial(read_config, view=view), tasks), strict=True):
            if not rows:
                continue
            if fields is None:
                fields, flags = names, checks
            assert fields == names and flags == checks
            data["release"].extend([task[0]] * len(rows))
            data["config"].extend([task[1]] * len(rows))
            data["rows"].extend(rows)
    splits, seed, entry, subset, gen, phys, raw, metrics, errors = zip(*data["rows"])
    suffix = f"-config{args.config}" if args.config is not None else ""
    output = args.output / f"{sample}_{view}{suffix}.npz"
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        release=data["release"],
        config=data["config"],
        split=splits,
        seed=seed,
        entry=entry,
        subset=subset,
        gen=np.asarray(gen, dtype="S16"),
        phys=np.asarray(phys, dtype="S16"),
        raw=np.asarray(raw, dtype="S16"),
        fields=fields,
        flags=flags,
        values=np.asarray(metrics),
        errors=np.asarray(errors),
    )
    temporary.replace(output)
    print(f"Wrote {len(data['rows']):,} measured events to {output}", flush=True)


def merge_configs(args):
    base = args.output / f"{args.sample}_{args.view}"
    parts = []
    for config in range(1, 11):
        with np.load(Path(f"{base}-config{config}.npz")) as stored:
            parts.append({key: stored[key] for key in stored.files})
    for key in ("fields", "flags"):
        assert all(np.array_equal(parts[0][key], p[key]) for p in parts)
    combined = {key: parts[0][key] if key in ("fields", "flags") else np.concatenate([p[key] for p in parts]) for key in parts[0]}
    temporary = base.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **combined)
    temporary.replace(base.with_suffix(".npz"))


def compare(data, ref, new, contrast):
    from scipy.stats import ks_2samp

    fields = data["fields"]
    values = data["values"]
    m = len(fields)
    rows = []
    for i, name in enumerate(fields):
        x, y = values[ref, i], values[new, i]
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        if min(len(x), len(y)) < 2:
            continue
        xmean, ymean = x.mean(), y.mean()
        err = math.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
        ks = ks_2samp(x, y, method="asymp")
        # Two DKW bands with a union bound over both samples and all observables of this contrast.
        alpha_factor = math.log(4 * m / 0.05)
        radius = math.sqrt(alpha_factor / (2 * len(x))) + math.sqrt(alpha_factor / (2 * len(y)))
        xquant, yquant = np.percentile(x, [5, 50, 95, 99]), np.percentile(y, [5, 50, 95, 99])
        rows.append(
            dict(
                contrast=contrast,
                observable=name.item(),
                n_ref=len(x),
                n_new=len(y),
                ref_mean=xmean,
                new_mean=ymean,
                mean_delta=ymean - xmean,
                mean_delta_pct=100 * (ymean - xmean) / abs(xmean) if abs(xmean) > 1e-10 else None,
                mean_delta_ci95_low=ymean - xmean - 1.96 * err,
                mean_delta_ci95_high=ymean - xmean + 1.96 * err,
                ref_q05=xquant[0],
                new_q05=yquant[0],
                ref_median=xquant[1],
                new_median=yquant[1],
                ref_q95=xquant[2],
                new_q95=yquant[2],
                ref_q99=xquant[3],
                new_q99=yquant[3],
                ks_D=ks.statistic,
                ks_threshold=ks.statistic_location,
                ks_p_approx=ks.pvalue,
                cdf_upper_95_simultaneous=min(1.0, ks.statistic + radius),
                within_3pp_limit=ks.statistic + radius < 0.03,
            )
        )
    return rows


def integrity(data):
    ref = data["release"] == "50k"
    preserved = ~ref & (data["subset"] & LEGACY != 0)
    fresh = ~ref & (data["subset"] & FRESH != 0)
    raw_hashes = set(data["raw"][ref])
    phys_split = {(row, split) for row, split in zip(data["phys"][ref], data["split"][ref])}
    physics = set(data["phys"][ref])
    return {
        "reference_read": int(ref.sum()),
        "fresh_read": int(fresh.sum()),
        "retained_legacy_read": int(preserved.sum()),
        "raw_legacy_matches": sum(row in raw_hashes for row in data["raw"][preserved]),
        "physics_legacy_matches": sum(row in physics for row in data["phys"][preserved]),
        "legacy_same_split_matches": sum((row, split) in phys_split for row, split in zip(data["phys"][preserved], data["split"][preserved])),
        "fresh_raw_overlap": sum(row in raw_hashes for row in data["raw"][fresh]),
        "fresh_physics_overlap": sum(row in physics for row in data["phys"][fresh]),
        "ref_errors": dict(zip(data["flags"].tolist(), data["errors"][ref].sum(axis=0).tolist())),
        "new_errors": dict(zip(data["flags"].tolist(), data["errors"][~ref].sum(axis=0).tolist())),
    }


def compare_correlations(data, ref, new):
    """Compare selected joint shapes in shared bins from the reference quartiles."""
    pairs = (
        ("gen_lead_pt", "target_lead_pt"),
        ("gen_met", "target_met"),
        ("gen_lead_pt", "lead_jet_response"),
        ("gen_lead_abs_eta", "lead_jet_response"),
        ("n_track", "n_cluster"),
        ("target_energy", "candidate_energy"),
        ("target_energy", "hit_calo_energy"),
        ("n_hit_tracker", "n_hit_calo"),
    )
    fields = data["fields"].tolist()
    result = []
    for pair in pairs:
        if not all(name in fields for name in pair):
            continue
        indices = [fields.index(name) for name in pair]
        a, b = data["values"][ref][:, indices], data["values"][new][:, indices]
        a, b = a[np.isfinite(a).all(axis=1)], b[np.isfinite(b).all(axis=1)]
        if min(len(a), len(b)) < 2:
            continue
        bins = [np.r_[-np.inf, np.unique(np.percentile(a[:, i], [25, 50, 75])), np.inf] for i in range(2)]
        a_prob = np.histogramdd(a, bins=bins)[0] / len(a)
        b_prob = np.histogramdd(b, bins=bins)[0] / len(b)
        ac, bc = np.corrcoef(a.T)[0, 1], np.corrcoef(b.T)[0, 1]
        result.append(
            dict(
                x=pair[0],
                y=pair[1],
                n_ref=len(a),
                n_new=len(b),
                pearson_ref=ac,
                pearson_new=bc,
                pearson_delta=bc - ac,
                max_cell_fraction_delta=np.abs(b_prob - a_prob).max(),
                total_variation=np.abs(b_prob - a_prob).sum() / 2,
            )
        )
    return result


def legacy_generator_matches(data):
    """Look for the retained generator kinematics, allowing float-level re-encoding differences."""
    names = ("gen_met", "gen_njet", "gen_ht", "gen_lead_pt", "gen_lead_abs_eta", "gen_dijet_mass")
    columns = [data["fields"].tolist().index(name) for name in names]
    vals = data["values"][:, columns]
    ref = np.flatnonzero(data["release"] == "50k")
    ref = ref[np.argsort(vals[ref, 0])]
    old_mets = vals[ref, 0]
    retained = np.flatnonzero((data["release"] == "1M") & (data["subset"] & LEGACY != 0))
    counts = dict(tested_with_two_jets=0, unique_match=0, same_split=0, no_match=0, ambiguous=0)
    for i in retained:
        target = vals[i]
        if target[1] < 2:
            continue
        counts["tested_with_two_jets"] += 1
        tolerance = 2e-5 + 2e-6 * abs(target[0])
        lo = np.searchsorted(old_mets, target[0] - tolerance, side="left")
        hi = np.searchsorted(old_mets, target[0] + tolerance, side="right")
        possible = ref[lo:hi]
        matches = possible[np.isclose(vals[possible], target, atol=2e-5, rtol=2e-6, equal_nan=True).all(axis=1)]
        if len(matches) == 1:
            counts["unique_match"] += 1
            counts["same_split"] += int(data["split"][matches[0]] == data["split"][i])
        else:
            counts["no_match" if len(matches) == 0 else "ambiguous"] += 1
    return counts


def paired_truth(pf, full):
    def keyed(data):
        fresh = data["release"] == "1M"
        keys = data["seed"][fresh] * 100 + data["entry"][fresh]
        order = np.argsort(keys)
        return keys[order], data["gen"][fresh][order]

    pk, p = keyed(pf)
    fk, f = keyed(full)
    assert np.array_equal(pk, fk)
    return {"shared_events": len(pk), "matching_gen_met_and_jets": int((p == f).sum())}


def plot_contrast(pdf, data, ref, new, rows, title, labels):
    import matplotlib.pyplot as plt

    by_name = {r["observable"]: r for r in rows}
    names = [name for name in PREFERRED if name in by_name][:12]
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        i = data["fields"].tolist().index(name)
        x, y = data["values"][ref, i], data["values"][new, i]
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        low, high = np.percentile(np.r_[x, y], [0.2, 99.8])
        if high <= low:
            high, low = low + 0.5, low - 0.5
        edges = np.linspace(low, high, 41)
        if name.startswith("n_") and high - low < 60:
            edges = np.arange(np.floor(low) - 0.5, np.ceil(high) + 1.5)
        for data_i, label in ((x, labels[0]), (y, labels[1])):
            masses = np.histogram(data_i, bins=edges)[0] / len(data_i)
            ax.stairs(masses, edges, label=label)
        row = by_name[name]
        ax.set_title(f"{name.replace('_', ' ')}  |  KS D = {100*row['ks_D']:.2f} pp", fontsize=10)
        ax.set_ylabel("Fraction / bin")
        ax.grid(alpha=0.15)
    for ax in list(axes.flat)[len(names) :]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8, loc="best")
    fig.suptitle(title + "\nNormalized; display range is central 99.6%, KS uses the full finite range", fontsize=13)
    pdf.savefig(fig)
    plt.close(fig)


def markdown_report(results, destination):
    preamble = """
# CLD 365 GeV TFDS campaign validation

The comparison covers qq, ttbar and fully hadronic WW, for both `_pf` and
`_full`. The two 91 GeV references have no counterpart in the 1M release.
The reference versions are `_pf` 3.4.0 from `50k/tfds` and `_full` 1.0.0
from `50k_full/tfds`. The candidates are `_pf` 3.5.0 and `_full` 1.1.0
from `events_1000000/tfds`.

The main comparison uses every reference event and 60,000 uniformly sampled
fresh-seed records per sample and view. It excludes the reused legacy seeds
using the publication receipts and replays the writer's deterministic
config/split assignment to locate events. WW additionally compares the Grid
and Tallinn subsets, using 35,000 Tallinn records after supplementary
sampling for the site check. The same events are selected in both views.

The Kolmogorov–Smirnov distance (KS D) is the largest absolute difference
between the two empirical cumulative distributions. The practical criterion
is a KS distance below 3 percentage points. The report uses conservative
simultaneous 95% DKW bounds across observables within each comparison.
A bound above 3 percentage points means this check did not establish
equivalence at that margin. It does not by itself establish a discrepancy. Conditional
metrics use events where the quantity is defined. The corresponding
matching efficiency and jet counts are also tested. The CSV includes means,
pointwise uncertainty for mean differences, and 5th, 50th, 95th and 99th
percentiles. Approximate KS p-values are diagnostic only, particularly for
discrete variables with ties. The joint-shape CSV compares selected
correlations and occupancies in bins set by the reference quartiles.

## Comparisons

| Sample | View | Comparison | Reference | Candidate | Largest observed KS D | Metrics within 3 pp |
|---|---|---|---:|---:|---:|---:|
"""
    lines = [preamble.lstrip().rstrip()]
    for sample in SAMPLES:
        for view in VIEWS:
            data = results[f"{sample}_{view}"]
            for name, result in data["contrasts"].items():
                largest = result["largest_D"][0]
                lines.append(
                    f"| {sample} | {view} | {name} | {result['n_ref']:,} | {result['n_new']:,} | "
                    f"{100 * largest['ks_D']:.3f} pp ({largest['observable']}) | {result['n_within_3pp']}/{result['n_metrics']} |"
                )
    lines.extend(["", "## Checks and exceptions", ""])
    shard_report = destination.with_name("shard_integrity.json")
    if shard_report.is_file():
        shards = read_json(shard_report)
        lines.extend(
            [f"Verified ArrayRecord header and record-count checks for {shards['shards']:,} shards, with {len(shards['errors'])} errors.", ""]
        )
    flag_count = 0
    for sample in SAMPLES:
        for view in VIEWS:
            data = results[f"{sample}_{view}"]
            check = data["integrity"]
            legacy = data["legacy_generator_matches"]
            flag_count += sum(check["ref_errors"].values()) + sum(check["new_errors"].values())
            absolute_matches = check["raw_legacy_matches"]
            lines.append(
                f"- {sample} {view}: {legacy['same_split']:,}/{legacy['tested_with_two_jets']:,} retained two-jet events matched "
                f"generator kinematics and their original split. {absolute_matches:,}/{check['retained_legacy_read']:,} "
                f"sampled legacy records matched the serialized payload byte-for-byte; there were "
                f"{check['fresh_raw_overlap']} byte-for-byte matches of fresh records to the reference."
            )
            for name, result in data["contrasts"].items():
                if result["not_established"]:
                    metrics = ", ".join(result["not_established"])
                    lines.append(f"- {sample} {view}, {name}: the equivalence bound was not established for {metrics}.")
        cross = results[f"{sample}_paired_truth"]
        lines.append(
            f"- {sample} cross-view pairing: {cross['matching_gen_met_and_jets']:,}/{cross['shared_events']:,} "
            "provenance-matched records had exactly equal generator MET and generator jets."
        )
    lines.extend(
        [
            "",
            f"The finite-value, alignment, class, label-reference and energy-closure checks recorded {flag_count} failed flags.",
            "See the JSON for any individual violations and the CSV for individual observables.",
        ]
    )
    track_tails = destination.with_name("track_tail_diagnostics.csv")
    track_examples = destination.with_name("track_tail_examples.json")
    if track_tails.is_file() and track_examples.is_file():
        lines.extend(
            [
                "",
                "## Reconstructed track tails",
                "",
                "The event scalar sum of reconstructed track transverse momenta has a long, nonphysical tail in both releases. "
                "Inspecting the largest sampled events showed that a single near-zero-curvature track dominates each example. "
                "The clipped mean is a sensitivity diagnostic, not a cut applied to the datasets.",
                "",
                "| Sample | Group | Events with track sum pT above 1 TeV | Clipped mean at 365 GeV |",
                "|---|---|---:|---:|",
            ]
        )
        with track_tails.open() as handle:
            for row in csv.DictReader(handle):
                n = int(row["n"])
                count = int(row["n_above_1000"])
                lines.append(
                    f"| {row['sample']} | {row['group']} | {count:,}/{n:,} ({100 * count / n:.3f}%) | "
                    f"{float(row['mean_capped_at_365']):.2f} GeV |"
                )
        lines.append("")
        for sample in read_json(track_examples):
            lines.append(
                f"- {sample['sample']} {sample['group']}: leading reconstructed track pT "
                f"{sample['max_track_pt_gev']:,.0f} GeV at fitted curvature {sample['omega_inverse_mm']:.2g} mm⁻¹."
            )
    lines.extend(
        [
            "",
            "This is a distributional validation on sampled candidate records, not an exhaustive comparison of every record, "
            "arbitrarily rare tails, unmeasured higher-dimensional correlations or absolute cross sections.",
        ]
    )
    destination.write_text("\n".join(lines) + "\n")


def build_report(args):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages

    output = args.output
    results = {}
    all_rows = []
    joint_rows = []
    with PdfPages(output / "distributions.pdf") as pdf:
        for sample in SAMPLES:
            paired = {}
            for view in VIEWS:
                with np.load(output / f"{sample}_{view}.npz") as source:
                    data = {key: source[key] for key in source.files}
                paired[view] = data
                ref = data["release"] == "50k"
                fresh = ~ref & (data["subset"] & FRESH != 0)
                comparisons = [("fresh vs 50k", ref, fresh, ("Original 50k", "New seeds in 1M"))]
                if sample == "ww_fullhad":
                    grid = ~ref & (data["subset"] & GRID != 0)
                    local = ~ref & (data["subset"] & TALLINN != 0)
                    comparisons += [
                        ("Grid vs 50k", ref, grid, ("Original 50k", "Grid")),
                        ("Tallinn vs 50k", ref, local, ("Original 50k", "Tallinn new seeds")),
                        ("Tallinn vs Grid", grid, local, ("Grid", "Tallinn new seeds")),
                    ]
                summary = {"integrity": integrity(data), "legacy_generator_matches": legacy_generator_matches(data), "contrasts": {}}
                for label, x, y, legend in comparisons:
                    rows = compare(data, x, y, label)
                    for row in rows:
                        row.update(sample=sample, view=view)
                    all_rows += rows
                    joint = compare_correlations(data, x, y)
                    for row in joint:
                        row.update(sample=sample, view=view, contrast=label)
                    joint_rows += joint
                    worst = sorted(rows, key=lambda row: row["ks_D"], reverse=True)
                    summary["contrasts"][label] = {
                        "n_ref": int(x.sum()),
                        "n_new": int(y.sum()),
                        "n_metrics": len(rows),
                        "n_within_3pp": sum(bool(r["within_3pp_limit"]) for r in rows),
                        "largest_D": worst[:8],
                        "not_established": [r["observable"] for r in worst if not r["within_3pp_limit"]],
                    }
                    if label in ("fresh vs 50k", "Tallinn vs Grid"):
                        plot_contrast(pdf, data, x, y, rows, f"CLD {sample} / {view} / {label}", legend)
                results[f"{sample}_{view}"] = summary
            results[f"{sample}_paired_truth"] = paired_truth(paired["pf"], paired["full"])
    with (output / "observable_comparisons.csv").open("w") as handle:
        table = csv.DictWriter(handle, fieldnames=["sample", "view"] + [k for k in all_rows[0] if k not in ("sample", "view")])
        table.writeheader()
        table.writerows(all_rows)
    with (output / "joint_comparisons.csv").open("w") as handle:
        table = csv.DictWriter(
            handle, fieldnames=["sample", "view", "contrast"] + [k for k in joint_rows[0] if k not in ("sample", "view", "contrast")]
        )
        table.writeheader()
        table.writerows(joint_rows)
    (output / "validation_summary.json").write_text(json.dumps(results, indent=2, default=lambda x: x.item()) + "\n")
    markdown_report(results, output / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/local/joosep/mlpf/cld/v1.4.0"))
    parser.add_argument("--work-root", type=Path, default=Path("/local/joosep/mlpf/.key4hep_tfds"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid-starts", type=Path)
    parser.add_argument("--fresh-sample", type=int, default=60_000)
    parser.add_argument("--legacy-sample", type=int, default=4_000)
    parser.add_argument("--tallinn-sample", type=int, default=35_000)
    parser.add_argument("--reference-limit-per-split", type=int, default=0, help="Limit the reference read during a smoke test")
    parser.add_argument("--sample", choices=SAMPLES)
    parser.add_argument("--view", choices=VIEWS)
    parser.add_argument("--config", type=int, choices=range(1, 11), help="Collect just one TFDS configuration")
    parser.add_argument("--merge-configs", action="store_true", help="Merge ten previously collected configurations")
    parser.add_argument("--report", action="store_true", help="Summarize six previously collected scans")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = parser.parse_args()
    if args.report:
        build_report(args)
    else:
        if not (args.sample and args.view):
            parser.error("--sample and --view are required when collecting data")
        if args.merge_configs:
            merge_configs(args)
            return
        if args.sample == "ww_fullhad" and args.grid_starts is None:
            parser.error("--grid-starts is required for WW provenance")
        collect(args)


if __name__ == "__main__":
    main()
