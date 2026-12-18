"""Validate the input normalization statistics of one dataset version on events they were not computed from.

Reads events of a split (test by default) as training reads them, applies the clip, log1p and standardization
recorded in mlpf/model/input_normalization_stats/<dataset>_<version>.yaml to every column of every element
kind, and checks that the result is centred, has unit width and has no extreme values. For <source>_full
datasets this covers tracks, clusters, tracker hits and calorimeter hits. The track and cluster values are
also compared with the output of the model's InputNormalization module.

    python scripts/validate_input_normalization.py cld 3.5.0 --data-dir DATA_DIR --output-dir OUT
    python scripts/validate_input_normalization.py cld_full 1.2.0 --data-dir DATA_DIR --output-dir OUT --max-events-per-build 50

Writes OUT/<dataset>_<version>.json with the summary of each column and its flags, and one
OUT/<dataset>_<version>_<kind>.png of the normalized distributions per element kind. Exits with status 1
if a column is flagged and --strict is given.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from mlpf.conf import ELEMENT_TYPES, SOURCE_IDS, recorded_transform, stats_path, transform_values
from mlpf.model.input_normalization import InputNormalization
from scripts.compute_input_normalization_stats import DATASETS, FULL_CHUNK_EVENTS, CHUNK_EVENTS, event_inputs, open_builds, stat_kinds

# Histogram of the normalized values; values beyond the range are counted in the outer bins.
Z_RANGE, Z_BINS = 10.0, 200
# A column is flagged when its normalized values on the validation events are off-centre, too wide or narrow,
# reach further than MAX_ABS_Z standard deviations, or have more than TAIL_FRACTION beyond five.
MEAN_TOLERANCE = 0.1
STD_TOLERANCE = 0.15
MAX_ABS_Z = 20.0
TAIL_FRACTION = 1e-3
# More than this fraction of a column in one histogram bin: nearly constant, so standardization adds little.
SPIKE_FRACTION = 0.9


def normalize(values, column):
    """Normalized values of one column, as the statistics file prescribes."""
    return (transform_values(values, recorded_transform(column)) - column["mean"]) / column["std"]


def transform_label(column):
    transform = recorded_transform(column)
    if transform["log1p_scale"] is not None:
        label = f"log1p(x/{transform['log1p_scale']:g})"
    elif transform["signed_log1p_scale"] is not None:
        label = f"signed log1p(|x|/{transform['signed_log1p_scale']:g})"
    else:
        label = "arcsinh" if transform["arcsinh"] else "linear"
    return label + (", nonzero / RMS" if transform["sparse"] else "")


class ColumnSummary:
    def __init__(self):
        self.count, self.total, self.total_sq = 0, 0.0, 0.0
        self.minimum, self.maximum = np.inf, -np.inf
        self.beyond5, self.beyond10, self.nonfinite = 0, 0, 0
        self.histogram = np.zeros(Z_BINS, dtype=np.int64)

    def add(self, z):
        finite = np.isfinite(z)
        self.nonfinite += int((~finite).sum())
        z = z[finite]
        if len(z) == 0:
            return
        self.count += len(z)
        self.total += float(z.sum())
        self.total_sq += float(np.square(z).sum())
        self.minimum, self.maximum = min(self.minimum, float(z.min())), max(self.maximum, float(z.max()))
        self.beyond5 += int((np.abs(z) > 5).sum())
        self.beyond10 += int((np.abs(z) > 10).sum())
        self.histogram += np.histogram(np.clip(z, -Z_RANGE, Z_RANGE), bins=Z_BINS, range=(-Z_RANGE, Z_RANGE))[0]

    def result(self, sparse=False):
        """Summary and flags; a sparse column holds its nonzero values, which have unit RMS and are not centred."""
        mean = self.total / self.count
        std = float(np.sqrt(max(self.total_sq / self.count - mean**2, 0.0)))
        rms = float(np.sqrt(self.total_sq / self.count))
        summary = {
            "count": self.count,
            "mean": mean,
            "std": std,
            "rms": rms,
            "min": self.minimum,
            "max": self.maximum,
            "fraction_beyond_5": self.beyond5 / self.count,
            "fraction_beyond_10": self.beyond10 / self.count,
            "largest_bin_fraction": float(self.histogram.max() / self.count),
            "nonfinite": self.nonfinite,
        }
        flags = []
        if self.nonfinite:
            flags.append("nonfinite")
        if abs(mean) > MEAN_TOLERANCE and not sparse:
            flags.append("off-centre")
        if abs((rms if sparse else std) - 1) > STD_TOLERANCE:
            flags.append("width")
        if max(abs(self.minimum), abs(self.maximum)) > MAX_ABS_Z:
            flags.append("extreme")
        if summary["fraction_beyond_5"] > TAIL_FRACTION:
            flags.append("tail")
        if summary["largest_bin_fraction"] > SPIKE_FRACTION:
            flags.append("spike")
        return {**summary, "flags": flags}


def module_difference(X, dataset, version, columns):
    """Largest difference between these normalized track/cluster values and the model's InputNormalization."""
    rows = X[np.isin(X[:, 0], list(ELEMENT_TYPES))]
    if len(rows) == 0:
        return 0.0
    module = InputNormalization(X.shape[1], {dataset: version})
    source_id = torch.tensor([SOURCE_IDS[dataset.removesuffix("_full")]])
    out = module(torch.as_tensor(rows, dtype=torch.float32)[None], source_id)[0].double().numpy()
    difference = 0.0
    for elemtype, name in ELEMENT_TYPES.items():
        selected = rows[:, 0] == elemtype
        for column in columns[name]:
            if column["std"] > 0 and selected.any():
                expected = normalize(rows[selected, column["column"]], column)
                # The module works in float32.
                difference = max(difference, float(np.max(np.abs(out[selected, column["column"]] - expected) / (1 + np.abs(expected)))))
    return difference


def plot_kind(path, title, columns, summaries):
    shown = [column for column in columns if column["column"] in summaries]
    if not shown:
        return
    ncols = 5
    nrows = -(-len(shown) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.4 * nrows), squeeze=False)
    edges = np.linspace(-Z_RANGE, Z_RANGE, Z_BINS + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    reference = np.exp(-0.5 * centres**2) / np.sqrt(2 * np.pi)
    for ax, column in zip(axes.flat, shown):
        summary = summaries[column["column"]]
        density = summary.histogram / (summary.count * (edges[1] - edges[0]))
        ax.step(centres, density, where="mid", color="#0072B2", linewidth=1.0)
        ax.plot(centres, reference, color="0.6", linewidth=0.8, linestyle="--")
        ax.set_yscale("log")
        ax.set_ylim(1e-7, 20)
        result = summary.result()
        ax.set_title(f"{column['name']} ({transform_label(column)})", fontsize=8, color="#D55E00" if result["flags"] else "black")
        ax.text(0.03, 0.95, f"mean {result['mean']:.2f}\nstd {result['std']:.2f}", transform=ax.transAxes, va="top", fontsize=7)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(shown) :]:
        ax.axis("off")
    fig.suptitle(f"{title}: normalized values, dashed = unit normal, outer bins hold the overflow", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("version")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="test", help="split to validate on (default: test, which the statistics do not use)")
    parser.add_argument("--max-events-per-build", type=int, default=200, help="evenly spaced events read per config")
    parser.add_argument("--strict", action="store_true", help="exit with status 1 if a column is flagged")
    args = parser.parse_args()

    stats = yaml.safe_load(stats_path(args.dataset, args.version).read_text())
    kinds = stat_kinds(args.dataset)
    source = args.dataset.removesuffix("_full")
    chunk_events = FULL_CHUNK_EVENTS if args.dataset.endswith("_full") else CHUNK_EVENTS
    # Columns with a zero std are constant in the train split: the model leaves them at zero.
    summaries = {name: {c["column"]: ColumnSummary() for c in stats[name] if not c.get("categorical") and c["std"] > 0} for name in kinds.values()}
    events, difference = 0, 0.0
    for builder in open_builds(args.dataset, args.version, args.data_dir):
        data = builder.as_data_source(split=args.split)
        size = min(len(data), args.max_events_per_build)
        indices = np.linspace(0, len(data) - 1, size, dtype=np.int64)
        for start in range(0, size, chunk_events):
            X = np.concatenate([event_inputs(data[int(i)], source) for i in indices[start : start + chunk_events]]).astype(np.float64)
            if start == 0:
                difference = max(difference, module_difference(X, args.dataset, args.version, stats))
            for code, name in kinds.items():
                rows = X[X[:, 0] == code]
                for column in stats[name]:
                    if column["column"] in summaries[name]:
                        values = rows[:, column["column"]]
                        # A sparse column stays 0 where it is 0: its nonzero values are the ones to check.
                        values = values[values != 0] if recorded_transform(column)["sparse"] else values
                        if len(values):
                            summaries[name][column["column"]].add(normalize(values, column))
        events += size

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_{args.version}"
    report = {"dataset": args.dataset, "version": args.version, "split": args.split, "events": events, "module_difference": difference, "kinds": {}}
    flagged = []
    print(f"{tag}: {events} {args.split} events, largest relative difference from InputNormalization {difference:.1e}")
    print(f"{'kind':12s} {'column':22s} {'mean':>7s} {'std':>6s} {'min':>8s} {'max':>8s} {'|z|>5':>9s} {'|z|>10':>9s}  flags")
    for name in kinds.values():
        report["kinds"][name] = {}
        for column in stats[name]:
            if column.get("categorical"):
                report["kinds"][name][column["name"]] = {"categorical": True}
                continue
            if column["column"] not in summaries[name]:
                report["kinds"][name][f"{column['column']}:{column['name']}"] = {"constant": True}
                continue
            if summaries[name][column["column"]].count == 0:
                report["kinds"][name][f"{column['column']}:{column['name']}"] = {"constant": True}
                continue
            result = summaries[name][column["column"]].result(sparse=recorded_transform(column)["sparse"])
            if recorded_transform(column)["sparse"]:
                result["sparse"] = True
            report["kinds"][name][f"{column['column']}:{column['name']}"] = result
            if result["flags"]:
                flagged.append(f"{name}.{column['name']}: {', '.join(result['flags'])}")
            print(
                f"{name:12s} {column['name']:22s} {result['mean']:7.3f} {result['std']:6.3f} {result['min']:8.2f} {result['max']:8.2f} "
                f"{result['fraction_beyond_5']:9.2e} {result['fraction_beyond_10']:9.2e}  {' '.join(result['flags'])}"
            )
        plot_kind(args.output_dir / f"{tag}_{name}.png", f"{tag} {name}", stats[name], {c: s for c, s in summaries[name].items() if s.count})
    if difference > 1e-4:
        flagged.append(f"InputNormalization differs by {difference:.1e}")
    report["flagged"] = flagged
    (args.output_dir / f"{tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.output_dir / tag}.json; {len(flagged)} flagged")
    if flagged and args.strict:
        sys.exit(1)


if __name__ == "__main__":
    main()
