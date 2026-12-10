#!/usr/bin/env python3
"""Rank Flatiron shared-truth top-pair checkpoints and optionally append the v2 score grid."""

import argparse
from collections import defaultdict
import csv
import html
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

DETECTORS = {"cld": "CLD", "clic": "CLIC", "idea": "IDEA", "ild": "ILD", "colliderml": "ColliderML"}
MODALITIES = {"hits": "Raw hits", "track_calohit": "Tracks + calo hits", "track_cluster": "Tracks + clusters"}
BACKBONES = ("HEPTv2", "FlashAttention")
BASELINE = ("track_cluster", "HEPTv2")
STEP = 100_000
STEPS = tuple(range(10_000, STEP + 1, 10_000))
DEFAULT_SCORE = (0.20, (1 / 3, 1 / 3, 1 / 3))
ALTERNATE_SCORES = tuple((tau, weights) for tau in (0.10, 0.20, 0.30) for weights in ((0.50, 0.25, 0.25), (0.25, 0.50, 0.25), (0.25, 0.25, 0.50)))
SCORE_SPECS = (DEFAULT_SCORE, *ALTERNATE_SCORES)
DEFAULT_JET_V2 = (0.05, 0.20, 0.60)
ALTERNATE_JET_V2 = tuple(
    (bias, spread, f1_weight)
    for bias in (0.03, 0.05, 0.10)
    for spread in (0.10, 0.20, 0.40)
    for f1_weight in (0.50, 0.60, 0.80)
    if (bias, spread, f1_weight) != DEFAULT_JET_V2
)


def quality(particle, jet, event_error, spec=DEFAULT_SCORE):
    tau, weights = spec
    closure = 1 / (1 + event_error / tau)
    return 100 * math.prod(component**w for component, w in zip((particle, jet, closure), weights))


def jet_quality(f1, median, iqr, spec=DEFAULT_JET_V2):
    """Combine jet coverage, calibration bias, and relative resolution."""
    if spec is None or f1 == 0:
        return f1
    if not (math.isfinite(median) and median > 0 and math.isfinite(iqr) and iqr >= 0):
        raise ValueError("Nonzero jet F1 requires a valid response median and IQR")
    bias_scale, width_scale, f1_weight = spec
    bias = 1 / (1 + abs(median - 1) / bias_scale)
    width = 1 / (1 + iqr / median / width_scale)
    return f1**f1_weight * (bias * width) ** ((1 - f1_weight) / 2)


def read_checkpoint(path, key, sample, step, selection, version):
    detector, inputs, backbone = key
    source = path.parent / "history_shared_truth_10k" / f"step_{step}.json"
    replay = json.loads(source.read_text())
    metadata = replay["checkpoint_reevaluation"]
    if metadata["checkpoint"] != f"checkpoint-{step}.pth":
        raise ValueError(f"Wrong checkpoint in {source}")
    particles = replay["valid"]
    p = f"metrics/shared_truth/sample/{sample}/particle/"
    j = f"validation/shared_truth/sample/{sample}/jet/"
    f1 = particles[p + "matching/f1"]
    pid = particles[p + "matched/pid_accuracy"]
    energy = particles[p + "event/energy_relative_abs_error"]
    scalar_pt = particles[p + "event/scalar_pt_relative_abs_error"]
    jet_f1 = replay[j + "response_qualified_f1"]
    median = replay[j + "med"]
    iqr = replay[j + "iqr"]
    valid_events = particles[p + "event_samples"]
    jet_events = replay[j + "event_samples"]
    ref_jets = replay[j + "num_reference_jets"]
    if not all(0 <= x <= 1 for x in (f1, pid, jet_f1)) or not all(math.isfinite(x) and x >= 0 for x in (energy, scalar_pt)):
        raise ValueError(f"Invalid metric in {source}")
    truth = [entry for entry in metadata["validation_selection"] if entry["sample"] == sample]
    test = metadata["test_selection"][sample]
    signature = (sample, truth, test["version"], test["splits"], valid_events, jet_events, ref_jets)
    if not all(x > 0 for x in (valid_events, jet_events, ref_jets)) or valid_events != sum(x["events"] for x in truth):
        raise ValueError(f"Invalid sample coverage in {source}")
    if selection.setdefault(detector, signature) != signature:
        raise ValueError(f"Shared event selection or counts differ across checkpoints or runs for {detector}")
    particle = f1 * (1 + pid) / 2
    error = mean((energy, scalar_pt))
    jet = jet_quality(jet_f1, median, iqr, DEFAULT_JET_V2 if version == 2 else None)
    scores = tuple(quality(particle, jet, error, spec) for spec in SCORE_SPECS)
    if version == 2:
        scores += tuple(quality(particle, jet_quality(jet_f1, median, iqr, spec), error) for spec in ALTERNATE_JET_V2)
    row = {
        "detector": detector,
        "inputs": inputs,
        "backbone": backbone,
        "run": path.parent.name,
        "sample": sample,
        "step": step,
        "score": scores[0],
        "particle_component": particle,
        "jet_component": jet,
        "event_component": 1 / (1 + error / DEFAULT_SCORE[0]),
        "particle_matching_f1": f1,
        "matched_pid_accuracy": pid,
        "event_energy_relative_abs_error": energy,
        "event_scalar_pt_relative_abs_error": scalar_pt,
        "validation_events": int(valid_events),
        "jet_events": jet_events,
        "reference_jets": ref_jets,
        "scores": scores,
    }
    if version == 2:
        row.update(
            score_v1=quality(particle, jet_f1, error),
            response_qualified_jet_f1=jet_f1,
            jet_median_response=median,
            jet_response_iqr=iqr,
            relative_jet_response_iqr=iqr / median if median > 0 else math.nan,
            angular_matched_jets=replay[j + "num_angular_matches"],
        )
    return row


def read_curves(manifest_list, steps=(STEP,), version=1):
    records, selection = {}, {}
    for line in manifest_list.read_text().splitlines():
        path = Path(line)
        manifest = json.loads(path.read_text())
        detector, tail = manifest["job"]["variant_name"].split("_", 1)
        backbone = "FlashAttention" if tail.endswith("_attention") else "HEPTv2"
        key = detector, tail.removesuffix("_attention"), backbone
        if key in records:
            raise ValueError(f"Repeated run for {key}")
        config = manifest["resolved_config"]
        (sample,) = [s for s in config["enabled_test_datasets"] if s.endswith("_ttbar_full")]
        records[key] = [read_checkpoint(path, key, sample, step, selection, version) for step in steps]
    expected = {(d, m, b) for d in DETECTORS for m in MODALITIES for b in BACKBONES}
    if set(records) != expected:
        raise ValueError(f"Unexpected detector–modality coverage: {set(records) ^ expected}")
    return records


def read_records(manifest_list, version=1):
    return {key: rows[0] for key, rows in read_curves(manifest_list, version=version).items()}


def rank_ranges(series):
    ranks = defaultdict(list)
    for i in range(len(next(iter(series.values())))):
        ordered = sorted(series, key=lambda key: (-series[key][i], key))
        for pos, key in enumerate(ordered):
            rank = ranks[ordered[pos - 1]][-1] if pos and math.isclose(series[key][i], series[ordered[pos - 1]][i], abs_tol=1e-10) else pos + 1
            ranks[key].append(rank)
    return {key: (r[0], min(r), max(r)) for key, r in ranks.items()}


def rank_runs(records):
    runs, overall = [], []
    spec_count = len(next(iter(records.values()))["scores"])
    has_v1 = "score_v1" in next(iter(records.values()))
    configs = [(m, b) for m in MODALITIES for b in BACKBONES]
    for detector in DETECTORS:
        chosen = {key: records[(detector, *key)] for key in configs}
        ranks = rank_ranges({key: row["scores"] for key, row in chosen.items()})
        for key in sorted(chosen, key=lambda k: (-chosen[k]["score"], k)):
            row = chosen[key]
            rank, rank_min, rank_max = ranks[key]
            runs.append(
                {
                    **{f: v for f, v in row.items() if f != "scores"},
                    "rank_within_detector": rank,
                    "gain_over_detector_baseline": row["score"] - chosen[BASELINE]["score"],
                    "sensitivity_rank_min": rank_min,
                    "sensitivity_rank_max": rank_max,
                }
            )
    macro = {
        key: tuple(mean(records[(d, *key)]["scores"][i] - records[(d, *BASELINE)]["scores"][i] for d in DETECTORS) for i in range(spec_count))
        for key in configs
    }
    ranks = rank_ranges(macro)
    for inputs, backbone in sorted(macro, key=lambda k: (-macro[k][0], k)):
        key = inputs, backbone
        rank, rank_min, rank_max = ranks[key]
        gains = {f"{d}_gain": records[(d, *key)]["score"] - records[(d, *BASELINE)]["score"] for d in DETECTORS}
        v1 = {"mean_gain_v1": mean(records[(d, *key)]["score_v1"] - records[(d, *BASELINE)]["score_v1"] for d in DETECTORS)} if has_v1 else {}
        overall.append(
            {
                "rank": rank,
                "inputs": inputs,
                "backbone": backbone,
                "mean_gain": macro[key][0],
                **v1,
                **gains,
                "sensitivity_rank_min": rank_min,
                "sensitivity_rank_max": rank_max,
            }
        )
    return runs, overall


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    head = "".join(f'<th scope="col">{html.escape(str(cell))}</th>' for cell in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def rank_span(row):
    lo, hi = row["sensitivity_rank_min"], row["sensitivity_rank_max"]
    return str(lo) if lo == hi else f"{lo}–{hi}"


def signed(value):
    return "0.00" if round(value, 2) == 0 else f"{value:+.2f}"


def write_html(path, runs, overall, version=1):
    has_v1 = version == 2
    header = ["Rank", "Inputs", "Backbone", "Mean gain (pts)"]
    if has_v1:
        header.append("Mean gain v1")
    header.extend((*DETECTORS.values(), "Sensitivity rank"))
    leaderboard = [
        [
            r["rank"],
            MODALITIES[r["inputs"]],
            r["backbone"],
            signed(r["mean_gain"]),
            *([signed(r["mean_gain_v1"])] if has_v1 else []),
            *(signed(r[f"{d}_gain"]) for d in DETECTORS),
            rank_span(r),
        ]
        for r in overall
    ]
    details = []
    for d, label in DETECTORS.items():
        group = [r for r in runs if r["detector"] == d]
        rows = [
            [
                r["rank_within_detector"],
                MODALITIES[r["inputs"]],
                r["backbone"],
                f'{r["score"]:.2f}',
                *([f'{r["score_v1"]:.2f}'] if has_v1 else []),
                signed(r["gain_over_detector_baseline"]),
                f'{100 * r["particle_component"]:.1f}',
                f'{100 * r["jet_component"]:.1f}',
                f'{100 * r["event_component"]:.1f}',
                rank_span(r),
            ]
            for r in group
        ]
        support = group[0]
        fields = ["Rank", "Inputs", "Backbone", "Score v2", "Score v1"] if has_v1 else ["Rank", "Inputs", "Backbone", "Score"]
        details.append(
            f"<section><h2>{label}</h2><p>{support['validation_events']:,} particle-validation events · "
            f"{support['jet_events']:,} jet-evaluation events · {support['reference_jets']:,} truth jets</p>"
            + table([*fields, "Gain (pts)", "Particle", "Jet", "Event", "Sensitivity rank"], rows)
            + "</section>"
        )
    document = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Flatiron reconstruction quality rankings</title>
<style>
:root{color-scheme:light;background:#f4f8fa;color:#142b39;font:16px/1.55 system-ui,sans-serif}
body{margin:0} main{max-width:1080px;margin:auto;padding:2.5rem 1rem 4rem}
h1{font-size:clamp(2rem,5vw,3.4rem);line-height:1.05;margin:.4rem 0 .9rem}
h2{margin:.1rem 0 .35rem;line-height:1.16} p{margin:.2rem 0 .95rem;max-width:78ch}
.eyebrow{font-size:.8rem;letter-spacing:.09em;font-weight:700;color:#006789}
section{background:white;border:1px solid #dce6eb;border-radius:.6rem;padding:1.15rem;margin-top:1rem}
.table{overflow-x:auto} table{width:100%;border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:.48rem .58rem;border-bottom:1px solid #dce6eb;text-align:right}
th:nth-child(2),th:nth-child(3),td:nth-child(2),td:nth-child(3){text-align:left}
th{color:#32535f;background:#eef5f7} tbody tr:first-child{background:#e9f5f8;font-weight:650}
small{display:block;color:#46616c} code{font-size:.93em}
@media print{:root{background:white} section{break-inside:avoid} main{padding:0}}
</style><main>
<p class="eyebrow">PARTICLE FLOW / SHARED-TRUTH BENCHMARK</p>
<h1>Reconstruction quality rankings</h1>
<p>100k checkpoints · top-pair samples · 30 runs · five detectors</p>
<section><h2>Overall modality × backbone</h2>
<p>Each detector has equal weight. Gains are score points over its own HEPTv2 tracks + clusters baseline.
This is a benchmark ranking of configurations, not a ranking of detectors.</p>
"""
    if has_v1:
        document = document.replace("Reconstruction quality rankings</h1>", "Reconstruction quality rankings · v2</h1>")
    document += table(header, leaderboard)
    jet_desc = (
        "<code>J = F1^0.60 × (1 + |median − 1| / 0.05)^−0.20 × (1 + (IQR / median) / 0.20)^−0.20</code> "
        "using response-qualified jet F1 and the response median and IQR from angularly matched jets. "
        "Version 1 uses jet F1 alone."
        if has_v1
        else "<code>J</code> is response-qualified jet F1."
    )
    sensitivity_count = len(ALTERNATE_SCORES) + (len(ALTERNATE_JET_V2) if has_v1 else 0)
    jet_sensitivity = (
        " The v2 jet checks vary the bias scale from 0.03 to 0.10, the relative IQR scale from 0.10 to 0.40, "
        "and the F1 weight from 0.50 to 0.80, holding the other score components fixed."
        if has_v1
        else ""
    )
    document += (
        "<small>Detector columns show the individual gains. "
        f"Sensitivity rank is the range across the default score and {sensitivity_count} alternate specifications.</small>"
        "</section>" + "".join(details) + f"""
<section><h2>Score and caveats</h2>
<p><code>Q = 100 × (P × J × C)^(1/3)</code>.
<code>P = F1 × (1 + matched PID accuracy) / 2</code>.
{jet_desc}
<code>C = 1 / (1 + mean(relative energy MAE, relative scalar-pT MAE) / 0.20)</code>.
The tables show the components on a 0–100 scale.</p>
<p>Sensitivity checks vary the closure scale over 0.10, 0.20, and 0.30 and assign weights 0.50/0.25/0.25 to the three components in turn.{jet_sensitivity}
Rank ranges are not confidence intervals. Point estimates use fixed event selections within each detector.
ColliderML and the Key4hep detectors use different jet definitions and physics samples, so raw scores should not be used to rank detectors.</p>
</section></main></html>
"""
    )
    path.write_text(document)


def append_score_grid(curves, report_dir):
    """Append one page to the two source PDFs so repeated runs do not duplicate it."""
    if __package__:
        from . import render_flatiron_shared_truth as grid
    else:
        import render_flatiron_shared_truth as grid

    inputs = [report_dir / name for name in ("validation-grids.pdf", "jet-grids.pdf")]
    if missing := [path for path in inputs if not path.is_file()]:
        raise FileNotFoundError(f"Missing source report parts: {missing}")
    grid.matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.edgecolor": grid.GRID, "axes.axisbelow": True})
    dets = tuple(DETECTORS)
    fig, axes = grid.canvas(
        dets,
        "SHARED-TRUTH SCORE   /   TOP PAIR",
        1,
        1,
        "Reconstruction quality score",
        "Version 2 · particle matching and ID, event closure, and jet F1, response bias and resolution · higher is better",
    )
    grid.draw_curves(axes, dets, curves, (), "score", "points")
    grid.footers(
        fig,
        "Optimizer steps",
        "10k checkpoints. The jet block weights F1, median bias and relative IQR 60/20/20. Y scales are shared within detector rows.",
        "Same events within each detector. Different samples and jet definitions across detectors, so do not rank detector rows.",
    )
    with TemporaryDirectory(dir=report_dir) as temp:
        stage = Path(temp)
        figure_pdf = stage / "reconstruction-quality-score-grid.pdf"
        figure_png = stage / "reconstruction-quality-score-grid.png"
        fig.savefig(figure_pdf, metadata={"Title": "Flatiron reconstruction quality score v2"})
        fig.savefig(figure_png, dpi=145)
        grid.plt.close(fig)
        merged = stage / "validation-and-jet-grids.pdf"
        subprocess.run(["pdfunite", *(str(path) for path in inputs), str(figure_pdf), str(merged)], check=True)
        for path in (figure_pdf, figure_png, merged):
            path.replace(report_dir / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_list", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", type=int, choices=(1, 2), default=1, help="Version 2 includes jet median bias and relative IQR")
    parser.add_argument("--report-dir", type=Path, help="Append a v2 checkpoint score grid to the validation and jet report")
    args = parser.parse_args()
    if args.report_dir and args.version != 2:
        parser.error("--report-dir requires --version 2")
    curves = read_curves(args.manifest_list, steps=STEPS if args.report_dir else (STEP,), version=args.version)
    runs, overall = rank_runs({key: rows[-1] for key, rows in curves.items()})
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "scores-by-detector.csv", runs)
    write_csv(args.output / "overall-configuration-ranking.csv", overall)
    write_html(args.output / "reconstruction-quality-rankings.html", runs, overall, version=args.version)
    if args.report_dir:
        rows = [{k: v for k, v in row.items() if k != "scores"} for key in sorted(curves) for row in curves[key]]
        write_csv(args.output / "score-curves.csv", rows)
        append_score_grid(curves, args.report_dir)
    print(f"Wrote rankings for {len(runs)} runs and {len(overall)} configurations in {args.output}")


if __name__ == "__main__":
    main()
