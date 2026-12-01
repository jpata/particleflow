"""Archive the key4hep_full_inputs_100k runs used by the slides."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

STUDY = Path(__file__).resolve().parent
DETECTORS = ("cld", "clic", "ild")
MODALITIES = ("hits", "track_calohit", "track_cluster")


def archive_history(source, target, splits):
    target.mkdir(parents=True)
    shutil.copy2(source / "scenario-manifest.json", target)
    shutil.copy2(source / "train.log.0", target / "train.log")
    shutil.copytree(source / "history", target / "history")
    if (source / "history_reevaluated").is_dir():
        shutil.copytree(source / "history_reevaluated", target / "history_reevaluated",
                        ignore=shutil.ignore_patterns(".lock", "*.tmp"))
    for split in splits:
        files = sorted((source / "runs" / split).glob("events.out.tfevents.*"))
        if not files or not all(file.stat().st_size for file in files):
            raise ValueError(f"Missing {split} events for {source.name}")
        writer = target / "tensorboard" / split
        writer.mkdir(parents=True)
        for file in files:
            shutil.copy2(file, writer / file.name)


def archive_run(source, target):
    archive_history(source, target, ("train", "valid"))
    for name in ("train-config.yaml", "hyperparameters.json", "particleflow_spec.yaml"):
        shutil.copy2(source / name, target / name)
    plots, = source.glob("plots_step_*")
    shutil.copytree(plots, target / plots.name)
    rank0, = (source / "benchmark").glob("*_rank0_*")
    (target / "benchmark").mkdir()
    for name in ("metadata.json", "summary.json"):
        shutil.copy2(rank0 / name, target / "benchmark" / name)


def write_checksums(target):
    files = sorted(path for path in target.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    (target / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(target)}\n" for path in files
    ))
    return len(files)


def archive_idea(source, target):
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as scratch:
        archive = Path(scratch) / "idea"
        runs = {}
        for modality in MODALITIES:
            run, = source.glob(f"idea_{modality}_seed*")
            archive_history(run, archive / modality, ("valid",))
            runs[modality] = {"campaign": source.name, "run_id": run.name}
        (archive / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
        count = write_checksums(archive)
        archive.rename(target)
    print(f"Archived {len(runs)} IDEA runs and hashed {count} input files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="results/experiments/key4hep_full_inputs_100k")
    parser.add_argument("--idea", action="store_true", help="Archive the IDEA runs in inputs/idea")
    args = parser.parse_args()
    target = STUDY / "inputs"
    if args.idea:
        archive_idea(args.source, target / "idea")
        return
    target.mkdir()
    provenance = {}
    for detector in DETECTORS:
        for modality in MODALITIES:
            source, = args.source.glob(f"{detector}_{modality}_seed*")
            key = f"{detector}_{modality}"
            archive_run(source, target / key)
            provenance[key] = {"campaign": args.source.name, "run_id": source.name,
                               "reevaluated": (source / "history_reevaluated").is_dir()}
    (target / "runs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Archived {len(provenance)} runs and hashed {write_checksums(target)} input files")


if __name__ == "__main__":
    main()
