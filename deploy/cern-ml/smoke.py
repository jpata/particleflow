"""Stage published CLD TFDS datasets and run a bounded ParticleFlow smoke test."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from validation_report import write_json, write_kfp_metrics, write_report

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_REPO = "jpata/particleflow"
HF_REVISION = "b024304b5dd9e47e9d71d7e51ad77029e5002d8d"
DATA_SUBDIR = Path("tensorflow_datasets/cld")
DATASETS = ("cld_edm_ttbar_pf", "cld_edm_ww_fullhad_pf", "cld_edm_qq_pf")
TFDS_CONFIG = "1"
TFDS_VERSION = "3.4.0"


def publish_path(output, path):
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(str(path))
    print(path, flush=True)


def pack(output, root, members):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, mode="w") as archive:
        for member in members:
            archive.add(root / member, arcname=str(member))


def prepare(args):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download
    import tensorflow_datasets as tfds

    runs_root = args.runs_root.resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=runs_root))
    print(f"Preparing CLD datasets in {run_dir}", flush=True)
    downloaded = run_dir / "data"
    snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        revision=HF_REVISION,
        allow_patterns=[
            f"{DATA_SUBDIR}/{name}/{TFDS_CONFIG}/{TFDS_VERSION}/*" for name in DATASETS
        ],
        local_dir=downloaded,
        token=False,
        max_workers=4,
    )

    data_root = downloaded / DATA_SUBDIR
    counts = {}
    for name in DATASETS:
        dataset_dir = data_root / name / TFDS_CONFIG / TFDS_VERSION
        builder = tfds.builder_from_directory(str(dataset_dir))
        counts[name] = {}
        for split in ("train", "test"):
            events = builder.as_data_source(split=split)
            if not len(events) or not len(events[0]["X"]):
                raise ValueError(f"{name}/{split} did not yield a nonempty CLD event")
            counts[name][split] = len(events)

    manifest = run_dir / "dataset.json"
    write_json(
        manifest,
        {
            "hub_repo": HF_REPO,
            "hub_revision": HF_REVISION,
            "config": TFDS_CONFIG,
            "version": TFDS_VERSION,
            "data_root": str(data_root.relative_to(run_dir)),
            "split_counts": counts,
        },
    )
    print(json.dumps(counts), flush=True)
    if args.dataset_output:
        pack(
            args.dataset_output,
            run_dir,
            ("dataset.json", data_root.relative_to(run_dir)),
        )
    publish_path(args.manifest_output, manifest)


def train(args):
    if args.manifest:
        train_from_manifest(args, args.manifest.resolve())
        return
    with tempfile.TemporaryDirectory(prefix="cld-tfds-") as workdir:
        with tarfile.open(args.dataset_input) as archive:
            archive.extractall(workdir, filter="data")
        train_from_manifest(args, Path(workdir) / "dataset.json")


def train_from_manifest(args, manifest):
    import torch

    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.validation_interval < 1:
        raise ValueError("--validation-interval must be positive")
    if args.gpus and not torch.cuda.is_available():
        raise RuntimeError(
            "The training task requested a GPU, but PyTorch cannot see CUDA"
        )
    device = torch.cuda.get_device_name(0) if args.gpus else "cpu"
    print(f"Training device: {device} (PyTorch {torch.__version__})", flush=True)

    run_dir = manifest.parent
    dataset = json.loads(manifest.read_text())
    experiment = run_dir / "training"
    experiment.mkdir()
    # Keep the regular three-sample recipe. The repo's --pipeline flag forces partition 10.
    command = [
        sys.executable,
        "-m",
        "mlpf.pipeline",
        "--spec-file",
        str(REPO_ROOT / "particleflow_spec.yaml"),
        "--model-name",
        "pyg-cld-v1",
        "--production-name",
        "cld",
        "--data-dir",
        str(run_dir / dataset["data_root"]),
        "--experiment-dir",
        str(experiment),
        "train",
        "--data_config",
        dataset["config"],
        "--gpus",
        str(args.gpus),
        "--dtype",
        "float32",
        "--model.attention.attention_type",
        "math",
        "--model.attention.num_convs",
        "1",
        "--model.attention.num_heads",
        "2",
        "--model.attention.head_dim",
        "8",
        "--gpu_batch_multiplier",
        "1",
        "--num_workers",
        "0",
        "--ntrain",
        "10",
        "--nvalid",
        "10",
        "--ntest",
        "10",
        "--num_steps",
        str(args.steps),
        "--val_freq",
        str(args.validation_interval),
        "--checkpoint_freq",
        str(args.steps),
    ]
    subprocess.run(
        command, cwd=REPO_ROOT, env={**os.environ, "KERAS_BACKEND": "torch"}, check=True
    )

    finish_training(args, manifest, experiment, device, args.steps)


def finish_training(
    args,
    manifest,
    experiment,
    device,
    final_step,
    extra_members=(),
    checkpoint_output=None,
):
    import torch

    run_dir = manifest.parent
    history = experiment / "history" / f"step_{final_step}.json"
    metrics = json.loads(history.read_text())
    losses = {split: metrics[split]["Total"] for split in ("train", "valid")}
    if not all(math.isfinite(loss) for loss in losses.values()):
        raise ValueError(f"Nonfinite loss in {history}: {losses}")
    checkpoint = experiment / "checkpoints" / f"checkpoint-{final_step:02d}.pth"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["extra_state"]["step"] != final_step or not saved["model_state_dict"]:
        raise ValueError(f"Unexpected checkpoint contents in {checkpoint}")
    if checkpoint_output:
        checkpoint_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpoint, checkpoint_output)

    report = run_dir / "smoke-result.json"
    write_json(
        report,
        {
            "dataset_manifest": "dataset.json",
            "device": device,
            "torch_version": str(torch.__version__),
            "steps": final_step,
            "losses": losses,
            "checkpoint": str(checkpoint.relative_to(run_dir)),
            "training_config": "training/train-config.yaml",
        },
    )
    print(json.dumps(losses), flush=True)
    dashboard = run_dir / "validation.html"
    scalars = run_dir / "validation-metrics.json"
    latest = write_report(experiment / "history", dashboard, scalars)
    if args.validation_plots_output:
        args.validation_plots_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dashboard, args.validation_plots_output)
    if args.kfp_executor_input:
        write_kfp_metrics(args.kfp_executor_input, latest)
    if args.result_output:
        pack(
            args.result_output,
            run_dir,
            (
                "dataset.json",
                "smoke-result.json",
                "validation.html",
                "validation-metrics.json",
                "training",
                *extra_members,
            ),
        )
    publish_path(args.report_output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prep = subparsers.add_parser("prepare")
    prep.add_argument(
        "--runs-root", type=Path, default=Path(tempfile.gettempdir()) / "cld-tfds"
    )
    prep.add_argument(
        "--manifest-output",
        type=Path,
        help="Write the local manifest path to this file.",
    )
    prep.add_argument(
        "--dataset-output",
        type=Path,
        help="Pack the dataset and manifest into this tar archive.",
    )
    prep.set_defaults(run=prepare)

    training = subparsers.add_parser("train")
    source = training.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument(
        "--dataset-input",
        type=Path,
        help="Read the dataset and manifest from a tar archive.",
    )
    training.add_argument("--steps", type=int, default=2)
    training.add_argument("--validation-interval", type=int, default=1)
    training.add_argument("--gpus", type=int, choices=(0, 1), default=1)
    training.add_argument(
        "--report-output",
        type=Path,
        help="Write the local smoke report path to this file (use with --manifest).",
    )
    training.add_argument(
        "--result-output",
        type=Path,
        help="Pack the checkpoint, report and training outputs into this tar archive.",
    )
    training.add_argument(
        "--validation-plots-output",
        type=Path,
        help="Write the HTML plot artifact to this path.",
    )
    training.add_argument(
        "--kfp-executor-input",
        type=json.loads,
        help="Kubeflow executor input for publishing scalar metadata.",
    )
    training.set_defaults(run=train)

    args = parser.parse_args()
    if (
        args.command == "train"
        and args.dataset_input
        and (not args.result_output or args.report_output)
    ):
        training.error(
            "--dataset-input requires --result-output and cannot be used with --report-output"
        )
    args.run(args)


if __name__ == "__main__":
    main()
