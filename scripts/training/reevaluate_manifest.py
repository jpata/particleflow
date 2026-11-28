#!/usr/bin/env python3
"""Recompute held-out jet metrics for every checkpoint in a saved training run."""

import argparse
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist

from mlpf.conf import JET_CONFIG, MLPFConfig, dataset_for_sample
from mlpf.model.mlpf import MLPF
from mlpf.model.training import JET_VALIDATION_METRICS, make_task_loss_weighter, run_test, seed_everything
from mlpf.plotting.plot_utils import jet_response_metrics, load_eval_data


def reevaluate_worker(rank, world_size, config, checkpoints, history_dir, output_dir, scratch_dir):
    device = torch.device("cpu" if rank == "cpu" else f"cuda:{rank}")
    primary = rank in (0, "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group(
            "nccl", init_method=(scratch_dir / "rendezvous").as_uri(), rank=rank, world_size=world_size, device_id=device
        )
    seed_everything(config.seed)
    model = MLPF(config)
    model.task_loss_weighter = make_task_loss_weighter(config.task_loss_weights.model_dump())
    model = model.to(device).eval()
    if world_size > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    model_module = model.module if world_size > 1 else model
    dtype = getattr(torch, config.dtype)

    for step, checkpoint_path in checkpoints:
        started = perf_counter()
        if primary:
            print(f"Reevaluating step {step} from {checkpoint_path}", flush=True)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model_module.load_state_dict(checkpoint["model_state_dict"])
        del checkpoint

        prediction_dir = scratch_dir / "preds"
        if primary:
            for sample in config.enabled_test_datasets:
                (prediction_dir / sample).mkdir(parents=True)
            original_path = history_dir / f"step_{step}.json"
            history = json.loads(original_path.read_text()) if original_path.is_file() else {}
        if world_size > 1:
            dist.barrier()

        for sample in config.enabled_test_datasets:
            run_test(rank, world_size, config, str(scratch_dir), model, sample, "", dtype)
            if primary:
                sample_dir = prediction_dir / sample
                yvals, _, _ = load_eval_data(str(sample_dir / "*.parquet"), config.ntest)
                dataset = dataset_for_sample(sample, config.dataset)
                metrics = jet_response_metrics(yvals, "target", "pred", JET_CONFIG[dataset.value].match_rel_pt)
                prefix = f"step/{sample}/jet_ratio/jet_ratio_target_to_pred_pt"
                history.update({f"{prefix}/{key}": metrics[key] for key in JET_VALIDATION_METRICS})
                shutil.rmtree(sample_dir)

        if primary:
            history["checkpoint_reevaluation"] = {
                "checkpoint": checkpoint_path.name,
                "full_elements": config.full_elements,
                "dtype": config.dtype if device.type == "cuda" else "float32",
                "seconds": perf_counter() - started,
            }
            final_path = output_dir / f"step_{step}.json"
            temporary_path = final_path.with_suffix(".json.tmp")
            temporary_path.write_text(json.dumps(history))
            os.replace(temporary_path, final_path)
            print(f"Wrote {final_path}", flush=True)
        if world_size > 1:
            dist.barrier()
        if primary:
            prediction_dir.rmdir()

    if world_size > 1:
        dist.destroy_process_group()


def reevaluate_manifest(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    run = manifest_path.parent
    config = MLPFConfig.model_validate(manifest["resolved_config"])
    if not config.enabled_test_datasets:
        raise ValueError(f"No test datasets enabled for {run}")
    output_dir = run / "history_reevaluated"
    output_dir.mkdir(exist_ok=True)
    with (output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoints = []
        for path in (run / "checkpoints").glob("checkpoint-*.pth"):
            match = re.fullmatch(r"checkpoint-(\d+)\.pth", path.name)
            if match:
                checkpoints.append((int(match[1]), path))
        if not checkpoints:
            raise FileNotFoundError(f"No numbered checkpoints in {run}")
        pending = [(step, path) for step, path in sorted(checkpoints) if not (output_dir / f"step_{step}.json").is_file()]
        print(f"{run.name}: {len(pending)} of {len(checkpoints)} checkpoints to reevaluate", flush=True)
        if not pending:
            return
        if config.gpus > torch.cuda.device_count():
            raise RuntimeError(f"This run needs {config.gpus} visible GPUs, found {torch.cuda.device_count()}")
        with TemporaryDirectory(prefix="mlpf-reevaluate-") as scratch:
            args = (max(config.gpus, 1), config, pending, run / "history", output_dir, Path(scratch).resolve())
            if config.gpus > 1:
                torch.multiprocessing.spawn(reevaluate_worker, args=args, nprocs=config.gpus)
            else:
                reevaluate_worker(0 if config.gpus else "cpu", *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to the run's scenario-manifest.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    reevaluate_manifest(args.manifest.resolve())
