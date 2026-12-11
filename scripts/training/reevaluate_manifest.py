#!/usr/bin/env python3
"""Replay a saved training run for test jets or shared-truth particle and jet metrics."""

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
from mlpf.model.PFDataset import Collater, PFDataset, set_worker_sharing_strategy
from mlpf.model.mlpf import MLPF
from mlpf.model.training import (
    JET_VALIDATION_METRICS,
    _accumulate_validation_particle_metrics,
    _add_particle_diagnostics,
    _empty_particle_totals,
    _finalize_diagnostics,
    run_test,
    seed_everything,
)
from mlpf.model.utils import load_model_weights
from mlpf.model.validation_metrics import shared_truth_particle_collections
from mlpf.plotting.plot_utils import jet_response_metrics, load_eval_data


def evaluation_ranks(rank, world_size, num_events):
    """Partition the canonical selection without padding or dropping events."""
    return range(0 if rank == "cpu" else rank, num_events, world_size)


def shared_validation_loaders(config, rank, world_size):
    """Build the same saved per-sample prefix on each rank, then shard by index."""
    groups = (config.valid_dataset or {}).get(config.dataset.value, {})
    if not groups:
        raise ValueError("Shared-truth replay requires saved validation datasets")
    loaders, selection = [], []
    for group in groups.values():
        datasets = []
        for name, sample in group.samples.items():
            if not name.endswith("_full"):
                raise ValueError(f"No shared truth for validation sample {name}")
            configs = list(sample.splits)
            limit = config.nvalid
            if limit is not None:
                configs = configs[:limit]
                if not configs:
                    raise ValueError(f"No validation configurations selected for {name}")
                limit = max(1, limit // len(configs))
            for split_config in configs:
                source = PFDataset(
                    config.data_dir_for(name),
                    f"{name}/{split_config}:{sample.version}",
                    "valid",
                    num_samples=limit,
                    sort=config.sort_data,
                    pad_to_multiple=config.pad_to_multiple_elements,
                    feature_dim=config.input_dim,
                    max_open_readers=config.max_open_readers,
                    build_target_set=True,
                    full_elements=config.full_elements,
                    include_full_truth=True,
                    valid_test_split=config.valid_test_split,
                ).ds
                datasets.append(source)
                selection.append({"sample": name, "version": sample.version, "config": str(split_config), "split": "test", "events": len(source)})
        dataset = torch.utils.data.ConcatDataset(datasets)
        worker_kwargs = (
            {"prefetch_factor": config.prefetch_factor, "worker_init_fn": set_worker_sharing_strategy, "persistent_workers": True}
            if config.num_workers
            else {}
        )
        loaders.append(
            torch.utils.data.DataLoader(
                dataset,
                batch_size=group.batch_size * config.gpu_batch_multiplier,
                sampler=evaluation_ranks(rank, world_size, len(dataset)),
                collate_fn=Collater(
                    ["X", "ytarget", "ytarget_set", "ylabel", "ytarget_particles"],
                    ["genmet", "source_id", "input_type_id"],
                    include_sample_names=True,
                ),
                num_workers=config.num_workers,
                **worker_kwargs,
            )
        )
    return loaders, selection


@torch.no_grad()
def shared_validation_scores(model, config, loaders, selection, rank, world_size, device, dtype):
    sample_names = sorted({item["sample"] for item in selection})
    totals = _empty_particle_totals(sample_names, config)
    for loader in loaders:
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                predictions = model.predict_particles(batch.X, batch.mask, source_id=batch.source_id)
            _accumulate_validation_particle_metrics(
                totals,
                shared_truth_particle_collections(batch, predictions),
                list(range(batch.X.shape[0])),
                batch.sample_names,
                config.num_classes,
                detailed=config.validation_diagnostics_batches > 0,
            )
    accum = {}
    _add_particle_diagnostics(accum, totals, rank, namespace="metrics/shared_truth")
    scores = _finalize_diagnostics(accum, world_size)
    for sample in sample_names:
        expected = sum(item["events"] for item in selection if item["sample"] == sample)
        actual = scores[f"metrics/shared_truth/sample/{sample}/particle/event_samples"]
        if actual != expected:
            raise RuntimeError(f"{sample}: expected {expected} validation events, counted {actual}")
    return scores


def reevaluate_worker(rank, world_size, config, checkpoints, history_dir, output_dir, scratch_dir, shared_truth=False):
    device = torch.device("cpu" if rank == "cpu" else f"cuda:{rank}")
    primary = rank in (0, "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl", init_method=(scratch_dir / "rendezvous").as_uri(), rank=rank, world_size=world_size, device_id=device)
    seed_everything(config.seed)
    model = MLPF(config)
    model = model.to(device).eval()
    if world_size > 1 and not shared_truth:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    dtype = getattr(torch, config.dtype)
    if shared_truth:
        valid_loaders, valid_selection = shared_validation_loaders(config, rank, world_size)

    for step, checkpoint_path in checkpoints:
        started = perf_counter()
        if primary:
            print(f"Reevaluating step {step} from {checkpoint_path}", flush=True)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        load_model_weights(checkpoint, model, load_task_weights=False)
        del checkpoint
        if shared_truth:
            particle_scores = shared_validation_scores(model, config, valid_loaders, valid_selection, rank, world_size, device, dtype)

        prediction_dir = scratch_dir / "preds"
        if primary:
            for sample in config.enabled_test_datasets:
                (prediction_dir / sample).mkdir(parents=True)
            original_path = history_dir / f"step_{step}.json"
            if shared_truth:
                history = {"valid": particle_scores}
            else:
                history = json.loads(original_path.read_text()) if original_path.is_file() else {}
        if world_size > 1:
            dist.barrier()

        for sample in config.enabled_test_datasets:
            run_test(rank, world_size, config, str(scratch_dir), model, sample, "", dtype)
            if primary:
                sample_dir = prediction_dir / sample
                # Full-dataset test inference already applies the cap and does not pad ranks.
                yvals, _, _ = load_eval_data(str(sample_dir / "*.parquet"), None if shared_truth else config.ntest)
                dataset = dataset_for_sample(sample, config.dataset)
                reference = "shared_truth" if shared_truth else "target"
                metrics = jet_response_metrics(yvals, reference, "pred", JET_CONFIG[dataset.value].match_rel_pt)
                prefix = f"validation/shared_truth/sample/{sample}/jet" if shared_truth else f"step/{sample}/jet_ratio/jet_ratio_target_to_pred_pt"
                history.update({f"{prefix}/{key}": metrics[key] for key in JET_VALIDATION_METRICS})
                if shared_truth:
                    history[f"{prefix}/event_samples"] = len(yvals["jets_shared_truth_pt"])
                shutil.rmtree(sample_dir)

        if primary:
            history["checkpoint_reevaluation"] = {
                "checkpoint": checkpoint_path.name,
                "full_elements": config.full_elements,
                "dtype": config.dtype if device.type == "cuda" else "float32",
                "seconds": perf_counter() - started,
            }
            if shared_truth:
                history["checkpoint_reevaluation"].update(
                    validation_selection=valid_selection,
                    valid_test_split=config.valid_test_split,
                    test_selection={sample: config.test_dataset[sample].model_dump(mode="json") for sample in config.enabled_test_datasets},
                    ntest=config.ntest,
                    world_size=world_size,
                )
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


def selected_checkpoints(run, num_steps, step_interval=None):
    checkpoints = []
    for path in (run / "checkpoints").glob("checkpoint-*.pth"):
        match = re.fullmatch(r"checkpoint-(\d+)\.pth", path.name)
        if match and path.is_file():
            checkpoints.append((int(match[1]), path))
    if step_interval is not None:
        if step_interval <= 0:
            raise ValueError("Step interval must be positive")
        expected = set(range(step_interval, num_steps + 1, step_interval))
        checkpoints = [(step, path) for step, path in checkpoints if step in expected]
        if missing := expected - {step for step, _ in checkpoints}:
            raise FileNotFoundError(f"Missing requested checkpoints for {run}: {sorted(missing)}")
    if not checkpoints:
        raise FileNotFoundError(f"No requested numbered checkpoints in {run}")
    return sorted(checkpoints)


def reevaluate_manifest(manifest_path, step_interval=None, shared_truth=False, gpus=None):
    manifest = json.loads(manifest_path.read_text())
    run = manifest_path.parent
    config = MLPFConfig.from_saved(manifest["resolved_config"])
    if gpus is not None:
        if gpus < 0:
            raise ValueError("GPU count cannot be negative")
        config.gpus = gpus
    if not config.enabled_test_datasets:
        raise ValueError(f"No test datasets enabled for {run}")
    if shared_truth and not all(sample.endswith("_full") for sample in config.enabled_test_datasets):
        raise ValueError(f"Shared-truth replay requires full test datasets for {run}")
    checkpoints = selected_checkpoints(run, config.num_steps, step_interval)
    if shared_truth:
        suffix = f"_{step_interval // 1000}k" if step_interval and step_interval % 1000 == 0 else f"_{step_interval}" if step_interval else ""
        output_dir = run / f"history_shared_truth{suffix}"
    else:
        output_dir = run / "history_reevaluated"
    output_dir.mkdir(exist_ok=True)
    with (output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [(step, path) for step, path in checkpoints if not (output_dir / f"step_{step}.json").is_file()]
        print(f"{run.name}: {len(pending)} of {len(checkpoints)} checkpoints to reevaluate", flush=True)
        if not pending:
            return
        if config.gpus > torch.cuda.device_count():
            raise RuntimeError(f"This run needs {config.gpus} visible GPUs, found {torch.cuda.device_count()}")
        with TemporaryDirectory(prefix="mlpf-reevaluate-", dir="/tmp" if shared_truth else None) as scratch:
            args = (max(config.gpus, 1), config, pending, run / "history", output_dir, Path(scratch).resolve(), shared_truth)
            if config.gpus > 1:
                torch.multiprocessing.spawn(reevaluate_worker, args=args, nprocs=config.gpus)
            else:
                reevaluate_worker(0 if config.gpus else "cpu", *args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Path to the run's scenario-manifest.json")
    parser.add_argument("--step-interval", type=int, help="Require and score checkpoints at each multiple of this step")
    parser.add_argument("--shared-truth", action="store_true", help="Replay validation particles and test jets against the full truth table")
    parser.add_argument("--gpus", type=int, help="Override the GPU count for replay without changing per-GPU batch sizes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    reevaluate_manifest(args.manifest.resolve(), step_interval=args.step_interval, shared_truth=args.shared_truth, gpus=args.gpus)
