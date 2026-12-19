"""
This script defines the training, validation, and testing workflow for the MLPF model.

The main entry point is `device_agnostic_run`, which handles CPU, single-GPU, and multi-GPU (DDP) training configurations.

The overall training flow is as follows:
1. `device_agnostic_run`: Sets up the environment and launches the `run` function for each process/GPU.
2. `run`: Initializes the process group, model, optimizer, data loaders, and learning rate scheduler. It then calls `train_all_steps` to begin the main training loop.
3. `train_all_steps`: The core training loop that iterates over training steps.
    - For each step, it calls `train_step` to perform a forward and backward pass.
    - Manages checkpointing, learning rate scheduling, and early stopping.
    - Periodically, it calls `_run_validation_cycle` to evaluate the model.
4. `_run_validation_cycle`:
    - Calls `evaluate` to compute validation loss.
    - Calls `run_test` to generate predictions on the test datasets.
    - Calls `make_plots` (from inference.py) to create performance plots.

Key Functions:
- `device_agnostic_run`: Entry point that manages device configuration (CPU/GPU/multi-GPU).
- `run`: Main function for a single process, responsible for setup and starting the training loop.
- `train_all_steps`: Orchestrates the entire training process over all steps.
- `train_step`: Executes a single training step (forward pass, loss calculation, backward pass, optimizer step).
- `evaluate`: Computes model performance and loss on the validation dataset.
- `model_step`: Performs a single forward pass through the model and computes the loss.
- `optimizer_step`: Executes the backward pass and updates model weights.
- `_log_and_checkpoint_step`: Handles logging and periodic checkpoint saving.
- `_run_validation_cycle`: Coordinates the validation, testing, and plotting process at regular intervals.
- `run_test`: Runs inference on a specified test dataset.
- `get_optimizer`: Utility to create an optimizer based on the configuration.
- `configure_model_trainable`: Utility to set specific model layers as trainable.
"""

import os
import random
import time
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import gc
from contextlib import nullcontext
from datetime import timedelta
import tqdm
import yaml
import json
import numpy as np
import sys
from packaging.version import Version

# comet needs to be imported before torch
from comet_ml import OfflineExperiment, Experiment  # noqa: F401, isort:skip

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter

from mlpf.optimizers import get_optimizer
from mlpf.logger import _logger, _configLogger, log_smi, log_memory
from mlpf.model.utils import (
    unpack_predictions,
    unpack_target,
    load_checkpoint,
    drop_zero_hit_feature_columns,
    load_model_weights,
    TASK_LOSS_WEIGHER_PREFIX,
    save_checkpoint,
    save_HPs,
    get_lr_schedule,
    count_parameters,
    load_lr_schedule,
    rank_device,
)
from mlpf.model.monitoring import (
    log_step_to_tensorboard,
    log_open_files_to_tensorboard,
    log_gpu_utilization_to_tensorboard,
    log_gradients_to_tensorboard,
    log_residuals_to_tensorboard,
    collect_process_memory_metrics,
    collect_cuda_memory_metrics,
    log_diagnostics_to_tensorboard,
)
from mlpf.model.inference import make_plots, run_predictions
from mlpf.model.plots import validation_plots
from mlpf.model.mlpf import MLPF, configure_model_trainable
from mlpf.model.PFDataset import (
    Collater,
    PFDataset,
    get_interleaved_dataloaders,
    set_worker_sharing_strategy,
)
from mlpf.model.losses import (
    FAMOTaskLossWeights,
    LOSS_TASKS,
    REGRESSION_FEATURES,
    event_loss,
    make_task_loss_weighter,
    mlpf_loss,
    particle_loss,
)
from mlpf.model.set_losses import SetMatcherWeights, famo_set_task_losses, hungarian_match, set_decoder_losses, set_mlpf_loss
from mlpf.model.reconstruction_diagnostics import compute_hit_grouping_metrics
from mlpf.model.validation_metrics import (
    compute_set_slot_metrics,
    compute_validation_particle_metrics,
    empty_validation_particle_metrics,
    shared_truth_particle_collections,
    validation_particle_collections,
)
from mlpf.utils import create_comet_experiment
from mlpf.conf import (
    INPUT_TYPE_IDS,
    INPUT_TYPE_LABELS,
    LRSchedule,
    MLPFConfig,
    OutputMode,
    SOURCE_LABELS,
    dataset_for_sample,
    dataset_input_type_id,
)
from mlpf.jet_utils import get_jet_config

from mlpf.model.benchmarking import active_benchmark, benchmark_phase, record_benchmark, record_phase
from mlpf.model.accumulation import effective_batch_loss_scales, validate_accumulation_model

# Instrument actual checkpoint writes, including Ray checkpoints.
save_checkpoint = record_phase("checkpoint_save", artifact=True)(save_checkpoint)

UNIT_REGRESSION_WEIGHTS = {feature: 1.0 for feature in REGRESSION_FEATURES}
UNWEIGHTED_TOTAL = "Total_unweighted"
JET_VALIDATION_METRICS = (
    "med",
    "iqr",
    "num_reference_jets",
    "num_candidate_jets",
    "num_angular_matches",
    "num_response_qualified_matches",
    "response_rel_pt_cut",
    "angular_recall",
    "angular_precision",
    "angular_f1",
    "angular_fake_rate",
    "response_qualified_recall",
    "response_qualified_precision",
    "response_qualified_f1",
    "match_frac",
)


def seed_everything(seed):
    """Seed Python, NumPy, and PyTorch RNGs for the current process."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _domain_label(source_id, input_type_id):
    source = SOURCE_LABELS.get(int(source_id), f"source{int(source_id)}")
    input_type = INPUT_TYPE_LABELS.get(int(input_type_id), f"input{int(input_type_id)}")
    return f"{source}_{input_type}"


def _event_domain_labels(batch):
    if batch.source_id is None or batch.input_type_id is None:
        return None
    source_ids = batch.source_id.detach().to("cpu").long().view(-1)
    input_type_ids = batch.input_type_id.detach().to("cpu").long().view(-1)
    return [_domain_label(source_id.item(), input_type_id.item()) for source_id, input_type_id in zip(source_ids, input_type_ids)]


def _log_batch_composition(batch, tensorboard_writer, step, prefix):
    if tensorboard_writer is None:
        return

    valid_counts = batch.mask.sum(dim=1).detach().to("cpu")
    tensorboard_writer.add_scalar(f"{prefix}/valid_elements_mean", valid_counts.float().mean().item(), step)
    tensorboard_writer.add_scalar(f"{prefix}/valid_elements_max", valid_counts.max().item(), step)

    target_values = batch.ytarget_set if batch.target_mask is not None else batch.ytarget
    target_valid = batch.target_mask if batch.target_mask is not None else batch.mask
    if target_values is not None:
        target_counts = ((target_values[..., 0] != 0) & target_valid).sum(dim=1).detach().to("cpu")
        tensorboard_writer.add_scalar(f"{prefix}/target_particles_mean", target_counts.float().mean().item(), step)
        tensorboard_writer.add_scalar(f"{prefix}/target_particles_max", target_counts.max().item(), step)

    domain_labels = _event_domain_labels(batch)
    if domain_labels is not None:
        for label in sorted(set(domain_labels)):
            tensorboard_writer.add_scalar(f"{prefix}/events/{label}", domain_labels.count(label), step)

    elemtypes = batch.X[..., 0][batch.mask].detach().to("cpu").long()
    for elemtype in torch.unique(elemtypes).tolist():
        tensorboard_writer.add_scalar(
            f"{prefix}/elements/elemtype_{int(elemtype)}",
            (elemtypes == elemtype).sum().item(),
            step,
        )


def _add_accumulator(accum, key, value, count=1.0):
    if count < 0:
        return
    if key not in accum:
        accum[key] = [
            torch.zeros((), device=value.device, dtype=torch.float32),
            torch.zeros((), device=value.device, dtype=torch.float32),
        ]
    accum[key][0] += value.detach().to(torch.float32)
    accum[key][1] += torch.as_tensor(float(count), device=value.device, dtype=torch.float32)


def _accumulate_domain_losses_and_stats(batch, ytarget, ypred, regression_weights, accum, *, binary_focal_gamma=None):
    domain_labels = _event_domain_labels(batch)
    if domain_labels is None:
        return

    valid_base = batch.mask.bool()
    for label in sorted(set(domain_labels)):
        event_mask = torch.tensor(
            [event_label == label for event_label in domain_labels],
            device=batch.X.device,
            dtype=torch.bool,
        )
        valid = valid_base & event_mask.unsqueeze(-1)
        if not valid.any():
            continue

        particle_targets = {
            "cls_id": ytarget["cls_id"][valid],
            **{feature: ytarget[feature][valid] for feature in REGRESSION_FEATURES},
        }
        particle_predictions = {
            "cls_binary": ypred["cls_binary"][valid],
            "cls_id_onehot": ypred["cls_id_onehot"][valid],
            **{feature: ypred[feature][valid] for feature in REGRESSION_FEATURES},
        }
        losses = particle_loss(
            particle_targets,
            particle_predictions,
            batch.X[..., 1][valid],
            regression_weights,
            binary_focal_gamma=binary_focal_gamma,
        )
        for loss_name, loss_value in losses.items():
            _add_accumulator(accum, f"diagnostic/loss/{label}/{loss_name}", loss_value)

        is_particle = particle_targets["cls_id"] != 0
        _add_accumulator(
            accum,
            f"diagnostic/composition/{label}/events",
            torch.as_tensor(float(event_mask.sum()), device=batch.X.device),
        )
        _add_accumulator(
            accum,
            f"diagnostic/composition/{label}/valid_elements",
            torch.as_tensor(float(valid.sum()), device=batch.X.device),
        )
        _add_accumulator(
            accum,
            f"diagnostic/composition/{label}/target_particles",
            torch.as_tensor(float(is_particle.sum()), device=batch.X.device),
        )
        if not is_particle.any():
            continue

        for feature in ("pt", "energy"):
            target = particle_targets[feature][is_particle].to(torch.float32)
            prediction = torch.nan_to_num(particle_predictions[feature][is_particle].to(torch.float32))
            residual = prediction - target
            count = float(target.numel())
            _add_accumulator(
                accum,
                f"diagnostic/regression/{label}/{feature}_target_mean",
                target.sum(),
                count=count,
            )
            _add_accumulator(
                accum,
                f"diagnostic/regression/{label}/{feature}_pred_mean",
                prediction.sum(),
                count=count,
            )
            _add_accumulator(
                accum,
                f"diagnostic/regression/{label}/{feature}_residual_mean",
                residual.sum(),
                count=count,
            )
            _add_accumulator(
                accum,
                f"diagnostic/regression/{label}/{feature}_residual_abs_mean",
                residual.abs().sum(),
                count=count,
            )
            _add_accumulator(
                accum,
                f"diagnostic/regression/{label}/{feature}_residual_rms",
                (residual**2).sum(),
                count=count,
            )


def _finalize_diagnostics(accum, world_size):
    finalized = {}
    if not accum:
        return finalized
    # Reduce all additive sums/counts together rather than issuing two
    # collectives for each of the detailed reconstruction metrics.
    keys = sorted(accum)
    packed = torch.stack([torch.stack(accum[key]) for key in keys])
    if world_size > 1:
        torch.distributed.all_reduce(packed)
    for key, (value_sum, count_sum) in zip(keys, packed.cpu()):
        if key.endswith("samples"):
            finalized[key] = value_sum.item()
            continue
        if count_sum.item() <= 0:
            continue
        value = value_sum / count_sum
        if key.endswith("_residual_rms"):
            value = torch.sqrt(torch.clamp(value, min=0.0))
        finalized[key] = value.item()
    return finalized


def _add_unweighted_total(losses):
    """Log-only plain sum of the rank-averaged raw task losses.

    Unlike "Total", this excludes regularizers and auxiliary losses and is
    comparable across task-weighting methods.
    """
    losses[UNWEIGHTED_TOTAL] = sum(losses[task] for task in LOSS_TASKS)


class _GroupLossMeans:
    """Per-dataset-group means of loss dicts: {group: {loss: mean}}, in the order of names, for the groups that added any."""

    def __init__(self, names):
        self.names = list(names)
        self.reset()

    def reset(self):
        self.sums = {group: {} for group in self.names}
        self.counts = dict.fromkeys(self.names, 0)

    def add(self, group, losses):
        """Adds the losses of one batch or step of group; skipped for None."""
        if group is None:
            return
        self.counts[group] += 1
        for name, value in losses.items():
            self.sums[group][name] = self.sums[group].get(name, 0.0) + value

    def means(self):
        return {group: {name: value / self.counts[group] for name, value in self.sums[group].items()} for group in self.names if self.counts[group]}

    def reduce(self, loss_names, rank, world_size):
        """Sums over the ranks, as floats. One fixed-shape all_reduce, so the ranks cannot disagree on the keys even if a
        group had no batch on some rank."""
        device = rank_device(rank)
        # one row per group: its summed losses, then its count
        packed = torch.zeros((len(self.names), len(loss_names) + 1), device=device, dtype=torch.float32)
        for igroup, group in enumerate(self.names):
            for iloss, name in enumerate(loss_names):
                packed[igroup, iloss] = self.sums[group].get(name, 0.0)
            packed[igroup, -1] = self.counts[group]
        if world_size > 1:
            torch.distributed.all_reduce(packed)
        for group, (*sums, count) in zip(self.names, packed.tolist()):
            self.sums[group], self.counts[group] = dict(zip(loss_names, sums)), int(count)


def _last_group(loader):
    """The group of the batch the loader yielded last; None unless it mixes several named groups."""
    names = getattr(loader, "names", [])
    return names[loader.last_loader_index] if len(names) > 1 else None


def _validation_group_losses(group_losses, loss_names, rank, world_size):
    """{"group/<group>/<loss>": batch average over all ranks}, with each group's unweighted total; only with several groups."""
    if len(group_losses.names) < 2:
        return {}
    group_losses.reduce(loss_names, rank, world_size)
    out = {}
    for group, losses in group_losses.means().items():
        _add_unweighted_total(losses)
        out.update({f"group/{group}/{name}": value for name, value in losses.items()})
    return out


def _get_task_loss_weighter(model):
    model_module = model.module if hasattr(model, "module") else model
    return getattr(model_module, "task_loss_weighter", None)


def _set_decoder_task_loss_kwargs(model_module, raw_predictions):
    config = model_module.config.set_decoder
    return {
        "matcher_weights": SetMatcherWeights(**config.matcher.model_dump()),
        "no_object_weight": config.no_object_weight,
        "auxiliary_predictions": (
            [unpack_predictions(prediction) for prediction in raw_predictions.auxiliary_predictions] if config.auxiliary_loss_weight > 0 else None
        ),
        "auxiliary_loss_weight": config.auxiliary_loss_weight,
        "momentum_loss": config.momentum_loss,
        "momentum_huber_delta": config.momentum_huber_delta,
    }


def _set_loss_kwargs(model_module, raw_predictions):
    config = model_module.config.set_decoder
    return {
        **_set_decoder_task_loss_kwargs(model_module, raw_predictions),
        "cardinality_loss_weight": config.cardinality_loss_weight,
        "hit_grouping": raw_predictions.hit_grouping,
        "hit_grouping_loss_weight": config.hit_grouping_loss_weight,
        "hit_grouping_chunk_size": config.hit_grouping_chunk_size,
        "hit_grouping_checkpointing": config.hit_grouping_checkpointing,
        "hit_grouping_background_weight": config.hit_grouping_background_weight,
        "hit_grouping_detector_balanced": config.hit_grouping_detector_balanced,
        "hit_grouping_tracker_particle_balanced": config.hit_grouping_tracker_particle_balanced,
        "hit_grouping_origins": config.hit_grouping_origins,
        "hit_grouping_excluded_as": config.hit_grouping_excluded_as,
        "tracker_overlap_loss_weight": config.tracker_overlap_loss_weight,
        "tracker_geometry_loss_weight": config.tracker_geometry_loss_weight,
        "tracker_curvature_loss_weight": config.tracker_curvature_loss_weight,
        "tracker_loss_max_hits": config.tracker_loss_max_hits,
        "tracker_group_magnetic_field": config.tracker_group_magnetic_field,
        "event_consistency_loss_weight": config.event_consistency_loss_weight,
    }


def _format_task_diagnostic(task_diagnostic):
    if not task_diagnostic:
        return ""
    return " | ".join(f"{name}: {value:.4f}" for name, value in sorted(task_diagnostic.items()))


def _log_validation_results_to_tensorboard(tensorboard_writer, validation_results, step, *, view_truth=False):
    for name, value in validation_results.items():
        if name.startswith("metrics/"):
            tag = f"validation/{name.removeprefix('metrics/')}"
        else:
            tag = f"step/loss_{name}"
        tensorboard_writer.add_scalar(tag, value, step)
        if view_truth and name.startswith(("metrics/particle/", "metrics/sample/", "metrics/set_slot/", "metrics/hit_grouping/")):
            tensorboard_writer.add_scalar(f"validation/view_truth/{name.removeprefix('metrics/')}", value, step)
        if view_truth and name in ("Total", UNWEIGHTED_TOTAL, *LOSS_TASKS):
            tensorboard_writer.add_scalar(f"validation/view_truth/loss/{name}", value, step)


def _configured_sample_names(config, split):
    dataset_config = getattr(config, f"{split}_dataset", None)
    groups = dataset_config.get(config.dataset.value, {}) if dataset_config else {}
    return sorted({sample for group in groups.values() for sample in group.samples})


def _split_group_losses(losses):
    """Splits off the "group/<group>/<loss>" entries: (the other entries, {group: {loss: value}})."""
    other, group_losses = {}, {}
    for name, value in losses.items():
        if name.startswith("group/"):
            _, group, loss_name = name.split("/", 2)
            group_losses.setdefault(group, {})[loss_name] = value
        else:
            other[name] = value
    return other, group_losses


def _log_group_losses_to_tensorboard(tensorboard_writer, group_losses, step):
    """Per-dataset-group losses {group: {loss: value}} as group/<group>/loss_<loss>, the same tag in the train and valid
    runs so that they overlay."""
    for group, losses in group_losses.items():
        for name, value in losses.items():
            tensorboard_writer.add_scalar(f"group/{group}/loss_{name}", value, step)


def _comet_group_metrics(group_losses, split):
    """Per-dataset-group losses {group: {loss: value}} as Comet metrics <group>/<split>_loss_<loss>, one panel group per
    dataset group."""
    return {f"{group}/{split}_loss_{name}": value for group, losses in group_losses.items() for name, value in losses.items()}


def _format_group_losses(group_losses):
    return " | ".join(f"{group}: {losses[UNWEIGHTED_TOTAL]:.4f}" for group, losses in group_losses.items())


def _log_validation_probe_results(values, step):
    for name, value in sorted(values.items()):
        if name.startswith("metrics/linear_probe/"):
            _logger.info("VALIDATION_PROBE | Step=%s | %s=%.6g", step, name.removeprefix("metrics/"), value)


def _format_compact_diagnostic(values, keys):
    if not values:
        return ""
    parts = []
    for key in keys:
        value = values.get(key)
        if value is None and key.startswith(("max_", "mean_", "min_")):
            value = values.get(key.split("_", 1)[1])
        if value is not None:
            parts.append(f"{key}: {value:.4f}")
    return " | ".join(parts)


def _format_compact_memory(values):
    if not values:
        return ""
    parts = []
    for key in ["rss_MB", "uss_MB", "child_rss_MB", "allocated_MB", "reserved_MB", "inactive_split_MB"]:
        value = values.get(key)
        if value is not None:
            parts.append(f"{key}: {value:.1f}")
    return " | ".join(parts)


def _sync_cuda(device_type):
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _record_phase_time(timings, phase, start_time, device_type):
    _sync_cuda(device_type)
    end_time = time.perf_counter()
    timings[phase] = end_time - start_time
    return end_time


def _record_phase_time_if_enabled(timings, phase, start_time, device_type, enabled):
    if enabled:
        return _record_phase_time(timings, phase, start_time, device_type)
    return time.perf_counter()


def _collect_step_memory(rank, prefix, diagnostics):
    if diagnostics is None:
        return
    cpu_metrics = collect_process_memory_metrics()
    diagnostics["memory_cpu"].update({f"{prefix}_{key}": value for key, value in cpu_metrics.items()})

    device = rank_device(rank) if isinstance(rank, int) else None
    cuda_metrics = collect_cuda_memory_metrics(device)
    diagnostics["memory_cuda"].update({f"{prefix}_{key}": value for key, value in cuda_metrics.items()})


def _summarize_distributed_diagnostics(local_diagnostics, rank, world_size):
    summarized = {}
    for group, values in local_diagnostics.items():
        if not isinstance(values, dict):
            continue
        summarized[group] = dict(values)
        if world_size <= 1:
            continue
        numeric_keys = {key for key, value in values.items() if isinstance(value, (int, float))}
        if not numeric_keys:
            continue
        # Diagnostics may contain rank-dependent keys (e.g. tensorboard_logging
        # is only recorded on the rank holding the tensorboard writer). Gather
        # the union of numeric keys across ranks so that every rank builds a
        # same-sized tensor for the all-reduce; missing values are counted as 0.
        gathered_key_sets = [set() for _ in range(world_size)]
        torch.distributed.all_gather_object(gathered_key_sets, numeric_keys)
        all_keys = sorted(set().union(*gathered_key_sets))
        local_values = torch.tensor(
            [values.get(key, 0.0) for key in all_keys],
            device=rank_device(rank),
            dtype=torch.float64,
        )
        sum_values = local_values.clone()
        max_values = local_values.clone()
        min_values = local_values.clone()
        torch.distributed.all_reduce(sum_values, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(max_values, op=torch.distributed.ReduceOp.MAX)
        torch.distributed.all_reduce(min_values, op=torch.distributed.ReduceOp.MIN)
        mean_values = sum_values / world_size
        for idx, key in enumerate(all_keys):
            summarized[group][f"mean_{key}"] = mean_values[idx].item()
            summarized[group][f"max_{key}"] = max_values[idx].item()
            summarized[group][f"min_{key}"] = min_values[idx].item()
    return summarized


def _current_step_memory_summary(diagnostics):
    cpu = diagnostics.get("memory_cpu", {})
    cuda = diagnostics.get("memory_cuda", {})
    return {
        "rss_MB": cpu.get("max_train_step_end_rss_MB", cpu.get("train_step_end_rss_MB")),
        "uss_MB": cpu.get("max_train_step_end_uss_MB", cpu.get("train_step_end_uss_MB")),
        "child_rss_MB": cpu.get("max_train_step_end_child_rss_MB", cpu.get("train_step_end_child_rss_MB")),
        "allocated_MB": cuda.get("max_train_step_end_allocated_MB", cuda.get("train_step_end_allocated_MB")),
        "reserved_MB": cuda.get("max_train_step_end_reserved_MB", cuda.get("train_step_end_reserved_MB")),
        "inactive_split_MB": cuda.get("max_train_step_end_inactive_split_MB", cuda.get("train_step_end_inactive_split_MB")),
    }


def model_step(batch, model, loss_fn, regression_weights, *, loss_scales=None):
    _logger.debug(f"model_step X={batch.X.shape}")
    ypred_raw = model(batch.X, batch.mask, source_id=batch.source_id)
    ypred = unpack_predictions(ypred_raw)
    model_module = model.module if hasattr(model, "module") else model
    normalization = {} if loss_scales is None else {"loss_scales": loss_scales}
    if model_module.output_mode == OutputMode.SET:
        ytarget = unpack_target(batch.ytarget_set, model_module)
        loss_opt, losses_detached, task_loss_diagnostics = set_mlpf_loss(
            ytarget,
            ypred,
            batch,
            regression_weights,
            _get_task_loss_weighter(model),
            **_set_loss_kwargs(model_module, ypred_raw),
            **normalization,
        )
    else:
        ytarget = unpack_target(batch.ytarget, model_module)
        loss_opt, losses_detached, task_loss_diagnostics = loss_fn(
            ytarget,
            ypred,
            batch,
            regression_weights,
            _get_task_loss_weighter(model),
            binary_focal_gamma=model_module.config.binary_classification_focal_gamma,
            **normalization,
        )
    return loss_opt, losses_detached, task_loss_diagnostics, ypred_raw, ypred, ytarget


def optimizer_step(model, loss_opt, optimizer, lr_schedule, scaler):
    # Clear gradients
    for param in model.parameters():
        param.grad = None

    # Backward pass and optimization
    _logger.debug(f"optimizer_step scale={scaler.get_scale():.2E}")
    scaler.scale(loss_opt).backward()
    scaler.step(optimizer)
    scaler.update()
    if lr_schedule:
        # ReduceLROnPlateau scheduler should only be updated after each validation step
        if not isinstance(lr_schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
            lr_schedule.step()


def _famo_rng_state(model, device):
    if not isinstance(_get_task_loss_weighter(model), FAMOTaskLossWeights):
        return None
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None


@torch.no_grad()
def _famo_post_step(model, batch, target, rng_state, dtype):
    """Remeasure the same supervised objective after the optimizer update."""
    device = batch.X.device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        cpu_rng, cuda_rng = rng_state
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            raw = model(batch.X, batch.mask, source_id=batch.source_id)
            predictions = unpack_predictions(raw)
            if model.output_mode == OutputMode.SET:
                final, auxiliary, _ = set_decoder_losses(
                    target,
                    predictions,
                    batch.target_mask,
                    UNIT_REGRESSION_WEIGHTS,
                    **_set_decoder_task_loss_kwargs(model, raw),
                )
                losses = famo_set_task_losses(final, auxiliary)
            else:
                losses = event_loss(
                    target,
                    predictions,
                    batch,
                    UNIT_REGRESSION_WEIGHTS,
                    binary_focal_gamma=model.config.binary_classification_focal_gamma,
                )
    model.task_loss_weighter.update(losses)


def train_step(
    rank: int | str,
    world_size: int,
    model: MLPF,
    optimizer,
    batch,
    lr_schedule,
    step: int,
    regression_weights,
    tensorboard_writer=None,
    tensorboard_step_freq=100,
    checkpoint_dir="",
    device_type="cuda",
    dtype=torch.float32,
    scaler=None,
    loader_stats=None,
):
    """Run one training step

    Args:
        rank: Device rank (GPU id or 'cpu')
        world_size: Number of devices being used
        model: The neural network model
        optimizer: The optimizer
        batch: Training batch
        lr_schedule: Learning rate scheduler
        step: Current step number
        tensorboard_writer: TensorBoard writer object
        tensorboard_step_freq: How often to log to TensorBoard
        checkpoint_dir: Directory to save checkpoints
        device_type: 'cuda' or 'cpu'
        dtype: Torch dtype for computations

    Returns:
        dict: Dictionary of step losses
    """
    log_this_step = step % tensorboard_step_freq == 0
    diagnostics = (
        {
            "time": {},
            "memory_cpu": {},
            "memory_cuda": {},
            "batch": {},
            "gc": {},
        }
        if log_this_step
        else {}
    )
    phase_start = time.perf_counter()
    if world_size > 1:
        dist.barrier()
    phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "pre_step_barrier", phase_start, device_type, log_this_step)

    model.train()
    step_loss = {}

    if log_this_step:
        _collect_step_memory(rank, "train_step_start", diagnostics)
        diagnostics["gc"].update({f"start_gen{idx}": float(value) for idx, value in enumerate(gc.get_count())})
        diagnostics["batch"]["num_batch"] = float(batch.X.shape[0])
        diagnostics["batch"]["padded_elements"] = float(batch.X.shape[1])
        diagnostics["batch"]["num_elems"] = float(batch.mask.sum().detach().cpu().item())
        diagnostics["batch"]["valid_elements_mean"] = diagnostics["batch"]["num_elems"] / max(diagnostics["batch"]["num_batch"], 1.0)
        diagnostics["batch"]["valid_elements_max"] = float(batch.mask.sum(dim=1).detach().max().cpu().item())

    phase_start = time.perf_counter()
    batch = batch.to(rank_device(rank), non_blocking=True)
    phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "batch_to_device", phase_start, device_type, log_this_step)
    if log_this_step:
        _collect_step_memory(rank, "after_batch_to_device", diagnostics)

    rng_state = _famo_rng_state(model, batch.X.device)
    phase_start = time.perf_counter()
    with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
        _logger.debug(f"model_step X={batch.X.shape}")
        ypred_raw = model(batch.X, batch.mask, source_id=batch.source_id)
    phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "forward", phase_start, device_type, log_this_step)
    if log_this_step:
        _collect_step_memory(rank, "after_forward", diagnostics)

    phase_start = time.perf_counter()
    with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
        ypred = unpack_predictions(ypred_raw)
        model_module = model.module if hasattr(model, "module") else model
        if model_module.output_mode == OutputMode.SET:
            ytarget = unpack_target(batch.ytarget_set, model_module)
            loss_opt, loss, task_loss_diagnostics = set_mlpf_loss(
                ytarget,
                ypred,
                batch,
                regression_weights,
                _get_task_loss_weighter(model),
                **_set_loss_kwargs(model_module, ypred_raw),
            )
        else:
            ytarget = unpack_target(batch.ytarget, model_module)
            loss_opt, loss, task_loss_diagnostics = mlpf_loss(
                ytarget,
                ypred,
                batch,
                regression_weights,
                _get_task_loss_weighter(model),
                binary_focal_gamma=model_module.config.binary_classification_focal_gamma,
            )
    phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "loss", phase_start, device_type, log_this_step)
    if log_this_step:
        _collect_step_memory(rank, "after_loss", diagnostics)

    phase_start = time.perf_counter()
    for param in model.parameters():
        param.grad = None
    phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "zero_grad", phase_start, device_type, log_this_step)

    _logger.debug(f"optimizer_step scale={scaler.get_scale():.2E}")
    scaler.scale(loss_opt).backward()
    phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "backward", phase_start, device_type, log_this_step)
    if log_this_step:
        _collect_step_memory(rank, "after_backward", diagnostics)

    scale_before = scaler.get_scale() if rng_state is not None else None
    scaler.step(optimizer)
    scaler.update()
    phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "optimizer_step", phase_start, device_type, log_this_step)

    if scale_before is not None and scaler.get_scale() >= scale_before:
        del ypred_raw, ypred, loss_opt
        _famo_post_step(model_module, batch, ytarget, rng_state, dtype)
        phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "famo_post_step", phase_start, device_type, log_this_step)

    if lr_schedule:
        if not isinstance(lr_schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
            lr_schedule.step()
    phase_start = _record_phase_time_if_enabled(diagnostics.get("time", {}), "scheduler_step", phase_start, device_type, log_this_step)
    if log_this_step:
        _collect_step_memory(rank, "after_optimizer", diagnostics)

    # Accumulate losses
    for loss_name in loss:
        if loss_name not in step_loss:
            step_loss[loss_name] = 0.0
        step_loss[loss_name] += loss[loss_name]

    # Log step metrics
    if tensorboard_writer is not None and log_this_step:
        phase_start = time.perf_counter()
        log_open_files_to_tensorboard(tensorboard_writer, step)
        log_gpu_utilization_to_tensorboard(tensorboard_writer, step)
        log_step_to_tensorboard(batch, loss["Total"], lr_schedule, tensorboard_writer, step)
        if loader_stats:
            log_diagnostics_to_tensorboard(tensorboard_writer, loader_stats, step, prefix="data")
        _log_batch_composition(batch, tensorboard_writer, step, "diagnostic/train_batch")
        log_gradients_to_tensorboard(model, tensorboard_writer, step)
        log_residuals_to_tensorboard(model, tensorboard_writer, step)
        phase_start = _record_phase_time(diagnostics["time"], "tensorboard_logging", phase_start, device_type)
        phase_start = time.perf_counter()
        tensorboard_writer.flush()
        _record_phase_time(diagnostics["time"], "tensorboard_flush", phase_start, device_type)

    # Average losses across steps
    num_steps = torch.tensor(1.0, device=rank_device(rank), dtype=torch.float32)
    if world_size > 1:
        phase_start = time.perf_counter()
        torch.distributed.all_reduce(num_steps)
        _record_phase_time_if_enabled(diagnostics.get("time", {}), "num_steps_all_reduce", phase_start, device_type, log_this_step)

    for loss_name in step_loss:
        _logger.debug(f"train_step {loss_name}={step_loss[loss_name]}")
        if world_size > 1:
            phase_start = time.perf_counter()
            torch.distributed.all_reduce(step_loss[loss_name])
            if log_this_step:
                diagnostics["time"][f"loss_{loss_name}_all_reduce"] = time.perf_counter() - phase_start
        step_loss[loss_name] = step_loss[loss_name].cpu().item() / num_steps.cpu().item()
    _add_unweighted_total(step_loss)

    if log_this_step:
        _collect_step_memory(rank, "train_step_end", diagnostics)
        diagnostics["gc"].update({f"end_gen{idx}": float(value) for idx, value in enumerate(gc.get_count())})

    if world_size > 1:
        phase_start = time.perf_counter()
        dist.barrier()
        _record_phase_time_if_enabled(diagnostics.get("time", {}), "post_step_barrier", phase_start, device_type, log_this_step)
    _logger.debug(f"train_step reduced {step_loss}")

    if log_this_step:
        diagnostics = _summarize_distributed_diagnostics(diagnostics, rank, world_size)
    if log_this_step and ((rank == 0) or (rank == "cpu")):
        log_diagnostics_to_tensorboard(tensorboard_writer, diagnostics, step, prefix="diagnostic/train_step")

    return step_loss, task_loss_diagnostics, diagnostics


def train_accumulated_step(rank, world_size, model, optimizer, batches, lr_schedule, device_type, dtype, scaler):
    """Run a globally normalized optimizer update with one live GPU microbatch."""
    from contextlib import nullcontext

    model.train()
    module = model.module if hasattr(model, "module") else model
    if isinstance(_get_task_loss_weighter(model), FAMOTaskLossWeights):
        raise ValueError("FAMO does not support effective-batch accumulation")
    device = rank_device(rank)
    scales = effective_batch_loss_scales(batches, module, device, world_size)
    optimizer.zero_grad(set_to_none=True)
    totals = {}
    for index, (host_batch, loss_scales) in enumerate(zip(batches, scales, strict=True)):
        batch = host_batch.to(device, non_blocking=True)
        sync = model.no_sync() if world_size > 1 and index + 1 != len(batches) else nullcontext()
        # The forward, not just backward, must be inside no_sync().
        with sync:
            with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
                loss, terms = model_step(batch, model, mlpf_loss, UNIT_REGRESSION_WEIGHTS, loss_scales=loss_scales)[:2]
            scaler.scale(loss).backward()
        for name, value in terms.items():
            totals[name] = totals.get(name, 0.0) + value
        # In particular, model predictions can retain large per-hit outputs.
        del batch, loss, terms

    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    # An FP16 overflow can skip the optimizer update.
    if scaler.get_scale() >= scale_before and lr_schedule and not isinstance(lr_schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
        lr_schedule.step()

    reduced = torch.stack(list(totals.values()))
    if world_size > 1:
        dist.all_reduce(reduced)
        reduced /= world_size
    losses = dict(zip(totals, reduced.tolist()))
    _add_unweighted_total(losses)
    return losses, None, {"batch": {"events_per_gpu": sum(batch.X.shape[0] for batch in batches), "microbatches": len(batches)}}


def compute_particle_quality_metrics(batch, ypred_particles, ytarget):
    sum_pt_true_list = []
    sum_pt_pred_list = []
    sum_e_true_list = []
    sum_e_pred_list = []
    n_true_list = []
    n_pred_list = []

    for ev_idx in range(batch.X.shape[0]):
        mask_ev = batch.mask[ev_idx].bool()
        if not mask_ev.any():
            continue

        # True particles in this event (cls_id > 0)
        cls_id_true = ytarget["cls_id"][ev_idx][mask_ev]
        is_true_part = cls_id_true > 0
        if is_true_part.any():
            pt_true = (torch.exp(ytarget["pt"][ev_idx][mask_ev]) * batch.X[ev_idx, mask_ev, 1])[is_true_part]
            e_true = (torch.exp(ytarget["energy"][ev_idx][mask_ev]) * batch.X[ev_idx, mask_ev, 5])[is_true_part]
            sum_pt_true = pt_true.sum().item()
            sum_e_true = e_true.sum().item()
            n_true = is_true_part.sum().item()
        else:
            sum_pt_true = 0.0
            sum_e_true = 0.0
            n_true = 0

        # Predicted particles in this event (cls_id > 0)
        cls_id_pred = ypred_particles["cls_id"][ev_idx][mask_ev]
        is_pred_part = cls_id_pred > 0
        if is_pred_part.any():
            pt_pred = ypred_particles["pt"][ev_idx][mask_ev][is_pred_part]
            e_pred = ypred_particles["energy"][ev_idx][mask_ev][is_pred_part]
            sum_pt_pred = pt_pred.sum().item()
            sum_e_pred = e_pred.sum().item()
            n_pred = is_pred_part.sum().item()
        else:
            sum_pt_pred = 0.0
            sum_e_pred = 0.0
            n_pred = 0

        sum_pt_true_list.append(sum_pt_true)
        sum_pt_pred_list.append(sum_pt_pred)
        sum_e_true_list.append(sum_e_true)
        sum_e_pred_list.append(sum_e_pred)
        n_true_list.append(n_true)
        n_pred_list.append(n_pred)

    metrics = {
        "sum_pt_true": float(np.mean(sum_pt_true_list)),
        "sum_pt_pred": float(np.mean(sum_pt_pred_list)),
        "sum_e_true": float(np.mean(sum_e_true_list)),
        "sum_e_pred": float(np.mean(sum_e_pred_list)),
        "n_true": float(np.mean(n_true_list)),
        "n_pred": float(np.mean(n_pred_list)),
    }

    metrics["ratio_sum_pt"] = metrics["sum_pt_pred"] / (metrics["sum_pt_true"] + 1e-6)
    metrics["ratio_sum_e"] = metrics["sum_e_pred"] / (metrics["sum_e_true"] + 1e-6)

    return metrics


def print_event_table(batch, ytarget, ypred_particles, config):
    import numpy as np
    import pandas as pd
    from tabulate import tabulate

    from mlpf.conf import CLASS_LABELS

    # We only print the first event in the batch (index 0)
    mask = batch.mask[0].bool().cpu()
    valid_indices = torch.nonzero(mask).squeeze(1).numpy()

    X = batch.X[0].cpu().numpy()

    # Target values
    tgt_cls = ytarget["cls_id"][0].cpu().numpy()
    tgt_pt_raw = ytarget["pt"][0].cpu().numpy()
    tgt_eta = ytarget["eta"][0].cpu().numpy()
    tgt_sin_phi = ytarget["sin_phi"][0].cpu().numpy()
    tgt_cos_phi = ytarget["cos_phi"][0].cpu().numpy()
    tgt_energy_raw = ytarget["energy"][0].cpu().numpy()

    # Prediction values
    pred_cls = ypred_particles["cls_id"][0].cpu().numpy()
    pred_pt = ypred_particles["pt"][0].cpu().numpy()
    pred_eta = ypred_particles["eta"][0].cpu().numpy()
    pred_phi = ypred_particles["phi"][0].cpu().numpy() if "phi" in ypred_particles else np.zeros_like(pred_pt)
    pred_energy = ypred_particles["energy"][0].cpu().numpy()
    pred_beta = ypred_particles["oc_beta"][0, :, 0].cpu().numpy() if "oc_beta" in ypred_particles else np.zeros_like(pred_pt)

    # Class names mapping
    dataset_name = config.dataset.value if hasattr(config.dataset, "value") else config.dataset
    class_names = CLASS_LABELS.get(dataset_name, ["none", "chhad", "nhad", "gamma", "ele", "mu"])

    rows = []
    for idx in valid_indices:
        hit_type = X[idx, 0]
        hit_pt = X[idx, 1]
        hit_eta = X[idx, 2]
        hit_phi = np.arctan2(X[idx, 3], X[idx, 4])
        hit_energy = X[idx, 5]

        t_cls = int(tgt_cls[idx])
        t_cls_name = class_names[t_cls] if t_cls < len(class_names) else str(t_cls)

        # calculate physical target values
        t_pt = np.exp(tgt_pt_raw[idx]) * hit_pt if t_cls > 0 else 0.0
        t_eta = tgt_eta[idx] if t_cls > 0 else 0.0
        t_phi = np.arctan2(tgt_sin_phi[idx], tgt_cos_phi[idx]) if t_cls > 0 else 0.0
        t_energy = np.exp(tgt_energy_raw[idx]) * hit_energy if t_cls > 0 else 0.0

        p_cls = int(pred_cls[idx])
        p_cls_name = class_names[p_cls] if p_cls < len(class_names) else str(p_cls)

        p_pt = pred_pt[idx]
        p_eta = pred_eta[idx]
        p_phi = pred_phi[idx]
        p_energy = pred_energy[idx]
        p_beta = pred_beta[idx]

        rows.append(
            {
                "idx": idx,
                "hit_type": int(hit_type),
                "hit_pt": hit_pt,
                "hit_eta": hit_eta,
                "hit_phi": hit_phi,
                "hit_energy": hit_energy,
                "tgt_cls": t_cls_name,
                "tgt_pt": t_pt,
                "tgt_eta": t_eta,
                "tgt_phi": t_phi,
                "tgt_energy": t_energy,
                "pred_cls": p_cls_name,
                "pred_pt": p_pt,
                "pred_eta": p_eta,
                "pred_phi": p_phi,
                "pred_energy": p_energy,
                "pred_beta": p_beta,
            }
        )

    df = pd.DataFrame(rows)
    table_str = tabulate(df, headers="keys", tablefmt="pipe", showindex=False)
    print("\n=== EVENT HITS / TARGET / PREDICTION TABLE ===")
    print(table_str)
    print("==============================================\n")


def _validation_event_count(loader):
    """Count events without reading the dataset, including a partial last batch."""
    if hasattr(loader, "data_loaders"):
        return sum(_validation_event_count(part) for part in loader.data_loaders)
    if isinstance(loader, (list, tuple)):
        return sum(batch.X.shape[0] for batch in loader)
    if loader.drop_last:
        return len(loader) * loader.batch_size
    return len(loader.sampler)


def _particle_metric_event_indices(num_events, max_events, seed):
    """One fixed-seed event per stratum; avoids aliasing with interleaved sample order.

    None means all events. Uses a local RNG so validation does not change training randomness.
    """
    if max_events == 0 or num_events <= max_events:
        return None
    rng = random.Random(seed)
    return {rng.randrange(i * num_events // max_events, (i + 1) * num_events // max_events) for i in range(max_events)}


def _prepare_validation_particle_metrics(valid_loader, config, rank):
    """Select reproducible validation events and initialize shared reduction keys."""
    if not config.validation_particle_metrics:
        return None, {}

    num_events = _validation_event_count(valid_loader)
    metric_event_indices = _particle_metric_event_indices(
        num_events, config.validation_particle_metrics_max_events, config.seed + (rank if isinstance(rank, int) else 0)
    )
    matched_events = num_events if metric_event_indices is None else len(metric_event_indices)
    _logger.info(f"Particle metrics on rank{rank}: sampling {matched_events}/{num_events} validation events")

    return metric_event_indices, _empty_particle_totals(_configured_sample_names(config, "valid"), config)


def _empty_particle_totals(sample_names, config):
    # Every rank reduces the same keys, including samples with zero selected events on that rank.
    particle_totals = {}
    for sample in [None, *sample_names]:
        particle_totals[sample] = empty_validation_particle_metrics(config.num_classes, detailed=config.validation_diagnostics_batches > 0)
        particle_totals[sample]["event_samples"] = [0.0, 0.0]
    return particle_totals


def _accumulate_validation_particle_metrics(particle_totals, collections, metric_events, sample_names, num_classes, detailed):
    events_by_sample = {}
    for event in metric_events:
        sample = sample_names[event] if sample_names is not None else None
        events_by_sample.setdefault(sample, []).append(event)

    targets, target_mask, predictions, prediction_mask = collections
    for sample, events in events_by_sample.items():
        metrics = compute_validation_particle_metrics(
            {name: value[events] for name, value in targets.items()},
            target_mask[events],
            {name: value[events] for name, value in predictions.items()},
            prediction_mask[events],
            num_classes=num_classes,
            detailed=detailed,
        )
        metrics["event_samples"] = (len(events), 0)
        scopes = [particle_totals[None]]
        if sample is not None and sample in particle_totals:
            scopes.append(particle_totals[sample])
        for totals in scopes:
            for name, (total, count) in metrics.items():
                totals[name][0] += total
                totals[name][1] += count


def _add_particle_diagnostics(diagnostic_accum, particle_totals, rank, namespace="metrics"):
    for sample, totals in particle_totals.items():
        prefix = f"{namespace}/particle" if sample is None else f"{namespace}/sample/{sample}/particle"
        sums, counts = torch.tensor(list(totals.values()), device=rank_device(rank), dtype=torch.float32).unbind(dim=1)
        for name, total, count in zip(totals, sums, counts):
            diagnostic_accum[f"{prefix}/{name}"] = (total, count)


@record_phase("validation")
def evaluate(
    rank: int | str,
    world_size: int,
    model: MLPF,
    valid_loader,
    step: int,
    config: MLPFConfig,
    tensorboard_writer=None,
    comet_experiment=None,
    outdir=None,
    device_type="cuda",
    dtype=torch.float32,
):
    """Run one evaluation step

    Args:
        rank: Device rank (GPU id or 'cpu')
        world_size: Number of devices being used
        model: The neural network model
        valid_loader: Validation data loader
        step: Current step number
        config: Configuration object
        tensorboard_writer: TensorBoard writer object
        comet_experiment: Comet.ml experiment object
        outdir: Output directory path
        device_type: 'cuda' or 'cpu'
        dtype: Torch dtype for computations

    Returns:
        dict: Dictionary of evaluation losses
    """

    if world_size > 1:
        dist.barrier()

    model.eval()
    eval_loss = {}
    diagnostic_accum = {}
    model_module = model.module if hasattr(model, "module") else model
    probe = None
    if config.validation_linear_probe and config.validation_diagnostics_batches > 0 and model_module.output_mode == OutputMode.SET:
        from mlpf.model.validation_probes import ValidationCaloProbe

        probe = ValidationCaloProbe(config.validation_linear_probe_max_events)
    group_losses = _GroupLossMeans(getattr(valid_loader, "names", []))
    metric_event_indices, particle_totals = _prepare_validation_particle_metrics(valid_loader, config, rank)
    full_samples = [sample for sample in particle_totals if sample is not None and dataset_input_type_id(sample) == INPUT_TYPE_IDS["full"]]
    shared_particle_totals = _empty_particle_totals(full_samples, config) if full_samples else {}
    event_offset = 0

    # Only show progress bar on rank 0
    is_interactive = ((world_size <= 1) or (rank == 0)) and sys.stdout.isatty()
    assert len(valid_loader) > 0
    iterator = enumerate(valid_loader)
    if is_interactive:
        iterator = tqdm.tqdm(
            iterator,
            total=len(valid_loader),
            desc=f"Step {step} eval loop on rank={rank}",
        )

    for ival, batch in iterator:
        batch = batch.to(rank_device(rank), non_blocking=True)
        batch_size = batch.X.shape[0]
        metric_events = (
            list(range(batch_size)) if metric_event_indices is None else [i for i in range(batch_size) if event_offset + i in metric_event_indices]
        )
        event_offset += batch_size

        with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
            with torch.no_grad():
                capture_probe = probe is not None and ival < config.validation_diagnostics_batches and len(probe.events) < probe.max_events
                with probe.capture(model_module, batch) if capture_probe else nullcontext():
                    _, loss, _, ypred_raw, ypred, ytarget = model_step(
                        batch,
                        model,
                        mlpf_loss,
                        UNIT_REGRESSION_WEIGHTS,
                    )

                model_module = model.module if hasattr(model, "module") else model
                ypred_particles = model_module.predict_particles(batch.X, batch.mask, source_id=batch.source_id)
                metric_collections = validation_particle_collections(
                    batch,
                    ypred_particles,
                    model_module.output_mode,
                )
                if config.validation_particle_metrics and metric_events:
                    _accumulate_validation_particle_metrics(
                        particle_totals,
                        metric_collections,
                        metric_events,
                        batch.sample_names,
                        num_classes=config.num_classes,
                        detailed=ival < config.validation_diagnostics_batches,
                    )
                    if shared_particle_totals and batch.ytarget_particles is not None:
                        _accumulate_validation_particle_metrics(
                            shared_particle_totals,
                            shared_truth_particle_collections(batch, ypred_particles),
                            metric_events,
                            batch.sample_names,
                            num_classes=config.num_classes,
                            detailed=ival < config.validation_diagnostics_batches,
                        )

                if model_module.output_mode == OutputMode.SET:
                    if ypred_raw.tracker_group_fit_valid is not None and ival < config.validation_diagnostics_batches:
                        fits = ypred_raw.tracker_group_fit_valid
                        _add_accumulator(diagnostic_accum, "metrics/set_slot/tracker_fit_fraction", fits.sum(), count=fits.numel())
                        _add_accumulator(diagnostic_accum, "metrics/set_slot/tracker_fits_per_event", fits.sum(), count=fits.shape[0])
                    if ypred_raw.hit_grouping is not None and ival < config.validation_diagnostics_batches:
                        matches = hungarian_match(
                            ytarget,
                            ypred,
                            batch.target_mask,
                            SetMatcherWeights(**model_module.config.set_decoder.matcher.model_dump()),
                        )
                        grouping_metrics = compute_hit_grouping_metrics(
                            ypred_raw.hit_grouping,
                            batch,
                            matches,
                            chunk_size=model_module.config.set_decoder.hit_grouping_chunk_size,
                        )
                        for metric_name, (metric_total, metric_count) in grouping_metrics.items():
                            _add_accumulator(
                                diagnostic_accum,
                                f"metrics/hit_grouping/{metric_name}",
                                torch.as_tensor(metric_total, device=batch.X.device),
                                count=metric_count,
                            )
                    slot_fields = ("cls_binary", "cls_id_onehot", "pt", "eta", "sin_phi", "cos_phi", "energy")
                    raw_slots = {name: ypred[name].detach().to(torch.float32) for name in slot_fields}
                    raw_slots["pt"] = torch.exp(raw_slots["pt"].clamp(-20.0, 20.0))
                    raw_slots["energy"] = torch.exp(raw_slots["energy"].clamp(-20.0, 20.0))
                    raw_slots["cls_id"] = torch.argmax(raw_slots["cls_id_onehot"][..., 1:], dim=-1) + 1
                    slot_metrics = compute_set_slot_metrics(
                        metric_collections[0],
                        metric_collections[1],
                        raw_slots,
                        model_module.config.set_decoder.presence_threshold,
                    )
                    for metric_name, (metric_total, metric_count) in slot_metrics.items():
                        _add_accumulator(
                            diagnostic_accum,
                            f"metrics/set_slot/{metric_name}",
                            torch.as_tensor(metric_total, device=batch.X.device),
                            count=metric_count,
                        )

                if model_module.output_mode == OutputMode.ELEMENTWISE and ival == 0 and (rank == 0 or rank == "cpu"):
                    print_event_table(batch, ytarget, ypred_particles, config)

                if (
                    model_module.output_mode == OutputMode.ELEMENTWISE
                    and config.validation_diagnostics_batches > 0
                    and ival < config.validation_diagnostics_batches
                ):
                    _accumulate_domain_losses_and_stats(
                        batch,
                        ytarget,
                        ypred,
                        UNIT_REGRESSION_WEIGHTS,
                        diagnostic_accum,
                        binary_focal_gamma=model_module.config.binary_classification_focal_gamma,
                    )

        # Save validation plots for first batch
        if model_module.output_mode == OutputMode.ELEMENTWISE and (rank == 0 or rank == "cpu") and ival == 0 and config.make_plots:
            validation_plots(batch, ypred_raw, ytarget, ypred, tensorboard_writer, step, outdir)

        # Accumulate losses
        for loss_name in loss:
            if loss_name not in eval_loss:
                eval_loss[loss_name] = 0.0
            eval_loss[loss_name] += loss[loss_name]
        group_losses.add(_last_group(valid_loader), loss)

    # Average losses across steps
    num_steps = torch.tensor(float(len(valid_loader)), device=rank_device(rank), dtype=torch.float32)
    if world_size > 1:
        torch.distributed.all_reduce(num_steps)

    for loss_name in eval_loss:
        if world_size > 1:
            torch.distributed.all_reduce(eval_loss[loss_name])
        eval_loss[loss_name] = eval_loss[loss_name].cpu().item() / num_steps.cpu().item()
    eval_loss.update(_validation_group_losses(group_losses, sorted(eval_loss), rank, world_size))
    _add_unweighted_total(eval_loss)

    if probe is not None:
        for name, (total, count) in probe.finalize().items():
            _add_accumulator(diagnostic_accum, name, torch.as_tensor(total, device=rank_device(rank)), count=count)

    _add_particle_diagnostics(diagnostic_accum, particle_totals, rank)
    _add_particle_diagnostics(diagnostic_accum, shared_particle_totals, rank, namespace="metrics/shared_truth")

    eval_loss.update(_finalize_diagnostics(diagnostic_accum, world_size))

    if world_size > 1:
        dist.barrier()

    return eval_loss


def get_train_epoch(train_loader):
    """Fractional epoch: batches yielded by all train groups over the batches of one pass over all of them (the per-group
    passes are logged as data/<group>/passes)."""
    return sum(train_loader.batches) / len(train_loader)


def _save_periodic_checkpoint(
    checkpoint_dir, step, model, optimizer, lr_schedule, train_loader, valid_loader, keep_checkpoints, checkpoint_steps, writer=None
):
    checkpoint_start = time.perf_counter()
    extra_state = {
        "step": step,
        "optimizer_state_dict": optimizer.state_dict(),
        "lr_schedule_state_dict": lr_schedule.state_dict(),
        "train_loader_state_dict": train_loader.state_dict(),
        "valid_loader_state_dict": valid_loader.state_dict(),
    }
    checkpoint_path = (Path(checkpoint_dir) / f"checkpoint-{step:02d}.pth").resolve()
    _logger.info(f"saving checkpoint {checkpoint_path}")
    save_checkpoint(checkpoint_path, model, optimizer, extra_state)
    if writer is not None:
        writer.add_scalar("diagnostic/log_and_checkpoint/time_checkpoint_save", time.perf_counter() - checkpoint_start, step)

    # The new file is published atomically before pruning, and stays first even if mtimes tie.
    cleanup_start = time.perf_counter()
    checkpoints = []
    for path in checkpoint_path.parent.glob("checkpoint-*.pth"):
        step_name = path.stem.split("-", 2)[1]
        if step_name.isdecimal() and int(step_name) in checkpoint_steps:
            continue
        checkpoints.append(path)
    checkpoints.sort(key=lambda path: (path == checkpoint_path, path.stat().st_mtime_ns), reverse=True)
    keep_rolling = max(keep_checkpoints, int(step not in checkpoint_steps))
    for old in checkpoints[keep_rolling:]:
        _logger.info(f"removing old checkpoint {old}")
        old.unlink()
    if writer is not None:
        writer.add_scalar("diagnostic/log_and_checkpoint/time_checkpoint_cleanup", time.perf_counter() - cleanup_start, step)


def _log_and_checkpoint_step(
    rank,
    world_size,
    step,
    model,
    optimizer,
    lr_schedule,
    losses_train,
    task_loss_diagnostics,
    tensorboard_writer_train,
    comet_experiment,
    checkpoint_freq,
    checkpoint_dir,
    train_loader,
    valid_loader,
    train_sampler,
    valid_sampler,
    keep_checkpoints,
    tensorboard_step_freq,
    losses_train_group,
    train_group,
    view_truth=False,
    checkpoint_steps=(),
    defer_checkpoint=False,
):
    """Helper function to log training information and save periodic checkpoints.

    losses_train_group: per-train-group loss means since the last logging step (for TensorBoard).
    train_group: the group of this step's batch, None with a single group (for Comet)."""

    log_this_step = step % tensorboard_step_freq == 0
    epoch = get_train_epoch(train_loader)

    # Log training losses to TensorBoard and CometML on the main process
    if log_this_step and ((rank == 0) or (rank == "cpu")):
        log_start = time.perf_counter()
        tensorboard_writer_train.add_scalar("step/epoch", epoch, step)
        # Log training losses
        for loss, value in losses_train.items():
            tensorboard_writer_train.add_scalar(f"step/loss_{loss}", value, step)
            if view_truth:
                tensorboard_writer_train.add_scalar(f"train/view_truth/loss/{loss}", value, step)
        if task_loss_diagnostics:
            for diagnostic_name, diagnostic_values in task_loss_diagnostics.items():
                for task, value in diagnostic_values.items():
                    tensorboard_writer_train.add_scalar(f"step/task_{diagnostic_name}_{task}", value, step)

        _log_group_losses_to_tensorboard(tensorboard_writer_train, losses_train_group, step)
        tensorboard_writer_train.add_scalar("diagnostic/log_and_checkpoint/time_tensorboard_logging", time.perf_counter() - log_start, step)

    if comet_experiment:
        comet_start = time.perf_counter()
        metrics = {f"step_train_loss_{name}": value for name, value in losses_train.items()}
        # a float metric, so that comet panels can use it as a custom x-axis (the epoch= argument of log_metrics only takes ints)
        metrics["epoch"] = epoch
        metrics["learning_rate"] = lr_schedule.get_last_lr()[0]
        if train_group is not None:
            metrics.update(_comet_group_metrics({train_group: losses_train}, "train"))
        comet_experiment.log_metrics(metrics, step=step)
        if log_this_step and ((rank == 0) or (rank == "cpu")):
            tensorboard_writer_train.add_scalar("diagnostic/log_and_checkpoint/time_comet_logging", time.perf_counter() - comet_start, step)

    should_checkpoint = (checkpoint_freq and step % checkpoint_freq == 0) or step in checkpoint_steps
    if should_checkpoint and not defer_checkpoint and rank in (0, "cpu"):
        _save_periodic_checkpoint(
            checkpoint_dir,
            step,
            model,
            optimizer,
            lr_schedule,
            train_loader,
            valid_loader,
            keep_checkpoints,
            checkpoint_steps,
            writer=tensorboard_writer_train if log_this_step else None,
        )

    if log_this_step and ((rank == 0) or (rank == "cpu")):
        tensorboard_writer_train.flush()


def _jet_validation_scalars(plot_metrics, sample):
    """Keep the old keys and name the reference explicitly for full datasets."""
    jet_ratios = plot_metrics["jet_ratio"]
    view = jet_ratios["jet_ratio_target_to_pred_pt"]
    values = {f"step/{sample}/jet_ratio/jet_ratio_target_to_pred_pt/{k}": view[k] for k in JET_VALIDATION_METRICS}
    if dataset_input_type_id(sample) == INPUT_TYPE_IDS["full"]:
        values.update({f"validation/view_truth/sample/{sample}/jet/{k}": view[k] for k in JET_VALIDATION_METRICS})
    if "jet_ratio_shared_truth_to_pred_pt" in jet_ratios:
        shared = jet_ratios["jet_ratio_shared_truth_to_pred_pt"]
        values.update({f"validation/shared_truth/sample/{sample}/jet/{k}": shared[k] for k in JET_VALIDATION_METRICS})
    return values


@record_phase("validation_cycle")
def _run_validation_cycle(
    rank,
    world_size,
    model,
    optimizer,
    lr_schedule,
    valid_loader,
    step,
    num_steps,
    losses_train,
    best_val_loss,
    stale_steps,
    outdir,
    config: MLPFConfig,
    device_type,
    dtype,
    tensorboard_writer_valid,
    comet_experiment,
    checkpoint_dir,
    train_time,
    t0_initial,
    use_ray,
    train_loader,
    valid_sampler,
    train_sampler,
    losses_train_group,
    final_validation=False,
):
    """Run the validation, testing, and plotting cycle. losses_train_group goes to the step history."""

    cycle_start = time.perf_counter()
    _logger.info(f"Running validation on rank{rank}")
    valid_loader.reset()

    # Run validation
    validation_start = time.perf_counter()
    log_memory("evaluate_start", rank, tensorboard_writer_valid, step)
    losses_valid = evaluate(
        rank=rank,
        world_size=world_size,
        model=model,
        valid_loader=valid_loader,
        step=step,
        config=config,
        tensorboard_writer=tensorboard_writer_valid,
        comet_experiment=comet_experiment,
        outdir=outdir,
        device_type=device_type,
        dtype=dtype,
    )
    log_memory("evaluate_end", rank, tensorboard_writer_valid, step)
    losses_valid_combined, losses_valid_group = _split_group_losses(losses_valid)
    valid_time = time.perf_counter() - validation_start
    total_time = time.time() - t0_initial

    # Update learning rate scheduler that depends on validation loss
    if lr_schedule and isinstance(lr_schedule, torch.optim.lr_scheduler.ReduceLROnPlateau):
        lr_schedule.step(losses_valid["Total"])

    # Log validation metrics to CometML
    if comet_experiment:
        metrics = {f"step_valid_loss_{name}": value for name, value in losses_valid_combined.items()}
        comet_experiment.log_metrics({**metrics, **_comet_group_metrics(losses_valid_group, "valid")}, step=step)

    # evaluate() reduces losses across ranks, so every worker must update its
    # stopping state to leave the training loop at the same validation cycle.
    improved = losses_valid["Total"] < best_val_loss
    if improved:
        best_val_loss = losses_valid["Total"]
        stale_steps = 0
    else:
        stale_steps += 1

    # All subsequent actions are only done on the main process
    if (rank == 0) or (rank == "cpu"):
        if improved:
            # Keep this outside checkpoint-*.pth periodic retention.
            save_checkpoint(
                Path(checkpoint_dir) / "best.pth",
                model,
                optimizer,
                {
                    "step": step,
                    "lr_schedule_state_dict": lr_schedule.state_dict() if lr_schedule is not None else None,
                    "train_loader_state_dict": train_loader.state_dict(),
                    "valid_loader_state_dict": valid_loader.state_dict(),
                },
            )

        # Log validation losses to TensorBoard
        view_truth = any(dataset_input_type_id(sample) == INPUT_TYPE_IDS["full"] for sample in _configured_sample_names(config, "valid"))
        _log_validation_results_to_tensorboard(tensorboard_writer_valid, losses_valid_combined, step, view_truth=view_truth)
        _log_group_losses_to_tensorboard(tensorboard_writer_valid, losses_valid_group, step)

        # Save step statistics to a JSON file
        history_path = Path(outdir) / "history"
        history_path.mkdir(parents=True, exist_ok=True)
        stats = {
            "epoch": get_train_epoch(train_loader),
            "train": losses_train,
            "train_group": losses_train_group,
            "valid": losses_valid,
            "step_train_time": train_time,
            "step_valid_time": valid_time,
            "step_total_time": total_time,
            "elapsed_training_loop_seconds": total_time,
        }
        with open(f"{history_path}/step_{step}.json", "w") as f:
            json.dump(stats, f)

        # Calculate and log ETA
        steps_remaining = num_steps - step
        time_per_step = (time.time() - t0_initial) / step
        eta = steps_remaining * time_per_step / 60

        # Log a summary of the validation step
        group_summary = f"Group Valid Loss Unweighted: {_format_group_losses(losses_valid_group)} | " if losses_valid_group else ""
        _logger.info(
            f"VALIDATION | Step={step}/{num_steps} | "
            f"Train Loss={losses_train['Total']:.4f} | "
            f"Valid Loss={losses_valid['Total']:.4f} | "
            f"Train Loss Unweighted={losses_train[UNWEIGHTED_TOTAL]:.4f} | "
            f"Valid Loss Unweighted={losses_valid[UNWEIGHTED_TOTAL]:.4f} | "
            f"{group_summary}"
            f"Stale={stale_steps} | "
            f"ETA={eta:.1f}m"
        )

        _log_validation_probe_results(losses_valid, step)

        tensorboard_writer_valid.flush()

    # A terminal validation bypasses the periodic inference cadence, but not disabled mode.
    early_stop = stale_steps > 0 and stale_steps >= config.patience
    terminal = final_validation or step == num_steps or early_stop
    should_test = config.validation_test_mode == "all" and (config.test_freq is None or step % config.test_freq == 0)
    should_test |= terminal and config.validation_test_mode in {"all", "final"}
    test_samples = config.enabled_test_datasets if should_test else []
    plot_metrics_sample = {}
    testing_time = plotting_time = 0.0
    if test_samples:
        testdir_name = f"_step_{step}"
        testing_start = time.perf_counter()
        log_memory("run_test_start", rank, tensorboard_writer_valid, step)
        for sample in test_samples:
            # With valid_test_split, training plots must not read the reserved test half.
            run_test(rank, world_size, config, outdir, model, sample, testdir_name, dtype, split="valid")
        log_memory("run_test_end", rank, tensorboard_writer_valid, step)
        testing_time = time.perf_counter() - testing_start

        plotting_start = time.perf_counter()
        if (rank == 0) or (rank == "cpu"):
            log_memory("make_plots_start", rank, tensorboard_writer_valid, step)
            for sample in test_samples:
                with benchmark_phase("plotting", sample=sample):
                    plot_metrics = make_plots(outdir, sample, dataset_for_sample(sample, config.dataset), testdir_name, config.ntest)
                plot_metrics_sample[sample] = plot_metrics
                jet_scalars = _jet_validation_scalars(plot_metrics, sample)
                for metric_name, metric_value in jet_scalars.items():
                    tensorboard_writer_valid.add_scalar(metric_name, metric_value, step)
                    if comet_experiment:
                        comet_experiment.log_metric(metric_name, metric_value, step=step)
                with open(f"{history_path}/step_{step}.json", "r+") as f:
                    data = json.load(f)
                    data.update(jet_scalars)
                    f.seek(0)
                    json.dump(data, f)
                    f.truncate()
            log_memory("make_plots_end", rank, tensorboard_writer_valid, step)
        plotting_time = time.perf_counter() - plotting_start

    # Ray-specific reporting and checkpointing
    if use_ray:
        import ray

        metrics = {
            "loss": losses_train["Total"],
            "val_loss": losses_valid["Total"],
            "step": step,
            "training_iteration": ((step - 1) // config.val_freq) + 1,
            **{f"train_{k}": v for k, v in losses_train.items()},
            **{f"valid_{k}": v for k, v in losses_valid.items()},
        }
        if (rank == 0) or (rank == "cpu"):
            with TemporaryDirectory() as temp_checkpoint_dir:
                extra_state = {
                    "step": step,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "lr_schedule_state_dict": lr_schedule.state_dict(),
                    "train_loader_state_dict": train_loader.state_dict(),
                    "valid_loader_state_dict": valid_loader.state_dict(),
                }
                for sample in plot_metrics_sample:
                    for metric in JET_VALIDATION_METRICS:
                        metric_name = f"step/{sample}/jet_ratio/jet_ratio_target_to_pred_pt/{metric}"
                        metrics[metric_name] = plot_metrics_sample[sample]["jet_ratio"]["jet_ratio_target_to_pred_pt"][metric]
                    metrics[f"step/{sample}/jet_ratio/jet_ratio_target_to_pred_pt/combined"] = (
                        metrics[f"step/{sample}/jet_ratio/jet_ratio_target_to_pred_pt/iqr"]
                        - metrics[f"step/{sample}/jet_ratio/jet_ratio_target_to_pred_pt/response_qualified_f1"]
                    )
                save_checkpoint(
                    Path(temp_checkpoint_dir) / "checkpoint.pth",
                    model,
                    optimizer,
                    extra_state,
                )
                ray.train.report(
                    metrics,
                    checkpoint=ray.train.Checkpoint.from_directory(temp_checkpoint_dir),
                )
        else:
            ray.train.report(metrics)

    gc.collect()
    if device_type == "cuda":
        torch.cuda.empty_cache()

    if (rank == 0) or (rank == "cpu"):
        with open(f"{history_path}/step_{step}.json", "r+") as handle:
            history = json.load(handle)
            history.update(step_test_time=testing_time, step_plot_time=plotting_time, step_validation_cycle_time=time.perf_counter() - cycle_start)
            handle.seek(0)
            json.dump(history, handle)
            handle.truncate()

    return best_val_loss, stale_steps


def _commit_training_segment(
    root, outdir, step, validated, rank, model, optimizer, lr_schedule, train_loader, valid_loader, scaler, best_val_loss, stale_steps
):
    root = Path(root)
    if validated:
        history = root / "history"
        history.mkdir(parents=True, exist_ok=True)
        source = Path(outdir) / "history" / f"step_{step}.json"
        target = history / source.name
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(source.read_bytes())
        temporary.replace(target)

    rng = np.random.get_state()
    state = {
        "step": step,
        "lr_schedule_state_dict": lr_schedule.state_dict(),
        "train_loader_state_dict": train_loader.state_dict(),
        "valid_loader_state_dict": valid_loader.state_dict(),
        "scaler_state": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "stale_steps": stale_steps,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": (rng[0], rng[1].tolist(), *rng[2:]),
        "cuda_rng_state": torch.cuda.get_rng_state(rank_device(rank)) if rank != "cpu" else None,
    }
    directory = root / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    save_checkpoint(directory / f"checkpoint-{step:08d}.pth", model, optimizer, state)
    _logger.info(f"Committed durable checkpoint at step {step}")
    for old in sorted(directory.glob("checkpoint-*.pth"))[:-2]:
        old.unlink()


def training_deadline_reached(deadline, rank, world_size):
    """Whether the training time budget is used up. With several ranks, rank 0's clock decides and the decision is
    broadcast, so that every rank stops after the same step (and runs the final validation and checkpoint together)."""
    if deadline is None:
        return False
    reached = time.monotonic() >= deadline
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        device = rank_device(rank) if isinstance(rank, int) and dist.get_backend() == "nccl" else "cpu"
        flag = torch.tensor([int(reached)], device=device)
        dist.broadcast(flag, src=0)
        reached = bool(flag.item())
    return reached


@record_benchmark("training_loop")
def train_all_steps(
    rank,
    world_size,
    model,
    optimizer,
    train_loader,
    valid_loader,
    num_steps,
    patience,
    outdir,
    config: MLPFConfig,
    trainable="all",
    dtype=torch.float32,
    start_step=1,
    lr_schedule=None,
    use_ray=False,
    checkpoint_freq=None,
    comet_experiment=None,
    val_freq=None,
    checkpoint_dir: str = "",
    train_sampler=None,
    valid_sampler=None,
    resume_state=None,
):
    """Main training loop that handles all steps and validation"""
    max_training_seconds = config.max_training_seconds
    durable = getattr(config, "durable_training_dir", None)
    checkpoint_keep = getattr(config, "checkpoint_keep", None)
    checkpoint_steps = set(config.checkpoint_steps)
    keep_checkpoints = config.patience if checkpoint_keep is None else checkpoint_keep
    segment_end = getattr(config, "stop_after_step", None) or num_steps
    if segment_end > num_steps or (segment_end != num_steps and not durable):
        raise ValueError("Segment ends require durable checkpointing and cannot exceed num_steps")
    if durable and (world_size != 1 or use_ray or max_training_seconds is not None):
        raise ValueError("Durable segments require a single worker without a soft training timeout")
    _logger.info(f"Starting training from step {start_step} to {num_steps} on rank {rank} of {world_size}")
    assert len(train_loader) > 0

    # Per-worker setup
    np.seterr(divide="ignore", invalid="ignore")

    # Setup TensorBoard writers on the main process
    if (rank == 0) or (rank == "cpu"):
        tensorboard_writer_train = SummaryWriter(f"{outdir}/runs/train")
        tensorboard_writer_valid = SummaryWriter(f"{outdir}/runs/valid")
    else:
        tensorboard_writer_train = None
        tensorboard_writer_valid = None

    device_type = "cuda" if isinstance(rank, int) else "cpu"
    t0_initial = time.time()
    deadline = None if max_training_seconds is None else time.monotonic() + max_training_seconds
    view_truth = any(dataset_input_type_id(sample) == INPUT_TYPE_IDS["full"] for sample in _configured_sample_names(config, "train"))

    # Early stopping setup
    state = (resume_state or {}) if durable else {}
    stale_steps = state.get("stale_steps", 0)
    best_val_loss = state.get("best_val_loss", float("inf"))

    microbatches_per_step = getattr(config, "gradient_accumulation_steps", 1)
    accumulate = getattr(config, "normalize_effective_batch", False) or microbatches_per_step > 1
    if accumulate:
        validate_accumulation_model(model.module if hasattr(model, "module") else model)
        scaler = torch.amp.GradScaler(enabled=device_type == "cuda" and dtype == torch.float16)
    else:
        scaler = torch.amp.GradScaler()
    if "python_rng_state" in state:
        random.setstate(state["python_rng_state"])
        rng = state["numpy_rng_state"]
        np.random.set_state((rng[0], np.asarray(rng[1], dtype=np.uint32), *rng[2:]))
        torch.set_rng_state(state["rng_state"].cpu())
        if rank != "cpu" and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"].cpu(), rank_device(rank))
        scaler.load_state_dict(state["scaler_state"])
    _logger.info("Creating train_iterator")
    train_iterator = iter(train_loader)
    _logger.info("Created train_iterator")

    # Use tqdm for progress bar only on the main process in an interactive session
    is_interactive = ((world_size <= 1) or (rank == 0)) and sys.stdout.isatty()
    iterator = range(start_step, segment_end + 1)
    if is_interactive:
        iterator = tqdm.tqdm(
            iterator,
            initial=start_step,
            total=num_steps,
            desc=f"Training on rank={rank}",
        )

    # per-train-group loss means since the last logging step
    train_group_losses = _GroupLossMeans(train_loader.names)

    # loop over the dataset
    for step in iterator:
        log_this_step = step % config.tensorboard_step_freq == 0
        step_start_time = time.time()

        # Get next training batch
        _logger.debug(f"Getting batch for step {step}")
        batch = train_loader.next_update(microbatches_per_step) if accumulate else next(train_iterator)
        data_load_time = time.time() - step_start_time
        benchmark = active_benchmark()
        benchmark_step = benchmark.begin_step(step, batch) if benchmark is not None else None
        _logger.debug("Got training data for step %s rank=%s", step, rank)

        # Run a single training step
        model_forward_start = time.time()
        log_memory("train_step_start", rank, tensorboard_writer_train if log_this_step else None, step)
        if accumulate:
            losses_train, task_loss_diagnostics, step_diagnostics = train_accumulated_step(
                rank, world_size, model, optimizer, batch, lr_schedule, device_type, dtype, scaler
            )
            if tensorboard_writer_train is not None and log_this_step:
                tensorboard_writer_train.add_scalar("step/loss", losses_train["Total"], step)
                log_diagnostics_to_tensorboard(tensorboard_writer_train, train_loader.stats(), step, prefix="data")
                log_diagnostics_to_tensorboard(tensorboard_writer_train, step_diagnostics, step, prefix="diagnostic/train_step")
        else:
            losses_train, task_loss_diagnostics, step_diagnostics = train_step(
                rank=rank,
                world_size=world_size,
                model=model,
                optimizer=optimizer,
                batch=batch,
                lr_schedule=lr_schedule,
                step=step,
                tensorboard_writer=tensorboard_writer_train,
                tensorboard_step_freq=config.tensorboard_step_freq,
                checkpoint_dir=checkpoint_dir,
                device_type=device_type,
                dtype=dtype,
                scaler=scaler,
                loader_stats=train_loader.stats() if (log_this_step and tensorboard_writer_train is not None) else None,
                regression_weights=UNIT_REGRESSION_WEIGHTS,
            )
        log_memory("train_step_end", rank, tensorboard_writer_train if log_this_step else None, step)
        model_forward_time = time.time() - model_forward_start
        train_group = _last_group(train_loader)
        train_group_losses.add(train_group, losses_train)
        losses_train_group = train_group_losses.means()
        if log_this_step:
            train_group_losses.reset()
        train_time = time.time() - step_start_time

        step_time_summary = step_diagnostics.get("time", {}) if step_diagnostics else {}
        step_memory_summary = _current_step_memory_summary(step_diagnostics) if step_diagnostics else {}
        if tensorboard_writer_train is not None and log_this_step:
            tensorboard_writer_train.add_scalar("step/time_data_load", data_load_time, step)
            tensorboard_writer_train.add_scalar("step/time_model_forward", model_forward_time, step)
            tensorboard_writer_train.add_scalar("step/time_train_total", train_time, step)

        # Log a brief training status periodically on the main process
        if log_this_step:
            # Get the current learning rate, handling the case of multiple parameter groups
            current_lr = lr_schedule.get_last_lr()[0]
            train_loss_components = " | ".join(
                f"{loss_name}: {loss_value:.4f}"
                for loss_name, loss_value in sorted(losses_train.items())
                if loss_name not in ("Total", UNWEIGHTED_TOTAL)
            )
            diagnostics = task_loss_diagnostics or {}
            task_weight_components = _format_task_diagnostic(diagnostics.get("weight", {}))
            task_weighted_loss_components = _format_task_diagnostic(diagnostics.get("weighted_loss", {}))
            group_summary = f"Group Train Loss Unweighted (window mean): {_format_group_losses(losses_train_group)} | " if losses_train_group else ""
            _logger.info(
                f"Step {step}/{num_steps} rank{rank} | "
                f"Train Loss: {losses_train['Total']:.4f} | "
                f"Train Loss Unweighted: {losses_train[UNWEIGHTED_TOTAL]:.4f} | "
                f"Train Loss Components: {train_loss_components} | "
                f"{group_summary}"
                f"Task Weights: {task_weight_components} | "
                f"Task Weighted Losses: {task_weighted_loss_components} | "
                f"LR: {current_lr:.2e} | "
                f"DataLoad Time: {data_load_time:.4f}s | "
                f"Model Forward Time: {model_forward_time:.4f}s | "
                f"Phase Times: {_format_compact_diagnostic(step_time_summary, ['max_pre_step_barrier', 'max_batch_to_device', 'max_forward', 'max_loss', 'max_backward', 'max_optimizer_step', 'max_famo_post_step', 'max_tensorboard_logging', 'max_tensorboard_flush', 'max_post_step_barrier'])} | "
                f"Memory: {_format_compact_memory(step_memory_summary)}"
            )

            # check smi status
            if active_benchmark() is None:
                log_smi(rank)

        # Synchronize all processes at the end of the step
        if world_size > 1:
            dist.barrier()

        if benchmark is not None:
            benchmark.end_step(benchmark_step, data_load_time, step_diagnostics, losses_train)

        deadline_reached = training_deadline_reached(deadline, rank, world_size)
        final_step = step == num_steps or deadline_reached
        # The scenario runner uses a checkpoint at num_steps to identify completed runs.
        # With explicit retention, keep the previous recovery point until final validation returns.
        defer_checkpoint = final_step and checkpoint_keep is not None and not durable
        _log_and_checkpoint_step(
            rank,
            world_size,
            step,
            model,
            optimizer,
            lr_schedule,
            losses_train,
            task_loss_diagnostics,
            tensorboard_writer_train,
            comet_experiment,
            None if durable else (1 if final_step else checkpoint_freq),
            checkpoint_dir,
            train_loader,
            valid_loader,
            train_sampler,
            valid_sampler,
            keep_checkpoints,
            config.tensorboard_step_freq,
            losses_train_group=losses_train_group,
            train_group=train_group,
            view_truth=view_truth,
            checkpoint_steps=checkpoint_steps,
            defer_checkpoint=defer_checkpoint,
        )

        # Run validation, testing, and plotting cycle at specified frequency, or at the last step
        validated = (step % val_freq == 0) or final_step
        if validated:
            best_val_loss, stale_steps = _run_validation_cycle(
                rank,
                world_size,
                model,
                optimizer,
                lr_schedule,
                valid_loader,
                step,
                num_steps,
                losses_train,
                best_val_loss,
                stale_steps,
                outdir,
                config,
                device_type,
                dtype,
                tensorboard_writer_valid,
                comet_experiment,
                checkpoint_dir,
                train_time,
                t0_initial,
                use_ray,
                train_loader,
                valid_sampler,
                train_sampler,
                losses_train_group=losses_train_group,
                final_validation=final_step,
            )

        if defer_checkpoint and rank in (0, "cpu"):
            _save_periodic_checkpoint(
                checkpoint_dir,
                step,
                model,
                optimizer,
                lr_schedule,
                train_loader,
                valid_loader,
                keep_checkpoints,
                checkpoint_steps,
                writer=tensorboard_writer_train if log_this_step else None,
            )

        if durable and (validated or step == segment_end or (checkpoint_freq and step % checkpoint_freq == 0)):
            _commit_training_segment(
                durable, outdir, step, validated, rank, model, optimizer, lr_schedule, train_loader, valid_loader, scaler, best_val_loss, stale_steps
            )

        if validated:
            if deadline_reached:
                _logger.info(f"Reached training time budget after step {step}; saved the final checkpoint and validation.")
                break

            # Patience counts consecutive validation cycles without improvement.
            if stale_steps > 0 and stale_steps >= patience:
                _logger.info(f"Stopping early after {stale_steps} validation cycles without loss improvement (patience={patience})")
                break

    # End of training loop
    _logger.info(f"Training completed. Total time on device {rank}: {(time.time() - t0_initial)/60:.3f}min")

    # Clean up TensorBoard writers
    if (rank == 0) or (rank == "cpu"):
        tensorboard_writer_train.close()
        tensorboard_writer_valid.close()


@record_phase("testing")
def run_test(rank, world_size, config: MLPFConfig, outdir, model, sample, testdir_name, dtype, split="test"):
    batch_size = config.test_dataset[sample].batch_size * config.gpu_batch_multiplier
    version = config.test_dataset[sample].version

    split_configs = config.test_dataset[sample].splits
    _logger.info(f"split_configs={split_configs}")
    include_full_truth = dataset_input_type_id(sample) == INPUT_TYPE_IDS["full"]

    dataset = []

    ntest = None
    split_configs_to_use = list(split_configs)
    if config.ntest is not None:
        if config.ntest < len(split_configs_to_use):
            split_configs_to_use = split_configs_to_use[: config.ntest]
        ntest = max(1, config.ntest // len(split_configs_to_use))

    for split_config in split_configs_to_use:
        ds = PFDataset(
            config.data_dir_for(sample),
            f"{sample}/{split_config}:{version}",
            split,
            num_samples=ntest,
            pad_to_multiple=config.pad_to_multiple_elements,
            feature_dim=config.input_dim,
            max_open_readers=config.max_open_readers,
            build_target_set=config.model.output_mode == OutputMode.SET,
            full_elements=config.full_elements,
            include_full_truth=include_full_truth,
            valid_test_split=config.valid_test_split,
        ).ds
        dataset.append(ds)
    ds = torch.utils.data.ConcatDataset(dataset)

    if (rank == 0) or (rank == "cpu"):
        _logger.info(f"test_dataset: {sample}, {len(ds)}", color="blue")

    if world_size > 1 and include_full_truth:
        # Inference forwards use the unwrapped model, so unequal shard lengths
        # are safe. Score each reference event once, without sampler padding.
        sampler = range(dist.get_rank(), len(ds), world_size)
    elif world_size > 1:
        sampler = torch.utils.data.distributed.DistributedSampler(ds, shuffle=False, seed=config.seed)
    else:
        sampler = torch.utils.data.SequentialSampler(ds)

    vals_for_test = ["X", "ytarget", "ytarget_pt_orig", "ytarget_e_orig", "ycand", "genjets", "targetjets"]
    per_event_vals_for_test = ["genmet", "source_id"]
    if config.model.output_mode == OutputMode.SET:
        vals_for_test.append("ytarget_set")
    if include_full_truth:
        vals_for_test.append("ytarget_particles")

    # gen reference including pileup, where the dataset has one (ColliderML TFDS >= 1.4.0)
    # (with num_samples, PFDataset wraps its TFDSDataSource in a Subset)
    sources = [d.dataset if isinstance(d, torch.utils.data.Subset) else d for d in dataset]
    if all("genjets_withpu" in source.ds.dataset_info.features.keys() for source in sources):
        vals_for_test.append("genjets_withpu")
        per_event_vals_for_test.append("genmet_withpu")

    # pythia branch was introduced for cms in version 2.8.0
    if sample.startswith("cms_") and version and Version(version) >= Version("2.8.0"):
        vals_for_test += ["pythia"]

    test_loader_generator = torch.Generator()
    rank_index = int(rank) if isinstance(rank, int) else 0
    test_loader_generator.manual_seed(config.seed + 10_000 * rank_index + 2000)

    worker_kwargs = {}
    if config.num_workers > 0:
        # This loader is consumed once and then discarded. Persistent workers
        # would only defer their shutdown to DataLoader destruction, which can
        # race with multiprocessing queue cleanup in multi-GPU runs.
        worker_kwargs = {
            "prefetch_factor": config.prefetch_factor,
            "worker_init_fn": set_worker_sharing_strategy,
        }

    test_loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        collate_fn=Collater(vals_for_test, per_event_vals_for_test),
        sampler=sampler,
        num_workers=config.num_workers,
        generator=test_loader_generator,
        **worker_kwargs,
    )

    Path(outdir, f"preds{testdir_name}", sample).mkdir(parents=True, exist_ok=True)

    _logger.info(f"Running predictions on {sample}")
    torch.cuda.empty_cache()

    jetdef, jet_ptcut, jet_match_dr = get_jet_config(dataset_for_sample(sample, config.dataset))

    device_type = "cuda" if isinstance(rank, int) else "cpu"
    with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
        run_predictions(
            world_size,
            rank,
            model,
            test_loader,
            sample,
            outdir,
            jetdef,
            jet_ptcut=jet_ptcut,
            jet_match_dr=jet_match_dr,
            dir_name=testdir_name,
        )
    if world_size > 1:
        dist.barrier()  # block until all workers finished executing run_predictions()


def check_checkpoint_valid_test_split(checkpoint, config: MLPFConfig):
    # A resume or test must use the same held-out split as the training run; a fine-tune starts a new run.
    if config.load_weights_only:
        return
    trained_with_split = (checkpoint.get("extra_state", {}).get("valid_loader_state_dict") or {}).get("valid_test_split", False)
    if trained_with_split and not config.valid_test_split:
        raise ValueError("The checkpoint was trained with valid_test_split; pass --valid_test_split true to test on the test half only")
    if config.valid_test_split and not trained_with_split:
        _logger.warning("valid_test_split is on, but the checkpoint was validated on every held-out event, including the test half", color="red")


def restore_checkpoint(checkpoint, model, optimizer, lr_schedule, config: MLPFConfig, weights_only=False):
    """Loads the model weights from checkpoint and, unless weights_only, the training state (optimizer, RNG, LR schedule).

    Returns the step to start training from: the one after the checkpoint's, or 1 (as for a fresh run) if weights_only.
    """
    model_module = model.module if hasattr(model, "module") else model
    drop_zero_hit_feature_columns(checkpoint, model_module)
    model_state_dict = model_module.state_dict()
    checkpoint_state_dict = checkpoint["model_state_dict"]
    if weights_only:
        model_state_dict = {key: value for key, value in model_state_dict.items() if not key.startswith(TASK_LOSS_WEIGHER_PREFIX)}
        checkpoint_state_dict = {key: value for key, value in checkpoint_state_dict.items() if not key.startswith(TASK_LOSS_WEIGHER_PREFIX)}
    else:
        current_task_state = {key for key in model_state_dict if key.startswith(TASK_LOSS_WEIGHER_PREFIX)}
        saved_task_state = {key for key in checkpoint_state_dict if key.startswith(TASK_LOSS_WEIGHER_PREFIX)}
        if current_task_state != saved_task_state:
            raise ValueError("Checkpoint task weighting differs from the current objective; use --load_weights_only true")
    missing_keys, strict = [], True
    for k in model_state_dict.keys():
        shp0 = model_state_dict[k].shape
        try:
            shp1 = checkpoint_state_dict[k].shape
        except KeyError:
            missing_keys.append(k)
            continue
        if shp0 != shp1:
            raise Exception(f"shape mismatch in {k}, {shp0}!={shp1}")

    if len(missing_keys) > 0:
        _logger.warning(f"The following parameters are missing in the checkpoint file {missing_keys}", color="red")
        if config.relaxed_load:
            _logger.warning("Optimizer checkpoint will not be loaded", color="bold")
            strict = False
        else:
            _logger.warning("Use option --relaxed-load if you insist to ignore the missing parameters")
            raise KeyError

    if weights_only:
        load_model_weights(checkpoint, model, strict, load_task_weights=False)
        _logger.info("Loaded only the model weights, starting training from step 1", color="bold")
        return 1

    start_step = checkpoint["extra_state"]["step"] + 1
    _logger.info(f"Restoring training from step {start_step}")
    ckpt_base_lrs = checkpoint["extra_state"].get("lr_schedule_state_dict", {}).get("base_lrs")
    if ckpt_base_lrs is not None and list(ckpt_base_lrs) != [config.lr]:
        _logger.warning(f"A resume continues the checkpoint's learning rate {ckpt_base_lrs[0]}, ignoring config lr {config.lr}", color="red")
    load_lr_schedule(lr_schedule, checkpoint)
    load_checkpoint(checkpoint, model, optimizer, strict)
    if config.lr_schedule == LRSchedule.WSD:
        # The optimizer holds the LR the checkpointed run scheduled for its next step. Recompute it from this run's
        # schedule: they differ when a decay is branched off a longer run.
        lr_schedule.last_epoch -= 1
        lr_schedule.step()
        _logger.info(f"WSD schedule: lr {lr_schedule.get_last_lr()[0]:.4g} for step {start_step}")
    return start_step


def restore_loader_states(loaders, checkpoint, config: MLPFConfig):
    """Restores the train and valid loader (sampler) states from checkpoint, unless config.sampler_from_scratch."""
    if config.sampler_from_scratch:
        return
    for split in ("train", "valid"):
        if f"{split}_loader_state_dict" in checkpoint["extra_state"]:
            loaders[split].load_state_dict(checkpoint["extra_state"][f"{split}_loader_state_dict"])


@record_benchmark("worker")
def run(
    rank: int | str,
    world_size: int,
    config: MLPFConfig,
    outdir: str,
    logfile: str,
    loglevel: int = logging.INFO,
):
    # per-rank log
    _configLogger("mlpf", rank, filename=f"{logfile}.{rank}", loglevel=loglevel)

    use_cuda = rank != "cpu"
    rank_index = int(rank) if isinstance(rank, int) else 0

    # All ranks initialize the same model. After DDP synchronizes parameters,
    # use rank-specific streams for stochastic layers and data workers.
    seed_everything(config.seed)
    _logger.info(f"Initializing model with seed={config.seed}; process seed={config.seed + rank_index}")

    dtype = getattr(torch, config.dtype)
    _logger.info(f"configured dtype={dtype} for autocast")

    if world_size > 1:
        # torchrun (multi-node) provides the rendezvous address; mp.spawn (single node) uses localhost
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "12355")
        # Bind each rank to its (node-local) GPU so NCCL collectives and barriers use the
        # correct device. Without device_id, barrier() falls back to the current
        # context device (0 on all ranks), which can create NCCL contexts on GPU 0.
        torch.cuda.set_device(rank_device(rank))
        dist.init_process_group(
            "nccl",
            rank=int(rank),
            world_size=world_size,
            timeout=timedelta(minutes=30),
            device_id=rank_device(rank),  # (nccl should be faster than gloo)
        )

    checkpoint_dir = Path(outdir) / "checkpoints"
    if (rank == 0) | (rank == "cpu"):
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start_step = 1
    lr_schedule = None
    checkpoint = None

    # load a pre-trained checkpoint (continue an aborted training or fine-tune)
    _logger.info("Instantiating model")
    model = MLPF(config)
    model.task_loss_weighter = make_task_loss_weighter(config.task_loss_weights.model_dump())
    _logger.info("Instantiated model")

    _logger.info(f"Moving model to device rank={rank}")
    model = model.to(rank_device(rank))
    _logger.info(f"Moved model to device rank={rank}")

    configure_model_trainable(model, config.model.trainable, True)
    optimizer = get_optimizer(model, config)
    lr_schedule = get_lr_schedule(config, optimizer, config.num_steps)

    if config.load:
        with benchmark_phase("checkpoint_load", path=str(config.load), bytes=Path(config.load).stat().st_size):
            checkpoint = torch.load(config.load, map_location=rank_device(rank))
            check_checkpoint_valid_test_split(checkpoint, config)
            inference_only = config.test and not config.train and not config.lr_find
            start_step = restore_checkpoint(
                checkpoint, model, optimizer, lr_schedule, config, weights_only=config.load_weights_only or inference_only
            )
        _logger.info(f"Loaded model weights from {config.load}", color="bold")

    if config.compile:
        _logger.info("Compiling model")
        model = torch.compile(model)

    if world_size > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        _logger.info(f"Configured model for SyncBatchNorm rank={rank}")
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank_device(rank)])
        _logger.info(f"Configured model for DistributedDataParallel rank={rank}")

    seed_everything(config.seed + rank_index)

    trainable_params, nontrainable_params, table = count_parameters(model)
    _logger.info(str(table))
    _logger.info(model)
    _logger.info(f"Trainable parameters: {trainable_params}")
    _logger.info(f"Non-trainable parameters: {nontrainable_params}")
    _logger.info(f"Total parameters: {trainable_params + nontrainable_params}")
    _logger.info(table.to_string(index=False))

    if config.train:
        if (rank == 0) or (rank == "cpu"):
            save_HPs(config, model, outdir)  # save config and hyperparameters
            _logger.info(f"Creating experiment dir {outdir}")
            _logger.info(f"Model directory {outdir}", color="bold")

        if config.comet:
            comet_experiment = create_comet_experiment(config.comet_name, comet_offline=config.comet_offline, outdir=outdir)
            if comet_experiment is not None:
                comet_experiment.set_name(f"rank_{rank}_{Path(outdir).name}")
                comet_experiment.log_parameter("run_id", Path(outdir).name)
                comet_experiment.log_parameter("world_size", world_size)
                comet_experiment.log_parameter("rank", rank)
                comet_experiment.log_parameters(config.model_dump(mode="json"), prefix="config:")
                comet_experiment.set_model_graph(model)
                comet_experiment.log_parameter(trainable_params, "trainable_params")
                comet_experiment.log_parameter(nontrainable_params, "nontrainable_params")
                comet_experiment.log_parameter(trainable_params + nontrainable_params, "total_trainable_params")
                comet_experiment.log_code("mlpf/model/training.py")
                comet_experiment.log_code("mlpf/model/mlpf.py")
                comet_experiment.log_code("mlpf/model/utils.py")
                comet_experiment.log_code("mlpf/pipeline.py")
                # save overridden config, then log to comet
                config_filename = "overridden_config.yaml"
                with open((Path(outdir) / config_filename), "w") as file:
                    yaml.dump(config.model_dump(mode="json"), file)
                comet_experiment.log_code(str(Path(outdir) / config_filename))
        else:
            comet_experiment = None

        _logger.info("Getting dataloaders")
        loaders, samplers = get_interleaved_dataloaders(
            world_size,
            rank,
            config,
            use_cuda,
            use_ray=False,
        )
        _logger.info("Got dataloaders")

        if config.load and not config.load_weights_only:
            restore_loader_states(loaders, checkpoint, config)

        for split in loaders.keys():
            _logger.info(f"loader split={split} rank={rank} len={len(loaders[split])}")

    if config.train and config.lr_find:
        from mlpf.model.lr_finder import (
            lr_range_test,  # local import: lr_finder imports this module
        )

        lr_range_test(rank, world_size, model, optimizer, loaders["train"], config, outdir, dtype=dtype, comet_experiment=comet_experiment)
    elif config.train:
        train_all_steps(
            rank,
            world_size,
            model,
            optimizer,
            loaders["train"],
            loaders["valid"],
            config.num_steps,
            config.patience,
            outdir,
            config,
            trainable=config.model.trainable,
            dtype=dtype,
            start_step=start_step,
            lr_schedule=lr_schedule,
            use_ray=False,
            checkpoint_freq=config.checkpoint_freq,
            comet_experiment=comet_experiment,
            val_freq=config.val_freq,
            checkpoint_dir=str(checkpoint_dir),
            train_sampler=samplers["train"],
            valid_sampler=samplers["valid"],
            resume_state=checkpoint["extra_state"] if checkpoint and not config.load_weights_only else None,
        )

    if not config.train and config.test:
        _logger.info("Entering test step block (train=False, test=True)")
        testdir_name = "_test"
        for sample in config.enabled_test_datasets:
            run_test(rank, world_size, config, outdir, model, sample, testdir_name, dtype)

        if (rank == 0) or (rank == "cpu"):
            for sample in config.enabled_test_datasets:
                make_plots(outdir, sample, dataset_for_sample(sample, config.dataset), testdir_name, config.ntest)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


# Run either single GPU or single-node multi-GPU using pytorch DDP
def device_agnostic_run(config: MLPFConfig, world_size, outdir, loglevel: int = logging.INFO):
    if config.lr_find:
        logfile = f"{outdir}/lr_find.log"
    elif config.train:
        logfile = f"{outdir}/train.log"
    else:
        logfile = f"{outdir}/test.log"
    if "LOCAL_RANK" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        # Launched by torchrun (one process per GPU, possibly over several nodes): this process is a single rank
        # and the world size comes from torchrun, not from --gpus. Every rank logs to {logfile}.{rank}, rank 0 also to logfile.
        rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        if rank == 0:
            _configLogger("mlpf", 0, filename=logfile, loglevel=loglevel)
        _logger.info(
            f"torchrun: rank {rank}/{world_size} on {os.uname().nodename} gpu {os.environ['LOCAL_RANK']}",
            color="purple",
        )
        run(rank, world_size, config, outdir, logfile, loglevel)
        return

    _configLogger("mlpf", 0, filename=logfile, loglevel=loglevel)

    if config.gpus:
        assert (
            world_size <= torch.cuda.device_count()
        ), f"--gpus is too high (specified {world_size} gpus but only {torch.cuda.device_count()} gpus are available)"

        torch.cuda.empty_cache()
        if world_size > 1:
            _logger.info(
                f"Will use torch.nn.parallel.DistributedDataParallel() and {world_size} gpus",
                color="purple",
            )
            for rank in range(world_size):
                _logger.info(torch.cuda.get_device_name(rank), color="purple")

            _logger.info("Spawning DDP processes")
            mp.spawn(
                run,
                args=(world_size, config, outdir, logfile, loglevel),
                nprocs=world_size,
                join=True,
            )
        elif world_size == 1:
            rank = 0
            _logger.info(
                f"Will use single-gpu: {torch.cuda.get_device_name(rank)}",
                color="purple",
            )
            _logger.info(f"Calling run(rank={rank}, world_size={world_size}, ...)")
            run(rank, world_size, config, outdir, logfile, loglevel)

    else:
        rank = "cpu"
        _logger.info("Will use cpu", color="purple")
        run(rank, world_size, config, outdir, logfile, loglevel)
