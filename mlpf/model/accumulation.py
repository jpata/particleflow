"""Loss denominators for one optimizer update split across devices and passes."""

import torch
from torch import nn

from mlpf.conf import OutputMode, Y_FEATURES
from mlpf.model.losses import REGRESSION_FEATURES
from mlpf.model.set_losses import _origin_excluded


def validate_accumulation_model(model):
    if any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules()):
        raise ValueError("Effective-batch accumulation does not support batch normalization")
    if model.output_mode == OutputMode.SET:
        decoder = model.config.set_decoder
        unsupported = (
            "hit_grouping_detector_balanced",
            "hit_grouping_tracker_particle_balanced",
            "tracker_overlap_loss_weight",
            "tracker_geometry_loss_weight",
            "tracker_curvature_loss_weight",
        )
        enabled = [name for name in unsupported if getattr(decoder, name)]
        if enabled:
            raise ValueError(f"Effective-batch accumulation does not support these set losses: {', '.join(enabled)}")


def _hit_weight_sum(batch, decoder):
    """All truth targets must fit in the decoder, so ownership weights are known before matching."""
    pn_index = Y_FEATURES.index("particle_number")
    weight = 0.0
    for i, mask in enumerate(batch.mask):
        hit_pn = batch.ytarget[i, mask, pn_index].long()
        target_pn = batch.ytarget_set[i, batch.target_mask[i], pn_index].long()
        owned = (hit_pn > 0) & torch.isin(hit_pn, target_pn)
        supervised = mask.sum().item()
        excluded = _origin_excluded(batch, i, mask, decoder.hit_grouping_origins)
        if excluded is not None:
            owned &= ~excluded
            if decoder.hit_grouping_excluded_as == "ignore":
                supervised -= excluded.sum().item()
        foreground = owned.sum().item()
        weight += foreground + decoder.hit_grouping_background_weight * (supervised - foreground)
    return weight


def _denominators(batch, model):
    if model.output_mode == OutputMode.SET:
        decoder = model.config.set_decoder
        events = batch.X.shape[0]
        matched = batch.target_mask.sum().item()
        slots = events * decoder.num_slots
        presence = matched + decoder.no_object_weight * (slots - matched)
        hit_weight = _hit_weight_sum(batch, decoder) if decoder.hit_grouping else 0.0
        return (presence, matched, matched, events, hit_weight)
    mask = batch.mask
    elements = mask.sum().item()
    particles = (mask & (batch.ytarget[..., 0] != 0)).sum().item()
    return (elements, elements, particles, batch.X.shape[0], 0.0)


def effective_batch_loss_scales(batches, model, device, world_size):
    """Convert each local mean into its contribution to the globally normalized loss.

    DDP averages rank gradients, so multiply each contribution by the world size.
    Count on the host before forward so only one microbatch's graph is live.
    """
    counts = [_denominators(batch, model) for batch in batches]
    totals = torch.tensor([sum(column) for column in zip(*counts)], device=device, dtype=torch.float64)
    if world_size > 1:
        torch.distributed.all_reduce(totals)
    global_presence, global_pid, global_reg, global_events, global_hit = totals.tolist()
    for presence, pid, reg, events, hit in counts:
        # Regression and hit grouping clamp their own local normalizers to one.
        # For a zero-particle set microbatch the corresponding numerator is zero.
        reg = max(reg, 1.0) if model.output_mode != OutputMode.SET else reg
        yield {
            "Classification_binary": world_size * presence / (global_presence or 1.0),
            "Classification": world_size * pid / (global_pid or 1.0),
            **{f"Regression_{name}": world_size * reg / max(global_reg, 1.0) for name in REGRESSION_FEATURES},
            "Cardinality": world_size * events / global_events,
            "EventConsistency": world_size * events / global_events,
            "HitGrouping": world_size * max(hit, 1.0) / max(global_hit, 1.0),
        }
