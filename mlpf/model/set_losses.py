import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from mlpf.conf import Y_FEATURES
from mlpf.data.full_targets import LABEL_FEATURES
from mlpf.logger import _logger
from mlpf.model.losses import LOSS_TASKS, REGRESSION_FEATURES, scale_loss_terms


@dataclass(frozen=True)
class SetMatcherWeights:
    presence: float = 1.0
    pid: float = 1.0
    geometry: float = 1.0
    pt: float = 1.0
    energy: float = 0.0
    dr_scale: float = 0.1
    log_pt_scale: float = math.log(2.0)
    log_energy_scale: float = math.log(2.0)


def _pairwise_matching_cost(target, prediction, weights):
    """Return the detached matching cost, [num_slots, num_targets] or batched [events, num_slots, num_targets]."""

    target_cls = target["cls_id"].long()
    presence_cost = -F.log_softmax(prediction["cls_binary"].float(), dim=-1)[..., 1:2]
    pid_log_prob = -F.log_softmax(prediction["cls_id_onehot"].float(), dim=-1)
    # [..., slots, classes] gathered at each target's class -> [..., slots, targets]
    pid_cost = pid_log_prob.gather(-1, target_cls.unsqueeze(-2).expand(*pid_log_prob.shape[:-1], target_cls.shape[-1]))

    pred_phi = torch.atan2(prediction["sin_phi"].float(), prediction["cos_phi"].float())
    target_phi = torch.atan2(target["sin_phi"].float(), target["cos_phi"].float())
    delta_phi = pred_phi[..., :, None] - target_phi[..., None, :]
    delta_phi = torch.atan2(torch.sin(delta_phi), torch.cos(delta_phi))
    delta_eta = prediction["eta"].float()[..., :, None] - target["eta"].float()[..., None, :]
    delta_r = torch.sqrt(delta_eta.square() + delta_phi.square() + 1e-12)

    log_pt_cost = torch.abs(prediction["pt"].float()[..., :, None] - target["pt"].float()[..., None, :])
    log_energy_cost = torch.abs(prediction["energy"].float()[..., :, None] - target["energy"].float()[..., None, :])

    return (
        weights.presence * presence_cost
        + weights.pid * pid_cost
        + weights.geometry * delta_r / weights.dr_scale
        + weights.pt * log_pt_cost / weights.log_pt_scale
        + weights.energy * log_energy_cost / weights.log_energy_scale
    ).detach()


def _nonfinite_field_summary(values, keys):
    failures = []
    for key in keys:
        tensor = values[key].detach().float().cpu()
        bad = ~torch.isfinite(tensor)
        if bad.any():
            first = tuple(bad.nonzero()[0].tolist())
            failures.append(f"{key}: count={int(bad.sum())}, first_index={first}, value={tensor[first].item()}")
    return "; ".join(failures) if failures else "none"


def _flat_matches(matches, device):
    """Flat (batch_index, slot_index, target_index) of a per-event match list."""
    batch_index = [torch.full_like(slots, event_idx) for event_idx, (slots, _) in enumerate(matches)]
    if not batch_index:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty
    batch_index = torch.cat(batch_index).to(device)
    slot_index = torch.cat([slots for slots, _ in matches]).to(device)
    target_index = torch.cat([targets for _, targets in matches]).to(device)
    return batch_index, slot_index, target_index


# Cap on the threads matching one batch: each rank shares its CPUs with the dataloader workers.
MAX_MATCH_THREADS = 8


def hungarian_match(targets, predictions, target_mask, weights=None):
    """Match particle slots to targets independently for each event."""

    weights = weights or SetMatcherWeights()
    num_events, num_slots = predictions["cls_binary"].shape[:2]
    device = predictions["cls_binary"].device
    mask = target_mask.bool().cpu()
    counts = mask.sum(dim=1)
    # Batching relies on the padding: each event's valid targets are its first rows.
    not_prefix = (mask != (torch.arange(mask.shape[1]) < counts[:, None])).any(dim=1)
    if not_prefix.any():
        raise ValueError(f"Event {not_prefix.nonzero()[0].item()} has padded target rows before valid ones")
    num_targets = counts.tolist()
    for event_idx, count in enumerate(num_targets):
        if count > num_slots:
            raise ValueError(f"Event {event_idx} has {count} targets but the decoder has only {num_slots} slots")
    max_targets = max(num_targets, default=0)
    empty = torch.empty(0, dtype=torch.long, device=device)
    if max_targets == 0:
        return [(empty, empty)] * num_events

    first_targets = {key: value[:, :max_targets] for key, value in targets.items()}
    cost = _pairwise_matching_cost(first_targets, predictions, weights).float().cpu().numpy()

    event_costs = []
    for event_idx, count in enumerate(num_targets):
        if count == 0:
            continue
        event_cost = cost[event_idx, :, :count]
        # numpy, not torch: torch's multi-threaded CPU kernels contend with the dataloader workers for the rank's CPUs.
        if not np.isfinite(event_cost).all():
            bad_cost = ~torch.isfinite(torch.from_numpy(event_cost))
            slot_idx, target_idx = bad_cost.nonzero()[0].tolist()
            event_targets = {key: value[event_idx, :count] for key, value in targets.items()}
            event_predictions = {key: value[event_idx] for key, value in predictions.items()}
            prediction_fields = _nonfinite_field_summary(
                event_predictions, ("cls_binary", "cls_id_onehot", "eta", "sin_phi", "cos_phi", "pt", "energy")
            )
            target_fields = _nonfinite_field_summary(event_targets, ("eta", "sin_phi", "cos_phi", "pt", "energy"))
            raise ValueError(
                f"Non-finite Hungarian matching cost in event {event_idx}: "
                f"{int(bad_cost.sum())} invalid entries; first at slot {slot_idx}, "
                f"target {target_idx}, value={event_cost[slot_idx, target_idx]}; "
                f"prediction fields: {prediction_fields}; target fields: {target_fields}"
            )
        event_costs.append(event_cost)

    # scipy releases the GIL in linear_sum_assignment, so the events are solved in parallel threads.
    num_threads = min(len(event_costs), MAX_MATCH_THREADS)
    if num_threads > 1:
        with ThreadPoolExecutor(num_threads) as pool:
            assignments = list(pool.map(linear_sum_assignment, event_costs))
    else:
        assignments = [linear_sum_assignment(event_cost) for event_cost in event_costs]
    slot_parts = [torch.as_tensor(slots, dtype=torch.long) for slots, _ in assignments]
    target_parts = [torch.as_tensor(targets, dtype=torch.long) for _, targets in assignments]

    # One host-to-device copy for all events; the per-event pairs are views into it.
    lengths = [len(part) for part in slot_parts]
    flat = torch.stack([torch.cat(slot_parts), torch.cat(target_parts)]).to(device)
    slot_views = iter(flat[0].split(lengths))
    target_views = iter(flat[1].split(lengths))
    pairs = []
    for count in num_targets:
        pairs.append((next(slot_views), next(target_views)) if count else (empty, empty))
    return pairs


def set_event_loss(
    targets,
    predictions,
    target_mask,
    regression_weights,
    matcher_weights=None,
    no_object_weight=1.0,
    cardinality_loss_weight=0.0,
    matches=None,
    momentum_loss="mse",
    momentum_huber_delta=0.2,
):
    """Permutation-invariant particle-set loss for a padded event batch."""

    if matches is None:
        matches = hungarian_match(targets, predictions, target_mask, matcher_weights)
    batch_index, slot_index, target_index = _flat_matches(matches, predictions["cls_binary"].device)
    num_matched = sum(len(slots) for slots, _ in matches)
    device = predictions["cls_binary"].device
    presence_targets = torch.zeros(predictions["cls_binary"].shape[:2], dtype=torch.long, device=device)
    presence_targets[batch_index, slot_index] = 1

    # Form non-unit class weights in FP32 rather than rounding them to the
    # prediction dtype before cross-entropy/autocast.
    presence_logits = predictions["cls_binary"].float()
    presence_class_weights = presence_logits.new_tensor([no_object_weight, 1.0])
    losses = {
        "Classification_binary": F.cross_entropy(
            presence_logits.reshape(-1, 2),
            presence_targets.reshape(-1),
            weight=presence_class_weights,
        )
    }
    if cardinality_loss_weight > 0:
        predicted_count = F.softmax(predictions["cls_binary"].float(), dim=-1)[..., 1].sum(dim=1)
        target_count = target_mask.sum(dim=1).to(dtype=predicted_count.dtype)
        losses["Cardinality"] = cardinality_loss_weight * F.smooth_l1_loss(predicted_count, target_count)

    if num_matched == 0:
        # Keep every set-output head in the autograd graph even for a batch with
        # no target particles. This produces zero gradients for PID and momentum
        # rather than making their parameters unused under DDP.
        output_keys = ("cls_binary", "cls_id_onehot", *REGRESSION_FEATURES)
        zero = sum(predictions[key].sum() * 0.0 for key in output_keys)
        losses["Classification"] = zero
        for feature in REGRESSION_FEATURES:
            losses[f"Regression_{feature}"] = zero
        return losses, matches

    matched_predictions = {key: predictions[key][batch_index, slot_index] for key in ("cls_id_onehot", *REGRESSION_FEATURES)}
    matched_targets = {key: targets[key][batch_index, target_index] for key in ("cls_id", *REGRESSION_FEATURES)}
    losses["Classification"] = F.cross_entropy(matched_predictions["cls_id_onehot"], matched_targets["cls_id"])

    sqrt_target_pt = torch.sqrt(torch.exp(matched_targets["pt"].float()).clamp_min(1e-6))
    for feature in REGRESSION_FEATURES:
        prediction = torch.nan_to_num(matched_predictions[feature].float())
        target = matched_targets[feature].float()
        if feature in ("pt", "energy") and momentum_loss == "huber":
            # Match MSE's quadratic scale for small residuals while limiting
            # the influence of large log-momentum residuals.
            error = 2.0 * F.huber_loss(prediction, target, reduction="none", delta=momentum_huber_delta)
        else:
            error = F.mse_loss(prediction, target, reduction="none")
        per_particle = regression_weights[feature] * error
        losses[f"Regression_{feature}"] = (per_particle * sqrt_target_pt).sum() / num_matched
    return losses, matches


def set_decoder_losses(
    targets,
    predictions,
    target_mask,
    regression_weights,
    *,
    matcher_weights=None,
    no_object_weight=1.0,
    cardinality_loss_weight=0.0,
    auxiliary_predictions=None,
    auxiliary_loss_weight=0.0,
    momentum_loss="mse",
    momentum_huber_delta=0.2,
):
    """Return final losses and scaled mean auxiliary losses, sharing the final assignment."""
    event_loss_kwargs = {
        "matcher_weights": matcher_weights,
        "no_object_weight": no_object_weight,
        "cardinality_loss_weight": cardinality_loss_weight,
        "momentum_loss": momentum_loss,
        "momentum_huber_delta": momentum_huber_delta,
    }
    final_losses, matches = set_event_loss(targets, predictions, target_mask, regression_weights, **event_loss_kwargs)
    if not auxiliary_predictions or auxiliary_loss_weight <= 0:
        return final_losses, {}, matches

    layer_losses = [
        set_event_loss(targets, auxiliary, target_mask, regression_weights, matches=matches, **event_loss_kwargs)[0]
        for auxiliary in auxiliary_predictions
    ]
    auxiliary_losses = {name: auxiliary_loss_weight * torch.stack([layer[name] for layer in layer_losses]).mean() for name in layer_losses[0]}
    return final_losses, auxiliary_losses, matches


def famo_set_task_losses(final_losses, auxiliary_losses):
    """Combine the seven supervised terms without the fixed regularizers."""
    return {task: final_losses[task] + auxiliary_losses[task] if auxiliary_losses else final_losses[task] for task in LOSS_TASKS}


def set_mlpf_loss(
    targets,
    predictions,
    batch,
    regression_weights,
    task_loss_weighter=None,
    matcher_weights=None,
    no_object_weight=1.0,
    cardinality_loss_weight=0.0,
    auxiliary_predictions=None,
    auxiliary_loss_weight=0.0,
    momentum_loss="mse",
    momentum_huber_delta=0.2,
    hit_grouping=None,
    hit_grouping_loss_weight=0.0,
    hit_grouping_chunk_size=1024,
    hit_grouping_background_weight=0.1,
    hit_grouping_detector_balanced=False,
    hit_grouping_tracker_particle_balanced=False,
    hit_grouping_origins=None,
    hit_grouping_excluded_as="ignore",
    tracker_overlap_loss_weight=0.0,
    tracker_geometry_loss_weight=0.0,
    tracker_curvature_loss_weight=0.0,
    tracker_loss_max_hits=64,
    tracker_group_magnetic_field=2.0,
    event_consistency_loss_weight=0.0,
    hit_grouping_checkpointing=True,
    loss_scales=None,
):
    """Compute the set-prediction objective with the standard task names."""

    if batch.target_mask is None:
        raise ValueError("Set prediction requires batch.ytarget_set and batch.target_mask")

    effective_regression_weights = regression_weights if task_loss_weighter is None else {feature: 1.0 for feature in REGRESSION_FEATURES}
    losses, auxiliary_losses, matches = set_decoder_losses(
        targets,
        predictions,
        batch.target_mask,
        effective_regression_weights,
        matcher_weights=matcher_weights,
        no_object_weight=no_object_weight,
        cardinality_loss_weight=cardinality_loss_weight,
        auxiliary_predictions=auxiliary_predictions,
        auxiliary_loss_weight=auxiliary_loss_weight,
        momentum_loss=momentum_loss,
        momentum_huber_delta=momentum_huber_delta,
    )
    losses = scale_loss_terms(losses, loss_scales)
    auxiliary_losses = scale_loss_terms(auxiliary_losses, loss_scales)
    if task_loss_weighter is None:
        loss_opt = sum(losses[task] for task in LOSS_TASKS)
        diagnostics = None
    else:
        # FAMO measures the same final-plus-auxiliary objective it optimizes.
        loss_opt, diagnostics = task_loss_weighter(famo_set_task_losses(losses, auxiliary_losses))

    if "Cardinality" in losses:
        loss_opt = loss_opt + losses["Cardinality"]

    if hit_grouping is not None:
        grouping_loss = hit_grouping_loss(
            hit_grouping,
            batch,
            matches,
            chunk_size=hit_grouping_chunk_size,
            background_weight=hit_grouping_background_weight,
            detector_balanced=hit_grouping_detector_balanced,
            tracker_particle_balanced=hit_grouping_tracker_particle_balanced,
            origins=hit_grouping_origins,
            excluded_as=hit_grouping_excluded_as,
            activation_checkpointing=hit_grouping_checkpointing,
        )
        losses["HitGrouping"] = hit_grouping_loss_weight * grouping_loss
        if loss_scales is not None:
            losses["HitGrouping"] = losses["HitGrouping"] * loss_scales["HitGrouping"]
        loss_opt = loss_opt + losses["HitGrouping"]

    if tracker_overlap_loss_weight > 0:
        if hit_grouping is None:
            raise ValueError("tracker overlap loss requires learned hit grouping")
        overlap = tracker_overlap_loss(hit_grouping, batch, matches, chunk_size=hit_grouping_chunk_size)
        losses["TrackerOverlap"] = tracker_overlap_loss_weight * overlap["loss"]
        loss_opt = loss_opt + losses["TrackerOverlap"]
        losses["TrackerOverlapCount"] = overlap["count"]
        losses["TrackerSoftPurity"] = overlap["purity"]
        losses["TrackerSoftCompleteness"] = overlap["completeness"]

    if tracker_geometry_loss_weight > 0 or tracker_curvature_loss_weight > 0:
        from mlpf.model.tracker_fit_loss import tracker_fit_losses

        if hit_grouping is None:
            raise ValueError("Tracker fit supervision requires learned hit grouping")
        fit_losses = tracker_fit_losses(
            hit_grouping,
            batch,
            matches,
            magnetic_field=tracker_group_magnetic_field,
            max_hits=tracker_loss_max_hits,
            chunk_size=hit_grouping_chunk_size,
        )
        for name, weight in (("TrackerGeometry", tracker_geometry_loss_weight), ("TrackerCurvature", tracker_curvature_loss_weight)):
            losses[name] = weight * fit_losses[name]
            loss_opt = loss_opt + losses[name]
        for name in ("TrackerGeometryCount", "TrackerCurvatureCount", "TrackerCandidateCount"):
            losses[name] = fit_losses[name]

    if event_consistency_loss_weight > 0:
        losses["EventConsistency"] = event_consistency_loss_weight * event_consistency_loss(targets, predictions, batch.target_mask)
        if loss_scales is not None:
            losses["EventConsistency"] = losses["EventConsistency"] * loss_scales["EventConsistency"]
        loss_opt = loss_opt + losses["EventConsistency"]

    if auxiliary_losses:
        if diagnostics is None:
            auxiliary_task_loss = sum(auxiliary_losses[task] for task in LOSS_TASKS)
        else:
            weights = task_loss_weighter.task_weights(diagnostics["weight"])
            auxiliary_task_loss = sum(weights[task] * auxiliary_losses[task] for task in LOSS_TASKS)
        auxiliary_cardinality = auxiliary_losses.get("Cardinality", 0.0)
        losses["Auxiliary"] = auxiliary_task_loss + auxiliary_cardinality
        # The FAMO objective already includes the auxiliary task losses.
        loss_opt = loss_opt + (auxiliary_cardinality if diagnostics is not None else losses["Auxiliary"])

    losses["Total"] = loss_opt
    if not torch.isfinite(loss_opt):
        _logger.error(predictions)
        _logger.error(losses)
        raise RuntimeError("Set-prediction loss became non-finite")

    detached_losses = {key: value.detach() for key, value in losses.items()}
    if diagnostics is not None:
        diagnostics = {name: {task: value.detach() for task, value in values.items()} for name, values in diagnostics.items()}
    return loss_opt, detached_losses, diagnostics


def _grouping_targets(batch, event_idx, match, num_slots):
    """Full-hit labels and charged truth slots, independent of model selection."""
    slot_indices, target_indices = match
    pn_index = Y_FEATURES.index("particle_number")
    targets = batch.ytarget_set[event_idx, batch.target_mask[event_idx]]
    matched_pn = targets[target_indices, pn_index].long()
    sorted_pn, order = matched_pn.sort()
    sorted_slots = slot_indices[order]
    hit_pn = batch.ytarget[event_idx, batch.mask[event_idx].bool(), pn_index].long()
    labels = torch.full_like(hit_pn, num_slots)
    if sorted_pn.numel():
        position = torch.searchsorted(sorted_pn.contiguous(), hit_pn.contiguous()).clamp_max(sorted_pn.numel() - 1)
        owned = (hit_pn > 0) & (sorted_pn[position] == hit_pn)
        labels[owned] = sorted_slots[position[owned]]
    cls = targets[target_indices, 0].long()
    charged = torch.zeros(num_slots, dtype=torch.bool, device=labels.device)
    charged[slot_indices] = (cls == 1) | (cls == 4) | (cls == 5)
    return labels, charged


def _origin_excluded(batch, event_idx, hit_mask, origins):
    """Labelled elements whose truth origin is not among ``origins`` (full datasets only)."""
    if origins is None:
        return None
    if getattr(batch, "ylabel", None) is None:
        raise ValueError("hit_grouping_origins requires a full dataset with per-element ylabel truth labels")
    labels = batch.ylabel[event_idx, hit_mask]
    owned = labels[:, LABEL_FEATURES.index("particle_number")] > 0
    origin = labels[:, LABEL_FEATURES.index("origin")].long()
    allowed = torch.as_tensor(list(origins), device=origin.device, dtype=origin.dtype)
    return owned & ~torch.isin(origin, allowed)


def _batched_grouping_targets(batch, matches, num_slots):
    """``_grouping_targets`` for every event at once: ``[events, elements]`` labels and ``[events, slots]`` charge.

    Padded elements are labelled background. Each element takes the slot matched
    to the target with its particle number; particle numbers are assumed unique
    among an event's matched targets.
    """
    device = batch.ytarget.device
    pn_index = Y_FEATURES.index("particle_number")
    batch_size, num_elements = batch.mask.shape
    hit_mask = batch.mask.bool()
    target_mask = batch.target_mask.bool()
    num_targets = target_mask.shape[1]
    hit_pn = batch.ytarget[..., pn_index].long()
    labels = torch.full((batch_size, num_elements), num_slots, dtype=torch.long, device=device)
    owned = torch.zeros_like(hit_mask)
    charged = torch.zeros((batch_size, num_slots), dtype=torch.bool, device=device)
    event_index, slot_index, target_index = _flat_matches(matches, device)
    if num_targets == 0 or event_index.numel() == 0:
        return labels, charged, owned
    # Matches index the valid targets of each event; map them to padded rows.
    padded_rows = torch.argsort((~target_mask).to(torch.int8), dim=1, stable=True)
    target_row = padded_rows[event_index, target_index]
    sentinel = torch.iinfo(torch.long).max
    matched_pn = torch.full((batch_size, num_targets), sentinel, dtype=torch.long, device=device)
    matched_slot = torch.full((batch_size, num_targets), num_slots, dtype=torch.long, device=device)
    target_pn = batch.ytarget_set[..., pn_index].long()
    matched_pn[event_index, target_row] = target_pn[event_index, target_row]
    matched_slot[event_index, target_row] = slot_index
    sorted_pn, order = matched_pn.sort(dim=1, stable=True)
    sorted_slots = matched_slot.gather(1, order)
    position = torch.searchsorted(sorted_pn, hit_pn.contiguous()).clamp_max(num_targets - 1)
    owned = hit_mask & (hit_pn > 0) & (sorted_pn.gather(1, position) == hit_pn)
    labels = torch.where(owned, sorted_slots.gather(1, position), labels)
    cls = batch.ytarget_set[event_index, target_row, 0].long()
    charged[event_index, slot_index] = (cls == 1) | (cls == 4) | (cls == 5)
    return labels, charged, owned


def hit_grouping_loss(
    grouping,
    batch,
    matches,
    chunk_size=1024,
    background_weight=0.1,
    detector_balanced=False,
    tracker_particle_balanced=False,
    origins=None,
    excluded_as="ignore",
    activation_checkpointing=True,
):
    """Supervise event-local hit ownership without a dense hit-pair matrix.

    With ``origins`` (full datasets), a particle's elements whose truth origin is not
    listed are either ignored or supervised as background (``excluded_as``).

    All events are processed together, chunked along the padded element axis;
    padded elements carry zero weight.
    """
    hit_keys, slot_keys, background = grouping
    num_slots = slot_keys.shape[1]
    total = hit_keys.sum() * 0.0 + slot_keys.sum() * 0.0 + background.sum() * 0.0
    hit_mask = batch.mask.bool()
    labels, charged, owned = _batched_grouping_targets(batch, matches, num_slots)
    excluded = None
    if origins is not None:
        if getattr(batch, "ylabel", None) is None:
            raise ValueError("hit_grouping_origins requires a full dataset with per-element ylabel truth labels")
        label_owned = batch.ylabel[..., LABEL_FEATURES.index("particle_number")] > 0
        origin = batch.ylabel[..., LABEL_FEATURES.index("origin")].long()
        allowed = torch.as_tensor(list(origins), device=origin.device, dtype=origin.dtype)
        excluded = label_owned & ~torch.isin(origin, allowed)
        if excluded_as == "background":
            labels = torch.where(excluded, torch.full_like(labels, num_slots), labels)
    hit_weights = torch.where(labels == num_slots, background_weight, 1.0)
    if excluded is not None and excluded_as == "ignore":
        hit_weights = torch.where(excluded, torch.zeros_like(hit_weights), hit_weights)
    hit_weights = torch.where(hit_mask, hit_weights, torch.zeros_like(hit_weights))
    weight_sum = hit_weights.sum()
    detector = batch.X[..., 0]
    if tracker_particle_balanced:
        clamped = labels.clamp_max(num_slots - 1)
        selected = hit_mask & (detector == 1) & (labels < num_slots) & charged.gather(1, clamped)
        counts = torch.zeros_like(charged, dtype=torch.long).scatter_add_(1, clamped, selected.long())
        tracker_total = selected.sum().float()
        track_total = (counts > 0).sum().float()
        # Redistribute the original charged-tracker foreground weight, keeping
        # its total unchanged. Calorimeter/background weights stay unchanged.
        per_track = tracker_total / track_total.clamp_min(1)
        hit_weights = torch.where(selected, per_track / counts.gather(1, clamped).clamp_min(1), hit_weights)
    if detector_balanced:
        # Denominators over the batch, including background with its usual
        # weight; average only detector types present here.
        weights = torch.where(owned, 1.0, background_weight)
        detector_denominators = torch.stack([torch.where(hit_mask & (detector == kind), weights, 0.0).sum() for kind in (1, 2)]).to(hit_keys.dtype)
        inverse = detector_denominators.clamp_min(1e-8).reciprocal()
        normalization = torch.where(detector == 1, inverse[0], torch.where(detector == 2, inverse[1], 0.0))
        hit_weights = hit_weights * normalization / (detector_denominators > 0).sum().clamp_min(1)
    # Padded elements may hold arbitrary embeddings; keep their zero-weight terms finite.
    hit_keys = torch.where(hit_mask[..., None], hit_keys, torch.zeros_like(hit_keys))
    background = torch.where(hit_mask[..., None], background, torch.zeros_like(background))

    def chunk_loss(keys, slots, bg, targets, weights):
        scores = torch.cat([10.0 * torch.matmul(keys, slots.transpose(1, 2)), bg], dim=-1)
        per_hit = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="none")
        return (per_hit * weights.flatten()).sum()

    for start in range(0, hit_keys.shape[1], chunk_size):
        chunk = slice(start, start + chunk_size)
        args = (hit_keys[:, chunk], slot_keys, background[:, chunk], labels[:, chunk], hit_weights[:, chunk])
        if activation_checkpointing and torch.is_grad_enabled() and (args[0].requires_grad or slot_keys.requires_grad or args[2].requires_grad):
            # Reentrant checkpointing discards the chunk's CE activations;
            # non-reentrant checkpointing retains them and grows as hits * slots.
            part = checkpoint(chunk_loss, *args, use_reentrant=True)
        else:
            part = chunk_loss(*args)
        total = total + part
    return total if detector_balanced else total / weight_sum.clamp_min(1.0)


def tracker_overlap_loss(grouping, batch, matches, chunk_size=1024):
    """Mean charged-track soft Dice over full slot-plus-background probabilities.

    All valid tracker hits contribute to predicted mass, including background and
    hits belonging to other particles. Eligibility depends only on truth support.
    Chunk checkpointing retains O(chunks * slots) reductions, not O(hits * slots)
    softmax activations. Reductions and probabilities remain FP32 under autocast.
    """
    hit_keys, slot_keys, background = grouping
    num_slots = slot_keys.shape[1]
    with torch.autocast(device_type=hit_keys.device.type, enabled=False):
        zero = (hit_keys.float().sum() + slot_keys.float().sum() + background.float().sum()) * 0
        total, purity, completeness = zero, zero, zero
        count = zero.detach().clone()
        for event_idx, match in enumerate(matches):
            labels, charged = _grouping_targets(batch, event_idx, match, num_slots)
            tracker = batch.X[event_idx, batch.mask[event_idx].bool(), 0] == 1
            truth_labels = labels[tracker]
            truth_count = torch.bincount(truth_labels, minlength=num_slots + 1)[:num_slots].float()
            eligible = charged & (truth_count > 0)
            keys = hit_keys[event_idx, batch.mask[event_idx].bool()][tracker]
            bg = background[event_idx, batch.mask[event_idx].bool()][tracker]
            tp = zero + torch.zeros(num_slots, device=hit_keys.device)
            mass = zero + torch.zeros_like(tp)

            def chunk_sums(k, s, b, lab):
                with torch.autocast(device_type=k.device.type, enabled=False):
                    probabilities = torch.cat([10.0 * (k.float() @ s.float().T), b.float()], -1).softmax(-1)[:, :num_slots]
                    owned = lab < num_slots
                    correct = probabilities[owned].gather(1, lab[owned, None]).squeeze(1)
                    true_mass = probabilities.new_zeros(num_slots).index_add(0, lab[owned], correct)
                    return true_mass, probabilities.sum(0)

            for kc, bc, lc in zip(keys.split(chunk_size), bg.split(chunk_size), truth_labels.split(chunk_size)):
                if torch.is_grad_enabled() and any(v.requires_grad for v in (kc, slot_keys, bc)):
                    tpc, mc = checkpoint(chunk_sums, kc, slot_keys[event_idx], bc, lc, use_reentrant=True)
                else:
                    tpc, mc = chunk_sums(kc, slot_keys[event_idx], bc, lc)
                tp, mass = tp + tpc, mass + mc
            dice = (2 * tp + 1e-6) / (truth_count + mass + 1e-6)
            total = total + (1 - dice[eligible]).sum()
            purity = purity + (tp / mass.clamp_min(1e-8))[eligible].sum()
            completeness = completeness + (tp / truth_count.clamp_min(1))[eligible].sum()
            count = count + eligible.sum()
        denominator = count.clamp_min(1)
        return {"loss": total / denominator, "count": count, "purity": purity / denominator, "completeness": completeness / denominator}


def event_consistency_loss(targets, predictions, target_mask):
    """Soft-presence visible momentum/energy closure relative to target sums.

    Each residual is divided by the true scalar momentum or energy sum (floor
    1 GeV). The event momentum need not be zero. Only final slots participate.
    """

    def physical(collection):
        pt = collection["pt"].float().clamp(-20, 20).exp()
        eta = collection["eta"].float().clamp(-10, 10)
        phi = torch.atan2(collection["sin_phi"].float(), collection["cos_phi"].float())
        p3 = torch.stack((pt * phi.cos(), pt * phi.sin(), pt * eta.sinh()), dim=-1)
        energy = collection["energy"].float().clamp(-20, 20).exp()
        return p3, energy

    truth_p, truth_e = physical(targets)
    pred_p, pred_e = physical(predictions)
    mask = target_mask.float()
    presence = predictions["cls_binary"].float().softmax(-1)[..., 1]
    p_scale = (truth_p.norm(dim=-1) * mask).sum(1).clamp_min(1)
    e_scale = (truth_e * mask).sum(1).clamp_min(1)
    dp = ((pred_p * presence[..., None]).sum(1) - (truth_p * mask[..., None]).sum(1)) / p_scale[:, None]
    de = ((pred_e * presence).sum(1) - (truth_e * mask).sum(1)) / e_scale
    return F.smooth_l1_loss(dp, torch.zeros_like(dp)) + F.smooth_l1_loss(de, torch.zeros_like(de))
