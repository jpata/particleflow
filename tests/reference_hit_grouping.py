"""Frozen copy of the per-event hit-grouping implementation, used as a reference by equivalence tests."""

import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from mlpf.conf import Y_FEATURES
from mlpf.model.set_losses import _grouping_targets, _origin_excluded
from mlpf.model.tracker_group_readout import tracker_group_geometry
from mlpf.model.tracker_momentum_readout import GEOMETRY_DIM, RADIAL_BINS, association_weights


def legacy_pool_hit_associations(memory, memory_mask, features, grouping, num_slots, chunk_size, topk, temperature, sparse, tracker_summary=False):
    """Detector-wise weighted means and optional tracker radial geometry summaries."""
    hit_keys, slot_keys, background = grouping
    width = memory.shape[-1]
    all_summaries, all_tracker = [], []
    with torch.autocast(device_type=memory.device.type, enabled=False):
        for event in range(len(memory)):
            # A connected zero also keeps empty-event DDP parameter usage valid.
            zero = (memory[event].float().sum() + hit_keys[event].sum() + slot_keys[event].sum() + background[event].sum()) * 0
            pooled = torch.zeros(num_slots * 2, width, device=memory.device) + zero
            counts = torch.zeros(num_slots * 2, device=memory.device) + zero
            energy = torch.zeros_like(counts) + zero
            geom = torch.zeros(num_slots * RADIAL_BINS, GEOMETRY_DIM, device=memory.device) + zero
            geom_counts = torch.zeros(num_slots * RADIAL_BINS, device=memory.device) + zero
            indices = torch.nonzero(memory_mask[event], as_tuple=True)[0]
            for idx in indices.split(chunk_size):
                if not len(idx):
                    continue
                dest, weights = association_weights(hit_keys[event, idx], slot_keys[event], background[event, idx], topk, temperature, sparse)
                detector = (features[event, idx, 0] == 2).long()
                emb = memory[event, idx].float()
                deposit = features[event, idx, 5].float().clamp_min(0)
                if tracker_summary:
                    xyz = features[event, idx, 6:9].float() * 0.001
                    tracker = (features[event, idx, 0] == 1) & torch.isfinite(xyz).all(-1)
                    xyz = torch.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0)
                    x, y, z = xyz.unbind(-1)
                    radius2 = x.square() + y.square()
                    radius = radius2.clamp_min(1e-12).sqrt()
                    # Regularized conformal coordinates supplement Cartesian moments.
                    u, v = 0.1 * x / radius2.clamp_min(1e-6), 0.1 * y / radius2.clamp_min(1e-6)
                    geometry = torch.stack((x, y, z, radius, u, v, x.square(), y.square(), x * y, z * radius), -1)
                    radial_bin = torch.bucketize(radius, radius.new_tensor([0.1, 0.3, 0.7]))
                for k in range(weights.shape[1]):
                    w = weights[:, k]
                    flat = dest[:, k] * 2 + detector
                    pooled = pooled.index_add(0, flat, emb * w[:, None])
                    counts = counts.index_add(0, flat, w)
                    energy = energy.index_add(0, flat, deposit * w)
                    if tracker_summary:
                        gflat = dest[:, k] * RADIAL_BINS + radial_bin
                        gw = w * tracker.float()
                        geom = geom.index_add(0, gflat, geometry * gw[:, None])
                        geom_counts = geom_counts.index_add(0, gflat, gw)
            counts = counts.view(num_slots, 2)
            # Clamp at one to suppress nearly empty slots, preserving background gating.
            mean = pooled.view(num_slots, 2, width) / counts.clamp_min(1)[..., None]
            all_summaries.append(torch.cat((mean[:, 0], mean[:, 1], counts.log1p(), energy.view(num_slots, 2)[:, 1:2].log1p()), -1))
            if tracker_summary:
                gmean = geom / geom_counts.clamp_min(1)[:, None]
                radial = torch.cat((gmean, geom_counts.log1p()[:, None]), -1).view(num_slots, -1)
                all_tracker.append(torch.cat((mean[:, 0], radial), -1))
        return torch.stack(all_summaries), torch.stack(all_tracker) if tracker_summary else None


AGGREGATE_FEATURE_DIM = 8


def legacy_take_topk(scores, candidates, count):
    count = min(count, int(candidates.sum().item()))
    if count == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    ranked = scores.masked_fill(~candidates, -torch.inf)
    return torch.topk(ranked, count, sorted=True).indices


def legacy_angular_grid_summary(input_features, valid, grid_size):
    """Return per-element cell summaries and one representative per occupied cell.

    The implementation uses sorting and scatter reductions rather than
    materializing pairwise hit distances. Tracker and calorimeter hits use
    disjoint cell keys.
    """

    device = input_features.device
    num_elements = input_features.shape[0]
    summaries = input_features.new_zeros((num_elements, AGGREGATE_FEATURE_DIM), dtype=torch.float32)
    cell_rank = input_features.new_full((num_elements,), -torch.inf, dtype=torch.float32)
    representative = torch.zeros(num_elements, dtype=torch.bool, device=device)
    valid_indices = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if valid_indices.numel() == 0:
        return summaries, cell_rank, representative

    features = input_features[valid_indices].float()
    element_type = features[:, 0]
    pt = features[:, 1].abs()
    eta = torch.nan_to_num(features[:, 2], nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
    phi = torch.atan2(features[:, 3], features[:, 4])
    energy = features[:, 5].abs()
    radius = torch.linalg.vector_norm(features[:, 6:9], dim=-1)

    num_phi_bins = math.ceil(2.0 * math.pi / grid_size)
    num_eta_bins = math.ceil(20.0 / grid_size)
    eta_bin = torch.floor((eta + 10.0) / grid_size).to(torch.int64).clamp_(0, num_eta_bins - 1)
    phi_bin = torch.floor((phi + math.pi) / grid_size).to(torch.int64).clamp_(0, num_phi_bins - 1)
    type_index = (element_type == 2).to(torch.int64)
    keys = (type_index * num_eta_bins + eta_bin) * num_phi_bins + phi_bin
    occupied_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    num_cells = occupied_keys.shape[0]

    is_calo = element_type == 2
    weight = torch.where(is_calo, energy.clamp_min(1.0e-8), torch.ones_like(energy))
    values = torch.stack(
        [
            torch.ones_like(weight),
            pt,
            energy,
            weight,
            weight * eta,
            weight * torch.sin(phi),
            weight * torch.cos(phi),
        ],
        dim=-1,
    )
    reductions = torch.zeros((num_cells, values.shape[-1]), dtype=torch.float32, device=device)
    reductions.scatter_add_(0, inverse.unsqueeze(-1).expand_as(values), values)
    local = reductions[inverse]
    centroid_eta = local[:, 4] / local[:, 3].clamp_min(1.0e-8)
    centroid_phi = torch.atan2(local[:, 5], local[:, 6])
    local_summary = torch.stack(
        [
            torch.log1p(local[:, 0]),
            torch.log1p(local[:, 1]),
            torch.log1p(local[:, 2]),
            centroid_eta,
            torch.sin(centroid_phi),
            torch.cos(centroid_phi),
            (~is_calo).to(torch.float32),
            is_calo.to(torch.float32),
        ],
        dim=-1,
    )
    summaries[valid_indices] = local_summary

    # Rank calorimeter cells by total energy and tracker cells by occupancy.
    local_rank = torch.where(is_calo, torch.log1p(local[:, 2]), torch.log1p(local[:, 0]))
    cell_rank[valid_indices] = local_rank

    # Use the highest-energy calorimeter hit and the innermost tracker hit
    # as a deterministic representative of each occupied cell.
    element_rank = torch.where(is_calo, torch.log1p(energy), -radius)
    max_rank = torch.full((num_cells,), -torch.inf, dtype=torch.float32, device=device)
    max_rank.scatter_reduce_(0, inverse, element_rank, reduce="amax", include_self=True)
    local_position = torch.arange(valid_indices.numel(), device=device)
    candidate_position = torch.where(element_rank == max_rank[inverse], local_position, valid_indices.numel())
    representative_position = torch.full((num_cells,), valid_indices.numel(), dtype=torch.long, device=device)
    representative_position.scatter_reduce_(0, inverse, candidate_position, reduce="amin", include_self=True)
    representative[valid_indices[representative_position]] = True
    return summaries, cell_rank, representative


def legacy_input_conditioned_queries(self, memory, memory_mask, input_features):
    if input_features is None or input_features.shape[-1] < 6:
        raise ValueError("Input-conditioned set queries require raw input features through energy")
    if (self.proposal_mode == "grid-diverse" or self.use_aggregate_anchors) and input_features.shape[-1] < 9:
        raise ValueError("Grid-diverse proposals and aggregate anchors require raw hit positions")

    batch_size = memory.shape[0]
    slots = self.queries.expand(batch_size, -1, -1).clone()
    references = memory.new_zeros((batch_size, self.num_slots, 2), dtype=torch.float32)
    reference_mask = torch.zeros((batch_size, self.num_slots), dtype=torch.bool, device=memory.device)
    scale_anchors = memory.new_zeros((batch_size, self.num_slots, 2), dtype=torch.float32)
    scale_anchor_mask = torch.zeros((batch_size, self.num_slots), dtype=torch.bool, device=memory.device)
    num_tracker_slots = round(self.num_slots * self.tracker_query_fraction)

    element_type = input_features[..., 0]
    proposal_score = torch.log1p(input_features[..., 1].float().abs()) + torch.log1p(input_features[..., 5].float().abs())
    proposal_score = torch.nan_to_num(proposal_score, nan=-torch.inf, posinf=1.0e6, neginf=-torch.inf)
    input_eta = torch.nan_to_num(input_features[..., 2].float(), nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
    input_phi = torch.atan2(input_features[..., 3].float(), input_features[..., 4].float())

    for event_idx in range(batch_size):
        valid = memory_mask[event_idx].bool()
        chosen_mask = torch.zeros_like(valid)
        tracker = valid & (element_type[event_idx] == 1)
        calorimeter = valid & (element_type[event_idx] == 2)

        proposal_candidates = valid
        proposal_scores = proposal_score[event_idx]
        proposal_summary = None
        if self.proposal_mode == "grid-diverse":
            proposal_summary, proposal_scores, proposal_candidates = legacy_angular_grid_summary(
                input_features[event_idx], valid, self.proposal_grid_size
            )

        tracker_indices = legacy_take_topk(proposal_scores, tracker & proposal_candidates, num_tracker_slots)
        chosen_mask[tracker_indices] = True
        calo_slots = self.num_slots - len(tracker_indices)
        calo_indices = legacy_take_topk(proposal_scores, calorimeter & proposal_candidates & ~chosen_mask, calo_slots)
        chosen_mask[calo_indices] = True
        selected = torch.cat([tracker_indices, calo_indices])

        remaining = self.num_slots - len(selected)
        if remaining and self.proposal_mode == "grid-diverse":
            extra_representatives = legacy_take_topk(proposal_scores, proposal_candidates & ~chosen_mask, remaining)
            chosen_mask[extra_representatives] = True
            selected = torch.cat([selected, extra_representatives])
            remaining = self.num_slots - len(selected)
        if remaining:
            fallback = legacy_take_topk(proposal_score[event_idx], valid & ~chosen_mask, remaining)
            selected = torch.cat([selected, fallback])

        num_selected = len(selected)
        if num_selected == 0:
            continue
        selected_eta = input_eta[event_idx, selected]
        selected_phi = input_phi[event_idx, selected]
        selected_summary = None
        if self.use_aggregate_anchors:
            if proposal_summary is not None and self.aggregate_grid_size == self.proposal_grid_size:
                summary = proposal_summary
            else:
                summary, _, _ = legacy_angular_grid_summary(input_features[event_idx], valid, self.aggregate_grid_size)
            selected_summary = summary[selected]
            selected_is_calo = element_type[event_idx, selected] == 2
            centroid_eta = selected_summary[:, 3]
            centroid_phi = torch.atan2(selected_summary[:, 4], selected_summary[:, 5])
            selected_eta = torch.where(selected_is_calo, centroid_eta, selected_eta)
            selected_phi = torch.where(selected_is_calo, centroid_phi, selected_phi)
            log_energy = selected_summary[:, 2]
            log_pt = torch.log(torch.expm1(log_energy).clamp_min(1.0e-8) / torch.cosh(selected_eta).clamp_min(1.0))
            scale_anchors[event_idx, :num_selected] = torch.stack([log_pt, log_energy], dim=-1)
            scale_anchor_mask[event_idx, :num_selected] = selected_is_calo

        reference = torch.stack([selected_eta, selected_phi], dim=-1)
        position_features = torch.stack(
            [
                reference[:, 0],
                torch.sin(reference[:, 1]),
                torch.cos(reference[:, 1]),
            ],
            dim=-1,
        )
        slots[event_idx, :num_selected] = (
            slots[event_idx, :num_selected]
            + self.seed_projection(memory[event_idx, selected])
            + self.reference_embedding(position_features).to(memory.dtype)
        )
        if self.aggregate_projection is not None:
            slots[event_idx, :num_selected] = slots[event_idx, :num_selected] + self.aggregate_projection(selected_summary.to(memory.dtype))
        references[event_idx, :num_selected] = reference
        reference_mask[event_idx, :num_selected] = True
    return slots, references, reference_mask, scale_anchors, scale_anchor_mask


def legacy_group_hits(self, slots, memory, memory_mask, input_features):
    """Hard predicted membership, followed by linear-memory detector-wise pooling."""
    hit_keys = F.normalize(self.hit_grouping_hit(memory).float(), dim=-1)
    slot_keys = F.normalize(self.hit_grouping_slot(slots).float(), dim=-1)
    background = self.hit_grouping_background(memory).float()
    if self.hit_grouping_sparse:
        summary, tracker_summary = legacy_pool_hit_associations(
            memory,
            memory_mask,
            input_features,
            (hit_keys, slot_keys, background),
            self.num_slots,
            self.hit_grouping_chunk_size,
            self.hit_grouping_topk,
            self.hit_grouping_temperature,
            self.hit_grouping_sparse,
            self.tracker_momentum_readout,
        )
        slots = slots + self.hit_grouping_projection(summary.to(slots.dtype))
        return slots, (hit_keys, slot_keys, background), None, tracker_summary
    batch_size, _, width = memory.shape
    pooled = memory.new_zeros((batch_size, self.num_slots, 2, width))
    counts = memory.new_zeros((batch_size, self.num_slots, 2), dtype=torch.float32)
    energy = memory.new_zeros((batch_size, self.num_slots, 2), dtype=torch.float32)
    selected_by_event = []
    destination_by_event = []
    # Only the winning indices are retained. No hit-by-slot affinity matrix
    # survives a chunk, even during backward through the pooled features.
    with torch.no_grad():
        for event_idx in range(batch_size):
            valid_indices = torch.nonzero(memory_mask[event_idx], as_tuple=False).squeeze(-1)
            event_selected = []
            event_destinations = []
            for indices in valid_indices.split(self.hit_grouping_chunk_size):
                score = 10.0 * (hit_keys[event_idx, indices] @ slot_keys[event_idx].T)
                score = torch.cat([score, background[event_idx, indices]], dim=-1)
                winner = score.argmax(dim=-1)
                chosen = winner < self.num_slots
                selected = indices[chosen]
                destination = winner[chosen]
                detector = (input_features[event_idx, selected, 0] == 2).long()
                flat = destination * 2 + detector
                event_selected.append(selected)
                event_destinations.append(flat)
            selected_by_event.append(torch.cat(event_selected) if event_selected else valid_indices[:0])
            destination_by_event.append(torch.cat(event_destinations) if event_destinations else valid_indices[:0])
    # Only O(number of hits) selected indices are retained. The reduction
    # remains differentiable with respect to hit embeddings, while the hard
    # membership is trained separately by the supervised grouping loss.
    for event_idx, (selected, flat) in enumerate(zip(selected_by_event, destination_by_event)):
        if selected.numel() == 0:
            continue
        pooled[event_idx].view(-1, width).index_add_(0, flat, memory[event_idx, selected])
        counts[event_idx].view(-1).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
        deposit = input_features[event_idx, selected, 5].float().clamp_min(0)
        energy[event_idx].view(-1).index_add_(0, flat, deposit)
    mean = pooled.float() / counts.clamp_min(1).unsqueeze(-1)
    summary = torch.cat([mean[:, :, 0], mean[:, :, 1], torch.log1p(counts), torch.log1p(energy[:, :, 1:2])], dim=-1)
    slots = slots + self.hit_grouping_projection(summary.to(slots.dtype))
    tracker_geometry = None
    if self.tracker_group_readout:
        geometry = []
        for event_idx, (selected, flat) in enumerate(zip(selected_by_event, destination_by_event)):
            tracker = flat.remainder(2) == 0
            geometry.append(
                tracker_group_geometry(
                    input_features[event_idx, selected[tracker]],
                    flat[tracker] // 2,
                    self.num_slots,
                    self.tracker_group_magnetic_field,
                )
            )
        summaries, log_pt, fit_valid = (torch.stack(values) for values in zip(*geometry))
        slots = slots + self.tracker_group_projection(summaries.to(slots.dtype))
        tracker_geometry = (log_pt, fit_valid)
    tracker_summary = None
    if self.tracker_momentum_readout:
        # Preserve the legacy hard-pooling path exactly for the readout-only
        # ablation, including its accumulation dtype and seeded modules.
        _, tracker_summary = legacy_pool_hit_associations(
            memory,
            memory_mask,
            input_features,
            (hit_keys, slot_keys, background),
            self.num_slots,
            self.hit_grouping_chunk_size,
            self.hit_grouping_topk,
            self.hit_grouping_temperature,
            False,
            True,
        )
    return slots, (hit_keys, slot_keys, background), tracker_geometry, tracker_summary


def legacy_hit_grouping_loss(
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
    """
    hit_keys, slot_keys, background = grouping
    num_slots = slot_keys.shape[1]
    pn_index = Y_FEATURES.index("particle_number")
    total = hit_keys.sum() * 0.0 + slot_keys.sum() * 0.0 + background.sum() * 0.0
    weight_sum = hit_keys.new_zeros(())
    tracker_counts = []
    tracker_total = hit_keys.new_zeros((), dtype=torch.float32)
    track_total = hit_keys.new_zeros((), dtype=torch.float32)
    if tracker_particle_balanced:
        for event_idx, match in enumerate(matches):
            labels, charged = _grouping_targets(batch, event_idx, match, num_slots)
            detector = batch.X[event_idx, batch.mask[event_idx].bool(), 0]
            selected = (detector == 1) & (labels < num_slots) & charged[labels.clamp_max(num_slots - 1)]
            counts = torch.bincount(labels[selected], minlength=num_slots)
            tracker_counts.append((counts, selected))
            tracker_total += selected.sum()
            track_total += (counts > 0).sum()
    detector_denominators = None
    if detector_balanced:
        # Compute denominators over the batch before chunking. Include background
        # with its usual weight, and average only detector types present here.
        detector_denominators = hit_keys.new_zeros(2)
        for event_idx, (_, target_indices) in enumerate(matches):
            mask = batch.mask[event_idx].bool()
            pn = batch.ytarget[event_idx, mask, pn_index].long()
            target_pn = batch.ytarget_set[event_idx, batch.target_mask[event_idx], pn_index].long()[target_indices]
            owned = (pn > 0) & torch.isin(pn, target_pn)
            weights = torch.where(owned, 1.0, background_weight)
            detector = batch.X[event_idx, mask, 0]
            for index, kind in enumerate((1, 2)):
                detector_denominators[index] += weights[detector == kind].sum()
    for event_idx, (slot_indices, target_indices) in enumerate(matches):
        hit_mask = batch.mask[event_idx].bool()
        labels, _ = _grouping_targets(batch, event_idx, (slot_indices, target_indices), num_slots)
        excluded = _origin_excluded(batch, event_idx, hit_mask, origins)
        if excluded is not None and excluded_as == "background":
            labels = torch.where(excluded, torch.full_like(labels, num_slots), labels)
        hit_weights = torch.where(labels == num_slots, background_weight, 1.0)
        if excluded is not None and excluded_as == "ignore":
            hit_weights = torch.where(excluded, torch.zeros_like(hit_weights), hit_weights)
        weight_sum = weight_sum + hit_weights.sum()
        event_hit_keys = hit_keys[event_idx, hit_mask]
        event_background = background[event_idx, hit_mask]
        event_slot_keys = slot_keys[event_idx]
        if tracker_particle_balanced:
            counts, selected = tracker_counts[event_idx]
            # Redistribute the original charged-tracker foreground weight, keeping
            # its total unchanged. Calorimeter/background weights stay unchanged.
            per_track = tracker_total / track_total.clamp_min(1)
            hit_weights[selected] = per_track / counts[labels[selected]].clamp_min(1)
        if detector_denominators is not None:
            detector = batch.X[event_idx, hit_mask, 0]
            normalization = torch.zeros_like(hit_weights)
            for index, kind in enumerate((1, 2)):
                normalization[detector == kind] = detector_denominators[index].clamp_min(1e-8).reciprocal()
            hit_weights = hit_weights * normalization / (detector_denominators > 0).sum().clamp_min(1)
        for keys_chunk, background_chunk, labels_chunk, weights_chunk in zip(
            event_hit_keys.split(chunk_size), event_background.split(chunk_size), labels.split(chunk_size), hit_weights.split(chunk_size)
        ):

            def chunk_loss(keys, slots, bg, targets, weights):
                scores = torch.cat([10.0 * (keys @ slots.T), bg], dim=-1)
                per_hit = F.cross_entropy(scores, targets, reduction="none")
                return (per_hit * weights).sum()

            if (
                activation_checkpointing
                and torch.is_grad_enabled()
                and (keys_chunk.requires_grad or event_slot_keys.requires_grad or background_chunk.requires_grad)
            ):
                # Reentrant checkpointing discards the chunk's CE activations;
                # non-reentrant checkpointing retains them and grows as hits * slots.
                part = checkpoint(
                    chunk_loss,
                    keys_chunk,
                    event_slot_keys,
                    background_chunk,
                    labels_chunk,
                    weights_chunk,
                    use_reentrant=True,
                )
            else:
                part = chunk_loss(keys_chunk, event_slot_keys, background_chunk, labels_chunk, weights_chunk)
            total = total + part
    return total if detector_balanced else total / weight_sum.clamp_min(1.0)
