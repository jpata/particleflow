"""Sparse association and tracker-only geometric pooling for particle-set readout.

Positions in the CLD raw-hit schema are millimetres (columns 6:9). Geometry
and reductions stay in FP32. Candidate selection is discrete; selected scores,
background competition, and weighted pooling remain differentiable.
"""

import torch
from torch import nn
from torch.nn import functional as F

RADIAL_BINS = 4
GEOMETRY_DIM = 10
TRACKER_SUMMARY_DIM = RADIAL_BINS * (GEOMETRY_DIM + 1)


def association_weights(hit_keys, slot_keys, background, topk, temperature, sparse):
    """Return slot indices and weights; omitted probability belongs to background.

    Sparse normalization uses only the selected top-k slots and background. It
    is a truncated softmax, not an approximation preserving full-softmax mass.
    The caller chunks hits, bounding temporary candidate scores by chunk x slots
    per event. All inputs may have a leading batch dimension.
    """
    with torch.autocast(device_type=hit_keys.device.type, enabled=False):
        hit_keys, slot_keys, background = hit_keys.float(), slot_keys.float(), background.float()
        num_slots = slot_keys.shape[-2]
        with torch.no_grad():
            scores = 10.0 * (hit_keys @ slot_keys.transpose(-1, -2))
            if not sparse:
                winner = torch.cat((scores, background), dim=-1).argmax(-1)
                return winner.clamp_max(num_slots - 1).unsqueeze(-1), (winner < num_slots).float().unsqueeze(-1)
            destinations = scores.topk(topk, dim=-1).indices
        # Recompute just selected affinities, so autograd never retains H x S.
        rows = destinations
        if slot_keys.dim() == 3:
            rows = destinations + num_slots * torch.arange(len(slot_keys), device=slot_keys.device)[:, None, None]
        selected = (hit_keys.unsqueeze(-2) * slot_keys.flatten(0, -2)[rows]).sum(-1) * 10.0
        logits = torch.cat((selected, background), dim=-1) / temperature
        weights = logits.softmax(-1)[..., :-1]
        return destinations, weights


def pool_hit_associations(memory, memory_mask, features, grouping, num_slots, chunk_size, topk, temperature, sparse, tracker_summary=False):
    """Detector-wise weighted means and optional tracker radial geometry summaries."""
    hit_keys, slot_keys, background = grouping
    batch_size, _, width = memory.shape
    with torch.autocast(device_type=memory.device.type, enabled=False):
        # A connected zero also keeps empty-event DDP parameter usage valid.
        zero = sum(tensor.float().sum((1, 2)) for tensor in (memory, hit_keys, slot_keys, background)) * 0
        associations = [
            association_weights(keys, slot_keys, rejection, topk, temperature, sparse)
            for keys, rejection in zip(hit_keys.split(chunk_size, dim=1), background.split(chunk_size, dim=1))
        ]
        event, hit = torch.nonzero(memory_mask, as_tuple=True)
        # Slot of every (valid hit, candidate) pair, numbered through the whole batch.
        dest = torch.cat([pair[0] for pair in associations], dim=1)[event, hit] + num_slots * event[:, None]
        weights = torch.cat([pair[1] for pair in associations], dim=1)[event, hit]
        hits = features[event, hit]

        def pool(values, weight, index, bins):
            """Weighted sum of per-hit values in each of the bins of every slot."""
            total = torch.zeros(batch_size, num_slots * bins, values.shape[-1], device=memory.device) + zero[:, None, None]
            total = total.flatten(0, 1)
            for k in range(weight.shape[1]):
                total = total.index_add(0, dest[:, k] * bins + index, values * weight[:, k, None])
            return total.view(batch_size, num_slots, bins, -1)

        detector = (hits[:, 0] == 2).long()
        ones = torch.ones(len(hits), 1, device=memory.device)
        counts = pool(ones, weights, detector, 2).squeeze(-1)
        energy = pool(hits[:, 5:6].float().clamp_min(0), weights, detector, 2).squeeze(-1)
        # Clamp at one to suppress nearly empty slots, preserving background gating.
        mean = pool(memory[event, hit].float(), weights, detector, 2) / counts.clamp_min(1)[..., None]
        summary = torch.cat((mean[:, :, 0], mean[:, :, 1], counts.log1p(), energy[:, :, 1:2].log1p()), -1)
        if not tracker_summary:
            return summary, None

        xyz = hits[:, 6:9].float() * 0.001
        tracker = (hits[:, 0] == 1) & torch.isfinite(xyz).all(-1)
        x, y, z = torch.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0).unbind(-1)
        radius2 = x.square() + y.square()
        radius = radius2.clamp_min(1e-12).sqrt()
        # Regularized conformal coordinates supplement Cartesian moments.
        u, v = 0.1 * x / radius2.clamp_min(1e-6), 0.1 * y / radius2.clamp_min(1e-6)
        geometry = torch.stack((x, y, z, radius, u, v, x.square(), y.square(), x * y, z * radius), -1)
        radial_bin = torch.bucketize(radius, radius.new_tensor([0.1, 0.3, 0.7]))
        tracker_weights = weights * tracker.float()[:, None]
        geom_counts = pool(ones, tracker_weights, radial_bin, RADIAL_BINS)
        gmean = pool(geometry, tracker_weights, radial_bin, RADIAL_BINS) / geom_counts.clamp_min(1)
        radial = torch.cat((gmean, geom_counts.log1p()), -1).flatten(2)
        return summary, torch.cat((mean[:, :, 0], radial), -1)


class TrackerMomentumReadout(nn.Module):
    """Bounded log-pT residual from tracker embeddings and radial moments only."""

    def __init__(self, embedding_dim, max_log_correction):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_log_correction = max_log_correction
        self.embedding_norm = nn.LayerNorm(embedding_dim)
        self.hidden = nn.Linear(embedding_dim + TRACKER_SUMMARY_DIM, embedding_dim)
        self.output = nn.Linear(embedding_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, summary):
        with torch.autocast(device_type=summary.device.type, enabled=False):
            embedding = self.embedding_norm(summary[..., : self.embedding_dim].float())
            geometry = summary[..., self.embedding_dim :].float()
            inputs = torch.cat((embedding, geometry), -1)
            correction = self.max_log_correction * self.output(F.gelu(self.hidden(inputs))).squeeze(-1).tanh()
            # Continuous support gate; exactly zero for slots without tracker hits.
            radial_counts = geometry.view(*geometry.shape[:-1], RADIAL_BINS, GEOMETRY_DIM + 1)[..., -1].expm1().sum(-1)
            return correction * radial_counts.clamp(0, 1)
