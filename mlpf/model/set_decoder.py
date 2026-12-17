import functools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import overload

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn import functional as F

from mlpf.model.quantization import Int8Linear, int8_linear
from mlpf.model.tracker_group_readout import SUMMARY_DIM, tracker_group_geometry
from mlpf.model.tracker_momentum_readout import (
    TrackerMomentumReadout,
    pool_hit_associations,
)

try:
    from torch.nn.attention.varlen import varlen_attn as torch_varlen_attn
except ImportError:
    torch_varlen_attn = None

try:
    from flash_attn import flash_attn_varlen_func
except (ImportError, OSError):
    flash_attn_varlen_func = None


PredictionTensors = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class ParticleSetDecoderOutput(Sequence[torch.Tensor]):
    """Primary predictions plus optional intermediate decoder predictions.

    The sequence interface preserves the existing four-tensor model output API,
    while auxiliary predictions remain explicit data from the same forward pass.
    """

    predictions: PredictionTensors
    auxiliary_predictions: tuple[PredictionTensors, ...] = ()
    hit_grouping: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    tracker_group_fit_valid: torch.Tensor | None = None

    @overload
    def __getitem__(self, index: int) -> torch.Tensor: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[torch.Tensor, ...]: ...

    def __getitem__(self, index: int | slice) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return self.predictions[index]

    def __iter__(self) -> Iterator[torch.Tensor]:
        return iter(self.predictions)

    def __len__(self) -> int:
        return len(self.predictions)


def _wrapped_delta_phi(left, right):
    return torch.remainder(left - right + math.pi, 2.0 * math.pi) - math.pi


def _streaming_attention(query, key, value, dropout_p=0.0, query_chunk_size=128, key_chunk_size=512):
    """Small-device fallback with bounded attention workspace and autograd support."""
    if key.shape[-2] == 0:
        return torch.zeros_like(query)
    scale = query.shape[-1] ** -0.5
    outputs = []
    for query_chunk in query.split(query_chunk_size, dim=-2):
        maximum = query_chunk.new_full((*query_chunk.shape[:-1], 1), -torch.inf, dtype=torch.float32)
        denominator = query_chunk.new_zeros((*query_chunk.shape[:-1], 1), dtype=torch.float32)
        numerator = query_chunk.new_zeros(query_chunk.shape, dtype=torch.float32)
        for key_chunk, value_chunk in zip(key.split(key_chunk_size, dim=-2), value.split(key_chunk_size, dim=-2)):
            scores = torch.matmul(query_chunk.float(), key_chunk.float().transpose(-1, -2)) * scale
            new_maximum = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
            old_scale = torch.exp(maximum - new_maximum)
            probabilities = torch.exp(scores - new_maximum)
            denominator = denominator * old_scale + probabilities.sum(dim=-1, keepdim=True)
            numerator = numerator * old_scale + torch.matmul(F.dropout(probabilities, p=dropout_p, training=dropout_p > 0), value_chunk.float())
            maximum = new_maximum
        outputs.append((numerator / denominator.clamp_min(1.0e-12)).to(query.dtype))
    return torch.cat(outputs, dim=-2)


@torch.compiler.disable
def _flash_attn_varlen_eager(*args, **kwargs):
    # ROCm's custom op has a fake registration incompatible with torch.compile.
    return flash_attn_varlen_func(*args, **kwargs)


@functools.lru_cache(maxsize=None)
def _supports_flash_attention(device_index):
    """FlashAttention needs an Ampere or newer NVIDIA GPU (compute capability 8.0); ROCm builds bring their own kernel."""
    return torch.version.hip is not None or torch.cuda.get_device_capability(device_index)[0] >= 8


def _flash_multihead_attention(module, queries, memory, memory_mask=None, *, use_flash=True):
    """Global cross/self attention with optional packed FlashAttention.

    GPU execution uses packed variable-length FlashAttention. PyTorch's native
    kernel handles zero dropout on NVIDIA; the optional external library retains
    dropout and ROCm support. The streaming fallback
    keeps CPU tests and inference bounded too, and runs on GPUs older than
    Ampere, which FlashAttention does not support; it is not the production kernel.
    """
    batch_size, num_queries, embedding_dim = queries.shape
    num_heads = module.num_heads
    head_dim = embedding_dim // num_heads
    q_weight, k_weight, v_weight = module.in_proj_weight.chunk(3, dim=0)
    q_bias, k_bias, v_bias = module.in_proj_bias.chunk(3, dim=0) if module.in_proj_bias is not None else (None,) * 3
    linear = functools.partial(int8_linear, training=module.training) if getattr(module, "int8_projections", False) else F.linear
    q = linear(queries, q_weight, q_bias).reshape(batch_size, num_queries, num_heads, head_dim)
    k = linear(memory, k_weight, k_bias).reshape(batch_size, memory.shape[1], num_heads, head_dim)
    v = linear(memory, v_weight, v_bias).reshape(batch_size, memory.shape[1], num_heads, head_dim)
    if memory_mask is None:
        memory_mask = torch.ones(memory.shape[:2], dtype=torch.bool, device=memory.device)
    else:
        memory_mask = memory_mask.bool()
    empty_events = ~memory_mask.any(dim=1)

    if not use_flash:
        # Use the same FP32-capable backend policy for every precision. The
        # mask broadcasts across heads and queries, so it is O(memory length).
        if memory.shape[1] == 0:
            attention_output = torch.zeros_like(q)
        else:
            safe_mask = memory_mask.clone()
            safe_mask[empty_events, 0] = True
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                attention_output = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=safe_mask[:, None, None, :],
                    dropout_p=module.dropout if module.training else 0.0,
                ).transpose(1, 2)
    elif queries.is_cuda and _supports_flash_attention(queries.device.index or 0):
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("Set decoder FlashAttention requires float16 or bfloat16; enable mixed precision")
        if memory.shape[1] == 0:
            attention_output = torch.zeros_like(q)
        else:
            # FlashAttention requires a nonempty key sequence for every event.
            safe_mask = memory_mask.clone()
            safe_mask[empty_events, 0] = True
            lengths = safe_mask.sum(dim=1, dtype=torch.int32)
            key_offsets = F.pad(lengths.cumsum(dim=0, dtype=torch.int32), (1, 0))
            query_offsets = torch.arange(batch_size + 1, dtype=torch.int32, device=queries.device) * num_queries
            packed_args = (
                q.contiguous().reshape(-1, num_heads, head_dim),
                k[safe_mask].contiguous(),
                v[safe_mask].contiguous(),
                query_offsets,
                key_offsets,
                num_queries,
                int(lengths.max().item()),
            )
            dropout_p = module.dropout if module.training else 0.0
            if torch_varlen_attn is not None and torch.version.hip is None and dropout_p == 0.0:
                attention_output = torch_varlen_attn(*packed_args)
            else:
                if flash_attn_varlen_func is None:
                    raise RuntimeError(
                        "Set decoder needs PyTorch native varlen attention on NVIDIA with zero dropout, "
                        "or the optional flash-attn library for dropout/ROCm."
                    )
                flash_attn_varlen = _flash_attn_varlen_eager if torch.version.hip is not None else flash_attn_varlen_func
                attention_output = flash_attn_varlen(*packed_args, dropout_p=dropout_p, causal=False)
            attention_output = attention_output.reshape(batch_size, num_queries, num_heads, head_dim)
            attention_output = attention_output.masked_fill(empty_events[:, None, None, None], 0)
    else:
        attention_output = torch.stack(
            [
                _streaming_attention(
                    q[event_idx].transpose(0, 1),
                    k[event_idx, memory_mask[event_idx]].transpose(0, 1),
                    v[event_idx, memory_mask[event_idx]].transpose(0, 1),
                    dropout_p=module.dropout if module.training else 0.0,
                ).transpose(0, 1)
                for event_idx in range(batch_size)
            ]
        )
    projected = linear(attention_output.reshape(batch_size, num_queries, embedding_dim), module.out_proj.weight, module.out_proj.bias)
    return projected.masked_fill(empty_events[:, None, None], 0)


class ParticleSetDecoderLayer(nn.Module):
    """Pre-norm particle-query decoder layer using global attention."""

    def __init__(self, embedding_dim, num_heads, ffn_dim, dropout=0.0, *, use_flash=True):
        super().__init__()
        self.use_flash = use_flash
        self.query_norm = nn.LayerNorm(embedding_dim)
        self.memory_norm = nn.LayerNorm(embedding_dim)
        # Keep the standard parameter layout so existing decoder checkpoints load.
        # Attention itself runs through _flash_multihead_attention.
        self.cross_attention = nn.MultiheadAttention(embedding_dim, num_heads, dropout=dropout, batch_first=True)
        self.self_norm = nn.LayerNorm(embedding_dim)
        self.self_attention = nn.MultiheadAttention(embedding_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        slots,
        memory,
        memory_mask,
    ):
        cross_queries = self.query_norm(slots)
        normalized_memory = self.memory_norm(memory)
        slots = slots + _flash_multihead_attention(self.cross_attention, cross_queries, normalized_memory, memory_mask, use_flash=self.use_flash)

        normalized_slots = self.self_norm(slots)
        slots = slots + _flash_multihead_attention(self.self_attention, normalized_slots, normalized_slots, use_flash=self.use_flash)
        return slots + self.ffn(self.ffn_norm(slots))


def _phi_sector(phi, num_sectors):
    normalized_phi = torch.remainder(torch.nan_to_num(phi.float(), nan=0.0) + math.pi, 2.0 * math.pi)
    return torch.floor(normalized_phi * (num_sectors / (2.0 * math.pi))).long().remainder(num_sectors)


class SectorizedParticleSetDecoderLayer(ParticleSetDecoderLayer):
    """Cross- and self-attention on periodic phi sectors without pairwise masks."""

    def forward(
        self,
        slots,
        memory,
        memory_mask,
        query_references=None,
        query_reference_mask=None,
        memory_positions=None,
        num_sectors=32,
        sector_neighbors=1,
    ):
        cross_queries = self.query_norm(slots)
        normalized_memory = self.memory_norm(memory)
        cross_outputs = []
        slot_sectors = _phi_sector(query_references[..., 1], num_sectors)
        if query_reference_mask is not None:
            fallback_sectors = torch.arange(slots.shape[1], device=slots.device).remainder(num_sectors)
            slot_sectors = torch.where(query_reference_mask, slot_sectors, fallback_sectors.unsqueeze(0))
        hit_sectors = _phi_sector(memory_positions[..., 1], num_sectors)

        for event_idx in range(memory.shape[0]):
            sector_indices = []
            sector_outputs = []
            valid_hits = torch.nonzero(memory_mask[event_idx], as_tuple=True)[0]
            event_hit_sectors = hit_sectors[event_idx, valid_hits]
            for sector in range(num_sectors):
                slot_indices = torch.nonzero(slot_sectors[event_idx] == sector, as_tuple=True)[0]
                if slot_indices.numel() == 0 or valid_hits.numel() == 0:
                    continue
                sector_distance = (event_hit_sectors - sector).remainder(num_sectors)
                nearby = (sector_distance <= sector_neighbors) | (sector_distance >= num_sectors - sector_neighbors)
                hit_indices = valid_hits[nearby]
                if hit_indices.numel() == 0:
                    sector_center = -math.pi + (sector + 0.5) * (2.0 * math.pi / num_sectors)
                    nearest = _wrapped_delta_phi(memory_positions[event_idx, valid_hits, 1], sector_center).abs().argmin()
                    hit_indices = valid_hits[nearest : nearest + 1]
                event_queries = cross_queries[event_idx : event_idx + 1, slot_indices]
                event_memory = normalized_memory[event_idx : event_idx + 1, hit_indices]
                sector_output = _flash_multihead_attention(self.cross_attention, event_queries, event_memory)
                sector_indices.append(slot_indices)
                sector_outputs.append(sector_output.squeeze(0))
            if sector_outputs:
                cross_outputs.append(torch.cat(sector_outputs)[torch.argsort(torch.cat(sector_indices))])
            else:
                cross_outputs.append(torch.zeros_like(cross_queries[event_idx]))
        slots = slots + torch.stack(cross_outputs)

        normalized_slots = self.self_norm(slots)
        self_outputs = []
        for event_idx in range(slots.shape[0]):
            sector_indices = []
            sector_outputs = []
            for sector in range(num_sectors):
                slot_indices = torch.nonzero(slot_sectors[event_idx] == sector, as_tuple=True)[0]
                if slot_indices.numel() == 0:
                    continue
                sector_slots = normalized_slots[event_idx : event_idx + 1, slot_indices]
                sector_output = _flash_multihead_attention(self.self_attention, sector_slots, sector_slots)
                sector_indices.append(slot_indices)
                sector_outputs.append(sector_output.squeeze(0))
            self_outputs.append(torch.cat(sector_outputs)[torch.argsort(torch.cat(sector_indices))])
        slots = slots + torch.stack(self_outputs)
        return slots + self.ffn(self.ffn_norm(slots))


class ParticleSetDecoder(nn.Module):
    """Decode learned or detector-seeded queries into an unordered particle set."""

    AGGREGATE_FEATURE_DIM = 8

    def __init__(self, embedding_dim, num_classes, config):
        super().__init__()
        if embedding_dim % config.num_heads != 0:
            raise ValueError(f"Set decoder embedding_dim={embedding_dim} must be divisible by num_heads={config.num_heads}")

        self.num_slots = config.num_slots
        self.query_init = getattr(config.query_init, "value", config.query_init)
        # Retain the historical config name for checkpoint/scenario compatibility.
        # Global attention no longer uses it as a radius mask.
        self.reference_update_scale = config.local_attention_radius
        self.attention_mode = config.attention_mode
        self.num_sectors = config.num_sectors
        self.sector_neighbors = config.sector_neighbors
        self.tracker_query_fraction = config.tracker_query_fraction
        self.proposal_mode = config.proposal_mode
        self.proposal_grid_size = config.proposal_grid_size
        self.use_aggregate_anchors = config.use_aggregate_anchors
        self.aggregate_grid_size = config.aggregate_grid_size
        self.use_auxiliary_losses = config.auxiliary_loss_weight > 0
        self.hit_grouping = config.hit_grouping
        self.hit_grouping_chunk_size = config.hit_grouping_chunk_size
        self.hit_grouping_dim = config.hit_grouping_dim
        self.hit_grouping_sparse = config.hit_grouping_sparse
        self.hit_grouping_topk = config.hit_grouping_topk
        self.hit_grouping_temperature = config.hit_grouping_temperature
        self.tracker_momentum_readout = config.tracker_momentum_readout
        self.tracker_group_readout = config.tracker_group_readout
        self.tracker_fit_correction = config.tracker_fit_correction
        self.tracker_fit_max_log_correction = config.tracker_fit_max_log_correction
        self.tracker_group_magnetic_field = config.tracker_group_magnetic_field
        self.queries = nn.Parameter(torch.empty(1, config.num_slots, embedding_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        ffn_dim = int(config.ffn_multiplier * embedding_dim)
        layer_type = {
            "global-flash": ParticleSetDecoderLayer,
            "global-sdpa": ParticleSetDecoderLayer,
            "sectorized": SectorizedParticleSetDecoderLayer,
        }[self.attention_mode]
        self.layers = nn.ModuleList(
            layer_type(embedding_dim, config.num_heads, ffn_dim, config.dropout, use_flash=self.attention_mode != "global-sdpa")
            for _ in range(config.num_layers)
        )
        self.output_norm = nn.LayerNorm(embedding_dim)
        if self.hit_grouping:
            self.hit_grouping_hit = nn.Linear(embedding_dim, config.hit_grouping_dim)
            self.hit_grouping_slot = nn.Linear(embedding_dim, config.hit_grouping_dim)
            self.hit_grouping_background = nn.Linear(embedding_dim, 1)
            self.hit_grouping_projection = nn.Linear(2 * embedding_dim + 3, embedding_dim)
            nn.init.zeros_(self.hit_grouping_projection.weight)
            nn.init.zeros_(self.hit_grouping_projection.bias)
        if self.tracker_group_readout:
            self.tracker_group_projection = nn.Linear(SUMMARY_DIM, embedding_dim)
            nn.init.zeros_(self.tracker_group_projection.weight)
            nn.init.zeros_(self.tracker_group_projection.bias)
        self.presence_head = nn.Linear(embedding_dim, 2)
        self.pid_head = nn.Linear(embedding_dim, num_classes)
        if self.tracker_fit_correction:
            self.tracker_pt_correction = nn.Linear(embedding_dim, 1)
            nn.init.zeros_(self.tracker_pt_correction.weight)
            nn.init.zeros_(self.tracker_pt_correction.bias)

        if self.query_init == "input-conditioned":
            self.seed_projection = nn.Linear(embedding_dim, embedding_dim)
            self.reference_embedding = nn.Sequential(
                nn.Linear(3, embedding_dim),
                nn.GELU(),
                nn.Linear(embedding_dim, embedding_dim),
            )
            self.reference_delta_heads = nn.ModuleList(nn.Linear(embedding_dim, 2) for _ in self.layers)
            self.scale_head = nn.Linear(embedding_dim, 2)
            self.aggregate_projection = (
                nn.Sequential(
                    nn.Linear(self.AGGREGATE_FEATURE_DIM, embedding_dim),
                    nn.GELU(),
                    nn.Linear(embedding_dim, embedding_dim),
                )
                if self.use_aggregate_anchors
                else None
            )
            self.momentum_head = None
        else:
            self.seed_projection = None
            self.reference_embedding = None
            self.reference_delta_heads = None
            self.scale_head = None
            self.aggregate_projection = None
            self.momentum_head = nn.Linear(embedding_dim, 5)

        if self.tracker_momentum_readout:
            self.tracker_momentum_head = TrackerMomentumReadout(embedding_dim, config.tracker_momentum_max_log_correction)

    @staticmethod
    def _take_topk(scores, candidates, count):
        count = min(count, int(candidates.sum().item()))
        if count == 0:
            return torch.empty(0, dtype=torch.long, device=scores.device)
        ranked = scores.masked_fill(~candidates, -torch.inf)
        return torch.topk(ranked, count, sorted=True).indices

    @staticmethod
    def _angular_grid_summary(input_features, valid, grid_size):
        """Return per-element cell summaries and one representative per occupied cell.

        The implementation uses sorting and scatter reductions rather than
        materializing pairwise hit distances. Tracker and calorimeter hits use
        disjoint cell keys. Inputs are one event, ``[elements, features]``.
        """
        summaries, cell_rank, representative = ParticleSetDecoder._batched_angular_grid_summary(input_features[None], valid[None], grid_size)
        return summaries[0], cell_rank[0], representative[0]

    @staticmethod
    def _batched_angular_grid_summary(input_features, valid, grid_size):
        """Per-event angular grid summaries for a padded batch, ``[events, elements, ...]``.

        Cells of different events never mix. When the dense cell table is small
        it is indexed directly, avoiding data-dependent shapes; otherwise the
        occupied cells are compacted with ``torch.unique``. Per-cell reductions
        see each event's elements in element order, as for a single event.
        """
        device = input_features.device
        batch_size, num_elements = valid.shape
        valid = valid.bool()
        features = input_features.float()
        element_type = features[..., 0]
        pt = features[..., 1].abs()
        eta = torch.nan_to_num(features[..., 2], nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        phi = torch.atan2(features[..., 3], features[..., 4])
        energy = features[..., 5].abs()
        radius = torch.linalg.vector_norm(features[..., 6:9], dim=-1)

        num_phi_bins = math.ceil(2.0 * math.pi / grid_size)
        num_eta_bins = math.ceil(20.0 / grid_size)
        eta_bin = torch.floor((eta + 10.0) / grid_size).to(torch.int64).clamp_(0, num_eta_bins - 1)
        phi_bin = torch.floor((phi + math.pi) / grid_size).to(torch.int64).clamp_(0, num_phi_bins - 1)
        type_index = (element_type == 2).to(torch.int64)
        cells_per_event = 2 * num_eta_bins * num_phi_bins
        keys = (type_index * num_eta_bins + eta_bin) * num_phi_bins + phi_bin
        keys = keys + torch.arange(batch_size, device=device)[:, None] * cells_per_event
        if batch_size * cells_per_event <= 4 * max(batch_size * num_elements, 1 << 16):
            # Invalid elements share one extra, discarded cell.
            num_cells = batch_size * cells_per_event + 1
            inverse = torch.where(valid, keys, num_cells - 1)
        else:
            keys = torch.where(valid, keys, batch_size * cells_per_event)
            _, inverse = torch.unique(keys, sorted=True, return_inverse=True)
            num_cells = batch_size * num_elements
        inverse = inverse.reshape(-1)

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
        ).reshape(-1, 7)
        reductions = torch.zeros((num_cells, values.shape[-1]), dtype=torch.float32, device=device)
        reductions.scatter_add_(0, inverse.unsqueeze(-1).expand_as(values), values)
        local = reductions[inverse].view(batch_size, num_elements, -1)
        centroid_eta = local[..., 4] / local[..., 3].clamp_min(1.0e-8)
        centroid_phi = torch.atan2(local[..., 5], local[..., 6])
        local_summary = torch.stack(
            [
                torch.log1p(local[..., 0]),
                torch.log1p(local[..., 1]),
                torch.log1p(local[..., 2]),
                centroid_eta,
                torch.sin(centroid_phi),
                torch.cos(centroid_phi),
                (~is_calo).to(torch.float32),
                is_calo.to(torch.float32),
            ],
            dim=-1,
        )
        summaries = torch.where(valid[..., None], local_summary, 0.0)

        # Rank calorimeter cells by total energy and tracker cells by occupancy.
        local_rank = torch.where(is_calo, torch.log1p(local[..., 2]), torch.log1p(local[..., 0]))
        cell_rank = torch.where(valid, local_rank, -torch.inf)

        # Use the highest-energy calorimeter hit and the innermost tracker hit
        # as a deterministic representative of each occupied cell.
        element_rank = torch.where(is_calo, torch.log1p(energy), -radius).reshape(-1)
        max_rank = torch.full((num_cells,), -torch.inf, dtype=torch.float32, device=device)
        max_rank.scatter_reduce_(0, inverse, element_rank, reduce="amax", include_self=True)
        position = torch.arange(num_elements, device=device).expand(batch_size, -1).reshape(-1)
        candidate_position = torch.where(element_rank == max_rank[inverse], position, num_elements)
        representative_position = torch.full((num_cells,), num_elements, dtype=torch.long, device=device)
        representative_position.scatter_reduce_(0, inverse, candidate_position, reduce="amin", include_self=True)
        representative = valid & (representative_position[inverse] == position).view(batch_size, num_elements)
        return summaries, cell_rank, representative

    def _take_topk_per_event(self, scores, candidates, counts, chosen):
        """Per-event ``_take_topk`` with the per-event ``count`` limits; marks winners in ``chosen``.

        ``torch.topk`` orders tied scores in an implementation-defined way that
        depends on ``k``, so each event keeps its own call with its own ``k``.
        Everything around those calls is batched, with one host sync per stage.
        """
        ranked = scores.masked_fill(~candidates, -torch.inf)
        available = candidates.sum(dim=1).tolist()
        empty = torch.empty(0, dtype=torch.long, device=scores.device)
        indices = []
        for event_idx, (count, limit) in enumerate(zip(counts, available)):
            count = min(count, limit)
            indices.append(torch.topk(ranked[event_idx], count, sorted=True).indices if count else empty)
        if any(len(event_indices) for event_indices in indices):
            padded = torch.nn.utils.rnn.pad_sequence(indices, batch_first=True, padding_value=scores.shape[1])
            chosen = (
                torch.zeros((scores.shape[0], scores.shape[1] + 1), dtype=torch.bool, device=scores.device).scatter_(1, padded, True)[:, :-1] | chosen
            )
        return indices, chosen

    def _input_conditioned_queries(self, memory, memory_mask, input_features):
        if input_features is None or input_features.shape[-1] < 6:
            raise ValueError("Input-conditioned set queries require raw input features through energy")
        if (self.proposal_mode == "grid-diverse" or self.use_aggregate_anchors) and input_features.shape[-1] < 9:
            raise ValueError("Grid-diverse proposals and aggregate anchors require raw hit positions")

        batch_size, num_elements = memory.shape[:2]
        slots = self.queries.expand(batch_size, -1, -1).clone()
        num_tracker_slots = round(self.num_slots * self.tracker_query_fraction)

        element_type = input_features[..., 0]
        proposal_score = torch.log1p(input_features[..., 1].float().abs()) + torch.log1p(input_features[..., 5].float().abs())
        proposal_score = torch.nan_to_num(proposal_score, nan=-torch.inf, posinf=1.0e6, neginf=-torch.inf)
        input_eta = torch.nan_to_num(input_features[..., 2].float(), nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        input_phi = torch.atan2(input_features[..., 3].float(), input_features[..., 4].float())

        valid = memory_mask.bool()
        tracker = valid & (element_type == 1)
        calorimeter = valid & (element_type == 2)
        proposal_candidates = valid
        proposal_scores = proposal_score
        proposal_summary = None
        if self.proposal_mode == "grid-diverse":
            proposal_summary, proposal_scores, proposal_candidates = self._batched_angular_grid_summary(
                input_features, valid, self.proposal_grid_size
            )

        # Same selection stages as a single event: tracker seeds, calorimeter
        # seeds, remaining cell representatives, then any remaining element.
        chosen = torch.zeros_like(valid)
        stages = []
        remaining = [self.num_slots] * batch_size
        tracker_indices, chosen = self._take_topk_per_event(proposal_scores, tracker & proposal_candidates, [num_tracker_slots] * batch_size, chosen)
        stages.append(tracker_indices)
        remaining = [count - len(indices) for count, indices in zip(remaining, tracker_indices)]
        calo_indices, chosen = self._take_topk_per_event(proposal_scores, calorimeter & proposal_candidates & ~chosen, remaining, chosen)
        stages.append(calo_indices)
        remaining = [count - len(indices) for count, indices in zip(remaining, calo_indices)]
        if any(remaining) and self.proposal_mode == "grid-diverse":
            extra_indices, chosen = self._take_topk_per_event(proposal_scores, proposal_candidates & ~chosen, remaining, chosen)
            stages.append(extra_indices)
            remaining = [count - len(indices) for count, indices in zip(remaining, extra_indices)]
        if any(remaining):
            fallback_indices, chosen = self._take_topk_per_event(proposal_score, valid & ~chosen, remaining, chosen)
            stages.append(fallback_indices)

        selected = [torch.cat(event_stages) for event_stages in zip(*stages)]
        references = memory.new_zeros((batch_size, self.num_slots, 2), dtype=torch.float32)
        scale_anchors = memory.new_zeros((batch_size, self.num_slots, 2), dtype=torch.float32)
        scale_anchor_mask = torch.zeros((batch_size, self.num_slots), dtype=torch.bool, device=memory.device)
        if not any(len(event_selected) for event_selected in selected):
            return slots, references, scale_anchor_mask.clone(), scale_anchors, scale_anchor_mask
        # Slot i of an event is seeded by its i-th selected element; unseeded
        # slots point at a padding index and are masked below.
        selected = torch.nn.utils.rnn.pad_sequence(selected, batch_first=True, padding_value=num_elements)
        selected = F.pad(selected, (0, self.num_slots - selected.shape[1]), value=num_elements)
        reference_mask = selected < num_elements
        gather_index = torch.where(reference_mask, selected, 0)

        selected_eta = input_eta.gather(1, gather_index)
        selected_phi = input_phi.gather(1, gather_index)
        selected_summary = None
        if self.use_aggregate_anchors:
            if proposal_summary is not None and self.aggregate_grid_size == self.proposal_grid_size:
                summary = proposal_summary
            else:
                summary, _, _ = self._batched_angular_grid_summary(input_features, valid, self.aggregate_grid_size)
            selected_summary = summary.gather(1, gather_index[..., None].expand(-1, -1, summary.shape[-1]))
            selected_summary = selected_summary.masked_fill(~reference_mask[..., None], 0.0)
            selected_is_calo = element_type.gather(1, gather_index) == 2
            centroid_eta = selected_summary[..., 3]
            centroid_phi = torch.atan2(selected_summary[..., 4], selected_summary[..., 5])
            selected_eta = torch.where(selected_is_calo, centroid_eta, selected_eta)
            selected_phi = torch.where(selected_is_calo, centroid_phi, selected_phi)
            log_energy = selected_summary[..., 2]
            log_pt = torch.log(torch.expm1(log_energy).clamp_min(1.0e-8) / torch.cosh(selected_eta).clamp_min(1.0))
            scale_anchors = torch.where(reference_mask[..., None], torch.stack([log_pt, log_energy], dim=-1), 0.0)
            scale_anchor_mask = reference_mask & selected_is_calo

        reference = torch.stack([selected_eta, selected_phi], dim=-1).masked_fill(~reference_mask[..., None], 0.0)
        position_features = torch.stack(
            [
                reference[..., 0],
                torch.sin(reference[..., 1]),
                torch.cos(reference[..., 1]),
            ],
            dim=-1,
        )
        seed_memory = memory.gather(1, gather_index[..., None].expand(-1, -1, memory.shape[-1])).masked_fill(~reference_mask[..., None], 0)
        seeded = slots + self.seed_projection(seed_memory) + self.reference_embedding(position_features).to(memory.dtype)
        slots = torch.where(reference_mask[..., None], seeded, slots)
        if self.aggregate_projection is not None:
            slots = torch.where(reference_mask[..., None], slots + self.aggregate_projection(selected_summary.to(memory.dtype)), slots)
        references = reference
        return slots, references, reference_mask, scale_anchors, scale_anchor_mask

    def _predict(self, slots, references=None, scale_anchors=None, scale_anchor_mask=None, tracker_fit=None, tracker_summary=None):
        normalized_slots = self.output_norm(slots)
        presence = self.presence_head(normalized_slots)
        pid = self.pid_head(normalized_slots)
        if references is None:
            momentum = self.momentum_head(normalized_slots)
            phi_direction = F.normalize(momentum[..., 2:4], dim=-1, eps=1e-6)
            momentum = torch.cat([momentum[..., :2], phi_direction, momentum[..., 4:5]], dim=-1)
        else:
            scales = self.scale_head(normalized_slots)
            if scale_anchors is not None:
                scales = torch.where(scale_anchor_mask.unsqueeze(-1), scales + scale_anchors.to(scales.dtype), scales)
            if self.tracker_fit_correction and tracker_fit is not None:
                log_pt, fit_valid = tracker_fit
                # Match inference's physical PID selection. A reliable tracker
                # fit must not override a photon/neutral-hadron prediction.
                physical_pid = pid[..., 1:].argmax(dim=-1) + 1
                charged = (physical_pid == 1) | (physical_pid == 4) | (physical_pid == 5)
                # Preserve the fit's precision through the final addition, even
                # when the backbone/decoder run under BF16 autocast.
                with torch.autocast(device_type=slots.device.type, enabled=False):
                    if isinstance(self.tracker_pt_correction, Int8Linear):
                        correction = self.tracker_pt_correction(normalized_slots.float())
                    else:
                        correction = F.linear(
                            normalized_slots.float(),
                            self.tracker_pt_correction.weight.float(),
                            self.tracker_pt_correction.bias.float(),
                        )
                    correction = correction.squeeze(-1)
                    fitted_pt = log_pt.float() + self.tracker_fit_max_log_correction * correction.tanh()
                    pt = torch.where(fit_valid & charged, fitted_pt, scales[..., 0].float())
                    scales = torch.stack((pt, scales[..., 1].float()), dim=-1)
            momentum = torch.stack(
                [
                    scales[..., 0],
                    references[..., 0],
                    torch.sin(references[..., 1]),
                    torch.cos(references[..., 1]),
                    scales[..., 1],
                ],
                dim=-1,
            )
        if tracker_summary is not None:
            physical_pid = pid[..., 1:].argmax(-1) + 1
            charged = (physical_pid == 1) | (physical_pid == 4) | (physical_pid == 5)
            correction = self.tracker_momentum_head(tracker_summary)
            pt = momentum[..., 0].float() + charged.float() * correction
            momentum = torch.cat((pt[..., None], momentum[..., 1:].float()), -1)
        pileup = torch.zeros_like(presence)
        return presence, pid, momentum, pileup

    def _group_hits(self, slots, memory, memory_mask, input_features):
        """Hard predicted membership, followed by linear-memory detector-wise pooling."""
        hit_keys = F.normalize(self.hit_grouping_hit(memory).float(), dim=-1)
        slot_keys = F.normalize(self.hit_grouping_slot(slots).float(), dim=-1)
        background = self.hit_grouping_background(memory).float()
        if self.hit_grouping_sparse:
            summary, tracker_summary = pool_hit_associations(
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
        batch_size, num_elements, width = memory.shape
        valid = memory_mask.bool()
        event = torch.arange(batch_size, device=memory.device)[:, None]
        discard = batch_size * self.num_slots * 2
        pooled = memory.new_zeros((discard + 1, width))
        counts = memory.new_zeros(discard + 1, dtype=torch.float32)
        energy = memory.new_zeros(discard + 1, dtype=torch.float32)
        destinations = []
        # Hits are chunked along the padded element axis for every event at
        # once. Only the winning indices are retained: no hit-by-slot affinity
        # matrix survives a chunk, even during backward through the pooled
        # features. Background winners and padding go to a discarded row.
        slot_keys_t = slot_keys.transpose(1, 2)
        for start in range(0, num_elements, self.hit_grouping_chunk_size):
            chunk = slice(start, start + self.hit_grouping_chunk_size)
            with torch.no_grad():
                score = 10.0 * torch.matmul(hit_keys[:, chunk], slot_keys_t)
                winner = torch.cat([score, background[:, chunk]], dim=-1).argmax(dim=-1)
                chosen = valid[:, chunk] & (winner < self.num_slots)
                detector = (input_features[:, chunk, 0] == 2).long()
                flat = torch.where(chosen, winner * 2 + detector, -1)
                destinations.append(flat)
                index = torch.where(chosen, event * (self.num_slots * 2) + flat, discard).reshape(-1)
            # The reduction remains differentiable with respect to hit
            # embeddings, while the hard membership is trained separately by
            # the supervised grouping loss.
            pooled.index_add_(0, index, memory[:, chunk].reshape(-1, width))
            counts.index_add_(0, index, torch.ones_like(index, dtype=torch.float32))
            energy.index_add_(0, index, input_features[:, chunk, 5].float().clamp_min(0).reshape(-1))
        pooled = pooled[:-1].view(batch_size, self.num_slots, 2, width)
        counts = counts[:-1].view(batch_size, self.num_slots, 2)
        energy = energy[:-1].view(batch_size, self.num_slots, 2)
        mean = pooled.float() / counts.clamp_min(1).unsqueeze(-1)
        summary = torch.cat([mean[:, :, 0], mean[:, :, 1], torch.log1p(counts), torch.log1p(energy[:, :, 1:2])], dim=-1)
        slots = slots + self.hit_grouping_projection(summary.to(slots.dtype))
        tracker_geometry = None
        if self.tracker_group_readout:
            destination = torch.cat(destinations, dim=1) if destinations else valid.long()
            geometry = []
            for event_idx in range(batch_size):
                selected = torch.nonzero(destination[event_idx] >= 0, as_tuple=False).squeeze(-1)
                flat = destination[event_idx, selected]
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
            _, tracker_summary = pool_hit_associations(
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

    def forward(self, memory, memory_mask, input_features=None):
        memory_mask = memory_mask.bool()
        references = reference_mask = memory_positions = None
        scale_anchors = scale_anchor_mask = None
        tracker_fit_valid = None
        tracker_fit = None
        tracker_summary = None
        if self.query_init == "input-conditioned":
            slots, references, reference_mask, scale_anchors, scale_anchor_mask = self._input_conditioned_queries(memory, memory_mask, input_features)
            grouping = None
            if self.hit_grouping:
                slots, grouping, tracker_geometry, tracker_summary = self._group_hits(slots, memory, memory_mask, input_features)
                if tracker_geometry is not None:
                    log_pt, fit_valid = tracker_geometry
                    # Keep calorimeter seed anchors in both readout modes.
                    fit_valid = fit_valid & ~scale_anchor_mask
                    if self.tracker_fit_correction:
                        # Keep the ordinary readout for invalid fits and neutral
                        # predictions, including its independently learned energy.
                        tracker_fit = (log_pt, fit_valid)
                    else:
                        # Legacy mode supplies pT and massless seed energy priors.
                        tracker_anchors = torch.stack((log_pt, log_pt + torch.log(torch.cosh(references[..., 0].clamp(-10, 10)))), dim=-1)
                        scale_anchors = torch.where(fit_valid[..., None], tracker_anchors, scale_anchors)
                        scale_anchor_mask = scale_anchor_mask | fit_valid
                    tracker_fit_valid = fit_valid
            memory_positions = torch.stack(
                [
                    torch.nan_to_num(
                        input_features[..., 2].float(),
                        nan=0.0,
                        posinf=10.0,
                        neginf=-10.0,
                    ).clamp(-10.0, 10.0),
                    torch.atan2(input_features[..., 3].float(), input_features[..., 4].float()),
                ],
                dim=-1,
            )
        else:
            slots = self.queries.expand(memory.shape[0], -1, -1)
            grouping = None

        outputs = []
        for layer_index, layer in enumerate(self.layers):
            if self.attention_mode == "sectorized":
                slots = layer(
                    slots,
                    memory,
                    memory_mask,
                    references,
                    reference_mask,
                    memory_positions,
                    num_sectors=self.num_sectors,
                    sector_neighbors=self.sector_neighbors,
                )
            else:
                slots = layer(slots, memory, memory_mask)
            if references is not None:
                normalized_slots = self.output_norm(slots)
                delta = torch.tanh(self.reference_delta_heads[layer_index](normalized_slots))
                step_size = self.reference_update_scale or 1.0
                eta = references[..., 0] + step_size * delta[..., 0]
                phi = references[..., 1] + step_size * delta[..., 1]
                references = torch.stack([eta, torch.atan2(torch.sin(phi), torch.cos(phi))], dim=-1)
            is_final_layer = layer_index == len(self.layers) - 1
            if self.use_auxiliary_losses or is_final_layer:
                outputs.append(self._predict(slots, references, scale_anchors, scale_anchor_mask, tracker_fit, tracker_summary))

        auxiliary_predictions = tuple(outputs[:-1]) if self.use_auxiliary_losses else ()
        return ParticleSetDecoderOutput(
            predictions=outputs[-1],
            auxiliary_predictions=auxiliary_predictions,
            hit_grouping=grouping,
            tracker_group_fit_valid=tracker_fit_valid,
        )
