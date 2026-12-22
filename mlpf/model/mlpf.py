import math
import time
from typing import Union, List, Optional, NamedTuple

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from mlpf.logger import _logger
from mlpf.model.gnnlsh import CombinedGraphLayer
from mlpf.model.hit_type_encoding import HIT_TYPE_COLUMN, HitTypeEncoding
from mlpf.model.onnx_attention import export_attention
from mlpf.model.quantization import enable_int8_projections, int8_linear

try:
    from mlpf.model.litept import LitePTLayer
except ImportError:
    LitePTLayer = None

from mlpf.model.hept import HEPTLayer, trunc_normal_
from mlpf.model.heptv2 import HEPTv2Layer, fixed_point_coordinates, float_coordinates, heptv2_padding_layout
from mlpf.model.input_normalization import InputNormalization
from mlpf.model.feature_bag import FeatureBag
from mlpf.model.calo_entry import ClusterCentroid, MultiSourceTrackCaloEntry, TrackCaloEntry
from mlpf.model.tracker_features import TrackerDoubletFeatures
from mlpf.model.set_decoder import ParticleSetDecoder

from mlpf.model import varlen_attention
from mlpf.conf import (
    MLPFConfig,
    Activation,
    AttentionType,
    BackboneMode,
    ModelType,
    OutputMode,
    InputEncoding,
    LearnedRepresentationMode,
    RegressionMode,
    KernelType,
    Dataset,
)


def get_activation(activation: Activation):
    activation = Activation(activation)
    if activation == Activation.ELU:
        act = nn.ELU
    elif activation == Activation.RELU:
        act = nn.ReLU
    elif activation == Activation.RELU6:
        act = nn.ReLU6
    elif activation == Activation.LEAKYRELU:
        act = nn.LeakyReLU
    elif activation == Activation.GELU:
        act = nn.GELU
    else:
        raise ValueError(f"Unknown activation {activation}")
    return act


def count_parameters(model):
    if isinstance(model, torch.nn.Parameter):
        return model.numel() if model.requires_grad else 0
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def infer_num_heads(embed_dim: int, preferred_heads: Optional[int] = None) -> int:
    candidates = []
    if preferred_heads is not None:
        candidates.append(preferred_heads)
    candidates.extend([8, 4, 2, 1])
    for num_heads in candidates:
        if num_heads and embed_dim % num_heads == 0:
            return num_heads
    return 1


class PackedJaggedTensor(NamedTuple):
    values: torch.Tensor
    offsets: torch.Tensor
    cu_seqlens: torch.Tensor
    batch_size: int
    max_seqlen: int

    def with_values(self, values):
        return PackedJaggedTensor(values, self.offsets, self.cu_seqlens, self.batch_size, self.max_seqlen)


def is_jagged_tensor(tensor):
    return isinstance(tensor, PackedJaggedTensor)


def dense_to_jagged(tensor, mask):
    valid = mask.bool()
    valid_lengths = valid.sum(dim=-1)
    offsets = torch.nn.functional.pad(valid_lengths.cumsum(dim=0), (1, 0))
    return PackedJaggedTensor(tensor[valid], offsets, offsets.to(torch.int32), tensor.shape[0], tensor.shape[1])


def jagged_to_dense(tensor, mask):
    output = tensor.values.new_zeros((*mask.shape, tensor.values.shape[-1]))
    return output.masked_scatter(mask.bool().unsqueeze(-1), tensor.values)


class SimpleMultiheadAttention(nn.MultiheadAttention):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        device=None,
        dtype=None,
        export_onnx_fused=False,
        attention_type: AttentionType = AttentionType.SIMPLE,
        attention_backend="auto",
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        bias = True
        batch_first = True
        super().__init__(embed_dim, num_heads, dropout, bias=bias, batch_first=batch_first, **factory_kwargs)
        self.head_dim = int(embed_dim // num_heads)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=bias, **factory_kwargs)
        self.export_onnx_fused = export_onnx_fused
        self.onnx_attention_dtype = None
        self.onnx_attention_format = None
        self.attention_type = AttentionType(attention_type)
        # Kernel for jagged flash attention (see mlpf.model.varlen_attention); "auto" falls back to nested-tensor SDPA
        # where no packed kernel can run.
        self.attention_backend = attention_backend
        self.int8_projections = False
        varlen_attention.check_backend(attention_backend)
        if attention_backend != "auto" and self.attention_type != AttentionType.FLASH:
            raise ValueError(f"attention_backend='{attention_backend}' requires attention_type='flash'")
        if attention_backend != "auto" and (self.head_dim < 8 or self.head_dim > 256 or self.head_dim % 8 != 0):
            raise ValueError(f"attention_backend='{attention_backend}' requires head_dim to be a multiple of 8 between 8 and 256")
        self.attn_params = {
            AttentionType.SIMPLE: [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION],
            AttentionType.MATH: [SDPBackend.MATH],
            AttentionType.FLASH: [SDPBackend.FLASH_ATTENTION],
        }

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, need_weights=False, key_padding_mask=None) -> torch.Tensor:
        # q, k, v: 3D tensors (batch_size, seq_len, embed_dim), embed_dim = num_heads*head_dim
        jagged_input = is_jagged_tensor(q)
        exporting = torch.onnx.is_in_onnx_export() and self.onnx_attention_format is not None
        export_path = self.export_onnx_fused or exporting
        if jagged_input != is_jagged_tensor(k) or jagged_input != is_jagged_tensor(v):
            raise ValueError("q, k, and v must all use the same dense or jagged layout")
        if jagged_input and (key_padding_mask is not None or export_path):
            raise ValueError("Jagged attention does not use padding masks and cannot use the ONNX-fused path")
        if self.attention_backend != "auto" and not jagged_input:
            raise ValueError(f"attention_backend='{self.attention_backend}' requires packed jagged q, k, and v")

        if jagged_input:
            bs = q.batch_size
            q_values, k_values, v_values = q.values, k.values, v.values
        else:
            bs = q.size(0)
            k_len = k.size(1)
            q_values, k_values, v_values = q, k, v
        head_dim = self.head_dim
        num_heads = self.num_heads

        # split stacked in_proj_weight, in_proj_bias to q, k, v matrices
        wq, wk, wv = torch.split(self.in_proj_weight, [self.embed_dim, self.embed_dim, self.embed_dim], dim=0)
        bq, bk, bv = torch.split(self.in_proj_bias, [self.embed_dim, self.embed_dim, self.embed_dim], dim=0)

        if self.int8_projections:
            q_values = int8_linear(q_values, wq, bq, training=self.training)
            k_values = int8_linear(k_values, wk, bk, training=self.training)
            v_values = int8_linear(v_values, wv, bv, training=self.training)
        else:
            q_values = torch.matmul(q_values, wq.T)
            k_values = torch.matmul(k_values, wk.T)
            v_values = torch.matmul(v_values, wv.T)
            # ROCm Inductor 2.7 can fuse autocast matmul+bias into addmm without
            # casting the FP32 bias. Cast to the actual matmul output dtype first.
            q_values = q_values + bq.to(q_values.dtype)
            k_values = k_values + bk.to(k_values.dtype)
            v_values = v_values + bv.to(v_values.dtype)

        dropout_p = self.dropout if self.training else 0.0
        packed_backend = None
        if jagged_input and self.attention_type == AttentionType.FLASH:
            packed_backend = varlen_attention.select_backend(self.attention_backend, q_values.device, dropout_p)

        # for pytorch internal scaled dot product attention, we need (bs, num_heads, seq_len, head_dim)
        if jagged_input and packed_backend is not None:
            q_attn = q_values.reshape(-1, num_heads, head_dim)
            k_attn = k_values.reshape(-1, num_heads, head_dim)
            v_attn = v_values.reshape(-1, num_heads, head_dim)
        elif jagged_input:
            nested_qkv = []
            for tensor in (q_values, k_values, v_values):
                nested = torch.nested.nested_tensor_from_jagged(
                    tensor.reshape(-1, num_heads, head_dim),
                    q.offsets,
                    min_seqlen=1,
                    max_seqlen=q.max_seqlen,
                )
                nested_qkv.append(nested.transpose(1, 2))
            q_attn, k_attn, v_attn = nested_qkv
        else:
            q_attn = q_values.reshape(bs, -1, num_heads, head_dim).transpose(1, 2)
            k_attn = k_values.reshape(bs, -1, num_heads, head_dim).transpose(1, 2)
            v_attn = v_values.reshape(bs, -1, num_heads, head_dim).transpose(1, 2)
        # Dense flash SDPA does not accept a non-null mask. Callers that need
        # correct variable-length flash attention must pass jagged q/k/v.
        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: [bs, seq_len], True where elements are to be ignored
            # scaled_dot_product_attention expects attn_mask: [bs, 1, 1, seq_len], False where elements are to be ignored
            if self.attention_type == AttentionType.FLASH and not export_path:
                raise ValueError("Dense flash attention cannot use key_padding_mask; enable jagged attention")
            else:
                attn_mask = ~key_padding_mask.view(bs, 1, 1, k_len)

        if packed_backend is not None:
            # "torch" gets nested-tensor SDPA's arguments (int32 offsets, the padded length as max_seqlen, softmax scale
            # sqrt(1 / head_dim)), so it gives bit-identical results to that path; flash-attn keeps its default scale.
            attn_output = varlen_attention.varlen_attention(
                packed_backend,
                q_attn,
                k_attn,
                v_attn,
                q.cu_seqlens,
                k.cu_seqlens,
                q.max_seqlen,
                k.max_seqlen,
                dropout_p=dropout_p,
                scale=math.sqrt(1.0 / head_dim) if packed_backend == "torch" else None,
            )
        elif export_path:
            if self.onnx_attention_dtype is not None:
                q_attn, k_attn, v_attn = (t.to(self.onnx_attention_dtype) for t in (q_attn, k_attn, v_attn))
            valid = ~key_padding_mask if key_padding_mask is not None else torch.ones_like(k_values[..., 0], dtype=torch.bool)
            if torch.onnx.is_in_onnx_export():
                attn_output = export_attention(
                    q_attn, k_attn, v_attn, valid, attention_format=self.onnx_attention_format or "attention24", head_dim=self.head_dim
                )
            else:
                with sdpa_kernel(SDPBackend.MATH):
                    attn_output = torch.nn.functional.scaled_dot_product_attention(
                        q_attn, k_attn, v_attn, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
                    )
        else:
            with sdpa_kernel(self.attn_params[self.attention_type]):
                attn_output = torch.nn.functional.scaled_dot_product_attention(
                    q_attn, k_attn, v_attn, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
                )

        # Keep residual paths type-stable for half-precision ONNX export.
        attn_output = attn_output.to(q_values.dtype)

        # in case running with pytorch internal scaled dot product attention, reshape back to the original shape
        if jagged_input:
            if packed_backend is not None:
                attn_output = attn_output.reshape(-1, num_heads * head_dim)
            else:
                attn_output = attn_output.transpose(1, 2).values().reshape(-1, num_heads * head_dim)
        else:
            attn_output = attn_output.transpose(1, 2).reshape(bs, -1, num_heads * head_dim)

        # assert list(attn_output.size()) == [bs, seq_len, num_heads * head_dim]
        if self.int8_projections:
            attn_output = int8_linear(attn_output, self.out_proj.weight, self.out_proj.bias, training=self.training)
        else:
            attn_output_projected = torch.matmul(attn_output, self.out_proj.weight.T)
            attn_output = attn_output_projected + self.out_proj.bias.to(attn_output_projected.dtype)
        if jagged_input:
            attn_output = q.with_values(attn_output)
        return attn_output, None


class PreLnSelfAttentionLayer(nn.Module):
    def __init__(
        self,
        name="",
        activation: Activation = Activation.ELU,
        embedding_dim=128,
        num_heads=2,
        width=128,
        dropout_mha=0.1,
        dropout_ff=0.1,
        attention_type: AttentionType = AttentionType.SIMPLE,
        learnable_queries=False,
        elems_as_queries=False,
        export_onnx_fused=False,
        save_attention=False,
        attention_backend="auto",
    ):
        super(PreLnSelfAttentionLayer, self).__init__()
        self.name = name

        self.attention_type = AttentionType(attention_type)
        self.act = get_activation(activation)

        _logger.info("layer {} using attention_type={} (SimpleMultiheadAttention)".format(self.name, self.attention_type))
        self.mha = SimpleMultiheadAttention(
            embedding_dim,
            num_heads,
            dropout=dropout_mha,
            export_onnx_fused=export_onnx_fused,
            attention_type=self.attention_type,
            attention_backend=attention_backend,
        )

        self.norm0 = torch.nn.LayerNorm(embedding_dim)
        self.norm1 = torch.nn.LayerNorm(embedding_dim)
        self.seq = torch.nn.Sequential(nn.Linear(embedding_dim, width), self.act(), nn.Linear(width, embedding_dim), self.act())
        self.dropout = torch.nn.Dropout(dropout_ff)

        self.learnable_queries = learnable_queries
        self.elems_as_queries = elems_as_queries
        if self.learnable_queries:
            self.queries = nn.Parameter(torch.zeros(1, 1, embedding_dim), requires_grad=True)
            trunc_normal_(self.queries, std=0.02)

        # options for saving the attention matrix
        self.save_attention = save_attention
        self.att_mat_idx = 0
        self.outdir = "."

        self.mha_res_norm = None
        self.ffn_res_norm = None
        self.input_norm = None
        self.seq_len = 0

    def forward(self, x, mask, initial_embedding):
        jagged_input = is_jagged_tensor(x)
        self.input_norm = (x.values if jagged_input else x).norm().detach()
        self.seq_len = mask.shape[1] if jagged_input else x.shape[1]

        if mask is not None and not jagged_input:
            mask_ = mask.unsqueeze(-1)

        residual = x
        x_norm = x.with_values(self.norm0(x.values)) if jagged_input else self.norm0(x)

        q = x_norm

        if self.learnable_queries:
            if jagged_input:
                raise ValueError("Learnable per-element queries are not supported with jagged attention")
            q = self.queries.expand(*x.shape)
        elif self.elems_as_queries:
            q = initial_embedding
        if mask is not None and not jagged_input:
            q = q * mask_

        key_padding_mask = None if jagged_input or mask is None else ~mask.bool()
        mha_out = self.mha(q, x_norm, x_norm, need_weights=False, key_padding_mask=key_padding_mask)[0]

        self.mha_res_norm = (mha_out.values if jagged_input else mha_out).norm().detach()

        x = residual.with_values(residual.values + mha_out.values) if jagged_input else residual + mha_out
        residual = x
        x_norm = x.with_values(self.norm1(x.values)) if jagged_input else self.norm1(x)
        if jagged_input:
            ffn_out = x.with_values(self.dropout(self.seq(x_norm.values)))
        else:
            ffn_out = self.dropout(self.seq(x_norm))

        self.ffn_res_norm = (ffn_out.values if jagged_input else ffn_out).norm().detach()

        x = residual.with_values(residual.values + ffn_out.values) if jagged_input else residual + ffn_out
        if mask is not None and not jagged_input:
            x = x * mask_
        return x


class TaskQueryAttentionReadout(nn.Module):
    def __init__(
        self,
        name="",
        activation: Activation = Activation.ELU,
        embedding_dim=128,
        num_heads=2,
        width=128,
        dropout_mha=0.1,
        dropout_ff=0.1,
        attention_type: AttentionType = AttentionType.SIMPLE,
        export_onnx_fused=False,
    ):
        super(TaskQueryAttentionReadout, self).__init__()
        self.name = name
        self.attention_type = AttentionType(attention_type)
        self.act = get_activation(activation)

        _logger.info("readout {} using attention_type={} (SimpleMultiheadAttention)".format(self.name, self.attention_type))
        self.mha = SimpleMultiheadAttention(
            embedding_dim,
            num_heads,
            dropout=dropout_mha,
            export_onnx_fused=export_onnx_fused,
            attention_type=self.attention_type,
        )

        self.query_norm = torch.nn.LayerNorm(embedding_dim)
        self.key_norm = torch.nn.LayerNorm(embedding_dim)
        self.post_norm = torch.nn.LayerNorm(embedding_dim)
        self.ffn = torch.nn.Sequential(nn.Linear(embedding_dim, width), self.act(), nn.Linear(width, embedding_dim), self.act())
        self.dropout = torch.nn.Dropout(dropout_ff)

    def forward(self, x, mask, query):
        residual = x
        x_norm = self.key_norm(x)
        q = self.query_norm(query.expand(x.shape[0], 1, -1))

        key_padding_mask = None
        if mask is not None:
            key_padding_mask = ~mask if mask.dtype == torch.bool else mask <= 0

        attn_out = self.mha(q, x_norm, x_norm, need_weights=False, key_padding_mask=key_padding_mask)[0]
        attn_out = attn_out.expand(-1, x.shape[1], -1)

        x = residual + attn_out
        residual = x
        x_norm = self.post_norm(x)
        ffn_out = self.ffn(x_norm)
        ffn_out = self.dropout(ffn_out)
        x = residual + ffn_out

        if mask is not None:
            x = x * (mask.unsqueeze(-1).to(x.dtype) if mask.dtype == torch.bool else mask.unsqueeze(-1))
        return x


def ffn(input_dim, output_dim, width, act, dropout):
    return nn.Sequential(
        nn.Linear(input_dim, width),
        act(),
        torch.nn.LayerNorm(width),
        nn.Dropout(dropout),
        nn.Linear(width, output_dim),
    )


CALO_NEIGHBORHOOD_SCALE_NAMES = ("small", "medium", "large")
CALO_NEIGHBORHOOD_BASE_FEATURE_NAMES = (
    "count_log",
    "energy_sum_log",
    "energy_max_log",
    "energy_l2_log",
    "hit_energy_fraction",
    "ecal_energy_sum_log",
    "hcal_energy_sum_log",
    "ecal_energy_fraction",
    "hcal_energy_fraction",
    "other_energy_fraction",
    "centroid_delta_eta",
    "centroid_delta_phi",
    "centroid_delta_depth",
    "sigma_eta",
    "sigma_phi",
    "sigma_depth",
    "early_energy_fraction",
    "late_energy_fraction",
    "time_mean_norm",
    "centroid_delta_time",
    "sigma_time",
    "centroid_distance",
    "is_energy_max",
)
CALO_NEIGHBORHOOD_FEATURE_NAMES = tuple(
    f"calo_{scale}_{feature}" for scale in CALO_NEIGHBORHOOD_SCALE_NAMES for feature in CALO_NEIGHBORHOOD_BASE_FEATURE_NAMES
) + ("calo_energy_small_over_large", "calo_energy_medium_over_large")


class CalorimeterNeighborhoodFeatures(nn.Module):
    """Compact multi-scale calorimeter reductions on regular angular grids."""

    FINE_ANGULAR_BIN_SIZE = 0.025
    ETA_MIN = -5.0
    ETA_MAX = 5.0
    NUM_SCALES = len(CALO_NEIGHBORHOOD_SCALE_NAMES)
    NUM_OUTPUT_FEATURES = len(CALO_NEIGHBORHOOD_FEATURE_NAMES)
    OUTPUT_FEATURE_NAMES = CALO_NEIGHBORHOOD_FEATURE_NAMES
    POSITION_SCALE_MM = 3000.0
    TIME_SCALE_NS = 10.0

    def _summarize_scale(
        self,
        scale,
        batch_index,
        fine_eta_bin,
        fine_phi_bin,
        valid,
        energy,
        eta,
        phi,
        depth,
        time,
        subdetector,
    ):
        divisor = 1 << scale
        eta_bin = torch.div(fine_eta_bin, divisor, rounding_mode="floor")
        phi_bin = torch.div(fine_phi_bin, divisor, rounding_mode="floor")
        num_eta_bins = math.ceil((self.ETA_MAX - self.ETA_MIN) / (self.FINE_ANGULAR_BIN_SIZE * divisor))
        num_phi_bins = math.ceil((2.0 * math.pi) / (self.FINE_ANGULAR_BIN_SIZE * divisor))
        keys = (batch_index * num_eta_bins + eta_bin) * num_phi_bins + phi_bin
        occupied_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        num_occupied_bins = occupied_keys.shape[0]

        weight = valid.to(torch.float32)
        weighted_energy = energy * weight
        sin_phi = torch.sin(phi)
        cos_phi = torch.cos(phi)
        values = torch.stack(
            [
                weight,
                weighted_energy,
                weighted_energy * eta,
                weighted_energy * eta.square(),
                weighted_energy * sin_phi,
                weighted_energy * cos_phi,
                weighted_energy * depth,
                weighted_energy * depth.square(),
                weighted_energy * time,
                weighted_energy * time.square(),
                weighted_energy * (subdetector == 0),
                weighted_energy * (subdetector == 1),
                weighted_energy * (subdetector == 2),
                weighted_energy.square(),
            ],
            dim=-1,
        )
        reductions = torch.zeros((num_occupied_bins, values.shape[-1]), dtype=torch.float32, device=values.device)
        reduction_indices = inverse.unsqueeze(-1).expand_as(values)
        reductions.scatter_add_(0, reduction_indices, values)

        max_energy = torch.zeros(num_occupied_bins, dtype=torch.float32, device=values.device)
        max_energy.scatter_reduce_(0, inverse, weighted_energy, reduce="amax", include_self=True)
        min_depth = torch.full((num_occupied_bins,), torch.inf, dtype=torch.float32, device=values.device)
        max_depth = torch.full((num_occupied_bins,), -torch.inf, dtype=torch.float32, device=values.device)
        min_depth.scatter_reduce_(0, inverse, torch.where(valid, depth, torch.inf), reduce="amin", include_self=True)
        max_depth.scatter_reduce_(0, inverse, torch.where(valid, depth, -torch.inf), reduce="amax", include_self=True)

        local = reductions[inverse]
        local_energy = local[:, 1]
        safe_energy = local_energy.clamp_min(1.0e-8)
        mean_eta = local[:, 2] / safe_energy
        mean_depth = local[:, 6] / safe_energy
        mean_time = local[:, 8] / safe_energy
        mean_phi = torch.atan2(local[:, 4], local[:, 5])
        delta_eta = eta - mean_eta
        delta_phi = torch.atan2(torch.sin(phi - mean_phi), torch.cos(phi - mean_phi))
        delta_depth = depth - mean_depth

        variance_eta = (local[:, 3] / safe_energy - mean_eta.square()).clamp_min(0.0)
        circular_resultant = torch.sqrt(local[:, 4].square() + local[:, 5].square()) / safe_energy
        variance_phi = (2.0 * (1.0 - circular_resultant.clamp(max=1.0))).clamp_min(0.0)
        variance_depth = (local[:, 7] / safe_energy - mean_depth.square()).clamp_min(0.0)
        variance_time = (local[:, 9] / safe_energy - mean_time.square()).clamp_min(0.0)

        depth_midpoint = 0.5 * (min_depth[inverse] + max_depth[inverse])
        early_energy = torch.where(valid & (depth <= depth_midpoint), energy, 0.0)
        early_reduction = torch.zeros(num_occupied_bins, dtype=torch.float32, device=values.device)
        early_reduction.scatter_add_(0, inverse, early_energy)
        early_fraction = early_reduction[inverse] / safe_energy

        ecal_hcal_energy = (local[:, 10] + local[:, 11]).clamp_min(1.0e-8)
        features = torch.stack(
            [
                torch.log1p(local[:, 0]),
                torch.log1p(local_energy),
                torch.log1p(max_energy[inverse]),
                torch.log1p(torch.sqrt(local[:, 13])),
                energy / safe_energy,
                torch.log1p(local[:, 10]),
                torch.log1p(local[:, 11]),
                local[:, 10] / ecal_hcal_energy,
                local[:, 11] / ecal_hcal_energy,
                local[:, 12] / safe_energy,
                delta_eta,
                delta_phi,
                delta_depth,
                torch.sqrt(variance_eta),
                torch.sqrt(variance_phi),
                torch.sqrt(variance_depth),
                early_fraction,
                1.0 - early_fraction,
                mean_time / self.TIME_SCALE_NS,
                (time - mean_time) / self.TIME_SCALE_NS,
                torch.sqrt(variance_time) / self.TIME_SCALE_NS,
                torch.sqrt(delta_eta.square() + delta_phi.square()),
                valid & (energy >= max_energy[inverse]),
            ],
            dim=-1,
        )
        features = features * valid.unsqueeze(-1)
        return features, local_energy * weight

    def forward(self, X_features, mask=None):
        geometry = X_features.to(torch.float32)
        batch_size, sequence_length = geometry.shape[:2]
        flat = geometry.reshape(-1, geometry.shape[-1])
        elemtype = flat[:, 0]
        eta = flat[:, 2].clamp(min=self.ETA_MIN, max=self.ETA_MAX - 1.0e-6)
        phi = torch.atan2(flat[:, 3], flat[:, 4])
        energy = flat[:, 5].clamp_min(0.0)
        radius = torch.linalg.vector_norm(flat[:, 6:9], dim=-1)
        depth = radius / self.POSITION_SCALE_MM
        time = flat[:, 9]
        subdetector = flat[:, 10]

        if mask is None:
            flat_mask = torch.ones_like(elemtype, dtype=torch.bool)
        else:
            flat_mask = mask.reshape(-1).to(torch.bool)
        valid = flat_mask & (elemtype == 2)

        batch_index = torch.arange(batch_size, device=flat.device).unsqueeze(1).expand(batch_size, sequence_length).reshape(-1)
        fine_eta_bin = torch.floor((eta - self.ETA_MIN) / self.FINE_ANGULAR_BIN_SIZE).to(torch.int64)
        fine_phi_bin = torch.floor((phi + math.pi) / self.FINE_ANGULAR_BIN_SIZE).to(torch.int64)

        scale_features = []
        scale_energies = []
        for scale in range(self.NUM_SCALES):
            features, local_energy = self._summarize_scale(
                scale,
                batch_index,
                fine_eta_bin,
                fine_phi_bin,
                valid,
                energy,
                eta,
                phi,
                depth,
                time,
                subdetector,
            )
            scale_features.append(features)
            scale_energies.append(local_energy)

        large_energy = scale_energies[-1].clamp_min(1.0e-8)
        scale_ratios = torch.stack([scale_energies[0] / large_energy, scale_energies[1] / large_energy], dim=-1)
        engineered = torch.cat([*scale_features, scale_ratios], dim=-1)
        engineered = torch.nan_to_num(engineered, nan=0.0, posinf=0.0, neginf=0.0)
        engineered = engineered * valid.unsqueeze(-1)
        return engineered.reshape(batch_size, sequence_length, -1).to(X_features.dtype)


TRACKER_NEIGHBORHOOD_SCALE_NAMES = ("small", "large")
TRACKER_SURFACE_BASE_FEATURE_NAMES = (
    "count_log",
    "centroid_delta_eta",
    "centroid_delta_phi",
    "sigma_eta",
    "sigma_phi",
    "time_delta",
    "sigma_time",
    "is_isolated",
)
TRACKER_TRACKLET_BASE_FEATURE_NAMES = (
    "count_log",
    "distinct_surface_count_log",
    "path_span",
    "path_rank",
    "rho_span",
    "abs_z_span",
    "centroid_delta_eta",
    "centroid_delta_phi",
    "sigma_eta",
    "sigma_phi",
    "conformal_linearity",
    "conformal_axis_residual",
    "time_delta",
    "sigma_time",
    "vxd_fraction",
    "inner_fraction",
    "outer_fraction",
)
TRACKER_NEIGHBORHOOD_FEATURE_NAMES = (
    tuple(f"tracker_surface_{scale}_{feature}" for scale in TRACKER_NEIGHBORHOOD_SCALE_NAMES for feature in TRACKER_SURFACE_BASE_FEATURE_NAMES)
    + tuple(f"tracker_tracklet_{scale}_{feature}" for scale in TRACKER_NEIGHBORHOOD_SCALE_NAMES for feature in TRACKER_TRACKLET_BASE_FEATURE_NAMES)
    + (
        "tracker_surface_count_small_over_large",
        "tracker_tracklet_count_small_over_large",
        "tracker_tracklet_surfaces_small_over_large",
    )
)

TRACKER_MOMENTUM_BASE_FEATURE_NAMES = (
    "conformal_offset",
    "curvature_asinh",
    "axis_cos2phi",
    "axis_sin2phi",
    "along_axis_std",
    "relative_transverse_rms",
    "curvature_valid",
    "rz_slope_asinh",
    "rz_intercept_norm",
    "rz_residual_norm",
    "rz_valid",
)
TRACKER_MOMENTUM_FEATURE_NAMES = ("tracker_conformal_u_asinh", "tracker_conformal_v_asinh") + tuple(
    f"tracker_momentum_{scale}_{name}" for scale in TRACKER_NEIGHBORHOOD_SCALE_NAMES for name in TRACKER_MOMENTUM_BASE_FEATURE_NAMES
)


class TrackerNeighborhoodFeatures(nn.Module):
    """GPU-native local-surface and cross-layer tracker-hit summaries."""

    FINE_ANGULAR_BIN_SIZE = 0.025
    SCALE_SHIFTS = (0, 2)
    ETA_MIN = -5.0
    ETA_MAX = 5.0
    MAX_SYSTEMS = 32
    NUM_SIDES = 3
    MAX_LAYERS = 64
    NUM_SURFACES = MAX_SYSTEMS * NUM_SIDES * MAX_LAYERS
    POSITION_SCALE_MM = 3000.0
    CONFORMAL_SCALE_MM = 100.0
    TIME_SCALE_NS = 10.0
    SPEED_OF_LIGHT_MM_PER_NS = 299.792458
    NUM_OUTPUT_FEATURES = len(TRACKER_NEIGHBORHOOD_FEATURE_NAMES)
    OUTPUT_FEATURE_NAMES = TRACKER_NEIGHBORHOOD_FEATURE_NAMES

    def __init__(self, momentum=False):
        super().__init__()
        self.momentum = momentum
        self.OUTPUT_FEATURE_NAMES = TRACKER_NEIGHBORHOOD_FEATURE_NAMES + (TRACKER_MOMENTUM_FEATURE_NAMES if momentum else ())
        self.NUM_OUTPUT_FEATURES = len(self.OUTPUT_FEATURE_NAMES)

    @staticmethod
    def _scatter_sum(inverse, values, num_bins):
        reductions = torch.zeros((num_bins, values.shape[-1]), dtype=torch.float32, device=values.device)
        reductions.scatter_add_(0, inverse.unsqueeze(-1).expand_as(values), values)
        return reductions

    def _surface_summary(
        self,
        batch_index,
        eta_bin,
        phi_bin,
        num_eta_bins,
        num_phi_bins,
        valid,
        surface,
        eta,
        phi,
        time_residual,
    ):
        keys = ((batch_index * self.NUM_SURFACES + surface) * num_eta_bins + eta_bin) * num_phi_bins + phi_bin
        occupied_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        num_bins = occupied_keys.shape[0]
        weight = valid.to(torch.float32)
        sin_phi = torch.sin(phi)
        cos_phi = torch.cos(phi)
        values = torch.stack(
            [
                weight,
                weight * eta,
                weight * eta.square(),
                weight * sin_phi,
                weight * cos_phi,
                weight * time_residual,
                weight * time_residual.square(),
            ],
            dim=-1,
        )
        local = self._scatter_sum(inverse, values, num_bins)[inverse]
        count = local[:, 0]
        safe_count = count.clamp_min(1.0)
        mean_eta = local[:, 1] / safe_count
        mean_phi = torch.atan2(local[:, 3], local[:, 4])
        delta_phi = torch.atan2(torch.sin(phi - mean_phi), torch.cos(phi - mean_phi))
        variance_eta = (local[:, 2] / safe_count - mean_eta.square()).clamp_min(0.0)
        circular_resultant = torch.sqrt(local[:, 3].square() + local[:, 4].square()) / safe_count
        variance_phi = (2.0 * (1.0 - circular_resultant.clamp(max=1.0))).clamp_min(0.0)
        mean_time = local[:, 5] / safe_count
        variance_time = (local[:, 6] / safe_count - mean_time.square()).clamp_min(0.0)
        features = torch.stack(
            [
                torch.log1p(count),
                eta - mean_eta,
                delta_phi,
                torch.sqrt(variance_eta),
                torch.sqrt(variance_phi),
                time_residual - mean_time,
                torch.sqrt(variance_time),
                count <= 1.0,
            ],
            dim=-1,
        )
        return features * valid.unsqueeze(-1), count * weight

    def _tracklet_summary(
        self,
        batch_index,
        eta_bin,
        phi_bin,
        num_eta_bins,
        num_phi_bins,
        valid,
        surface,
        eta,
        phi,
        rho,
        abs_z,
        path,
        conformal_u,
        conformal_v,
        time_residual,
        system,
        z,
    ):
        keys = (batch_index * num_eta_bins + eta_bin) * num_phi_bins + phi_bin
        occupied_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        num_bins = occupied_keys.shape[0]
        weight = valid.to(torch.float32)
        sin_phi = torch.sin(phi)
        cos_phi = torch.cos(phi)
        values = torch.stack(
            [
                weight,
                weight * eta,
                weight * eta.square(),
                weight * sin_phi,
                weight * cos_phi,
                weight * conformal_u,
                weight * conformal_u.square(),
                weight * conformal_v,
                weight * conformal_v.square(),
                weight * conformal_u * conformal_v,
                weight * time_residual,
                weight * time_residual.square(),
                weight * ((system == 1) | (system == 2)),
                weight * ((system == 3) | (system == 4)),
                weight * ((system == 5) | (system == 6)),
            ],
            dim=-1,
        )
        if self.momentum:
            # Reuse bin assignments and the existing scatter pass. Normalize
            # lengths before accumulating the four longitudinal moments.
            r_norm, z_norm = rho / self.POSITION_SCALE_MM, z / self.POSITION_SCALE_MM
            values = torch.cat(
                [values, weight[:, None] * torch.stack([r_norm, r_norm.square(), z_norm, r_norm * z_norm], dim=-1)],
                dim=-1,
            )
        reductions = self._scatter_sum(inverse, values, num_bins)
        local = reductions[inverse]
        count = local[:, 0]
        safe_count = count.clamp_min(1.0)

        min_values = torch.full((num_bins, 3), torch.inf, dtype=torch.float32, device=values.device)
        max_values = torch.full((num_bins, 3), -torch.inf, dtype=torch.float32, device=values.device)
        coordinates = torch.stack([path, rho, abs_z], dim=-1)
        coordinate_indices = inverse.unsqueeze(-1).expand_as(coordinates)
        min_values.scatter_reduce_(0, coordinate_indices, torch.where(valid.unsqueeze(-1), coordinates, torch.inf), reduce="amin", include_self=True)
        max_values.scatter_reduce_(0, coordinate_indices, torch.where(valid.unsqueeze(-1), coordinates, -torch.inf), reduce="amax", include_self=True)
        local_min = min_values[inverse]
        local_max = max_values[inverse]
        spans = torch.where(valid.unsqueeze(-1), local_max - local_min, 0.0)
        path_rank = (path - local_min[:, 0]) / spans[:, 0].clamp_min(1.0e-6)

        # Count unique detector surfaces in each projective bin without a dense
        # one-hot tensor. The compact projective-bin index is part of the key.
        surface_pair_keys = inverse * self.NUM_SURFACES + surface
        occupied_pairs, pair_inverse = torch.unique(surface_pair_keys, sorted=True, return_inverse=True)
        pair_is_valid = torch.zeros(occupied_pairs.shape[0], dtype=torch.int64, device=values.device)
        pair_is_valid.scatter_reduce_(0, pair_inverse, valid.to(torch.int64), reduce="amax", include_self=True)
        pair_bins = torch.div(occupied_pairs, self.NUM_SURFACES, rounding_mode="floor")
        distinct_surfaces = torch.zeros(num_bins, dtype=torch.float32, device=values.device)
        distinct_surfaces.scatter_add_(0, pair_bins, pair_is_valid.to(torch.float32))
        local_distinct_surfaces = distinct_surfaces[inverse]

        mean_eta = local[:, 1] / safe_count
        mean_phi = torch.atan2(local[:, 3], local[:, 4])
        delta_phi = torch.atan2(torch.sin(phi - mean_phi), torch.cos(phi - mean_phi))
        variance_eta = (local[:, 2] / safe_count - mean_eta.square()).clamp_min(0.0)
        circular_resultant = torch.sqrt(local[:, 3].square() + local[:, 4].square()) / safe_count
        variance_phi = (2.0 * (1.0 - circular_resultant.clamp(max=1.0))).clamp_min(0.0)

        mean_u = local[:, 5] / safe_count
        mean_v = local[:, 7] / safe_count
        covariance_u = (local[:, 6] / safe_count - mean_u.square()).clamp_min(0.0)
        covariance_v = (local[:, 8] / safe_count - mean_v.square()).clamp_min(0.0)
        covariance_uv = local[:, 9] / safe_count - mean_u * mean_v
        covariance_trace = covariance_u + covariance_v
        covariance_discriminant = torch.sqrt((covariance_u - covariance_v).square() + 4.0 * covariance_uv.square())
        conformal_linearity = (covariance_discriminant / covariance_trace.clamp_min(1.0e-8)).clamp(max=1.0)
        principal_axis_angle = 0.5 * torch.atan2(2.0 * covariance_uv, covariance_u - covariance_v)
        delta_u = conformal_u - mean_u
        delta_v = conformal_v - mean_v
        conformal_axis_residual = torch.abs(-torch.sin(principal_axis_angle) * delta_u + torch.cos(principal_axis_angle) * delta_v)

        mean_time = local[:, 10] / safe_count
        variance_time = (local[:, 11] / safe_count - mean_time.square()).clamp_min(0.0)
        features = torch.stack(
            [
                torch.log1p(count),
                torch.log1p(local_distinct_surfaces),
                spans[:, 0] / self.POSITION_SCALE_MM,
                path_rank,
                spans[:, 1] / self.POSITION_SCALE_MM,
                spans[:, 2] / self.POSITION_SCALE_MM,
                eta - mean_eta,
                delta_phi,
                torch.sqrt(variance_eta),
                torch.sqrt(variance_phi),
                conformal_linearity,
                conformal_axis_residual,
                time_residual - mean_time,
                torch.sqrt(variance_time),
                local[:, 12] / safe_count,
                local[:, 13] / safe_count,
                local[:, 14] / safe_count,
            ],
            dim=-1,
        )
        momentum_features = features[:, :0]
        if self.momentum:
            along_variance = (0.5 * (covariance_trace + covariance_discriminant)).clamp_min(0.0)
            offset = -torch.sin(principal_axis_angle) * mean_u + torch.cos(principal_axis_angle) * mean_v
            curvature_valid = valid & (local_distinct_surfaces >= 3) & (spans[:, 1] >= 100.0) & (along_variance > 1.0e-10)
            mean_r, mean_z = local[:, 15] / safe_count, local[:, 17] / safe_count
            variance_r = (local[:, 16] / safe_count - mean_r.square()).clamp_min(0.0)
            covariance_rz = local[:, 18] / safe_count - mean_r * mean_z
            slope = covariance_rz / variance_r.clamp_min(1.0e-10)
            rz_valid = valid & (local_distinct_surfaces >= 2) & (spans[:, 1] >= 5.0) & (variance_r > 1.0e-10)
            # Centered residual sums avoid cancellation in nearly straight
            # high-pT tracks (subtracting two similar covariance eigenvalues).
            residuals = torch.stack([conformal_axis_residual, z_norm - mean_z - slope * (r_norm - mean_r)], dim=-1)
            residual_variance = self._scatter_sum(inverse, weight[:, None] * residuals.square(), num_bins)[inverse] / safe_count[:, None]
            momentum_features = (
                torch.stack(
                    [
                        offset * curvature_valid,
                        torch.asinh(2000.0 * offset.abs() / self.CONFORMAL_SCALE_MM) * curvature_valid,
                        torch.cos(2.0 * principal_axis_angle) * curvature_valid,
                        torch.sin(2.0 * principal_axis_angle) * curvature_valid,
                        torch.sqrt(along_variance),
                        torch.sqrt(residual_variance[:, 0] / along_variance.clamp_min(1.0e-10)),
                        curvature_valid,
                        torch.asinh(slope) * rz_valid,
                        (mean_z - slope * mean_r) * rz_valid,
                        torch.sqrt(residual_variance[:, 1]) * rz_valid,
                        rz_valid,
                    ],
                    dim=-1,
                )
                * valid[:, None]
            )
        return features * valid.unsqueeze(-1), count * weight, local_distinct_surfaces * weight, momentum_features

    def forward(self, X_features, mask=None):
        geometry = X_features.to(torch.float32)
        batch_size, sequence_length = geometry.shape[:2]
        flat = geometry.reshape(-1, geometry.shape[-1])
        elemtype = flat[:, 0]
        eta = flat[:, 2].clamp(min=self.ETA_MIN, max=self.ETA_MAX - 1.0e-6)
        phi = torch.atan2(flat[:, 3], flat[:, 4])
        x, y, z = flat[:, 6], flat[:, 7], flat[:, 8]
        time = flat[:, 9]
        system = flat[:, 12].to(torch.int64).clamp(min=0, max=self.MAX_SYSTEMS - 1)
        side = flat[:, 13].to(torch.int64).clamp(min=-1, max=1)
        layer = flat[:, 14].to(torch.int64).clamp(min=0, max=self.MAX_LAYERS - 1)

        if mask is None:
            flat_mask = torch.ones_like(elemtype, dtype=torch.bool)
        else:
            flat_mask = mask.reshape(-1).to(torch.bool)
        valid = flat_mask & (elemtype == 1) & (system >= 1) & (system <= 6)

        rho_sq = x.square() + y.square()
        rho = torch.sqrt(rho_sq)
        abs_z = z.abs()
        path = torch.sqrt(rho_sq + z.square())
        inverse_rho_sq = torch.where(rho_sq > 0.0, self.CONFORMAL_SCALE_MM / rho_sq, 0.0)
        conformal_u = (x * inverse_rho_sq).clamp(min=-8.0, max=8.0)
        conformal_v = (y * inverse_rho_sq).clamp(min=-8.0, max=8.0)
        time_residual = ((time - path / self.SPEED_OF_LIGHT_MM_PER_NS) / self.TIME_SCALE_NS).clamp(min=-10.0, max=10.0)

        batch_index = torch.arange(batch_size, device=flat.device).unsqueeze(1).expand(batch_size, sequence_length).reshape(-1)
        fine_eta_bin = torch.floor((eta - self.ETA_MIN) / self.FINE_ANGULAR_BIN_SIZE).to(torch.int64)
        fine_phi_bin = torch.floor((phi + math.pi) / self.FINE_ANGULAR_BIN_SIZE).to(torch.int64)
        # Collapse calorimeter hits and padding to one harmless bin per event so
        # tracker reductions do not pay for the much larger calorimeter occupancy.
        fine_eta_bin = torch.where(valid, fine_eta_bin, 0)
        fine_phi_bin = torch.where(valid, fine_phi_bin, 0)
        surface = ((system * self.NUM_SIDES + (side + 1)) * self.MAX_LAYERS + layer).clamp(min=0, max=self.NUM_SURFACES - 1)
        surface = torch.where(valid, surface, 0)

        surface_features = []
        tracklet_features = []
        surface_counts = []
        tracklet_counts = []
        tracklet_surface_counts = []
        momentum_features = []
        for shift in self.SCALE_SHIFTS:
            divisor = 1 << shift
            eta_bin = torch.div(fine_eta_bin, divisor, rounding_mode="floor")
            phi_bin = torch.div(fine_phi_bin, divisor, rounding_mode="floor")
            num_eta_bins = math.ceil((self.ETA_MAX - self.ETA_MIN) / (self.FINE_ANGULAR_BIN_SIZE * divisor))
            num_phi_bins = math.ceil((2.0 * math.pi) / (self.FINE_ANGULAR_BIN_SIZE * divisor))
            local_surface_features, surface_count = self._surface_summary(
                batch_index,
                eta_bin,
                phi_bin,
                num_eta_bins,
                num_phi_bins,
                valid,
                surface,
                eta,
                phi,
                time_residual,
            )
            local_tracklet_features, tracklet_count, tracklet_surface_count, local_momentum_features = self._tracklet_summary(
                batch_index,
                eta_bin,
                phi_bin,
                num_eta_bins,
                num_phi_bins,
                valid,
                surface,
                eta,
                phi,
                rho,
                abs_z,
                path,
                conformal_u,
                conformal_v,
                time_residual,
                system,
                z,
            )
            surface_features.append(local_surface_features)
            tracklet_features.append(local_tracklet_features)
            surface_counts.append(surface_count)
            tracklet_counts.append(tracklet_count)
            tracklet_surface_counts.append(tracklet_surface_count)
            momentum_features.append(local_momentum_features)

        ratios = torch.stack(
            [
                surface_counts[0] / surface_counts[-1].clamp_min(1.0),
                tracklet_counts[0] / tracklet_counts[-1].clamp_min(1.0),
                tracklet_surface_counts[0] / tracklet_surface_counts[-1].clamp_min(1.0),
            ],
            dim=-1,
        )
        engineered = torch.cat([*surface_features, *tracklet_features, ratios], dim=-1)
        if self.momentum:
            # Smooth compression preserves inner-layer information that the
            # legacy geometry channels clip. Existing channels retain their order.
            scaled_uv = torch.asinh(torch.stack([x, y], dim=-1) * inverse_rho_sq[:, None])
            engineered = torch.cat([engineered, scaled_uv, *momentum_features], dim=-1)
        engineered = torch.nan_to_num(engineered, nan=0.0, posinf=0.0, neginf=0.0)
        engineered = engineered * valid.unsqueeze(-1)
        return engineered.reshape(batch_size, sequence_length, -1).to(X_features.dtype)


class HitFeatureEngineering(nn.Module):
    """Append inexpensive geometry features to the raw EDM4HEP hit inputs.

    The original feature order is preserved because the regression heads use the
    ET, eta, phi, and energy columns as skip-connection reference values.
    Input-only geometry, grid reductions and optional bounded doublet searches
    run on the same device as the model input and can also be precomputed.
    """

    POSITION_SCALE_MM = 3000.0
    CONFORMAL_SCALE_MM = 1000.0
    TIME_SCALE_NS = 10.0
    SPEED_OF_LIGHT_MM_PER_NS = 299.792458
    NUM_GEOMETRY_FEATURES = 15
    GEOMETRY_FEATURE_NAMES = (
        "position_x_norm",
        "position_y_norm",
        "position_z_norm",
        "rho_norm",
        "radius_norm",
        "sin_theta",
        "cos_theta",
        "barrel_fraction",
        "conformal_u",
        "conformal_v",
        "time_residual_norm",
        "is_ecal",
        "is_hcal",
        "is_other",
        "is_tracker",
    )

    def __init__(self, geometry=True, tracker_neighborhood=True, calorimeter_neighborhood=True, tracker_momentum=False, tracker_doublets=False):
        super().__init__()
        if tracker_momentum and not tracker_neighborhood:
            raise ValueError("tracker_momentum requires tracker_neighborhood")
        self.enable_geometry = geometry
        self.enable_tracker_neighborhood = tracker_neighborhood
        self.enable_calorimeter_neighborhood = calorimeter_neighborhood
        self.tracker_neighborhood = TrackerNeighborhoodFeatures(momentum=tracker_momentum)
        self.enable_tracker_doublets = tracker_doublets
        self.tracker_doublets = TrackerDoubletFeatures()
        self.calorimeter_neighborhood = CalorimeterNeighborhoodFeatures()

    @property
    def num_output_features(self):
        return sum(
            [
                self.NUM_GEOMETRY_FEATURES if self.enable_geometry else 0,
                self.tracker_neighborhood.NUM_OUTPUT_FEATURES if self.enable_tracker_neighborhood else 0,
                self.calorimeter_neighborhood.NUM_OUTPUT_FEATURES if self.enable_calorimeter_neighborhood else 0,
                self.tracker_doublets.NUM_OUTPUT_FEATURES if self.enable_tracker_doublets else 0,
            ]
        )

    @property
    def output_feature_names(self):
        names = ()
        if self.enable_geometry:
            names += self.GEOMETRY_FEATURE_NAMES
        if self.enable_tracker_neighborhood:
            names += self.tracker_neighborhood.OUTPUT_FEATURE_NAMES
        if self.enable_calorimeter_neighborhood:
            names += self.calorimeter_neighborhood.OUTPUT_FEATURE_NAMES
        if self.enable_tracker_doublets:
            names += self.tracker_doublets.OUTPUT_FEATURE_NAMES
        return names

    def forward(self, X_features, mask=None):
        output_features = [X_features]
        if self.enable_geometry:
            # Geometry is evaluated in float32 to avoid overflow and excessive
            # quantization when training the rest of the model in bfloat16.
            geometry = X_features.to(torch.float32)
            x = geometry[..., 6:7]
            y = geometry[..., 7:8]
            z = geometry[..., 8:9]
            time = geometry[..., 9:10]
            subdetector = geometry[..., 10:11]
            elemtype = geometry[..., 0:1]

            rho_sq = x.square() + y.square()
            rho = torch.sqrt(rho_sq)
            radius = torch.sqrt(rho_sq + z.square())
            safe_radius = radius.clamp_min(1.0e-6)

            position_features = torch.cat(
                [
                    x / self.POSITION_SCALE_MM,
                    y / self.POSITION_SCALE_MM,
                    z / self.POSITION_SCALE_MM,
                    rho / self.POSITION_SCALE_MM,
                    radius / self.POSITION_SCALE_MM,
                    rho / safe_radius,
                    z / safe_radius,
                    rho / (rho + z.abs()).clamp_min(1.0e-6),
                ],
                dim=-1,
            ).clamp(min=-4.0, max=4.0)

            # Prompt circular tracks become approximately straight in conformal
            # coordinates. Calorimeter conformal coordinates are intentionally zero.
            is_tracker = elemtype == 1
            inverse_rho_sq = torch.where(rho_sq > 0, self.CONFORMAL_SCALE_MM / rho_sq, torch.zeros_like(rho_sq))
            conformal_features = torch.cat([x * inverse_rho_sq, y * inverse_rho_sq], dim=-1)
            conformal_features = torch.where(is_tracker.expand_as(conformal_features), conformal_features, 0.0).clamp(min=-4.0, max=4.0)

            time_residual = (time - radius / self.SPEED_OF_LIGHT_MM_PER_NS) / self.TIME_SCALE_NS
            time_residual = time_residual.clamp(min=-10.0, max=10.0)
            subdetector_features = torch.cat([subdetector == index for index in range(4)], dim=-1).to(torch.float32)

            engineered = torch.cat([position_features, conformal_features, time_residual, subdetector_features], dim=-1)
            engineered = torch.nan_to_num(engineered, nan=0.0, posinf=0.0, neginf=0.0)
            if mask is not None:
                engineered = engineered * mask.unsqueeze(-1).to(engineered.dtype)
            output_features.append(engineered.to(X_features.dtype))

        if self.enable_tracker_neighborhood:
            output_features.append(self.tracker_neighborhood(X_features, mask))
        if self.enable_calorimeter_neighborhood:
            output_features.append(self.calorimeter_neighborhood(X_features, mask))
        if self.enable_tracker_doublets:
            output_features.append(self.tracker_doublets(X_features, mask))
        return torch.cat(output_features, dim=-1)


def _massless_log_energy(log_pt_ratio, eta, input_pt, input_energy, mask):
    """log(pT * cosh(eta) / input energy), without forming pT or cosh."""
    valid = (input_pt > 0) & (input_energy > 0)
    if mask is not None:
        valid = valid & mask.unsqueeze(-1).bool()
    log_input_pt = torch.where(valid, input_pt.float(), 1.0).log()
    log_input_energy = torch.where(valid, input_energy.float(), 1.0).log()
    abs_eta = eta.detach().float().abs()
    log_cosh = abs_eta + torch.log1p(torch.exp(-2.0 * abs_eta)) - math.log(2.0)
    value = log_pt_ratio.detach().float() + log_input_pt - log_input_energy + log_cosh
    return torch.where(valid & torch.isfinite(value), value, 0.0)


def _decode_log_ratio(log_ratio, anchor):
    anchor = anchor.float()
    valid = anchor > 0
    log_value = log_ratio.float() + torch.where(valid, anchor, 1.0).log()
    # Keep a small margin below log(max_float32) to allow for rounding in exp.
    return torch.where(valid, log_value.clamp_max(math.log(torch.finfo(torch.float32).max) - 1e-4).exp(), 0.0)


class RegressionOutput(nn.Module):
    def __init__(self, mode: RegressionMode, embed_dim, width, act, dropout, elemtypes):
        super(RegressionOutput, self).__init__()
        self.mode = RegressionMode(mode)
        self.elemtypes = elemtypes

        # single output
        if self.mode == RegressionMode.DIRECT or self.mode == RegressionMode.ADDITIVE or self.mode == RegressionMode.MULTIPLICATIVE:
            self.nn = ffn(embed_dim, 1, width, act, dropout)
        elif self.mode == RegressionMode.DIRECT_ELEMTYPE:
            self.nn = ffn(embed_dim, len(self.elemtypes), width, act, dropout)
        elif self.mode == RegressionMode.DIRECT_ELEMTYPE_SPLIT:
            self.nn = nn.ModuleList()
            for elem in range(len(self.elemtypes)):
                self.nn.append(ffn(embed_dim, 1, width, act, dropout))
        # two outputs
        elif self.mode == RegressionMode.LINEAR:
            self.nn = ffn(embed_dim, 2, width, act, dropout)
        elif self.mode == RegressionMode.LINEAR_ELEMTYPE:
            self.nn1 = ffn(embed_dim, len(self.elemtypes), width, act, dropout)
            self.nn2 = ffn(embed_dim, len(self.elemtypes), width, act, dropout)

    def forward(self, elems, x, orig_value):
        if self.mode == RegressionMode.DIRECT:
            nn_out = self.nn(x)
            return nn_out
        elif self.mode == RegressionMode.DIRECT_ELEMTYPE:
            nn_out = self.nn(x)
            elemtype_mask = torch.cat([elems[..., 0:1] == elemtype for elemtype in self.elemtypes], axis=-1)
            nn_out = torch.sum(elemtype_mask.to(nn_out.dtype) * nn_out, axis=-1, keepdims=True)
            return nn_out
        elif self.mode == RegressionMode.DIRECT_ELEMTYPE_SPLIT:
            elem_outs = []
            for elem in range(len(self.elemtypes)):
                elem_outs.append(self.nn[elem](x))
            elemtype_mask = torch.cat([elems[..., 0:1] == elemtype for elemtype in self.elemtypes], axis=-1)
            elem_outs = torch.cat(elem_outs, axis=-1)
            return torch.sum(elem_outs * elemtype_mask.to(elem_outs.dtype), axis=-1, keepdims=True)
        elif self.mode == RegressionMode.ADDITIVE:
            nn_out = self.nn(x)
            return orig_value + nn_out
        elif self.mode == RegressionMode.MULTIPLICATIVE:
            nn_out = self.nn(x)
            return orig_value * nn_out
        elif self.mode == RegressionMode.LINEAR:
            nn_out = self.nn(x)
            return orig_value * nn_out[..., 0:1] + nn_out[..., 1:2]
        elif self.mode == RegressionMode.LINEAR_ELEMTYPE:
            nn_out1 = self.nn1(x)
            nn_out2 = self.nn2(x)
            elemtype_mask = torch.cat([elems[..., 0:1] == elemtype for elemtype in self.elemtypes], axis=-1)
            a = torch.sum(elemtype_mask.to(nn_out1.dtype) * nn_out1, axis=-1, keepdims=True)
            b = torch.sum(elemtype_mask.to(nn_out2.dtype) * nn_out2, axis=-1, keepdims=True)
            return orig_value * a + b


class MLPF(nn.Module):
    def __init__(  # noqa: C901
        self,
        config: MLPFConfig,
    ):
        super(MLPF, self).__init__()

        self.config = config.model
        self.output_mode = OutputMode(self.config.output_mode)
        self.is_hit_dataset = config.dataset in (
            Dataset.CLD_HITS,
            Dataset.CLIC_HITS,
            Dataset.COLLIDERML_HITS,
            Dataset.IDEA_HITS,
            Dataset.ILD_HITS,
            Dataset.MAIA_HITS,
        )
        # General *_full datasets: element type codes follow config.full_elements. Hit
        # feature engineering sees only hit rows, with the legacy tracker=1, calo=2 codes.
        full_elements = tuple(config.full_elements) if config.uses_full_datasets() else ("hit_tracker", "hit_calo")
        self.hit_only_elements = full_elements == ("hit_tracker", "hit_calo")
        self.hit_element_codes = config.hit_element_codes()
        self.hit_type_encoder = (
            HitTypeEncoding(config.dataset) if self.hit_element_codes and getattr(self.config, "hit_type_encoding", "raw") == "categorical" else None
        )
        self.mask_hit_type = bool(self.hit_element_codes) and (getattr(self.config, "zero_hit_type", False) or self.hit_type_encoder is not None)
        self.raw_input_dim = config.input_dim
        hit_feature_config = config.model.hit_feature_engineering
        self.feature_engineering = (
            HitFeatureEngineering(
                geometry=hit_feature_config.geometry,
                tracker_neighborhood=hit_feature_config.tracker_neighborhood,
                tracker_momentum=hit_feature_config.tracker_momentum,
                tracker_doublets=hit_feature_config.tracker_doublets,
                calorimeter_neighborhood=hit_feature_config.calorimeter_neighborhood,
            )
            if self.is_hit_dataset and hit_feature_config.enabled
            else nn.Identity()
        )
        self.input_dim = self.raw_input_dim + (self.feature_engineering.num_output_features if self.uses_hit_feature_engineering else 0)
        if self.hit_type_encoder is not None:
            self.input_dim += self.hit_type_encoder.num_output_features
        self.input_normalization = (
            InputNormalization(self.raw_input_dim, config.normalization_versions()) if config.model.input_normalization else None
        )
        self.feature_bag = FeatureBag(self.raw_input_dim) if config.model.feature_bag else None
        if self.feature_bag is not None:
            self.input_dim = self.feature_bag.num_features
        self.num_classes = config.num_classes
        self.elemtypes_nonzero = config.elemtypes_nonzero

        # Determine architecture parameters based on the chosen type
        self.conv_type = ModelType(self.config.type)
        if self.config.quantization == "int8" and self.conv_type not in (ModelType.ATTENTION, ModelType.HEPTV2):
            raise ValueError("INT8 quantization supports the attention and heptv2 backbones")
        sub_config = getattr(self.config, self.conv_type.value)
        if sub_config is None:
            raise ValueError(f"Missing model.{self.conv_type.value} configuration for model type {self.conv_type.value}")

        # Extract architecture-level parameters
        self.input_encoding = InputEncoding(self.config.input_encoding)
        self.learned_representation_mode = LearnedRepresentationMode(self.config.learned_representation_mode)
        self.task_queries = bool(self.config.task_queries)
        self.backbone_mode = BackboneMode(self.config.backbone.mode)
        self.use_split_backbone = self.backbone_mode == BackboneMode.SPLIT
        self.use_jagged_attention = False
        # One kernel choice for the attention backbone and the set decoder (mlpf.model.varlen_attention);
        # the legacy model.attention.use_flash_attn_varlen=true means "flash_attn".
        self.attention_backend = self.config.attention_backend
        legacy_flash_attn = self.conv_type == ModelType.ATTENTION and self.config.attention.use_flash_attn_varlen
        if legacy_flash_attn:
            if self.attention_backend == "torch":
                raise ValueError("model.attention.use_flash_attn_varlen=true conflicts with model.attention_backend='torch'")
            self.attention_backend = "flash_attn"
        regression_selector_values = self.elemtypes_nonzero
        pt_mode = RegressionMode(self.config.pt_mode)
        eta_mode = RegressionMode(self.config.eta_mode)
        sin_phi_mode = RegressionMode(self.config.sin_phi_mode)
        cos_phi_mode = RegressionMode(self.config.cos_phi_mode)
        energy_mode = RegressionMode(self.config.energy_mode)

        backbone_config = self.config.backbone
        backbone_num_convs = backbone_config.num_convs
        detector_layer_counts = (
            backbone_config.num_tracker_layers,
            backbone_config.num_calo_layers,
            backbone_config.num_common_layers,
        )
        self.use_detector_backbone = all(count is not None for count in detector_layer_counts)
        if self.use_detector_backbone:
            self.num_tracker_layers, self.num_calo_layers, self.num_common_layers = detector_layer_counts
            if sum(detector_layer_counts) != backbone_num_convs:
                raise ValueError(
                    "Detector-specific attention layers must preserve the backbone budget: "
                    "num_tracker_layers + num_calo_layers + num_common_layers "
                    f"must equal backbone.num_convs ({backbone_num_convs})"
                )
        else:
            self.num_tracker_layers = 0
            self.num_calo_layers = 0
            self.num_common_layers = backbone_num_convs

        # Extract parameters from the sub-config per model type
        self.num_convs = backbone_num_convs
        activation = Activation(sub_config.activation)
        self.act = get_activation(activation)
        head_dropout_ff = sub_config.dropout_ff
        backbone_dropout_ff = sub_config.dropout_ff
        backbone_dropout_mha = 0.0
        backbone_ffn_width = None
        export_onnx_fused = False

        if self.conv_type == ModelType.ATTENTION:
            num_heads = sub_config.num_heads
            head_dim = sub_config.head_dim
            attention_type = sub_config.attention_type
            backbone_dropout_mha = sub_config.dropout_conv_id_mha
            backbone_dropout_ff = sub_config.dropout_conv_id_ff
            self.use_pre_layernorm = sub_config.use_pre_layernorm
            self.use_jagged_attention = sub_config.use_jagged_attention or (
                attention_type == AttentionType.FLASH and not sub_config.export_onnx_fused
            )
            export_onnx_fused = sub_config.export_onnx_fused
            save_attention = sub_config.save_attention
            if self.use_jagged_attention and export_onnx_fused:
                raise ValueError("Jagged attention is not supported by the ONNX-fused path")
            if legacy_flash_attn and not self.use_jagged_attention:
                raise ValueError("flash_attn_varlen requires use_jagged_attention=True to pack the backbone input")
            if legacy_flash_attn and attention_type != AttentionType.FLASH:
                raise ValueError("flash_attn_varlen requires attention_type='flash'")
            if self.use_jagged_attention and attention_type == AttentionType.FLASH and (head_dim < 8 or head_dim > 256 or head_dim % 8 != 0):
                raise ValueError("Jagged flash attention requires head_dim to be a multiple of 8 between 8 and 256")

            if self.use_detector_backbone:
                if config.dataset not in (Dataset.CLD_HITS, Dataset.CLIC_HITS):
                    raise ValueError("Detector-specific attention layers are only supported for hit-based CLD/CLIC datasets")
                if self.use_split_backbone:
                    raise ValueError("Detector-specific attention layers currently require backbone.mode='shared'")
                if not self.use_jagged_attention:
                    raise ValueError("Detector-specific attention layers require use_jagged_attention=True")
                if self.learned_representation_mode != LearnedRepresentationMode.LAST:
                    raise ValueError("Detector-specific attention layers currently require learned_representation_mode='last'")

            embedding_dim = num_heads * head_dim
            # Older pickled configs lack these optional attention widths.
            width = getattr(sub_config, "width", None) or embedding_dim
            backbone_ffn_width = getattr(sub_config, "ffn_dim", None) or embedding_dim
        elif self.conv_type == ModelType.GNNLSH:
            embedding_dim = sub_config.embedding_dim
            width = sub_config.width
            self.bin_size = sub_config.bin_size
            max_num_bins = sub_config.max_num_bins
            distance_dim = sub_config.distance_dim
            layernorm = sub_config.layernorm
            num_node_messages = sub_config.num_node_messages
            ffn_dist_hidden_dim = sub_config.ffn_dist_hidden_dim
            ffn_dist_num_layers = sub_config.ffn_dist_num_layers
            kernel_type = sub_config.kernel_type
            use_interbin_attention = sub_config.use_interbin_attention
            num_interbin_heads = sub_config.num_interbin_heads
            num_attention_heads = sub_config.num_attention_heads
            # attention_head_dim = sub_config.attention_head_dim
            distance_dim = sub_config.distance_dim
            num_or_hashes = sub_config.num_or_hashes
            num_and_hashes = sub_config.num_and_hashes
            if kernel_type == KernelType.ATTENTION:
                if distance_dim % num_attention_heads != 0:
                    raise ValueError(f"distance_dim ({distance_dim}) must be divisible by num_attention_heads ({num_attention_heads})")
            self.use_pre_layernorm = False
        elif self.conv_type == ModelType.LITEPT:
            embedding_dim = sub_config.embedding_dim
            width = sub_config.width
            self.use_pre_layernorm = False
        elif self.conv_type == ModelType.HEPT:
            embedding_dim = sub_config.embedding_dim
            width = sub_config.width
            num_heads = sub_config.num_heads
            pos = sub_config.pos
            self.use_pre_layernorm = False
        elif self.conv_type == ModelType.HEPTV2:
            embedding_dim = sub_config.embedding_dim
            width = sub_config.width
            num_heads = sub_config.num_heads
            self.use_pre_layernorm = False

        # heptv2.track_hash_at_calo: the backbone sees X_features with the tracks' (eta, sin_phi,
        # cos_phi) moved to their calorimeter entry point; the encoder and heads keep the raw ones.
        self.track_calo_entry = None
        if self.conv_type == ModelType.HEPTV2 and sub_config.track_hash_at_calo:
            sources = config.dataset_versions()
            entry_type = MultiSourceTrackCaloEntry if len(sources) > 1 else TrackCaloEntry
            entry_source = sources if len(sources) > 1 else next(iter(sources), config.dataset.value)
            self.track_calo_entry = entry_type(
                entry_source, radius_mm=sub_config.track_hash_calo_radius_mm, endcap_z_mm=sub_config.track_hash_calo_endcap_z_mm
            )
        # heptv2.cluster_hash_at_centroid: likewise for the clusters, moved to their centroid direction.
        self.cluster_centroid = None
        if self.conv_type == ModelType.HEPTV2 and sub_config.cluster_hash_at_centroid:
            self.cluster_centroid = ClusterCentroid(config.dataset.value)

        if self.use_detector_backbone and self.conv_type != ModelType.ATTENTION:
            raise ValueError("Detector-specific tracker/calo/common layers are only supported by the attention model")

        _logger.info(
            f"MLPF __init__ conv_type={self.conv_type} num_convs={self.num_convs} "
            f"input_encoding={self.input_encoding} backbone_mode={self.backbone_mode} "
            f"raw_input_dim={self.raw_input_dim} engineered_input_dim={self.input_dim}"
        )

        # Input encoding and backbone
        t0 = time.time()
        self.embedding_dim = embedding_dim
        if self.input_encoding == InputEncoding.JOINT:
            _logger.info("Initializing joint input encoding")
            if self.use_split_backbone:
                self._nn0_id = ffn(self.input_dim, embedding_dim, width, self.act, head_dropout_ff)
                self._nn0_reg = ffn(self.input_dim, embedding_dim, width, self.act, head_dropout_ff)
            else:
                self.nn0 = ffn(self.input_dim, embedding_dim, width, self.act, head_dropout_ff)
        elif self.input_encoding == InputEncoding.SPLIT:
            _logger.info("Initializing split input encoding, elemtypes_nonzero={}".format(self.elemtypes_nonzero))
            num_types = len(self.elemtypes_nonzero)
            if self.use_split_backbone:
                self._nn0_id = ffn(self.input_dim, num_types * embedding_dim, width, self.act, head_dropout_ff)
                self._nn0_reg = ffn(self.input_dim, num_types * embedding_dim, width, self.act, head_dropout_ff)
            else:
                self.nn0 = ffn(self.input_dim, num_types * embedding_dim, width, self.act, head_dropout_ff)
        _logger.info("Input encoding initialization took {:.2f}s".format(time.time() - t0))
        if self.use_split_backbone:
            _logger.info("nn0_id parameters: {}".format(count_parameters(self._nn0_id)))
            _logger.info("nn0_reg parameters: {}".format(count_parameters(self._nn0_reg)))
        else:
            _logger.info("nn0 parameters: {}".format(count_parameters(self.nn0)))

        t0 = time.time()
        self.backbone = nn.ModuleList()
        self.tracker_backbone = nn.ModuleList()
        self.calo_backbone = nn.ModuleList()
        if self.use_split_backbone:
            self._backbone_id = nn.ModuleList()
            self._backbone_reg = nn.ModuleList()
        if self.num_convs != 0:
            backbone_kwargs = {
                "num_layers": self.num_convs,
                "activation": activation,
                "embedding_dim": embedding_dim,
                "width": backbone_ffn_width or width,
                "dropout_ff": backbone_dropout_ff,
                "dropout_mha": backbone_dropout_mha,
                "num_heads": num_heads if self.conv_type in [ModelType.ATTENTION, ModelType.HEPT, ModelType.HEPTV2] else None,
                "attention_type": attention_type if self.conv_type == ModelType.ATTENTION else None,
                "export_onnx_fused": export_onnx_fused if self.conv_type == ModelType.ATTENTION else False,
                "attention_backend": self.attention_backend if self.conv_type == ModelType.ATTENTION else "auto",
                "save_attention": save_attention if self.conv_type == ModelType.ATTENTION else False,
                "pos": pos if self.conv_type == ModelType.HEPT else False,
                "layer_params": {
                    "max_num_bins": max_num_bins if self.conv_type == ModelType.GNNLSH else None,
                    "distance_dim": distance_dim if self.conv_type == ModelType.GNNLSH else None,
                    "layernorm": layernorm if self.conv_type == ModelType.GNNLSH else None,
                    "num_node_messages": num_node_messages if self.conv_type == ModelType.GNNLSH else None,
                    "ffn_dist_hidden_dim": ffn_dist_hidden_dim if self.conv_type == ModelType.GNNLSH else None,
                    "ffn_dist_num_layers": ffn_dist_num_layers if self.conv_type == ModelType.GNNLSH else None,
                    "kernel_type": kernel_type if self.conv_type == ModelType.GNNLSH else None,
                    "use_interbin_attention": use_interbin_attention if self.conv_type == ModelType.GNNLSH else None,
                    "num_interbin_heads": num_interbin_heads if self.conv_type == ModelType.GNNLSH else None,
                    "num_attention_heads": num_attention_heads if self.conv_type == ModelType.GNNLSH else None,
                    "num_or_hashes": num_or_hashes if self.conv_type == ModelType.GNNLSH else None,
                    "num_and_hashes": num_and_hashes if self.conv_type == ModelType.GNNLSH else None,
                },
            }
            if self.use_detector_backbone:
                _logger.info(
                    "Initializing detector-specific attention layers: "
                    f"tracker={self.num_tracker_layers} calo={self.num_calo_layers} common={self.num_common_layers}"
                )
                self.tracker_backbone = self._build_backbone_layers(
                    name_prefix="tracker_backbone", **{**backbone_kwargs, "num_layers": self.num_tracker_layers}
                )
                self.calo_backbone = self._build_backbone_layers(
                    name_prefix="calo_backbone", **{**backbone_kwargs, "num_layers": self.num_calo_layers}
                )
                self.backbone = self._build_backbone_layers(
                    name_prefix="common_backbone", **{**backbone_kwargs, "num_layers": self.num_common_layers}
                )
            elif self.use_split_backbone:
                _logger.info("Initializing split id/reg backbone layers, num_convs={}".format(self.num_convs))
                self._backbone_id = self._build_backbone_layers(name_prefix="backbone_id", **backbone_kwargs)
                self._backbone_reg = self._build_backbone_layers(name_prefix="backbone_reg", **backbone_kwargs)
            else:
                _logger.info("Initializing shared backbone layers, num_convs={}".format(self.num_convs))
                self.backbone = self._build_backbone_layers(name_prefix="backbone", **backbone_kwargs)
        _logger.info("Backbone initialization took {:.2f}s".format(time.time() - t0))
        if self.use_split_backbone:
            _logger.info("backbone_id parameters: {}".format(count_parameters(self._backbone_id)))
            _logger.info("backbone_reg parameters: {}".format(count_parameters(self._backbone_reg)))
        else:
            _logger.info("backbone parameters: {}".format(count_parameters(self.backbone)))
            if self.use_detector_backbone:
                _logger.info("tracker_backbone parameters: {}".format(count_parameters(self.tracker_backbone)))
                _logger.info("calo_backbone parameters: {}".format(count_parameters(self.calo_backbone)))

        if self.learned_representation_mode == LearnedRepresentationMode.CONCAT:
            decoding_dim = max(self.num_convs, 1) * embedding_dim
        elif self.learned_representation_mode == LearnedRepresentationMode.LAST:
            decoding_dim = embedding_dim

        _logger.info("Initializing output DNNs")
        t0 = time.time()
        use_elementwise_output_norms = self.use_pre_layernorm and self.output_mode == OutputMode.ELEMENTWISE
        self.classification_norm = torch.nn.LayerNorm(decoding_dim) if use_elementwise_output_norms else None
        self.regression_norm = torch.nn.LayerNorm(decoding_dim) if use_elementwise_output_norms else None

        if self.task_queries and not self.use_split_backbone and self.output_mode == OutputMode.ELEMENTWISE:
            self.classification_query = nn.Parameter(torch.zeros(1, 1, decoding_dim), requires_grad=True)
            self.regression_query = nn.Parameter(torch.zeros(1, 1, decoding_dim), requires_grad=True)
            trunc_normal_(self.classification_query, std=0.02)
            trunc_normal_(self.regression_query, std=0.02)
            readout_heads = infer_num_heads(
                decoding_dim, num_heads if self.conv_type in [ModelType.ATTENTION, ModelType.HEPT, ModelType.HEPTV2] else None
            )
            readout_attention_type = AttentionType.MATH
            readout_export_onnx_fused = bool(export_onnx_fused)
            self.classification_readout = TaskQueryAttentionReadout(
                name="classification_readout",
                activation=activation,
                embedding_dim=decoding_dim,
                num_heads=readout_heads,
                width=width,
                dropout_mha=backbone_dropout_mha,
                dropout_ff=head_dropout_ff,
                attention_type=readout_attention_type,
                export_onnx_fused=readout_export_onnx_fused,
            )
            self.regression_readout = TaskQueryAttentionReadout(
                name="regression_readout",
                activation=activation,
                embedding_dim=decoding_dim,
                num_heads=readout_heads,
                width=width,
                dropout_mha=backbone_dropout_mha,
                dropout_ff=head_dropout_ff,
                attention_type=readout_attention_type,
                export_onnx_fused=readout_export_onnx_fused,
            )
        else:
            self.classification_query = None
            self.regression_query = None
            self.classification_readout = None
            self.regression_readout = None

        self.set_decoder = None
        self.nn_binary_particle = None
        self.nn_pid = None
        self.nn_pt = None
        self.nn_eta = None
        self.nn_sin_phi = None
        self.nn_cos_phi = None
        self.nn_energy = None
        if self.output_mode == OutputMode.SET:
            self.set_decoder = ParticleSetDecoder(decoding_dim, self.num_classes, self.config.set_decoder, attention_backend=self.attention_backend)
        else:
            self.nn_binary_particle = ffn(decoding_dim, 2, width, self.act, head_dropout_ff)
            self.nn_pid = ffn(decoding_dim, self.num_classes, width, self.act, head_dropout_ff)

            self.nn_pt = RegressionOutput(pt_mode, decoding_dim, width, self.act, head_dropout_ff, regression_selector_values)
            self.nn_eta = RegressionOutput(eta_mode, decoding_dim, width, self.act, head_dropout_ff, regression_selector_values)
            self.nn_sin_phi = RegressionOutput(sin_phi_mode, decoding_dim, width, self.act, head_dropout_ff, regression_selector_values)
            self.nn_cos_phi = RegressionOutput(cos_phi_mode, decoding_dim, width, self.act, head_dropout_ff, regression_selector_values)
            self.nn_energy = RegressionOutput(energy_mode, decoding_dim, width, self.act, head_dropout_ff, regression_selector_values)
        if self.config.quantization == "int8":
            enable_int8_projections(
                self,
                float_input_projections={"nn0.0", "_nn0_id.0", "_nn0_reg.0"},
                fp32_readouts={
                    "nn_pt",
                    "nn_eta",
                    "nn_sin_phi",
                    "nn_cos_phi",
                    "nn_energy",
                    "set_decoder.momentum_head",
                    "set_decoder.scale_head",
                    "set_decoder.reference_delta_heads",
                    "set_decoder.tracker_pt_correction",
                    "set_decoder.tracker_momentum_head",
                },
            )
        _logger.info("Output DNNs initialization took {:.2f}s".format(time.time() - t0))

        _logger.info("backbone_mode={}".format(self.backbone_mode))
        _logger.info("jagged_attention enabled={}".format(self.use_jagged_attention))
        _logger.info("attention_backend={}".format(self.attention_backend))
        _logger.info("task_queries enabled={}".format(self.task_queries and not self.use_split_backbone))
        _logger.info(
            "classification_norm parameters: {}".format(count_parameters(self.classification_norm) if self.classification_norm is not None else 0)
        )
        _logger.info("regression_norm parameters: {}".format(count_parameters(self.regression_norm) if self.regression_norm is not None else 0))
        _logger.info(
            "classification_query parameters: {}".format(count_parameters(self.classification_query) if self.classification_query is not None else 0)
        )
        _logger.info("regression_query parameters: {}".format(count_parameters(self.regression_query) if self.regression_query is not None else 0))
        _logger.info(
            "classification_readout parameters: {}".format(
                count_parameters(self.classification_readout) if self.classification_readout is not None else 0
            )
        )
        _logger.info(
            "regression_readout parameters: {}".format(count_parameters(self.regression_readout) if self.regression_readout is not None else 0)
        )
        _logger.info("output_mode={}".format(self.output_mode.value))
        _logger.info("set_decoder parameters: {}".format(count_parameters(self.set_decoder) if self.set_decoder is not None else 0))
        _logger.info(
            "nn_binary_particle parameters: {}".format(count_parameters(self.nn_binary_particle) if self.nn_binary_particle is not None else 0)
        )
        _logger.info("nn_pid parameters: {}".format(count_parameters(self.nn_pid) if self.nn_pid is not None else 0))
        _logger.info("nn_pt parameters: {}".format(count_parameters(self.nn_pt) if self.nn_pt is not None else 0))
        _logger.info("nn_eta parameters: {}".format(count_parameters(self.nn_eta) if self.nn_eta is not None else 0))
        _logger.info("nn_sin_phi parameters: {}".format(count_parameters(self.nn_sin_phi) if self.nn_sin_phi is not None else 0))
        _logger.info("nn_cos_phi parameters: {}".format(count_parameters(self.nn_cos_phi) if self.nn_cos_phi is not None else 0))
        _logger.info("nn_energy parameters: {}".format(count_parameters(self.nn_energy) if self.nn_energy is not None else 0))
        _logger.info("Total MLPF parameters: {}".format(count_parameters(self)))
        _logger.info("MLPF __init__ done")

    def _build_backbone_layers(
        self,
        num_layers,
        activation,
        embedding_dim,
        width,
        dropout_ff,
        name_prefix="backbone",
        dropout_mha=0.0,
        num_heads=None,
        attention_type=None,
        export_onnx_fused=False,
        attention_backend="auto",
        save_attention=False,
        pos=False,
        layer_params=None,
    ):
        layers = nn.ModuleList()
        layer_params = layer_params or {}
        for i in range(num_layers):
            _logger.info(f"Initializing backbone layer {i}")
            layers.append(
                self._build_backbone_layer(
                    name=f"{name_prefix}_{i}",
                    is_last=i == num_layers - 1,
                    activation=activation,
                    embedding_dim=embedding_dim,
                    width=width,
                    dropout_ff=dropout_ff,
                    dropout_mha=dropout_mha,
                    num_heads=num_heads,
                    attention_type=attention_type,
                    export_onnx_fused=export_onnx_fused,
                    attention_backend=attention_backend,
                    save_attention=save_attention,
                    pos=pos,
                    layer_params=layer_params,
                )
            )
        if self.conv_type == ModelType.HEPTV2 and self.config.heptv2.share_position_embedding:
            # Initialize the complete layer stack before removing the extra
            # MLPs so all weights common to both variants share initialization.
            for layer in list(layers)[1:]:
                layer.pe_func = None
        return layers

    def _build_backbone_layer(
        self,
        name,
        is_last,
        activation,
        embedding_dim,
        width,
        dropout_ff,
        dropout_mha=0.0,
        num_heads=None,
        attention_type=None,
        export_onnx_fused=False,
        attention_backend="auto",
        save_attention=False,
        pos=False,
        layer_params=None,
    ):
        layer_params = layer_params or {}
        if self.conv_type == ModelType.ATTENTION:
            return PreLnSelfAttentionLayer(
                name=name,
                activation=activation,
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                width=max(1, int(width * getattr(self.config.attention, "mlp_ratio", 1.0))),
                dropout_mha=dropout_mha,
                dropout_ff=layer_params.get("dropout_ff", dropout_ff),
                attention_type=attention_type,
                elems_as_queries=is_last,
                export_onnx_fused=export_onnx_fused,
                attention_backend=attention_backend,
                save_attention=save_attention,
            )
        if self.conv_type == ModelType.GNNLSH:
            gnn_conf = {
                "inout_dim": embedding_dim,
                "bin_size": self.bin_size,
                "max_num_bins": layer_params["max_num_bins"],
                "distance_dim": layer_params["distance_dim"],
                "layernorm": layer_params["layernorm"],
                "num_node_messages": layer_params["num_node_messages"],
                "dropout": dropout_ff,
                "ffn_dist_hidden_dim": layer_params["ffn_dist_hidden_dim"],
                "ffn_dist_num_layers": layer_params["ffn_dist_num_layers"],
                "kernel_type": layer_params["kernel_type"],
                "use_interbin_attention": layer_params["use_interbin_attention"],
                "num_interbin_heads": layer_params["num_interbin_heads"],
                "num_attention_heads": layer_params["num_attention_heads"],
                "num_or_hashes": layer_params["num_or_hashes"],
                "num_and_hashes": layer_params["num_and_hashes"],
            }
            return CombinedGraphLayer(**gnn_conf)
        if self.conv_type == ModelType.LITEPT:
            if LitePTLayer is None:
                raise ImportError("LitePTLayer is not available. Please check the LitePT installation.")
            litept_conf = self.config.litept.model_dump()
            return LitePTLayer(name=name, litept_config=litept_conf, embedding_dim=embedding_dim)
        if self.conv_type == ModelType.HEPT:
            hept_conf = self.config.hept.model_dump()
            for key in ["num_convs", "conv_type", "embedding_dim", "width", "activation", "dropout_ff", "num_heads", "pos"]:
                if key in hept_conf:
                    hept_conf.pop(key)
            return HEPTLayer(
                name=name,
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                width=width,
                dropout=dropout_ff,
                pos=pos,
                **hept_conf,
            )
        if self.conv_type == ModelType.HEPTV2:
            heptv2_conf = self.config.heptv2.model_dump()
            heptv2_conf.pop("activation_checkpointing")
            heptv2_conf.pop("pack_padding")
            heptv2_conf.pop("share_position_embedding")
            for key in [
                "num_convs",
                "conv_type",
                "embedding_dim",
                "width",
                "activation",
                "dropout_ff",
                "num_heads",
                "track_hash_at_calo",
                "track_hash_calo_radius_mm",
                "track_hash_calo_endcap_z_mm",
                "cluster_hash_at_centroid",
            ]:
                if key in heptv2_conf:
                    heptv2_conf.pop(key)
            return HEPTv2Layer(
                name=name,
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                width=width,
                dropout=dropout_ff,
                **heptv2_conf,
            )
        raise ValueError(f"Unsupported conv type {self.conv_type}")

    def _encode_inputs(self, X_features, mask=None, encoder=None, source_id=None):
        encoder = self.nn0 if encoder is None else encoder
        X_features = X_features if self.input_normalization is None else self.input_normalization(X_features, source_id)
        inputs = X_features if self.feature_bag is None else self.feature_bag(X_features, source_id)
        device_type = inputs.device.type
        if (
            (self.is_hit_dataset or self.hit_type_encoder is not None)
            and torch.is_autocast_enabled(device_type)
            and torch.get_autocast_dtype(device_type) == torch.float16
            and encoder[0].weight.dtype == torch.float32
        ):
            # Packed hit type codes can exceed FP16 range before LayerNorm.
            # Widen just this projection, not the normalized embedding or backbone.
            with torch.autocast(device_type, enabled=False):
                encoded = encoder[0](inputs.float())
            for layer in list(encoder)[1:]:
                encoded = layer(encoded)
        else:
            encoded = encoder(inputs)
        if self.input_encoding == InputEncoding.SPLIT:
            B, S, _ = X_features.shape
            num_types = len(self.elemtypes_nonzero)
            all_embeddings = encoded.view(B, S, num_types, -1)
            elemtype_mask = torch.cat([X_features[..., 0:1] == elemtype for elemtype in self.elemtypes_nonzero], axis=-1)
            encoded = torch.sum(all_embeddings * elemtype_mask.unsqueeze(-1).to(all_embeddings.dtype), axis=2)
        elif self.input_encoding not in [InputEncoding.JOINT, InputEncoding.SPLIT]:
            raise ValueError(f"Unsupported input encoding {self.input_encoding}")
        if mask is not None:
            encoded = encoded * mask.unsqueeze(-1).to(encoded.dtype)
        return encoded

    @property
    def uses_hit_feature_engineering(self):
        return isinstance(self.feature_engineering, HitFeatureEngineering)

    def _engineer_input_features(self, X_features, mask):
        categories = None
        if self.mask_hit_type:
            elemtype = X_features[..., 0]
            tracker_rows = elemtype == self.hit_element_codes.get(1, -1)  # Legacy tracker code.
            calo_rows = elemtype == self.hit_element_codes.get(2, -1)
            if self.hit_type_encoder is not None:
                valid = mask.bool() if mask is not None else torch.ones_like(tracker_rows)
                categories = self.hit_type_encoder(X_features, tracker_rows & valid, calo_rows & valid)
            start = HIT_TYPE_COLUMN
            hit_type = X_features[..., start : start + 1].masked_fill((tracker_rows | calo_rows).unsqueeze(-1), 0)
            X_features = torch.cat((X_features[..., :start], hit_type, X_features[..., start + 1 :]), dim=-1)
        if self.is_hit_dataset and not self.hit_only_elements:
            X_features = self._engineer_mixed_input_features(X_features, mask)
        elif self.uses_hit_feature_engineering:
            X_features = self.feature_engineering(X_features, mask)
        return torch.cat((X_features, categories), dim=-1) if categories is not None else X_features

    def _engineer_mixed_input_features(self, X_features, mask):
        """Selections mixing hits with tracks/clusters: engineer hit features on hit rows only."""
        if not self.uses_hit_feature_engineering:
            return X_features
        elemtype = X_features[..., 0]
        hit_view = torch.zeros_like(X_features)
        is_hit = torch.zeros_like(elemtype, dtype=torch.bool)
        for legacy_code, code in self.hit_element_codes.items():
            rows = elemtype == code
            hit_view[rows] = X_features[rows]
            hit_view[..., 0] = torch.where(rows, torch.full_like(elemtype, legacy_code), hit_view[..., 0])
            is_hit = is_hit | rows
        hit_mask = is_hit if mask is None else (mask.bool() & is_hit)
        engineered = self.feature_engineering(hit_view, hit_mask)[..., X_features.shape[-1] :]
        engineered = engineered * hit_mask.unsqueeze(-1).to(engineered.dtype)
        return torch.cat([X_features, engineered.to(X_features.dtype)], dim=-1)

    def _run_backbone(self, x, mask, initial_embedding, X_features, backbone=None, source_id=None):
        backbone = self.backbone if backbone is None else backbone
        embeddings = []
        if len(backbone) == 0:
            embeddings.append(x)
            return embeddings
        if self.track_calo_entry is not None:
            X_features = self.track_calo_entry(X_features, source_id)
        if self.cluster_centroid is not None:
            X_features = self.cluster_centroid(X_features)

        is_heptv2 = self.conv_type == ModelType.HEPTV2
        heptv2_kwargs = {}
        if is_heptv2 and self.config.heptv2.deterministic_hashing:
            heptv2_kwargs["fixed_coords"] = fixed_point_coordinates(X_features)
            if (
                self.config.heptv2.pack_padding
                and mask is not None
                and (not self.training or self.config.heptv2.dropout_ff == 0)
                and not torch.onnx.is_in_onnx_export()
            ):
                heptv2_kwargs["padding_layout"] = heptv2_padding_layout(mask, self.config.heptv2.block_size)
        if is_heptv2 and self.config.heptv2.share_position_embedding and backbone[0].pe_func is not None:
            coords = float_coordinates(X_features, heptv2_kwargs.get("fixed_coords")).reshape(-1, 2)
            if (layout := heptv2_kwargs.get("padding_layout")) is not None:
                coords = coords.index_select(0, layout.active_tokens)
            heptv2_kwargs["shared_position_embedding"] = backbone[0].pe_func(coords)
        checkpoint_heptv2 = is_heptv2 and self.config.heptv2.activation_checkpointing and self.training and torch.is_grad_enabled()

        for conv in backbone:
            if checkpoint_heptv2:
                # Passing the module directly also supports frozen inputs and DDP.
                x = checkpoint(conv, x, mask, X_features, use_reentrant=False, preserve_rng_state=True, **heptv2_kwargs)
            elif is_heptv2:
                x = conv(x, mask, X_features, **heptv2_kwargs)
            elif self.conv_type in (ModelType.LITEPT, ModelType.HEPT):
                x = conv(x, mask, X_features)
            else:
                x = conv(x, mask, initial_embedding)
            embeddings.append(x)
        return embeddings

    def _prepare_backbone_input(self, x, mask):
        if self.use_jagged_attention:
            return dense_to_jagged(x, mask)
        return x

    def _restore_backbone_output(self, x, mask):
        if self.use_jagged_attention:
            return jagged_to_dense(x, mask)
        return x

    def _collect_representation(self, embeddings):
        if self.learned_representation_mode == LearnedRepresentationMode.CONCAT:
            if self.use_jagged_attention:
                return embeddings[0].with_values(torch.cat([embedding.values for embedding in embeddings], dim=-1))
            return torch.cat(embeddings, axis=-1)
        if self.learned_representation_mode == LearnedRepresentationMode.LAST:
            return embeddings[-1]
        raise ValueError(f"Unsupported learned representation mode {self.learned_representation_mode}")

    def _run_detector_leg(self, x, detector_mask, X_features, backbone):
        """Run one detector-only attention leg and restore the original dense layout."""
        output = torch.zeros_like(x)
        active_events = detector_mask.any(dim=-1)
        if not active_events.any():
            return output

        active_x = x[active_events]
        active_mask = detector_mask[active_events]
        packed = dense_to_jagged(active_x, active_mask)
        embeddings = self._run_backbone(
            packed,
            active_mask,
            packed,
            X_features[active_events],
            backbone=backbone,
        )
        output[active_events] = jagged_to_dense(self._collect_representation(embeddings), active_mask)
        return output

    def _run_detector_backbone_layers(self, x, mask, X_features):
        """Run tracker/calo attention independently, then mix them in common layers."""
        valid_mask = mask.bool()
        tracker_mask = valid_mask & (X_features[..., 0] == 1)
        calo_mask = valid_mask & (X_features[..., 0] == 2)

        local = self._run_detector_leg(x, tracker_mask, X_features, self.tracker_backbone)
        local = local + self._run_detector_leg(x, calo_mask, X_features, self.calo_backbone)

        # Preserve any valid element types not assigned to either detector leg.
        other_mask = valid_mask & ~(tracker_mask | calo_mask)
        local = local + x * other_mask.unsqueeze(-1).to(x.dtype)
        representations = [local]

        if len(self.backbone) > 0:
            packed = dense_to_jagged(local, valid_mask)
            common_embeddings = self._run_backbone(packed, valid_mask, packed, X_features, backbone=self.backbone)
            representations.extend(jagged_to_dense(embedding, valid_mask) for embedding in common_embeddings)
        return representations

    def encode_backbone(self, X_features, mask, source_id=None):
        return self._encode_backbone_features(self._engineer_input_features(X_features, mask), mask, source_id=source_id)

    def _encode_backbone_features(self, X_features, mask, source_id=None):
        if self.use_detector_backbone:
            x = self._encode_inputs(X_features, mask=mask, source_id=source_id)
            embeddings = self._run_detector_backbone_layers(x, mask, X_features)
            return embeddings[-1]
        if self.use_split_backbone:
            x = self._encode_inputs(X_features, mask=mask, encoder=self._nn0_id, source_id=source_id)
            x = self._prepare_backbone_input(x, mask)
            embeddings = self._run_backbone(x, mask, x, X_features, backbone=self._backbone_id, source_id=source_id)
        else:
            x = self._encode_inputs(X_features, mask=mask, source_id=source_id)
            x = self._prepare_backbone_input(x, mask)
            embeddings = self._run_backbone(x, mask, x, X_features, source_id=source_id)
        return self._restore_backbone_output(self._collect_representation(embeddings), mask)

    def encode_backbone_layers(self, X_features, mask, source_id=None):
        """Return the input encoding and each successive backbone representation."""
        X_features = self._engineer_input_features(X_features, mask)
        if self.use_detector_backbone:
            x = self._encode_inputs(X_features, mask=mask, source_id=source_id)
            return [x, *self._run_detector_backbone_layers(x, mask, X_features)]
        if self.use_split_backbone:
            x = self._encode_inputs(X_features, mask=mask, encoder=self._nn0_id, source_id=source_id)
            backbone = self._backbone_id
        else:
            x = self._encode_inputs(X_features, mask=mask, source_id=source_id)
            backbone = self.backbone
        x = self._prepare_backbone_input(x, mask)
        representations = [x]
        if len(backbone) > 0:
            representations.extend(self._run_backbone(x, mask, x, X_features, backbone=backbone, source_id=source_id))
        return [self._restore_backbone_output(representation, mask) for representation in representations]

    @property
    def nn0_id(self):
        return self._nn0_id if self.use_split_backbone else self.nn0

    @property
    def nn0_reg(self):
        return self._nn0_reg if self.use_split_backbone else self.nn0

    @property
    def conv_id(self):
        return self._backbone_id if self.use_split_backbone else self.backbone

    @property
    def conv_reg(self):
        return self._backbone_reg if self.use_split_backbone else self.backbone

    @property
    def final_norm_id(self):
        return self.classification_norm

    @property
    def final_norm_reg(self):
        return self.regression_norm

    # @torch.compile
    def forward(self, X_features, mask, source_id=None):
        X_features = self._engineer_input_features(X_features, mask)
        if self.output_mode == OutputMode.SET:
            memory = self._encode_backbone_features(X_features, mask, source_id=source_id)
            return self.set_decoder(memory, mask, X_features[..., : self.raw_input_dim])

        if self.use_split_backbone:
            x_id = self._encode_inputs(X_features, mask=mask, encoder=self._nn0_id, source_id=source_id)
            x_reg = self._encode_inputs(X_features, mask=mask, encoder=self._nn0_reg, source_id=source_id)
            x_id = self._prepare_backbone_input(x_id, mask)
            x_reg = self._prepare_backbone_input(x_reg, mask)
            embeddings_id = self._run_backbone(x_id, mask, x_id, X_features, backbone=self._backbone_id, source_id=source_id)
            embeddings_reg = self._run_backbone(x_reg, mask, x_reg, X_features, backbone=self._backbone_reg, source_id=source_id)
            final_embedding_cls = self._restore_backbone_output(self._collect_representation(embeddings_id), mask)
            final_embedding_reg = self._restore_backbone_output(self._collect_representation(embeddings_reg), mask)
        else:
            x = self._encode_inputs(X_features, mask=mask, source_id=source_id)
            if self.use_detector_backbone:
                final_embedding = self._run_detector_backbone_layers(x, mask, X_features)[-1]
            else:
                x = self._prepare_backbone_input(x, mask)
                backbone_embeddings = self._run_backbone(x, mask, x, X_features, source_id=source_id)
                final_embedding = self._restore_backbone_output(self._collect_representation(backbone_embeddings), mask)

            if self.task_queries:
                final_embedding_cls = self.classification_readout(final_embedding, mask, self.classification_query)
                final_embedding_reg = self.regression_readout(final_embedding, mask, self.regression_query)
            else:
                final_embedding_cls = final_embedding
                final_embedding_reg = final_embedding

        if self.classification_norm is not None:
            final_embedding_cls = self.classification_norm(final_embedding_cls)
        if self.regression_norm is not None:
            final_embedding_reg = self.regression_norm(final_embedding_reg)

        preds_binary_particle = self.nn_binary_particle(final_embedding_cls)
        preds_pid = self.nn_pid(final_embedding_cls)
        preds_pu = torch.zeros_like(preds_binary_particle)

        # The PFElement feature order in X_features defined in fcc/postprocessing.py
        preds_pt = self.nn_pt(X_features, final_embedding_reg, X_features[..., 1:2])
        preds_eta = self.nn_eta(X_features, final_embedding_reg, X_features[..., 2:3])
        preds_sin_phi = self.nn_sin_phi(X_features, final_embedding_reg, X_features[..., 3:4])
        preds_cos_phi = self.nn_cos_phi(X_features, final_embedding_reg, X_features[..., 4:5])

        # A nonnegative correction above the massless floor gives physical energy.
        e_real = _massless_log_energy(preds_pt, preds_eta, X_features[..., 1:2], X_features[..., 5:6], mask)
        e_real = e_real.to(torch.promote_types(preds_pt.dtype, X_features.dtype))
        preds_energy = e_real + torch.nn.functional.relu(self.nn_energy(X_features, final_embedding_reg, X_features[..., 5:6]))
        preds_momentum = torch.cat([preds_pt, preds_eta, preds_sin_phi, preds_cos_phi, preds_energy], axis=-1)

        preds_binary_particle = torch.nan_to_num(preds_binary_particle, nan=0.0, posinf=0.0, neginf=0.0)
        preds_pid = torch.nan_to_num(preds_pid, nan=0.0, posinf=0.0, neginf=0.0)
        preds_momentum = torch.nan_to_num(preds_momentum, nan=0.0, posinf=0.0, neginf=0.0)

        return preds_binary_particle, preds_pid, preds_momentum, preds_pu

    def predict_particles(self, X_features, mask, source_id=None):
        from mlpf.model.utils import unpack_predictions

        ypred_raw = self.forward(X_features, mask, source_id=source_id)
        ypred_raw = [y.to(torch.float32) for y in ypred_raw]

        if self.output_mode == OutputMode.SET:
            ypred_raw[2][..., 0] = torch.exp(ypred_raw[2][..., 0].clamp(-20.0, 20.0))
            ypred_raw[2][..., 4] = torch.exp(ypred_raw[2][..., 4].clamp(-20.0, 20.0))
        else:
            # transform log (pt/elempt) -> pt
            ypred_raw[2][..., 0] = _decode_log_ratio(ypred_raw[2][..., 0], X_features[..., 1])
            # transform log (E/elemE) -> E
            ypred_raw[2][..., 4] = _decode_log_ratio(ypred_raw[2][..., 4], X_features[..., 5])

        ypred = unpack_predictions(tuple(ypred_raw))
        ypred["ispu"] = torch.softmax(ypred["ispu"], axis=-1)[:, :, -1]

        if self.output_mode == OutputMode.SET:
            presence_probability = torch.softmax(ypred_raw[0], dim=-1)[..., 1]
            active = presence_probability >= self.config.set_decoder.presence_threshold
            # A present set slot must represent a physical PID. The no-particle
            # class is owned exclusively by the presence head.
            physical_pid = torch.argmax(ypred_raw[1][..., 1:], dim=-1) + 1
            ypred["cls_id"] = torch.where(active, physical_pid, torch.zeros_like(physical_pid))
        else:
            active = torch.argmax(ypred_raw[0], dim=-1).bool()
            if mask is not None:
                active = active & mask.bool()

        # Zero out predictions for non-particles
        ypred["cls_id"][~active] = 0
        ypred["pt"][~active] = 0
        ypred["energy"][~active] = 0
        ypred["eta"][~active] = 0
        ypred["sin_phi"][~active] = 0
        ypred["cos_phi"][~active] = 0

        return ypred


def configure_model_trainable(model: MLPF, trainable: Union[str, List[str]], is_training: bool):
    """Set only the given layers as trainable in the model"""

    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        raise Exception("configure trainability before distributing the model")
    if is_training:
        model.train()
        if trainable != "all":
            model.eval()

            # first set all parameters as non-trainable
            for param in model.parameters():
                param.requires_grad = False

            # now explicitly enable specific layers
            for layer in trainable:
                layer = getattr(model, layer)
                layer.train()
                for param in layer.parameters():
                    param.requires_grad = True
    else:
        model.eval()
