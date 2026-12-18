"""Per-dataset standardization of the track/cluster input columns.

Each column is clipped and transformed as its statistics record, by log1p(x / scale), sign(x) * log1p(|x| / scale),
arcsinh(x) or not at all, then standardized with the mean and std of its transformed values in the dataset
version it comes from. mlpf.conf has the transforms that newly computed statistics get; a model keeps those of
the statistics it was trained with. These statistics are committed in input_normalization_stats/<dataset>_<version>.yaml
(<dataset>_full_<version>.yaml for the tracks and clusters of the general *_full datasets),
written by scripts/compute_input_normalization_stats.py with the name and transform of each column.
"""

import torch
import torch.nn as nn

from mlpf.conf import ELEMENT_TYPES, SOURCE_IDS, load_stats


def build_normalization_tables(input_dim, versions):
    """[num source ids, 3 element types, input_dim] clip bounds, log1p flag and scale, mean and inverse std of each column.

    versions: {statistics dataset: version}, e.g. {"cld": "3.4.0"} or {"cld_full": "1.0.0"}. Other datasets are left unchanged.
    """
    shape = (max(SOURCE_IDS.values()) + 1, 3, input_dim)
    low = torch.full(shape, -torch.inf)
    high = torch.full(shape, torch.inf)
    is_log1p = torch.zeros(shape, dtype=torch.bool)
    is_signed_log1p = torch.zeros(shape, dtype=torch.bool)
    is_arcsinh = torch.zeros(shape, dtype=torch.bool)
    scale = torch.ones(shape)
    mean = torch.zeros(shape)
    inv_std = torch.ones(shape)
    for dataset, version in versions.items():
        stats = load_stats(dataset, version)
        for elemtype, name in ELEMENT_TYPES.items():
            for column in stats[name]:
                index = (SOURCE_IDS[dataset.removesuffix("_full")], elemtype, column["column"])
                if column["clip"] is not None:
                    low[index], high[index] = column["clip"]
                if column["log1p_scale"] is not None:
                    is_log1p[index], scale[index] = True, column["log1p_scale"]
                if column["signed_log1p_scale"] is not None:
                    is_signed_log1p[index], scale[index] = True, column["signed_log1p_scale"]
                is_arcsinh[index] = bool(column["arcsinh"])
                mean[index] = column["mean"]
                inv_std[index] = 1.0 / column["std"] if column["std"] > 0 else 0.0
    return low, high, is_log1p, is_signed_log1p, is_arcsinh, scale, mean, inv_std


class InputNormalization(nn.Module):
    """Normalize [B, N, input_dim] features with the statistics of each event's dataset."""

    def __init__(self, input_dim, versions):
        super().__init__()
        self.versions = dict(versions)
        names = ("low", "high", "is_log1p", "is_signed_log1p", "is_arcsinh", "scale", "mean", "inv_std")
        for name, table in zip(names, build_normalization_tables(input_dim, versions)):
            self.register_buffer(name, table, persistent=False)

    def forward(self, X_features, source_id):
        if source_id is None:
            raise ValueError("Input normalization needs each event's source_id")
        source = source_id.to(device=X_features.device, dtype=torch.long).view(-1, 1).expand(X_features.shape[:2])
        index = (source, X_features[..., 0].long().clamp(min=0, max=2))
        x = torch.clamp(X_features.to(torch.float32), self.low[index], self.high[index])
        scaled = x / self.scale[index]
        # The log of a column that has none is computed and discarded: keep its argument valid for any input.
        log = torch.log1p(torch.where(self.is_log1p[index], scaled, scaled.abs()))
        x = torch.where(self.is_log1p[index], log, x)
        x = torch.where(self.is_signed_log1p[index], torch.sign(scaled) * log, x)
        # arcsinh(x) = sign(x) * log1p(|x| + x^2 / (1 + sqrt(x^2 + 1))), in operators that the ONNX export has;
        # the bound keeps x^2 finite in float32 and is far beyond any column value.
        magnitude = x.abs().clamp(max=1e18)
        arcsinh = torch.sign(x) * torch.log1p(magnitude + magnitude.square() / (1 + torch.sqrt(magnitude.square() + 1)))
        x = torch.where(self.is_arcsinh[index], arcsinh, x)
        return ((x - self.mean[index]) * self.inv_std[index]).to(X_features.dtype)
