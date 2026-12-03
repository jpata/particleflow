"""Bounded input features from detector-specific EDM4hep hit type codes."""

import torch
from torch import nn

from mlpf.conf import Dataset, EDM4HEP


HIT_TYPE_DATASETS = frozenset({Dataset.CLD_HITS, Dataset.CLIC_HITS, Dataset.ILD_HITS, Dataset.MAIA_HITS, Dataset.IDEA_HITS, Dataset.COLLIDERML_HITS})
_HIT_COLUMNS = EDM4HEP.HitFeatures.get_names()
HIT_TYPE_COLUMN = _HIT_COLUMNS.index("type")
_SUBDETECTOR_COLUMN = _HIT_COLUMNS.index("subdetector")

_CALO_KINDS = ("em", "had", "muon", "unknown")
_CALO_SYSTEMS = ("ecal", "hcal", "yoke", "lcal", "lhcal", "bcal", "unknown")
_CALO_LAYOUTS = ("barrel", "endcap", "plug", "ring", "unknown")

HIT_TYPE_FEATURES = (
    *(f"hit_calo_kind_{name}" for name in _CALO_KINDS),
    *(f"hit_calo_system_{name}" for name in _CALO_SYSTEMS),
    *(f"hit_calo_layout_{name}" for name in _CALO_LAYOUTS),
    "hit_calo_endcap_minus",
    "hit_calo_endcap_plus",
    "hit_calo_depth",
    "hit_calo_depth_valid",
    "hit_readout_cherenkov",
    "hit_readout_scintillation",
    "hit_readout_unknown",
    "hit_tracker_composite_spacepoint",
    "hit_tracker_one_dimensional",
    "hit_tracker_drift_wire",
    "hit_tracker_type_unknown",
)

_SIDE_COLUMN = _HIT_COLUMNS.index("side")
_PACKED_EXACT_LIMIT = 1 << 24  # The packed decimal fields must be exact in the stored FP32 column.
_ONE_DIMENSIONAL = 1 << 29  # LCIO UTIL::ILDTrkHitTypeBit.
_COMPOSITE_SPACEPOINT = 1 << 30


def _integer_code(values, limit):
    valid = torch.isfinite(values) & (values >= 0) & (values < limit) & (values == values.trunc())
    return torch.where(valid, values, 0).long(), valid


def _one_hot(values, rows, codes):
    flags = [rows & (values == code) for code in codes]
    return (*flags, rows & ~torch.stack(flags, dim=-1).any(dim=-1))


class HitTypeEncoding(nn.Module):
    """Encode the documented hit fields in a fixed, detector-independent feature order.

    Interpret packed Marlin calorimeter codes only for the detectors that carry
    them. IDEA's type is a dual-readout channel or a drift-wire flag, and
    ColliderML carries its calorimeter region in subdetector, not in type.
    """

    output_feature_names = HIT_TYPE_FEATURES
    num_output_features = len(HIT_TYPE_FEATURES)

    def __init__(self, dataset):
        super().__init__()
        self.dataset = Dataset(dataset)
        if self.dataset not in HIT_TYPE_DATASETS:
            raise ValueError(f"No hit type encoding for {self.dataset.value}")

    def _calo_features(self, features, calo_rows, raw_type):
        zero = torch.zeros_like(calo_rows)
        subdetector = features[..., _SUBDETECTOR_COLUMN]
        # -1 is an internal unknown, not an input feature.
        unknown = torch.full_like(calo_rows, -1, dtype=torch.long)
        depth = torch.zeros_like(raw_type)
        depth_valid = minus = plus = zero
        if self.dataset == Dataset.IDEA_HITS:
            # There is no packed calorimeter information in this schema.
            return (zero,) * (len(_CALO_KINDS) + len(_CALO_SYSTEMS) + len(_CALO_LAYOUTS)) + (minus, plus, depth, depth_valid)
        if self.dataset == Dataset.COLLIDERML_HITS:
            # OpenDataDetector region codes in the release's calo_hits table.
            ecal = (subdetector == 9) | (subdetector == 10) | (subdetector == 11)
            hcal = (subdetector == 12) | (subdetector == 13) | (subdetector == 14)
            kind = torch.where(ecal, 0, torch.where(hcal, 1, unknown))
            system = torch.where(ecal, 1, torch.where(hcal, 2, unknown))
            minus = calo_rows & ((subdetector == 9) | (subdetector == 12))
            plus = calo_rows & ((subdetector == 11) | (subdetector == 14))
            barrel = (subdetector == 10) | (subdetector == 13)
            layout = torch.where(barrel, 1, torch.where(minus | plus, 2, unknown))
        else:
            packed, valid_integer = _integer_code(raw_type, _PACKED_EXACT_LIMIT)
            # MarlinUtil CHT: kind + 10 * system + 1000 * layout + 10000 * layer.
            kind, system, layout, layer = packed % 10, (packed % 1000) // 10, (packed % 10000) // 1000, packed // 10000
            valid = valid_integer & (kind <= 3) & (system >= 1) & (system <= 6) & (layout <= 4)
            depth_valid = calo_rows & valid
            # Monotone, bounded and detector-independent, without fitting statistics.
            layer = layer.float()
            depth = torch.where(depth_valid, layer / (layer + 32.0), 0.0)
            # Some converters do not fill CHT. The standard EDM4hep view still
            # distinguishes ECAL/HCAL, but subdetector=2 can be unrelated systems.
            kind = torch.where(valid, kind, torch.where(subdetector == 0, 0, torch.where(subdetector == 1, 1, unknown)))
            system = torch.where(valid, system, torch.where(subdetector == 0, 1, torch.where(subdetector == 1, 2, unknown)))
            layout = torch.where(valid, layout, unknown)
            side = features[..., _SIDE_COLUMN]
            minus = calo_rows & (layout == 2) & (side < 0)
            plus = calo_rows & (layout == 2) & (side > 0)
        return (
            *_one_hot(kind, calo_rows, range(3)),
            *_one_hot(system, calo_rows, range(1, 7)),
            *_one_hot(layout, calo_rows, range(1, 5)),
            minus,
            plus,
            depth,
            depth_valid,
        )

    def forward(self, features, tracker_rows, calo_rows):
        # Decode before the first autocast projection can narrow the raw column.
        raw_type = features[..., HIT_TYPE_COLUMN].float()
        zero = torch.zeros_like(tracker_rows)
        cherenkov = scintillation = readout_unknown = composite = one_dimensional = drift_wire = zero
        tracker_unknown = tracker_rows & (raw_type != 0)
        if self.dataset == Dataset.IDEA_HITS:
            cherenkov = calo_rows & (raw_type == 1)
            scintillation = calo_rows & (raw_type == 2)
            readout_unknown = calo_rows & ~(cherenkov | scintillation)
            drift_wire = tracker_rows & (raw_type == 1)
            tracker_unknown = tracker_unknown & ~drift_wire
        elif self.dataset == Dataset.ILD_HITS:
            word, valid = _integer_code(raw_type, 1 << 31)
            composite = tracker_rows & valid & ((word // _COMPOSITE_SPACEPOINT % 2) == 1)
            one_dimensional = tracker_rows & valid & ((word // _ONE_DIMENSIONAL % 2) == 1)
            tracker_unknown = tracker_rows & (~valid | ((word % _ONE_DIMENSIONAL) != 0))
        elif self.dataset == Dataset.COLLIDERML_HITS:
            tracker_unknown = zero  # This view has no tracker type field.
        return torch.stack(
            (
                *self._calo_features(features, calo_rows, raw_type),
                cherenkov,
                scintillation,
                readout_unknown,
                composite,
                one_dimensional,
                drift_wire,
                tracker_unknown,
            ),
            dim=-1,
        ).to(features.dtype)
