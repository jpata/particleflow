from pathlib import Path

import pytest
import torch

from mlpf.conf import Dataset, MLPFConfig
from mlpf.model.hit_type_encoding import HIT_TYPE_COLUMN, HIT_TYPE_DATASETS, HIT_TYPE_FEATURES, HitTypeEncoding
from mlpf.model.mlpf import MLPF

_INDEX = {name: index for index, name in enumerate(HIT_TYPE_FEATURES)}
_SPEC = Path(__file__).resolve().parents[1] / "particleflow_spec.yaml"


def _hits(types, subdetectors=None, sides=None):
    features = torch.zeros(1, len(types), 15)
    features[0, :, HIT_TYPE_COLUMN] = torch.tensor(types)
    if subdetectors is not None:
        features[0, :, 10] = torch.tensor(subdetectors)
    if sides is not None:
        features[0, :, 13] = torch.tensor(sides)
    return features


def _active(row):
    return {name for name, value in zip(HIT_TYPE_FEATURES, row, strict=True) if value > 0}


@pytest.mark.parametrize("detector", [Dataset.CLD_HITS, Dataset.CLIC_HITS, Dataset.ILD_HITS, Dataset.MAIA_HITS])
def test_packed_types_preserve_region_and_bounded_depth(detector):
    features = _hits([431021, 11032, 1032, 302010, 2013], sides=[0, 0, 0, -1, 1])
    mask = torch.ones(1, features.shape[1], dtype=torch.bool)
    encoded = HitTypeEncoding(detector)(features, ~mask, mask)[0]
    assert _active(encoded[0]) == {"hit_calo_kind_had", "hit_calo_system_hcal", "hit_calo_layout_barrel", "hit_calo_depth", "hit_calo_depth_valid"}
    assert float(encoded[0, _INDEX["hit_calo_depth"]]) == pytest.approx(43 / 75)
    assert _active(encoded[1]) == {"hit_calo_kind_muon", "hit_calo_system_yoke", "hit_calo_layout_barrel", "hit_calo_depth", "hit_calo_depth_valid"}
    assert float(encoded[1, _INDEX["hit_calo_depth"]]) == pytest.approx(1 / 33)
    assert _active(encoded[2]) == _active(encoded[1]) - {"hit_calo_depth"}
    assert "hit_calo_endcap_minus" in _active(encoded[3])
    assert "hit_calo_endcap_plus" not in _active(encoded[3])
    assert "hit_calo_kind_unknown" in _active(encoded[4])
    assert "hit_calo_depth_valid" in _active(encoded[4])


def test_invalid_or_missing_packed_codes_use_only_known_metadata():
    features = _hits([0, float("nan"), 10010.5, 1 << 24, 431021], subdetectors=[0, 1, 2, 2, 1])
    calo = torch.tensor([[True, True, True, True, False]])
    encoded = HitTypeEncoding(Dataset.CLD_HITS)(features, torch.zeros_like(calo), calo)[0]
    assert _active(encoded[0]) == {"hit_calo_kind_em", "hit_calo_system_ecal", "hit_calo_layout_unknown"}
    assert _active(encoded[1]) == {"hit_calo_kind_had", "hit_calo_system_hcal", "hit_calo_layout_unknown"}
    for row in encoded[2:4]:
        assert _active(row) == {"hit_calo_kind_unknown", "hit_calo_system_unknown", "hit_calo_layout_unknown"}
    assert not _active(encoded[4])
    assert torch.isfinite(encoded).all()


def test_ild_tracker_flags_and_idea_hit_channels_are_distinct():
    flags = _hits([0, 1 << 30, 1 << 29, (1 << 30) | (1 << 29), 1])
    tracker = torch.ones_like(flags[..., 0], dtype=torch.bool)
    encoded = HitTypeEncoding(Dataset.ILD_HITS)(flags, tracker, ~tracker)[0]
    assert not _active(encoded[0])
    assert _active(encoded[1]) == {"hit_tracker_composite_spacepoint"}
    assert _active(encoded[2]) == {"hit_tracker_one_dimensional"}
    assert _active(encoded[3]) == _active(encoded[1]) | _active(encoded[2])
    assert _active(encoded[4]) == {"hit_tracker_type_unknown"}
    idea = _hits([1, 1, 2, 431021, 2])
    tracker = torch.tensor([[True, False, False, False, True]])
    encoded = HitTypeEncoding(Dataset.IDEA_HITS)(idea, tracker, ~tracker)[0]
    assert [_active(row) for row in encoded] == [
        {"hit_tracker_drift_wire"},
        {"hit_readout_cherenkov"},
        {"hit_readout_scintillation"},
        {"hit_readout_unknown"},
        {"hit_tracker_type_unknown"},
    ]


def test_colliderml_uses_region_not_placeholder_type():
    features = _hits([0, 431021, 0, 0, 0, 0, 0], subdetectors=[9, 10, 11, 12, 13, 14, 3])
    tracker = torch.tensor([[False] * 6 + [True]])
    encoded = HitTypeEncoding(Dataset.COLLIDERML_HITS)(features, tracker, ~tracker)[0]
    for i, row in enumerate(encoded[:6]):
        assert _active(row) >= ({"hit_calo_kind_em", "hit_calo_system_ecal"} if i < 3 else {"hit_calo_kind_had", "hit_calo_system_hcal"})
        layout = "hit_calo_layout_barrel" if i % 3 == 1 else "hit_calo_layout_endcap"
        assert layout in _active(row)
        assert ("hit_calo_endcap_minus" in _active(row)) == (i % 3 == 0)
        assert ("hit_calo_endcap_plus" in _active(row)) == (i % 3 == 2)
        assert "hit_calo_depth_valid" not in _active(row)
    assert not _active(encoded[-1])


def _mixed_model(dataset, elements, encoding="categorical"):
    source = dataset.value.removesuffix("_hits")
    sample = "colliderml_ttbar_full" if source == "colliderml" else f"{source}_edm_ttbar_full"
    config = MLPFConfig.model_validate(
        {
            "dataset": dataset,
            "data_dir": "/tmp",
            "full_elements": elements,
            "train_dataset": {dataset.value: {"physical": {"samples": {sample: {"version": "1.0.0", "splits": ["1"]}}}}},
            "conv_type": "heptv2",
            "model": {
                "type": "heptv2",
                "output_mode": "set",
                "hit_type_encoding": encoding,
                "hit_feature_engineering": {"enabled": any(kind.startswith("hit_") for kind in elements)},
                "heptv2": {"num_convs": 1, "num_heads": 2, "embedding_dim": 16, "width": 16, "block_size": 8, "dropout_ff": 0.0},
                "set_decoder": {"num_slots": 4, "num_layers": 1, "num_heads": 2, "query_init": "input-conditioned"},
            },
        }
    )
    return MLPF(config)


@pytest.mark.parametrize("dataset", sorted(HIT_TYPE_DATASETS, key=lambda member: member.value))
def test_mixed_model_uses_encoding_only_for_hit_rows(dataset):
    model = _mixed_model(dataset, ["track", "hit_calo", "cluster", "hit_tracker"])
    features = torch.zeros(1, 8, model.raw_input_dim)
    features[0, :4, 0] = torch.arange(1, 5)
    features[0, :4, 4] = 1
    features[0, :4, 5] = 1
    features[0, :4, HIT_TYPE_COLUMN] = torch.tensor([13, 431021, 33, 1 << 30])
    if dataset == Dataset.IDEA_HITS:
        features[0, 1, HIT_TYPE_COLUMN] = 2
        features[0, 3, HIT_TYPE_COLUMN] = 1
    features[0, 1, 10] = 10 if dataset == Dataset.COLLIDERML_HITS else 0
    valid = features[..., 0] != 0
    view = model._engineer_input_features(features, valid)
    assert view.shape[-1] == model.input_dim
    torch.testing.assert_close(view[0, :4, HIT_TYPE_COLUMN], torch.tensor([13, 0, 33, 0.0]))
    encoded = view[..., -len(HIT_TYPE_FEATURES) :]
    assert torch.count_nonzero(encoded[0, [0, 2, 4, 5, 6, 7]]) == 0
    assert _active(encoded[0, 1])
    raw_decoder = []
    with model.set_decoder.register_forward_pre_hook(lambda module, args: raw_decoder.append(args[2])):
        output = model(features, valid)
    assert raw_decoder[0].shape == features.shape
    torch.testing.assert_close(raw_decoder[0], view[..., : model.raw_input_dim])
    total = sum(v.float().square().mean() for v in output)
    total.backward()
    assert torch.isfinite(total)
    assert torch.isfinite(model.nn0[0].weight.grad).all()
    assert torch.count_nonzero(model.nn0[0].weight.grad[:, -len(HIT_TYPE_FEATURES) :])


def test_full_selection_with_no_hits_keeps_checkpoint_shape():
    enabled = _mixed_model(Dataset.CLD_HITS, ["cluster", "track"])
    raw = _mixed_model(Dataset.CLD_HITS, ["cluster", "track"], encoding="raw")
    assert enabled.hit_type_encoder is None
    enabled.load_state_dict(raw.state_dict(), strict=True)
    features = torch.ones(1, 2, enabled.raw_input_dim)
    assert torch.equal(enabled._engineer_input_features(features, None), raw._engineer_input_features(features, None))


def _hit_recipe(backbone, elements, *overrides):
    return MLPFConfig.from_spec(
        _SPEC,
        "pyg-cld-hits-heptv2-set-v1",
        "cld",
        extra_args=[
            "--model.type",
            backbone,
            "--full_elements",
            str(list(elements)),
            "--model.backbone.num_convs",
            "1",
            "--model.attention",
            '{"attention_type":"math","num_heads":2,"head_dim":8}',
            "--model.heptv2",
            '{"num_heads":2,"embedding_dim":16,"width":16,"block_size":8}',
            "--model.hit_feature_engineering.enabled",
            "false",
            "--model.set_decoder.num_slots",
            "4",
            "--model.set_decoder.num_heads",
            "2",
            "--model.set_decoder.num_layers",
            "1",
            *overrides,
        ],
    )


@pytest.mark.parametrize("backbone", ["attention", "heptv2"])
@pytest.mark.parametrize(
    "elements,hit_codes",
    [
        (("hit_tracker", "hit_calo"), {1: 1, 2: 2}),
        (("track", "hit_tracker"), {1: 2}),
        (("cluster", "hit_calo"), {2: 2}),
        (("track", "cluster"), {}),
    ],
)
def test_fresh_recipe_defaults_to_encoding_exactly_when_hits_are_selected(backbone, elements, hit_codes):
    config = _hit_recipe(backbone, elements)
    assert config.model.hit_type_encoding == ("categorical" if hit_codes else "raw")
    assert config.hit_element_codes() == hit_codes
    model = MLPF(config).eval()
    assert (model.hit_type_encoder is not None) == bool(hit_codes)
    assert model.input_dim == model.raw_input_dim + (len(HIT_TYPE_FEATURES) if hit_codes else 0)
    features = torch.zeros(1, 8, model.raw_input_dim)
    features[0, :2, 0] = torch.tensor([1, 2])
    features[0, :2, 4:6] = 1
    features[0, :2, HIT_TYPE_COLUMN] = 431021
    mask = features[..., 0] != 0
    with torch.inference_mode():
        engineered = model._engineer_input_features(features, mask)
        assert all(output.isfinite().all() for output in model(features, mask))
    for code in (1, 2):
        assert engineered[0, code - 1, HIT_TYPE_COLUMN] == (0 if code in hit_codes.values() else 431021)


@pytest.mark.parametrize(
    "overrides,encoding,mask_raw",
    [
        (("--model.hit_type_encoding", "raw"), "raw", False),
        (("--model.zero_hit_type", "true"), "raw", True),
        (("--model.zero_hit_type", "true", "--model.hit_type_encoding", "categorical"), "categorical", True),
    ],
)
def test_hit_recipe_preserves_explicit_legacy_and_categorical_overrides(overrides, encoding, mask_raw):
    config = _hit_recipe("attention", ("hit_tracker", "hit_calo"), *overrides)
    model = MLPF(config)
    assert config.model.hit_type_encoding == encoding
    assert model.mask_hit_type == mask_raw


def test_legacy_config_without_encoding_can_reload_original_weights():
    raw = _hit_recipe("heptv2", ("hit_tracker", "hit_calo"), "--model.hit_type_encoding", "raw")
    original = MLPF(raw)
    saved = raw.model_dump()
    saved["model"].pop("hit_type_encoding")
    reloaded = MLPFConfig.model_validate(saved)
    assert reloaded.model.hit_type_encoding == "raw"
    MLPF(reloaded).load_state_dict(original.state_dict(), strict=True)
    # Older pickled Pydantic objects can also be loaded directly by inference tools.
    del reloaded.model.hit_type_encoding
    MLPF(reloaded).load_state_dict(original.state_dict(), strict=True)


def test_tracks_and_clusters_recipe_has_no_hit_encoding_even_if_requested():
    config = MLPFConfig.from_spec(_SPEC, "pyg-cld-v1", "cld", extra_args=["--model.hit_type_encoding", "categorical"])
    model = MLPF(config)
    assert not config.hit_element_codes()
    assert model.hit_type_encoder is None
    assert model.input_dim == model.raw_input_dim
