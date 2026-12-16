from unittest.mock import Mock

import pytest
import torch
from scipy.optimize import linear_sum_assignment

from mlpf.conf import DatasetSample, MLPFConfig, PhysicalDataset, SetDecoderConfig
from mlpf.model.losses import LOSS_TASKS, FAMOTaskLossWeights
from mlpf.model.mlpf import MLPF
from mlpf.model.PFDataset import PFBatch
from mlpf.model.set_decoder import ParticleSetDecoder, _flash_multihead_attention, _phi_sector
from mlpf.model.set_losses import (
    SetMatcherWeights,
    _flat_matches,
    _pairwise_matching_cost,
    hit_grouping_loss,
    hungarian_match,
    set_event_loss,
    set_mlpf_loss,
)
from mlpf.model.utils import unpack_predictions, unpack_target

REGRESSION_WEIGHTS = {feature: 1.0 for feature in ("pt", "eta", "sin_phi", "cos_phi", "energy")}


def make_config(num_slots=4, **set_decoder_overrides):
    return MLPFConfig.model_validate(
        {
            "dataset": "cld_hits",
            "data_dir": "/tmp",
            "model": {
                "type": "heptv2",
                "output_mode": "set",
                "input_encoding": "joint",
                "heptv2": {
                    "num_convs": 0,
                    "num_heads": 2,
                    "embedding_dim": 16,
                    "width": 16,
                    "block_size": 8,
                },
                "set_decoder": {
                    "num_slots": num_slots,
                    "num_layers": 2,
                    "num_heads": 2,
                    **set_decoder_overrides,
                },
                "hit_feature_engineering": {"enabled": False},
            },
            "conv_type": "heptv2",
        }
    )


def make_attention_config(num_slots=4):
    return MLPFConfig.model_validate(
        {
            "dataset": "cld_hits",
            "data_dir": "/tmp",
            "model": {
                "type": "attention",
                "output_mode": "set",
                "input_encoding": "joint",
                "attention": {
                    "attention_type": "math",  # These parameter/gradient tests run on CPU.
                    "num_convs": 1,
                    "num_heads": 2,
                    "head_dim": 8,
                    "use_pre_layernorm": True,
                },
                "set_decoder": {
                    "num_slots": num_slots,
                    "num_layers": 1,
                    "num_heads": 2,
                },
                "hit_feature_engineering": {"enabled": False},
            },
            "conv_type": "attention",
        }
    )


def make_target_tensor(batch_size=1, num_targets=2):
    target = torch.zeros(batch_size, num_targets, 14)
    phi = torch.linspace(-torch.pi, torch.pi, num_targets + 1)[:-1]
    pt = torch.linspace(1.0, 20.0, num_targets)
    target[..., 0] = (torch.arange(num_targets) % 5) + 1
    target[..., 2] = torch.log(pt)
    target[..., 3] = torch.linspace(-2.0, 2.0, num_targets)
    target[..., 4] = torch.sin(phi)
    target[..., 5] = torch.cos(phi)
    target[..., 6] = torch.log(pt + 2.0)
    target[..., 13] = torch.arange(1, num_targets + 1)
    return target


@pytest.mark.parametrize("backbone", ["heptv2", "attention"])
def test_real_set_loss_and_gradients_across_microbatch_sizes(backbone):
    import copy

    from mlpf.model.PFDataset import Collater
    from mlpf.model.training import train_accumulated_step

    torch.manual_seed(12345)
    config = make_config() if backbone == "heptv2" else make_attention_config()
    if backbone == "heptv2":
        config.model.heptv2.dropout_ff = 0.0
        config.model.heptv2.pack_padding = True
    config.model.backbone.num_convs = 1
    decoder = config.model.set_decoder
    decoder.num_layers = 2
    decoder.query_init = "input-conditioned"
    decoder.hit_grouping = True
    decoder.hit_grouping_checkpointing = False
    decoder.hit_grouping_loss_weight = 0.1
    decoder.cardinality_loss_weight = 0.05
    decoder.auxiliary_loss_weight = 0.25
    template = MLPF(config)

    generator = torch.Generator().manual_seed(321)
    events = []
    for length, targets in [(13, 1), (29, 3), (19, 2), (41, 4)]:
        width = ((length + 7) // 8) * 8
        features = torch.zeros(width, config.input_dim)
        features[:length] = torch.randn(length, config.input_dim, generator=generator)
        features[:length, 0] = 1 + torch.arange(length) % 2
        features[:length, 1] = features[:length, 1].abs() + 0.1
        features[:length, 5] = features[:length, 5].abs() + 0.1
        target_set = make_target_tensor(num_targets=targets)[0]
        hit_targets = torch.zeros(width, target_set.shape[-1])
        hit_targets[: length - 1] = target_set[torch.arange(length - 1) % targets]
        events.append({"X": features, "ytarget": hit_targets, "ytarget_set": target_set})
    collate = Collater(["X", "ytarget", "ytarget_set"], [])

    def update(microbatch_size):
        model = copy.deepcopy(template)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        batches = [collate(events[i : i + microbatch_size]) for i in range(0, len(events), microbatch_size)]
        losses, _, _ = train_accumulated_step("cpu", 1, model, optimizer, batches, None, "cpu", torch.float32, torch.amp.GradScaler(enabled=False))
        return losses, {name: param.grad for name, param in model.named_parameters() if param.grad is not None}

    expected_loss, expected_grads = update(1)
    for size in (2, 4):
        actual_loss, actual_grads = update(size)
        assert actual_loss == pytest.approx(expected_loss, rel=3e-5, abs=3e-6)
        assert actual_grads.keys() == expected_grads.keys()
        for name, expected in expected_grads.items():
            torch.testing.assert_close(actual_grads[name], expected, rtol=5e-4, atol=5e-5, msg=name)


@pytest.mark.parametrize("decoder", [None, {"num_slots": 7, "no_object_weight": 0.3, "matcher": {"dr_scale": 0.25}}])
def test_set_config_populates_decoder_and_honors_explicit_settings(decoder):
    model = {"type": "heptv2", "output_mode": "set", "heptv2": {}}
    if decoder is not None:
        model["set_decoder"] = decoder
    config = MLPFConfig.model_validate({"dataset": "cld_hits", "data_dir": "/tmp", "model": model, "conv_type": "heptv2"})
    assert config.model.set_decoder is not None
    if decoder is not None:
        assert config.model.set_decoder.num_slots == decoder["num_slots"]
        assert config.model.set_decoder.no_object_weight == decoder["no_object_weight"]
        assert config.model.set_decoder.matcher.dr_scale == decoder["matcher"]["dr_scale"]


def test_set_config_accepts_colliderml_hits():
    config = MLPFConfig.model_validate(
        {
            "dataset": "colliderml_hits",
            "data_dir": "/tmp",
            "model": {"type": "heptv2", "output_mode": "set", "heptv2": {}},
            "conv_type": "heptv2",
        }
    )

    assert config.model.set_decoder is not None


def test_set_config_rejects_local_attention_for_global_queries():
    with pytest.raises(ValueError, match="local_attention_radius requires"):
        make_config(local_attention_radius=0.4)


def test_set_config_rejects_sectorized_attention_for_global_queries():
    with pytest.raises(ValueError, match="sectorized attention requires"):
        make_config(attention_mode="sectorized")


def test_hit_grouping_uses_predicted_membership_and_event_local_truth():
    config = make_config(
        num_slots=4,
        query_init="input-conditioned",
        hit_grouping=True,
        hit_grouping_dim=8,
        hit_grouping_chunk_size=2,
    )
    model = MLPF(config)
    features = torch.zeros(1, 6, config.input_dim)
    features[0, :5, 0] = torch.tensor([1, 1, 2, 2, 2])
    features[0, :5, 1] = 1.0
    features[0, :5, 5] = 1.0
    features[0, :5, 3] = 0.0
    features[0, :5, 4] = 1.0
    target = make_target_tensor(num_targets=2)
    hit_target = torch.zeros(1, 6, 14)
    hit_target[0, :5, 13] = torch.tensor([1, 1, 1, 2, 0])
    batch = PFBatch(X=features, ytarget=hit_target, ytarget_set=target)
    output = model(features, batch.mask)
    assert output.hit_grouping is not None
    assert output[2].shape == (1, 4, 5)
    grouping_loss = hit_grouping_loss(
        output.hit_grouping,
        batch,
        [(torch.tensor([3, 1]), torch.tensor([0, 1]))],
        chunk_size=2,
    )
    assert torch.isfinite(grouping_loss)
    grouping_loss.backward()
    assert model.set_decoder.hit_grouping_hit.weight.grad is not None
    assert model.set_decoder.hit_grouping_slot.weight.grad is not None
    assert model.set_decoder.hit_grouping_background.weight.grad is not None


@pytest.mark.parametrize("fit_weight,checkpointing", [(0.0, True), (0.1, True), (0.0, False)])
def test_hit_grouping_is_included_in_set_training_loss(fit_weight, checkpointing, monkeypatch):
    from mlpf.model import set_losses
    from mlpf.model.training import model_step

    checkpoint = Mock(wraps=set_losses.checkpoint)
    monkeypatch.setattr(set_losses, "checkpoint", checkpoint)
    config = make_config(
        num_slots=4,
        query_init="input-conditioned",
        hit_grouping=True,
        hit_grouping_checkpointing=checkpointing,
        tracker_geometry_loss_weight=fit_weight,
        tracker_curvature_loss_weight=fit_weight,
    )
    model = MLPF(config)
    features = torch.zeros(1, 5, config.input_dim)
    features[..., 0] = torch.tensor([1, 1, 2, 2, 2])
    features[..., 1] = 1
    features[..., 4] = 1
    features[..., 5] = 1
    target = make_target_tensor(num_targets=2)
    hit_target = torch.zeros(1, 5, 14)
    hit_target[0, :, 13] = torch.tensor([1, 1, 2, 2, 0])
    batch = PFBatch(X=features, ytarget=hit_target, ytarget_set=target)
    loss, losses, _, _, _, _ = model_step(batch, model, None, REGRESSION_WEIGHTS)
    assert losses["HitGrouping"] > 0
    assert ("TrackerGeometry" in losses) == (fit_weight > 0)
    assert ("TrackerCurvature" in losses) == (fit_weight > 0)
    loss.backward()
    assert checkpoint.called == checkpointing
    assert model.set_decoder.hit_grouping_projection.weight.grad is not None


def test_hit_grouping_labels_are_local_to_each_event():
    features = torch.ones(2, 3, 15)
    targets = make_target_tensor(batch_size=2, num_targets=2)
    hit_targets = torch.zeros(2, 3, 14)
    hit_targets[..., 13] = torch.tensor([[1, 2, 0], [1, 2, 0]])
    batch = PFBatch(X=features, ytarget=hit_targets, ytarget_set=targets)
    hit_keys = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]] * 2)
    slot_keys = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]])
    background = torch.tensor([[[-10.0], [-10.0], [10.0]]] * 2)
    matches = [
        (torch.tensor([0, 1]), torch.tensor([0, 1])),
        (torch.tensor([1, 0]), torch.tensor([0, 1])),
    ]
    loss = hit_grouping_loss((hit_keys, slot_keys, background), batch, matches, chunk_size=2)
    assert loss < 0.01


def test_phi_sectors_wrap_at_periodic_boundary():
    sectors = _phi_sector(torch.tensor([-torch.pi, torch.pi, -torch.pi + 0.01, torch.pi - 0.01]), 32)
    assert sectors.tolist() == [0, 0, 0, 31]


@pytest.mark.parametrize("use_flash", [True, False])
def test_global_set_attention_matches_unmasked_attention_without_dense_pairwise_mask(monkeypatch, use_flash):
    module = torch.nn.MultiheadAttention(16, 2, batch_first=True, dropout=0.0)
    queries = torch.randn(2, 5, 16, requires_grad=True)
    memory = torch.randn(2, 9, 16, requires_grad=True)
    mask = torch.ones(2, 9, dtype=torch.bool)
    mask[1, 6:] = False
    expected = torch.stack(
        [
            module(queries[index : index + 1], memory[index : index + 1, mask[index]], memory[index : index + 1, mask[index]], need_weights=False)[0][
                0
            ]
            for index in range(2)
        ]
    )

    def reject_dense_attention(*args, **kwargs):
        raise AssertionError("Set decoder called dense MultiheadAttention.forward")

    monkeypatch.setattr(torch.nn.MultiheadAttention, "forward", reject_dense_attention)
    actual = _flash_multihead_attention(module, queries, memory, mask, use_flash=use_flash)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    actual.sum().backward()
    assert queries.grad is not None and memory.grad is not None


@pytest.mark.parametrize("use_flash", [True, False])
def test_global_set_attention_returns_zero_for_event_without_hits(use_flash):
    module = torch.nn.MultiheadAttention(16, 2, batch_first=True)
    queries = torch.randn(1, 5, 16)
    memory = torch.randn(1, 9, 16)
    mask = torch.zeros(1, 9, dtype=torch.bool)

    output = _flash_multihead_attention(module, queries, memory, mask, use_flash=use_flash)

    torch.testing.assert_close(output, torch.zeros_like(output))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dropout,training", [(0.0, True), (0.1, False)])
@pytest.mark.parametrize("use_flash", [True, False])
def test_gpu_set_attention_matches_dense_outputs_and_gradients(monkeypatch, dropout, training, use_flash):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    import mlpf.model.set_decoder as decoder

    if use_flash and decoder.torch_varlen_attn is None:
        pytest.skip("requires PyTorch native varlen attention")
    monkeypatch.setattr(decoder, "flash_attn_varlen_func", None)
    torch.manual_seed(12345)
    module = torch.nn.MultiheadAttention(64, 2, batch_first=True, dropout=dropout).cuda()
    module.train(training)
    queries = torch.randn(3, 5, 64, device="cuda", requires_grad=True)
    memory = torch.randn(3, 9, 64, device="cuda", requires_grad=True)
    mask = torch.tensor([[True] * 9, [True, False, True, False, True, True, False, True, False], [False] * 9], device="cuda")
    with sdpa_kernel(SDPBackend.MATH):
        expected = torch.stack(
            [
                (
                    module(queries[i : i + 1], memory[i : i + 1, mask[i]], memory[i : i + 1, mask[i]], need_weights=False)[0][0]
                    if mask[i].any()
                    else queries[i] * 0
                )
                for i in range(3)
            ]
        )
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_flash):
        actual = decoder._flash_multihead_attention(module, queries, memory, mask, use_flash=use_flash)
    torch.testing.assert_close(actual.float(), expected, rtol=0.03, atol=0.003)
    assert torch.count_nonzero(actual[2]) == 0
    inputs = (queries, memory, *module.parameters())
    actual_grads = torch.autograd.grad(actual.float().square().sum(), inputs)
    expected_grads = torch.autograd.grad(expected.float().square().sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert torch.isfinite(actual_grad).all()
        # Compare to FP32 math attention using relative L2 error. BF16 rounding
        # can dominate individual near-zero entries of accumulated weight grads.
        relative_error = (actual_grad - expected_grad).norm() / expected_grad.norm().clamp_min(1e-6)
        assert relative_error < 0.02


def test_heptv2_sectorized_set_decoder_forward_backward():
    config = make_config(
        num_slots=12,
        query_init="input-conditioned",
        attention_mode="sectorized",
        num_sectors=8,
        sector_neighbors=1,
        num_layers=2,
        proposal_mode="grid-diverse",
        use_aggregate_anchors=True,
    )
    config.model.heptv2.num_convs = 1
    model = MLPF(config)
    features = torch.randn(2, 16, config.input_dim)
    features[..., 0] = torch.tensor([1, 2] * 8)
    features[..., 1] = features[..., 1].abs() + 0.1
    features[..., 5] = features[..., 5].abs() + 0.1
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[1, 10:] = False

    predictions = model(features, mask)
    assert predictions[2].shape == (2, 12, 5)
    assert all(torch.isfinite(output).all() for output in predictions)
    sum(output.square().mean() for output in predictions).backward()
    assert model.set_decoder.layers[0].cross_attention.in_proj_weight.grad is not None
    assert model.set_decoder.layers[0].self_attention.in_proj_weight.grad is not None
    assert [name for name, parameter in model.named_parameters() if parameter.grad is None] == []


@pytest.mark.parametrize("override", [{"proposal_mode": "grid-diverse"}, {"use_aggregate_anchors": True}])
def test_set_config_rejects_object_formation_for_global_queries(override):
    with pytest.raises(ValueError, match="query_init='input-conditioned'"):
        make_config(**override)


def test_set_config_rejects_non_hit_datasets():
    with pytest.raises(ValueError, match="supported only for the hit datasets"):
        MLPFConfig.model_validate(
            {
                "dataset": "cld",
                "data_dir": "/tmp",
                "model": {"type": "heptv2", "output_mode": "set", "heptv2": {}},
                "conv_type": "heptv2",
            }
        )


def test_set_model_output_axis_is_num_slots():
    config = make_config(num_slots=4)
    model = MLPF(config)
    X = torch.randn(2, 11, config.input_dim)
    X[..., 0] = 1
    X[..., 1] = X[..., 1].abs() + 0.1
    X[..., 5] = X[..., 5].abs() + 0.1
    mask = torch.ones(2, 11, dtype=torch.bool)
    mask[1, 7:] = False

    presence, pid, momentum, pileup = model(X, mask)

    assert presence.shape == (2, 4, 2)
    assert pid.shape == (2, 4, config.num_classes)
    assert momentum.shape == (2, 4, 5)
    assert pileup.shape == (2, 4, 2)
    torch.testing.assert_close(torch.linalg.vector_norm(momentum[..., 2:4], dim=-1), torch.ones(2, 4))


def test_input_conditioned_set_decoder_forward_backward():
    config = make_config(
        num_slots=6,
        query_init="input-conditioned",
        local_attention_radius=0.4,
        tracker_query_fraction=0.5,
        num_layers=3,
        auxiliary_loss_weight=0.25,
    )
    model = MLPF(config)
    X = torch.randn(2, 12, config.input_dim)
    X[..., 0] = torch.tensor([1, 2] * 6)
    X[..., 1] = X[..., 1].abs() + 0.1
    X[..., 5] = X[..., 5].abs() + 0.1
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, 9:] = False

    predictions = model(X, mask)
    assert predictions[2].shape == (2, 6, 5)
    assert len(predictions.auxiliary_predictions) == 2
    assert not hasattr(model.set_decoder, "auxiliary_outputs")
    assert all(torch.isfinite(output).all() for prediction in predictions for output in [prediction])

    auxiliary = [output for prediction in predictions.auxiliary_predictions for output in prediction]
    sum(output.square().mean() for output in [*predictions, *auxiliary]).backward()
    assert [name for name, parameter in model.named_parameters() if parameter.grad is None] == []


def test_grid_diverse_queries_choose_one_representative_per_angular_cell():
    config = make_config(
        num_slots=4,
        query_init="input-conditioned",
        local_attention_radius=0.4,
        tracker_query_fraction=0.5,
        proposal_mode="grid-diverse",
        proposal_grid_size=0.2,
    )
    decoder = MLPF(config).set_decoder
    features = torch.zeros(6, config.input_dim)
    features[:, 0] = torch.tensor([1, 1, 1, 2, 2, 2])
    features[:, 2] = torch.tensor([0.01, 0.02, 0.45, 0.01, 0.02, 0.45])
    phi = torch.tensor([0.01, 0.02, 0.45, 0.01, 0.02, 0.45])
    features[:, 3] = torch.sin(phi)
    features[:, 4] = torch.cos(phi)
    features[:, 5] = torch.tensor([0.0, 0.0, 0.0, 1.0, 3.0, 2.0])
    features[:, 6] = torch.tensor([20.0, 10.0, 30.0, 1000.0, 1000.0, 1000.0])

    summaries, scores, representatives = decoder._angular_grid_summary(features, torch.ones(6, dtype=torch.bool), 0.2)

    assert representatives.tolist() == [False, True, True, False, True, True]
    assert representatives.sum() == 4
    torch.testing.assert_close(summaries[3, 2], torch.log1p(torch.tensor(4.0)))
    torch.testing.assert_close(scores[3], scores[4])


def test_angular_grid_keeps_detector_types_separate_at_bin_boundaries():
    features = torch.zeros(2, 9)
    features[:, 0] = torch.tensor([1.0, 2.0])
    features[:, 2] = torch.tensor([10.0, -10.0])
    features[:, 4:6] = 1.0

    decoder = MLPF(make_config()).set_decoder
    summaries, _, representatives = decoder._angular_grid_summary(features, torch.ones(2, dtype=torch.bool), 0.1)

    assert representatives.tolist() == [True, True]
    torch.testing.assert_close(summaries[:, 0], torch.log1p(torch.ones(2)))


def test_grid_diverse_queries_use_remaining_cell_representatives_before_duplicate_hits():
    config = make_config(num_slots=4, query_init="input-conditioned", proposal_mode="grid-diverse", tracker_query_fraction=0.5)
    decoder = MLPF(config).set_decoder
    features = torch.zeros(5, config.input_dim)
    features[:, 0] = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0])
    features[:, 2] = torch.tensor([0.01, 0.31, 0.61, 1.01, 1.02])
    features[:, 4] = 1.0
    features[:, 5] = torch.tensor([0.0, 0.0, 0.0, 10.0, 20.0])
    memory = torch.zeros(1, 5, decoder.queries.shape[-1])

    _, references, reference_mask, _, _ = decoder._input_conditioned_queries(memory, torch.ones(1, 5, dtype=torch.bool), features.unsqueeze(0))

    assert reference_mask.all()
    torch.testing.assert_close(references[0, :, 0].sort().values, torch.tensor([0.01, 0.31, 0.61, 1.02]))


def test_grid_diverse_queries_prioritize_distinct_high_energy_cells():
    config = make_config(num_slots=2, query_init="input-conditioned", proposal_mode="grid-diverse", tracker_query_fraction=0.0)
    decoder = MLPF(config).set_decoder
    features = torch.zeros(1, 4, config.input_dim)
    features[0, :, 0] = 2
    features[0, :, 2] = torch.tensor([0.01, 0.02, 0.51, 1.01])
    features[0, :, 4] = 1
    features[0, :, 5] = torch.tensor([1.0, 10.0, 5.0, 0.1])
    memory = torch.zeros(1, 4, decoder.queries.shape[-1])

    _, references, reference_mask, _, _ = decoder._input_conditioned_queries(memory, torch.ones(1, 4, dtype=torch.bool), features)

    assert reference_mask.all()
    torch.testing.assert_close(references[0, :, 0].sort().values, torch.tensor([0.02, 0.51]))


def test_aggregate_anchor_set_decoder_forward_backward():
    config = make_config(
        num_slots=6,
        query_init="input-conditioned",
        local_attention_radius=0.4,
        proposal_mode="grid-diverse",
        use_aggregate_anchors=True,
        num_layers=2,
    )
    model = MLPF(config)
    X = torch.randn(2, 12, config.input_dim)
    X[..., 0] = torch.tensor([1, 2] * 6)
    X[..., 1] = X[..., 1].abs() + 0.1
    X[..., 5] = X[..., 5].abs() + 0.1
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, 9:] = False

    predictions = model(X, mask)
    sum(output.square().mean() for output in predictions).backward()

    assert all(torch.isfinite(output).all() for output in predictions)
    assert model.set_decoder.aggregate_projection[0].weight.grad is not None
    assert [name for name, parameter in model.named_parameters() if parameter.grad is None] == []


def test_auxiliary_outputs_belong_to_their_forward_pass():
    config = make_config(num_layers=3, auxiliary_loss_weight=0.25)
    model = MLPF(config)
    mask = torch.ones(1, 8, dtype=torch.bool)
    first_input = torch.randn(1, 8, config.input_dim)
    second_input = torch.randn(1, 8, config.input_dim)
    for features in (first_input, second_input):
        features[..., 0] = 1
        features[..., 1] = features[..., 1].abs() + 0.1
        features[..., 5] = features[..., 5].abs() + 0.1

    first_output = model(first_input, mask)
    second_output = model(second_input, mask)

    assert len(first_output.auxiliary_predictions) == 2
    assert len(second_output.auxiliary_predictions) == 2
    assert first_output.auxiliary_predictions is not second_output.auxiliary_predictions
    assert any(
        not torch.equal(first, second)
        for first_layer, second_layer in zip(
            first_output.auxiliary_predictions,
            second_output.auxiliary_predictions,
        )
        for first, second in zip(first_layer, second_layer)
    )


def test_model_step_applies_configured_cardinality_and_auxiliary_losses():
    from mlpf.model.training import model_step

    config = make_config(
        num_slots=6,
        query_init="input-conditioned",
        local_attention_radius=0.4,
        num_layers=3,
        cardinality_loss_weight=0.05,
        auxiliary_loss_weight=0.25,
    )
    model = MLPF(config)
    X = torch.randn(1, 10, config.input_dim)
    X[..., 0] = torch.tensor([1, 2] * 5)
    X[..., 1] = X[..., 1].abs() + 0.1
    X[..., 5] = X[..., 5].abs() + 0.1
    batch = PFBatch(X=X, ytarget_set=make_target_tensor(num_targets=2))

    loss, losses, _, _, _, _ = model_step(batch, model, None, REGRESSION_WEIGHTS)
    loss.backward()

    assert torch.isfinite(loss)
    assert losses["Cardinality"] > 0
    assert losses["Auxiliary"] > 0
    assert model.set_decoder.reference_delta_heads[0].weight.grad is not None


def test_attention_set_model_loads_older_configs_without_widths():
    config = make_attention_config()
    state = MLPF(config).state_dict()
    # Pydantic pickles from before these options omit the fields, even with default values defined now.
    del config.model.attention.width
    del config.model.attention.ffn_dim
    MLPF(config).load_state_dict(state, strict=True)


def test_attention_set_model_has_no_unused_elementwise_parameters():
    config = make_attention_config()
    model = MLPF(config)
    X = torch.randn(2, 8, config.input_dim)
    X[..., 0] = 1
    mask = torch.ones(2, 8, dtype=torch.bool)

    predictions = model(X, mask)
    sum(prediction.square().mean() for prediction in predictions).backward()

    assert model.classification_norm is None
    assert model.regression_norm is None
    assert [name for name, parameter in model.named_parameters() if parameter.grad is None] == []


def test_hungarian_match_finds_permuted_particles():
    ytarget_tensor = make_target_tensor()
    targets = unpack_target(ytarget_tensor, None)
    predictions = {
        "cls_binary": torch.tensor([[[-5.0, 5.0], [-5.0, 5.0]]]),
        "cls_id_onehot": torch.tensor([[[-5.0, -5.0, 5.0, -5.0, -5.0, -5.0], [-5.0, 5.0, -5.0, -5.0, -5.0, -5.0]]]),
        "pt": targets["pt"].flip(1),
        "eta": targets["eta"].flip(1),
        "sin_phi": targets["sin_phi"].flip(1),
        "cos_phi": targets["cos_phi"].flip(1),
        "energy": targets["energy"].flip(1),
    }

    matches = hungarian_match(targets, predictions, torch.ones(1, 2, dtype=torch.bool))

    slot_indices, target_indices = matches[0]
    assert slot_indices.tolist() == [0, 1]
    assert target_indices.tolist() == [1, 0]


@pytest.mark.parametrize("num_events", [1, 2, 13])
def test_threaded_hungarian_match_equals_serial_per_event_assignment(num_events):
    torch.manual_seed(7)
    num_slots, max_targets = 12, 9
    target_tensor = make_target_tensor(batch_size=num_events, num_targets=max_targets)
    counts = torch.randint(0, max_targets + 1, (num_events,))
    counts[0], counts[-1] = 0, max_targets  # an empty and a full event
    target_tensor[torch.arange(max_targets) >= counts[:, None]] = 0.0
    target_mask = target_tensor[..., 0] != 0
    targets = unpack_target(target_tensor, None)
    predictions = {
        "cls_binary": torch.randn(num_events, num_slots, 2),
        "cls_id_onehot": torch.randn(num_events, num_slots, 6),
        **{key: torch.randn(num_events, num_slots) for key in ("pt", "eta", "sin_phi", "cos_phi", "energy")},
    }

    matches = hungarian_match(targets, predictions, target_mask)

    cost = _pairwise_matching_cost(targets, predictions, SetMatcherWeights())
    assert len(matches) == num_events
    for event_idx, (slots, target_indices) in enumerate(matches):
        expected_slots, expected_targets = linear_sum_assignment(cost[event_idx, :, : counts[event_idx]].numpy())
        assert slots.tolist() == expected_slots.tolist()
        assert target_indices.tolist() == expected_targets.tolist()


def test_hungarian_match_reports_nonfinite_prediction():
    targets = unpack_target(make_target_tensor(num_targets=1), None)
    predictions = {
        "cls_binary": torch.zeros(1, 1, 2),
        "cls_id_onehot": torch.zeros(1, 1, 6),
        "pt": torch.tensor([[float("nan")]]),
        "eta": targets["eta"].clone(),
        "sin_phi": targets["sin_phi"].clone(),
        "cos_phi": targets["cos_phi"].clone(),
        "energy": targets["energy"].clone(),
    }

    with pytest.raises(ValueError, match="event 0.*slot 0, target 0.*prediction fields: pt: count=1.*target fields: none"):
        hungarian_match(targets, predictions, torch.ones(1, 1, dtype=torch.bool))


def test_hungarian_match_reports_nonfinite_target_with_zero_energy_weight():
    targets = unpack_target(make_target_tensor(num_targets=1), None)
    targets["energy"][0, 0] = float("nan")
    predictions = {
        "cls_binary": torch.zeros(1, 1, 2),
        "cls_id_onehot": torch.zeros(1, 1, 6),
        "pt": targets["pt"].clone(),
        "eta": targets["eta"].clone(),
        "sin_phi": targets["sin_phi"].clone(),
        "cos_phi": targets["cos_phi"].clone(),
        "energy": torch.zeros(1, 1),
    }

    with pytest.raises(ValueError, match="event 0.*slot 0, target 0.*prediction fields: none; target fields: energy: count=1"):
        hungarian_match(targets, predictions, torch.ones(1, 1, dtype=torch.bool))


def test_set_loss_is_target_permutation_invariant():
    torch.manual_seed(3)
    target_tensor = make_target_tensor()
    batch = PFBatch(X=torch.ones(1, 5, 15), ytarget_set=target_tensor)
    predictions = {
        "cls_binary": torch.randn(1, 4, 2, requires_grad=True),
        "cls_id_onehot": torch.randn(1, 4, 6, requires_grad=True),
        "pt": torch.randn(1, 4, requires_grad=True),
        "eta": torch.randn(1, 4, requires_grad=True),
        "sin_phi": torch.randn(1, 4, requires_grad=True),
        "cos_phi": torch.randn(1, 4, requires_grad=True),
        "energy": torch.randn(1, 4, requires_grad=True),
    }
    targets = unpack_target(target_tensor, None)
    losses, _ = set_event_loss(targets, predictions, batch.target_mask, REGRESSION_WEIGHTS)

    permutation = torch.tensor([1, 0])
    permuted_tensor = target_tensor[:, permutation]
    permuted_targets = unpack_target(permuted_tensor, None)
    permuted_mask = permuted_tensor[..., 0] != 0
    permuted_losses, _ = set_event_loss(permuted_targets, predictions, permuted_mask, REGRESSION_WEIGHTS)

    for key in losses:
        torch.testing.assert_close(losses[key], permuted_losses[key])
    sum(losses.values()).backward()
    assert predictions["cls_binary"].grad is not None


def test_set_loss_rejects_target_overflow():
    targets_tensor = make_target_tensor(num_targets=2)
    targets = unpack_target(targets_tensor, None)
    predictions = {
        "cls_binary": torch.zeros(1, 1, 2),
        "cls_id_onehot": torch.zeros(1, 1, 6),
        "pt": torch.zeros(1, 1),
        "eta": torch.zeros(1, 1),
        "sin_phi": torch.zeros(1, 1),
        "cos_phi": torch.ones(1, 1),
        "energy": torch.zeros(1, 1),
    }

    with pytest.raises(ValueError, match="2 targets.*1 slots"):
        hungarian_match(targets, predictions, torch.ones(1, 2, dtype=torch.bool))


def test_set_loss_supports_an_event_without_targets():
    target_tensor = torch.zeros(1, 0, 14)
    batch = PFBatch(X=torch.ones(1, 3, 15), ytarget_set=target_tensor)
    targets = unpack_target(target_tensor, None)
    predictions = {
        "cls_binary": torch.randn(1, 4, 2, requires_grad=True),
        "cls_id_onehot": torch.randn(1, 4, 6, requires_grad=True),
        "pt": torch.randn(1, 4, requires_grad=True),
        "eta": torch.randn(1, 4, requires_grad=True),
        "sin_phi": torch.randn(1, 4, requires_grad=True),
        "cos_phi": torch.randn(1, 4, requires_grad=True),
        "energy": torch.randn(1, 4, requires_grad=True),
    }

    losses, matches = set_event_loss(targets, predictions, batch.target_mask, REGRESSION_WEIGHTS)
    loss = sum(losses.values())
    loss.backward()

    assert torch.isfinite(loss)
    assert matches[0][0].numel() == 0
    assert losses["Classification"] == 0
    assert losses["Regression_pt"] == 0
    assert all(prediction.grad is not None for prediction in predictions.values())


def test_huber_momentum_caps_large_log_residuals_without_changing_geometry():
    targets = unpack_target(make_target_tensor(num_targets=1), None)
    predictions = {
        "cls_binary": torch.tensor([[[0.0, 1.0]]]),
        "cls_id_onehot": torch.zeros(1, 1, 6),
        "pt": targets["pt"] + 1.0,
        "eta": targets["eta"] + 0.1,
        "sin_phi": targets["sin_phi"].clone(),
        "cos_phi": targets["cos_phi"].clone(),
        "energy": targets["energy"] + 1.0,
    }
    target_mask = torch.ones(1, 1, dtype=torch.bool)

    mse, _ = set_event_loss(targets, predictions, target_mask, REGRESSION_WEIGHTS)
    huber, _ = set_event_loss(
        targets,
        predictions,
        target_mask,
        REGRESSION_WEIGHTS,
        momentum_loss="huber",
        momentum_huber_delta=0.2,
    )

    torch.testing.assert_close(huber["Regression_pt"], 0.36 * mse["Regression_pt"])
    torch.testing.assert_close(huber["Regression_energy"], 0.36 * mse["Regression_energy"])
    torch.testing.assert_close(huber["Regression_eta"], mse["Regression_eta"])


def test_cardinality_loss_penalizes_excess_present_slots():
    target_tensor = make_target_tensor(num_targets=2)
    targets = unpack_target(target_tensor, None)
    target_mask = torch.ones(1, 2, dtype=torch.bool)
    predictions = {
        "cls_binary": torch.tensor([[[0.0, 5.0], [0.0, 5.0], [5.0, 0.0], [5.0, 0.0]]]),
        "cls_id_onehot": torch.zeros(1, 4, 6),
        "pt": torch.zeros(1, 4),
        "eta": torch.zeros(1, 4),
        "sin_phi": torch.zeros(1, 4),
        "cos_phi": torch.ones(1, 4),
        "energy": torch.zeros(1, 4),
    }
    calibrated_losses, _ = set_event_loss(
        targets,
        predictions,
        target_mask,
        REGRESSION_WEIGHTS,
        cardinality_loss_weight=1.0,
    )
    predictions["cls_binary"] = torch.tensor([[[0.0, 5.0]] * 4])
    excess_losses, _ = set_event_loss(
        targets,
        predictions,
        target_mask,
        REGRESSION_WEIGHTS,
        cardinality_loss_weight=1.0,
    )

    assert calibrated_losses["Cardinality"] < excess_losses["Cardinality"]


def test_fixed_weights_sum_primary_and_auxiliary_losses():
    torch.manual_seed(5)
    target_tensor = make_target_tensor(num_targets=2)
    batch = PFBatch(X=torch.ones(1, 5, 15), ytarget_set=target_tensor)
    targets = unpack_target(target_tensor, None)

    def random_predictions():
        return {
            "cls_binary": torch.randn(1, 4, 2),
            "cls_id_onehot": torch.randn(1, 4, 6),
            **{feature: torch.randn(1, 4) for feature in REGRESSION_WEIGHTS},
        }

    predictions, auxiliary = random_predictions(), random_predictions()
    total, losses, diagnostics = set_mlpf_loss(
        targets,
        predictions,
        batch,
        REGRESSION_WEIGHTS,
        cardinality_loss_weight=0.05,
        auxiliary_predictions=[auxiliary],
        auxiliary_loss_weight=0.25,
    )

    final_losses, matches = set_event_loss(targets, predictions, batch.target_mask, REGRESSION_WEIGHTS, cardinality_loss_weight=0.05)
    layer_losses, _ = set_event_loss(targets, auxiliary, batch.target_mask, REGRESSION_WEIGHTS, cardinality_loss_weight=0.05, matches=matches)
    assert diagnostics is None
    torch.testing.assert_close(losses["Auxiliary"], 0.25 * sum(layer_losses.values()))
    torch.testing.assert_close(total, sum(final_losses.values()) + 0.25 * sum(layer_losses.values()))


@pytest.mark.parametrize("auxiliary_weight", [0.0, 0.25])
def test_famo_set_objective_balances_final_and_auxiliary_tasks_once(auxiliary_weight, monkeypatch):
    torch.manual_seed(12)
    target_tensor = make_target_tensor(num_targets=2)
    batch = PFBatch(X=torch.ones(1, 5, 15), ytarget_set=target_tensor)
    targets = unpack_target(target_tensor, None)

    def random_predictions():
        return {
            "cls_binary": torch.randn(1, 4, 2, requires_grad=True),
            "cls_id_onehot": torch.randn(1, 4, 6, requires_grad=True),
            **{feature: torch.randn(1, 4, requires_grad=True) for feature in REGRESSION_WEIGHTS},
        }

    predictions = random_predictions()
    auxiliary = [random_predictions(), random_predictions()]
    fixed_options = {
        "matcher_weights": SetMatcherWeights(geometry=0.25, energy=0.5),
        "no_object_weight": 0.4,
        "cardinality_loss_weight": 0.05,
        "momentum_loss": "huber",
        "momentum_huber_delta": 0.3,
    }
    grouping_weight = 0.1
    raw_grouping_loss = torch.tensor(2.0)
    monkeypatch.setattr("mlpf.model.set_losses.hit_grouping_loss", lambda *args, **kwargs: raw_grouping_loss)

    # Make the groups visibly unequal and check against the manual component objective.
    weighter = FAMOTaskLossWeights()
    weighter.logits.copy_(torch.tensor([0.3, -0.5, 0.9, 0.1]))
    objective, losses, diagnostics = set_mlpf_loss(
        targets,
        predictions,
        batch,
        dict.fromkeys(REGRESSION_WEIGHTS, 99.0),  # Attached weighters use unit regression multipliers.
        task_loss_weighter=weighter,
        auxiliary_predictions=auxiliary,
        auxiliary_loss_weight=auxiliary_weight,
        hit_grouping=object(),
        hit_grouping_loss_weight=grouping_weight,
        **fixed_options,
    )
    final, matches = set_event_loss(targets, predictions, batch.target_mask, REGRESSION_WEIGHTS, **fixed_options)
    layer_losses = [set_event_loss(targets, layer, batch.target_mask, REGRESSION_WEIGHTS, matches=matches, **fixed_options)[0] for layer in auxiliary]
    auxiliary_means = {key: auxiliary_weight * (layer_losses[0][key] + layer_losses[1][key]) / 2 for key in layer_losses[0]}
    combined = {task: final[task] + auxiliary_means[task] for task in LOSS_TASKS}
    expected_groups = torch.stack([sum(combined[task] for task in keys) / len(keys) for keys in weighter.groups.values()])
    torch.testing.assert_close(weighter.before, expected_groups.detach())
    task_weights = {task: diagnostics["weight"][name] / len(keys) for name, keys in weighter.groups.items() for task in keys}
    weighted_final = sum(task_weights[task] * final[task] for task in LOSS_TASKS) + final["Cardinality"]
    weighted_auxiliary = sum(task_weights[task] * auxiliary_means[task] for task in LOSS_TASKS) + auxiliary_means["Cardinality"]
    expected = weighted_final + weighted_auxiliary + grouping_weight * raw_grouping_loss
    torch.testing.assert_close(losses["HitGrouping"], grouping_weight * raw_grouping_loss)
    torch.testing.assert_close(losses["Cardinality"], final["Cardinality"].detach())
    torch.testing.assert_close(objective, expected)
    if auxiliary_weight:
        torch.testing.assert_close(losses["Auxiliary"], weighted_auxiliary.detach())
    else:
        assert "Auxiliary" not in losses
    grad_inputs = (*predictions.values(), *(tensor for layer in auxiliary for tensor in layer.values()))
    for actual, reference in zip(
        torch.autograd.grad(objective, grad_inputs, allow_unused=True, materialize_grads=True),
        torch.autograd.grad(expected, grad_inputs),
        strict=True,
    ):
        torch.testing.assert_close(actual, reference)


def test_predict_particles_restores_absolute_set_kinematics():
    model = MLPF(make_config(num_slots=3)).eval()
    X = torch.ones(1, 6, 15)
    with torch.no_grad():
        prediction = model.predict_particles(X, torch.ones(1, 6, dtype=torch.bool))

    assert prediction["pt"].shape == (1, 3)
    assert prediction["energy"].shape == (1, 3)
    assert torch.all(prediction["pt"] >= 0)
    assert torch.all(prediction["energy"] >= 0)


def test_set_presence_threshold_controls_inference_selection():
    model = MLPF(make_config(num_slots=2, presence_threshold=0.9)).eval()
    presence = torch.tensor([[[0.0, 2.0], [0.0, 4.0]]])
    pid = torch.full((1, 2, model.num_classes), -5.0)
    pid[0, 0, 2] = 5.0
    pid[0, 1, 3] = 5.0
    momentum = torch.zeros(1, 2, 5)
    momentum[..., 3] = 1.0
    model.forward = lambda _features, _mask, source_id=None: (presence, pid, momentum, torch.zeros_like(presence))

    prediction = model.predict_particles(torch.ones(1, 3, 15), torch.ones(1, 3, dtype=torch.bool))

    assert prediction["cls_id"].tolist() == [[0, 3]]
    assert prediction["pt"][0, 0] == 0
    assert prediction["pt"][0, 1] > 0


def test_set_model_10k_inputs_forward_backward():
    torch.manual_seed(7)
    config = make_config(num_slots=256)
    model = MLPF(config)
    X = torch.randn(1, 10_000, config.input_dim)
    X[..., 0] = 1
    X[..., 1] = X[..., 1].abs() + 0.1
    X[..., 5] = X[..., 5].abs() + 0.1
    target_tensor = make_target_tensor(num_targets=100)
    batch = PFBatch(X=X, ytarget_set=target_tensor)

    raw_predictions = model(batch.X, batch.mask)
    predictions = unpack_predictions(raw_predictions)
    targets = unpack_target(batch.ytarget_set, model)
    losses, _ = set_event_loss(targets, predictions, batch.target_mask, REGRESSION_WEIGHTS)
    loss = sum(losses.values())
    loss.backward()

    assert torch.isfinite(loss)
    assert model.set_decoder.queries.grad is not None
    assert torch.isfinite(model.set_decoder.queries.grad).all()


@pytest.mark.parametrize("grouping", [False, True])
def test_evaluate_reconstruction_diagnostics_respect_batch_limit(grouping):
    from mlpf.model.training import evaluate

    config = make_config(num_slots=4, query_init="input-conditioned", hit_grouping=grouping, hit_grouping_dim=8)
    config.validation_diagnostics_batches = 1
    config.make_plots = False
    model = MLPF(config)
    features = torch.zeros(1, 5, config.input_dim)
    features[..., 0] = torch.tensor([1, 1, 2, 2, 2])
    features[..., 1] = 1
    features[..., 4] = 1
    features[..., 5] = 1
    hit_targets = torch.zeros(1, 5, 14)
    hit_targets[0, :, 13] = torch.tensor([1, 1, 2, 2, 0])
    batch = PFBatch(X=features, ytarget=hit_targets, ytarget_set=make_target_tensor())
    metrics = evaluate("cpu", 1, model, [batch, batch], 1, config, device_type="cpu")
    assert metrics["metrics/particle/momentum/all/event/samples"] == 1
    assert metrics["metrics/particle/momentum/all/target_samples"] == 2
    if grouping:
        assert metrics["metrics/hit_grouping/tracker/hit_samples"] == 2
        assert metrics["metrics/hit_grouping/calorimeter/hit_samples"] == 3
    else:
        assert not any(key.startswith("metrics/hit_grouping/") for key in metrics)
    config.validation_diagnostics_batches = 0
    ordinary = evaluate("cpu", 1, model, [batch, batch], 1, config, device_type="cpu")
    assert not any("momentum/" in key or "hit_grouping/" in key for key in ordinary)
    assert all(metrics[key] == pytest.approx(value) for key, value in ordinary.items())


@pytest.mark.parametrize(
    "overrides",
    [
        {"hit_grouping_detector_balanced": True},
        {"hit_grouping_tracker_particle_balanced": True},
        {"tracker_overlap_loss_weight": 0.05},
        {"hit_grouping_tracker_particle_balanced": True, "tracker_overlap_loss_weight": 0.05},
        {"tracker_group_readout": True},
        {"tracker_group_readout": True, "tracker_fit_correction": True},
        {"event_consistency_loss_weight": 0.1},
    ],
)
def test_grouped_tracking_variants_forward_backward(overrides):
    from mlpf.model.training import model_step

    config = make_config(num_slots=4, query_init="input-conditioned", hit_grouping=True, **overrides)
    model = MLPF(config)
    features = torch.ones(1, 8, 15)
    features[0, :, 0] = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2])
    targets = make_target_tensor()
    hit_targets = torch.zeros(1, 8, 14)
    hit_targets[0, :, 13] = torch.tensor([1, 1, 1, 0, 2, 2, 2, 0])
    batch = PFBatch(X=features, ytarget=hit_targets, ytarget_set=targets)
    loss, values, _, _, _, _ = model_step(batch, model, None, REGRESSION_WEIGHTS)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.set_decoder.scale_head.weight.grad is not None
    if overrides.get("tracker_overlap_loss_weight"):
        assert values["TrackerOverlap"] > 0
        assert values["TrackerOverlapCount"] == 1
    if overrides.get("tracker_fit_correction"):
        assert model.set_decoder.tracker_pt_correction.weight.grad is not None
    if overrides.get("tracker_group_readout"):
        assert model.set_decoder.tracker_group_projection.weight.grad is not None
        from mlpf.model.training import evaluate

        config.validation_diagnostics_batches = 1
        config.make_plots = False
        metrics = evaluate("cpu", 1, model, [batch], 1, config, device_type="cpu")
        assert "metrics/set_slot/tracker_fit_fraction" in metrics
        assert "metrics/set_slot/tracker_fits_per_event" in metrics
    if overrides.get("event_consistency_loss_weight"):
        assert values["EventConsistency"] > 0


def test_tracker_readout_supplies_scale_prior_and_invalid_fit_falls_back(monkeypatch):
    import mlpf.model.set_decoder as decoder

    config = make_config(num_slots=4, query_init="input-conditioned", hit_grouping=True, tracker_group_readout=True)
    model = MLPF(config)
    torch.nn.init.zeros_(model.set_decoder.scale_head.weight)
    torch.nn.init.zeros_(model.set_decoder.scale_head.bias)

    def fit(features, groups, num_slots, magnetic_field):
        return torch.zeros(num_slots, 9), torch.full((num_slots,), 2.0), torch.tensor([True, False, True, False])

    monkeypatch.setattr(decoder, "tracker_group_geometry", fit)
    features = torch.ones(1, 8, 15)
    output = model(features, torch.ones(1, 8, dtype=torch.bool))
    assert output.predictions[2][0, :, 0].tolist() == [2.0, 0.0, 2.0, 0.0]
    assert output.tracker_group_fit_valid.tolist() == [[True, False, True, False]]


def test_group_readout_and_balancing_require_grouping():
    for kwargs in ({"tracker_group_readout": True}, {"hit_grouping_detector_balanced": True}):
        with pytest.raises(ValueError, match="require hit_grouping"):
            make_config(**kwargs)


def test_bounded_tracker_correction_preserves_fit_fallback_and_gradients():
    config = make_config(query_init="input-conditioned", hit_grouping=True, tracker_group_readout=True, tracker_fit_correction=True)
    decoder = MLPF(config).set_decoder
    slots = torch.randn(1, 3, decoder.output_norm.normalized_shape[0], requires_grad=True)
    references = torch.zeros(1, 3, 2)
    anchors = torch.zeros(1, 3, 2)
    mask = torch.zeros(1, 3, dtype=torch.bool)
    fits = (torch.tensor([[2.123456, 3.0, 4.0]]), torch.tensor([[True, False, True]]))
    with torch.no_grad():
        decoder.pid_head.weight.zero_()
        decoder.pid_head.bias.zero_()
        decoder.pid_head.bias[1] = 10
        decoder.scale_head.weight.zero_()
        decoder.scale_head.bias.fill_(0.7)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ordinary = decoder._predict(slots, references, anchors, mask)[2]
        fitted = decoder._predict(slots, references, anchors, mask, fits)[2]
    assert fitted.dtype == torch.float32
    torch.testing.assert_close(fitted[0, [0, 2], 0], fits[0][0, [0, 2]], rtol=0, atol=1e-7)
    torch.testing.assert_close(fitted[..., 4], ordinary[..., 4])
    torch.testing.assert_close(fitted[:, 1], ordinary[:, 1])
    fitted[..., 0].sum().backward()
    assert decoder.tracker_pt_correction.weight.grad is not None
    assert decoder.tracker_pt_correction.bias.grad.abs().sum() > 0
    assert decoder.scale_head.bias.grad[0] > 0  # invalid fit fallback learns
    assert torch.isfinite(slots.grad).all()
    with torch.no_grad():
        decoder.tracker_pt_correction.bias.fill_(100)
    upper = decoder._predict(slots, references, anchors, mask, fits)[2]
    torch.testing.assert_close(upper[0, [0, 2], 0] - fits[0][0, [0, 2]], torch.full((2,), config.model.set_decoder.tracker_fit_max_log_correction))
    with torch.no_grad():
        decoder.tracker_pt_correction.bias.fill_(-100)
    lower = decoder._predict(slots, references, anchors, mask, fits)[2]
    torch.testing.assert_close(lower[0, [0, 2], 0] - fits[0][0, [0, 2]], torch.full((2,), -config.model.set_decoder.tracker_fit_max_log_correction))
    for pid in (2, 3):
        with torch.no_grad():
            decoder.pid_head.bias.zero_()
            decoder.pid_head.bias[pid] = 10
        fallback = decoder._predict(slots, references, anchors, mask, fits)[2]
        expected = decoder._predict(slots, references, anchors, mask)[2]
        torch.testing.assert_close(fallback, expected)


def test_bounded_tracker_correction_is_wired_into_forward(monkeypatch):
    import mlpf.model.set_decoder as module

    config = make_config(num_slots=4, query_init="input-conditioned", hit_grouping=True, tracker_group_readout=True, tracker_fit_correction=True)
    model = MLPF(config)
    with torch.no_grad():
        model.set_decoder.pid_head.weight.zero_()
        model.set_decoder.pid_head.bias.zero_()
        model.set_decoder.pid_head.bias[1] = 10

    def fit(features, groups, num_slots, magnetic_field):
        return torch.zeros(num_slots, 9), torch.full((num_slots,), 2.123456), torch.ones(num_slots, dtype=torch.bool)

    monkeypatch.setattr(module, "tracker_group_geometry", fit)
    output = model(torch.ones(1, 8, 15), torch.ones(1, 8, dtype=torch.bool))
    torch.testing.assert_close(output.predictions[2][..., 0], torch.full((1, 4), 2.123456))
    output.predictions[2][..., 0].sum().backward()
    assert model.set_decoder.tracker_pt_correction.bias.grad.abs().sum() > 0


def test_bounded_tracker_correction_configuration():
    with pytest.raises(ValueError, match="requires tracker_group_readout"):
        make_config(tracker_fit_correction=True)
    with pytest.raises(ValueError):
        make_config(tracker_fit_max_log_correction=0)


@pytest.mark.parametrize("grouping", [False, True])
def test_particle_metrics_disabled_preserves_set_diagnostics(grouping, monkeypatch):
    from mlpf.model.training import evaluate

    config = make_config(num_slots=4, query_init="input-conditioned", hit_grouping=grouping, hit_grouping_dim=8)
    config.validation_diagnostics_batches = 1
    config.make_plots = False
    model = MLPF(config)
    features = torch.zeros(1, 5, config.input_dim)
    features[..., 0] = torch.tensor([1, 1, 2, 2, 2])
    features[..., 1] = 1
    features[..., 4] = 1
    features[..., 5] = 1
    hit_targets = torch.zeros(1, 5, 14)
    hit_targets[0, :, 13] = torch.tensor([1, 1, 2, 2, 0])
    batch = PFBatch(X=features, ytarget=hit_targets, ytarget_set=make_target_tensor())
    config.validation_particle_metrics = False

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Disabled particle matching was called")

    monkeypatch.setattr("mlpf.model.training.compute_validation_particle_metrics", fail_if_called)
    metrics = evaluate("cpu", 1, model, [batch], 1, config, device_type="cpu")
    assert not any(key.startswith("metrics/particle/") for key in metrics)
    assert any(key.startswith("metrics/set_slot/") for key in metrics)
    assert any(key.startswith("metrics/hit_grouping/") for key in metrics) == grouping


def test_particle_metric_subset_preserves_full_validation_losses(monkeypatch):
    import mlpf.model.training as training

    config = make_config(num_slots=4)
    config.make_plots = False
    config.validation_diagnostics_batches = 1
    model = MLPF(config)
    batches = []
    offset = 0
    for size in (1, 3, 4, 2):
        features = torch.ones(size, 5, config.input_dim)
        targets = make_target_tensor().repeat(size, 1, 1)
        targets[:, 0, 2] = torch.arange(offset + 1, offset + size + 1).float().log()
        batches.append(PFBatch(X=features, ytarget_set=targets))
        offset += size

    selected = []
    original = training.compute_validation_particle_metrics

    def record(targets, *args, **kwargs):
        selected.extend(targets["pt"][:, 0].round().long().tolist())
        return original(targets, *args, **kwargs)

    monkeypatch.setattr(training, "compute_validation_particle_metrics", record)
    reduction_keys = []
    original_finalize = training._finalize_diagnostics

    def record_keys(accum, world_size):
        reduction_keys.append(sorted(accum))
        return original_finalize(accum, world_size)

    monkeypatch.setattr(training, "_finalize_diagnostics", record_keys)
    config.validation_particle_metrics_max_events = 0
    full = training.evaluate("cpu", 1, model, batches, 1, config, device_type="cpu")
    assert selected == list(range(1, 11))
    assert full["metrics/particle/event_samples"] == 10

    selected.clear()
    config.validation_particle_metrics_max_events = 3
    limited = training.evaluate("cpu", 1, model, batches, 2, config, device_type="cpu")
    expected = training._particle_metric_event_indices(10, 3, config.seed)
    assert selected == [index + 1 for index in sorted(expected)]
    assert limited["metrics/particle/event_samples"] == 3
    assert limited["metrics/particle/momentum/all/event/samples"] == 0
    assert reduction_keys[0] == reduction_keys[1]
    for name, value in full.items():
        if not name.startswith("metrics/particle/"):
            assert limited[name] == pytest.approx(value)

    selected.clear()
    training.evaluate("cpu", 1, model, batches, 99, config, device_type="cpu")
    assert selected == [index + 1 for index in sorted(expected)]


def test_validation_particle_metrics_split_mixed_batches_by_sample(monkeypatch):
    from mlpf.model.training import evaluate

    config = make_config(num_slots=4)
    config.make_plots = False
    config.validation_diagnostics_batches = 1
    config.validation_particle_metrics_max_events = 0
    qq, ttbar, ww = ("cld_edm_qq_hits", "cld_edm_ttbar_hits", "cld_edm_ww_fullhad_hits")
    config.valid_dataset = {
        config.dataset.value: {
            "cld": PhysicalDataset(batch_size=3, samples={name: DatasetSample(version="1.0.0", splits=["1"]) for name in (qq, ttbar, ww)})
        }
    }
    model = MLPF(config)
    targets = make_target_tensor(batch_size=3)
    batch = PFBatch(X=torch.ones(3, 5, config.input_dim), ytarget_set=targets, sample_names=(qq, ttbar, qq))
    predictions = unpack_target(targets.clone(), None)
    predictions["pt"] = predictions["pt"].exp()
    predictions["energy"] = predictions["energy"].exp()
    predictions["cls_id"][1] = 0
    monkeypatch.setattr(model, "predict_particles", lambda *args, **kwargs: predictions)

    metrics = evaluate("cpu", 1, model, [batch], 1, config, device_type="cpu")

    def sample_metric(sample, metric):
        return metrics[f"metrics/sample/{sample}/particle/{metric}"]

    assert sample_metric(qq, "event_samples") == 2
    assert sample_metric(qq, "matching/f1") == 1
    assert sample_metric(qq, "event/met_abs_error") == 0
    assert sample_metric(qq, "momentum/all/event/samples") == 2
    assert sample_metric(ttbar, "event_samples") == 1
    assert sample_metric(ttbar, "matching/f1") == 0
    assert sample_metric(ttbar, "event/met_abs_error") == pytest.approx(19)
    assert sample_metric(ww, "event_samples") == 0
    assert f"metrics/sample/{ww}/particle/matching/f1" not in metrics
    assert metrics["metrics/particle/event_samples"] == 3
    assert metrics["metrics/particle/matching/f1"] == pytest.approx(0.8)
    assert metrics["metrics/particle/event/met_abs_error"] == pytest.approx(19 / 3)


@pytest.mark.parametrize("auxiliary_weight", [0.0, 0.25])
def test_famo_remeasures_same_stochastic_set_objective_after_optimizer_step(auxiliary_weight):
    from mlpf.model.training import UNIT_REGRESSION_WEIGHTS, train_step

    torch.manual_seed(187)
    config = make_attention_config()
    config.model.set_decoder.num_layers = 3
    config.model.set_decoder.dropout = 0.1
    config.model.set_decoder.auxiliary_loss_weight = auxiliary_weight
    config.model.set_decoder.cardinality_loss_weight = 0.05
    config.model.set_decoder.no_object_weight = 0.4
    config.model.set_decoder.momentum_loss = "huber"
    model = MLPF(config)
    model.task_loss_weighter = FAMOTaskLossWeights()
    x = torch.randn(1, 10, config.input_dim)
    x[..., 0] = torch.tensor([1, 2] * 5)
    x[..., 1] = x[..., 1].abs() + 0.1
    x[..., 5] = x[..., 5].abs() + 0.1
    batch = PFBatch(X=x, ytarget_set=make_target_tensor())
    opt = torch.optim.Adam(model.parameters(), lr=0.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    def update(step):
        return train_step("cpu", 1, model, opt, batch, None, step, UNIT_REGRESSION_WEIGHTS, device_type="cpu", scaler=scaler)

    losses, _, _ = update(1)
    assert ("Auxiliary" in losses) == (auxiliary_weight > 0)
    # A zero model update must show zero progress despite decoder dropout.
    torch.testing.assert_close(model.task_loss_weighter.logits, torch.zeros(4))
    opt.param_groups[0]["lr"] = 0.001
    update(2)
    assert model.task_loss_weighter.updates.item() == 2
    assert model.task_loss_weighter.logits.abs().max().item() > 0


def test_full_shared_validation_metrics_ignore_view_filtering_and_charge_remapping(monkeypatch):
    from mlpf.model.training import evaluate

    config = make_config(num_slots=4)
    config.make_plots = False
    sample = "cld_edm_ttbar_full"
    config.valid_dataset = {
        config.dataset.value: {"cld": PhysicalDataset(batch_size=1, samples={sample: DatasetSample(version="1.0.0", splits=["1"])})}
    }
    model = MLPF(config)
    full_log = make_target_tensor(num_targets=3)
    full_log[0, 0, 1] = 1
    full = full_log.clone()
    full[..., [2, 6]] = full[..., [2, 6]].exp()
    predictions = unpack_target(full[:, :2], None)
    monkeypatch.setattr(model, "predict_particles", lambda *args, **kwargs: predictions)

    filtered_view = full_log[:, :2].clone()
    filtered_view[0, 0, 0] = 2  # trackless charged target becomes a neutral hadron
    filtered_view[0, 0, 1] = 0
    metrics_by_view = []
    for view in (filtered_view, full_log):
        batch = PFBatch(X=torch.ones(1, 5, config.input_dim), ytarget_set=view, ytarget_particles=full, sample_names=(sample,))
        metrics_by_view.append(evaluate("cpu", 1, model, [batch], 1, config, device_type="cpu"))

    filtered, complete = metrics_by_view
    assert filtered["metrics/particle/matching/f1"] == pytest.approx(1.0)
    assert filtered["metrics/particle/matched/pid_accuracy"] == pytest.approx(0.5)
    assert complete["metrics/particle/matching/f1"] == pytest.approx(0.8)
    for metrics in metrics_by_view:
        for prefix in ("metrics/shared_truth/particle", f"metrics/shared_truth/sample/{sample}/particle"):
            assert metrics[f"{prefix}/event_samples"] == 1
            assert metrics[f"{prefix}/matching/f1"] == pytest.approx(0.8)
            assert metrics[f"{prefix}/matched/pid_accuracy"] == pytest.approx(1.0)
            assert metrics[f"{prefix}/event/scalar_pt_response_mean"] == pytest.approx(11.5 / 31.5)


def random_set_batch(seed, num_events=6, num_slots=12, num_targets=9, layers=3):
    """Random targets with a varying number of valid rows, an empty event and several decoder layers."""
    generator = torch.Generator().manual_seed(seed)
    counts = torch.randint(0, num_targets + 1, (num_events,), generator=generator)
    counts[0] = 0
    mask = torch.arange(num_targets) < counts[:, None]
    targets = {"cls_id": torch.randint(0, 6, (num_events, num_targets), generator=generator) * mask}
    for key in ("pt", "eta", "sin_phi", "cos_phi", "energy"):
        targets[key] = torch.randn(num_events, num_targets, generator=generator)

    def layer():
        values = {"cls_binary": torch.randn(num_events, num_slots, 2, generator=generator)}
        values["cls_id_onehot"] = torch.randn(num_events, num_slots, 6, generator=generator)
        for key in ("pt", "eta", "sin_phi", "cos_phi", "energy"):
            values[key] = torch.randn(num_events, num_slots, generator=generator)
        return {key: value.requires_grad_(True) for key, value in values.items()}

    return targets, [layer() for _ in range(layers)], mask


@pytest.mark.parametrize("seed", range(5))
def test_batched_hungarian_match_equals_per_event_assignment(seed):
    from scipy.optimize import linear_sum_assignment

    targets, (predictions, *_), mask = random_set_batch(seed)
    weights = SetMatcherWeights(geometry=2.0)
    matches = hungarian_match(targets, predictions, mask, weights)
    batch_index, slot_index, target_index = _flat_matches(matches, mask.device)

    assert len(matches) == mask.shape[0]
    for event_idx, (slots, target_indices) in enumerate(matches):
        valid = mask[event_idx]
        event_targets = {key: value[event_idx][valid] for key, value in targets.items()}
        event_predictions = {key: value[event_idx] for key, value in predictions.items()}
        cost = _pairwise_matching_cost(event_targets, event_predictions, weights)
        expected_slots, expected_targets = linear_sum_assignment(cost.numpy()) if valid.any() else ([], [])
        assert slots.tolist() == list(expected_slots)
        assert target_indices.tolist() == list(expected_targets)
        # The flat indices address the same pairs in the padded tensors.
        selected = batch_index == event_idx
        assert slot_index[selected].tolist() == list(expected_slots)
        assert target_index[selected].tolist() == list(expected_targets)


@pytest.mark.parametrize("seed", range(5))
def test_set_loss_equals_per_event_gather(seed):
    targets, layers, mask = random_set_batch(seed)
    matches = hungarian_match(targets, layers[0], mask)
    for predictions in layers:
        losses, _ = set_event_loss(targets, predictions, mask, REGRESSION_WEIGHTS, matches=matches, cardinality_loss_weight=0.05)

        # Reference: gather each event's matched slots and its valid targets one event at a time.
        slots = torch.cat([event_slots for event_slots, _ in matches])
        events = torch.cat([torch.full_like(event_slots, event_idx) for event_idx, (event_slots, _) in enumerate(matches)])
        matched_pt = torch.cat([targets["pt"][event_idx][mask[event_idx]][indices] for event_idx, (_, indices) in enumerate(matches)])
        expected_pt = ((predictions["pt"][events, slots] - matched_pt).square() * matched_pt.exp().sqrt()).sum() / len(slots)
        torch.testing.assert_close(losses["Regression_pt"], expected_pt, rtol=0, atol=0)


def test_hungarian_match_rejects_padding_before_valid_targets():
    targets, (predictions, *_), _ = random_set_batch(0)
    mask = torch.zeros(6, 9, dtype=torch.bool)
    mask[2, [0, 2]] = True

    with pytest.raises(ValueError, match="Event 2 has padded target rows before valid ones"):
        hungarian_match(targets, predictions, mask)


def test_hungarian_match_rejects_nonfinite_cost():
    targets, (predictions, *_), mask = random_set_batch(0)
    event_idx = int(mask.sum(dim=1).argmax())
    predictions = {key: value.clone() for key, value in predictions.items()}
    predictions["eta"][event_idx, 3] = float("nan")

    with pytest.raises(ValueError, match=f"Non-finite Hungarian matching cost in event {event_idx}: .* first at slot 3"):
        hungarian_match(targets, predictions, mask)


def _decoder_batch(num_events=5, num_elements=40, width=16, seed=0):
    """Padded events of different lengths, including an empty one; more tracker cells than tracker slots."""
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, num_elements + 1, (num_events,), generator=generator)
    lengths[0], lengths[1] = num_elements, 0
    mask = torch.arange(num_elements) < lengths[:, None]
    features = torch.randn(num_events, num_elements, 15, generator=generator)
    features[..., 0] = torch.randint(1, 3, mask.shape, generator=generator)
    features[..., 6:9] *= 300
    memory = torch.randn(num_events, num_elements, width, generator=generator)
    return memory * mask[..., None], mask, features * mask[..., None]


@pytest.mark.parametrize("proposal_mode", ["topk", "grid-diverse"])
@pytest.mark.parametrize("num_slots", [8, 24, 64])
def test_batched_query_selection_matches_per_event_reference(proposal_mode, num_slots):
    _, mask, features = _decoder_batch()
    decoder = ParticleSetDecoder(
        16, 6, SetDecoderConfig(num_slots=num_slots, num_layers=1, num_heads=2, query_init="input-conditioned", proposal_mode=proposal_mode)
    )
    element_type = features[..., 0]
    score = torch.log1p(features[..., 1].abs()) + torch.log1p(features[..., 5].abs())
    candidates, candidate_scores = mask, score
    if proposal_mode == "grid-diverse":
        _, candidate_scores, candidates = decoder._batched_grid_summary(features, mask, decoder.proposal_grid_size)
    indices, filled = decoder._select_proposals(element_type, mask, candidates, candidate_scores, score)

    for event in range(len(mask)):
        if proposal_mode == "grid-diverse":
            _, ranks, representatives = decoder._angular_grid_summary(features[event], mask[event], decoder.proposal_grid_size)
            assert torch.equal(candidates[event], representatives)
            torch.testing.assert_close(candidate_scores[event], ranks)

        chosen = []

        def take(allowed, ranks, count):
            ranked = sorted((i for i in torch.nonzero(allowed).flatten().tolist() if i not in chosen), key=lambda i: -ranks[i].item())
            chosen.extend(ranked[:count])

        take(candidates[event] & (element_type[event] == 1), candidate_scores[event], round(num_slots * decoder.tracker_query_fraction))
        take(candidates[event] & (element_type[event] == 2), candidate_scores[event], num_slots - len(chosen))
        take(candidates[event], candidate_scores[event], num_slots - len(chosen))
        take(mask[event], score[event], num_slots - len(chosen))
        assert indices[event, filled[event]].tolist() == chosen


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"hit_grouping_sparse": True, "hit_grouping_topk": 3},
        {"tracker_momentum_readout": True},
        {"hit_grouping_sparse": True, "tracker_momentum_readout": True},
        {"tracker_group_readout": True},
    ],
)
def test_batched_set_decoder_equals_one_event_at_a_time(overrides):
    torch.manual_seed(3)
    memory, mask, features = _decoder_batch()
    config = SetDecoderConfig(
        num_slots=24,
        num_layers=1,
        num_heads=2,
        query_init="input-conditioned",
        proposal_mode="grid-diverse",
        use_aggregate_anchors=True,
        hit_grouping=True,
        hit_grouping_chunk_size=7,
        **overrides,
    )
    decoder = ParticleSetDecoder(16, 6, config)
    for parameter in decoder.parameters():  # Also exercise the zero-initialized projections.
        torch.nn.init.normal_(parameter, std=0.2)

    def run(events):
        decoder.zero_grad()
        inputs = memory[events].clone().requires_grad_()
        outputs = torch.cat([output.flatten(1) for output in decoder(inputs, mask[events], features[events])], dim=1)
        outputs.square().sum().backward()
        gradients = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in decoder.parameters()]
        return outputs.detach(), inputs.grad, gradients

    batched = run(slice(None))
    single = [run(slice(event, event + 1)) for event in range(len(mask))]
    torch.testing.assert_close(batched[0], torch.cat([outputs for outputs, _, _ in single]), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(batched[1], torch.cat([gradient for _, gradient, _ in single]), rtol=1e-3, atol=1e-3)
    for index, gradient in enumerate(batched[2]):
        torch.testing.assert_close(gradient, sum(gradients[index] for _, _, gradients in single), rtol=1e-3, atol=1e-2)
