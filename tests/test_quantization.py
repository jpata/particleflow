import pytest
import torch

from mlpf.conf import MLPFConfig
from mlpf.model.losses import event_loss, REGRESSION_FEATURES
from mlpf.model.mlpf import MLPF, _decode_log_ratio, _massless_log_energy
from mlpf.model.quantization import Int8Linear, int8_linear
from mlpf.model.set_losses import set_event_loss
from mlpf.model.utils import unpack_predictions, unpack_target
from tests.test_set_prediction import make_config, make_target_tensor
from mlpf.model.PFDataset import PFBatch


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")),
]


@pytest.mark.parametrize("device", DEVICES)
def test_int8_projection_matches_fake_quant_and_isolates_outlier_tokens(device, monkeypatch):
    # Odd dimensions and a one-channel head exercise kernel alignment, zero
    # activations, and preservation of narrow regression output.
    x = torch.linspace(-1, 1, 17, device=device).requires_grad_()
    weight = torch.cos(torch.arange(17, device=device))[None].requires_grad_()
    bias = torch.tensor([0.3], device=device)
    batch = torch.stack([x, x * 1e5, x * 0])
    simulated = int8_linear(batch, weight, bias, training=True)
    kernel = torch._int_mm
    calls = []

    def observe(left, right):
        assert left.dtype == right.dtype == torch.int8
        calls.append(left.shape)
        return kernel(left, right)

    monkeypatch.setattr(torch, "_int_mm", observe)
    with torch.inference_mode():
        actual = int8_linear(batch, weight, bias, training=False)
        alone = int8_linear(x[None], weight, bias, training=False)
    assert len(calls) == 2
    torch.testing.assert_close(actual, simulated, atol=1e-6, rtol=2e-6)
    torch.testing.assert_close(actual[:1], alone, rtol=0, atol=0)
    torch.testing.assert_close(actual[-1], bias)
    simulated.square().mean().backward()
    assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad)
    assert torch.isfinite(weight.grad).all() and torch.count_nonzero(weight.grad)


def _config(mode):
    if mode != "elementwise":
        config = make_config(
            num_slots=6,
            query_init="input-conditioned" if mode.startswith("anchored_set") else "learned",
            attention_mode="global-sdpa" if mode == "anchored_set_sdpa" else "global-flash",
        )
        # Exercise the backbone as well as both decoder heads.
        config.model.backbone.num_convs = 1
        config.model.heptv2.embedding_dim = config.model.heptv2.width = 32
        config.model.heptv2.block_size = 16
        return config
    return MLPFConfig.model_validate(
        {
            "dataset": "cld",
            "data_dir": "/tmp",
            "conv_type": "attention",
            "model": {
                "type": "attention",
                "attention": {"attention_type": "math", "num_convs": 1, "num_heads": 2, "head_dim": 16},
            },
        }
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["elementwise", "learned_set", "anchored_set", "anchored_set_sdpa"])
def test_full_model_qat_and_integer_inference(device, mode):
    torch.manual_seed(29)
    config = _config(mode)
    float_model = MLPF(config)
    config = config.model_copy(deep=True)
    config.model.quantization = "int8"
    model = MLPF(config).to(device)
    model.load_state_dict(float_model.state_dict(), strict=True)
    assert set(model.state_dict()) == set(float_model.state_dict())
    quantized = {name: layer for name, layer in model.named_modules() if isinstance(layer, Int8Linear)}
    assert quantized["nn0.0"].weight_only
    is_set = mode != "elementwise"
    head_names = (
        [
            "set_decoder.presence_head",
            "set_decoder.pid_head",
            "set_decoder.scale_head" if mode.startswith("anchored_set") else "set_decoder.momentum_head",
        ]
        if is_set
        else ["nn_binary_particle", "nn_pid", *(f"nn_{feature}" for feature in REGRESSION_FEATURES)]
    )
    if mode.startswith("anchored_set"):
        head_names.append("set_decoder.reference_delta_heads")
    for head in head_names:
        assert any(name == head or name.startswith(head + ".") for name in quantized)
    if not is_set:
        # Keep the one-sided energy correction in its differentiable region.
        with torch.no_grad():
            for ffn in model.nn_energy.nn:
                ffn[-1].bias.fill_(2.0)

    x = torch.randn(2, 16, config.input_dim, device=device) * 0.3
    x[..., 0] = torch.arange(16, device=device) % 2 + 1
    x[..., 1] = torch.logspace(-3, 3, 16, device=device)
    x[..., 5] = x[..., 1] * 1.5
    x[..., 3], x[..., 4] = x[..., 2].sin(), x[..., 2].cos()
    x[1, 9:] = 0
    y = torch.zeros(2, 16, 14, device=device)
    y[:, :4] = make_target_tensor(batch_size=2, num_targets=4).to(device)
    batch = PFBatch(X=x, ytarget=y, ytarget_set=y[:, :4] if is_set else None)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    weights = dict.fromkeys(REGRESSION_FEATURES, 1.0)
    target = unpack_target(batch.ytarget_set if is_set else batch.ytarget, model)
    for _ in range(3):
        opt.zero_grad()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            outputs = model(x, batch.mask)
            assert outputs[2].dtype == torch.float32
            predictions = unpack_predictions(outputs)
            if is_set:
                losses, _ = set_event_loss(target, predictions, batch.target_mask, weights)
            else:
                losses = event_loss(target, predictions, batch, weights)
        assert all(losses[f"Regression_{feature}"].isfinite().all() for feature in REGRESSION_FEATURES)
        loss = sum(losses.values())
        assert loss.isfinite()
        loss.backward()
        assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
        for head in head_names:
            assert any(
                layer.weight.grad is not None and torch.count_nonzero(layer.weight.grad)
                for name, layer in quantized.items()
                if name == head or name.startswith(head + ".")
            ), head
        opt.step()

    restored = MLPF(config).to(device).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        simulated = restored(x, batch.mask)
        with torch.inference_mode():
            actual = restored(x, batch.mask)
            decoded = restored.predict_particles(x, batch.mask)
    for got, expected in zip(actual, simulated, strict=True):
        assert got.isfinite().all()
        torch.testing.assert_close(got, expected, atol=0.02, rtol=0.01)
    assert all(decoded[field].isfinite().all() for field in REGRESSION_FEATURES)
    assert (decoded["pt"] >= 0).all() and (decoded["energy"] >= 0).all()
    if not is_set:
        assert all(torch.count_nonzero(decoded[field][~batch.mask.bool()]) == 0 for field in (*REGRESSION_FEATURES, "cls_id"))
        raw = actual[2][batch.mask.bool()].double()
        massless_log_energy = raw[:, 0] + x[..., 1][batch.mask.bool()].double().log() + raw[:, 1].cosh().log()
        predicted_log_energy = raw[:, 4] + x[..., 5][batch.mask.bool()].double().log()
        assert (predicted_log_energy >= massless_log_energy - 1e-5).all()
    else:
        torch.testing.assert_close(actual[2][..., 2:4].norm(dim=-1), torch.ones_like(actual[2][..., 0]), atol=1e-5, rtol=0)


def test_log_space_energy_floor_and_decoding_avoid_overflow():
    # Both original intermediate expressions would overflow float32 here,
    # even though the decoded pT and the massless log-energy ratio fit.
    log_pt = torch.tensor([100.0, -100.0, 100.0], requires_grad=True)
    eta = torch.tensor([-100.0, 0.0, 1.0], requires_grad=True)
    pt = torch.tensor([1e-30, 1e30, 0.0])
    energy = torch.tensor([1e30, 1e-30, 0.0])
    value = _massless_log_energy(log_pt, eta, pt, energy, None)
    reference = log_pt[:2].double() + pt[:2].double().log() + eta[:2].double().cosh().log() - energy[:2].double().log()
    torch.testing.assert_close(value[:2], reference.float())
    assert value[2] == 0 and not value.requires_grad
    decoded_pt = _decode_log_ratio(log_pt, pt)
    torch.testing.assert_close(decoded_pt, (log_pt.double().exp() * pt).float())
    assert torch.isfinite(_decode_log_ratio(torch.tensor([500.0]), torch.ones(1))).all()
