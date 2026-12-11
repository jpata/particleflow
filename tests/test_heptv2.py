import pytest
import torch
import math
from mlpf.model.heptv2 import (
    HEPTv2Layer,
    Qwen3RMSNorm,
    Qwen3MLP,
    qkv_res,
)


def test_qwen3_rms_norm():
    norm = Qwen3RMSNorm(16)
    x = torch.randn(2, 4, 16)
    out = norm(x)
    assert out.shape == x.shape
    # Check that variance is indeed normalized
    var = out.pow(2).mean(-1)
    # Since weight is 1.0, mean variance should be close to 1.0
    assert torch.allclose(var, torch.ones_like(var), atol=1e-3)


def test_qwen3_mlp():
    mlp = Qwen3MLP(hidden_size=16, intermediate_size=32)
    x = torch.randn(4, 16)
    out = mlp(x)
    assert out.shape == (4, 16)


def test_qkv_res_fallback_vs_compiled():
    # Test that standard scaled dot product attention fallback is correct
    c, h, nbuckets, bucketsz, d = 2, 2, 4, 8, 16
    s_query = torch.randn(c, h, nbuckets, bucketsz, d)
    s_key = torch.randn(c, h, nbuckets, bucketsz, d)
    s_value = torch.randn(c, h, nbuckets, bucketsz, d)

    # Compute using the fallback calculation inside qkv_res manually/directly:
    scores = torch.matmul(s_query, s_key.transpose(-1, -2)) / math.sqrt(d)
    lse_expected = torch.logsumexp(scores, dim=-1, keepdim=True)
    probs = torch.softmax(scores, dim=-1)
    out_expected = torch.matmul(probs, s_value)

    # Run qkv_res with flex_attention set to None to force fallback
    import mlpf.model.heptv2 as heptv2

    original_flex = heptv2.flex_attention
    try:
        heptv2.flex_attention = None
        lse_actual, out_actual = qkv_res(s_query, s_key, s_value)

        assert torch.allclose(lse_actual, lse_expected, atol=1e-5)
        assert torch.allclose(out_actual, out_expected, atol=1e-5)
    finally:
        heptv2.flex_attention = original_flex


def test_heptv2_layer_forward():
    layer = HEPTv2Layer(
        embedding_dim=32, num_heads=4, width=64, dropout=0.0, block_size=8, n_hashes=2, num_regions=10, num_w_per_dist=4, pe_type="learned"
    )

    B, S, D = 2, 16, 32
    x = torch.randn(B, S, D)
    mask = torch.ones(B, S, dtype=torch.bool)
    # Mask out the last elements in the second event
    mask[1, 12:] = False

    # X_features needs to contain: elem_type, pt, eta, sin_phi, cos_phi, energy, ...
    # eta is at index 2, sin_phi at 3, cos_phi at 4.
    X_features = torch.randn(B, S, 6)
    # Set coordinates
    X_features[..., 2] = torch.linspace(-3.0, 3.0, S).unsqueeze(0).repeat(B, 1)  # eta
    phi = torch.linspace(-math.pi, math.pi, S).unsqueeze(0).repeat(B, 1)
    X_features[..., 3] = torch.sin(phi)
    X_features[..., 4] = torch.cos(phi)

    out = layer(x, mask, X_features)

    assert out.shape == (B, S, D)
    # Check that masked out elements remain zero
    assert torch.allclose(out[1, 12:], torch.zeros_like(out[1, 12:]))


@pytest.mark.parametrize("implementation", ["packed", "dense", "float_hash", "standalone"])
def test_heptv2_event_outputs_and_gradients_do_not_depend_on_peer_length(implementation):
    from mlpf.model.heptv2 import heptv2_padding_layout
    from mlpf.standalone.train import HEPTv2Layer as StandaloneLayer

    torch.manual_seed(12345)
    block_size, dim, length, width, long_width = 8, 32, 13, 16, 32
    layer_class = StandaloneLayer if implementation == "standalone" else HEPTv2Layer
    layer = layer_class(
        embedding_dim=dim,
        num_heads=2,
        width=dim,
        dropout=0.0,
        n_hashes=3,
        block_size=block_size,
        **({} if implementation == "standalone" else {"deterministic_hashing": implementation != "float_hash"}),
    )
    event_x = torch.randn(width, dim)
    event_features = torch.randn(width, 6)
    weights = torch.randn(length, dim)
    params = tuple(p for p in layer.parameters() if p.requires_grad)

    def run(input_width, pair=False):
        x = torch.zeros(2 if pair else 1, input_width, dim)
        features = torch.randn(*x.shape[:2], 6)
        mask = torch.zeros(x.shape[:2], dtype=torch.bool)
        x[0, :width], features[0, :width], mask[0, :length] = event_x, event_features, True
        # Extra masked lanes must not enlarge the event's hash span.
        features[0, width:, 2] = 100.0
        if pair:
            x[1] = torch.randn_like(x[1])
            mask[1, :-3] = True
        kwargs = {"padding_layout": heptv2_padding_layout(mask, block_size)} if implementation == "packed" else {}
        prediction = layer(x, mask, features, **kwargs)[0, :length]
        return prediction, torch.autograd.grad((prediction * weights).sum(), params)

    expected, expected_grads = run(width)
    for prediction, grads in (run(long_width), run(long_width, pair=True)):
        torch.testing.assert_close(prediction, expected, rtol=2e-5, atol=2e-6)
        for actual, target in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(actual, target, rtol=2e-4, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for fused HEPTv2")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_bucket_attention_outputs_and_hash_weight_gradients(dtype):
    # Both outputs enter HEPTv2's loss: LSE controls mixing across hashes.
    torch.manual_seed(42)
    tensors = [torch.randn(2, 2, 3, 128, 16, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3)]
    q, k, v = tensors
    scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(16)
    expected_lse = scores.logsumexp(-1, keepdim=True)
    expected_out = scores.softmax(-1) @ v.float()
    lse, out = qkv_res(q, k, v)
    tolerance = 0.03 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(out.float(), expected_out, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(lse, expected_lse, atol=tolerance, rtol=tolerance)
    actual_loss = (out.float() * lse.softmax(0)).square().sum()
    expected_loss = (expected_out * expected_lse.softmax(0)).square().sum()
    actual_grads = torch.autograd.grad(actual_loss, tensors)
    expected_grads = torch.autograd.grad(expected_loss, tensors)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual.float(), expected.float(), atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for fused HEPTv2")
def test_gpu_never_falls_back_to_dense_attention(monkeypatch):
    import mlpf.model.heptv2 as heptv2

    tensors = [torch.randn(1, 2, 2, 8, 8, device="cuda") for _ in range(3)]
    monkeypatch.setattr(heptv2, "flex_attention", None)
    with pytest.raises(RuntimeError, match="dense fallback is disabled"):
        qkv_res(*tensors)

    def failing_kernel(*args, **kwargs):
        raise ValueError("kernel failure")

    monkeypatch.setattr(heptv2, "flex_attention", failing_kernel)
    with pytest.raises(RuntimeError, match="dense GPU fallback is disabled") as error:
        qkv_res(*tensors)
    assert isinstance(error.value.__cause__, ValueError)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"))])
def test_packed_padding_preserves_partial_buckets_and_gradients(device):
    from mlpf.model.heptv2 import fixed_point_coordinates, heptv2_padding_layout

    torch.manual_seed(12)
    block_size = 8
    layer = HEPTv2Layer(embedding_dim=32, num_heads=2, dropout=0.0, block_size=block_size, n_hashes=3).to(device)
    inputs = torch.randn(3, 24, 32, device=device, requires_grad=True)
    features = torch.randn(3, 24, 6, device=device)
    features[:, 3:6, 2:5] = features[:, :1, 2:5]
    # Interior padding, ties, nonzero padding coordinates and an empty event.
    mask = torch.arange(24, device=device) < torch.tensor([19, 10, 0], device=device)[:, None]
    mask[0, 2] = False
    mask[1, 5] = False
    layout = heptv2_padding_layout(mask, block_size)
    assert len(layout.occupied_slots) == 5 * block_size
    assert heptv2_padding_layout(torch.zeros_like(mask), block_size) is None
    assert heptv2_padding_layout(torch.ones_like(mask), block_size) is None

    params = tuple(p for p in layer.parameters() if p.requires_grad)
    weights = torch.randn_like(inputs)
    dense = layer(inputs, mask, features)
    dense_grad = torch.autograd.grad((dense * weights).sum(), (inputs, *params))
    packed = layer(inputs, mask, features, fixed_coords=fixed_point_coordinates(features), padding_layout=layout)
    packed_grad = torch.autograd.grad((packed * weights).sum(), (inputs, *params))
    torch.testing.assert_close(packed, dense, rtol=2e-5, atol=2e-6)
    for actual, expected in zip(packed_grad, dense_grad, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA BF16 GPU required",
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_indexed_bucket_attention_and_lse_backward(deterministic):
    pytest.importorskip("triton")
    from mlpf.model.heptv2 import sort_qkv_to_buckets, unsort_from_buckets
    from mlpf.model.heptv2_indexed import indexed_bucket_attention

    torch.manual_seed(3)
    hashes, heads, tokens, dim, block_size = 3, 2, 384, 16, 128
    positions = torch.rand(hashes, heads, tokens, device="cuda").argsort(dim=-1)
    inverse = positions.argsort(dim=-1)
    tensors = [torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    gathered = sort_qkv_to_buckets(*(tensor.float().transpose(0, 1) for tensor in tensors), positions, block_size)
    query, key, value = gathered
    scores = query @ key.transpose(-1, -2) / math.sqrt(dim)
    reference = unsort_from_buckets(scores.logsumexp(-1, keepdim=True), inverse), unsort_from_buckets(scores.softmax(-1) @ value, inverse)

    old_determinism = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        actual = indexed_bucket_attention(*tensors, positions, block_size)
        torch.testing.assert_close(actual[0], reference[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual[1].float(), reference[1], atol=3e-3, rtol=8e-3)
        lse_weight = torch.randn_like(reference[0]) * 3
        out_weight = torch.randn_like(reference[1])
        for lse_only in (True, False):

            def objective(result):
                lse, out = result
                loss = (lse * lse_weight).sum()
                if not lse_only:
                    loss = loss + (out.float() * out_weight).sum()
                return loss

            expected_grads = torch.autograd.grad(objective(reference), tensors, retain_graph=True, allow_unused=True)
            actual_grads = torch.autograd.grad(objective(actual), tensors, retain_graph=True, allow_unused=True)
            for gradient, expected in zip(actual_grads, expected_grads, strict=True):
                if gradient is None:
                    assert expected is None or not torch.count_nonzero(expected)
                else:
                    torch.testing.assert_close(gradient.float(), expected.float(), atol=2e-2, rtol=1e-2)
                    relative_error = (gradient.float() - expected.float()).norm() / expected.float().norm()
                    assert relative_error.item() < 0.01
            if deterministic:
                replay = indexed_bucket_attention(*tensors, positions, block_size)
                replay_grads = torch.autograd.grad(objective(replay), tensors, allow_unused=True)
                for gradient, repeated in zip(actual_grads, replay_grads, strict=True):
                    if gradient is None:
                        assert repeated is None
                    else:
                        torch.testing.assert_close(gradient, repeated, atol=0, rtol=0)
    finally:
        torch.use_deterministic_algorithms(old_determinism, warn_only=old_warn_only)
