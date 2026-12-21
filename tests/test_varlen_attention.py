"""Packed attention backend selection (model.attention_backend) for the attention backbone and the set decoder."""

import math

import pytest
import torch
import torch.nn.functional as F

import mlpf.model.mlpf as mlpf_module
import mlpf.model.varlen_attention as varlen_attention
from mlpf.conf import AttentionType, MLPFConfig

CUDA = torch.device("cuda")
CPU = torch.device("cpu")


def fake_kernel(*args, **kwargs):
    return args[0]


@pytest.fixture
def both_installed(monkeypatch):
    monkeypatch.setattr(varlen_attention, "torch_varlen_attn", fake_kernel)
    monkeypatch.setattr(varlen_attention, "flash_attn_varlen_func", fake_kernel)
    monkeypatch.setattr(torch.version, "hip", None)


def reference_varlen(q, k, v, cu_q, cu_k, max_q, max_k, **_kwargs):
    """Per-sequence SDPA over packed [tokens, heads, head_dim] q/k/v."""
    out = torch.empty_like(q)
    for i in range(len(cu_q) - 1):
        qs, qe, ks, ke = int(cu_q[i]), int(cu_q[i + 1]), int(cu_k[i]), int(cu_k[i + 1])
        out[qs:qe] = F.scaled_dot_product_attention(
            q[None, qs:qe].transpose(1, 2), k[None, ks:ke].transpose(1, 2), v[None, ks:ke].transpose(1, 2)
        ).transpose(1, 2)[0]
    return out


# ---------------------------------------------------------------- selection rules
@pytest.mark.parametrize(
    "device,dropout,expected",
    [(CUDA, 0.0, "torch"), (CUDA, 0.1, "flash_attn"), (CPU, 0.0, None), (CPU, 0.1, None)],
)
def test_auto_on_nvidia(both_installed, device, dropout, expected):
    assert varlen_attention.select_backend("auto", device, dropout) == expected


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_auto_on_rocm_uses_flash_attn(both_installed, monkeypatch, dropout):
    monkeypatch.setattr(torch.version, "hip", "test-rocm")
    assert varlen_attention.select_backend("auto", CUDA, dropout) == "flash_attn"


def test_auto_without_flash_attn_has_no_packed_kernel_for_dropout_or_rocm(both_installed, monkeypatch):
    monkeypatch.setattr(varlen_attention, "flash_attn_varlen_func", None)
    assert varlen_attention.select_backend("auto", CUDA, 0.0) == "torch"
    assert varlen_attention.select_backend("auto", CUDA, 0.1) is None
    monkeypatch.setattr(torch.version, "hip", "test-rocm")
    assert varlen_attention.select_backend("auto", CUDA, 0.0) is None


def test_auto_without_torch_varlen_uses_flash_attn(both_installed, monkeypatch):
    monkeypatch.setattr(varlen_attention, "torch_varlen_attn", None)
    assert varlen_attention.select_backend("auto", CUDA, 0.0) == "flash_attn"


def test_explicit_backends(both_installed, monkeypatch):
    assert varlen_attention.select_backend("torch", CUDA, 0.0) == "torch"
    assert varlen_attention.select_backend("flash_attn", CUDA, 0.0) == "flash_attn"
    assert varlen_attention.select_backend("flash_attn", CUDA, 0.1) == "flash_attn"
    with pytest.raises(RuntimeError, match="without attention dropout"):
        varlen_attention.select_backend("torch", CUDA, 0.1)
    monkeypatch.setattr(torch.version, "hip", "test-rocm")
    with pytest.raises(RuntimeError, match="ROCm=True"):
        varlen_attention.select_backend("torch", CUDA, 0.0)
    assert varlen_attention.select_backend("flash_attn", CUDA, 0.0) == "flash_attn"


def test_check_backend_rejects_missing_packages_and_unknown_names(monkeypatch):
    monkeypatch.setattr(varlen_attention, "torch_varlen_attn", None)
    monkeypatch.setattr(varlen_attention, "flash_attn_varlen_func", None)
    varlen_attention.check_backend("auto")
    with pytest.raises(ImportError, match="torch.nn.attention.varlen"):
        varlen_attention.check_backend("torch")
    with pytest.raises(ImportError, match="flash-attn"):
        varlen_attention.check_backend("flash_attn")
    with pytest.raises(ValueError, match="must be one of"):
        varlen_attention.check_backend("sdpa")


def test_selection_is_logged_once_per_choice(both_installed, monkeypatch):
    monkeypatch.setattr(varlen_attention, "_LOGGED", set())
    messages = []
    monkeypatch.setattr(varlen_attention._logger, "info", messages.append)
    for _ in range(3):
        varlen_attention.select_backend("auto", CUDA, 0.0)
    varlen_attention.select_backend("auto", CUDA, 0.1)
    assert messages == [
        "packed attention backend: torch (attention_backend=auto)",
        "packed attention backend: flash_attn (attention_backend=auto)",
    ]


def test_varlen_attention_passes_scale_and_dropout(monkeypatch):
    calls = []
    monkeypatch.setattr(varlen_attention, "torch_varlen_attn", lambda *args, **kwargs: calls.append(("torch", kwargs)) or args[0])
    monkeypatch.setattr(varlen_attention, "flash_attn_varlen_func", lambda *args, **kwargs: calls.append(("flash_attn", kwargs)) or args[0])
    monkeypatch.setattr(torch.version, "hip", None)
    args = (torch.zeros(3, 2, 8),) * 3 + (torch.tensor([0, 3], dtype=torch.int32),) * 2 + (3, 3)
    varlen_attention.varlen_attention("torch", *args)
    varlen_attention.varlen_attention("torch", *args, scale=0.25)
    varlen_attention.varlen_attention("flash_attn", *args, dropout_p=0.1)
    varlen_attention.varlen_attention("flash_attn", *args, scale=0.25)
    assert calls == [
        ("torch", {}),
        ("torch", {"scale": 0.25}),
        ("flash_attn", {"dropout_p": 0.1, "causal": False}),
        ("flash_attn", {"dropout_p": 0.0, "softmax_scale": 0.25, "causal": False}),
    ]


# ---------------------------------------------------------------- backbone
def make_layer(attention_backend):
    torch.manual_seed(0)
    return mlpf_module.PreLnSelfAttentionLayer(
        embedding_dim=32,
        num_heads=4,
        width=32,
        dropout_mha=0.0,
        dropout_ff=0.0,
        attention_type=AttentionType.FLASH,
        attention_backend=attention_backend,
    )


def make_packed(seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(3, 10, 32, generator=g)
    mask = torch.rand(3, 10, generator=g) > 0.3
    mask[:, 0] = True
    return mlpf_module.dense_to_jagged(x, mask), mask


def test_backbone_torch_backend_gets_nested_tensor_sdpa_arguments(monkeypatch):
    """The "torch" backend gets the same kernel arguments as the nested-tensor SDPA path (CPU reference kernel)."""
    calls = []

    def kernel(q, k, v, cu_q, cu_k, max_q, max_k, scale=None):
        calls.append((q.shape, cu_q.dtype, cu_q.tolist(), max_q, max_k, scale))
        return reference_varlen(q, k, v, cu_q, cu_k, max_q, max_k)

    monkeypatch.setattr(varlen_attention, "torch_varlen_attn", kernel)
    monkeypatch.setattr(torch.version, "hip", None)
    packed, mask = make_packed()
    reference = make_layer("auto")
    reference.mha.attention_type = AttentionType.MATH  # nested-tensor SDPA on CPU
    expected = reference(packed, mask, None).values
    layer = make_layer("torch")
    actual = layer(packed, mask, None).values
    lengths = mask.sum(dim=1)
    offsets = [0] + lengths.cumsum(0).tolist()
    assert calls == [((int(lengths.sum()), 4, 8), torch.int32, offsets, 10, 10, math.sqrt(1.0 / 8))]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_backbone_flash_attn_backend_keeps_its_default_scale_and_dropout(monkeypatch):
    calls = []

    def kernel(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, causal):
        calls.append((dropout_p, causal))
        return reference_varlen(q, k, v, cu_q, cu_k, max_q, max_k)

    monkeypatch.setattr(varlen_attention, "flash_attn_varlen_func", kernel)
    monkeypatch.setattr(torch.version, "hip", None)
    packed, mask = make_packed()
    layer = make_layer("flash_attn")
    layer.mha.dropout = 0.25
    layer.train()
    layer(packed, mask, None)
    layer.eval()
    layer(packed, mask, None)
    assert calls == [(0.25, False), (0.0, False)]


def test_backbone_auto_on_cpu_uses_nested_tensor_sdpa(monkeypatch):
    """No packed kernel on CPU: "auto" takes the nested-tensor SDPA path, which (as before) has no CPU flash kernel."""
    monkeypatch.setattr(varlen_attention, "torch_varlen_attn", lambda *a, **k: pytest.fail("packed kernel used on CPU"))
    monkeypatch.setattr(varlen_attention, "flash_attn_varlen_func", lambda *a, **k: pytest.fail("packed kernel used on CPU"))
    packed, mask = make_packed()
    with pytest.raises(RuntimeError, match="No viable backend for scaled_dot_product_attention"):
        make_layer("auto")(packed, mask, None)


@pytest.mark.parametrize("backend", ["torch", "flash_attn"])
def test_explicit_backend_requires_flash_attention_type(both_installed, backend):
    with pytest.raises(ValueError, match="requires attention_type='flash'"):
        mlpf_module.SimpleMultiheadAttention(32, 4, attention_type="math", attention_backend=backend)


# ---------------------------------------------------------------- set decoder, through the model config
def make_set_config(attention_backend=None, backbone="heptv2"):
    model = {
        "type": backbone,
        "output_mode": "set",
        "input_encoding": "joint",
        "set_decoder": {"num_slots": 4, "num_layers": 2, "num_heads": 2},
        "hit_feature_engineering": {"enabled": False},
    }
    if backbone == "heptv2":
        model["heptv2"] = {"num_convs": 0, "num_heads": 2, "embedding_dim": 16, "width": 16, "block_size": 8}
    else:
        model["attention"] = {"num_convs": 1, "num_heads": 2, "head_dim": 8, "attention_type": "flash"}
    if attention_backend is not None:
        model["attention_backend"] = attention_backend
    return MLPFConfig.model_validate({"dataset": "cld_hits", "data_dir": "/tmp", "model": model, "conv_type": backbone})


@pytest.mark.parametrize("backend", ["auto", "torch", "flash_attn"])
@pytest.mark.parametrize("backbone", ["heptv2", "attention"])
def test_set_decoder_uses_the_model_backend(both_installed, backend, backbone):
    model = mlpf_module.MLPF(make_set_config(backend, backbone))
    assert model.attention_backend == backend
    assert all(layer.attention_backend == backend for layer in model.set_decoder.layers)
    if backbone == "attention":
        assert all(layer.mha.attention_backend == backend for layer in model.backbone)


def test_legacy_flag_also_selects_flash_attn_for_the_set_decoder(both_installed):
    config = make_set_config(backbone="attention")
    config.model.attention.use_flash_attn_varlen = True
    model = mlpf_module.MLPF(config)
    assert model.attention_backend == "flash_attn"
    assert all(layer.attention_backend == "flash_attn" for layer in model.set_decoder.layers)


def test_unknown_backend_is_rejected_by_the_config():
    with pytest.raises(ValueError):
        make_set_config("sdpa")


# ---------------------------------------------------------------- GPU
nvidia = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires an NVIDIA GPU")


@nvidia
def test_gpu_backbone_torch_backend_is_bit_identical_to_nested_tensor_sdpa(monkeypatch):
    """Forward and gradients of the "auto" (= torch) path equal the nested-tensor SDPA path bit for bit."""
    if varlen_attention.torch_varlen_attn is None:
        pytest.skip("requires torch.nn.attention.varlen")
    g = torch.Generator().manual_seed(1)
    dense = torch.randn(3, 10, 32, generator=g).cuda()
    mask = (torch.rand(3, 10, generator=g) > 0.3).cuda()
    mask[:, 0] = True
    results = []
    for force_nested in (False, True):
        layer = make_layer("auto").cuda()
        if force_nested:
            monkeypatch.setattr(varlen_attention, "select_backend", lambda *args: None)
        x = dense.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = layer(mlpf_module.dense_to_jagged(x, mask), mask, None).values
        grads = torch.autograd.grad(out.float().square().sum(), [x, *layer.parameters()])
        results.append((out, grads))
    (out_a, grads_a), (out_b, grads_b) = results
    assert torch.equal(out_a, out_b)
    for grad_a, grad_b in zip(grads_a, grads_b):
        assert torch.equal(grad_a, grad_b)


@nvidia
def test_gpu_auto_selects_torch_and_flash_attn_matches_it():
    if varlen_attention.torch_varlen_attn is None:
        pytest.skip("requires torch.nn.attention.varlen")
    assert varlen_attention.select_backend("auto", CUDA, 0.0) == "torch"
    if varlen_attention.flash_attn_varlen_func is None:
        pytest.skip("flash-attn not installed")
    torch.manual_seed(0)
    q, k, v = (torch.randn(11, 4, 32, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    offsets = torch.tensor([0, 4, 11], dtype=torch.int32, device="cuda")
    by_torch = varlen_attention.varlen_attention("torch", q, k, v, offsets, offsets, 7, 7)
    by_flash_attn = varlen_attention.varlen_attention("flash_attn", q, k, v, offsets, offsets, 7, 7)
    torch.testing.assert_close(by_torch, by_flash_attn, rtol=2e-2, atol=2e-2)
