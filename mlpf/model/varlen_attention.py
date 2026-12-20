"""Packed variable-length attention, shared by the attention backbone and the set decoder.

One switch, ``model.attention_backend``, picks the kernel for both:

- ``"torch"``: ``torch.nn.attention.varlen.varlen_attn``, PyTorch's built-in FlashAttention kernel. NVIDIA GPUs only,
  no attention dropout.
- ``"flash_attn"``: ``flash_attn_varlen_func`` from the optional flash-attn package. NVIDIA or AMD (ROCm) GPUs,
  supports attention dropout.
- ``"auto"`` (default): ``"torch"`` where it can run, otherwise ``"flash_attn"`` if it is installed. If neither can
  run (e.g. on CPU), the caller uses its own unpacked fallback.
"""

import torch

from mlpf.logger import _logger

try:
    from torch.nn.attention.varlen import varlen_attn as torch_varlen_attn
except ImportError:
    torch_varlen_attn = None

try:
    from flash_attn import flash_attn_varlen_func
except (ImportError, OSError):
    flash_attn_varlen_func = None

BACKENDS = ("auto", "torch", "flash_attn")
_LOGGED = set()


@torch.compiler.disable
def _flash_attn_varlen_eager(*args, **kwargs):
    # The ROCm FlashAttention custom op can return an auxiliary softmax_lse
    # layout that disagrees with its fake registration under torch.compile.
    return flash_attn_varlen_func(*args, **kwargs)


def check_backend(requested):
    """Validate a requested backend at model construction (device-independent checks only)."""
    if requested not in BACKENDS:
        raise ValueError(f"attention_backend must be one of {BACKENDS}, got {requested!r}")
    if requested == "torch" and torch_varlen_attn is None:
        raise ImportError("attention_backend='torch' requires torch.nn.attention.varlen (PyTorch >= 2.10)")
    if requested == "flash_attn" and flash_attn_varlen_func is None:
        raise ImportError("attention_backend='flash_attn' requires a compatible flash-attn installation that provides flash_attn_varlen_func")


def torch_backend_available(device, dropout_p):
    return torch_varlen_attn is not None and device.type == "cuda" and torch.version.hip is None and dropout_p == 0.0


def flash_attn_backend_available(device):
    return flash_attn_varlen_func is not None and device.type == "cuda"


def select_backend(requested, device, dropout_p):
    """The backend for one attention call: ``"torch"``, ``"flash_attn"``, or ``None`` if ``requested`` is ``"auto"``
    and neither can run on ``device``. An explicitly requested backend is used as is; it raises only for what that
    kernel can never do (``"torch"`` on ROCm or with attention dropout, a missing package)."""
    if requested == "auto":
        if torch_backend_available(device, dropout_p):
            backend = "torch"
        elif flash_attn_backend_available(device):
            backend = "flash_attn"
        else:
            backend = None
    elif requested == "torch":
        check_backend(requested)
        if torch.version.hip is not None or dropout_p != 0.0:
            raise RuntimeError(
                f"attention_backend='torch' supports NVIDIA GPUs without attention dropout only "
                f"(ROCm={torch.version.hip is not None}, dropout={dropout_p}); use 'auto' or 'flash_attn'"
            )
        backend = "torch"
    elif requested == "flash_attn":
        check_backend(requested)
        backend = "flash_attn"
    else:
        raise ValueError(f"attention_backend must be one of {BACKENDS}, got {requested!r}")
    if (requested, backend) not in _LOGGED:
        _LOGGED.add((requested, backend))
        _logger.info(f"packed attention backend: {backend or 'none (unpacked fallback)'} (attention_backend={requested})")
    return backend


def varlen_attention(backend, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *, dropout_p=0.0, scale=None):
    """Attention over packed ``[tokens, heads, head_dim]`` q/k/v with int32 sequence offsets; ``backend`` from
    ``select_backend``. ``scale=None`` uses each kernel's default ``1 / sqrt(head_dim)``."""
    args = (q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    if backend == "torch":
        return torch_varlen_attn(*args) if scale is None else torch_varlen_attn(*args, scale=scale)
    if backend == "flash_attn":
        kernel = _flash_attn_varlen_eager if torch.version.hip is not None else flash_attn_varlen_func
        if scale is None:
            return kernel(*args, dropout_p=dropout_p, causal=False)
        return kernel(*args, dropout_p=dropout_p, softmax_scale=scale, causal=False)
    raise ValueError(f"unknown packed attention backend {backend!r}")
