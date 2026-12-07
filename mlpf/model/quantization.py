"""Dynamic symmetric INT8 projections with FP32 scales and master parameters."""

import torch
from torch import nn
from torch.nn import functional as F

_INT8_ALIGNMENT = 32


def _quantize_rows(tensor):
    # One scale per token (activations) or output channel (weights). Padding,
    # other events and other output channels cannot change this scale.
    tensor = tensor.detach().float()
    scale = (tensor.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(torch.finfo(torch.float32).tiny)
    codes = (tensor / scale).round().clamp(-127, 127)
    return codes, scale


def _fake_quantize(tensor, codes, scale):
    # Exact dequantized forward value; identity straight-through gradient.
    dequantized = codes * scale
    return dequantized + (tensor - tensor.detach()) if tensor.requires_grad and torch.is_grad_enabled() else dequantized


def _int8_mm(x, weight):
    in_features, out_features = x.shape[-1], weight.shape[0]
    flat = x.reshape(-1, in_features).to(torch.int8)
    rows = flat.shape[0]
    if rows == 0:
        return x.new_empty((*x.shape[:-1], out_features))
    weight = weight.to(torch.int8)
    if x.is_cuda:
        # cuBLAS needs aligned dimensions and M > 16. Zero padding also
        # handles the one- and two-output regression/classification heads.
        flat = F.pad(flat, (0, -in_features % _INT8_ALIGNMENT, 0, -rows % _INT8_ALIGNMENT))
        weight = F.pad(weight, (0, -in_features % _INT8_ALIGNMENT, 0, -out_features % _INT8_ALIGNMENT))
    accum = torch._int_mm(flat, weight.T)[:rows, :out_features]
    return accum.reshape(*x.shape[:-1], out_features).float()


class _ExportInt8MatMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        # The legacy exporter runs this to infer the public output shape.
        return torch.matmul(x, weight.T).to(torch.int32)

    @staticmethod
    def symbolic(graph, x, weight):
        import onnx

        def index(values):
            return graph.op("Constant", value_t=torch.tensor(values, dtype=torch.int64))

        # Match the eager CUDA alignment for all three dimensions. In
        # particular, there can be few tokens per event and a single output.
        out_features, in_features = weight.type().sizes()
        pad_k, pad_n = -in_features % _INT8_ALIGNMENT, -out_features % _INT8_ALIGNMENT
        shape = graph.op("Shape", x)
        x = graph.op("Reshape", x, index([-1, in_features]))
        rows = graph.op("Gather", graph.op("Shape", x), index([0]), axis_i=0)
        pad_m = graph.op("Mod", graph.op("Neg", rows), index([_INT8_ALIGNMENT]), fmod_i=0)
        x = graph.op("Pad", x, graph.op("Concat", index([0, 0]), pad_m, index([pad_k]), axis_i=0))
        if pad_k or pad_n:
            weight = graph.op("Pad", weight, index([0, 0, pad_n, pad_k]))
        x = graph.op("Cast", x, to_i=onnx.TensorProto.INT8)
        weight = graph.op("Cast", graph.op("Transpose", weight, perm_i=[1, 0]), to_i=onnx.TensorProto.INT8)
        accumulation = graph.op("MatMulInteger", x, weight)
        ends = graph.op("Concat", rows, index([out_features]), axis_i=0)
        accumulation = graph.op("Slice", accumulation, index([0, 0]), ends, index([0, 1]))
        output_shape = graph.op("Concat", graph.op("Slice", shape, index([0]), index([-1])), index([out_features]), axis_i=0)
        return graph.op("Reshape", accumulation, output_shape)


def int8_linear(x, weight, bias, *, training, weight_only=False, fp32_output=False):
    """Simulate INT8 for gradients and use INT8 GEMMs in eager inference and ONNX."""
    output_dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) and not fp32_output else torch.float32
    with torch.autocast(x.device.type, enabled=False):
        x, weight = x.float(), weight.float()
        bias = bias.float() if bias is not None else None
        weight_codes, weight_scale = _quantize_rows(weight)
        if weight_only:
            result = F.linear(x, _fake_quantize(weight, weight_codes, weight_scale), bias)
        else:
            x_codes, x_scale = _quantize_rows(x)
            use_int_mm = (
                not training
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and (x.device.type == "cpu" or (x.is_cuda and torch.version.hip is None))
            )
            exporting = torch.onnx.is_in_onnx_export()
            if exporting or use_int_mm:
                accumulation = _ExportInt8MatMul.apply(x_codes, weight_codes).float() if exporting else _int8_mm(x_codes, weight_codes)
                result = accumulation * x_scale * weight_scale.squeeze(-1)
                if bias is not None:
                    result = result + bias
            else:
                result = F.linear(_fake_quantize(x, x_codes, x_scale), _fake_quantize(weight, weight_codes, weight_scale), bias)
    return result.to(output_dtype)


class Int8Linear(nn.Linear):
    """Linear with unchanged parameter names and FP32 master parameters."""

    @classmethod
    def from_float(cls, module, *, weight_only, fp32_output):
        layer = cls(module.in_features, module.out_features, bias=module.bias is not None, device="meta")
        layer.weight = module.weight
        layer.bias = module.bias
        layer.weight_only = weight_only
        layer.fp32_output = fp32_output
        return layer.train(module.training)

    def forward(self, x):
        return int8_linear(x, self.weight, self.bias, training=self.training, weight_only=self.weight_only, fp32_output=self.fp32_output)


def enable_int8_projections(model, *, float_input_projections, fp32_readouts):
    """Replace supported projections without changing checkpoint keys or initialization."""
    for parent_name, parent in list(model.named_modules()):
        if isinstance(parent, nn.MultiheadAttention):
            # MLPF attention paths call the projection helper with the packed
            # Q/K/V parameters directly rather than invoking these submodules.
            parent.int8_projections = True
            continue
        for name, child in parent.named_children():
            if type(child) is nn.Linear:
                path = f"{parent_name}.{name}"
                setattr(
                    parent,
                    name,
                    Int8Linear.from_float(
                        child,
                        weight_only=path in float_input_projections,
                        fp32_output=any(path == prefix or path.startswith(prefix + ".") for prefix in fp32_readouts),
                    ),
                )
