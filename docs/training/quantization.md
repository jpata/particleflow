# INT8-aware training and inference

Set `model.quantization: int8` for the attention or HEPTv2 backbone. This is opt-in. The default `none` keeps the standard projections. The recipe covers both particle classifiers (presence and PID) and all five kinematic coordinates in elementwise and set models.

The learned projections use signed INT8 weights with one scale per output channel and INT8 activations with one scale per token. This keeps high-energy events and padding from setting the quantization scale for other tokens. The first detector encoder projection quantizes weights only so that large raw features do not wipe out smaller features in the same row. The recipe does not quantize attention scores, normalizations, geometry, masks, or routing.

Regression projections retain FP32 outputs, including under BF16 autocast. Elementwise models compute the massless energy floor in log space before adding the nonnegative learned energy correction. They also decode pT and energy in log space to avoid intermediate overflow. Set models keep the track/calorimeter anchors, angular updates, and log-momentum corrections in floating point.

For comparison runs with FP16 autocast, hit-input models keep the first encoder projection in FP32. Packed EDM4hep hit type codes can exceed the FP16 range before the first normalization. These codes are distinct from the detector cell ID. The normalized embedding and subsequent projections still use FP16 autocast.

## Run on one local GPU

```bash
for variant in unquantized int8; do
  uv run python scripts/training/run_scenario.py \
    --scenario configs/training/scenarios/cld_quantization_smoke.yaml \
    --platform configs/training/platforms/local.yaml \
    --variant "$variant"
done
```

The scenario runs 100 updates per variant on CLD 3.4.0 tracks and clusters. It uses the same seed, data, and BF16 autocast setting for both variants. Compare the unweighted validation losses in `history/step_*.json`, including each regression coordinate, and the decoded particle metrics. The aggregate weighted loss changes scale when the task weights finish calibrating.

Training simulates INT8 rounding with straight-through gradients and keeps FP32 master parameters and optimizer state. An existing floating-point checkpoint can initialize an INT8 run with [weights-only loading](resume-and-fine-tune.md). Keep `model.quantization: int8` in the saved config when resuming the quantized run. The state-dict keys and tensor shapes are unchanged.

For PyTorch inference, reload the saved config and weights, call `eval()`, and run under `torch.inference_mode()`. Eager CPU and NVIDIA CUDA use integer matrix multiplication with INT32 accumulation. Keep BF16 autocast enabled on CUDA for configurations whose attention kernel needs it. Inference with gradients enabled, whole-model compilation, or other eager devices uses the simulation path. FP32 weights are quantized on demand in eager inference, so this is not a packed checkpoint or a throughput claim.

## Local smoke evidence

On an RTX 5060 Ti with PyTorch 2.11.0+cu128, both CLD variants completed all 100 updates and wrote validation and inference outputs. At step 100 the unweighted validation loss was 6.2816 without quantization and 6.2821 with INT8. All five regression losses were within 0.3% of the matched baseline.

| Validation regression loss | Unquantized | INT8 |
|---|---:|---:|
| pT | 0.30817 | 0.30856 |
| eta | 0.26764 | 0.26835 |
| sin(phi) | 0.11918 | 0.11932 |
| cos(phi) | 0.12761 | 0.12763 |
| Energy | 0.39748 | 0.39859 |

A separate 12-update INT8 smoke run on CLD 1.0.0 hits exercised the HEPTv2 backbone, input-conditioned set decoder, hit grouping, and native GPU inference. CPU and CUDA tests also check training gradients, checkpoint reload, and integer inference for learned and input-conditioned set queries. These short runs establish numerical viability, not converged physics performance.

## Export an elementwise checkpoint

The [ONNX exporter](../validation/onnx.md) emits standard `MatMulInteger` nodes for W8A8 projections. Use `scripts/export-checkpoint-onnx.py` to save a model and PyTorch references on the same events. Pass its NPZ files to `scripts/validate-onnx-runtime.py --reference-from-inputs` to compare each output, including each momentum coordinate. The exporter does not support set predictions.

Rounding boundaries can amplify small backend differences. In a CPU ONNX Runtime 1.29.0 replay of 12 real CLD events and one mixed batch from the 100-step INT8 checkpoint, all outputs were finite and padding was zero. Against PyTorch CPU INT8, the 99th-percentile relative differences in decoded pT and energy were 1.5% and 2.9%. Maxima were 2.3% and 7.8%. This exceeds the usual FP32 export tolerance. Qualify the checkpoint and runtime with per-coordinate and physics tolerances appropriate to the deployment.

The same graph ran on the RTX 5060 Ti with all `MatMulInteger` nodes assigned to CUDA. ONNX Runtime still assigned dynamic shape operations to CPU, so this is not a full-GPU placement result.
