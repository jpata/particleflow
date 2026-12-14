"""Replay exported MLPF batches on CPU, CUDA, or MIGraphX without PyTorch/TFDS."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from importlib.metadata import version

import numpy as np
import onnxruntime as ort


def configure_migraphx(options, provider_options):
    """Register AMD's plugin and explicitly select its first available device."""
    try:
        import onnxruntime_ep_migraphx as plugin

        names, paths = plugin.get_ep_names(), plugin.get_library_paths()
        if not names or len(names) != len(paths):
            raise RuntimeError("MIGraphX plugin package has missing provider libraries")
        for name, path in zip(names, paths, strict=True):
            ort.register_execution_provider_library(name, path)
        devices = [device for device in ort.get_ep_devices() if device.ep_name == "MIGraphXExecutionProvider"]
        if not devices:
            raise RuntimeError("MIGraphX plugin found no supported AMD device")
        options.add_provider_for_devices([devices[0]], provider_options)
    except Exception as error:
        raise RuntimeError(
            "Cannot initialize MIGraphX: use envs/ort-amd on a supported AMD GPU with ROCm 10.1.0 installed and its libraries discoverable"
        ) from error
    return {name: version(name) for name in ("onnxruntime-ep-migraphx", "migraphx", "migraphx-libs")}


def load_inputs(path, session):
    dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(bool)": np.bool_, "tensor(int64)": np.int64}
    with np.load(path, allow_pickle=False) as data:
        if not np.all((data["mask"] == 0) | (data["mask"] == 1)):
            raise ValueError(f"{path}: expected a binary mask")
        if "source_id" in data and data["source_id"].dtype != np.int64:
            raise ValueError(f"{path}: expected source_id with int64 dtype")
        feeds = {i.name: data[i.name].astype(dtypes[i.type]) for i in session.get_inputs()}
    features, mask = feeds["Xfeat_normed"], feeds["mask"]
    if features.ndim != 3 or mask.shape != features.shape[:2]:
        raise ValueError(f"{path}: expected features[B,L,F] and mask[B,L]")
    valid = mask.astype(bool)
    if not np.all((mask == 0) | (mask == 1)) or not np.all(valid.any(axis=-1)) or np.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError(f"{path}: expected nonempty events with binary right padding")
    if not np.isfinite(features).all():
        raise ValueError(f"{path}: non-finite features")
    if "source_id" in feeds:
        metadata = session.get_modelmeta().custom_metadata_map
        allowed = [int(source) for source in json.loads(metadata["input_normalization"])]
        if feeds["source_id"].shape != features.shape[:1] or not np.isin(feeds["source_id"], allowed).all():
            raise ValueError(f"{path}: expected source_id[B] selecting configured normalization statistics")
    return feeds, valid


def output_error(name, target, value, valid, *, atol, rtol):
    if value.shape != target.shape or value.shape[:2] != valid.shape:
        raise ValueError(f"{name}: output shape {value.shape} does not match reference {target.shape} and mask {valid.shape}")
    finite = bool(np.isfinite(target).all() and np.isfinite(value).all())
    padded_zero = bool((value[~valid] == 0).all())
    delta = np.abs(value[valid].astype(np.float32) - target[valid].astype(np.float32)) if finite else None
    close = finite and padded_zero and bool(np.allclose(value[valid], target[valid], atol=atol, rtol=rtol))
    result = {"finite": finite, "padded_zero": padded_zero, "close": close, "max_abs_error": float(delta.max()) if finite else None}
    if name == "momentum" and delta is not None and delta.shape[-1] == 5:
        result["components"] = {
            feature: {"max_abs_error": float(column.max()), "p99_abs_error": float(np.quantile(column, 0.99))}
            for feature, column in zip(("pt", "eta", "sin_phi", "cos_phi", "energy"), delta.T, strict=True)
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="NPZ batches from cms-validate-onnx.py --save-inputs")
    parser.add_argument("--provider", choices=["cpu", "cuda", "migraphx"], default="cpu")
    parser.add_argument("--provider-option", action="append", default=[], help="Execution-provider option key=value")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=3e-3)
    parser.add_argument("--reference-from-inputs", action="store_true", help="Compare against PyTorch outputs saved in an export checkpoint bundle")
    parser.add_argument("--require-full-gpu", action="store_true", help="Fail if the profile contains any CPU compute nodes")
    args = parser.parse_args()
    provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider", "migraphx": "MIGraphXExecutionProvider"}[args.provider]
    if args.provider == "cuda":
        ort.preload_dlls()
    if args.provider != "migraphx" and provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} is unavailable: {ort.get_available_providers()}")
    args.outdir.mkdir(parents=True, exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(args.outdir / "ort_profile")
    provider_options = dict(item.split("=", 1) for item in args.provider_option)
    plugin_versions = {}
    if args.provider == "migraphx":
        plugin_versions = configure_migraphx(options, provider_options)
        # Passing providers= here would override the plugin device selection.
        session = ort.InferenceSession(str(args.model), options)
    else:
        session = ort.InferenceSession(str(args.model), options, providers=[(provider, provider_options)])
    if provider not in session.get_providers():
        raise RuntimeError(f"Requested {provider}, session fell back to {session.get_providers()}")
    if not args.reference_from_inputs:
        cpu_options = ort.SessionOptions()
        cpu_options.intra_op_num_threads = 1
        reference = ort.InferenceSession(str(args.model), cpu_options, providers=["CPUExecutionProvider"])
    output_names = [output.name for output in session.get_outputs()]
    results = []
    passed = True
    for path in args.inputs:
        feeds, valid = load_inputs(path, session)
        if args.reference_from_inputs:
            with np.load(path, allow_pickle=False) as data:
                missing = set(output_names).difference(data.files)
                if missing:
                    raise ValueError(f"{path}: missing saved reference outputs {sorted(missing)}")
                expected = [data[name] for name in output_names]
        else:
            expected = reference.run(None, feeds)
        start = time.perf_counter()
        session.run(None, feeds)  # includes compilation for a new MIGraphX shape
        cold = time.perf_counter() - start
        start = time.perf_counter()
        actual = session.run(None, feeds)
        elapsed = time.perf_counter() - start
        errors = {}
        for name, target, value in zip(output_names, expected, actual, strict=True):
            errors[name] = output_error(name, target, value, valid, atol=args.atol, rtol=args.rtol)
            passed &= errors[name]["close"]
        results.append(
            {
                "inputs": str(path),
                "shape": list(feeds["Xfeat_normed"].shape),
                "lengths": valid.sum(-1).tolist(),
                "first_call_seconds": cold,
                "warm_seconds": elapsed,
                "outputs": errors,
            }
        )
    profile = session.end_profiling()
    nodes = Counter(
        e.get("args", {}).get("provider")
        for e in json.loads(Path(profile).read_text())
        if e.get("cat") == "Node" and e.get("args", {}).get("provider")
    )
    if args.require_full_gpu and (args.provider == "cpu" or nodes.get("CPUExecutionProvider", 0)):
        passed = False
    report = {
        "onnxruntime": ort.__version__,
        "plugin_versions": plugin_versions,
        "model": str(args.model),
        "provider": provider,
        "reference": "saved-pytorch" if args.reference_from_inputs else "ort-cpu",
        "provider_options": session.get_provider_options(),
        "profile": profile,
        "profile_node_calls": dict(nodes),
        "passed": passed,
        "results": results,
    }
    (args.outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
