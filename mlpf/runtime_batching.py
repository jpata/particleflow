"""Apply a workload's measured microbatch lookup inside its GPU allocation."""

import json
from dataclasses import asdict
from pathlib import Path

from mlpf.batching import GIB, BatchDevice, microbatch_plan

RECORD_NAME = "runtime-microbatch.json"


class DeviceMicrobatchError(ValueError):
    """No valid hardware selection for this training allocation."""


def visible_batch_devices(gpus):
    if not gpus:
        return []
    import torch

    count = torch.cuda.device_count()
    if count < gpus:
        raise DeviceMicrobatchError(f"Training requests {gpus} GPUs but PyTorch sees {count}")
    backend = "rocm" if torch.version.hip else "cuda"
    properties = [torch.cuda.get_device_properties(i) for i in range(gpus)]
    return [BatchDevice(device.name, backend, device.total_memory) for device in properties]


def validate_runtime_gpu_requirement(gpus, requirement):
    devices = visible_batch_devices(gpus)
    if not devices:
        raise DeviceMicrobatchError("The selected execution layout requires a GPU allocation")
    unmatched = [
        f"rank {rank}: {device.backend} {device.name!r}, {device.memory_bytes / GIB:.2f} GiB VRAM"
        for rank, device in enumerate(devices)
        if not requirement.matches(device)
    ]
    if unmatched:
        raise DeviceMicrobatchError(
            f"Selected execution layout requires {requirement.model_dump(exclude_none=True)}, "
            "but the following assigned GPUs do not match: " + "; ".join(unmatched)
        )


def resolve_runtime_microbatch(config, devices, saved=None):
    """Keep effective events fixed and choose one layout for all participating ranks."""
    if len(devices) != config.gpus:
        raise DeviceMicrobatchError(f"Expected {config.gpus} training devices, got {len(devices)}")
    if not devices:
        raise DeviceMicrobatchError("Device microbatch lookup requires at least one GPU. For a CPU run, use a scenario without device rules.")
    policy = config.device_microbatch_policy
    choices, unmatched = [], []
    for rank, device in enumerate(devices):
        match = policy.match(device)
        if match is None:
            unmatched.append(f"rank {rank}: {device.backend} {device.name!r}, {device.memory_bytes / GIB:.2f} GiB VRAM")
        else:
            choices.append((device, *match))
    if unmatched:
        raise DeviceMicrobatchError(
            "No microbatch rule matched the following training GPU(s): "
            + "; ".join(unmatched)
            + ". Measure the microbatch and add an explicit microbatch_size_per_gpu_by_device rule. "
            "See docs/training/scenarios.md#measure-a-microbatch-on-a-new-gpu."
        )

    groups = config.train_dataset[config.dataset.value]
    base_sizes = {name: group.batch_size for name, group in groups.items()}
    largest = max(base_sizes.values())
    effective_multiplier = config.gpu_batch_multiplier * config.gradient_accumulation_steps
    global_events = {name: config.gpus * base * effective_multiplier for name, base in base_sizes.items()}

    cap = min(size for _, size, _ in choices)
    if policy.hard_limit is not None:
        cap = min(cap, policy.hard_limit)
    multiplier, passes = microbatch_plan(effective_multiplier, largest, cap)

    if saved is not None:
        if saved["gpus"] != config.gpus or saved["effective_global_batch_size"] != global_events:
            raise ValueError("Saved microbatch layout has a different GPU count or effective batch; use sampler_from_scratch to start a new layout")
        multiplier, passes = saved["gpu_batch_multiplier"], saved["gradient_accumulation_steps"]
        if min(multiplier, passes) < 1 or multiplier * passes != effective_multiplier:
            raise ValueError("Saved microbatch layout is inconsistent with its effective batch")
        if multiplier * largest > cap:
            raise ValueError(f"Saved microbatch exceeds this allocation's cap of {cap}; use sampler_from_scratch to start a new layout")

    decision = {
        "gpus": config.gpus,
        "devices": [{**asdict(device), "cap": size, "selection": source} for device, size, source in choices],
        "cap": cap,
        "effective_global_batch_size": global_events,
        "microbatch_size_per_gpu": {name: base * multiplier for name, base in base_sizes.items()},
        "gpu_batch_multiplier": multiplier,
        "gradient_accumulation_steps": passes,
        "reused_on_resume": saved is not None,
    }
    return config.model_copy(update={"gpu_batch_multiplier": multiplier, "gradient_accumulation_steps": passes}), decision


def _save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def apply_runtime_microbatch(config, experiment_dir):
    """Choose once before spawning workers, recording the actual plan separately from the dry-run config."""
    saved = None
    if config.load and not config.load_weights_only and not config.sampler_from_scratch:
        source = Path(config.load).resolve().parent
        if source.name == "checkpoints":
            source = source.parent
        record = source / RECORD_NAME
        if not record.is_file():
            raise ValueError(f"No saved microbatch layout at {record}; use sampler_from_scratch to start a new layout")
        saved = json.loads(record.read_text())

    config, decision = resolve_runtime_microbatch(config, visible_batch_devices(config.gpus), saved)
    directory = Path(experiment_dir)
    _save_json(directory / RECORD_NAME, decision)
    manifest_path = directory / "scenario-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        manifest["runtime_microbatch"] = decision
        _save_json(manifest_path, manifest)
    return config, decision
