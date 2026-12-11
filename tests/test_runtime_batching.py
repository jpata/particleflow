import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mlpf.batching import GIB, BatchDevice, DeviceMicrobatchRule, GPURequirement
from mlpf.runtime_batching import (
    RECORD_NAME,
    apply_runtime_microbatch,
    resolve_runtime_microbatch,
    validate_runtime_gpu_requirement,
    visible_batch_devices,
)
from mlpf.training_scenarios import PlatformProfile, TrainingScenario, _pipeline_command, resolve_scenario_job

PCIE = BatchDevice("NVIDIA H100 PCIe", "cuda", 79 * GIB)
SXM = BatchDevice("NVIDIA H100", "cuda", 93 * GIB)
AMD = BatchDevice("AMD Instinct MI250X", "rocm", 64 * GIB)
SMALL = BatchDevice("Other GPU", "cuda", 24 * GIB)


@pytest.fixture(scope="module")
def portable_scenario():
    return TrainingScenario.model_validate(
        {
            "name": "portable",
            "production_name": "cld",
            "seeds": [5],
            "variants": {
                "run": {
                    "model_name": "pyg-cld-v1",
                    "gpus": 4,
                    "global_batch_size": 32,
                    "microbatch_size_per_gpu_by_device": [
                        {"backend": "cuda", "name_contains": "H100", "min_vram_gib": 90, "size": 16},
                        {"backend": "cuda", "name_contains": "h100", "min_vram_gib": 75, "size": 8},
                        {"backend": "rocm", "name_contains": "MI250X", "min_vram_gib": 60, "size": 6},
                    ],
                }
            },
            "training": {"global_batch_size": 16},
        }
    )


def _job(scenario, *, gpus=None, limit=None):
    platform = PlatformProfile(name="test", gpus=8, data_dir="/tmp/data", experiments_dir="/tmp/runs")
    return resolve_scenario_job(scenario, platform, "run", 5, gpus=gpus, microbatch_size_per_gpu=limit)


@pytest.fixture(scope="module")
def four_gpu_config(portable_scenario):
    return _job(portable_scenario).resolved_config


@pytest.mark.parametrize(
    "devices,microbatch,passes",
    [
        ([PCIE] * 4, 8, 1),
        ([SXM] * 4, 8, 1),
        ([AMD] * 4, 4, 2),
        ([SXM, PCIE, AMD, PCIE], 4, 2),
    ],
)
def test_lookup_uses_the_most_constrained_rank(four_gpu_config, devices, microbatch, passes):
    config, decision = resolve_runtime_microbatch(four_gpu_config, devices)
    assert config.gpu_batch_multiplier == microbatch
    assert config.gradient_accumulation_steps == passes
    assert decision["effective_global_batch_size"] == {"physical": 32}
    assert config.normalize_effective_batch
    assert config.num_steps == four_gpu_config.num_steps
    assert config.lr_schedule == four_gpu_config.lr_schedule
    assert config.model == four_gpu_config.model


@pytest.mark.parametrize("gpus,events,passes", [(1, 16, 2), (2, 16, 1), (4, 8, 1), (8, 4, 1)])
def test_gpu_count_override_preserves_the_task_batch(portable_scenario, gpus, events, passes):
    job = _job(portable_scenario, gpus=gpus)
    config, decision = resolve_runtime_microbatch(job.resolved_config, [SXM] * gpus)
    assert config.gpus == gpus
    assert config.gpu_batch_multiplier == events
    assert config.gradient_accumulation_steps == passes
    assert decision["effective_global_batch_size"] == {"physical": 32}


def test_hard_limit_does_not_bypass_matching(portable_scenario):
    job = _job(portable_scenario, gpus=1, limit=5)
    config, decision = resolve_runtime_microbatch(job.resolved_config, [SXM])
    assert (config.gpu_batch_multiplier, config.gradient_accumulation_steps, decision["cap"]) == (4, 8, 5)
    with pytest.raises(ValueError, match="No microbatch rule matched"):
        resolve_runtime_microbatch(job.resolved_config, [SMALL])


def test_unmatched_gpus_report_rank_device_and_vram(four_gpu_config):
    undersized_h100 = BatchDevice("NVIDIA H100", "cuda", 40 * GIB)
    with pytest.raises(ValueError, match="No microbatch rule matched") as error:
        resolve_runtime_microbatch(four_gpu_config, [SXM, SMALL, AMD, undersized_h100])
    assert "rank 1: cuda 'Other GPU', 24.00 GiB VRAM" in str(error.value)
    assert "rank 3: cuda 'NVIDIA H100', 40.00 GiB VRAM" in str(error.value)
    assert "scenarios.md#measure-a-microbatch-on-a-new-gpu" in str(error.value)


def test_device_lookup_rejects_cpu_and_implicit_wildcard(four_gpu_config):
    with pytest.raises(ValueError, match="requires at least one GPU"):
        resolve_runtime_microbatch(four_gpu_config.model_copy(update={"gpus": 0}), [])
    with pytest.raises(ValueError, match="explicit GPU selector"):
        DeviceMicrobatchRule(size=1)


def test_fixed_layout_checks_all_devices_without_selecting_a_new_batch(monkeypatch):
    requirement = GPURequirement(backend="cuda", name_contains="H100", min_vram_gib=75)
    monkeypatch.setattr("mlpf.runtime_batching.visible_batch_devices", lambda _: [PCIE, SXM])
    validate_runtime_gpu_requirement(2, requirement)
    monkeypatch.setattr("mlpf.runtime_batching.visible_batch_devices", lambda _: [SXM, SMALL])
    with pytest.raises(ValueError, match="rank 1: cuda 'Other GPU', 24.00 GiB"):
        validate_runtime_gpu_requirement(2, requirement)


@pytest.mark.parametrize("device", [PCIE, SMALL])
def test_fixed_layout_pipeline(device, monkeypatch, tmp_path):
    from mlpf import pipeline

    scenario = TrainingScenario.model_validate(
        {
            "name": "fixed",
            "production_name": "cld",
            "seeds": [9],
            "training": {},
            "variants": {"run": {"model_name": "pyg-cld-v1", "layouts": {"test": {"gpus": 2, "batch_size_per_gpu": 8, "min_vram_gib_per_gpu": 75}}}},
        }
    )
    platform = PlatformProfile(
        name="test",
        gpus=4,
        gpu_hardware=GPURequirement(backend="cuda", name_contains="H100", min_vram_gib=79),
        data_dir="/tmp/data",
        experiments_dir=str(tmp_path),
    )
    spec = Path(__file__).resolve().parents[1] / scenario.spec_file
    job = resolve_scenario_job(scenario, platform, "run", 9, spec_file=spec)
    command = _pipeline_command(job, scenario, platform, spec, tmp_path)
    monkeypatch.setattr(sys, "argv", command[command.index("mlpf/pipeline.py") :])
    monkeypatch.setattr("mlpf.runtime_batching.visible_batch_devices", lambda _: [PCIE, device])
    calls = []
    monkeypatch.setattr(pipeline, "device_agnostic_run", lambda config, world_size, *args, **kwargs: calls.append((config, world_size)))
    if device == SMALL:
        with pytest.raises(SystemExit, match="assigned GPUs do not match.*rank 1"):
            pipeline.main()
        assert not calls
    else:
        pipeline.main()
        [(config, world_size)] = calls
        assert (world_size, config.gpu_batch_multiplier, config.gradient_accumulation_steps) == (2, 8, 1)
        assert config.normalize_effective_batch
    assert not (tmp_path / RECORD_NAME).exists()


def test_runtime_writes_manifest_and_keeps_resume_layout(four_gpu_config, monkeypatch, tmp_path):
    experiment = tmp_path / "first"
    experiment.mkdir()
    manifest = experiment / "scenario-manifest.json"
    manifest.write_text(json.dumps({"resolved_config": four_gpu_config.model_dump(mode="json")}))
    monkeypatch.setattr("mlpf.runtime_batching.visible_batch_devices", lambda _: [SXM] * 4)
    _, initial = apply_runtime_microbatch(four_gpu_config, experiment)
    assert json.loads(manifest.read_text())["runtime_microbatch"] == initial
    assert json.loads(manifest.read_text())["resolved_config"]["gpu_batch_multiplier"] == four_gpu_config.gpu_batch_multiplier
    assert json.loads((experiment / RECORD_NAME).read_text()) == initial

    checkpoint = experiment / "checkpoints" / "checkpoint-5.pth"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    resume = four_gpu_config.model_copy(update={"load": str(checkpoint)})
    monkeypatch.setattr("mlpf.runtime_batching.visible_batch_devices", lambda _: [PCIE] * 4)
    config, decision = apply_runtime_microbatch(resume, experiment)
    assert decision["reused_on_resume"]
    assert (config.gpu_batch_multiplier, config.gradient_accumulation_steps) == (8, 1)

    monkeypatch.setattr("mlpf.runtime_batching.visible_batch_devices", lambda _: [AMD] * 4)
    with pytest.raises(ValueError, match="exceeds this allocation's cap"):
        apply_runtime_microbatch(resume, experiment)
    config, decision = apply_runtime_microbatch(resume.model_copy(update={"sampler_from_scratch": True}), experiment)
    assert not decision["reused_on_resume"]
    assert (config.gpu_batch_multiplier, config.gradient_accumulation_steps) == (4, 2)

    monkeypatch.setattr("mlpf.runtime_batching.visible_batch_devices", lambda _: [SMALL] * 4)
    with pytest.raises(ValueError, match="No microbatch rule matched"):
        apply_runtime_microbatch(resume.model_copy(update={"sampler_from_scratch": True}), experiment)
    assert json.loads((experiment / RECORD_NAME).read_text()) == decision


def test_detect_only_training_devices_and_identify_rocm(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(name=f"MI250X:{i}", total_memory=64 * GIB))
    assert visible_batch_devices(2) == [BatchDevice(f"MI250X:{i}", "rocm", 64 * GIB) for i in range(2)]
    with pytest.raises(ValueError, match="PyTorch sees 4"):
        visible_batch_devices(8)


@pytest.mark.parametrize("device", [PCIE, SMALL])
def test_native_pipeline_resolves_layout_before_launch(portable_scenario, monkeypatch, tmp_path, device):
    import yaml

    from mlpf import pipeline

    platform = PlatformProfile(name="test", gpus=4, data_dir="/tmp/data", experiments_dir=str(tmp_path))
    spec = Path(__file__).resolve().parents[1] / portable_scenario.spec_file
    job = resolve_scenario_job(portable_scenario, platform, "run", 5, spec_file=spec)
    command = _pipeline_command(job, portable_scenario, platform, spec, tmp_path)
    monkeypatch.setattr(sys, "argv", command[command.index("mlpf/pipeline.py") :])
    monkeypatch.setattr("mlpf.runtime_batching.visible_batch_devices", lambda _: [device] * 4)
    observed = []
    monkeypatch.setattr(pipeline, "device_agnostic_run", lambda config, world_size, *args, **kwargs: observed.append((config, world_size)))
    if device == SMALL:
        with pytest.raises(SystemExit, match="No microbatch rule matched"):
            pipeline.main()
        assert not observed
        assert not (tmp_path / RECORD_NAME).exists()
        assert not (tmp_path / "train-config.yaml").exists()
        return
    pipeline.main()

    [(config, world_size)] = observed
    assert (config.gpu_batch_multiplier, config.gradient_accumulation_steps, world_size) == (8, 1, 4)
    assert yaml.safe_load((tmp_path / "train-config.yaml").read_text())["gpu_batch_multiplier"] == 8
    assert json.loads((tmp_path / RECORD_NAME).read_text())["effective_global_batch_size"] == {"physical": 32}
