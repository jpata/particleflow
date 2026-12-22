import argparse
import json
import shlex
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from mlpf.conf import AttentionType, ModelType, parse_data_dir
from mlpf.training_scenarios import (
    PlatformProfile,
    ScenarioVariant,
    ScenarioTraining,
    TrainingScenario,
    _experiment_path,
    _global_batch_size_arg,
    _pipeline_command,
    find_scenario_continuation,
    load_platform_profile,
    load_training_scenario,
    resolve_scenario_jobs,
    validate_variant_invariants,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "root,subdir",
    [(None, "relative"), ("scan", "/absolute"), ("scan", "../escape"), ("scan", "valid/../../escape")],
)
def test_variant_data_subdirectory_requires_a_root_and_stays_within_it(root, subdir):
    with pytest.raises(ValueError, match="data_subdir requires data_root.*within that root"):
        ScenarioVariant(model_name="fixture_model", data_root=root, data_subdir=subdir)


@pytest.mark.parametrize("subdir", [None, "geometry/tfds"])
@pytest.mark.parametrize("explicit_dir", [False, True])
def test_variant_data_directory_precedence_and_cli_roundtrip(training_files, tmp_path, subdir, explicit_dir):
    from mlpf.conf import MLPFConfig
    from mlpf.pipeline import get_parser
    from mlpf.training_scenarios import resolve_scenario_job

    scenario_path, platform_path = training_files
    scenario = load_training_scenario(scenario_path)
    platform = load_platform_profile(platform_path)
    platform.data_dir = {"fixture": str(tmp_path / "default"), "scan": str(tmp_path / "scan root")}
    scenario.variants["first"].data_root = "scan"
    scenario.variants["first"].data_subdir = subdir
    original = deepcopy(platform.model_dump())
    override = str(tmp_path / "explicit data with spaces")
    expected = override if explicit_dir else str(Path(platform.data_dir["scan"]) / (subdir or ""))

    job = resolve_scenario_job(scenario, platform, "first", scenario.seeds[0], extra_overrides={"data_dir": override} if explicit_dir else {})
    command = _pipeline_command(job, scenario, platform, scenario.spec_file, tmp_path / "experiment")
    command = shlex.split(shlex.join(command))
    args, extra_args = get_parser().parse_known_args(command[command.index("mlpf/pipeline.py") + 1 :])
    reparsed = MLPFConfig.from_spec(scenario.spec_file, job.model_name, job.production_name, args=args, extra_args=extra_args)

    assert job.data_dir == job.resolved_config.data_dir == reparsed.data_dir == expected
    assert command.count("--data-dir") == 1
    assert "--data_dir" not in command
    assert "data_dir" not in job.settings
    assert platform.model_dump() == original


def test_variant_data_root_must_exist_on_platform(training_files):
    from mlpf.training_scenarios import resolve_scenario_job

    scenario_path, platform_path = training_files
    scenario = load_training_scenario(scenario_path)
    platform = load_platform_profile(platform_path)
    platform.data_dir = {"fixture": "/data/default"}
    scenario.variants["first"].data_root = "missing"
    with pytest.raises(ValueError, match="no data_dir for production 'missing'"):
        resolve_scenario_job(scenario, platform, "first", scenario.seeds[0])


@pytest.mark.parametrize("replace_samples", [False, True], ids=["leaf-overrides", "sample-map-replacement"])
def test_dataset_overrides_survive_resolution_and_command_roundtrip(training_files, tmp_path, replace_samples):
    from mlpf.conf import MLPFConfig
    from mlpf.pipeline import get_parser
    from mlpf.training_scenarios import resolve_scenario_job

    scenario_path, platform_path = training_files
    scenario = load_training_scenario(scenario_path)
    platform = load_platform_profile(platform_path)
    sample = "cld_custom_pf" if replace_samples else "fixture_sample"
    selection = {sample: {"version": "2.0.0", "splits": ["split with spaces", "another"]}}
    overrides = {}
    for section in ("train_dataset.cld.physical.samples", "valid_dataset.cld.physical.samples", "test_dataset"):
        if replace_samples:
            overrides[section] = selection
        else:
            overrides[f"{section}.{sample}.version"] = selection[sample]["version"]
            overrides[f"{section}.{sample}.splits"] = selection[sample]["splits"]
    scenario.variants["first"].overrides.update(overrides)
    # A new model-spec default must not replace an explicit scenario selection.
    spec_path = Path(scenario.spec_file)
    spec = yaml.safe_load(spec_path.read_text())
    model = spec["models"]["fixture_model"]
    for section in ("train_datasets", "validation_datasets"):
        model[section]["physical"]["samples"][0]["version"] = "3.0.0"
    model["test_datasets"][0]["version"] = "3.0.0"
    spec_path.write_text(yaml.safe_dump(spec))

    job = resolve_scenario_job(scenario, platform, "first", scenario.seeds[0])
    command = _pipeline_command(job, scenario, platform, spec_path, tmp_path / "experiment")
    command = shlex.split(shlex.join(command))
    args, extra_args = get_parser().parse_known_args(command[command.index("mlpf/pipeline.py") + 1 :])
    args.train = args.test = True
    reparsed = MLPFConfig.from_spec(str(spec_path), job.model_name, job.production_name, args=args, extra_args=extra_args)

    for config in (job.resolved_config, reparsed):
        for groups in (config.train_dataset, config.valid_dataset):
            assert {name: entry.model_dump(include={"version", "splits"}) for name, entry in groups["cld"]["physical"].samples.items()} == selection
        assert {name: entry.model_dump(include={"version", "splits"}) for name, entry in config.test_dataset.items()} == selection


@pytest.mark.parametrize(
    "weights_only,has_checkpoint",
    [(True, True), (False, True), (True, False)],
)
def test_continuation_resumes_training_state_without_restarting_finetuning(
    training_files, tmp_path, monkeypatch, capsys, weights_only, has_checkpoint
):
    import mlpf.training_scenarios as runner
    from unittest.mock import Mock

    scenario_path, platform_path = training_files
    scenario = load_training_scenario(scenario_path)
    platform = load_platform_profile(platform_path)
    source = str(tmp_path / "source checkpoint.pth")
    scenario.training.parameters.update(load=source, load_weights_only=weights_only)
    job = runner.resolve_scenario_job(scenario, platform, "first", scenario.seeds[0])
    experiment = tmp_path / scenario.name / "prior-run"
    platform.experiments_dir = str(tmp_path)
    (experiment / "checkpoints").mkdir(parents=True)
    checkpoint = experiment / "checkpoints/checkpoint-5.pth"
    if has_checkpoint:
        checkpoint.touch()
    manifest_path = experiment / "scenario-manifest.json"
    manifest_path.write_text(
        json.dumps({"job": job.model_dump(mode="json", exclude={"resolved_config"}), "resolved_config": job.resolved_config.model_dump(mode="json")})
    )
    run = Mock()
    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner, "_git_revision", lambda: "fixture-revision")

    runner.run_scenario_job(job, scenario, platform, scenario.spec_file, continue_run=True)

    command = shlex.split(capsys.readouterr().out.strip())
    assert command[command.index("--load") + 1] == (str(checkpoint) if has_checkpoint else source)
    assert command[command.index("--load_weights_only") + 1] == str(False if has_checkpoint else weights_only).lower()
    assert command[command.index("--experiment-dir") + 1] == str(experiment)
    run.assert_called_once()
    assert run.call_args.args[0] == command
    assert run.call_args.kwargs["check"] is True
    manifest = json.loads(manifest_path.read_text())
    assert manifest["continuations"][-1]["command"] == command
    assert manifest["resolved_config"]["load"] == source


def test_training_scenario_rejects_empty_variants():
    scenario = load_training_scenario(ROOT / "configs/training/scenarios/cld_pf_heptv2_default_50k.yaml")
    payload = scenario.model_dump()
    payload["variants"] = {}
    with pytest.raises(ValueError, match="at least one variant"):
        type(scenario).model_validate(payload)


SCENARIO = ROOT / "configs/training/scenarios/cld_pf_heptv2_hit_grouping_50k.yaml"
MULTI_PRODUCTION_SCENARIO = ROOT / "configs/training/scenarios/pf_fm_experts.yaml"
PLATFORMS = ROOT / "configs/training/platforms"


def _pileup_weighting_scenario():
    """pu0 and pu200 trained together, one group each; the variants differ only in the groups' step weights."""
    model = "pyg-colliderml-pu0pu200-groups-v1"
    weights = ["train_dataset.colliderml.pu0.weight", "train_dataset.colliderml.pu200.weight"]
    return TrainingScenario.model_validate(
        {
            "name": "colliderml_pileup_weighting",
            "production_name": "colliderml",
            "variants": {
                "unweighted": {"model_name": model},
                "w11": {"model_name": model, "overrides": dict(zip(weights, [1, 1]))},
                "w13": {"model_name": model, "overrides": dict(zip(weights, [1, 3]))},
            },
            "seeds": [12345],
            "training": {"global_batch_size": {"pu0": 768, "pu200": 64}, "parameters": {"num_steps": 20000}},
            "common_overrides": {
                "train_dataset.colliderml.pu0.batch_size": 12,
                "train_dataset.colliderml.pu200.batch_size": 1,
            },
            "allowed_variant_differences": weights,
        }
    )


def _train_groups(job):
    config = job.resolved_config
    return {
        name: (group.batch_size * config.gpu_batch_multiplier, group.weight) for name, group in config.train_dataset[config.dataset.value].items()
    }


def test_pileup_weighting_scenario_differs_only_in_step_weights():
    scenario = _pileup_weighting_scenario()
    jobs = resolve_scenario_jobs(
        scenario,
        PlatformProfile(name="test", gpus=8, data_dir="/tmp/data", experiments_dir="/tmp/experiments"),
        spec_file=ROOT / "particleflow_spec.yaml",
    )

    assert [job.variant_name for job in jobs] == ["unweighted", "w11", "w13"]
    assert {job.gpu_batch_multiplier for job in jobs} == {8}
    assert all(job.global_batch_size == {"pu0": 768, "pu200": 64} for job in jobs)
    assert all(job.per_gpu_batch_size == {"pu0": 96, "pu200": 8} for job in jobs)
    assert [_train_groups(job) for job in jobs] == [
        {"pu0": (96, None), "pu200": (8, None)},
        {"pu0": (96, 1.0), "pu200": (8, 1.0)},
        {"pu0": (96, 1.0), "pu200": (8, 3.0)},
    ]
    assert all(list(job.resolved_config.valid_dataset["colliderml"]) == ["pu0", "pu200"] for job in jobs)


@pytest.mark.parametrize(
    "global_batch_size, error",
    [
        (32, "different dataset batch sizes"),
        ({"pu0": 768}, "names groups"),
        ({"pu0": 384, "pu200": 64}, "one multiplier serves all groups"),
        ({"pu0": 768, "pu200": 68}, r"global_batch_size\[pu200\]=68 is not divisible"),
    ],
)
def test_per_group_global_batch_must_match_the_groups(global_batch_size, error):
    scenario = _pileup_weighting_scenario()
    platform = PlatformProfile(name="test", gpus=8, data_dir="/tmp/data", experiments_dir="/tmp/experiments")
    scenario.training.global_batch_size = global_batch_size
    with pytest.raises(ValueError, match=error):
        resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml")


def test_global_batch_size_cli_takes_one_value_or_one_per_group():
    assert _global_batch_size_arg("1536") == 1536
    assert _global_batch_size_arg("pu0=768, pu200=64") == {"pu0": 768, "pu200": 64}
    for bad in ("pu0=768,pu200", "big", "pu0=x"):
        with pytest.raises(argparse.ArgumentTypeError):
            _global_batch_size_arg(bad)
    platform = PlatformProfile(name="test", gpus=8, data_dir="/tmp/data", experiments_dir="/tmp/experiments")
    jobs = resolve_scenario_jobs(
        _pileup_weighting_scenario(),
        platform,
        spec_file=ROOT / "particleflow_spec.yaml",
        global_batch_size=_global_batch_size_arg("pu0=1536,pu200=128"),
    )
    assert {job.gpu_batch_multiplier for job in jobs} == {16}


@pytest.mark.parametrize("platform_name", ["local", "lumi_mi250x"])
def test_cms_backbone_scenario_pins_all_datasets_and_resolves_global_batch(platform_name):
    scenario = load_training_scenario(ROOT / "configs/training/scenarios/cms_backbone_comparison.yaml")
    platform = load_platform_profile(PLATFORMS / f"{platform_name}.yaml")
    platform.data_dir = "/tmp/cms-tfds"
    jobs = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml")

    assert [job.resolved_config.model.type.value for job in jobs] == ["attention", "heptv2"]
    for job in jobs:
        config = job.resolved_config
        assert config.dataset.value == "cms"
        assert config.model.output_mode.value == "elementwise"
        assert config.model.backbone.num_convs == 3
        assert config.pad_to_multiple_elements == 100
        assert config.seed == 12345
        assert job.global_batch_size == {"physical_pu": 96, "physical_nopu": 768}
        assert {name: batch * platform.gpus for name, batch in job.per_gpu_batch_size.items()} == job.global_batch_size
        assert config.num_steps == 320000
        assert config.lr == 0.0004 and config.lr_schedule.value == "cosinedecay"
        assert config.nvalid == 5000 and config.ntest == 512
        for datasets in (config.train_dataset["cms"], config.valid_dataset["cms"]):
            assert {name: dataset.batch_size for name, dataset in datasets.items()} == {"physical_pu": 1, "physical_nopu": 8}
            assert all(dataset.weight is None for dataset in datasets.values())
            assert sum(len(dataset.samples) for dataset in datasets.values()) == 6
            assert {sample.version for dataset in datasets.values() for sample in dataset.samples.values()} == {"2.8.0"}
            assert all(sample.splits == [str(i) for i in range(1, 11)] for dataset in datasets.values() for sample in dataset.samples.values())
        assert len(config.test_dataset) == 3
        assert {sample.version for sample in config.test_dataset.values()} == {"2.8.0"}
    from mlpf.conf import MLPFConfig

    default = MLPFConfig.from_spec(str(ROOT / "particleflow_spec.yaml"), "pyg-cms-v1", "cms_run3")
    attention = jobs[0].resolved_config.model.attention
    heptv2 = jobs[1].resolved_config.model.heptv2
    assert default.model.attention.num_heads == attention.num_heads == heptv2.num_heads == 16
    assert default.model.attention.head_dim == attention.head_dim == 32
    assert attention.num_heads * attention.head_dim == heptv2.embedding_dim == heptv2.width == 512
    assert attention.num_convs == heptv2.num_convs == 3
    assert attention.dropout_ff == attention.dropout_conv_id_ff == attention.dropout_conv_id_mha == heptv2.dropout_ff == 0.0
    assert jobs[1].resolved_config.model.heptv2.block_size == 100
    assert jobs[1].resolved_config.model.heptv2.deterministic_hashing


def test_platform_data_dir_mapping_requires_the_variant_production():
    scenario = load_training_scenario(MULTI_PRODUCTION_SCENARIO)
    platform = load_platform_profile(PLATFORMS / "local.yaml")
    platform.data_dir = {"cld": platform.data_dir["cld"]}

    with pytest.raises(ValueError, match="no data_dir for production '(clic|colliderml|idea)'"):
        resolve_scenario_jobs(
            scenario,
            platform,
            spec_file=ROOT / "particleflow_spec.yaml",
            global_batch_size=8,
        )

    platform.data_dir = "/tmp/shared_tfds"
    jobs = resolve_scenario_jobs(
        scenario,
        platform,
        spec_file=ROOT / "particleflow_spec.yaml",
        global_batch_size=8,
    )
    # one shared root serves every production (granularity-scan productions use subdirectories)
    assert all(job.data_dir.startswith("/tmp/shared_tfds") for job in jobs)
    assert "/tmp/shared_tfds" in {job.data_dir for job in jobs}


def test_cli_dry_run_routes_selected_variant_to_its_production_data(tmp_path, capsys):
    from mlpf.training_scenarios import main

    first_data = tmp_path / "first-production"
    selected_data = tmp_path / "selected-production"
    scenario_path = tmp_path / "scenario.yaml"
    platform_path = tmp_path / "platform.yaml"
    scenario_path.write_text(
        yaml.safe_dump(
            {
                "name": "production-routing",
                "production_name": "cld",
                "variants": {
                    "first": {"model_name": "pyg-cld-v1"},
                    "selected": {
                        "model_name": "pyg-clic-v1",
                        "production_name": "clic",
                    },
                },
                "seeds": [1],
                "training": {"global_batch_size": 8},
                # Detector productions legitimately differ throughout their
                # resolved data and model configuration. This test is about
                # CLI selection and routing, not cross-detector invariants.
                "allowed_variant_differences": [
                    "data_dir",
                    "dataset",
                    "enabled_test_datasets",
                    "input_dim",
                    "train_dataset",
                    "valid_dataset",
                    "test_dataset",
                    "model",
                ],
            }
        )
    )
    platform_path.write_text(
        yaml.safe_dump(
            {
                "name": "test-local",
                "gpus": 1,
                "data_dir": {
                    "cld": str(first_data),
                    "clic": str(selected_data),
                },
                "experiments_dir": str(tmp_path / "experiments"),
            }
        )
    )

    main(
        [
            "--scenario",
            str(scenario_path),
            "--platform",
            str(platform_path),
            "--spec-file",
            str(ROOT / "particleflow_spec.yaml"),
            "--global-batch-size",
            "8",
            "--variant",
            "selected",
            "--dry-run",
        ]
    )

    command = shlex.split(capsys.readouterr().out)
    assert command[command.index("--production-name") + 1] == "clic"
    assert command[command.index("--data-dir") + 1] == str(selected_data)
    assert str(first_data) not in command


def test_variant_invariant_check_rejects_unapproved_difference():
    scenario = load_training_scenario(SCENARIO)
    platform = load_platform_profile(PLATFORMS / "local.yaml")
    jobs = resolve_scenario_jobs(
        scenario,
        platform,
        spec_file=ROOT / "particleflow_spec.yaml",
        global_batch_size=8,
    )
    bad_jobs = deepcopy(jobs)
    bad_jobs[1].resolved_config.lr *= 2

    with pytest.raises(ValueError, match="variants differ.*lr"):
        validate_variant_invariants(bad_jobs, scenario.allowed_variant_differences)


def test_global_batch_must_be_divisible_by_hardware_layout():
    scenario = load_training_scenario(SCENARIO)
    platform = PlatformProfile(name="test", gpus=4, data_dir="/tmp/data", experiments_dir="/tmp/experiments")

    with pytest.raises(ValueError, match="global_batch_size=130 is not divisible"):
        resolve_scenario_jobs(
            scenario,
            platform,
            spec_file=ROOT / "particleflow_spec.yaml",
            global_batch_size=130,
        )


def test_scenario_and_platform_reject_misplaced_settings():
    with pytest.raises(ValueError, match="derived keys"):
        ScenarioTraining(
            global_batch_size=8,
            parameters={"gpu_batch_multiplier": 8},
        )

    with pytest.raises(ValueError, match="runtime-specific"):
        PlatformProfile(
            name="bad",
            gpus=1,
            data_dir="/tmp/data",
            experiments_dir="/tmp/experiments",
            runtime_overrides={"lr": 0.1},
        )

    with pytest.raises(ValueError, match="derived keys"):
        ScenarioVariant(
            model_name="pyg-cld-hits-heptv2-set-v1",
            overrides={"seed": 17},
        )


def test_cli_seed_replaces_scenario_seed_for_task_selection(capsys):
    from mlpf.training_scenarios import main

    main(
        [
            "--scenario",
            str(SCENARIO),
            "--platform",
            str(PLATFORMS / "local.yaml"),
            "--spec-file",
            str(ROOT / "particleflow_spec.yaml"),
            "--global-batch-size",
            "8",
            "--seed",
            "17",
            "--task-index",
            "1",
            "--dry-run",
        ]
    )

    command = capsys.readouterr().out
    assert "--seed 17" in command
    scenario = load_training_scenario(SCENARIO)
    selected = list(scenario.variants.values())[1]
    assert f"--model-name {selected.model_name}" in command


def test_experiments_are_grouped_under_the_scenario_directory():
    scenario = load_training_scenario(SCENARIO)
    platform = load_platform_profile(PLATFORMS / "local.yaml")
    job = resolve_scenario_jobs(
        scenario,
        platform,
        spec_file=ROOT / "particleflow_spec.yaml",
        global_batch_size=8,
    )[0]

    path = _experiment_path(platform, job, timestamp="TIMESTAMP")

    assert path == Path(platform.experiments_dir) / scenario.name / f"{job.variant_name}_seed{job.seed}_TIMESTAMP"


def test_continuation_chooses_most_advanced_compatible_checkpoint(tmp_path):
    scenario = load_training_scenario(SCENARIO)
    platform = load_platform_profile(PLATFORMS / "local.yaml")
    platform.experiments_dir = str(tmp_path)
    job = resolve_scenario_jobs(
        scenario,
        platform,
        spec_file=ROOT / "particleflow_spec.yaml",
        global_batch_size=8,
    )[0]

    for suffix, step in [("older", 10000), ("newer", 5000), ("best", 15000), ("different_limit", 20000)]:
        run_dir = tmp_path / scenario.name / f"{job.variant_name}_seed{job.seed}_{suffix}"
        (run_dir / "checkpoints").mkdir(parents=True)
        manifest = {
            "job": job.model_dump(mode="json", exclude={"resolved_config"}),
            "resolved_config": job.resolved_config.model_dump(mode="json"),
        }
        if suffix == "best":
            del manifest["resolved_config"]["validation_particle_metrics_max_events"]
            del manifest["resolved_config"]["train_fraction"]
            del manifest["resolved_config"]["checkpoint_keep"]
            del manifest["resolved_config"]["checkpoint_steps"]
            del manifest["resolved_config"]["valid_test_split"]
            del manifest["resolved_config"]["test_freq"]
            del manifest["resolved_config"]["model"]["attention"]["width"]
            del manifest["resolved_config"]["model"]["attention"]["ffn_dim"]
            for section in ("train_dataset", "valid_dataset"):
                for groups in (manifest["resolved_config"][section] or {}).values():
                    for group in groups.values():
                        del group["train_fraction"]
            manifest["resolved_config"]["prefetch_factor"] = job.resolved_config.prefetch_factor + 1
        if suffix == "different_limit":
            manifest["resolved_config"]["validation_particle_metrics_max_events"] = 0
        (run_dir / "scenario-manifest.json").write_text(json.dumps(manifest))
        (run_dir / "checkpoints" / f"checkpoint-{step}.pth").touch()

    continuation = find_scenario_continuation(job, platform)

    assert continuation.step == 15000
    assert continuation.checkpoint.name == "checkpoint-15000.pth"
    assert continuation.experiment_dir.name.endswith("_best")


@pytest.mark.parametrize("python_command", [["python3"], ["uv", "run", "python3"]])
def test_pipeline_command_uses_platform_python_environment(python_command):
    from mlpf.training_scenarios import _pipeline_command

    scenario = load_training_scenario(SCENARIO)
    platform = load_platform_profile(PLATFORMS / "local.yaml")
    platform.python_command = python_command
    job = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / scenario.spec_file, global_batch_size=8)[0]
    command = _pipeline_command(job, scenario, platform, ROOT / scenario.spec_file, Path("experiment"))
    assert command[: len(python_command) + 1] == [*python_command, "-u"]


@pytest.mark.parametrize(
    "environment,requested,valid",
    [
        ({"SLURM_GPUS_PER_TASK": "1", "SLURM_GPUS_ON_NODE": "8", "SLURM_GPUS_PER_NODE": "8"}, 1, True),
        ({"SLURM_GPUS_PER_TASK": "1", "SLURM_GPUS_ON_NODE": "8"}, 8, False),
        ({"SLURM_GPUS_ON_NODE": "8"}, 1, True),
        ({"SLURM_GPUS_PER_NODE": "8"}, 1, True),
        ({"SLURM_GPUS_PER_TASK": "8", "SLURM_GPUS_ON_NODE": "8"}, 8, True),
        ({"SLURM_GPUS_ON_NODE": "1"}, 8, False),
        ({"SLURM_GPUS_PER_TASK": "mi250:1", "SLURM_GPUS_ON_NODE": "8"}, 8, False),
        ({"SLURM_GPUS_PER_NODE": "a100:1,h100:1"}, 2, True),
        ({}, 1, True),
    ],
)
def test_slurm_allocation_validates_task_capacity(monkeypatch, environment, requested, valid):
    from mlpf.training_scenarios import _validate_slurm_allocation

    for variable in ("SLURM_GPUS_PER_TASK", "SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE"):
        monkeypatch.delenv(variable, raising=False)
    for variable, value in environment.items():
        monkeypatch.setenv(variable, value)
    profile = load_platform_profile(PLATFORMS / "lumi_mi250x.yaml")
    profile.gpus = requested
    if valid:
        _validate_slurm_allocation(profile)
    else:
        with pytest.raises(ValueError, match="Slurm allocated"):
            _validate_slurm_allocation(profile)


@pytest.mark.parametrize("scenario_path", sorted((ROOT / "configs/training/scenarios").glob("*.yaml")), ids=lambda path: path.stem)
def test_shipped_scenarios_resolve(scenario_path):
    """Recipes may change, but must still produce valid jobs and satisfy their declared invariants."""
    scenario = load_training_scenario(scenario_path)
    platform = PlatformProfile(name="test", gpus=1, data_dir="/tmp/data", experiments_dir="/tmp/experiments")
    if any(variant.layouts for variant in scenario.variants.values()):
        platform = load_platform_profile(PLATFORMS / "flatiron_h100.yaml")
    jobs = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / scenario.spec_file)
    assert [(job.seed, job.variant_name) for job in jobs] == [(seed, variant) for seed in scenario.seeds for variant in scenario.variants]


@pytest.mark.parametrize(
    "scenario_name,layout",
    [
        (
            "key4hep_full_inputs_100k",
            {
                "cld_hits": (4, 8, 1, 32),
                "cld_track_calohit": (4, 8, 1, 32),
                "cld_track_cluster": (1, 32, 1, 32),
                "clic_hits": (4, 8, 1, 32),
                "clic_track_calohit": (4, 8, 1, 32),
                "clic_track_cluster": (1, 32, 1, 32),
                "idea_hits": (4, 2, 1, 8),
                "idea_track_calohit": (4, 3, 1, 12),
                "idea_track_cluster": (4, 8, 1, 32),
                "ild_hits": (4, 4, 1, 16),
                "ild_track_calohit": (4, 8, 1, 32),
                "ild_track_cluster": (1, 32, 1, 32),
            },
        ),
        (
            "colliderml_full_inputs_100k",
            {
                "colliderml_hits": (4, 1, 1, 4),
                "colliderml_track_calohit": (4, 2, 1, 8),
                "colliderml_track_cluster": (1, 32, 1, 32),
            },
        ),
    ],
)
@pytest.mark.parametrize("platform_name,default_workers", [("flatiron_h100", 6), ("lumi_mi250x", 2)])
def test_full_inputs_layout_and_evaluation_cadence(scenario_name, layout, platform_name, default_workers):
    scenario = load_training_scenario(ROOT / f"configs/training/scenarios/{scenario_name}.yaml")
    platform = load_platform_profile(PLATFORMS / f"{platform_name}.yaml")
    jobs = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml")
    if scenario_name == "key4hep_full_inputs_100k" and platform_name == "lumi_mi250x":
        layout = {
            **layout,
            **{variant: (8, 4, 1, 32) for variant in ("cld_hits", "cld_track_calohit", "clic_hits", "clic_track_calohit")},
            "ild_hits": (8, 2, 1, 16),
        }

    expected_elements = {
        "hits": ["hit_tracker", "hit_calo"],
        "track_calohit": ["track", "hit_calo"],
        "track_cluster": ["track", "cluster"],
    }
    jobs_by_name = {job.variant_name: job for job in jobs}
    assert {
        job.variant_name: (job.resolved_config.gpus, job.per_gpu_batch_size, job.gradient_accumulation_steps, job.global_batch_size) for job in jobs
    } == {**layout, **{f"{name}_attention": batch for name, batch in layout.items()}}
    for name in layout:
        hept, attention = jobs_by_name[name], jobs_by_name[f"{name}_attention"]
        assert hept.layout == attention.layout
        assert hept.resolved_config.model.type is ModelType.HEPTV2
        assert attention.resolved_config.model.type is ModelType.ATTENTION
        validate_variant_invariants([hept, attention], ["conv_type", "model.type", "model.attention"])
    for job in jobs:
        config = job.resolved_config
        assert config.normalize_effective_batch
        assert config.gradient_accumulation_steps == job.gradient_accumulation_steps == 1
        assert config.device_microbatch_policy is None
        assert config.gpu_requirement.backend == platform.gpu_hardware.backend
        assert config.gpu_requirement.min_vram_gib == job.layout.min_vram_gib_per_gpu
        assert job.global_batch_size == config.gpus * job.per_gpu_batch_size
        assert not config.model.heptv2.activation_checkpointing
        decoder = config.model.set_decoder
        assert not decoder.hit_grouping_checkpointing
        assert decoder.tracker_overlap_loss_weight == decoder.tracker_geometry_loss_weight == decoder.tracker_curvature_loss_weight == 0
        assert config.val_freq == config.checkpoint_freq == 1000
        assert config.test_freq == 5000
        assert config.lr == 0.001
        input_variant = job.variant_name.removesuffix("_attention")
        assert config.full_elements == expected_elements[input_variant.split("_", 1)[1]]
        assert config.model.hit_feature_engineering.enabled == (not input_variant.endswith("_track_cluster"))
        assert config.num_workers == (4 if input_variant in {"ild_track_cluster", "colliderml_track_cluster"} else default_workers)
        assert config.model.backbone.num_convs == 6
        if config.model.type is ModelType.ATTENTION:
            assert config.model.attention.attention_type is AttentionType.FLASH
            assert config.model.attention.use_flash_attn_varlen == (platform_name == "lumi_mi250x")
            assert (config.model.attention.num_heads, config.model.attention.head_dim) == (16, 32)
        else:
            assert (config.model.heptv2.num_heads, config.model.heptv2.embedding_dim) == (16, 32 * 16)

    with pytest.raises(ValueError, match="test_freq must be a multiple"):
        resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml", extra_overrides={"test_freq": 4500})


@pytest.mark.parametrize("scenario_name", ["key4hep_full_inputs_100k", "colliderml_full_inputs_100k"])
def test_full_inputs_backbones_match_parameter_counts(scenario_name):
    from mlpf.model.mlpf import MLPF, count_parameters

    scenario = load_training_scenario(ROOT / f"configs/training/scenarios/{scenario_name}.yaml")
    platform = load_platform_profile(PLATFORMS / "flatiron_h100.yaml")
    jobs = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml")

    def counts(config):
        model = MLPF(config)
        return tuple(count_parameters(module) for module in (model.backbone, model.nn0, model.set_decoder, model))

    jobs_by_name = {job.variant_name: job for job in jobs}
    for job in jobs:
        if job.resolved_config.model.type is ModelType.HEPTV2:
            hept = counts(job.resolved_config)
            attention = counts(jobs_by_name[f"{job.variant_name}_attention"].resolved_config)
            assert attention[1:3] == hept[1:3]  # identical encoder and decoder sizes
            assert attention[0] == pytest.approx(hept[0], rel=0.005)
            assert attention[3] == pytest.approx(hept[3], rel=0.005)


@pytest.fixture
def explicit_layout_scenario():
    return {
        "name": "explicit_layout",
        "production_name": "cld",
        "seeds": [1],
        "training": {},
        "variants": {
            "cld": {
                "model_name": "pyg-cld-v1",
                "layouts": {
                    "flatiron_h100": {"gpus": 4, "batch_size_per_gpu": 8, "min_vram_gib_per_gpu": 75},
                    "lumi_mi250x": {"gpus": 8, "batch_size_per_gpu": 4, "min_vram_gib_per_gpu": 60},
                    "single_test": {"gpus": 1, "batch_size_per_gpu": 8, "accumulation_steps": 4},
                },
            }
        },
    }


def test_layouts_reject_effective_batch_changes(explicit_layout_scenario):
    explicit_layout_scenario["variants"]["cld"]["layouts"]["lumi_mi250x"]["batch_size_per_gpu"] = 3
    with pytest.raises(ValueError, match="same effective batch"):
        TrainingScenario.model_validate(explicit_layout_scenario)


def test_layouts_reject_unavailable_hardware_and_overrides(explicit_layout_scenario):
    scenario = TrainingScenario.model_validate(explicit_layout_scenario)
    h100 = load_platform_profile(PLATFORMS / "flatiron_h100.yaml")
    tiny = h100.model_copy(update={"gpus": 1})
    insufficient_vram = h100.model_copy(update={"gpu_hardware": h100.gpu_hardware.model_copy(update={"min_vram_gib": 64})})
    with pytest.raises(ValueError, match="requests 4 GPUs.*advertises 1"):
        resolve_scenario_jobs(scenario, tiny)
    with pytest.raises(ValueError, match="requires 75 GiB.*64"):
        resolve_scenario_jobs(scenario, insufficient_vram)
    with pytest.raises(ValueError, match="no layout for platform"):
        resolve_scenario_jobs(scenario, h100.model_copy(update={"name": "unqualified"}))
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_scenario_jobs(scenario, h100, microbatch_size_per_gpu=4)


def test_layouts_allow_explicit_accumulation(explicit_layout_scenario):
    scenario = TrainingScenario.model_validate(explicit_layout_scenario)
    platform = PlatformProfile(name="single_test", gpus=1, data_dir="/tmp/data", experiments_dir="/tmp")
    [job] = resolve_scenario_jobs(scenario, platform)
    assert (job.per_gpu_batch_size, job.gradient_accumulation_steps, job.global_batch_size) == (8, 4, 32)
    assert job.resolved_config.device_microbatch_policy is None


def test_finetuning_scenario_requires_source_checkpoint_before_starting(tmp_path):
    from mlpf.training_scenarios import run_scenario_job

    scenario = load_training_scenario(ROOT / "configs/training/scenarios/pf_fm_finetuning.yaml")
    scenario.training.parameters["load"] = None
    platform = PlatformProfile(name="test", gpus=1, data_dir="/tmp/data", experiments_dir=str(tmp_path))
    spec_file = ROOT / scenario.spec_file
    job = resolve_scenario_jobs(scenario, platform, spec_file=spec_file)[0]
    run_scenario_job(job, scenario, platform, spec_file, dry_run=True)
    with pytest.raises(ValueError, match="requires a source checkpoint"):
        run_scenario_job(job, scenario, platform, spec_file)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("gpus", [1, 2, 4, 8])
@pytest.mark.parametrize("global_batch_size", [32, 96])
def test_global_batch_is_distributed_across_gpus(gpus, global_batch_size):
    scenario = TrainingScenario(
        name="batch-test",
        production_name="cld",
        variants={"baseline": ScenarioVariant(model_name="pyg-cld-v1")},
        seeds=[17],
        training=ScenarioTraining(global_batch_size=global_batch_size),
    )
    platform = PlatformProfile(name="test", gpus=gpus, data_dir="/tmp/data", experiments_dir="/tmp/experiments")
    job = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / scenario.spec_file)[0]
    config = job.resolved_config
    assert job.global_batch_size == global_batch_size
    assert job.per_gpu_batch_size * gpus == global_batch_size
    assert config.gpus == gpus
    assert config.gpu_batch_multiplier == job.gpu_batch_multiplier
    for group in config.train_dataset[config.dataset.value].values():
        assert group.batch_size * job.gpu_batch_multiplier == job.per_gpu_batch_size


def test_variant_global_batch_replaces_the_scenario_batch_and_yields_to_the_cli():
    scenario = TrainingScenario(
        name="batch-test",
        production_name="cld",
        variants={
            "default": ScenarioVariant(model_name="pyg-cld-v1"),
            "own": ScenarioVariant(model_name="pyg-cld-v1", global_batch_size=64),
        },
        seeds=[17],
        training=ScenarioTraining(global_batch_size=128),
    )
    platform = PlatformProfile(name="test", gpus=8, data_dir="/tmp/data", experiments_dir="/tmp/experiments")

    def resolve(**kwargs):
        return {
            job.variant_name: (job.global_batch_size, job.per_gpu_batch_size)
            for job in resolve_scenario_jobs(scenario, platform, spec_file=ROOT / scenario.spec_file, **kwargs)
        }

    assert resolve() == {"default": (128, 16), "own": (64, 8)}
    assert resolve(global_batch_size=32) == {"default": (32, 4), "own": (32, 4)}


def test_release_checkpoint_scenario_trains_a_fixed_onecycle_budget_per_detector():
    scenario = load_training_scenario(ROOT / "configs/training/scenarios/release_checkpoints.yaml")
    platform = load_platform_profile(PLATFORMS / "lumi_mi250x.yaml")
    jobs = {job.variant_name: job for job in resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml")}

    # Track/cluster models use both backbones; hit models are HEPTv2-only on the full datasets.
    expected = [
        f"{detector}_{inputs}_{backbone}"
        for detector in ("cld", "clic", "colliderml", "idea")
        for inputs in (("pf", "hits") if detector in ("cld", "clic") else ("pf",))
        for backbone in (("attention", "heptv2") if inputs == "pf" else ("heptv2",))
    ]
    assert list(jobs) == expected + ["cms_attention", "cms_heptv2"]
    for name, job in jobs.items():
        config = job.resolved_config
        backbone = name.rsplit("_", 1)[1]
        assert config.model.type.value == backbone
        assert config.num_steps == 100000 and config.lr_schedule.value == "onecycle" and config.patience >= config.num_steps // config.val_freq
        # Telemetry from the background sampler only, without timing events inside the step.
        assert config.benchmark.enabled and config.benchmark.gpu_timing_interval == 0
        # Input normalization applies to every track/cluster model; hit models do not support it.
        assert config.model.input_normalization == ("_hits_" not in name)

    for name, job in jobs.items():
        if not name.startswith("cms"):
            expected_batch = 16 if name.startswith("idea") else 128
            expected_lr = 0.0005 if name.startswith("idea") or name == "colliderml_pf_attention" else 0.001
            assert job.global_batch_size == expected_batch and job.resolved_config.lr == expected_lr
            assert job.resolved_config.gpus == (1 if "_pf_" in name else platform.gpus)
    assert jobs["cld_hits_heptv2"].resolved_config.model.set_decoder.num_slots == 256

    for backbone in ("attention", "heptv2"):
        cms = jobs[f"cms_{backbone}"]
        config = cms.resolved_config
        assert cms.global_batch_size == {"physical_pu": 96, "physical_nopu": 768} and cms.per_gpu_batch_size == {
            "physical_pu": 12,
            "physical_nopu": 96,
        }
        assert config.lr == 0.0004 and config.model.backbone.num_convs == 3
        width = config.model.heptv2.width if backbone == "heptv2" else config.model.attention.num_heads * config.model.attention.head_dim
        assert width == 512
        versions = {sample.version for group in config.train_dataset["cms"].values() for sample in group.samples.values()}
        versions |= {sample.version for group in config.valid_dataset["cms"].values() for sample in group.samples.values()}
        versions |= {sample.version for sample in config.test_dataset.values()}
        assert versions == {"2.8.0"}


def test_override_precedence():
    scenario = TrainingScenario(
        name="override-test",
        production_name="cld",
        variants={"baseline": ScenarioVariant(model_name="pyg-cld-v1", overrides={"lr": 0.003})},
        seeds=[17],
        training=ScenarioTraining(global_batch_size=32, parameters={"lr": 0.001}),
        common_overrides={"lr": 0.002},
    )
    platform = PlatformProfile(name="test", gpus=2, data_dir="/tmp/data", experiments_dir="/tmp/experiments")

    def resolve(**kwargs):
        return resolve_scenario_jobs(scenario, platform, spec_file=ROOT / scenario.spec_file, **kwargs)[0]

    assert resolve().resolved_config.lr == 0.003
    assert resolve(extra_overrides={"lr": 0.004}).resolved_config.lr == 0.004
    scenario.variants["baseline"].overrides.clear()
    assert resolve().resolved_config.lr == 0.002
    scenario.common_overrides.clear()
    assert resolve().resolved_config.lr == 0.001


@pytest.mark.parametrize("profile_path", sorted(PLATFORMS.glob("*.yaml")), ids=lambda path: path.stem)
def test_shipped_platform_profiles_load(profile_path):
    load_platform_profile(profile_path)


def test_worker_validates_selected_variant_gpu_allocation(monkeypatch):
    import mlpf.training_scenarios as runner

    scenario = TrainingScenario(
        name="allocation-test",
        production_name="cld",
        variants={"single": ScenarioVariant(model_name="pyg-cld-v1", gpus=1), "multi": ScenarioVariant(model_name="pyg-cld-v1")},
        seeds=[17],
        training=ScenarioTraining(global_batch_size=32),
    )
    platform = PlatformProfile(name="test", gpus=4, data_dir="/tmp/data", experiments_dir="/tmp/experiments")
    executed = []
    for variable in ("SLURM_GPUS_PER_TASK", "SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("SLURM_GPUS_PER_NODE", "1")
    monkeypatch.setattr(runner, "load_training_scenario", lambda path: scenario)
    monkeypatch.setattr(runner, "load_platform_profile", lambda path: platform)
    monkeypatch.setattr(runner, "run_scenario_job", lambda job, *args, **kwargs: executed.append(job))
    args = ["--scenario", "scenario.yaml", "--platform", "profile.yaml", "--spec-file", str(ROOT / scenario.spec_file), "--task-index", "0"]
    runner.main(args)
    assert len(executed) == 1
    assert executed[0].resolved_config.gpus == 1
    args[-1] = "1"
    with pytest.raises(ValueError, match="Slurm allocated 1"):
        runner.main(args)
    assert len(executed) == 1


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("cld_edm_ttbar_pf", "cld"),
        ("clic_edm_qq_pf", "clic"),
        ("clic_edm_qq_full", "clic_hits"),
        ("colliderml_ttbar_nopu_pf", "colliderml"),
        ("cms_pf_ttbar", "cms"),
        ("unrecognized_sample", "cld"),
    ],
)
def test_dataset_for_sample_follows_the_sample_detector(sample, expected):
    from mlpf.conf import Dataset, dataset_for_sample

    assert dataset_for_sample(sample, Dataset.CLD).value == expected


def test_feature_bag_scenario_differs_only_in_the_feature_bag():
    scenario = load_training_scenario(ROOT / "configs/training/scenarios/cld_clic_colliderml_feature_bag.yaml")
    platform = load_platform_profile(PLATFORMS / "flatiron_h100.yaml")

    jobs = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml")

    assert [job.variant_name for job in jobs] == ["feature_bag", "no_feature_bag"]
    assert [job.resolved_config.model.feature_bag for job in jobs] == [True, False]
    for job in jobs:
        config = job.resolved_config
        assert config.model.input_normalization
        # Each detector's samples come from that detector's platform data_dir.
        assert config.data_dir == {name: platform.data_dir[name] for name in ("cld", "clic", "colliderml")}
        assert config.data_dir_for("colliderml_ttbar_nopu_pf") == platform.data_dir["colliderml"]
        spec = yaml.safe_load((ROOT / "particleflow_spec.yaml").read_text())
        samples = {name: spec["models"][job.model_name]["train_datasets"][name]["samples"] for name in ("cld", "clic", "colliderml")}
        assert config.dataset_versions() == {name: group[0]["version"] for name, group in samples.items()}
        # Each detector gets the same share of the training steps.
        assert {name: group.weight for name, group in config.train_dataset["cld"].items()} == {"cld": 1.0, "clic": 1.0, "colliderml": 1.0}
    reference, candidate = (job.resolved_config.model_dump(mode="json") for job in jobs)
    candidate["model"]["feature_bag"] = True
    assert candidate == reference


def test_joint_production_passes_one_data_dir_per_detector_to_the_pipeline(tmp_path):
    scenario = load_training_scenario(ROOT / "configs/training/scenarios/cld_clic_colliderml_feature_bag.yaml")
    platform = PlatformProfile(
        name="test", gpus=1, data_dir={"cld": "/d/cld", "clic": "/d/clic", "colliderml": "/d/cml"}, experiments_dir=str(tmp_path)
    )
    job = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml")[0]

    command = _pipeline_command(job, scenario, platform, ROOT / "particleflow_spec.yaml", tmp_path)
    data_dir_args = [command[i + 1] for i, arg in enumerate(command) if arg == "--data-dir"]
    assert data_dir_args == ["cld=/d/cld", "clic=/d/clic", "colliderml=/d/cml"]
    # The pipeline reads them back into the same mapping.
    assert parse_data_dir(data_dir_args) == job.resolved_config.data_dir == {"cld": "/d/cld", "clic": "/d/clic", "colliderml": "/d/cml"}


def test_joint_production_needs_every_detector_on_the_platform(tmp_path):
    scenario = load_training_scenario(ROOT / "configs/training/scenarios/cld_clic_colliderml_feature_bag.yaml")
    platform = PlatformProfile(name="test", gpus=1, data_dir={"cld": "/d/cld", "clic": "/d/clic"}, experiments_dir=str(tmp_path))
    with pytest.raises(ValueError, match="no data_dir for production 'colliderml'"):
        resolve_scenario_jobs(scenario, platform, spec_file=ROOT / "particleflow_spec.yaml")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (None, None),
        (["/data/tfds"], "/data/tfds"),
        (["cld=/a", "colliderml=/b"], {"cld": "/a", "colliderml": "/b"}),
    ],
)
def test_parse_data_dir(values, expected):
    assert parse_data_dir(values) == expected


def test_parse_data_dir_rejects_a_path_mixed_with_per_detector_entries():
    with pytest.raises(ValueError, match="SOURCE=PATH"):
        parse_data_dir(["/data/tfds", "cld=/a"])


def test_config_rejects_a_data_dir_map_without_a_sample_detector():
    from mlpf.conf import MLPFConfig

    config = {
        "dataset": "cld",
        "data_dir": {"cld": "/a"},
        "model": {"type": "attention"},
        "conv_type": "attention",
        "test_dataset": {"cld_edm_ttbar_pf": {"version": "3.3.0"}, "colliderml_ttbar_nopu_pf": {"version": "1.5.0"}},
    }
    with pytest.raises(ValueError, match="not for the samples \\['colliderml_ttbar_nopu_pf'\\]"):
        MLPFConfig.model_validate(config)
    config["data_dir"]["colliderml"] = "/b"
    assert MLPFConfig.model_validate(config).data_dir_for("colliderml_ttbar_nopu_pf") == "/b"
