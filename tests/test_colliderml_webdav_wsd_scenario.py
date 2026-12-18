from pathlib import Path

import yaml

from mlpf.conf import Dataset, DatasetSamplerMode, LRSchedule, WSDScheduleConfig
from mlpf.training_scenarios import load_platform_profile, load_training_scenario, resolve_scenario_jobs
from mlpf.training_submission import slurm_resource_args

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "configs/training/scenarios/colliderml_pu0_hits_webdav_wsd_100k.yaml"
PLATFORM = ROOT / "configs/training/platforms/arrhenius_gh200_webdav_4gpu.yaml"


def test_colliderml_webdav_wsd_uses_the_same_recipe_for_all_peak_lrs(monkeypatch, tmp_path):
    monkeypatch.setenv("ARRHENIUS_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("MLPF_COLLIDERML_DATA_DIR", str(tmp_path / "tfds"))
    scenario = load_training_scenario(SCENARIO)
    platform = load_platform_profile(PLATFORM)
    jobs = resolve_scenario_jobs(scenario, platform, spec_file=ROOT / scenario.spec_file)
    recipe = yaml.safe_load((ROOT / scenario.spec_file).read_text())["models"][jobs[0].model_name]
    recipe_version = recipe["test_datasets"][0]["version"]

    assert [job.resolved_config.lr for job in jobs] == [0.00025, 0.0005, 0.001, 0.002, 0.004]
    assert len({job.seed for job in jobs}) == 1
    for job in jobs:
        config = job.resolved_config
        assert config.dataset == Dataset.COLLIDERML_HITS
        assert config.full_elements == ["hit_tracker", "hit_calo"]
        assert config.model.heptv2.activation_checkpointing
        assert config.model.set_decoder.num_slots == 768
        assert config.gpus == job.global_batch_size == 4
        assert job.per_gpu_batch_size == 1
        assert config.data_dir == str(tmp_path / "tfds")
        assert config.sampler_mode == DatasetSamplerMode.SEQUENTIAL_STREAM
        assert config.train_webdav_url.endswith("/tfds/colliderml")
        assert config.ntrain is None and config.train_fraction == 1.0
        train = config.train_dataset[config.dataset.value]["physical"].samples
        valid = config.valid_dataset[config.dataset.value]["physical"].samples
        assert list(train) == list(valid) == ["colliderml_ttbar_full"]
        assert train["colliderml_ttbar_full"].version == valid["colliderml_ttbar_full"].version == recipe_version
        assert train["colliderml_ttbar_full"].splits == [str(i) for i in range(1, 11)]
        assert valid["colliderml_ttbar_full"].splits == ["1"]
        assert config.test_dataset["colliderml_ttbar_full"].version == recipe_version
        assert config.nvalid == 1024
        assert not config.valid_test_split
        assert config.num_steps == config.val_freq == 100_000
        assert config.checkpoint_freq == 1000
        assert config.checkpoint_keep == 1
        assert config.validation_test_mode == "disabled"
        assert config.lr_schedule == LRSchedule.WSD
        wsd = WSDScheduleConfig(**config.lr_schedule_config["wsd"])
        assert wsd.warmup_steps == 5000
        assert wsd.num_decay_steps(config.num_steps) == 20_000
        assert wsd.min_lr_ratio == 0.0


def test_colliderml_webdav_wsd_slurm_resources(monkeypatch, tmp_path):
    monkeypatch.setenv("ARRHENIUS_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("MLPF_COLLIDERML_DATA_DIR", str(tmp_path / "tfds"))
    platform = load_platform_profile(PLATFORM)
    assert platform.gpus == 4
    command = slurm_resource_args(platform.slurm, platform.gpus)
    for flag, value in {
        "--nodes": "1",
        "--ntasks-per-node": "1",
        "--gpus-per-node": "4",
        "--time": "1-00:00:00",
    }.items():
        assert command[command.index(flag) + 1] == value
