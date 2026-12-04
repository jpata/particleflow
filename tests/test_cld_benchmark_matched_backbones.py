from pathlib import Path

import pytest

from mlpf.model.mlpf import MLPF
from mlpf.training_scenarios import load_platform_profile, load_training_scenario, resolve_scenario_jobs


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "training"


@pytest.mark.parametrize(
    ("scenario_name", "prefix"),
    [("cld_arrhenius_equal_events", "gh200"), ("cld_hits_equal_exposure", "gpu")],
)
def test_equal_exposure_backbones_are_parameter_matched(monkeypatch, scenario_name, prefix):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MLPF_CLD_DATA_DIR", "/tmp/example-tfds")
    monkeypatch.setenv("ARRHENIUS_WORK_DIR", "/tmp/example-work")

    scenario = load_training_scenario(CONFIG / "scenarios" / (scenario_name + ".yaml"))
    platform = load_platform_profile(CONFIG / "platforms" / "arrhenius_gh200.yaml")
    jobs = {job.variant_name: job for job in resolve_scenario_jobs(scenario, platform)}
    hept = jobs[f"{prefix}_1"].resolved_config
    attn = jobs[f"attention_{prefix}_1"].resolved_config
    expected_samples = {"cld_edm_ttbar_full", "cld_edm_qq_full", "cld_edm_ww_fullhad_full"}
    expected_configs = [str(n) for n in range(1, 11)]
    for cfg in (hept, attn):
        assert cfg.nvalid is None and cfg.val_freq == cfg.num_steps
        assert cfg.gpus * 8 * cfg.num_steps == 160000
        assert cfg.gpus * 8 * cfg.checkpoint_freq == 80000
        assert not cfg.enabled_test_datasets
        for dataset in (cfg.train_dataset, cfg.valid_dataset):
            samples = dataset["cld_hits"]["physical"].samples
            assert set(samples) == expected_samples
            assert all(sample.splits == expected_configs for sample in samples.values())

    assert hept.model.set_decoder == attn.model.set_decoder
    assert hept.model.hit_feature_engineering == attn.model.hit_feature_engineering
    assert hept.model.backbone.num_convs == attn.model.backbone.num_convs == 6
    assert hept.model.heptv2.num_heads == attn.model.attention.num_heads == 16
    assert hept.model.heptv2.embedding_dim // 16 == attn.model.attention.head_dim == 32

    def count(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    hept_model = MLPF(hept)
    attn_model = MLPF(attn)
    hept_backbone, attn_backbone = count(hept_model.backbone), count(attn_model.backbone)
    assert hept_backbone == pytest.approx(attn_backbone, rel=0.005)
    assert count(hept_model) - hept_backbone == count(attn_model) - attn_backbone
