import json
from types import SimpleNamespace

import pytest
import torch

from mlpf.conf import Y_FEATURES
from mlpf.model.utils import unpack_target
from scripts.training import reevaluate_manifest as replay
from scripts.training.plan_shared_truth_replay import completed_runs
from scripts.training.reevaluate_manifest import evaluation_ranks, selected_checkpoints, shared_validation_scores


def test_checkpoint_selection_requires_every_requested_step(tmp_path):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for name in ("checkpoint-1000.pth", "checkpoint-10000.pth", "checkpoint-20000.pth", "best.pth"):
        (folder / name).touch()
    assert [step for step, _ in selected_checkpoints(tmp_path, 20000, 10000)] == [10000, 20000]
    with pytest.raises(FileNotFoundError, match="30000"):
        selected_checkpoints(tmp_path, 30000, 10000)


def test_replay_shards_do_not_pad_or_omit_events():
    indices = [event for rank in range(4) for event in evaluation_ranks(rank, 4, 11)]
    assert sorted(indices) == list(evaluation_ranks("cpu", 1, 11))


def test_shared_validation_scores_use_saved_truth_and_report_support():
    truth = torch.zeros(1, 2, len(Y_FEATURES))
    truth[0, 0, :7] = torch.tensor([1, 1, 40, 0.2, 0, 1, 45])
    config = SimpleNamespace(num_classes=6, validation_diagnostics_batches=0)
    batch = SimpleNamespace(
        X=torch.zeros(1, 2, 1), mask=torch.ones(1, 2, dtype=torch.bool), source_id=None, ytarget_particles=truth, sample_names=["example_full"]
    )
    batch.to = lambda *_args, **_kwargs: batch
    model = SimpleNamespace(predict_particles=lambda *_args, **_kwargs: unpack_target(truth, None))
    selection = [{"sample": "example_full", "events": 1}]
    result = shared_validation_scores(model, config, [[batch]], selection, "cpu", 1, torch.device("cpu"), torch.float32)
    assert result["metrics/shared_truth/particle/matching/f1"] == pytest.approx(1.0)
    assert result["metrics/shared_truth/sample/example_full/particle/event_samples"] == 1


def test_plan_excludes_incomplete_runs(tmp_path):
    for name, end in [("finished", 20000), ("partial", 10000)]:
        run = tmp_path / "scenario" / name
        (run / "checkpoints").mkdir(parents=True)
        (run / "history").mkdir()
        (run / "scenario-manifest.json").write_text(json.dumps({"resolved_config": {"num_steps": 20000, "gpus": 4}}))
        for step in range(10000, end + 1, 10000):
            (run / "checkpoints" / f"checkpoint-{step}.pth").touch()
            (run / "history" / f"step_{step}.json").touch()
    assert completed_runs(tmp_path, ["scenario"], 10000) == {4: [(tmp_path / "scenario/finished/scenario-manifest.json", 2)]}
    assert completed_runs(tmp_path, ["scenario"], 10000, gpus_override=1) == {1: [(tmp_path / "scenario/finished/scenario-manifest.json", 2)]}


def test_single_gpu_replay_preserves_per_gpu_batch_size(tmp_path, monkeypatch):
    manifest = tmp_path / "scenario-manifest.json"
    manifest.write_text(json.dumps({"resolved_config": {}}))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/checkpoint-10000.pth").touch()
    config = SimpleNamespace(gpus=4, gpu_batch_multiplier=2, enabled_test_datasets=["example_full"], num_steps=10000)
    monkeypatch.setattr(replay, "MLPFConfig", SimpleNamespace(from_saved=lambda _: config))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    calls = []
    monkeypatch.setattr(replay, "reevaluate_worker", lambda *args: calls.append(args))

    replay.reevaluate_manifest(manifest, step_interval=10000, shared_truth=True, gpus=1)

    assert [(rank, world_size, cfg.gpus, cfg.gpu_batch_multiplier) for rank, world_size, cfg, *_ in calls] == [(0, 1, 1, 2)]
