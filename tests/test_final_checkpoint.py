"""
Spec: Ensures every training run ends with a checkpoint at its final step, also when num_steps is not a multiple of
checkpoint_freq, and that every step of checkpoint_steps gets a checkpoint that the retention cleanup keeps. Key
assertions: the final checkpoint is written exactly once, survives the retention cleanup of the same step, and a run
resumed from it continues bit-exactly like an uninterrupted run (step, LR schedule, loader state, weights).
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, SequentialSampler

from mlpf.conf import LRSchedule
from mlpf.model import training
from mlpf.model.PFDataset import InterleavedIterator, ResumableSampler
from mlpf.model.utils import get_lr_schedule
from tests.mock_data import MockDataset


def _config(retention, checkpoint_steps=()):
    return SimpleNamespace(
        checkpoint_steps=list(checkpoint_steps),
        tensorboard_step_freq=100,
        patience=retention,
        max_training_seconds=None,
        benchmark=SimpleNamespace(enabled=False),
        enabled_test_datasets=[],
        lr=1e-2,
        lr_schedule=LRSchedule.CONSTANT,
        lr_schedule_config={},
        relaxed_load=False,
        sampler_from_scratch=False,
    )


def _loader():
    dataset = MockDataset(40)
    loader = DataLoader(
        dataset,
        batch_size=2,
        sampler=ResumableSampler(SequentialSampler(dataset)),
        collate_fn=lambda indices: SimpleNamespace(X=torch.tensor(indices, dtype=torch.float32)),
    )
    return InterleavedIterator([loader])


@pytest.fixture
def run_training(monkeypatch):
    """Runs train_all_steps with the real checkpointing on a tiny model; validation is stubbed out."""
    monkeypatch.setattr(training, "SummaryWriter", Mock())
    monkeypatch.setattr(training, "get_train_epoch", lambda loader: 0.0)
    monkeypatch.setattr(training, "_run_validation_cycle", Mock(return_value=(float("inf"), 0)))

    def run(checkpoint_dir, num_steps, checkpoint_freq, retention=5, load=None, checkpoint_steps=()):
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(0)
        model = torch.nn.Linear(1, 1)
        optimizer = AdamW(model.parameters(), lr=1e-2)
        config = _config(retention, checkpoint_steps)
        lr_schedule = get_lr_schedule(config, optimizer, num_steps)
        loaders = {"train": _loader(), "valid": _loader()}
        start_step = 1
        if load is not None:
            checkpoint = torch.load(load, weights_only=False)
            start_step = training.restore_checkpoint(checkpoint, model, optimizer, lr_schedule, config)
            training.restore_loader_states(loaders, checkpoint, config)

        seen = {}

        def train_step(model, optimizer, batch, lr_schedule, step, **kwargs):
            seen[step] = batch.X.tolist()
            optimizer.zero_grad()
            model(batch.X[:, None]).pow(2).mean().backward()
            optimizer.step()
            lr_schedule.step()
            return {"Total": 1.0, "Total_unweighted": 1.0}, {}, {}

        monkeypatch.setattr(training, "train_step", train_step)
        training.train_all_steps(
            rank="cpu",
            world_size=1,
            model=model,
            optimizer=optimizer,
            train_loader=loaders["train"],
            valid_loader=loaders["valid"],
            num_steps=num_steps,
            patience=100,
            outdir=str(checkpoint_dir),
            config=config,
            start_step=start_step,
            lr_schedule=lr_schedule,
            checkpoint_freq=checkpoint_freq,
            val_freq=1000,
            checkpoint_dir=str(checkpoint_dir),
        )
        return model, seen, start_step

    return run


@pytest.mark.parametrize("num_steps,retention,expected", [(7, 5, [3, 6, 7]), (6, 5, [3, 6]), (7, 1, [7]), (7, 0, [7])])
def test_final_step_always_checkpoints(tmp_path, monkeypatch, run_training, num_steps, retention, expected):
    save = Mock(wraps=training.save_checkpoint)
    monkeypatch.setattr(training, "save_checkpoint", save)
    run_training(tmp_path, num_steps, checkpoint_freq=3, retention=retention)

    saved_steps = [call.args[3]["step"] for call in save.call_args_list]
    assert saved_steps == sorted(set(saved_steps))  # no duplicate save at a final step that is a multiple of checkpoint_freq
    assert saved_steps[-1] == num_steps
    remaining = sorted(int(path.stem.split("-")[1]) for path in tmp_path.glob("checkpoint-*.pth"))
    assert remaining == expected


def test_resume_from_final_checkpoint_matches_uninterrupted(tmp_path, run_training):
    reference, reference_seen, _ = run_training(tmp_path / "reference", 10, checkpoint_freq=3)
    run_training(tmp_path / "first", 7, checkpoint_freq=3)
    final_checkpoint = tmp_path / "first" / "checkpoint-07.pth"
    checkpoint = torch.load(final_checkpoint, weights_only=False)
    assert checkpoint["extra_state"]["step"] == 7
    assert checkpoint["extra_state"]["lr_schedule_state_dict"]["last_epoch"] == 7
    assert checkpoint["extra_state"]["train_loader_state_dict"]["cur_index"] == 7

    resumed, resumed_seen, start_step = run_training(tmp_path / "resumed", 10, checkpoint_freq=3, load=final_checkpoint)

    assert start_step == 8
    assert sorted(resumed_seen) == [8, 9, 10]
    assert {step: reference_seen[step] for step in resumed_seen} == resumed_seen
    torch.testing.assert_close(resumed.state_dict(), reference.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("retention,checkpoint_steps", [(1, [2, 5, 9]), (0, [2, 5, 9, 12])])
def test_checkpoint_steps_are_saved_and_kept(tmp_path, run_training, retention, checkpoint_steps):
    run_training(tmp_path, 12, checkpoint_freq=3, retention=retention, checkpoint_steps=checkpoint_steps)
    remaining = sorted(int(path.stem.split("-")[1]) for path in tmp_path.glob("checkpoint-*.pth"))
    assert remaining == [2, 5, 9, 12]
