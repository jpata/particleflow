"""
Spec: Ensures 'restore_checkpoint' / 'restore_loader_states' (shared by training.py and distributed_ray.py) resume a run fully
by default, and with weights_only load only the model weights. Key assertions: a full resume restores the step, optimizer, RNG
and LR schedule; weights_only starts from step 1 with a fresh optimizer, LR schedule and RNG stream.
"""

import logging
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.optim import AdamW

from mlpf.conf import LRSchedule
from mlpf.model import training
from mlpf.model.losses import FAMOTaskLossWeights
from mlpf.model.training import restore_checkpoint, restore_loader_states
from mlpf.model.utils import get_lr_schedule, save_checkpoint

TOTAL_STEPS = 100
SAVED_STEP = 7


def _config(**kwargs):
    defaults = dict(lr_schedule=LRSchedule.COSINEDECAY, lr_schedule_config={}, relaxed_load=False, sampler_from_scratch=False)
    ns = SimpleNamespace(**{**defaults, **kwargs})
    if not hasattr(ns, "lr"):
        ns.lr = 5e-4
    return ns


def _setup(lr):
    model = torch.nn.Linear(4, 2)
    optimizer = AdamW(model.parameters(), lr=lr)
    lr_schedule = get_lr_schedule(_config(lr=lr), optimizer, TOTAL_STEPS)
    return model, optimizer, lr_schedule


class _Loader:
    def __init__(self):
        self.state = None

    def load_state_dict(self, state):
        self.state = state


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model, optimizer, lr_schedule = _setup(lr=1e-3)
    for _ in range(SAVED_STEP):
        model(torch.randn(3, 4)).sum().backward()
        optimizer.step()
        lr_schedule.step()
    extra_state = {
        "step": SAVED_STEP,
        "lr_schedule_state_dict": lr_schedule.state_dict(),
        "train_loader_state_dict": {"split": "train"},
        "valid_loader_state_dict": {"split": "valid"},
    }
    path = tmp_path / "checkpoint.pth"
    save_checkpoint(path, model, optimizer, extra_state)
    return torch.load(path, weights_only=False), model


def test_failed_checkpoint_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
    model = torch.nn.Linear(4, 2)
    checkpoint = tmp_path / "checkpoint-10.pth"
    save_checkpoint(checkpoint, model, extra_state={"step": 10})
    previous = checkpoint.read_bytes()

    def interrupted_save(state, path):
        path.write_bytes(b"partial checkpoint")
        raise OSError("interrupted write")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="interrupted write"):
        save_checkpoint(checkpoint, model)
    with pytest.raises(OSError, match="interrupted write"):
        save_checkpoint(tmp_path / "checkpoint-20.pth", model)

    assert list(tmp_path.iterdir()) == [checkpoint]
    assert checkpoint.read_bytes() == previous


@pytest.mark.parametrize("checkpoint_steps", [[], [1, 5]])
@pytest.mark.parametrize("validation_interrupted", [False, True])
def test_one_rolling_checkpoint_is_resumable_even_if_final_validation_is_interrupted(tmp_path, monkeypatch, validation_interrupted, checkpoint_steps):
    class CursorLoader:
        names = []

        def __init__(self):
            self.batches = [0]

        def __len__(self):
            return 5

        def __iter__(self):
            while self.batches[0] < len(self):
                self.batches[0] += 1
                yield SimpleNamespace(X=torch.ones(3, 4))

        def state_dict(self):
            return {"consumed_batches": self.batches[0]}

        def load_state_dict(self, state):
            self.batches[0] = state["consumed_batches"]

        def reset(self):
            self.batches[0] = 0

    model, optimizer, schedule = _setup(lr=1e-3)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    def train_step(*, batch, **kwargs):
        optimizer.zero_grad()
        model(batch.X).sum().backward()
        optimizer.step()
        schedule.step()
        return {"Total": 1.0, training.UNWEIGHTED_TOTAL: 1.0}, {}, {}

    def validate(*, step, **kwargs):
        assert step == 5
        # The step-2 checkpoint was pruned. The step-4 one must still be usable
        # until final validation completes, or --continue would skip the job.
        expected_names = {"checkpoint-04.pth"}
        if 1 in checkpoint_steps:
            expected_names.add("checkpoint-01.pth")
        assert {p.name for p in checkpoint_dir.glob("checkpoint-*.pth")} == expected_names
        if validation_interrupted:
            raise TimeoutError("validation interrupted")
        return {"Total": 1.0, training.UNWEIGHTED_TOTAL: 1.0}

    evaluate = Mock(side_effect=validate)
    monkeypatch.setattr(training, "train_step", train_step)
    monkeypatch.setattr(training, "evaluate", evaluate)
    monkeypatch.setattr(training, "SummaryWriter", Mock())
    monkeypatch.setattr(training, "log_memory", Mock())
    config = _config(
        lr=1e-3,
        patience=5,
        checkpoint_keep=1,
        checkpoint_steps=checkpoint_steps,
        benchmark=SimpleNamespace(enabled=False),
        tensorboard_step_freq=100,
        enabled_test_datasets=[],
        max_training_seconds=None,
        validation_test_mode="disabled",
    )
    context = pytest.raises(TimeoutError, match="validation interrupted") if validation_interrupted else nullcontext()
    with context:
        training.train_all_steps(
            rank="cpu",
            world_size=1,
            model=model,
            optimizer=optimizer,
            train_loader=CursorLoader(),
            valid_loader=CursorLoader(),
            num_steps=5,
            patience=config.patience,
            outdir=str(tmp_path),
            config=config,
            lr_schedule=schedule,
            checkpoint_freq=2,
            val_freq=5,
            checkpoint_dir=str(checkpoint_dir),
        )
    evaluate.assert_called_once()
    expected_step = 4 if validation_interrupted else 5
    latest = checkpoint_dir / f"checkpoint-{expected_step:02d}.pth"
    expected_names = {latest.name}
    if 1 in checkpoint_steps:
        expected_names.update(["checkpoint-01.pth", "checkpoint-04.pth"])
    assert {p.name for p in checkpoint_dir.glob("checkpoint-*.pth")} == expected_names
    assert (checkpoint_dir / "best.pth").is_file() == (not validation_interrupted)
    checkpoint = torch.load(latest)
    model, optimizer, schedule = _setup(lr=1e-3)
    assert restore_checkpoint(checkpoint, model, optimizer, schedule, config) == expected_step + 1
    assert schedule.last_epoch == expected_step
    assert optimizer.state
    loaders = {"train": CursorLoader(), "valid": CursorLoader()}
    restore_loader_states(loaders, checkpoint, config)
    assert loaders["train"].batches == [expected_step]


def test_full_resume(checkpoint):
    checkpoint, saved_model = checkpoint
    model, optimizer, lr_schedule = _setup(lr=1e-3)
    torch.manual_seed(123)

    start_step = restore_checkpoint(checkpoint, model, optimizer, lr_schedule, _config())

    assert start_step == SAVED_STEP + 1
    torch.testing.assert_close(model.state_dict(), saved_model.state_dict())
    assert len(optimizer.state) == len(list(model.parameters()))
    assert lr_schedule.last_epoch == SAVED_STEP
    assert optimizer.param_groups[0]["lr"] == checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"]
    torch.testing.assert_close(torch.get_rng_state(), checkpoint["extra_state"]["rng_state"])

    loaders = {"train": _Loader(), "valid": _Loader()}
    restore_loader_states(loaders, checkpoint, _config())
    assert loaders["train"].state == {"split": "train"}
    assert loaders["valid"].state == {"split": "valid"}

    loaders = {"train": _Loader(), "valid": _Loader()}
    restore_loader_states(loaders, checkpoint, _config(sampler_from_scratch=True))
    assert loaders["train"].state is None and loaders["valid"].state is None


def test_full_resume_keeps_checkpoint_lr(checkpoint, caplog):
    """A resume continues the checkpoint's LR schedule and warns that a different config lr is ignored."""
    checkpoint, _ = checkpoint
    model, optimizer, lr_schedule = _setup(lr=5e-4)

    with caplog.at_level(logging.WARNING, logger="mlpf"):
        restore_checkpoint(checkpoint, model, optimizer, lr_schedule, _config())

    assert lr_schedule.base_lrs == [1e-3]
    assert any("ignoring config lr" in r.getMessage() for r in caplog.records)


def test_weights_only(checkpoint):
    checkpoint, saved_model = checkpoint
    model, optimizer, lr_schedule = _setup(lr=5e-4)
    torch.manual_seed(123)
    rng_state = torch.get_rng_state()

    start_step = restore_checkpoint(checkpoint, model, optimizer, lr_schedule, _config(), weights_only=True)

    assert start_step == 1
    torch.testing.assert_close(model.state_dict(), saved_model.state_dict())
    assert len(optimizer.state) == 0
    assert lr_schedule.last_epoch == 0
    assert lr_schedule.base_lrs == [5e-4]
    assert optimizer.param_groups[0]["lr"] == 5e-4
    torch.testing.assert_close(torch.get_rng_state(), rng_state)


def test_weights_only_checks_keys(checkpoint):
    checkpoint, _ = checkpoint
    model = torch.nn.Sequential(torch.nn.Linear(4, 2))
    optimizer = AdamW(model.parameters(), lr=1e-3)
    lr_schedule = get_lr_schedule(_config(lr=1e-3), optimizer, TOTAL_STEPS)
    with pytest.raises(KeyError):
        restore_checkpoint(checkpoint, model, optimizer, lr_schedule, _config(), weights_only=True)


@pytest.mark.parametrize("source_method", ["fixed", "famo", "legacy"])
@pytest.mark.parametrize("target_method", ["fixed", "famo"])
def test_weights_only_starts_with_fresh_task_weight_state(source_method, target_method):
    source = torch.nn.Linear(4, 2)
    if source_method == "famo":
        source.task_loss_weighter = FAMOTaskLossWeights()
        source.task_loss_weighter.logits.fill_(7)
        source.task_loss_weighter.updates.fill_(100)
    state = source.state_dict()
    if source_method == "legacy":
        state["task_loss_weighter.weights"] = torch.arange(7, dtype=torch.float32)
    checkpoint = {"model_state_dict": state}
    before = {name: value.clone() for name, value in state.items()}
    target = torch.nn.Linear(4, 2)
    if target_method == "famo":
        target.task_loss_weighter = FAMOTaskLossWeights(epsilon=1e-6)

    step = restore_checkpoint(checkpoint, target, None, None, _config(), weights_only=True)

    assert step == 1
    torch.testing.assert_close(target.weight, source.weight)
    torch.testing.assert_close(target.bias, source.bias)
    if target_method == "famo":
        assert target.task_loss_weighter.epsilon == 1e-6
        torch.testing.assert_close(target.task_loss_weighter.state_dict(), FAMOTaskLossWeights().state_dict())
    else:
        assert all(not key.startswith("task_loss_weighter.") for key in target.state_dict())
    torch.testing.assert_close(checkpoint["model_state_dict"], before)


def test_full_resume_preserves_famo_state(checkpoint):
    checkpoint, _ = checkpoint
    model, optimizer, schedule = _setup(lr=1e-3)
    model.task_loss_weighter = FAMOTaskLossWeights()
    famo = FAMOTaskLossWeights()
    famo.logits.fill_(7)
    famo.updates.fill_(100)
    checkpoint["model_state_dict"].update({f"task_loss_weighter.{k}": v for k, v in famo.state_dict().items()})

    assert restore_checkpoint(checkpoint, model, optimizer, schedule, _config()) == SAVED_STEP + 1
    torch.testing.assert_close(model.task_loss_weighter.state_dict(), famo.state_dict())


@pytest.mark.parametrize("source_method,target_method", [("legacy", "fixed"), ("famo", "fixed"), ("fixed", "famo")])
def test_full_resume_rejects_changed_task_objective(checkpoint, source_method, target_method):
    checkpoint, _ = checkpoint
    model, optimizer, schedule = _setup(lr=1e-3)
    if source_method == "legacy":
        checkpoint["model_state_dict"]["task_loss_weighter.weights"] = torch.ones(7)
    if source_method == "famo":
        checkpoint["model_state_dict"].update({f"task_loss_weighter.{k}": v for k, v in FAMOTaskLossWeights().state_dict().items()})
    if target_method == "famo":
        model.task_loss_weighter = FAMOTaskLossWeights()
    with pytest.raises(ValueError, match="use --load_weights_only true"):
        restore_checkpoint(checkpoint, model, optimizer, schedule, _config())
