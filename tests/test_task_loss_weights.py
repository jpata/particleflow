"""Tests for fixed and FAMO task-loss weighting."""

import pytest
import torch
from pydantic import ValidationError

from mlpf.conf import TaskLossWeights
from mlpf.model.losses import LOSS_TASKS, make_task_loss_weighter


def _losses():
    return {task: torch.tensor(0.1 * (i + 1), requires_grad=True) for i, task in enumerate(LOSS_TASKS)}


def _weighter(**kwargs):
    weights = TaskLossWeights(**kwargs)
    return make_task_loss_weighter(weights.model_dump())


def test_fixed_weights_are_the_default_without_a_weighting_module(monkeypatch):
    from mlpf.model import losses as losses_module

    assert TaskLossWeights().method == "fixed"
    assert _weighter() is None
    losses = _losses()
    monkeypatch.setattr(losses_module, "event_loss", lambda *args, **kwargs: dict(losses))
    total, terms, diagnostics = losses_module.mlpf_loss(None, None, None, {}, task_loss_weighter=_weighter())
    assert diagnostics is None
    torch.testing.assert_close(total, sum(losses.values()))
    torch.testing.assert_close(terms["Total"], total)
    total.backward()
    for loss in losses.values():
        torch.testing.assert_close(loss.grad, torch.tensor(1.0))


def test_training_config_rejects_retired_calibration():
    with pytest.raises(ValidationError):
        _weighter(method="calibrated")
    with pytest.raises(ValidationError):
        _weighter(calibration_steps=2)


def test_famo_matches_reference_update_and_resumes():
    w = _weighter(method="famo")
    losses = _losses()
    objective, diagnostics = w(losses)
    torch.testing.assert_close(objective, sum(losses.values()))
    objective.backward()
    for name, keys in w.groups.items():
        for key in keys:
            torch.testing.assert_close(losses[key].grad, diagnostics["weight"][name] / len(keys))

    after = {k: v.detach() * (0.6 + i / 10) for i, (k, v) in enumerate(losses.items())}
    logits = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.025, weight_decay=0.01)
    for step in range(3):
        w(losses)
        # Compare our checkpointable Adam buffers to autograd and torch.optim.Adam.
        delta = (w.group_losses(losses).detach() + w.epsilon).log() - (w.group_losses(after) + w.epsilon).log()
        opt.zero_grad()
        logits.softmax(0).backward(delta)
        opt.step()
        w.update(after)
        torch.testing.assert_close(w.logits, logits.detach(), atol=2e-6, rtol=2e-5)
        if step == 0:
            restored = _weighter(method="famo")
            restored.load_state_dict(w.state_dict())
            w = restored

    snapshot = {k: v.clone() for k, v in w.state_dict().items()}
    w.eval()
    w(losses)
    torch.testing.assert_close(w.state_dict(), snapshot)
    assert w.updates.item() == 3
