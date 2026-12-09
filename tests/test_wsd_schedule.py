"""
Spec: the warmup-stable-decay ('wsd') LR schedule. Key assertions: the LR follows linear warmup -> constant peak -> decay
to min_lr_ratio over the final decay window for each decay shape; invalid configs are rejected; a decay branched off a
longer run (resuming a constant-phase checkpoint with a smaller num_steps) trains bit-identically to an uninterrupted run
with the branch's config; and a plain resume continues the run's own schedule.
"""

import math
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from torch.optim import AdamW

from mlpf.conf import LRSchedule, MLPFConfig, WSDScheduleConfig
from mlpf.model.training import restore_checkpoint
from mlpf.model.utils import get_lr_schedule, save_checkpoint, wsd_lr_factor

PEAK_LR = 1e-3


def _config(num_steps, **wsd):
    return SimpleNamespace(
        lr=PEAK_LR,
        num_steps=num_steps,
        lr_schedule=LRSchedule.WSD,
        lr_schedule_config={"wsd": wsd},
        relaxed_load=False,
        sampler_from_scratch=False,
    )


def _setup(config, model=None):
    if model is None:
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
    optimizer = AdamW(model.parameters(), lr=config.lr)
    return model, optimizer, get_lr_schedule(config, optimizer, config.num_steps)


def _train(model, optimizer, lr_schedule, steps):
    """Trains on random data; returns the LR used by each step."""
    lrs = []
    for _ in range(steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.zero_grad()
        model(torch.randn(8, 4)).pow(2).mean().backward()
        optimizer.step()
        lr_schedule.step()
    return lrs


def test_wsd_phases():
    lrs = _train(*_setup(_config(100, warmup_steps=10, decay_steps=20, decay_shape="linear")), 100)
    assert lrs[:10] == pytest.approx([PEAK_LR * step / 10 for step in range(1, 11)])
    assert lrs[10:80] == pytest.approx([PEAK_LR] * 70)
    assert lrs[80:] == pytest.approx([PEAK_LR * (1 - step / 20) for step in range(1, 21)])
    assert lrs[-1] == 0.0


@pytest.mark.parametrize(
    "shape,expected",
    [
        ("linear", lambda p: 1 - p),
        ("sqrt", lambda p: 1 - math.sqrt(p)),
        ("cosine", lambda p: 0.5 * (1 + math.cos(math.pi * p))),
    ],
)
def test_wsd_decay_shapes(shape, expected):
    wsd = WSDScheduleConfig(decay_fraction=0.25, decay_shape=shape, min_lr_ratio=0.1)
    factors = [wsd_lr_factor(step, 40, wsd) for step in range(1, 41)]
    assert factors[:30] == [1.0] * 30
    assert factors[30:] == pytest.approx([0.1 + 0.9 * expected(step / 10) for step in range(1, 11)])


@pytest.mark.parametrize(
    "wsd",
    [
        {},
        {"decay_steps": 10, "decay_fraction": 0.1},
        {"decay_steps": 10, "unknown_key": 1},
        {"decay_fraction": 1.5},
        {"decay_steps": 10, "decay_shape": "exp"},
    ],
)
def test_wsd_invalid_config(wsd):
    with pytest.raises(ValidationError):
        WSDScheduleConfig(**wsd)


def test_wsd_warmup_and_decay_must_fit():
    config = {"dataset": "cld", "data_dir": "/tmp", "conv_type": "attention", "model": {"type": "attention"}, "num_steps": 100, "lr_schedule": "wsd"}
    MLPFConfig.model_validate({**config, "lr_schedule_config": {"wsd": {"warmup_steps": 40, "decay_steps": 60}}})
    with pytest.raises(ValidationError, match="do not fit"):
        MLPFConfig.model_validate({**config, "lr_schedule_config": {"wsd": {"warmup_steps": 50, "decay_steps": 60}}})


MAIN_STEPS, BRANCH_STEP, DECAY_STEPS, WARMUP_STEPS = 100, 40, 10, 5


@pytest.fixture
def constant_phase_checkpoint(tmp_path):
    """Checkpoint of a long wsd run at BRANCH_STEP, in its constant phase."""
    model, optimizer, lr_schedule = _setup(_config(MAIN_STEPS, warmup_steps=WARMUP_STEPS, decay_fraction=0.2))
    torch.manual_seed(1)
    _train(model, optimizer, lr_schedule, BRANCH_STEP)
    path = tmp_path / "checkpoint.pth"
    save_checkpoint(path, model, optimizer, {"step": BRANCH_STEP, "lr_schedule_state_dict": lr_schedule.state_dict()})
    return torch.load(path, weights_only=False)


def test_wsd_branch_matches_uninterrupted_run(constant_phase_checkpoint):
    branch_config = _config(BRANCH_STEP + DECAY_STEPS, warmup_steps=WARMUP_STEPS, decay_steps=DECAY_STEPS, decay_shape="linear")

    # Reference: one run straight through with the branch's config, same initial weights and data.
    ref_model, ref_optimizer, ref_lr_schedule = _setup(branch_config)
    torch.manual_seed(1)
    ref_lrs = _train(ref_model, ref_optimizer, ref_lr_schedule, branch_config.num_steps)

    model, optimizer, lr_schedule = _setup(branch_config, torch.nn.Linear(4, 2))
    start_step = restore_checkpoint(constant_phase_checkpoint, model, optimizer, lr_schedule, branch_config)
    assert start_step == BRANCH_STEP + 1
    lrs = _train(model, optimizer, lr_schedule, DECAY_STEPS)

    assert lrs == ref_lrs[BRANCH_STEP:]
    assert lrs[0] == pytest.approx(PEAK_LR * (1 - 1 / DECAY_STEPS))
    assert lrs[-1] == 0.0
    torch.testing.assert_close(model.state_dict(), ref_model.state_dict(), rtol=0, atol=0)


def test_wsd_plain_resume_continues_schedule(constant_phase_checkpoint):
    main_config = _config(MAIN_STEPS, warmup_steps=WARMUP_STEPS, decay_fraction=0.2)
    model, optimizer, lr_schedule = _setup(main_config, torch.nn.Linear(4, 2))
    restore_checkpoint(constant_phase_checkpoint, model, optimizer, lr_schedule, main_config)
    lrs = _train(model, optimizer, lr_schedule, MAIN_STEPS - BRANCH_STEP)
    assert lrs == _train(*_setup(main_config), MAIN_STEPS)[BRANCH_STEP:]
