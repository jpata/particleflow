import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mlpf.conf import OutputMode, SetDecoderConfig, Y_FEATURES
from mlpf.model import training
from mlpf.model.accumulation import validate_accumulation_model
from mlpf.model.losses import FAMOTaskLossWeights, REGRESSION_FEATURES
from mlpf.model.PFDataset import Collater, ResumableSampler, WeightedMixIterator
from mlpf.training_scenarios import PlatformProfile, TrainingScenario, _microbatch_plan, resolve_scenario_job


class TinyParticleModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.output_mode = mode
        self.config = SimpleNamespace(
            binary_classification_focal_gamma=2.0,
            set_decoder=SetDecoderConfig(
                num_slots=4,
                query_init="input-conditioned",
                no_object_weight=0.4,
                cardinality_loss_weight=0.1,
                auxiliary_loss_weight=0.2,
                event_consistency_loss_weight=0.1,
                hit_grouping=True,
                hit_grouping_loss_weight=0.1,
                hit_grouping_background_weight=0.13,
                hit_grouping_checkpointing=False,
            ),
        )
        self.linear = nn.Linear(3, 10)
        self.slots = nn.Parameter(torch.rand(4, 3))

    def forward(self, x, mask, source_id=None):
        if self.output_mode == OutputMode.SET:
            features = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            slots = features.unsqueeze(1) + self.slots.unsqueeze(0)
            projection = self.linear(slots)
            grouping = (x, slots, x[..., 1:2])
        else:
            projection = self.linear(x)
            grouping = None

        def unpack(pred):
            return {
                "cls_binary": pred[..., :2],
                "cls_id_onehot": pred[..., 2:5],
                **{name: pred[..., 5 + index] for index, name in enumerate(REGRESSION_FEATURES)},
            }

        return SimpleNamespace(
            values=unpack(projection),
            auxiliary_predictions=[SimpleNamespace(values=unpack(projection + 0.2))],
            hit_grouping=grouping,
        )


def _targets(y, _):
    return {"cls_id": y[..., 0].long(), **{name: y[..., i + 1] for i, name in enumerate(REGRESSION_FEATURES)}}


def _events():
    generator = torch.Generator().manual_seed(1)
    for hits, particles in [(5, 1), (12, 4), (2, 0), (7, 3)]:
        x = torch.rand(hits, 3, generator=generator) + 0.1
        target = torch.rand(particles, len(Y_FEATURES), generator=generator)
        target[:, 0] = 1
        pn = Y_FEATURES.index("particle_number")
        target[:, pn] = torch.arange(1, particles + 1)
        hit_target = torch.zeros(hits, len(Y_FEATURES))
        if particles:
            hit_target[:-1] = target[torch.arange(hits - 1) % particles]
        yield {"X": x, "ytarget": hit_target, "ytarget_set": target}


def _update(model, batches, world_size=1):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    losses, _, diagnostics = training.train_accumulated_step(
        "cpu", world_size, model, optimizer, batches, scheduler, "cpu", torch.float32, torch.amp.GradScaler(enabled=False)
    )
    assert scheduler.last_epoch == 1
    return losses, diagnostics


@pytest.mark.parametrize("mode", [OutputMode.SET, OutputMode.ELEMENTWISE])
def test_one_update_is_independent_of_microbatch_partition(monkeypatch, mode):
    monkeypatch.setattr(training, "unpack_predictions", lambda raw: raw.values)
    monkeypatch.setattr(training, "unpack_target", _targets)
    torch.manual_seed(4)
    whole_model = TinyParticleModel(mode)
    split_model = copy.deepcopy(whole_model)
    reference_model = copy.deepcopy(whole_model)
    events = list(_events())
    collate = Collater(["X", "ytarget", "ytarget_set"], [])

    whole, _ = _update(whole_model, [collate(events)])
    split, diagnostics = _update(split_model, [collate(events[:2]), collate(events[2:3]), collate(events[3:])])
    reference_optimizer = torch.optim.SGD(reference_model.parameters(), lr=0.05)
    loss, terms = training.model_step(collate(events), reference_model, training.mlpf_loss, training.UNIT_REGRESSION_WEIGHTS)[:2]
    loss.backward()
    reference_optimizer.step()

    assert diagnostics["batch"] == {"events_per_gpu": 4, "microbatches": 3}
    assert split == pytest.approx(whole, rel=2e-6, abs=1e-7)
    reference = {key: value.item() for key, value in terms.items()}
    reference["Total_unweighted"] = sum(reference[task] for task in training.LOSS_TASKS)
    assert whole == pytest.approx(reference, rel=2e-6, abs=1e-7)
    for name, expected in reference_model.state_dict().items():
        torch.testing.assert_close(whole_model.state_dict()[name], expected, rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(split_model.state_dict()[name], expected, rtol=2e-6, atol=1e-7)


def test_accumulated_update_rejects_famo():
    model = TinyParticleModel(OutputMode.SET)
    model.task_loss_weighter = FAMOTaskLossWeights()
    with pytest.raises(ValueError, match="FAMO does not support effective-batch accumulation"):
        _update(model, [])


def _distributed_update(rank, rendezvous, output):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        mode = OutputMode.SET
        training.unpack_predictions = lambda raw: raw.values
        training.unpack_target = _targets
        torch.manual_seed(4)
        model = nn.parallel.DistributedDataParallel(TinyParticleModel(mode))
        events = list(_events())[rank * 2 : rank * 2 + 2]
        collate = Collater(["X", "ytarget", "ytarget_set"], [])
        losses, _ = _update(model, [collate([event]) for event in events], world_size=2)
        if rank == 0:
            torch.save((losses, dict(model.module.named_parameters())), output)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo is required for CPU DDP")
def test_ddp_uses_global_loss_denominators(monkeypatch, tmp_path):
    output = tmp_path / "update.pt"
    torch.multiprocessing.spawn(_distributed_update, args=((tmp_path / "rendezvous").as_uri(), output), nprocs=2)
    losses, parameters = torch.load(output)

    monkeypatch.setattr(training, "unpack_predictions", lambda raw: raw.values)
    monkeypatch.setattr(training, "unpack_target", _targets)
    torch.manual_seed(4)
    reference = TinyParticleModel(OutputMode.SET)
    collate = Collater(["X", "ytarget", "ytarget_set"], [])
    expected, _ = _update(reference, [collate(list(_events()))])
    assert losses == pytest.approx(expected, rel=2e-6, abs=1e-7)
    for name, value in reference.named_parameters():
        torch.testing.assert_close(parameters[name], value, rtol=2e-6, atol=1e-7)


def test_microbatches_stay_in_one_dataset_group_and_restore():
    def loader():
        datasets = [list(range(5)), list(range(10, 14))]
        loaders = [torch.utils.data.DataLoader(d, sampler=ResumableSampler(torch.utils.data.SequentialSampler(d)), batch_size=1) for d in datasets]
        return WeightedMixIterator(loaders, weights=[1, 1], microbatches_per_step=3, validate_resume_layout=True)

    original = loader()
    assert [x.item() for x in original.next_update(3)] == [0, 1, 2]
    assert [x.item() for x in original.next_update(3)] == [10, 11, 12]
    state = original.state_dict()
    assert state["scheduled"] == [1, 1]
    restored = loader()
    restored.load_state_dict(state)
    assert [x.item() for x in restored.next_update(3)] == [3, 4, 0]
    assert [x.item() for x in restored.next_update(3)] == [13, 10, 11]
    changed = loader()
    changed.resume_layout["world_size"] = 2
    with pytest.raises(ValueError, match="changed accumulation layout"):
        changed.load_state_dict(state)


def test_microbatch_plan_respects_cap_and_dataset_ratios():
    assert _microbatch_plan(8, 1, 6) == (4, 2)
    assert _microbatch_plan(8, 1, 3) == (2, 4)
    assert _microbatch_plan(4, 3, 8) == (2, 2)
    with pytest.raises(ValueError, match="below the largest"):
        _microbatch_plan(4, 3, 2)


@pytest.mark.parametrize("gpus", [1, 2, 4, 8])
def test_scenario_keeps_effective_batch_across_gpu_counts(gpus, tmp_path):
    scenario = TrainingScenario.model_validate(
        {
            "name": "fixed-effective-batch",
            "production_name": "cld",
            "seeds": [9],
            "variants": {"run": {"model_name": "pyg-cld-v1", "global_batch_size": 32, "microbatch_size_per_gpu": 8}},
            "training": {"global_batch_size": 16},
        }
    )
    platform = PlatformProfile(name="test", gpus=gpus, data_dir=str(tmp_path), experiments_dir=str(tmp_path), microbatch_size_per_gpu=6)
    job = resolve_scenario_job(scenario, platform, "run", 9)
    assert job.per_gpu_batch_size == 4
    assert job.global_batch_size == 32
    assert job.gradient_accumulation_steps == 8 // gpus
    assert job.resolved_config.normalize_effective_batch


def test_unsupported_loss_is_rejected_early():
    model = TinyParticleModel(OutputMode.SET)
    model.config.set_decoder.hit_grouping_detector_balanced = True
    with pytest.raises(ValueError, match="hit_grouping_detector_balanced"):
        validate_accumulation_model(model)
