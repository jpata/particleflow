"""Different local objectives must still produce one FAMO update across DDP ranks."""

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mlpf.model.losses import FAMOTaskLossWeights, LOSS_TASKS


def _rank_losses(rank, step):
    return {
        key: torch.tensor(float((i + 1) ** (rank + 1) + step * (rank + 1)))
        for i, key in enumerate(LOSS_TASKS)
    }


def _check_rank(rank, rendezvous):
    weights = FAMOTaskLossWeights()
    reference = FAMOTaskLossWeights()
    before = _rank_losses(rank, 1)
    after = _rank_losses(rank, 0)

    # DDP averages gradients of rank-local losses. This is its single-process equivalent.
    def mean_losses(step):
        left, right = _rank_losses(0, step), _rank_losses(1, step)
        return {key: (left[key] + right[key]) / 2 for key in LOSS_TASKS}

    reference(mean_losses(1))
    expected = reference.group_weights.clone()
    reference.update(mean_losses(0))
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        weights(before)
        torch.testing.assert_close(weights.group_weights, expected)
        weights.update(after)
        torch.testing.assert_close(weights.state_dict(), reference.state_dict())
    finally:
        dist.destroy_process_group()


def test_famo_matches_global_loss_update(tmp_path):
    mp.spawn(_check_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
