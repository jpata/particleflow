import time

import pytest
import torch

from mlpf.model.training import training_deadline_reached


def test_single_rank_deadline():
    assert training_deadline_reached(None, 0, 1) is False
    assert training_deadline_reached(time.monotonic() - 1, 0, 1) is True
    assert training_deadline_reached(time.monotonic() + 3600, 0, 1) is False


def _distributed_deadline(rank, rendezvous, rank0_past, output):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        past = rank0_past if rank == 0 else not rank0_past
        deadline = time.monotonic() + (-1 if past else 3600)
        torch.save(training_deadline_reached(deadline, "cpu", 2), f"{output}.{rank}")
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo is required for CPU DDP")
@pytest.mark.parametrize("rank0_past", [True, False])
def test_rank0_decides_deadline_for_all_ranks(tmp_path, rank0_past):
    output = tmp_path / "reached"
    torch.multiprocessing.spawn(_distributed_deadline, args=((tmp_path / "rendezvous").as_uri(), rank0_past, str(output)), nprocs=2)
    assert [torch.load(f"{output}.{rank}") for rank in range(2)] == [rank0_past, rank0_past]
