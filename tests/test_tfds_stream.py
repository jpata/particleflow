import io
import random

import pytest
from array_record.python.array_record_module import ArrayRecordWriter
from torch.utils.data import DataLoader

from mlpf.model.tfds_stream import ArrayRecordStreamDataset, StreamShard, iter_array_records, open_shard


def write_shard(path, records, options):
    writer = ArrayRecordWriter(str(path), options)
    for record in records:
        writer.write(record)
    writer.close()


class ForwardOnly:
    """Deliberately lacks seek/tell and returns short reads."""

    def __init__(self, value):
        self.stream = io.BytesIO(value)

    def read(self, size):
        return self.stream.read(min(size, 1337))


@pytest.mark.parametrize("options", ["group_size:1", "group_size:3,zstd", "group_size:2,uncompressed"])
def test_stream_real_array_record_chunks_without_seeking(tmp_path, options):
    random_bytes = random.Random(199).randbytes
    records = [random_bytes(n) for n in (150, 100000, 72331, 200000, 1040)]
    path = tmp_path / "events.array_record"
    write_shard(path, records, options)
    raw = path.read_bytes()
    assert list(iter_array_records(ForwardOnly(raw), len(records))) == records
    with pytest.raises(EOFError, match="truncated"):
        list(iter_array_records(ForwardOnly(raw[:100000]), len(records)))


class Response:
    def __init__(self, raw):
        self.raw = io.BytesIO(raw)
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.raw.close()


def test_webdav_opens_one_full_streaming_get(tmp_path):
    p = tmp_path / "events"
    records = [b"a", b"b"]
    write_shard(p, records, "group_size:1")
    calls = []

    class Client:
        root = "https://example.test/tfds"
        attempts = 1

        def request(self, *args, **kwargs):
            calls.append((args, kwargs))
            return Response(p.read_bytes())

    with open_shard(StreamShard(p, ("sample", p.name), 2, 0), Client()) as stream:
        assert list(iter_array_records(stream, 2)) == records
    assert calls == [(("GET", "https://example.test/tfds/sample/events", (200,)), {"stream": True})]


def test_ddp_workers_get_disjoint_shards_and_resume_in_batch_order(tmp_path):
    shards = []
    for i, size in enumerate((5, 6, 8, 9, 6, 7, 10, 11)):
        p = tmp_path / f"shard-{i}"
        write_shard(p, [f"{i}:{j}".encode() for j in range(size)], "group_size:1")
        shards.append(StreamShard(p, (p.name,), size, 0))
    per_rank = []
    for rank in range(2):
        stream = ArrayRecordStreamDataset(shards, [bytes.decode], rank=rank, world_size=2, num_workers=2, batch_size=2, seed=13)
        loader = DataLoader(stream, batch_size=2, num_workers=2, drop_last=True)
        batches = list(loader)
        assert len(batches) == len(loader)
        stream.load_state_dict({"start_index": 6})
        assert list(loader) == batches[3:]
        per_rank.append({record for batch in batches for record in batch})
    assert len(per_rank[0]) == len(per_rank[1])
    assert not per_rank[0] & per_rank[1]
