import io
import itertools
import multiprocessing
import random

import pytest
from array_record.python.array_record_module import ArrayRecordWriter
from torch.utils.data import DataLoader
from urllib3.exceptions import ProtocolError, ReadTimeoutError

from mlpf.data import webdav_client
from mlpf.data.webdav_client import WebDAVError
from mlpf.model import tfds_stream
from mlpf.model.tfds_stream import ArrayRecordStreamDataset, StreamShard, iter_array_records, iter_shard_records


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
        self.raw = io.BytesIO(raw) if isinstance(raw, bytes) else raw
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

        def request(self, *args, **kwargs):
            calls.append((args, kwargs))
            return Response(p.read_bytes())

    shard = StreamShard(p, ("sample", p.name), 2, 0)
    assert list(iter_shard_records(shard, Client(), skip=0, take=2)) == records
    assert calls == [(("GET", "https://example.test/tfds/sample/events", (200,)), {"stream": True})]


class InterruptedBody(io.BytesIO):
    def __init__(self, data, error):
        super().__init__(data)
        self.error = error

    def readinto(self, b):
        n = super().readinto(b)
        if not n:
            raise self.error
        return n


class ScriptedClient:
    root = "https://example.test/tfds"

    def __init__(self, results):
        self.results = iter(results)
        self.requests = 0
        self.delays = []
        self.now = 0.0

    def request(self, method, url, expected, *, stream):
        assert (method, expected, stream) == ("GET", (200,), True)
        self.requests += 1
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return Response(result)

    def pace(self, delay):
        self.delays.append(delay)
        self.now += delay


@pytest.fixture
def remote_shard(tmp_path):
    p = tmp_path / "events"
    records = [bytes([index]) * 80_000 for index in range(6)]
    write_shard(p, records, "group_size:1,uncompressed")
    return StreamShard(p, (p.name,), len(records), 0), records, p.read_bytes()


@pytest.mark.parametrize("error", [ProtocolError("IncompleteRead"), ReadTimeoutError(None, "/events", "read timed out")])
def test_webdav_recovers_in_order_after_mid_record_failure(remote_shard, monkeypatch, error):
    shard, records, data = remote_shard
    bodies = [InterruptedBody(data[:175_000], error), InterruptedBody(data[:335_000], error)]
    client = ScriptedClient([bodies[0], WebDAVError("unavailable", status=503), bodies[1], data])
    monkeypatch.setattr(tfds_stream, "monotonic", lambda: client.now)

    output = iter_shard_records(shard, client, skip=1, take=4)
    assert next(output) == records[1]
    assert client.requests == 1  # At least one record was already delivered before the break.
    assert list(output) == records[2:5]
    assert client.requests == 4
    assert len(client.delays) == 3
    assert all(body.closed for body in bodies)


def test_webdav_reconnecting_without_progress_exhausts_fifteen_minutes(remote_shard, monkeypatch):
    shard, records, data = remote_shard
    # Every GET reconnects and reads the first record, but never gets to the second.
    client = ScriptedClient(itertools.repeat(data[:105_000]))
    monkeypatch.setattr(tfds_stream, "monotonic", lambda: client.now)

    output = iter_shard_records(shard, client, skip=0, take=len(records))
    assert next(output) == records[0]
    with pytest.raises(WebDAVError, match=r"no progress beyond record 1 after [0-9]+ failures over 900s"):
        next(output)
    assert client.now == pytest.approx(900)
    assert client.requests >= 30
    assert 0 < min(client.delays) <= max(client.delays) <= 30


def test_webdav_resets_recovery_window_only_after_new_record(remote_shard, monkeypatch):
    shard, records, data = remote_shard
    client = ScriptedClient([data[:105_000], data[:175_000], data])
    monkeypatch.setattr(tfds_stream, "monotonic", lambda: client.now)
    monkeypatch.setattr(client, "pace", lambda _: setattr(client, "now", client.now + 600))

    assert list(iter_shard_records(shard, client, skip=0, take=len(records))) == records
    assert client.now == 1200
    assert client.requests == 3


@pytest.mark.parametrize("status", [401, 403, 404])
def test_webdav_does_not_retry_permanent_http_errors(remote_shard, status):
    shard, records, _ = remote_shard
    client = ScriptedClient([WebDAVError("permanent failure", status=status)])
    with pytest.raises(WebDAVError, match="permanent failure"):
        list(iter_shard_records(shard, client, skip=0, take=len(records)))
    assert client.requests == 1
    assert client.delays == []


def test_webdav_rejects_changed_prefix_on_retry(remote_shard, tmp_path):
    shard, records, data = remote_shard
    changed = tmp_path / "changed"
    write_shard(changed, [b"x" * len(records[0]), *records[1:]], "group_size:1,uncompressed")
    client = ScriptedClient([data[:105_000], changed.read_bytes()])

    output = iter_shard_records(shard, client, skip=0, take=len(records))
    assert next(output) == records[0]
    with pytest.raises(ValueError, match="changed before record 1"):
        next(output)
    assert client.requests == 2


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="inject the transport into forked DataLoader workers")
def test_webdav_retry_preserves_multiworker_rank_assignment(tmp_path, monkeypatch):
    shards, raw = [], {}
    for i, size in enumerate((5, 6, 8, 9, 6, 7, 10, 11)):
        p = tmp_path / f"shard-{i}"
        write_shard(p, [f"{i}:{j}".encode() for j in range(size)], "group_size:1,uncompressed")
        shards.append(StreamShard(p, (p.name,), size, 0))
        raw[p.name] = p.read_bytes()

    class Client:
        root = "https://example.test/tfds"

        def __init__(self, url, *, timeout):
            assert url == self.root and timeout == 30
            self.opened = set()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def request(self, method, url, expected, *, stream):
            name = url.rsplit("/", 1)[-1]
            data = raw[name]
            if name not in self.opened:
                self.opened.add(name)
                return Response(InterruptedBody(data[:110], ProtocolError("IncompleteRead")))
            return Response(data)

        def pace(self, delay):
            pass

    monkeypatch.setattr(webdav_client, "WebDAV", Client)
    for rank in range(2):
        kwargs = dict(rank=rank, world_size=2, num_workers=2, batch_size=2, seed=13)
        local = ArrayRecordStreamDataset(shards, [bytes.decode], **kwargs)
        remote = ArrayRecordStreamDataset(shards, [bytes.decode], webdav_url=Client.root, **kwargs)
        loader_kwargs = dict(batch_size=2, num_workers=2, drop_last=True, multiprocessing_context="fork")
        assert list(DataLoader(remote, **loader_kwargs)) == list(DataLoader(local, **loader_kwargs))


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
