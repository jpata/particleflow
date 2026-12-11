"""Forward-only streaming for the simple ArrayRecord chunks written by TFDS."""

import hashlib
import io
import itertools
import logging
import random
import struct
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import monotonic

import pyarrow as pa
from torch.utils.data import IterableDataset, get_worker_info

_logger = logging.getLogger(__name__)
_WEBDAV_RECOVERY_SECONDS = 15 * 60
_WEBDAV_IDLE_TIMEOUT_SECONDS = 30
_RETRY_JITTER = random.SystemRandom()

_BLOCK = 65536
_BLOCK_HEADER = 24
_CHUNK_HEADER = struct.Struct("<QQQB7sQ")
_MAX_CHUNK = 128 * 1024**2
_CODECS = {ord("z"): "zstd", ord("b"): "brotli", ord("s"): "snappy"}


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) == size:
        return data
    result = bytearray(data)
    while len(result) < size:
        block = stream.read(size - len(result))
        if not block:
            raise EOFError("truncated ArrayRecord shard")
        result.extend(block)
    return result


class _BlockStream:
    def __init__(self, stream):
        self.stream = stream
        self.offset = 0

    def read(self, size):
        result = bytearray()
        while size:
            if self.offset % _BLOCK == 0:
                _read_exact(self.stream, _BLOCK_HEADER)
                self.offset += _BLOCK_HEADER
            take = min(size, _BLOCK - self.offset % _BLOCK)
            result.extend(_read_exact(self.stream, take))
            self.offset += take
            size -= take
        return result


def _varint(data, start=0):
    value = 0
    for i, index in enumerate(range(start, min(start + 10, len(data)))):
        byte = data[index]
        value |= (byte & 127) << (7 * i)
        if byte < 128 and value < 2**64:
            return value, index + 1
    raise ValueError("invalid ArrayRecord varint")


@lru_cache(maxsize=None)
def _codec(name):
    return pa.Codec(name)


def _decompress(data, code):
    if code == 0:
        return data
    if code not in _CODECS:
        raise ValueError(f"unsupported ArrayRecord compression code {code}")
    size, offset = _varint(data)
    if size > _MAX_CHUNK:
        raise ValueError(f"decoded ArrayRecord chunk too large: {size}")
    if size == 0:
        return b""
    return _codec(_CODECS[code]).decompress(data[offset:], size, asbytes=True)


def _simple_records(data, count, decoded_size):
    if not data:
        raise ValueError("empty ArrayRecord data chunk")
    size, start = _varint(data, 1)
    end = start + size
    if end > len(data):
        raise ValueError("truncated ArrayRecord size table")
    sizes = _decompress(memoryview(data)[start:end], data[0])
    values = _decompress(memoryview(data)[end:], data[0])
    if len(values) != decoded_size:
        raise ValueError("ArrayRecord decoded size mismatch")
    pos = offset = 0
    for _ in range(count):
        length, pos = _varint(sizes, pos)
        end = offset + length
        if end > len(values):
            raise ValueError("record exceeds decoded ArrayRecord chunk")
        yield bytes(values[offset:end])
        offset = end
    if pos != len(sizes) or offset != len(values):
        raise ValueError("unused data in ArrayRecord chunk")


def iter_array_records(stream, num_records):
    """Yield the TFDS record count without seeking to the ArrayRecord footer.

    Supports simple Riegeli record chunks, as used by the TFDS ArrayRecord
    writer. TFDS metadata supplies the record count before the footer/index.
    """
    chunks = _BlockStream(stream)
    _, size, _, kind, count, decoded = _CHUNK_HEADER.unpack(chunks.read(_CHUNK_HEADER.size))
    if (kind, size, count, decoded) != (ord("s"), 0, bytes(7), 0):
        raise ValueError("missing ArrayRecord file signature")
    remaining = num_records
    while remaining:
        _, size, _, kind, count_bytes, decoded = _CHUNK_HEADER.unpack(chunks.read(_CHUNK_HEADER.size))
        count = int.from_bytes(count_bytes, "little")
        if size > _MAX_CHUNK or decoded > _MAX_CHUNK or count > remaining:
            raise ValueError("invalid ArrayRecord chunk size or record count")
        if count > size + _CHUNK_HEADER.size:
            raise ValueError("unsupported padded ArrayRecord data chunk")
        data = chunks.read(size)
        if kind in (ord("m"), ord("p"), ord("s")) and count == 0:
            continue
        if kind != ord("r") or not count:
            raise ValueError(f"unsupported ArrayRecord chunk type {kind}")
        yield from _simple_records(data, count, decoded)
        remaining -= count


@dataclass(frozen=True)
class StreamShard:
    path: Path
    remote_parts: tuple[str, ...]
    num_records: int
    decoder_index: int


def assign_shards(shards, lanes, seed):
    """Keep shards intact and balance record counts across rank/worker pairs."""
    rng = random.Random(seed)
    order = list(shards)
    rng.shuffle(order)
    groups = [[] for _ in range(lanes)]
    sizes = [0] * lanes
    for shard in sorted(order, key=lambda shard: -shard.num_records):
        lane = min(range(lanes), key=sizes.__getitem__)
        sizes[lane] += shard.num_records
        groups[lane].append(shard)
    for group in groups:
        rng.shuffle(group)
    return groups, sizes


@contextmanager
def open_shard(shard, client=None):
    if client is None:
        with shard.path.open("rb", buffering=2**20) as stream:
            yield stream
    else:
        from mlpf.data.webdav_client import child_url

        url = child_url(client.root, *shard.remote_parts)
        with client.request("GET", url, (200,), stream=True) as response:
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError(f"unexpected HTTP content encoding for {url}")
            with io.BufferedReader(response.raw, buffer_size=2**20) as stream:
                yield stream


def _hash_record(digest, record):
    digest.update(struct.pack("<Q", len(record)))
    digest.update(record)


def _check_replayed_prefix(records, count, digest, shard_name):
    if count:
        replay = hashlib.sha256()
        for record in itertools.islice(records, count):
            _hash_record(replay, record)
        if replay.digest() != digest.digest():
            raise ValueError(f"WebDAV shard {shard_name} changed before record {count} during reconnect")


def _wait_for_webdav_retry(client, shard_name, record_index, error, stalled_at, failures):
    from mlpf.data.webdav_client import WebDAVError

    # Use one time budget for retries of both the GET and the subsequent read.
    remaining = _WEBDAV_RECOVERY_SECONDS - (monotonic() - stalled_at)
    if remaining > 0:
        cap = min(2 ** min(failures - 1, 5), 30)
        delay = min(remaining, _RETRY_JITTER.uniform(cap / 2, cap))
        _logger.warning(
            "WebDAV shard %s interrupted at record %d (%s: %s); failure %d, retrying in %.1fs (%.0fs recovery time left)",
            shard_name,
            record_index,
            type(error).__name__,
            error,
            failures,
            delay,
            remaining,
        )
        client.pace(delay)
    if monotonic() - stalled_at >= _WEBDAV_RECOVERY_SECONDS:
        raise WebDAVError(
            f"WebDAV shard {shard_name} made no progress beyond record {record_index} " f"after {failures} failures over {_WEBDAV_RECOVERY_SECONDS}s"
        ) from error


def _iter_webdav_records(shard, client, skip, stop):
    from urllib3.exceptions import IncompleteRead, ProtocolError, ReadTimeoutError

    from mlpf.data.webdav_client import WebDAVError

    shard_name = "/".join(shard.remote_parts)
    prefix = hashlib.sha256()
    record_index = 0
    stalled_at = None
    failures = 0
    while record_index < stop:
        try:
            with open_shard(shard, client) as stream:
                records = iter_array_records(stream, shard.num_records)
                # Reopen at byte zero. Check the replay before emitting anything new,
                # so retries cannot silently mix two versions of a shard.
                _check_replayed_prefix(records, record_index, prefix, shard_name)
                for record in itertools.islice(records, stop - record_index):
                    if stalled_at is not None:
                        _logger.info(
                            "WebDAV shard %s recovered at record %d after %d failures (%.1fs)",
                            shard_name,
                            record_index,
                            failures,
                            monotonic() - stalled_at,
                        )
                        stalled_at = None
                        failures = 0
                    _hash_record(prefix, record)
                    record_index += 1
                    if record_index > skip:
                        yield record
            return
        except (ConnectionError, TimeoutError, EOFError, IncompleteRead, ProtocolError, ReadTimeoutError, WebDAVError) as error:
            if isinstance(error, WebDAVError) and not error.retryable:
                raise
            if stalled_at is None:
                stalled_at = monotonic()
            failures += 1
            _wait_for_webdav_retry(client, shard_name, record_index, error, stalled_at, failures)


def iter_shard_records(shard, client, skip, take):
    """Read a record slice, retrying remote interruptions without changing its order."""
    stop = skip + take
    if client is not None:
        yield from _iter_webdav_records(shard, client, skip, stop)
    else:
        with open_shard(shard) as stream:
            yield from itertools.islice(iter_array_records(stream, shard.num_records), skip, stop)


class ArrayRecordStreamDataset(IterableDataset):
    """A fixed-length, disjoint shard stream for each DDP rank and worker."""

    def __init__(self, shards, decoders, *, rank, world_size, num_workers, batch_size, seed, webdav_url=None):
        self.shards = shards
        self.decoders = decoders
        self.rank = rank
        self.workers = max(1, num_workers)
        self.lanes = world_size * self.workers
        self.batch_size = batch_size
        self.seed = seed
        self.webdav_url = webdav_url
        self.epoch = 0
        self.start_batch = 0
        _, sizes = assign_shards(shards, self.lanes, seed)
        self.batches_per_worker = min(sizes) // batch_size
        if not self.batches_per_worker:
            raise ValueError("not enough whole ArrayRecord shards for each worker to form a full batch")

    def __len__(self):
        return self.batches_per_worker * self.workers * self.batch_size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def load_state_dict(self, state):
        start = state["start_index"]
        if not 0 <= start <= len(self) or start % self.batch_size:
            raise ValueError("stream checkpoint is not on a batch boundary")
        self.start_batch = start // self.batch_size

    def __iter__(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        # Rotate the first worker on resume to preserve DataLoader batch order.
        worker_id = (worker_id + self.start_batch) % self.workers
        skip_batches = (self.start_batch + self.workers - 1 - worker_id) // self.workers
        skip = skip_batches * self.batch_size
        remaining = (self.batches_per_worker - skip_batches) * self.batch_size
        if not remaining:
            return
        assigned, _ = assign_shards(self.shards, self.lanes, self.seed + self.epoch)
        client = nullcontext()
        if self.webdav_url:
            from mlpf.data.webdav_client import WebDAV

            client = WebDAV(self.webdav_url, timeout=_WEBDAV_IDLE_TIMEOUT_SECONDS)
        with client as connection:
            for shard in assigned[self.rank * self.workers + worker_id]:
                if skip >= shard.num_records:
                    skip -= shard.num_records
                    continue
                take = min(shard.num_records - skip, remaining)
                for record in iter_shard_records(shard, connection, skip, take):
                    yield self.decoders[shard.decoder_index](record)
                skip = 0
                remaining -= take
                if not remaining:
                    return
        raise RuntimeError("ArrayRecord worker exhausted its shards before finishing its assigned batches")
