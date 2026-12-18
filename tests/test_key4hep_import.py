import hashlib
import json
from contextlib import contextmanager

import pytest

from mlpf.heptfds.key4hep_direct import record_writer
from mlpf.heptfds.key4hep_import import discover_pairs, import_pair
from scripts.tfds_webdav_client import Entry, WebDAVError


class Grid:
    root = "https://grid.example/run"
    attempts = 1

    def __init__(self):
        self.payload = {}
        self.bad_digest = False

    def list(self, url):
        if url == self.root:
            return {"400": Entry(), "401": Entry(), "plan.json": Entry(size=12)}
        return {key.rsplit("/", 1)[1]: Entry(size=len(val)) for key, val in self.payload.items() if key.rsplit("/", 1)[0] == url}

    def checksum(self, url):
        data = self.payload[url]
        digest = hashlib.md5(b"wrong" if self.bad_digest else data, usedforsecurity=False).digest()
        return len(data), digest

    @contextmanager
    def request(self, method, url, expected, **kwargs):
        assert method == "GET" and expected == (200,) and kwargs["stream"]
        yield self.payload[url]

    def blocks(self, response, _url):
        yield response


def grid_pair(tmp_path, counts):
    client = Grid()
    for view, count in zip(("pf", "full"), counts):
        path = tmp_path / f"{view}.array_record"
        with record_writer(path) as writer:
            for entry in range(count):
                writer.write(f"test {entry}".encode())
        client.payload[f"{client.root}/400/400020-{view}.array_record"] = path.read_bytes()
    return client


def test_imports_only_complete_pairs_and_rebuilds_ordered_ids(tmp_path):
    client = grid_pair(tmp_path, [6, 6])
    client.payload[f"{client.root}/400/400004-pf.array_record"] = b"unpaired"
    client.payload[f"{client.root}/401/400020-pf.array_record"] = b"wrong bucket"
    pairs = discover_pairs(client, 400000, 400100, 2)
    assert set(pairs) == {400020}
    assert import_pair(client, tmp_path, 400020, pairs[400020], 2, 3) == "imported"
    dest = tmp_path / "400020"
    receipt = json.loads((dest / "receipt.json").read_text())
    assert [400020, 0] == receipt["events"][0]
    assert [400021, 2] == receipt["events"][-1]
    assert receipt["grid_source"] == client.root
    assert receipt["failed"] == []
    assert (dest / ".snakemake_timestamp").is_file()
    assert import_pair(client, tmp_path, 400020, pairs[400020], 2, 3) == "existing"


def test_partial_or_bad_checksum_is_never_committed(tmp_path):
    client = grid_pair(tmp_path, [6, 5])
    pair = discover_pairs(client, 400000, 400100, 2)[400020]
    assert import_pair(client, tmp_path, 400020, pair, 2, 3) == "partial"
    assert not (tmp_path / "400020").exists()
    client.bad_digest = True
    with pytest.raises(WebDAVError, match="checksum or size"):
        import_pair(client, tmp_path, 400020, pair, 2, 3)
    assert not (tmp_path / "400020").exists()
    assert not list(tmp_path.glob(".grid-import-*"))
