"""Import complete Grid ArrayRecord pairs into a local direct Key4hep run."""

import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from mlpf.heptfds.key4hep_direct import VIEWS, record_reader
from scripts.tfds_webdav_client import WebDAV, WebDAVError, child_url, retry


def discover_pairs(client, start, stop, width):
    pairs = {}
    for group, entry in sorted(client.list(client.root).items()):
        if entry.size is not None or not group.isdecimal():
            continue
        collection = child_url(client.root, group)
        for name, file in client.list(collection).items():
            match = re.fullmatch(r"(\d+)-(pf|full)\.array_record", name)
            if not match or not file.size:
                continue
            seed, view = int(match[1]), match[2]
            if seed // 1000 == int(group) and start <= seed and seed + width <= stop and (seed - start) % width == 0:
                pairs.setdefault(seed, {})[view] = (child_url(collection, name), file.size)
    return {seed: views for seed, views in pairs.items() if set(views) == set(VIEWS)}


def download(client, url, expected_size, path):
    expected = retry(lambda: client.checksum(url), client.attempts)
    if expected[0] != expected_size:
        raise WebDAVError(f"Staged file changed size since the inventory: {url}")

    def transfer():
        digest = hashlib.md5(usedforsecurity=False)
        size = 0
        with client.request("GET", url, (200,), stream=True) as response, path.open("wb") as stream:
            for block in client.blocks(response, url):
                size += len(block)
                if size > expected_size:
                    raise WebDAVError(f"Oversized Grid response for {url}", retryable=True)
                digest.update(block)
                stream.write(block)
        if (size, digest.digest()) != expected:
            raise WebDAVError(f"Grid chunk checksum or size did not match for {url}", retryable=True)

    retry(transfer, client.attempts)
    return {"size": expected_size, "md5": expected[1].hex()}


def import_pair(client, chunks, seed, views, width, events_per_seed):
    output = chunks / str(seed)
    if (output / "receipt.json").is_file():
        return "existing"
    with TemporaryDirectory(prefix=".grid-import-", dir=chunks) as temp:
        staged = Path(temp) / "chunk"
        staged.mkdir()
        checksums = {}
        for view in VIEWS:
            path = staged / f"{view}.array_record"
            checksums[view] = download(client, *views[view], path)
            try:
                with record_reader(path) as reader:
                    if reader.num_records() != width * events_per_seed:
                        return "partial"
            except (OSError, RuntimeError, ValueError):
                return "partial"

        # Without the source receipts, only full chunks have unambiguous event IDs.
        # The direct writer appends one record per entry in seed and ROOT-entry order.
        receipt = {
            "events": [(i, entry) for i in range(seed, seed + width) for entry in range(events_per_seed)],
            "failed": [],
            "grid_source": client.root,
            "grid_checksums": checksums,
        }
        (staged / "receipt.json").write_text(json.dumps(receipt) + "\n")
        (staged / ".snakemake_timestamp").touch()
        staged.rename(output)
    return "imported"


def import_grid(plan, workspace, workers=8):
    source = plan["grid_import"]
    chunks = workspace / "chunks"
    chunks.mkdir(exist_ok=True)
    start, legacy_stop = plan["seed_range"]
    width = plan["seeds_per_job"]
    count = plan["events_per_seed"]
    stop = start + min(100_000, (plan["events"] + count - 1) // count)
    with WebDAV(source, timeout=90) as client:
        # Re-encode the original local ROOT files to preserve the legacy dataset.
        pairs = {seed: files for seed, files in discover_pairs(client, start, stop, width).items() if seed >= legacy_stop}
        if not pairs:
            raise ValueError(f"No paired non-legacy chunks on the expected seed grid at {source}")
        print(f"Found {len(pairs):,} non-legacy Grid pairs to verify in {source}", flush=True)

        def copy(item):
            seed, files = item
            return import_pair(client, chunks, seed, files, width, count)

        totals = Counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                for index, result in enumerate(pool.map(copy, sorted(pairs.items())), 1):
                    totals[result] += 1
                    if index % 100 == 0 or index == len(pairs):
                        print(f"Grid import {index:,}/{len(pairs):,} pairs checked: {dict(totals)}", flush=True)
            except BaseException:
                client.cancel()
                raise
    result = {"source": source, "candidates": len(pairs), **totals}
    marker = workspace / "grid_import.json"
    pending = marker.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(marker)
    return result


if __name__ == "__main__":
    (argument,) = sys.argv[1:]
    plan_path = Path(argument)
    import_grid(json.loads(plan_path.read_text()), plan_path.parent)
