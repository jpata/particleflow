"""Download and checksum aligned ttbar PU200 shards for the jet-response study."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import requests

REVISION = "64c3d2f112df3d5d20979d22da7cfdff13e10c4b"
REPOSITORY = "CERN/ColliderML-Release-1"
OBJECTS = ("particles", "tracks", "calo_hits", "tracker_hits")


def download(task):
    item, output, original = task
    path = output / f"shard_{item['shard']:05d}" / f"{item['object']}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if item["shard"] == 0 and not path.exists() and (original / path.name).exists():
        os.link(original / path.name, path)
    if path.exists() and path.stat().st_size == item["size"]:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest == item["lfs"]["oid"]:
            print(f"Verified existing shard {item['shard']} {item['object']}", flush=True)
            return
        raise ValueError(f"Existing file hash mismatch: {path}")
    temporary = path.with_suffix(".parquet.inflight")
    for attempt in range(5):
        try:
            digest = hashlib.sha256()
            url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{item['path']}"
            with requests.get(url, params={"download": "true", "t": str(time.time_ns())}, stream=True, timeout=(45, 180)) as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for block in response.iter_content(8 * 1024 * 1024):
                        stream.write(block)
                        digest.update(block)
            assert temporary.stat().st_size == item["size"], f"Wrong size: {path}"
            assert digest.hexdigest() == item["lfs"]["oid"], f"Wrong SHA256: {path}"
            temporary.replace(path)
            print(f"Downloaded and verified shard {item['shard']} {item['object']}: {item['size'] / 1e9:.2f} GB", flush=True)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/colliderml-jet-response-source"))
    parser.add_argument("--original", type=Path, default=Path("/tmp/colliderml-original-pu200"))
    parser.add_argument("--shards", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    items = []
    for obj in OBJECTS:
        url = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/data/ttbar_pu200_{obj}"
        response = requests.get(url, params={"limit": 1000}, timeout=60)
        response.raise_for_status()
        listing = {x["path"].split("/")[-1]: x for x in response.json() if x["type"] == "file"}
        for shard in range(args.shards):
            item = dict(listing[f"train-{shard:05d}-of-01000.parquet"], shard=shard, object=obj)
            items.append(item)
    (args.output / "manifest.json").write_text(json.dumps(dict(repository=REPOSITORY, revision=REVISION, files=items), indent=2) + "\n")
    # Complete all four tables of early shards first, allowing analysis to start
    # while the later shards download.
    items.sort(key=lambda item: (item["shard"], OBJECTS.index(item["object"])))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, [(item, args.output, args.original) for item in items]))
    print(f"Ready: {args.shards} aligned shards", flush=True)


if __name__ == "__main__":
    main()
