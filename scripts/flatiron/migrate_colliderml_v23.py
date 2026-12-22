"""Publish existing v23 ArrayRecords under the standard ttbar names without rebuilding."""

import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import tensorflow_datasets as tfds
from array_record.python.array_record_module import ArrayRecordReader

from mlpf.data.colliderml.release_v23 import CALO_CELL_ENERGY, SOURCE_SCHEMA, SOURCE_URL, TFDS_VERSION, TRACKER_TRUTH
from mlpf.heptfds.colliderml_utils.v23 import CollidermlTtbarFullV23, CollidermlTtbarNopuPfV23
from scripts.flatiron.colliderml_v23 import CONFIGS, EVENTS_PER_RANGE, config_ranges, range_name, read_manifest

BUILDERS = (CollidermlTtbarNopuPfV23, CollidermlTtbarFullV23)
OLD_VERSION = "1.1.0"


def copy_shard(task):
    source, target, count = task
    digest = hashlib.sha256()
    with source.open("rb") as src, target.open("xb") as dst:
        while chunk := src.read(4 * 1024 * 1024):
            digest.update(chunk)
            dst.write(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    with target.open("rb") as dst:
        if hashlib.file_digest(dst, "sha256").digest() != digest.digest():
            raise ValueError(f"Checksum mismatch for {target}")
    reader = ArrayRecordReader(str(target))
    try:
        if reader.num_records() != count:
            raise ValueError(f"Record count mismatch for {target}")
    finally:
        reader.close()
    return target.stat().st_size


def prepare_view(source, target, builder, config, digest, events):
    info = json.loads((source / "dataset_info.json").read_text())
    old_name = builder.name + "_v23"
    if (info["name"], info["version"], info["configName"], info["fileFormat"]) != (old_name, OLD_VERSION, str(config), "array_record"):
        raise ValueError(f"Unexpected source identity in {source}")
    metadata = json.loads((source / "metadata.json").read_text())
    expected = {
        "source_manifest_sha256": digest,
        "source_schema": SOURCE_SCHEMA.decode(),
        "source_url": SOURCE_URL,
        "tracker_truth": TRACKER_TRUTH,
        "calo_cell_energy": CALO_CELL_ENERGY,
        "ycand_layout": "event_particles",
    }
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong v23 provenance in {source}")
    if {s["name"]: sum(map(int, s["shardLengths"])) for s in info["splits"]} != events:
        raise ValueError(f"Unexpected split sizes in {source}")
    tasks = []
    for split in info["splits"]:
        lengths = split["shardLengths"]
        for i, length in enumerate(lengths):
            suffix = f"-{split['name']}.array_record-{i:05d}-of-{len(lengths):05d}"
            tasks.append((source / (old_name + suffix), target / (builder.name + suffix), int(length)))
    files = {"dataset_info.json", "metadata.json", "features.json"} | {src.name for src, _, _ in tasks}
    if set(os.listdir(source)) != files:
        raise ValueError(f"Unexpected or missing files in {source}")
    target.mkdir(parents=True)
    for file in ("metadata.json", "features.json"):
        shutil.copyfile(source / file, target / file)
    info.update(name=builder.name, version=TFDS_VERSION, releaseNotes=builder.RELEASE_NOTES)
    (target / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return tasks


def validate_view(source, target, selected):
    old = tfds.builder_from_directory(str(source))
    new = tfds.builder_from_directory(str(target))
    if new.info.full_name != "/".join(target.parts[-3:]):
        raise ValueError(f"Wrong TFDS identity {new.info.full_name} in {target}")
    for split, ranges in selected.items():
        before = old.as_data_source(split=split)
        after = new.as_data_source(split=split)
        if len(before) != len(after):
            raise ValueError(f"Changed {split} length in {target}")
        for index in (0, len(after) // 2, len(after) - 1):
            a, b = before[index], after[index]
            if a.keys() != b.keys() or range_name(int(b["event_id"]) // EVENTS_PER_RANGE) not in ranges:
                raise ValueError(f"Unexpected event or schema in {target} {split} at {index}")
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])


def migrate(workspace, destination, workers):
    manifest = read_manifest(workspace / "manifest.json")
    views = []
    for builder in BUILDERS:
        for config in range(1, CONFIGS + 1):
            relative = Path(builder.name) / str(config) / TFDS_VERSION
            final = destination / relative
            if os.path.lexists(final) or not os.access(final.parent, os.W_OK):
                raise FileExistsError(f"Need an unused version and writable parent for {final}")
            selected = config_ranges(manifest["ranges"], config)
            inputs = {"manifest": manifest, "splits": selected, "event_limit": EVENTS_PER_RANGE, "calo_cell_energy": CALO_CELL_ENERGY}
            digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
            events = {split: len(keys) * EVENTS_PER_RANGE for split, keys in selected.items()}
            receipt = json.loads((workspace / f"build-{OLD_VERSION}" / f"config-{config}.json").read_text())
            if receipt["manifest_sha256"] != digest or receipt["events"] != events:
                raise ValueError(f"Invalid completion receipt for config {config}")
            source = workspace / "tfds" / (builder.name + "_v23") / str(config) / OLD_VERSION
            views.append((source, relative, builder, config, digest, events, selected))

    stage = Path(mkdtemp(prefix=".colliderml-v23-", dir=destination))
    print(f"Staging in {stage}", flush=True)
    total = shards = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for source, relative, builder, config, digest, events, selected in views:
            target = stage / relative
            tasks = prepare_view(source, target, builder, config, digest, events)
            total += sum(pool.map(copy_shard, tasks))
            shards += len(tasks)
            validate_view(source, target, selected)
            print(f"Validated {relative} {events}, cumulative {shards} shards, {total:,} bytes", flush=True)

    # Expose only complete, verified directories. Preserve any existing default config.
    for builder in BUILDERS:
        default = destination / builder.name / ".config" / "metadata.json"
        if not default.exists():
            default.parent.mkdir(exist_ok=True)
            staged_default = stage / builder.name / default.name
            shutil.copyfile(workspace / "tfds" / (builder.name + "_v23") / ".config" / default.name, staged_default)
            os.link(staged_default, default)
            staged_default.unlink()
    for _, relative, _, _, _, _, _ in views:
        final = destination / relative
        if os.path.lexists(final):
            raise FileExistsError(final)
        (stage / relative).rename(final)
        (stage / relative.parent).rmdir()
    for builder in BUILDERS:
        (stage / builder.name).rmdir()
    stage.rmdir()
    for _, relative, builder, config, _, events, _ in views:
        published = tfds.builder(f"{builder.name}/{config}:{TFDS_VERSION}", data_dir=str(destination))
        if Path(published.data_path) != destination / relative or {s: info.num_examples for s, info in published.info.splits.items()} != events:
            raise ValueError(f"Published TFDS lookup failed for {relative}")
        for split in events:
            published.as_data_source(split=split)[0]
    print(f"Published and read back {len(views)} views, {shards} shards, {total:,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="Original v23 production workspace with manifest, receipts and tfds/")
    parser.add_argument("destination", type=Path, help="Shared TFDS root with existing ttbar config directories")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    migrate(args.workspace.resolve(), args.destination.resolve(), args.workers)
