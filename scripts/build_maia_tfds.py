#!/usr/bin/env python3
"""Build paired MAIA ttbar TFDS views from the 8a4c7740 Parquet production."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, closing
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import tensorflow_datasets as tfds
from array_record.python.array_record_module import ArrayRecordReader, ArrayRecordWriter
from tensorflow_datasets.proto import tf_example_pb2

from mlpf.heptfds.edm4hep_utils.utils_pf import track_cluster_examples
from mlpf.heptfds.full_utils.utils import REQUIRED, convert_event
from mlpf.heptfds.maia_full.ttbar import MaiaEdmTtbarFull
from mlpf.heptfds.maia_pf_edm4hep.ttbar import MaiaEdmTtbarPf

PRODUCTION = "8a4c7740"
SOURCE_URL = f"https://uaf-3.t2.ucsd.edu/~atuna/muoncollider/data/mlpf/{PRODUCTION}/"
CONFIGS = tuple(str(i) for i in range(1, 6))
FILES_PER_CONFIG = {"train": 8, "test": 2}
ROWS_PER_FILE = 400
SHARD_BYTES = 256 * 1024**2
SOURCE_NAMES = tuple(f"ttbar_reco_{i}_{i + 39}.parquet" for i in range(100000, 102000, 40))
VIEWS = {"pf": MaiaEdmTtbarPf, "full": MaiaEdmTtbarFull}
VERSIONS = {"pf": "1.3.0", "full": "1.0.0"}
PF_FIELDS = {"X_track", "X_cluster", "ytarget_track", "ytarget_cluster", "ycand_track", "ycand_cluster", "genmet", "genjet", "targetjet"}


class Shards:
    """Stream serialized events into bounded ArrayRecord shards for one split."""

    def __init__(self, path, split):
        self.path = path
        self.split = split
        self.lengths = []
        self.num_bytes = 0
        self.current_bytes = 0
        self.writer = None

    def add(self, data):
        if self.writer is None or self.current_bytes >= SHARD_BYTES:
            self.close()
            self.writer = ArrayRecordWriter(str(self.temporary_path(len(self.lengths))), "group_size:1")
            self.lengths.append(0)
            self.current_bytes = 0
        self.writer.write(data)
        self.lengths[-1] += 1
        self.current_bytes += len(data)
        self.num_bytes += len(data)

    def temporary_path(self, index):
        return self.path / f".{self.split}.{index}"

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def finish(self, name):
        self.close()
        for index in range(len(self.lengths)):
            self.temporary_path(index).rename(self.path / f"{name}-{self.split}.array_record-{index:05d}-of-{len(self.lengths):05d}")
        return tfds.core.SplitInfo(self.split, self.lengths, self.num_bytes)


def plan_shards(source):
    files = {path.name: path for path in source.glob("*.parquet") if path.is_file()}
    if set(files) != set(SOURCE_NAMES):
        raise ValueError(f"{source}: missing {sorted(set(SOURCE_NAMES) - files.keys())}, extra {sorted(files.keys() - set(SOURCE_NAMES))}")
    paths = [files[name] for name in SOURCE_NAMES]
    boundary = FILES_PER_CONFIG["train"] * len(CONFIGS)
    pools = {"train": paths[:boundary], "test": paths[boundary:]}
    return {
        config: {split: pools[split][index * size : (index + 1) * size] for split, size in FILES_PER_CONFIG.items()}
        for index, config in enumerate(CONFIGS)
    }


def paired_examples(path):
    parquet = pq.ParquetFile(path)
    columns = REQUIRED | PF_FIELDS
    missing = columns - set(parquet.schema_arrow.names)
    if missing or parquet.metadata.num_rows != ROWS_PER_FILE:
        raise ValueError(f"{path}: missing columns {sorted(missing)}, rows {parquet.metadata.num_rows}, expected {ROWS_PER_FILE}")
    offset = 0
    for batch in parquet.iter_batches(batch_size=8, columns=sorted(columns), use_threads=False):
        data = ak.from_arrow(batch)
        try:
            pf_examples = list(track_cluster_examples(data))
        except ValueError as error:
            raise ValueError(f"{path}, rows {offset}–{offset + len(data) - 1}: {error}") from error
        if [index for index, _ in pf_examples] != list(range(len(data))):
            raise ValueError(f"{path}, rows {offset}–{offset + len(data) - 1}: PF conversion skipped events")
        for index, pf in pf_examples:
            try:
                full = convert_event(data[index], "maia")
            except ValueError as error:
                raise ValueError(f"{path}, row {offset + index}: {error}") from error
            yield {"pf": pf, "full": full}
        offset += len(data)


def varint(value):
    out = bytearray()
    while value > 127:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def serialize_encoded(example):
    """Write the stock TFDS Example schema without converting each hit float to Python."""
    proto = tf_example_pb2.Example()
    entries = proto.features.feature
    for key, value in tfds.core.utils.flatten_nest_dict(example).items():
        if isinstance(value, np.ndarray) and value.dtype == np.float32:
            floats = entries[key].float_list
            if value.size:
                # FloatList.value is a length-delimited packed field of little-endian float32s.
                floats.ParseFromString(b"\x0a" + varint(value.nbytes) + value.astype("<f4", copy=False).tobytes())
            else:
                floats.SetInParent()
        elif isinstance(value, tuple) and all(isinstance(dim, int) for dim in value):
            entries[key].int64_list.value.extend(value)
        else:
            raise TypeError(f"Unexpected encoded MAIA feature {key}: {type(value)}")
    return proto.SerializeToString()


def verify_pair(paths, manifest):
    builders = {view: tfds.builder_from_directory(str(path)) for view, path in paths.items()}
    for view, builder in builders.items():
        if builder.info.metadata.get("maia_production") != manifest:
            raise ValueError(f"{paths[view]}: existing dataset has different source files")
        if set(builder.info.splits) != set(FILES_PER_CONFIG):
            raise ValueError(f"{paths[view]}: unexpected splits")
    for split, expected in manifest["events"].items():
        sources = {}
        for view, builder in builders.items():
            lengths = builder.info.splits[split].shard_lengths
            sources[view] = builder.as_data_source(split=split)
            pattern = f"{builder.name}-{split}.array_record-*-of-*"
            files = sorted(paths[view].glob(pattern))
            if len(files) != len(lengths) or sum(lengths) != expected or len(sources[view]) != expected:
                raise ValueError(f"{paths[view]}: unexpected {split} shard or event counts")
            for path, length in zip(files, lengths):
                with closing(ArrayRecordReader(str(path))) as reader:
                    if reader.num_records() != length:
                        raise ValueError(f"{path}: ArrayRecord count differs from TFDS metadata")
                    reader.read([0, length - 1])
        for index in (0, expected - 1):
            pf, full = (sources[view][index] for view in VIEWS)
            np.testing.assert_array_equal(pf["genmet"], full["genmet"])
            np.testing.assert_array_equal(pf["genjets"], full["genjets"])
            tracks, clusters = full["X_track"], full["X_cluster"]
            np.testing.assert_array_equal(pf["X"][: len(tracks), : tracks.shape[1]], tracks)
            np.testing.assert_array_equal(pf["X"][len(tracks) :], clusters)


def build_config(config, splits, output):
    manifest = {
        "id": PRODUCTION,
        "source_url": SOURCE_URL,
        "config": config,
        "files": {split: [path.name for path in paths] for split, paths in splits.items()},
        "events": {split: len(paths) * ROWS_PER_FILE for split, paths in splits.items()},
    }
    with TemporaryDirectory(prefix=f".maia-{config}-", dir=output) as temp, ExitStack() as stack:
        stage = Path(temp)
        builders = {view: cls(config=config, version=VERSIONS[view], data_dir=str(stage)) for view, cls in VIEWS.items()}
        paths = {view: Path(builder.data_dir) for view, builder in builders.items()}
        destinations = {view: output / path.relative_to(stage) for view, path in paths.items()}
        if all(path.is_dir() for path in destinations.values()):
            verify_pair(destinations, manifest)
            print(f"Config {config}: existing pair verified", flush=True)
            return manifest
        if any(path.exists() for path in destinations.values()):
            raise FileExistsError(f"Config {config}: incomplete existing pair at {destinations}")

        writers, counts = {}, {}
        for view, builder in builders.items():
            paths[view].mkdir(parents=True)
            writers[view] = {split: Shards(paths[view], split) for split in splits}
            for writer in writers[view].values():
                stack.callback(writer.close)

        for split, files in splits.items():
            counts[split] = 0
            for source in files:
                for examples in paired_examples(source):
                    for view, example in examples.items():
                        encoded = builders[view].info.features.encode_example(example)
                        writers[view][split].add(serialize_encoded(encoded))
                    counts[split] += 1
                print(f"Config {config} {split}: {source.name} ({counts[split]}/{manifest['events'][split]})", flush=True)
        if counts != manifest["events"]:
            raise ValueError(f"Config {config}: expected {manifest['events']}, wrote {counts}")

        for view, builder in builders.items():
            builder.info.set_splits(tfds.core.SplitDict([writer.finish(builder.name) for writer in writers[view].values()]))
            builder.info.metadata["maia_production"] = manifest
            builder.info.write_to_directory(paths[view])
        verify_pair(paths, manifest)
        for view, target in destinations.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            paths[view].rename(target)
    print(f"Config {config}: built and verified both views, {counts}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory holding the 50 input Parquet shards")
    parser.add_argument("--output", type=Path, required=True, help="Campaign-specific TFDS data directory")
    parser.add_argument("--config", choices=CONFIGS, action="append", help="Build selected configs only, repeat to select multiple")
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output:
        parser.error("--source and --output must be separate directories")
    plan = plan_shards(source)
    selected = tuple(config for config in CONFIGS if not args.config or config in args.config)
    output.mkdir(parents=True, exist_ok=True)
    manifests, failures = {}, {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(selected)), mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(build_config, config, plan[config], output): config for config in selected}
        for future in as_completed(jobs):
            config = jobs[future]
            try:
                manifests[config] = future.result()
            except Exception as error:
                failures[config] = error
                print(f"Config {config} failed: {error}", flush=True)
    if failures:
        config, error = next(iter(failures.items()))
        raise RuntimeError(f"Failed configs {sorted(failures)}. First failure was config {config}: {error}") from error
    if selected == CONFIGS:
        temp = output / f".manifest-{os.getpid()}.json"
        temp.write_text(json.dumps({"configs": manifests}, indent=2, sort_keys=True) + "\n")
        temp.replace(output / "manifest.json")
    print(f"Verified both TFDS views in all {len(manifests)} configs at {output}", flush=True)


if __name__ == "__main__":
    main()
