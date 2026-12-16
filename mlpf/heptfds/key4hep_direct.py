"""Encode a Key4hep ROOT chunk into paired ArrayRecord files and publish a sample."""

import argparse
import importlib
import json
import os
import random
import shutil
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import tensorflow_datasets as tfds
import uproot
from array_record.python.array_record_module import ArrayRecordReader, ArrayRecordWriter

from mlpf.data.key4hep.postprocessing import events_to_record, read_events
from mlpf.heptfds.edm4hep_utils.utils_idea import SPLIT_SEED, prepare_idea_events
from mlpf.heptfds.edm4hep_utils.utils_ild import ild_pf_examples
from mlpf.heptfds.edm4hep_utils.utils_pf import track_cluster_examples
from mlpf.heptfds.full_utils.utils import convert_event

VIEWS = ("pf", "full")
SHARD_BYTES = 256 * 1024**2
PF_FIELDS = {"X_track", "X_cluster", "ytarget_track", "ytarget_cluster", "ycand_track", "ycand_cluster", "genmet", "genjet", "targetjet"}


class InvalidRoot(ValueError):
    pass


def builder_for(mapping, config, data_dir):
    module = importlib.import_module(mapping["builder_path"].replace("/", "."))
    (cls,) = (
        cls
        for cls in vars(module).values()
        if isinstance(cls, type) and cls.__module__ == module.__name__ and issubclass(cls, tfds.core.GeneratorBasedBuilder)
    )
    original = cls.VERSION
    try:
        cls.VERSION = tfds.core.Version(mapping["version"])
        return cls(config=str(config), data_dir=data_dir)
    finally:
        cls.VERSION = original


@contextmanager
def record_writer(path):
    writer = ArrayRecordWriter(str(path), "group_size:1")
    try:
        yield writer
    finally:
        writer.close()


@contextmanager
def record_reader(path, random_access=False):
    reader = (
        ArrayRecordReader(str(path), "readahead_buffer_size:0,max_parallelism:0", file_reader_buffer_size=8192)
        if random_access
        else ArrayRecordReader(str(path))
    )
    try:
        yield reader
    finally:
        reader.close()


def paired_examples(source, detector, count):
    try:
        with uproot.open(source, handler=uproot.source.file.MemmapSource) as root:
            entries = root["events"].num_entries
    except (OSError, EOFError, uproot.KeyInFileError) as error:
        raise InvalidRoot(f"{source}: cannot read ROOT events") from error
    if entries != count:
        raise InvalidRoot(f"{source}: expected {count} ROOT entries, found {entries}")

    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        events = read_events(str(source), detector)
    if not events:
        return
    fields = [name for name in events[0][1] if name in PF_FIELDS or name.startswith("metadata_")]
    data = events_to_record([event for _, event in events], fields)
    if detector == "idea":
        pf = ((event.pop("event_index"), event) for event in prepare_idea_events(data))
    elif detector == "ild":
        pf = ild_pf_examples(data, source, require_all=False)
    else:
        pf = track_cluster_examples(data)
    for row, pf_event in pf:
        index, event = events[row]
        yield index, pf_event, convert_event(event, detector)


def encode_chunk(plan, inputs, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    features = {view: builder_for(info, info["config_ids"][0], output.parent).info.features for view, info in plan["datasets"].items()}
    serializers = {view: tfds.core.ExampleSerializer(feature.get_serialized_info()) for view, feature in features.items()}
    events = []
    failed = list(inputs["failed"])
    with TemporaryDirectory(prefix=".chunk-", dir=output.parent) as temp:
        staged = Path(temp) / "data"
        staged.mkdir()
        with ExitStack() as stack:
            writers = {view: stack.enter_context(record_writer(staged / f"{view}.array_record")) for view in VIEWS}
            for seed, source in inputs["roots"]:
                try:
                    for index, pf, full in paired_examples(source, plan["detector"], plan["events_per_seed"]):
                        if "ycand" in features["full"]:
                            candidate = pf["ycand"]
                            if len(candidate) != len(full["X_track"]) + len(full["X_cluster"]):
                                raise ValueError(f"{source} entry {index}: candidates are not aligned with track and cluster rows")
                            full = {**full, "ycand": candidate}
                        for view, example in zip(VIEWS, (pf, full)):
                            encoded = features[view].encode_example(example)
                            writers[view].write(serializers[view].serialize_example(encoded))
                        events.append((seed, index))
                except InvalidRoot as error:
                    print(error, flush=True)
                    failed.append(seed)
        for view in VIEWS:
            with record_reader(staged / f"{view}.array_record") as reader:
                if reader.num_records() != len(events):
                    raise ValueError(f"{staged}/{view}: incorrect record count")
        (staged / "receipt.json").write_text(json.dumps({"events": events, "failed": failed}) + "\n")
        staged.rename(output)


def legacy_splits(plan, view):
    """Recover the original test membership from the input order of each legacy builder."""
    location = plan["legacy_post"].get(view)
    if location is None:
        return {}
    files = sorted(Path(location).glob("*.parquet"))
    has_parquet = bool(files)
    if not has_parquet:
        print(f"Using the legacy ROOT inventory for split membership because {location} has no Parquet", flush=True)
        files = sorted(Path(plan["legacy_root"]).glob(f"reco_{plan['process']}_*.root"))
    seeds = [int(file.stem.rsplit("_", 1)[1]) for file in files]
    if plan["detector"] == "idea" and view == "pf":
        # IDEA's postprocessor retained the ROOT row order. The PF builder shuffled
        # the Parquet row references before applying its track/cluster selection.
        import pyarrow.parquet as pq

        counts = (pq.ParquetFile(file).metadata.num_rows if has_parquet else plan["events_per_seed"] for file in files)
        entries = [(seed, index) for seed, count in zip(seeds, counts) for index in range(count)]
        random.Random(SPLIT_SEED).shuffle(entries)
    else:
        entries = seeds
    boundary = int(len(entries) * (0.8 if plan["detector"] == "idea" and view == "pf" else 0.9))
    return {entry: "train" if index < boundary else "test" for index, entry in enumerate(entries)}


def assign_splits(events, configs, legacy, event_split=False):
    """Keep legacy assignments and route new seeds to balanced split/configuration groups."""
    grouped = defaultdict(list)
    for event in events:
        grouped[event if event_split else event[0]].append(event)
    groups = list(grouped)
    random.Random(SPLIT_SEED).shuffle(groups)
    test_target = len(events) - int(len(events) * (0.8 if event_split else 0.9))
    legacy_test_count = sum(len(grouped[key]) for key in groups if legacy.get(key) == "test")
    test_remaining = test_target - legacy_test_count
    new_test = set()
    unassigned = [key for key in groups if key not in legacy]
    for key in unassigned:
        if len(grouped[key]) <= test_remaining:
            new_test.add(key)
            test_remaining -= len(grouped[key])
    if not legacy_test_count and not new_test and unassigned:
        new_test.add(min(unassigned, key=lambda key: len(grouped[key])))
    assigned = {}
    counts = {(config, split): 0 for config in configs for split in ("train", "test")}
    for key in groups:
        split = legacy.get(key, "test" if key in new_test else "train")
        config = min(configs, key=lambda config: counts[config, split])
        counts[config, split] += len(grouped[key])
        assigned.update((event, (config, split)) for event in grouped[key])
    if not all(counts.values()):
        raise ValueError(f"Some configurations have an empty split: {counts}")
    return assigned


class Shards:
    """Write bounded shards of already-serialized examples for one configuration and split."""

    def __init__(self, path, split):
        self.path = path
        self.split = split
        self.lengths = []
        self.bytes = 0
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
        self.bytes += len(data)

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
        return tfds.core.SplitInfo(self.split, self.lengths, self.bytes)


def publish_sample(plan, chunks, output_root):
    receipts = [json.loads((chunk / "receipt.json").read_text()) for chunk in chunks]
    available = [tuple(event) for receipt in receipts for event in receipt["events"]]
    if len(available) != len(set(available)):
        raise ValueError("Duplicate seed/entry IDs in committed chunks")
    selected = available[: plan["events"]]
    if len(selected) != plan["events"]:
        raise ValueError(f"Expected {plan['events']} accepted events, have {len(selected)}")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    stage_prefix = f".key4hep-{plan['run_id']}-"
    for interrupted in output_root.glob(stage_prefix + "*"):
        shutil.rmtree(interrupted)
    published = {}
    seed_routing = {}
    with ExitStack() as stack:
        client = cache = None
        if "webdav" in plan:
            from mlpf.heptfds.key4hep_webdav import cached_record
            from scripts.tfds_webdav_client import WebDAV

            client = stack.enter_context(WebDAV(plan["webdav"]["chunks"]))
            cache = stack.enter_context(TemporaryDirectory(prefix="mlpf-key4hep-readback-", dir=plan["scratch"]))
        for view, mapping in plan["datasets"].items():
            event_split = plan["detector"] == "idea" and view == "pf"
            assigned = assign_splits(selected, mapping["config_ids"], legacy_splits(plan, view), event_split)
            if not event_split:
                seed_routing[view] = {str(seed): config_split for (seed, _), config_split in assigned.items()}
            with TemporaryDirectory(prefix=stage_prefix, dir=output_root) as stage, ExitStack() as writers_stack:
                builders = {config: builder_for(mapping, config, stage) for config in mapping["config_ids"]}
                writers = {}
                for config, builder in builders.items():
                    path = Path(builder.data_dir)
                    path.mkdir(parents=True)
                    for split in ("train", "test"):
                        shards = Shards(path, split)
                        writers_stack.callback(shards.close)
                        writers[config, split] = shards
                for chunk, receipt in zip(chunks, receipts):
                    source = cached_record(client, cache, plan, chunk, view, receipt) if client else nullcontext(chunk / f"{view}.array_record")
                    with source as path, record_reader(path) as reader:
                        if reader.num_records() != len(receipt["events"]):
                            raise ValueError(f"{chunk}/{view}: records do not match receipt")
                        for event in receipt["events"]:
                            key = assigned.get(tuple(event))
                            if key is not None:
                                writers[key].add(reader.read())
                            else:
                                break  # Only the last accepted chunk can be partially selected.
                    if receipt["events"] and tuple(receipt["events"][-1]) not in assigned:
                        break
                for config, builder in builders.items():
                    splits = [writers[config, split].finish(builder.name) for split in ("train", "test")]
                    builder.info.set_splits(tfds.core.SplitDict(splits))
                    builder.info.metadata["key4hep_run_id"] = plan["run_id"]
                    if "seed_scheme" in plan:
                        builder.info.metadata["key4hep_seed_scheme"] = plan["seed_scheme"]
                    builder.info.write_to_directory(builder.data_dir)
                    staged = Path(builder.data_dir)
                    destination = output_root / staged.relative_to(stage)
                    loaded = tfds.builder_from_directory(destination if destination.exists() else staged)
                    if loaded.info.metadata is None or loaded.info.metadata.get("key4hep_run_id") != plan["run_id"]:
                        raise FileExistsError(f"Another production already owns {destination}")
                    for split in splits:
                        data = loaded.as_data_source(split=split.name)
                        if len(data) != split.num_examples:
                            raise ValueError(f"{destination}/{split.name}: unexpected record count")
                        data[0]
                    if not destination.exists():
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        staged.rename(destination)
                    published[str(destination)] = {split.name: split.num_examples for split in splits}
    return {
        "datasets": published,
        "events": selected,
        "seed_routing": seed_routing,
        "failed_seeds": sorted({seed for receipt in receipts for seed in receipt["failed"]}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("encode", "publish"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    inputs = json.loads(args.input.read_text())
    if args.command == "encode":
        encode_chunk(plan, inputs, args.output)
    else:
        published = publish_sample(plan, [Path(chunk) for chunk in inputs["chunks"]], args.output)
        published["failed_seeds"] = sorted(set(published["failed_seeds"]) | set(inputs["failed_seeds"]))
        receipt = json.dumps(published, separators=(",", ":")) + "\n"
        if args.receipt:
            temporary = args.receipt.with_suffix(".tmp")
            temporary.write_text(receipt)
            temporary.replace(args.receipt)
        print(json.dumps(published["datasets"], indent=2))


if __name__ == "__main__":
    main()
